"""Comprehensive offline real-time deployment scenario tests (Scenarios 1-10)."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.drift_monitor import (
    DEFAULT_MONITORED_FEATURES,
    DriftAction,
    DriftMonitor,
    DriftThresholds,
    build_reference_stats,
)
from src.feature_contract import FEATURE_SCHEMA_VERSION
from src.oms.kalshi_client import KalshiAmbiguousWriteError, KalshiAPIError, KalshiClient
from src.oms.ladder_pricer import LadderPricer, zinb_survival_at_least
from src.oms.market_discovery import KalshiNBADiscovery, parse_kalshi_nba_market
from src.oms.reconciler import SettlementReconciler
from src.oms.risk_guardrails import RiskGuardrails, RiskLimits
from src.oms.runner import parse_kalshi_account_balances, run_cycle
from src.serving.app import create_app
from src.serving.schemas import (
    AllocateResponse,
    BatchPredictResponse,
    DriftReportResponse,
    HealthResponse,
    PredictionItemResponse,
    ThresholdSurvival,
    ZINBParams,
)


def _gen_ed25519_pem() -> bytes:
    priv = ed25519.Ed25519PrivateKey.generate()
    return priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _sample_feature_payload(player_id: str = "1641731") -> Dict[str, Any]:
    return {
        "roll_min": 33.5,
        "roll_stat": 22.0,
        "roll_usg": 0.25,
        "days_rest": 2.0,
        "is_back_to_back": 0.0,
        "opp_def_rating": 114.0,
        "opp_pace_factor": 101.0,
        "opp_pos_pts_allowed": 24.5,
        "vacated_usage": 0.05,
        "roll_potential_assists": 6.0,
        "roll_touches": 62.0,
        "roll_passes_made": 40.0,
        "roll_time_of_possession_sec": 220.0,
        "roll_defender_distance": 4.2,
        "is_home_game": 1.0,
        "pace_differential": 1.1,
        "roll_stat_var": 32.0,
        "roll_residual": 0.4,
        "roll_ts_pct": 0.58,
        "roll_reb_rate": 7.5,
        "roll_ast_rate": 6.2,
        "roll_shorthanded_points": 2.5,
        "roll_plus_minus": 2.0,
        "roll_usg_efficiency": 2.1,
        "player_id": str(player_id),
        "team_id": 27,
        "opponent_team_id": 22,
        "player_tier": 1,
        "bayesian_roll_stat": 22.0,
    }


class _ScenarioPredictor:
    """Offline hermetic FastAPI predictor mock speaking exact schemas without loading DB/Redis."""

    def __init__(self, drift_monitor: DriftMonitor, mu: float = 28.0):
        self.drift_monitor = drift_monitor
        self.mu = float(mu)
        self.model_version = "scenario_v1"
        self.allocate_calls = 0

    def health(self) -> HealthResponse:
        action, fallback = self.drift_monitor.current_status()
        return HealthResponse(
            status="healthy",
            model_version=self.model_version,
            git_sha="scenario",
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            loaded_targets=["pts", "reb", "ast", "fg3m"],
            redis_connected=False,
            redis_status="mock_offline",
            cpp_eigen_available=False,
            drift_status=action.value,
            fallback_active=fallback,
        )

    def drift_report(self, window_days: int = 7) -> DriftReportResponse:
        rep = self.drift_monitor.evaluate_drift(window_days=window_days)
        return DriftReportResponse(
            schema_version=FEATURE_SCHEMA_VERSION,
            model_version=self.model_version,
            git_sha="scenario",
            **rep,
        )

    def predict_batch(self, req: Any) -> BatchPredictResponse:
        preds: List[PredictionItemResponse] = []
        alpha = 0.08
        n_nb = 1.0 / alpha
        pi = 0.01
        for item in req.requests:
            mu_val = self.mu
            surv = []
            for th in item.thresholds:
                k = int(round(float(th) + 0.5))
                p_over = zinb_survival_at_least(k, mu_val, alpha, pi)
                surv.append(
                    ThresholdSurvival(
                        threshold=float(th),
                        prob_over=float(p_over),
                        prob_under=float(1.0 - p_over),
                    )
                )
            preds.append(
                PredictionItemResponse(
                    prediction_id=uuid.uuid4().hex,
                    player_id=str(item.player_id or item.features.player_id),
                    stat=item.stat,
                    league=item.league,
                    schema_version=FEATURE_SCHEMA_VERSION,
                    predicted_mean=mu_val,
                    residual=1.5,
                    xgb_residual=1.4,
                    lgb_residual=1.6,
                    ewma_baseline=22.0,
                    zinb=ZINBParams(mu=mu_val, alpha_disp=alpha, zero_inflation_prob=pi, n_nb=n_nb),
                    survival_probabilities=surv,
                    cold_start=False,
                    fallback_active=False,
                )
            )
        return BatchPredictResponse(
            schema_version=FEATURE_SCHEMA_VERSION,
            model_version=self.model_version,
            predictions=preds,
            latency_ms=1.0,
            fallback_active=False,
        )

    def allocate(self, req: Any) -> AllocateResponse:
        self.allocate_calls += 1
        stakes = [min(float(req.bankroll_usd) * 0.04, 4.0) for _ in req.candidates]
        allocs = [s / max(float(req.bankroll_usd), 1.0) for s in stakes]
        return AllocateResponse(
            schema_version=FEATURE_SCHEMA_VERSION,
            league=req.league,
            allocations=allocs,
            dollar_stakes=stakes,
            masked_stakes=[1 for _ in req.candidates],
            expected_edges=[float(c.expected_edge) for c in req.candidates],
            joint_pairs=[],
            condition_number_raw=1.0,
            condition_number_shrunk=1.0,
            residual_norm=0.0,
            solve_residual_norm=0.0,
            solver_backend="python_scenario",
            is_rank_deficient=False,
            numerical_rank=max(1, len(req.candidates)),
            copula_mode="static",
            latency_ms=0.5,
        )


def test_scenario_1_drift_monitor_stratification_dedup_and_recovery(tmp_path: Path):
    """Scenario 1: Stratified target scales, poll deduplication, degenerate ref skip, 0-settled guard & recovery."""
    rng = np.random.default_rng(101)
    target_means = {"pts": 22.0, "reb": 7.5, "ast": 6.0, "fg3m": 2.4}
    ref_rows: List[Dict[str, Any]] = []
    for stat_key, m_val in target_means.items():
        for _ in range(300):
            ref_rows.append(
                {
                    "stat_key": stat_key,
                    "roll_min": float(np.clip(rng.normal(29.0, 5.0), 15.0, 42.0)),
                    "roll_stat": float(np.clip(rng.normal(m_val, max(0.8, 0.25 * m_val)), 0.2, 55.0)),
                    "roll_usg": float(np.clip(rng.normal(0.24, 0.05), 0.10, 0.40)),
                    "days_rest": float(rng.integers(1, 5)),
                    "opp_def_rating": float(rng.normal(113.5, 4.5)),
                    "opp_pace_factor": float(rng.normal(100.0, 3.0)),
                    "opp_pos_pts_allowed": float(rng.normal(24.0, 4.0)),
                    "vacated_usage": 0.0,  # Intentionally degenerate zero-variance column
                    "pace_differential": float(rng.normal(0.0, 3.5)),
                    "roll_stat_var": float(np.clip(rng.normal(m_val * 1.4, max(0.5, 0.4 * m_val)), 0.1, 120.0)),
                    "roll_residual": float(rng.normal(0.0, 1.8)),
                    "roll_ts_pct": float(np.clip(rng.normal(0.57, 0.06), 0.35, 0.78)),
                    "roll_touches": float(np.clip(rng.normal(65.0, 18.0), 10.0, 120.0)),
                }
            )
    ref = build_reference_stats(pd.DataFrame(ref_rows), features=DEFAULT_MONITORED_FEATURES, seed=101)
    assert ref["features"]["vacated_usage"]["degenerate"] is True
    assert "by_target" in ref and set(ref["by_target"].keys()) == {"pts", "reb", "ast", "fg3m"}

    db_url = f"sqlite:///{tmp_path}/scenario1_drift.sqlite"
    monitor = DriftMonitor(db_url=db_url, reference_stats=ref)
    assert monitor.thresholds.min_covariate_samples == 100

    # 1A: 120 repeated poll ticks across only 12 unique (player_id, game_date, stat_key) tuples -> stays HEALTHY (<100)
    poll_recs = []
    for tick in range(120):
        pid = str(tick % 12)
        poll_recs.append(
            {
                "model_version": "v1",
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "player_id": pid,
                "stat_key": "pts",
                "predicted_mean": 55.0,
                "ewma_baseline": 22.0,
                "feature_snapshot": {
                    "game_date": "2026-11-28",
                    "roll_min": 47.0,
                    "roll_stat": 48.0,
                    "vacated_usage": 0.55,
                },
            }
        )
    monitor.log_predictions(poll_recs)
    rep_dedup = monitor.evaluate_drift(window_days=7)
    assert rep_dedup["covariate_drift"]["raw_predictions"] == 120
    assert rep_dedup["covariate_drift"]["unique_covariate_samples"] == 12
    assert rep_dedup["covariate_drift"]["features_checked"] == 0
    assert rep_dedup["action"] == DriftAction.HEALTHY.value
    assert rep_dedup["fallback_active"] is False

    # Clear window for 1B: 300 unique in-distribution player-games skewed heavily toward pts (no degenerate alarm!)
    monitor.reset_drift_window()
    skewed_recs = []
    stats_seq = ["pts"] * 195 + ["reb"] * 45 + ["ast"] * 30 + ["fg3m"] * 30
    rng_live = np.random.default_rng(202)
    for idx, st in enumerate(stats_seq):
        snap = {
            k: float(rng_live.choice(ref["features"][k]["sample"]))
            for k in DEFAULT_MONITORED_FEATURES
            if k not in ("roll_stat", "roll_stat_var", "roll_residual", "vacated_usage")
        }
        for sk in ("roll_stat", "roll_stat_var", "roll_residual"):
            snap[sk] = float(rng_live.choice(ref["by_target"][st][sk]["sample"]))
        roll_stat_val = snap["roll_stat"]
        snap["vacated_usage"] = 0.65  # wildly different from degenerate 0.0 ref -> MUST be skipped cleanly
        snap["game_date"] = f"2026-11-{20 + (idx % 9):02d}"
        skewed_recs.append(
            {
                "model_version": "v1",
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "player_id": f"p-{idx}",
                "stat_key": st,
                "predicted_mean": roll_stat_val,
                "ewma_baseline": roll_stat_val,
                "feature_snapshot": snap,
            }
        )
    monitor.log_predictions(skewed_recs)
    rep_strat = monitor.evaluate_drift(window_days=7)
    assert "vacated_usage" in rep_strat["covariate_drift"]["skipped_degenerate_reference"]
    assert "vacated_usage" not in rep_strat["covariate_drift"]["features"]
    assert rep_strat["covariate_drift"]["features"]["roll_stat"]["stratified"] is True
    assert rep_strat["covariate_drift"]["features"]["roll_stat"]["psi"] < 0.20
    assert rep_strat["action"] == DriftAction.HEALTHY.value
    assert rep_strat["fallback_active"] is False

    # 1C: Severe covariate shift with settled_predictions == 0 emits WARN_RETRAIN (no trading deadlock!)
    monitor.reset_drift_window()
    shifted_unsettled = []
    for idx in range(110):
        snap = {k: float(ref["features"][k]["mean"]) for k in DEFAULT_MONITORED_FEATURES}
        snap["roll_min"] = 47.0 + (idx % 3)
        snap["opp_pace_factor"] = 128.0 + (idx % 4)
        snap["game_date"] = "2026-11-28"
        shifted_unsettled.append(
            {
                "model_version": "v1",
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "player_id": f"shift-{idx}",
                "stat_key": "pts",
                "predicted_mean": 28.0,
                "ewma_baseline": 22.0,
                "feature_snapshot": snap,
            }
        )
    monitor.log_predictions(shifted_unsettled)
    rep_warn = monitor.evaluate_drift(window_days=7)
    assert rep_warn["settled_predictions"] == 0
    assert rep_warn["action"] == DriftAction.WARN_RETRAIN.value
    assert rep_warn["fallback_active"] is False

    # 1D: Settled calibration failure trips CIRCUIT_BREAK_FALLBACK_EWMA, then persistent reset recovers
    bad_settled = []
    for idx in range(35):
        snap = {k: float(ref["features"][k]["sample"][idx % len(ref["features"][k]["sample"])]) for k in DEFAULT_MONITORED_FEATURES}
        snap["game_date"] = "2026-11-28"
        bad_settled.append(
            {
                "model_version": "v1",
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "player_id": f"cal-{idx}",
                "stat_key": "pts",
                "predicted_mean": 30.0,
                "ewma_baseline": 20.1,
                "predicted_prob": 0.94,
                "line": 22.5,
                "feature_snapshot": snap,
                "realized_value": 20.0,
                "realized_hit": 0,
            }
        )
    monitor.log_predictions(bad_settled)
    rep_tripped = monitor.evaluate_drift(window_days=7)
    assert rep_tripped["action"] == DriftAction.CIRCUIT_BREAK_FALLBACK_EWMA.value
    assert rep_tripped["fallback_active"] is True

    # Recover persistently across re-instantiation
    monitor.clear_circuit_breaker(reason="retrained_model_deployed")
    restarted_monitor = DriftMonitor(db_url=db_url, reference_stats=ref)
    action_after, fallback_after = restarted_monitor.current_status(refresh=True)
    assert action_after == DriftAction.HEALTHY
    assert fallback_after is False


def test_scenario_2_continuous_polling_idempotency(tmp_path: Path):
    """Scenario 2: Five consecutive poll cycles submit exactly ONE live order and skip duplicates cleanly."""
    ed_pem = _gen_ed25519_pem()
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path}/poll.sqlite")
    reconciler = SettlementReconciler(monitor)
    predictor = _ScenarioPredictor(monitor, mu=29.0)
    app = create_app(predictor=predictor)
    pricer = LadderPricer(min_edge_bps=300.0)

    resting_exchange_orders: List[Dict[str, Any]] = []
    post_count = 0

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000, "portfolio_value": 0})
        if request.method == "GET" and request.url.path.endswith("/portfolio/orders"):
            return httpx.Response(200, json={"orders": list(resting_exchange_orders), "cursor": ""})
        if request.method == "GET" and request.url.path.endswith("/portfolio/positions"):
            return httpx.Response(200, json={"market_positions": [], "cursor": ""})
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            post_count += 1
            body = json.loads(request.content.decode("utf-8"))
            order = {
                "order_id": f"ord-live-{post_count}",
                "client_order_id": body["client_order_id"],
                "ticker": body["ticker"],
                "side": body["side"],
                "remaining_count": int(body["count"]),
                "count": int(body["count"]),
                "yes_price_dollars": body.get("yes_price_dollars", "0.41"),
                "status": "resting",
            }
            resting_exchange_orders.append(order)
            return httpx.Response(201, json={"order": order})
        return httpx.Response(200, json={"fills": [], "settlements": []})

    now_ms = int(time.time() * 1000)
    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1641731",
            "thresholds": [24.5],
            "features": _sample_feature_payload("1641731"),
        }
    ]
    rungs_map = {
        ("1641731", "pts"): [
            {
                "ticker": "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-25",
                "threshold": 25,
                "team_id": 27,
                "game_id": 20261128,
                "position": "SG",
                "ewma_minutes": 33.5,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
            }
        ]
    }

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(kalshi_handler),
            ) as kc:
                results = []
                for _ in range(5):
                    results.append(
                        await run_cycle(
                            kalshi_client=kc,
                            pricer=pricer,
                            guardrails=None,
                            reconciler=reconciler,
                            inference_url="http://test",
                            predict_requests=predict_requests,
                            market_rungs_by_player_stat=rungs_map,
                            dry_run=False,
                            inference_http_client=api_client,
                        )
                    )
                return results

    results = asyncio.run(_run())
    assert post_count == 1
    assert len(results[0]["orders_submitted"]) == 1
    for r in results[1:]:
        assert r["orders_submitted"] == []
        reasons = [b["reason"] for b in r["orders_blocked"]]
        assert "active_order_or_position_exists" in reasons or "duplicate_client_order_id" in reasons


def test_scenario_3_process_restart_hydrates_exchange_exposure_and_cash(tmp_path: Path):
    """Scenario 3: Empty fresh local DB hydrates multi-page resting orders, positions, and available cash limits."""
    ed_pem = _gen_ed25519_pem()
    fresh_monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path}/fresh_pod.sqlite")
    fresh_reconciler = SettlementReconciler(fresh_monitor)
    predictor = _ScenarioPredictor(fresh_monitor, mu=29.0)
    app = create_app(predictor=predictor)
    pricer = LadderPricer(min_edge_bps=300.0)

    posts_seen: List[Dict[str, Any]] = []

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            # $4.00 free cash (400 cents) + $96.00 position collateral = $100.00 equity
            return httpx.Response(200, json={"balance": 400, "portfolio_value": 9600})
        if request.method == "GET" and request.url.path.endswith("/portfolio/orders"):
            cursor = request.url.params.get("cursor")
            if not cursor:
                return httpx.Response(
                    200,
                    json={
                        "orders": [
                            {
                                "order_id": "rest-p1",
                                "ticker": "KX-EXISTING-HELD",
                                "side": "yes",
                                "remaining_count": 20,
                                "yes_price_dollars": "0.50",
                            }
                        ],
                        "cursor": "page2",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "orders": [
                        {
                            "order_id": "rest-p2",
                            "ticker": "KX-OTHER-RESTING",
                            "side": "yes",
                            "remaining_count": 24,
                            "yes_price_dollars": "0.50",
                        }
                    ],
                    "cursor": "",
                },
            )
        if request.method == "GET" and request.url.path.endswith("/portfolio/positions"):
            cursor = request.url.params.get("cursor")
            if not cursor:
                return httpx.Response(
                    200,
                    json={
                        "market_positions": [{"ticker": "KX-POS-1", "position": 10, "market_exposure": 500}],
                        "cursor": "pos2",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "market_positions": [{"ticker": "KX-POS-2", "position": -10, "market_exposure": 500}],
                    "cursor": "",
                },
            )
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            body = json.loads(request.content.decode("utf-8"))
            posts_seen.append(body)
            return httpx.Response(201, json={"order": {"order_id": "ord-new", "client_order_id": body["client_order_id"]}})
        return httpx.Response(200, json={"fills": [], "settlements": []})

    now_ms = int(time.time() * 1000)
    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1641731",
            "thresholds": [24.5],
            "features": _sample_feature_payload("1641731"),
        },
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "reb",
            "player_id": "1629048",
            "thresholds": [8.5],
            "features": _sample_feature_payload("1629048"),
        },
    ]
    rungs_map = {
        ("1641731", "pts"): [
            {
                "ticker": "KX-EXISTING-HELD",
                "threshold": 25,
                "team_id": 27,
                "game_id": 20261128,
                "position": "SG",
                "ewma_minutes": 33.5,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
            }
        ],
        ("1629048", "reb"): [
            {
                "ticker": "KX-NEW-TARGET",
                "threshold": 9,
                "team_id": 22,
                "game_id": 20261128,
                "position": "C",
                "ewma_minutes": 28.0,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
            }
        ],
    }

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(kalshi_handler),
            ) as kc:
                return await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    guardrails=None,
                    reconciler=fresh_reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    dry_run=False,
                    inference_http_client=api_client,
                )

    res = asyncio.run(_run())
    # Total hydrated exchange exposure: 10.0 + 12.0 + 5.0 + 5.0 = $32.00; Equity = $100 -> max_total_exposure = $35.00
    assert res["reconciliation"]["resting_count"] == 2
    assert res["reconciliation"]["positions_count"] == 2
    assert res["reconciliation"]["exchange_untracked_exposure_usd"] == pytest.approx(32.0)
    assert res["bankroll_usd"] == pytest.approx(100.0)
    assert res["available_cash_usd"] == pytest.approx(4.0)
    # KX-EXISTING-HELD blocked as already resting; remaining total exposure ($35 - $32 = $3.00 -> 7 contracts @ $0.41 = $2.87 <= $4 cash)
    assert len(posts_seen) == 1
    assert posts_seen[0]["ticker"] == "KX-NEW-TARGET"
    assert int(posts_seen[0]["count"]) * 0.41 <= 3.00 + 1e-9
    blocked = {b["ticker"]: b["reason"] for b in res["orders_blocked"]}
    assert blocked.get("KX-EXISTING-HELD") == "active_order_or_position_exists"


def test_scenario_4_ambiguous_write_timeout_no_double_submit(tmp_path: Path):
    """Scenario 4: POST ReadTimeout does not blindly retry; marks submitted_unknown and reconciles cleanly next tick."""
    ed_pem = _gen_ed25519_pem()
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path}/ambig.sqlite")
    reconciler = SettlementReconciler(monitor)
    predictor = _ScenarioPredictor(monitor, mu=29.0)
    app = create_app(predictor=predictor)
    pricer = LadderPricer(min_edge_bps=300.0)

    state = {"post_calls": 0, "resting": []}

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000, "portfolio_value": 0})
        if request.method == "GET" and request.url.path.endswith("/portfolio/orders"):
            return httpx.Response(200, json={"orders": list(state["resting"]), "cursor": ""})
        if request.method == "GET" and request.url.path.endswith("/portfolio/positions"):
            return httpx.Response(200, json={"market_positions": [], "cursor": ""})
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            state["post_calls"] += 1
            body = json.loads(request.content.decode("utf-8"))
            # Exchange actually accepted order, then ack timed out on wire!
            state["resting"].append(
                {
                    "order_id": "kord-timed-out-1",
                    "client_order_id": body["client_order_id"],
                    "ticker": body["ticker"],
                    "side": body["side"],
                    "remaining_count": int(body["count"]),
                    "yes_price_dollars": "0.41",
                    "status": "resting",
                }
            )
            raise httpx.ReadTimeout("simulated gateway timeout after match", request=request)
        return httpx.Response(200, json={"fills": [], "settlements": []})

    now_ms = int(time.time() * 1000)
    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1641731",
            "thresholds": [24.5],
            "features": _sample_feature_payload("1641731"),
        }
    ]
    rungs_map = {
        ("1641731", "pts"): [
            {
                "ticker": "KX-AMBIG-1",
                "threshold": 25,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
            }
        ]
    }

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(kalshi_handler),
                max_retries=3,
                backoff_base_sec=0.001,
            ) as kc:
                res1 = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    dry_run=False,
                    inference_http_client=api_client,
                )
                exp_after_1 = reconciler.get_exposure_snapshot()
                ambig_cid_1 = res1["orders_ambiguous"][0]["client_order_id"]
                stored_after_1 = reconciler.get_order(ambig_cid_1)
                res2 = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    dry_run=False,
                    inference_http_client=api_client,
                )
                return res1, exp_after_1, stored_after_1, res2

    res1, exp_after_1, stored_row, res2 = asyncio.run(_run())
    # Must NOT retry POST blindly!
    assert state["post_calls"] == 1
    assert len(res1["orders_ambiguous"]) == 1
    ambig_cid = res1["orders_ambiguous"][0]["client_order_id"]
    assert stored_row is not None and stored_row["status"] == "submitted_unknown"
    assert exp_after_1["total_exposure_usd"] > 0.0

    # Cycle 2 promotes submitted_unknown -> submitted using live resting order & places 0 duplicates
    assert res2["reconciliation"]["promoted_orders"] == 1
    assert res2["orders_submitted"] == []
    assert reconciler.get_order(ambig_cid)["status"] == "submitted"
    assert reconciler.get_order(ambig_cid)["kalshi_order_id"] == "kord-timed-out-1"

    # Sub-case: orphan submitted_unknown absent from Kalshi resolves cleanly so phantom exposure clears
    orphan_cid = "orphan-timeout-cid"
    reconciler.record_order(
        client_order_id=orphan_cid,
        ticker="KX-ORPHAN",
        player_id="1641731",
        stat_key="pts",
        threshold=25,
        side="bid",
        execution_mode="maker",
        limit_price=0.41,
        effective_cost=0.41,
        requested_count=3,
        model_prob=0.65,
        expected_ev=0.20,
        status="submitted_unknown",
    )

    async def _reconcile_orphan():
        async with KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=ed_pem,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"orders": [], "market_positions": []})),
        ) as kc2:
            return await reconciler.reconcile_open_orders(kc2)

    recon_orphan = asyncio.run(_reconcile_orphan())
    assert recon_orphan["resolved_absent_orders"] >= 1
    assert reconciler.get_order(orphan_cid)["status"] == "rejected"


def test_scenario_5_market_timing_timezone_staleness_and_isolation(tmp_path: Path):
    """Scenario 5: In-play/pre-tipoff exclusion, US-Eastern slate date, DB staleness gate, ladder error isolation."""
    ed_pem = _gen_ed25519_pem()
    db_file = tmp_path / "stale_sports.sqlite"
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE games (game_id INTEGER PRIMARY KEY, start_time TEXT, sport TEXT)")
        conn.execute("INSERT INTO games VALUES (1, '2026-06-13T00:00:00Z', 'NBA')")
        conn.commit()
    db_engine = sqlalchemy.create_engine(f"sqlite:///{db_file}")

    # Test US-Eastern NBA slate date rollover across UTC midnight when date_token absent
    parsed_no_token = parse_kalshi_nba_market(
        {
            "ticker": "KXNBAPTS-NOTOKEN-LASLUKA77-25",
            "title": "Luka Doncic: 25+ points",
            "expected_expiration_time": "2026-11-29T05:00:00Z",  # 2026-11-29 02:00 UTC tip_proxy = 2026-11-28 21:00 EST
            "floor_strike": 24.5,
        }
    )
    assert parsed_no_token is not None
    assert parsed_no_token.game_date == "2026-11-28"

    def _hist_loader(pid: str, cutoff_iso: str) -> pd.DataFrame:
        if pid == "999_corrupt":
            raise RuntimeError("corrupted database row for player")
        return pd.DataFrame(
            [
                {
                    "game_id": 100 + i,
                    "start_time": f"2026-06-{1 + i:02d}T00:00:00Z",
                    "season": "2025-26",
                    "home_team_id": 27,
                    "away_team_id": 22,
                    "minutes_played": 32.0,
                    "points": 22.0,
                    "rebounds": 5.0,
                    "assists": 4.0,
                    "turnovers": 2.0,
                    "steals": 1.0,
                    "blocks": 1.0,
                    "three_pointers_made": 2.0,
                    "field_goals_attempted": 16.0,
                    "free_throws_attempted": 4.0,
                    "plus_minus": 2.0,
                    "potential_assists": 7.0,
                    "touches": 55.0,
                    "passes_made": 38.0,
                    "time_of_possession_sec": 210.0,
                    "avg_defender_distance_ft": 4.2,
                    "shorthanded_points": 2.0,
                }
                for i in range(5)
            ]
        )

    discovery = KalshiNBADiscovery(
        engine=db_engine,
        min_history_games=3,
        player_lookup={
            "bilalcoulibaly": {"player_id": "1641731", "full_name": "Bilal Coulibaly", "team_abbrev": "WAS", "position": "SG", "team_id": 27},
            "corruptplayer": {"player_id": "999_corrupt", "full_name": "Corrupt Player", "team_abbrev": "ORL", "position": "PF", "team_id": 22},
        },
        team_lookup={"WAS": 27, "ORL": 22},
        history_loader=_hist_loader,
        matchup_loader=lambda *a: {"opp_def_rating": 114.0, "opp_pace_factor": 100.5, "opp_pos_pts_allowed": 22.0, "pace_differential": 0.5},
    )

    now_utc = datetime(2026, 11, 29, 1, 30, 0, tzinfo=timezone.utc)
    markets = [
        # Already in-play (tip_proxy = 01:00Z < now 01:30Z)
        {
            "ticker": "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-15",
            "title": "Bilal Coulibaly: 15+ points",
            "expected_expiration_time": "2026-11-29T04:00:00Z",
            "floor_strike": 14.5,
            "yes_bid_dollars": "0.40",
            "yes_ask_dollars": "0.45",
        },
        # Imminent tipoff (120s left < 300s cutoff)
        {
            "ticker": "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-18",
            "title": "Bilal Coulibaly: 18+ points",
            "expected_expiration_time": "2026-11-29T04:32:00Z",
            "floor_strike": 17.5,
            "yes_bid_dollars": "0.40",
            "yes_ask_dollars": "0.45",
        },
        # Future valid game (tip_proxy = 03:30Z)
        {
            "ticker": "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-25",
            "title": "Bilal Coulibaly: 25+ points",
            "expected_expiration_time": "2026-11-29T06:30:00Z",
            "floor_strike": 24.5,
            "yes_bid_dollars": "0.40",
            "yes_ask_dollars": "0.45",
        },
        # Corrupted ladder player -> isolated cleanly
        {
            "ticker": "KXNBAPTS-26NOV28ORLWAS-ORLCPLAYER9-20",
            "title": "Corrupt Player: 20+ points",
            "expected_expiration_time": "2026-11-29T06:30:00Z",
            "floor_strike": 19.5,
            "yes_bid_dollars": "0.40",
            "yes_ask_dollars": "0.45",
        },
    ]

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/markets"):
            if request.url.params.get("series_ticker") == "KXNBAPTS":
                return httpx.Response(200, json={"markets": markets, "cursor": ""})
            return httpx.Response(200, json={"markets": [], "cursor": ""})
        if request.method == "GET" and "/orderbook" in request.url.path:
            return httpx.Response(200, json={"orderbook_fp": {"yes_dollars": [["0.40", "5"]], "no_dollars": [["0.55", "5"]]}})
        return httpx.Response(200, json={"orders": [], "fills": [], "settlements": []})

    async def _run():
        async with KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=ed_pem,
            transport=httpx.MockTransport(kalshi_handler),
        ) as kc:
            slate_warn = await discovery.discover_slate(
                kc,
                series_tickers=["KXNBAPTS"],
                min_seconds_to_tipoff=300,
                max_data_staleness_days=None,
                now_utc=now_utc,
            )
            slate_blocked = await discovery.discover_slate(
                kc,
                series_tickers=["KXNBAPTS"],
                min_seconds_to_tipoff=300,
                max_data_staleness_days=7.0,
                now_utc=now_utc,
            )
            return slate_warn, slate_blocked

    slate_warn, slate_blocked = asyncio.run(_run())
    tel = slate_warn["discovery_telemetry"]
    assert tel["skipped_in_play_or_imminent"] == 2
    assert tel["failed_ladders"] == 1
    assert tel["ladders_hydrated"] == 1
    assert tel["rungs_hydrated"] == 1
    assert tel["data_staleness_days"] > 100.0
    assert tel["stale_db_blocked"] is False

    # Verify strict prod freshness gate aborts cleanly without predicting/trading
    blocked_tel = slate_blocked["discovery_telemetry"]
    assert blocked_tel["stale_db_blocked"] is True
    assert blocked_tel["aborted_reason"].startswith("stale_db_data:")
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path}/stale_gate.sqlite")
    reconciler = SettlementReconciler(monitor)

    async def _run_blocked():
        async with KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=ed_pem,
            transport=httpx.MockTransport(kalshi_handler),
        ) as kc:
            return await run_cycle(
                kalshi_client=kc,
                pricer=LadderPricer(),
                reconciler=reconciler,
                predict_requests=slate_blocked["predict_requests"],
                market_rungs_by_player_stat=slate_blocked["market_rungs_by_player_stat"],
                dry_run=True,
                discovery_telemetry=blocked_tel,
            )

    cycle_blocked = asyncio.run(_run_blocked())
    assert cycle_blocked["aborted_reason"].startswith("stale_db_data:")
    assert cycle_blocked["orders_submitted"] == []


def test_scenario_6_exchange_chaos_rate_limit_auth_and_partial_book():
    """Scenario 6: GET retries 429 Retry-After & 502; 401 fails immediately; POST 502 raises AmbiguousWrite without retry."""
    ed_pem = _gen_ed25519_pem()
    counts = {"get_mkts": 0, "get_401": 0, "post_502": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/markets"):
            counts["get_mkts"] += 1
            if counts["get_mkts"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": "rate_limit"})
            if counts["get_mkts"] == 2:
                return httpx.Response(502, json={"error": "bad_gateway"})
            return httpx.Response(200, json={"markets": [{"ticker": "KX-OK"}]})
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            counts["get_401"] += 1
            return httpx.Response(401, json={"error": "invalid_signature"})
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            counts["post_502"] += 1
            return httpx.Response(502, json={"error": "upstream_gateway_timeout"})
        if request.method == "GET" and "/orderbook" in request.url.path:
            return httpx.Response(500, json={"error": "ob_unavailable"})
        return httpx.Response(404)

    async def _run():
        async with KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=ed_pem,
            transport=httpx.MockTransport(handler),
            max_retries=3,
            backoff_base_sec=0.001,
        ) as kc:
            mkts = await kc.get_markets()
            assert len(mkts["markets"]) == 1
            assert counts["get_mkts"] == 3

            with pytest.raises(KalshiAPIError) as exc401:
                await kc.get_balance()
            assert exc401.value.status_code == 401
            assert counts["get_401"] == 1  # Zero retries on 401!

            with pytest.raises(KalshiAmbiguousWriteError) as exc502:
                await kc.create_order(ticker="KX-OK", side="bid", count=1, price=0.45, client_order_id="cid-502")
            assert exc502.value.status_code == 502
            assert counts["post_502"] == 1  # Zero blind retries on POST!

    asyncio.run(_run())


def test_scenario_7_inference_outage_failsafe_and_recovery(tmp_path: Path):
    """Scenario 7: Inference 503 outage trips failsafe + atomic cancel-all; 422 aborts without cancelling open orders."""
    ed_pem = _gen_ed25519_pem()
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path}/inf_failsafe.sqlite")
    reconciler = SettlementReconciler(monitor)
    pricer = LadderPricer(min_edge_bps=300.0)
    cancel_calls: List[str] = []

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path.endswith("/portfolio/events/orders"):
            cancel_calls.append("cancel_all")
            return httpx.Response(200, json={"orders": [{"order_id": "open-live-1"}]})
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000})
        return httpx.Response(200, json={"orders": [], "market_positions": [], "fills": [], "settlements": []})

    now_ms = int(time.time() * 1000)
    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1641731",
            "thresholds": [24.5],
            "features": _sample_feature_payload("1641731"),
        }
    ]
    rungs_map = {
        ("1641731", "pts"): [
            {
                "ticker": "KX-OUTAGE-1",
                "threshold": 25,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.44", "timestamp_ms": now_ms},
            }
        ]
    }

    async def _run(api_status: int, guardrails: RiskGuardrails):
        def api_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/drift":
                return httpx.Response(200, json={"action": "HEALTHY", "fallback_active": False})
            if request.url.path == "/v1/predict":
                return httpx.Response(api_status, json={"error": "predict_err"})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(api_handler), base_url="http://mock") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(kalshi_handler),
            ) as kc:
                return await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    guardrails=guardrails,
                    reconciler=reconciler,
                    inference_url="http://mock",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    bankroll_usd=100.0,
                    dry_run=False,
                    inference_http_client=api_client,
                )

    g422 = RiskGuardrails(limits=RiskLimits(kill_switch_file=str(tmp_path / ".ks")), drift_monitor=monitor)
    res_422 = asyncio.run(_run(422, g422))
    assert cancel_calls == []
    assert g422.inference_failsafe_tripped is False
    assert res_422["aborted_reason"].startswith("inference_predict_client_error:422:")

    g503 = RiskGuardrails(limits=RiskLimits(kill_switch_file=str(tmp_path / ".ks")), drift_monitor=monitor)
    res_503 = asyncio.run(_run(503, g503))
    assert cancel_calls == ["cancel_all"]
    assert g503.inference_failsafe_tripped is True
    assert res_503["cancelled_on_failsafe"] == ["open-live-1"]
    assert res_503["aborted_reason"].startswith("inference_predict_outage:")


def test_scenario_8_kill_switch_cancels_all_and_blocks_entries(tmp_path: Path, monkeypatch):
    """Scenario 8: Kill-switch via file or OMS_KILL_SWITCH=1 triggers atomic cancel-all and blocks new orders."""
    ed_pem = _gen_ed25519_pem()
    ks_path = tmp_path / ".oms_kill_switch"
    ks_path.write_text("halt")
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path}/ks.sqlite")
    reconciler = SettlementReconciler(monitor)
    guardrails = RiskGuardrails(limits=RiskLimits(kill_switch_file=str(ks_path)), drift_monitor=monitor)

    cancel_calls: List[str] = []
    post_calls: List[str] = []

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path.endswith("/portfolio/events/orders"):
            cancel_calls.append("atomic_cancel_all")
            return httpx.Response(200, json={"orders": [{"order_id": "ks-ord-1"}, {"order_id": "ks-ord-2"}]})
        if request.method == "POST":
            post_calls.append(request.url.path)
        return httpx.Response(200, json={"orders": []})

    async def _run(g: RiskGuardrails):
        async with KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=ed_pem,
            transport=httpx.MockTransport(kalshi_handler),
        ) as kc:
            return await run_cycle(
                kalshi_client=kc,
                pricer=LadderPricer(),
                guardrails=g,
                reconciler=reconciler,
                predict_requests=[],
                market_rungs_by_player_stat={},
                dry_run=False,
            )

    res_file = asyncio.run(_run(guardrails))
    assert res_file["aborted_reason"] == "kill_switch_active"
    assert res_file["cancelled_on_failsafe"] == ["ks-ord-1", "ks-ord-2"]
    assert post_calls == []

    ks_path.unlink()
    monkeypatch.setenv("OMS_KILL_SWITCH", "true")
    res_env = asyncio.run(_run(guardrails))
    assert res_env["aborted_reason"] == "kill_switch_active"
    assert len(cancel_calls) == 2


def test_scenario_9_quote_whiplash_and_stale_maker_cancellation(tmp_path: Path):
    """Scenario 9: Negative-EV or imminent-tipoff resting maker orders are cancelled cleanly; wide spreads pre-filtered."""
    ed_pem = _gen_ed25519_pem()
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path}/maker_cancel.sqlite")
    reconciler = SettlementReconciler(monitor)
    predictor = _ScenarioPredictor(monitor, mu=30.0)
    app = create_app(predictor=predictor)
    pricer = LadderPricer(min_edge_bps=300.0)

    state: Dict[str, Any] = {"resting": [], "cancelled": [], "posts": []}

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000, "portfolio_value": 0})
        if request.method == "GET" and request.url.path.endswith("/portfolio/orders"):
            return httpx.Response(200, json={"orders": list(state["resting"]), "cursor": ""})
        if request.method == "GET" and request.url.path.endswith("/portfolio/positions"):
            return httpx.Response(200, json={"market_positions": [], "cursor": ""})
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            body = json.loads(request.content.decode("utf-8"))
            state["posts"].append(body)
            ord_obj = {
                "order_id": f"maker-{len(state['posts'])}",
                "client_order_id": body["client_order_id"],
                "ticker": body["ticker"],
                "side": body["side"],
                "remaining_count": int(body["count"]),
                "yes_price_dollars": body.get("yes_price_dollars", "0.41"),
                "status": "resting",
            }
            state["resting"].append(ord_obj)
            return httpx.Response(201, json={"order": ord_obj})
        if request.method == "DELETE" and "/portfolio/events/orders/" in request.url.path:
            oid = request.url.path.rsplit("/", 1)[-1]
            state["cancelled"].append({"order_id": oid, "market_ticker": request.url.params.get("market_ticker")})
            state["resting"] = [o for o in state["resting"] if o["order_id"] != oid]
            return httpx.Response(200, json={"order": {"order_id": oid, "status": "canceled"}})
        return httpx.Response(200, json={"fills": [], "settlements": []})

    now_ms = int(time.time() * 1000)
    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1641731",
            "thresholds": [24.5],
            "features": _sample_feature_payload("1641731"),
        }
    ]
    future_cutoff = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
    rungs_map = {
        ("1641731", "pts"): [
            {
                "ticker": "KX-MAKER-1",
                "threshold": 25,
                "cutoff_iso": future_cutoff,
                "team_id": 27,
                "game_id": 20261128,
                "position": "SG",
                "ewma_minutes": 33.5,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
            }
        ]
    }

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(kalshi_handler),
            ) as kc:
                res1 = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    dry_run=False,
                    inference_http_client=api_client,
                )
                # Model mean plunges -> resting YES bid @ 0.41 now has negative EV
                predictor.mu = 16.0
                rungs_map[("1641731", "pts")][0]["orderbook"]["timestamp_ms"] = int(time.time() * 1000)
                res2 = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    dry_run=False,
                    inference_http_client=api_client,
                    maker_cancel_ev_threshold=0.0,
                )

                # Imminent tipoff sweeps resting maker order without needing negative EV
                state["resting"].append(
                    {
                        "order_id": "maker-imminent",
                        "client_order_id": "cid-imm",
                        "ticker": "KX-MAKER-IMM",
                        "side": "yes",
                        "remaining_count": 2,
                        "yes_price_dollars": "0.41",
                        "status": "resting",
                    }
                )
                rungs_imm = {
                    ("1641731", "pts"): [
                        {
                            "ticker": "KX-MAKER-IMM",
                            "threshold": 25,
                            "cutoff_iso": (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(),
                            "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": int(time.time() * 1000)},
                        }
                    ]
                }
                predictor.mu = 30.0
                res3 = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_imm,
                    dry_run=False,
                    inference_http_client=api_client,
                    min_seconds_to_tipoff=300,
                )
                return res1, res2, res3

    res1, res2, res3 = asyncio.run(_run())
    assert len(res1["orders_submitted"]) == 1
    first_cid = res1["orders_submitted"][0]["client_order_id"]
    assert len(res2["orders_cancelled"]) == 1
    assert res2["orders_cancelled"][0]["reason"].startswith("negative_ev:")
    assert reconciler.get_order(first_cid)["status"] == "cancelled"
    assert len(res3["orders_cancelled"]) >= 1
    assert any(c["reason"].startswith("imminent_tipoff:") for c in res3["orders_cancelled"])


def test_scenario_10_concurrent_sqlite_wal_writes(tmp_path: Path):
    """Scenario 10: File-backed SQLite enables WAL + 5s busy timeout and sustains concurrent DriftMonitor + OMS writes."""
    db_file = tmp_path / "concurrent_ops.sqlite"
    db_url = f"sqlite:///{db_file}"
    monitor = DriftMonitor(db_url=db_url)
    reconciler = SettlementReconciler(monitor)

    with monitor.engine.connect() as conn:
        mode = str(conn.execute(sqlalchemy.text("PRAGMA journal_mode;")).scalar() or "").lower()
        timeout_ms = int(conn.execute(sqlalchemy.text("PRAGMA busy_timeout;")).scalar() or 0)
    assert mode == "wal"
    assert timeout_ms == 5000

    errors: List[Exception] = []

    def _telemetry_writer(worker_id: int) -> None:
        try:
            for i in range(25):
                pid = f"wal-{worker_id}-{i}"
                monitor.log_prediction(
                    prediction_id=pid,
                    model_version="v-wal",
                    feature_schema_version=FEATURE_SCHEMA_VERSION,
                    player_id=f"p-{worker_id}-{i}",
                    stat_key="pts",
                    predicted_mean=25.0,
                    ewma_baseline=23.5,
                    feature_snapshot={"roll_min": 32.0, "roll_stat": 23.0, "game_date": "2026-11-28"},
                )
                monitor.record_settlement(pid, realized_value=26.0, realized_hit=True)
                monitor.evaluate_drift(window_days=7)
        except Exception as exc:
            errors.append(exc)

    def _oms_writer(worker_id: int) -> None:
        try:
            for i in range(25):
                cid = f"wal-ord-{worker_id}-{i}"
                reconciler.record_order(
                    client_order_id=cid,
                    ticker=f"KX-WAL-{i}",
                    player_id=f"p-{worker_id}-{i}",
                    stat_key="pts",
                    threshold=25,
                    side="bid",
                    execution_mode="maker",
                    limit_price=0.42,
                    effective_cost=0.42,
                    requested_count=2,
                    model_prob=0.65,
                    expected_ev=0.18,
                    status="pending",
                )
                reconciler.update_order_submission(cid, kalshi_order_id=f"k-{worker_id}-{i}", status="submitted")
                reconciler.get_exposure_snapshot()
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_telemetry_writer, args=(0,)),
        threading.Thread(target=_telemetry_writer, args=(1,)),
        threading.Thread(target=_oms_writer, args=(2,)),
        threading.Thread(target=_oms_writer, args=(3,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    with monitor.engine.connect() as conn:
        t_cnt = conn.execute(sqlalchemy.text("SELECT COUNT(*) FROM prediction_telemetry")).scalar()
        o_cnt = conn.execute(sqlalchemy.text("SELECT COUNT(*) FROM oms_orders")).scalar()
    assert t_cnt == 50
    assert o_cnt == 50
