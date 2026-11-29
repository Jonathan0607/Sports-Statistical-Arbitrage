"""Offline unit and end-to-end integration tests for Phase 4 Kalshi OMS."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from src.drift_monitor import DriftMonitor, DriftThresholds
from src.feature_contract import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from src.oms.kalshi_client import DEMO_BASE_URL, PROD_BASE_URL, KalshiClient
from src.oms.ladder_pricer import LadderPricer, calculate_kalshi_fee
from src.oms.reconciler import SettlementReconciler
from src.oms.risk_guardrails import RiskGuardrails, RiskLimits
from src.oms.runner import parse_args, run_cycle


def _generate_ed25519_pem() -> tuple[ed25519.Ed25519PrivateKey, bytes]:
    priv = ed25519.Ed25519PrivateKey.generate()
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return priv, pem


def _generate_rsa_pem() -> tuple[rsa.RSAPrivateKey, bytes]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return priv, pem


def _sample_feature_payload(player_id: str = "1628983") -> Dict[str, Any]:
    feats: Dict[str, Any] = {col: 1.0 for col in FEATURE_COLUMNS}
    feats.update(
        {
            "roll_min": 34.0,
            "roll_stat": 29.0,
            "roll_usg": 0.30,
            "days_rest": 2.0,
            "is_back_to_back": 0.0,
            "opp_def_rating": 114.0,
            "opp_pace_factor": 100.0,
            "opp_pos_pts_allowed": 23.0,
            "vacated_usage": 0.05,
            "is_home_game": 1.0,
            "pace_differential": 1.5,
            "roll_ts_pct": 0.62,
            "player_id": player_id,
            "team_id": 1610612760,
            "opponent_team_id": 1610612747,
            "player_tier": 0,
        }
    )
    return feats


class _StaticPredictor:
    """Deterministic predictor stub implementing FastAPI predictor methods over real schemas."""

    def __init__(self, drift_monitor: DriftMonitor, mu: float = 29.0):
        self.drift_monitor = drift_monitor
        self.mu = float(mu)
        self.model_version = "test_champion_v1"
        self.fallback_active = False

    def health(self) -> Dict[str, Any]:
        return {
            "status": "healthy",
            "model_version": self.model_version,
            "git_sha": "test-sha",
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "loaded_targets": ["points", "rebounds", "assists"],
            "redis_connected": False,
            "redis_status": "offline_test",
            "cpp_eigen_available": True,
            "drift_status": "HEALTHY" if not self.fallback_active else "FALLBACK_ACTIVE",
            "fallback_active": self.fallback_active,
            "registry_champion_id": self.model_version,
        }

    def drift_report(self, window_days: int = 7) -> Dict[str, Any]:
        rep = self.drift_monitor.evaluate_drift(window_days=window_days)
        fallback = bool(self.fallback_active or rep.get("fallback_active", False))
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "model_version": self.model_version,
            "git_sha": "test-sha",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "window_days": window_days,
            "total_predictions": int(rep.get("total_predictions", 0)),
            "settled_predictions": int(rep.get("settled_predictions", 0)),
            "action": rep.get("action", "HEALTHY"),
            "fallback_active": fallback,
            "reasons": list(rep.get("reasons", [])),
            "calibration": dict(rep.get("calibration", {})),
            "covariate_drift": dict(rep.get("covariate_drift", {})),
            "thresholds": dict(rep.get("thresholds", {})),
        }

    def predict_batch(self, request_body: Any) -> Dict[str, Any]:
        preds: List[Dict[str, Any]] = []
        for item in request_body.requests:
            pid = str(item.player_id or (item.features.player_id if item.features else "0"))
            stat_val = item.stat.value if hasattr(item.stat, "value") else str(item.stat)
            line = float(item.thresholds[0]) if item.thresholds else 24.5
            prob_over = 0.72
            ewma_val = float(item.features.roll_stat) if item.features else self.mu
            pred_id = self.drift_monitor.log_prediction(
                model_version=self.model_version,
                feature_schema_version=FEATURE_SCHEMA_VERSION,
                player_id=pid,
                stat_key=stat_val,
                predicted_mean=self.mu,
                ewma_baseline=ewma_val,
                predicted_prob=prob_over,
                line=line,
            )
            preds.append(
                {
                    "prediction_id": pred_id,
                    "player_id": pid,
                    "stat": stat_val,
                    "league": item.league.value if hasattr(item.league, "value") else str(item.league),
                    "schema_version": FEATURE_SCHEMA_VERSION,
                    "predicted_mean": self.mu,
                    "residual": self.mu - ewma_val,
                    "xgb_residual": 0.0,
                    "lgb_residual": 0.0,
                    "ewma_baseline": ewma_val,
                    "zinb": {
                        "mu": self.mu,
                        "alpha_disp": 0.10,
                        "zero_inflation_prob": 0.01,
                        "n_nb": 10.0,
                    },
                    "survival_probabilities": [
                        {"threshold": t, "prob_over": prob_over, "prob_under": 1.0 - prob_over}
                        for t in item.thresholds
                    ],
                    "cold_start": False,
                    "fallback_active": self.fallback_active,
                }
            )
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "model_version": self.model_version,
            "predictions": preds,
            "latency_ms": 0.35,
            "fallback_active": self.fallback_active,
        }

    def allocate(self, req: Any) -> Dict[str, Any]:
        n = len(req.candidates)
        stakes = [2.50 for _ in range(n)]
        weights = [s / req.bankroll_usd for s in stakes]
        edges = [float(c.expected_edge or 0.0) for c in req.candidates]
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": req.league.value if hasattr(req.league, "value") else str(req.league),
            "allocations": weights,
            "dollar_stakes": stakes,
            "masked_stakes": [1 for _ in range(n)],
            "expected_edges": edges,
            "joint_pairs": [],
            "condition_number_raw": 1.0,
            "condition_number_shrunk": 1.0,
            "residual_norm": 0.0,
            "solve_residual_norm": 0.0,
            "solver_backend": "test_kelly",
            "is_rank_deficient": False,
            "numerical_rank": n,
            "copula_mode": "conditional_copula",
            "latency_ms": 0.25,
        }


# 1. Auth Signatures (Ed25519 + RSA-PSS SHA-256)
def test_kalshi_auth_signatures_ed25519_and_rsa_pss():
    ed_priv, ed_pem = _generate_ed25519_pem()
    rsa_priv, rsa_pem = _generate_rsa_pem()

    ed_client = KalshiClient(env="demo", api_key_id="ed-key-1", private_key_pem=ed_pem)
    assert ed_client.key_algorithm == "ed25519"
    assert ed_client.base_url == DEMO_BASE_URL

    ts = "1732570000123"
    headers = ed_client.build_auth_headers(
        "GET",
        "/portfolio/orders?ticker=KXNBAPTS-26NOV25LAL-25&status=resting",
        timestamp_ms=ts,
    )
    assert headers["KALSHI-ACCESS-KEY"] == "ed-key-1"
    assert headers["KALSHI-ACCESS-TIMESTAMP"] == ts
    expected_msg = f"{ts}GET/trade-api/v2/portfolio/orders".encode("utf-8")
    ed_priv.public_key().verify(base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"]), expected_msg)

    rsa_client = KalshiClient(env="demo", api_key_id="rsa-key-1", private_key_pem=rsa_pem)
    assert rsa_client.key_algorithm == "rsa_pss_sha256"
    rsa_headers = rsa_client.build_auth_headers(
        "post",
        "/trade-api/v2/portfolio/orders?ignored=1",
        timestamp_ms=ts,
    )
    expected_rsa_msg = f"{ts}POST/trade-api/v2/portfolio/orders".encode("utf-8")
    rsa_priv.public_key().verify(
        base64.b64decode(rsa_headers["KALSHI-ACCESS-SIGNATURE"]),
        expected_rsa_msg,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )


# 2. Prod Safety Lock & CLI Safe Defaults
def test_kalshi_prod_safety_lock_and_runner_defaults():
    _, ed_pem = _generate_ed25519_pem()
    with pytest.raises(RuntimeError, match="live_armed=True"):
        KalshiClient(env="prod", api_key_id="k1", private_key_pem=ed_pem)

    with pytest.raises(RuntimeError, match="live_armed=True"):
        KalshiClient(env="prod", live_armed=False, api_key_id="k1", private_key_pem=ed_pem)

    armed = KalshiClient(env="prod", live_armed=True, api_key_id="k1", private_key_pem=ed_pem)
    assert armed.base_url == PROD_BASE_URL

    args = parse_args(["--once"])
    assert args.env == "demo"
    assert args.live_armed is False
    assert args.dry_run is True
    assert args.no_dry_run is False


# 3. Retry / Idempotency (409 Conflict + 429 Exponential Backoff) + V2 Order Write Routing
def test_kalshi_idempotent_409_and_429_retry():
    ed_priv, ed_pem = _generate_ed25519_pem()
    attempts = {"get": 0, "post": 0, "delete": 0}
    seen_cids: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/markets"):
            attempts["get"] += 1
            if attempts["get"] == 1:
                return httpx.Response(429, json={"error": "rate_limited"})
            return httpx.Response(200, json={"markets": [{"ticker": "KX-1"}]})

        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            attempts["post"] += 1
            ts = request.headers["KALSHI-ACCESS-TIMESTAMP"]
            sig = base64.b64decode(request.headers["KALSHI-ACCESS-SIGNATURE"])
            ed_priv.public_key().verify(
                sig,
                f"{ts}POST/trade-api/v2/portfolio/events/orders".encode("utf-8"),
            )
            payload = json.loads(request.content.decode("utf-8"))
            seen_cids.append(payload["client_order_id"])
            if attempts["post"] == 1:
                return httpx.Response(
                    201,
                    json={"order": {"order_id": "kord-1", "client_order_id": payload["client_order_id"]}},
                )
            return httpx.Response(409, json={"error": "duplicate client_order_id"})

        if request.method == "DELETE" and request.url.path.endswith("/portfolio/events/orders/kord-1"):
            attempts["delete"] += 1
            assert request.url.params.get("market_ticker") == "KX-1"
            ts = request.headers["KALSHI-ACCESS-TIMESTAMP"]
            sig = base64.b64decode(request.headers["KALSHI-ACCESS-SIGNATURE"])
            # Signature must strip ?market_ticker=KX-1 query parameter
            ed_priv.public_key().verify(
                sig,
                f"{ts}DELETE/trade-api/v2/portfolio/events/orders/kord-1".encode("utf-8"),
            )
            return httpx.Response(200, json={"order": {"order_id": "kord-1", "status": "canceled"}})

        return httpx.Response(404)

    async def _run():
        async with KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=ed_pem,
            transport=httpx.MockTransport(handler),
            backoff_base_sec=0.001,
            max_retries=2,
        ) as client:
            markets = await client.get_markets(limit=10)
            assert len(markets["markets"]) == 1
            assert attempts["get"] == 2

            cid = "fixed-cid-123"
            first = await client.create_order(
                ticker="KX-1",
                side="bid",
                count=2,
                price=0.45,
                client_order_id=cid,
            )
            assert first["order"]["order_id"] == "kord-1"

            dup = await client.create_order(
                ticker="KX-1",
                side="bid",
                count=2,
                price=0.45,
                client_order_id=cid,
            )
            assert dup["status"] == "duplicate_conflict"
            assert dup["idempotent_already_submitted"] is True
            assert seen_cids == [cid, cid]

            cancel_resp = await client.cancel_order("kord-1", market_ticker="KX-1")
            assert cancel_resp["order"]["status"] == "canceled"
            assert attempts["delete"] == 1

    asyncio.run(_run())


# 4. Ladder Pricing & Fee Math
def test_ladder_pricing_fees_and_allocator_sizing():
    # Ceiling-rounded Kalshi fee: ceil(100 * 0.07 * 1 * 0.5 * 0.5) / 100 = ceil(1.75)/100 = 0.02
    assert calculate_kalshi_fee(1, 0.50, rate=0.07, multiplier=1.0) == pytest.approx(0.02)
    # 10 contracts at 0.50: ceil(100 * 0.07 * 10 * 0.25) / 100 = ceil(17.5)/100 = 0.18
    assert calculate_kalshi_fee(10, 0.50, rate=0.07, multiplier=1.0) == pytest.approx(0.18)
    assert calculate_kalshi_fee(1, 0.0, rate=0.07) == 0.0

    pricer = LadderPricer(min_edge_bps=300.0)
    now_ms = int(time.time() * 1000)

    rungs = [
        {
            "ticker": "KXNBAPTS-25",
            "threshold": 25,
            "orderbook": {
                "yes_bid_dollars": "0.40",
                "yes_ask_dollars": "0.46",
                "timestamp_ms": now_ms,
            },
        },
        {
            "ticker": "KXNBAPTS-20",
            "threshold": 20,
            "orderbook": {
                "yes_bid_dollars": "0.77",
                "yes_ask_dollars": "0.79",
                "timestamp_ms": now_ms,
            },
        },
        {
            "ticker": "KXNBAPTS-35",
            "threshold": 35,
            "orderbook": {
                "yes_bid_dollars": "0.70",
                "yes_ask_dollars": "0.72",
                "timestamp_ms": now_ms,
            },
        },
    ]

    selected = pricer.select_optimal_rungs(
        player_id="1628983",
        stat_key="pts",
        mu=28.0,
        alpha_disp=0.10,
        zero_inflation_prob=0.01,
        rungs=rungs,
        prediction_id="pred-1",
    )
    tickers = {c.ticker: c for c in selected}
    assert "KXNBAPTS-20" not in tickers
    assert tickers["KXNBAPTS-25"].side == "bid"
    assert tickers["KXNBAPTS-25"].execution_mode == "maker"
    assert tickers["KXNBAPTS-25"].time_in_force == "good_till_canceled"
    assert tickers["KXNBAPTS-25"].post_only is True
    assert tickers["KXNBAPTS-25"].order_price == pytest.approx(0.41)

    # 35+ priced at 0.70 bid -> NO cost is 0.30, EV is strongly positive on side='ask'
    assert tickers["KXNBAPTS-35"].side == "ask"
    assert tickers["KXNBAPTS-35"].order_price == pytest.approx(0.71)  # 1 - no_maker_cost (0.29)
    assert tickers["KXNBAPTS-35"].effective_cost == pytest.approx(0.29)
    assert tickers["KXNBAPTS-35"].execution_mode == "maker"

    # Also verify YES taker mode executes when spread < min_spread_for_maker (tight 1c spread)
    tight_cands = pricer.evaluate_rung(
        ticker="KXNBAPTS-25T",
        player_id="1628983",
        stat_key="pts",
        threshold=25,
        mu=28.0,
        alpha_disp=0.10,
        zero_inflation_prob=0.01,
        orderbook={"yes_bid_dollars": "0.45", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
    )
    yes_takers = [c for c in tight_cands if c.side == "bid" and c.execution_mode == "taker"]
    assert len(yes_takers) == 1
    assert yes_takers[0].time_in_force == "immediate_or_cancel"
    assert yes_takers[0].post_only is False

    from src.serving.app import create_app

    monitor = DriftMonitor(db_url="sqlite:///:memory:")
    stub = _StaticPredictor(monitor, mu=28.0)
    app = create_app(predictor=stub)

    async def _alloc():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            return await pricer.size_with_allocator(
                selected,
                inference_url="http://test",
                bankroll_usd=1000.0,
                http_client=api_client,
            )

    sized = asyncio.run(_alloc())
    assert all(c.allocated_dollars == pytest.approx(2.50) for c in sized)
    assert tickers["KXNBAPTS-25"].recommended_count == math.floor(
        2.50 / (tickers["KXNBAPTS-25"].effective_cost + tickers["KXNBAPTS-25"].unit_fee)
    )


# 5. All 6 Deterministic Risk Guardrails + Inference Outage Cancel-All
def test_risk_guardrails_all_six_gates_and_outage_failsafe(tmp_path: Path, monkeypatch):
    _, ed_pem = _generate_ed25519_pem()
    cancelled_calls: List[str] = []
    seen_requests: List[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path))
        if request.method == "DELETE" and request.url.path.endswith("/portfolio/events/orders"):
            cancelled_calls.extend(["open-1", "open-2"])
            return httpx.Response(200, json={"orders": [{"order_id": "open-1"}, {"order_id": "open-2"}]})
        return httpx.Response(500)

    kill_file = tmp_path / ".oms_kill_switch"
    limits = RiskLimits(
        max_quote_age_ms=5000,
        min_price=0.05,
        max_price=0.95,
        max_spread=0.08,
        max_order_notional_usd=5.00,
        max_market_exposure_usd=10.00,
        max_total_exposure_usd=50.00,
        max_daily_loss_usd=15.00,
        kill_switch_file=str(kill_file),
    )
    monitor = DriftMonitor(db_url="sqlite:///:memory:")
    guardrails = RiskGuardrails(limits=limits, drift_monitor=monitor)
    now_ms = int(time.time() * 1000)

    # Gate 1: Kill switch file + env var + cancel-all sweep
    kill_file.write_text("halt")
    d1 = guardrails.evaluate_order(
        requested_count=5, effective_cost=0.45, spread=0.02, quote_timestamp_ms=now_ms, now_ms=now_ms
    )
    assert not d1.approved and d1.reason == "kill_switch_active"
    kill_file.unlink()

    monkeypatch.setenv("OMS_KILL_SWITCH", "true")
    assert guardrails.is_kill_switch_active()

    async def _kill_sweep():
        async with KalshiClient(
            env="demo", api_key_id="k1", private_key_pem=ed_pem, transport=httpx.MockTransport(handler)
        ) as kc:
            return await guardrails.enforce_kill_switch_cancel_all(kc)

    assert asyncio.run(_kill_sweep()) == ["open-1", "open-2"]
    assert seen_requests == [("DELETE", "/trade-api/v2/portfolio/events/orders")]
    seen_requests.clear()
    monkeypatch.delenv("OMS_KILL_SWITCH")

    # Gate 2: Drift circuit-breaker fallback_active=True
    d2 = guardrails.evaluate_order(
        requested_count=5,
        effective_cost=0.45,
        spread=0.02,
        quote_timestamp_ms=now_ms,
        now_ms=now_ms,
        drift_report={"fallback_active": True},
    )
    assert not d2.approved and "drift_circuit_breaker" in d2.reason

    # Gate 3: Stale quote (>5000ms)
    d3 = guardrails.evaluate_order(
        requested_count=5,
        effective_cost=0.45,
        spread=0.02,
        quote_timestamp_ms=now_ms - 5500,
        now_ms=now_ms,
    )
    assert not d3.approved and d3.reason.startswith("stale_quote:")

    # Gate 4: Price out of [0.05, 0.95] & spread > 0.08
    d4a = guardrails.evaluate_order(
        requested_count=5, effective_cost=0.04, spread=0.02, quote_timestamp_ms=now_ms, now_ms=now_ms
    )
    assert not d4a.approved and d4a.reason.startswith("price_out_of_bounds:")

    d4b = guardrails.evaluate_order(
        requested_count=5, effective_cost=0.45, spread=0.10, quote_timestamp_ms=now_ms, now_ms=now_ms
    )
    assert not d4b.approved and d4b.reason.startswith("spread_too_wide:")

    # Gate 5: Per-order ($5), per-market ($10), total ($50), and daily loss ($15) caps
    d5_cap = guardrails.evaluate_order(
        requested_count=20, effective_cost=0.50, spread=0.02, quote_timestamp_ms=now_ms, now_ms=now_ms
    )
    assert d5_cap.approved and d5_cap.adjusted_count == 10

    d5_mkt = guardrails.evaluate_order(
        requested_count=10,
        effective_cost=0.50,
        spread=0.02,
        quote_timestamp_ms=now_ms,
        now_ms=now_ms,
        current_market_exposure_usd=9.80,
    )
    assert not d5_mkt.approved and "exposure_cap_exhausted" in d5_mkt.reason

    d5_tot = guardrails.evaluate_order(
        requested_count=10,
        effective_cost=0.50,
        spread=0.02,
        quote_timestamp_ms=now_ms,
        now_ms=now_ms,
        current_total_exposure_usd=49.80,
    )
    assert not d5_tot.approved and "exposure_cap_exhausted" in d5_tot.reason

    d5_loss = guardrails.evaluate_order(
        requested_count=5,
        effective_cost=0.50,
        spread=0.02,
        quote_timestamp_ms=now_ms,
        now_ms=now_ms,
        realized_daily_pnl_usd=-15.00,
    )
    assert not d5_loss.approved and "daily_loss_cap_breached" in d5_loss.reason

    # Gate 6: Inference outage failsafe cancels open orders & blocks subsequent submissions
    async def _outage():
        broken_api = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(503, json={"error": "down"})),
            base_url="http://broken-api",
        )
        cancelled_calls.clear()
        async with KalshiClient(
            env="demo", api_key_id="k1", private_key_pem=ed_pem, transport=httpx.MockTransport(handler)
        ) as kc:
            res = await run_cycle(
                kalshi_client=kc,
                pricer=LadderPricer(),
                guardrails=guardrails,
                reconciler=SettlementReconciler(monitor),
                inference_url="http://broken-api",
                predict_requests=[],
                market_rungs_by_player_stat={},
                dry_run=False,
                inference_http_client=broken_api,
            )
            assert res["aborted_reason"].startswith("inference_drift_outage")
            assert res["cancelled_on_failsafe"] == ["open-1", "open-2"]
            assert seen_requests == [("DELETE", "/trade-api/v2/portfolio/events/orders")]
            assert guardrails.inference_failsafe_tripped is True
        await broken_api.aclose()

    asyncio.run(_outage())


# 6. End-to-End Closed-Loop: FastAPI /v1/predict + /v1/allocate -> Kalshi -> Fills/Settlements -> DriftMonitor
def test_end_to_end_closed_loop_kalshi_settlement_into_drift_monitor(tmp_path: Path):
    from src.serving.app import create_app

    _, ed_pem = _generate_ed25519_pem()
    monitor = DriftMonitor(
        db_url="sqlite:///:memory:",
        thresholds=DriftThresholds(min_settled_samples=1),
    )
    stub = _StaticPredictor(monitor, mu=29.0)
    app = create_app(predictor=stub)

    submitted_orders: List[Dict[str, Any]] = []
    fills_store: List[Dict[str, Any]] = []
    settlements_store: List[Dict[str, Any]] = []

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            body = json.loads(request.content.decode("utf-8"))
            order_id = f"kalshi-ord-{len(submitted_orders) + 1}"
            rec = {
                "order_id": order_id,
                "client_order_id": body["client_order_id"],
                "ticker": body["ticker"],
                "side": body["side"],
                "count": int(body["count"]),
                "price": float(
                    body.get("price") or body.get("yes_price_dollars") or body.get("no_price_dollars")
                ),
            }
            submitted_orders.append(rec)
            # Simulate immediate fill with +0.01 slippage relative to limit order price
            fills_store.append(
                {
                    "fill_id": f"fill-{len(submitted_orders)}",
                    "order_id": order_id,
                    "client_order_id": body["client_order_id"],
                    "ticker": body["ticker"],
                    "side": body["side"],
                    "count": int(body["count"]),
                    "yes_price_dollars": f"{rec['price'] + 0.01:.2f}",
                    "fee_paid": "0.05",
                    "created_time": "2026-11-26T01:00:00Z",
                }
            )
            return httpx.Response(201, json={"order": rec})

        if request.method == "GET" and request.url.path.endswith("/portfolio/fills"):
            return httpx.Response(200, json={"fills": fills_store})

        if request.method == "GET" and request.url.path.endswith("/portfolio/settlements"):
            return httpx.Response(200, json={"settlements": settlements_store})

        return httpx.Response(200, json={"orders": []})

    now_ms = int(time.time() * 1000)
    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1628983",
            "thresholds": [24.5],
            "features": _sample_feature_payload("1628983"),
        }
    ]
    rungs_map = {
        ("1628983", "pts"): [
            {
                "ticker": "KXNBAPTS-26NOV25-25",
                "threshold": 25,
                "team_id": 1610612760,
                "game_id": 22600100,
                "position": "G",
                "ewma_minutes": 34.0,
                "orderbook": {
                    "yes_bid_dollars": "0.40",
                    "yes_ask_dollars": "0.46",
                    "timestamp_ms": now_ms,
                },
            }
        ]
    }

    reconciler = SettlementReconciler(monitor)
    guardrails = RiskGuardrails(
        limits=RiskLimits(kill_switch_file=str(tmp_path / ".oms_kill_switch")),
        drift_monitor=monitor,
    )
    pricer = LadderPricer(min_edge_bps=300.0)

    async def _e2e():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(kalshi_handler),
            ) as kc:
                # Dry-run default does NOT hit POST /portfolio/orders
                dry_res = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    guardrails=guardrails,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    bankroll_usd=1000.0,
                    dry_run=True,
                    inference_http_client=api_client,
                )
                assert len(dry_res["orders_submitted"]) == 1
                assert dry_res["orders_submitted"][0]["dry_run"] is True
                assert len(submitted_orders) == 0

                # Live sandbox submission (--no-dry-run equivalent)
                live_res = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    guardrails=guardrails,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    bankroll_usd=1000.0,
                    dry_run=False,
                    inference_http_client=api_client,
                )
                assert len(live_res["orders_submitted"]) == 1
                cid = live_res["orders_submitted"][0]["client_order_id"]
                assert len(submitted_orders) == 1
                assert live_res["fills_sync"]["fills_inserted"] == 1

                order_rec = reconciler.get_order(cid)
                assert order_rec is not None
                assert order_rec["status"] == "filled"
                assert order_rec["filled_count"] == submitted_orders[0]["count"]
                assert order_rec["slippage"] == pytest.approx(0.01)

                # Simulate market settling YES (player scored 31 pts >= 25)
                settlements_store.append(
                    {
                        "ticker": "KXNBAPTS-26NOV25-25",
                        "market_result": "yes",
                        "settlement_value": 31.0,
                        "settled_time": "2026-11-26T04:00:00Z",
                    }
                )
                settle_res = await reconciler.sync_settlements(kc)
                assert settle_res["orders_settled"] == 1
                assert settle_res["drift_telemetry_settled"] == 1

                settled_rec = reconciler.get_order(cid)
                assert settled_rec["status"] == "settled"
                cnt = int(settled_rec["filled_count"])
                expected_pnl = (1.0 - float(settled_rec["avg_fill_price"])) * cnt - 0.05
                assert settled_rec["realized_pnl"] == pytest.approx(expected_pnl)

                drift_report = monitor.evaluate_drift()
                assert drift_report["settled_predictions"] == 1
                # prob_over=0.72, hit=True -> Brier = (0.72 - 1.0)^2 = 0.0784
                assert drift_report["calibration"]["brier_score"] == pytest.approx(
                    (0.72 - 1.0) ** 2, rel=1e-4
                )
                assert drift_report["calibration"]["ece"] is not None

    asyncio.run(_e2e())


# 7. Dynamic Balance Bankroll, Equity-Scaled RiskLimits & Micro-Account Rounding
def test_dynamic_bankroll_and_equity_scaled_risk_limits(tmp_path: Path):
    from src.serving.app import create_app

    # Verify RiskLimits scaling on $100, $10,000, and backward-compatible default
    lim_100 = RiskLimits.for_equity(100.0)
    assert lim_100.max_order_notional_usd == pytest.approx(3.00)
    assert lim_100.max_market_exposure_usd == pytest.approx(6.00)
    assert lim_100.max_total_exposure_usd == pytest.approx(35.00)
    assert lim_100.max_daily_loss_usd == pytest.approx(10.00)

    lim_10k = RiskLimits.for_equity(10000.0)
    assert lim_10k.max_order_notional_usd == pytest.approx(5.00)
    assert lim_10k.max_market_exposure_usd == pytest.approx(10.00)
    assert lim_10k.max_total_exposure_usd == pytest.approx(50.00)
    assert lim_10k.max_daily_loss_usd == pytest.approx(15.00)

    lim_def = RiskLimits()
    assert (lim_def.max_order_notional_usd, lim_def.max_market_exposure_usd) == (5.00, 10.00)

    cli_override = parse_args(["--once", "--bankroll-usd", "250.5"])
    assert cli_override.bankroll_usd == pytest.approx(250.5)

    # Dynamic $100 balance (10,000 cents) from /portfolio/balance drives /v1/allocate & RiskLimits
    _, ed_pem = _generate_ed25519_pem()
    monitor = DriftMonitor(db_url="sqlite:///:memory:")
    seen_alloc_bankroll: List[float] = []

    class _RecordingPredictor(_StaticPredictor):
        def allocate(self, req: Any) -> Dict[str, Any]:
            seen_alloc_bankroll.append(float(req.bankroll_usd))
            out = super().allocate(req)
            # Ask for 10 contracts ($4.10 notional > $3.00 cap at $100 equity -> capped to 7 = $2.87)
            out["dollar_stakes"] = [4.50 for _ in req.candidates]
            out["allocations"] = [4.50 / req.bankroll_usd for _ in req.candidates]
            return out

    app = create_app(predictor=_RecordingPredictor(monitor, mu=29.0))
    submitted: List[Dict[str, Any]] = []

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000})  # $100.00 in cents
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            body = json.loads(request.content.decode("utf-8"))
            submitted.append(body)
            return httpx.Response(
                201,
                json={"order": {"order_id": "ord-100", "client_order_id": body["client_order_id"]}},
            )
        return httpx.Response(200, json={"orders": [], "fills": [], "settlements": []})

    now_ms = int(time.time() * 1000)
    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1628983",
            "thresholds": [24.5],
            "features": _sample_feature_payload("1628983"),
        }
    ]
    rungs_map = {
        ("1628983", "pts"): [
            {
                "ticker": "KX-DYN-100",
                "threshold": 25,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
            }
        ]
    }
    reconciler = SettlementReconciler(monitor)
    pricer = LadderPricer(min_edge_bps=300.0)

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
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    bankroll_usd=None,
                    dry_run=False,
                    inference_http_client=api_client,
                )

    res = asyncio.run(_run())
    assert res["bankroll_usd"] == pytest.approx(100.0)
    assert seen_alloc_bankroll == [100.0]
    assert res["risk_limits"] == {
        "max_order_notional_usd": 3.00,
        "max_market_exposure_usd": 6.00,
        "max_total_exposure_usd": 35.00,
        "max_daily_loss_usd": 10.00,
    }
    assert len(submitted) == 1
    # 0.41 * 7 = $2.87 <= $3.00 max_order_notional_usd (8 would be $3.28 > $3.00)
    assert int(submitted[0]["count"]) == 7
    assert int(submitted[0]["count"]) * 0.41 <= 3.00


def test_micro_account_contract_quantization_half_up_and_dust_rejection():
    from src.serving.app import create_app

    _, ed_pem = _generate_ed25519_pem()
    monitor = DriftMonitor(db_url="sqlite:///:memory:")
    now_ms = int(time.time() * 1000)

    pricer = LadderPricer(min_edge_bps=300.0, round_half_up_min_contract=True)
    cands = pricer.select_optimal_rungs(
        player_id="1628983",
        stat_key="pts",
        mu=28.0,
        alpha_disp=0.10,
        zero_inflation_prob=0.01,
        rungs=[
            {
                "ticker": "KX-HALFUP",
                "threshold": 25,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.46", "timestamp_ms": now_ms},
            },
            {
                "ticker": "KX-DUST",
                "threshold": 35,
                "orderbook": {"yes_bid_dollars": "0.70", "yes_ask_dollars": "0.72", "timestamp_ms": now_ms},
            },
        ],
    )
    by_ticker = {c.ticker: c for c in cands}

    class _CustomStakePredictor(_StaticPredictor):
        def allocate(self, req: Any) -> Dict[str, Any]:
            out = super().allocate(req)
            # KX-HALFUP cost=0.41 -> stake=$0.25 (>= 0.5*0.41 = $0.205) -> rounds up to 1
            # KX-DUST cost=0.29 -> stake=$0.10 (< 0.5*0.29 = $0.145) -> dust rejected (0)
            stakes = []
            for c in req.candidates:
                if c.leg_id == "KX-HALFUP":
                    stakes.append(0.25)
                else:
                    stakes.append(0.10)
            out["dollar_stakes"] = stakes
            out["allocations"] = [s / req.bankroll_usd for s in stakes]
            return out

    app = create_app(predictor=_CustomStakePredictor(monitor, mu=28.0))

    async def _alloc():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            return await pricer.size_with_allocator(
                cands,
                inference_url="http://test",
                bankroll_usd=100.0,
                http_client=api_client,
            )

    asyncio.run(_alloc())
    assert by_ticker["KX-HALFUP"].recommended_count == 1
    assert by_ticker["KX-DUST"].recommended_count == 0


# 8. Market Discovery, Real Orderbook_fp Parsing & End-to-End Async Main Discovery Wiring
def test_discovery_parse_four_series_and_orderbook_fp():
    from src.oms.ladder_pricer import parse_orderbook_quotes
    from src.oms.market_discovery import KalshiNBADiscovery, parse_kalshi_nba_market

    # Verify V2 ascending orderbook_fp picks best YES bid (0.13) & derives YES ask (0.86)
    yb, ya, nb, na, _ = parse_orderbook_quotes(
        {
            "orderbook_fp": {
                "no_dollars": [["0.1400", "2.00"]],
                "yes_dollars": [["0.0100", "440.00"], ["0.1300", "2.00"]],
            }
        }
    )
    assert yb == pytest.approx(0.13)
    assert ya == pytest.approx(0.86)
    assert nb == pytest.approx(0.14)
    assert na == pytest.approx(0.87)

    sample_markets = [
        {
            "ticker": "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-20",
            "title": "Bilal Coulibaly: 20+ points",
            "yes_sub_title": "Bilal Coulibaly: 20+",
            "floor_strike": 19.5,
            "expected_expiration_time": "2026-11-29T04:00:00Z",
            "yes_bid_dollars": "0.1300",
            "yes_ask_dollars": "0.8600",
        },
        {
            "ticker": "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-15",
            "title": "Bilal Coulibaly: 15+ points",
            "yes_sub_title": "Bilal Coulibaly: 15+",
            "floor_strike": 14.5,
            "expected_expiration_time": "2026-11-29T04:00:00Z",
            "yes_bid_dollars": "0.4000",
            "yes_ask_dollars": "0.4600",
        },
        {
            "ticker": "KXNBAREB-26NOV28ORLWAS-ORLGBITADZE35-14",
            "title": "Goga Bitadze: 14+ rebounds",
            "yes_sub_title": "Goga Bitadze: 14+",
            "floor_strike": 13.5,
            "expected_expiration_time": "2026-11-29T04:00:00Z",
            "yes_bid_dollars": "0.1200",
            "yes_ask_dollars": "0.8600",
        },
        {
            "ticker": "KXNBAAST-26NOV28ORLWAS-ORLWCARTER34-8",
            "title": "Wendell Carter Jr.: 8+ assists",
            "yes_sub_title": "Wendell Carter Jr.: 8+",
            "floor_strike": 7.5,
            "expected_expiration_time": "2026-11-29T04:00:00Z",
            "yes_bid_dollars": "0.1000",
            "yes_ask_dollars": "0.8000",
        },
        {
            "ticker": "KXNBA3PT-26NOV28ORLWAS-WASBCOULIBALY0-5",
            "title": "Bilal Coulibaly: 5+ threes",
            "yes_sub_title": "Bilal Coulibaly: 5+",
            "floor_strike": 4.5,
            "expected_expiration_time": "2026-11-29T04:00:00Z",
            "yes_bid_dollars": "0.0200",
            "yes_ask_dollars": "0.9500",
        },
    ]

    parsed = [parse_kalshi_nba_market(m) for m in sample_markets]
    assert all(p is not None for p in parsed)
    assert [p.stat_target for p in parsed] == ["pts", "pts", "reb", "ast", "fg3m"]
    assert [p.threshold for p in parsed] == [20, 15, 14, 8, 5]
    assert parsed[0].player_team_abbr == "WAS"
    assert parsed[0].opponent_team_abbr == "ORL"
    assert parsed[0].is_home_game == 1.0
    assert parsed[3].player_clean_name == "wendellcarter"
    assert parsed[3].player_team_abbr == "ORL"
    assert parsed[3].is_home_game == 0.0

    # Check CLI parser defaults for discovery args
    cli_def = parse_args(["--once"])
    assert "KXNBAPTS" in cli_def.series and "KXNBA3PT" in cli_def.series
    assert cli_def.max_ladders == 25
    assert cli_def.skip_discovery is False
    assert isinstance(KalshiNBADiscovery.__name__, str)


def test_discovery_skips_unmatched_and_wires_async_main_e2e():
    from datetime import datetime, timedelta, timezone
    import pandas as pd
    from src.oms.market_discovery import KalshiNBADiscovery
    from src.oms.runner import async_main
    from src.serving.app import create_app

    future_exp_iso = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ")

    _, ed_pem = _generate_ed25519_pem()
    monitor = DriftMonitor(db_url="sqlite:///:memory:")
    app = create_app(predictor=_StaticPredictor(monitor, mu=29.0))

    def _hist_loader(pid: str, cutoff_iso: str) -> pd.DataFrame:
        if pid == "1641731":
            # Valid 5-game PIT history strictly prior to cutoff
            return pd.DataFrame(
                [
                    {
                        "game_id": 100 + i,
                        "start_time": f"2026-11-{10 + i:02d}T00:00:00Z",
                        "season": "2026-27",
                        "home_team_id": 27,
                        "away_team_id": 22,
                        "minutes_played": 33.0,
                        "points": 20.0 + i,
                        "rebounds": 5.0,
                        "assists": 4.0,
                        "turnovers": 2.0,
                        "steals": 1.0,
                        "blocks": 1.0,
                        "three_pointers_made": 2.0,
                        "field_goals_attempted": 15.0,
                        "free_throws_attempted": 4.0,
                        "plus_minus": 3.0,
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
        # Insufficient history (only 1 game < min_history_games=3) -> skipped as missing_features
        return pd.DataFrame(
            [
                {
                    "game_id": 201,
                    "start_time": "2026-11-10T00:00:00Z",
                    "season": "2026-27",
                    "home_team_id": 22,
                    "away_team_id": 27,
                    "minutes_played": 12.0,
                    "points": 6.0,
                    "rebounds": 2.0,
                    "assists": 1.0,
                    "turnovers": 1.0,
                    "field_goals_attempted": 5.0,
                    "free_throws_attempted": 2.0,
                }
            ]
        )

    discovery = KalshiNBADiscovery(
        min_history_games=3,
        player_lookup={
            "bilalcoulibaly": {
                "player_id": "1641731",
                "full_name": "Bilal Coulibaly",
                "team_abbrev": "WAS",
                "position": "SG",
                "team_id": 27,
            },
            "gogabitadze": {
                "player_id": "1629048",
                "full_name": "Goga Bitadze",
                "team_abbrev": "ORL",
                "position": "C",
                "team_id": 22,
            },
        },
        team_lookup={"WAS": 27, "ORL": 22},
        history_loader=_hist_loader,
        matchup_loader=lambda tid, oid, pos, cutoff: {
            "opp_def_rating": 114.0,
            "opp_pace_factor": 100.5,
            "opp_pos_pts_allowed": 22.5,
            "pace_differential": 1.2,
        },
    )

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000})
        if request.method == "GET" and request.url.path.endswith("/markets"):
            series = request.url.params.get("series_ticker")
            cursor = request.url.params.get("cursor")
            if series == "KXNBAPTS" and not cursor:
                return httpx.Response(
                    200,
                    json={
                        "markets": [
                            {
                                "ticker": "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-25",
                                "title": "Bilal Coulibaly: 25+ points",
                                "yes_sub_title": "Bilal Coulibaly: 25+",
                                "floor_strike": 24.5,
                                "expected_expiration_time": future_exp_iso,
                                "yes_bid_dollars": "0.4000",
                                "yes_ask_dollars": "0.4600",
                            },
                            {
                                # Unmatched rookie must be skipped cleanly without fabricating features
                                "ticker": "KXNBAPTS-26NOV28BKNCHA-CHASJAMES4-15",
                                "title": "Sion James: 15+ points",
                                "yes_sub_title": "Sion James: 15+",
                                "floor_strike": 14.5,
                                "expected_expiration_time": future_exp_iso,
                                "yes_bid_dollars": "0.4000",
                                "yes_ask_dollars": "0.4600",
                            },
                        ],
                        "cursor": "page-2",
                    },
                )
            if series == "KXNBAPTS" and cursor == "page-2":
                return httpx.Response(
                    200,
                    json={
                        "markets": [
                            {
                                # Short-history player -> skipped as missing_features
                                "ticker": "KXNBAPTS-26NOV28ORLWAS-ORLGBITADZE35-10",
                                "title": "Goga Bitadze: 10+ points",
                                "yes_sub_title": "Goga Bitadze: 10+",
                                "floor_strike": 9.5,
                                "expected_expiration_time": future_exp_iso,
                                "yes_bid_dollars": "0.4000",
                                "yes_ask_dollars": "0.4600",
                            }
                        ],
                        "cursor": "",
                    },
                )
            return httpx.Response(200, json={"markets": []})
        if request.method == "GET" and "/orderbook" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "orderbook_fp": {
                        "yes_dollars": [["0.1000", "20.00"], ["0.4000", "5.00"]],
                        "no_dollars": [["0.5400", "5.00"]],
                    }
                },
            )
        if request.method == "POST":
            raise AssertionError("dry_run=True must never submit live orders")
        return httpx.Response(200, json={"orders": [], "fills": [], "settlements": []})

    args = parse_args(["--env", "demo", "--dry-run", "--once", "--series", "KXNBAPTS", "--max-ladders", "10"])

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(kalshi_handler),
            ) as kc:
                return await async_main(
                    args,
                    kalshi_client=kc,
                    discovery=discovery,
                    inference_http_client=api_client,
                    drift_monitor=monitor,
                    auto_report_path=None,
                    auto_json_report_path=None,
                )

    res = asyncio.run(_run())
    assert res is not None
    assert res["discovery"] == {
        "markets_scanned": 3,
        "markets_parsed": 3,
        "ladders_grouped": 3,
        "ladders_hydrated": 1,
        "rungs_hydrated": 1,
        "unmatched_players": 1,
        "missing_features": 1,
        "skipped_in_play_or_imminent": 0,
        "skipped_injured_players": 0,
        "failed_ladders": 0,
        "latest_db_game_date": None,
        "data_staleness_days": None,
        "stale_db_blocked": False,
    }
    assert res["bankroll_usd"] == pytest.approx(100.0)
    assert len(res["predicted_edges"]) == 1
    assert res["predicted_edges"][0]["ticker"] == "KXNBAPTS-26NOV28ORLWAS-WASBCOULIBALY0-25"
    assert len(res["orders_submitted"]) == 1
    assert res["orders_submitted"][0]["dry_run"] is True


# 9. Pre-Allocation Quote Filtering, Probability Clamping & 4xx vs 5xx Failsafe Separation
def test_prefilter_illiquid_quotes_and_extreme_tail_probs_over_real_allocate(tmp_path: Path):
    from src.oms.ladder_pricer import LadderRungCandidate
    from src.serving.app import create_app
    from src.serving.predictor import InferencePredictor

    _, ed_pem = _generate_ed25519_pem()
    monitor = DriftMonitor(db_url="sqlite:///:memory:")
    real_predictor = InferencePredictor(
        drift_monitor=monitor,
        auto_connect_redis=False,
        log_predictions=False,
    )
    app = create_app(predictor=real_predictor)
    reconciler = SettlementReconciler(monitor)
    guardrails = RiskGuardrails(
        limits=RiskLimits(kill_switch_file=str(tmp_path / ".oms_kill_switch")),
        drift_monitor=monitor,
    )
    pricer = LadderPricer(min_edge_bps=300.0)
    now_ms = int(time.time() * 1000)

    # Verify size_with_allocator clamps extreme tail probabilities (0.0, 1.0) & odds against real AllocateRequest
    extreme_cands = [
        LadderRungCandidate(
            ticker="KX-EXTREME-ZERO",
            player_id="1641731",
            stat_key="pts",
            threshold=25,
            side="bid",
            execution_mode="taker",
            time_in_force="immediate_or_cancel",
            post_only=False,
            order_price=0.50,
            effective_cost=0.50,
            unit_fee=0.02,
            model_prob=0.0,
            yes_prob=0.0,
            ev_edge=0.25,
            spread=0.04,
            quote_timestamp_ms=now_ms,
        ),
        LadderRungCandidate(
            ticker="KX-EXTREME-ONE",
            player_id="1641731",
            stat_key="pts",
            threshold=10,
            side="bid",
            execution_mode="taker",
            time_in_force="immediate_or_cancel",
            post_only=False,
            order_price=0.01,
            effective_cost=0.01,
            unit_fee=0.01,
            model_prob=1.0,
            yes_prob=1.0,
            ev_edge=0.98,  # 0.98 / 0.02 = 49.0 -> must clamp <= 10.0!
            spread=0.02,
            quote_timestamp_ms=now_ms,
        ),
    ]

    async def _test_extreme():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            return await pricer.size_with_allocator(
                extreme_cands,
                inference_url="http://test",
                bankroll_usd=100.0,
                http_client=api_client,
            )

    sized_extreme = asyncio.run(_test_extreme())
    assert len(sized_extreme) == 2

    # Verify check_quote_quality blocks wide spread (0.88) & extreme price (0.01) pre-/v1/allocate
    class _DualRunPredictor(InferencePredictor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.allocate_legs_seen: List[str] = []

        def allocate(self, req: Any) -> Any:
            self.allocate_legs_seen.extend(c.leg_id or "" for c in req.candidates)
            return super().allocate(req)

    rec_predictor = _DualRunPredictor(
        drift_monitor=monitor,
        auto_connect_redis=False,
        log_predictions=False,
    )
    rec_app = create_app(predictor=rec_predictor)

    predict_requests = [
        {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "league": "NBA",
            "stat": "pts",
            "player_id": "1641731",
            "thresholds": [14.5, 29.5],
            "features": _sample_feature_payload("1641731"),
        }
    ]
    rungs_map = {
        ("1641731", "pts"): [
            {
                # Illiquid wide spread 0.88 (0.04 bid / 0.92 ask) -> must be rejected BEFORE /v1/allocate
                "ticker": "KX-WIDE-SPREAD",
                "threshold": 15,
                "team_id": 27,
                "game_id": 22600200,
                "position": "SG",
                "ewma_minutes": 34.0,
                "orderbook": {"yes_bid_dollars": "0.04", "yes_ask_dollars": "0.92", "timestamp_ms": now_ms},
            },
            {
                # Valid tight spread 0.05 (0.35 bid / 0.40 ask) -> survives pre-filter & sizes via /v1/allocate
                "ticker": "KX-TIGHT-OK",
                "threshold": 20,
                "team_id": 27,
                "game_id": 22600200,
                "position": "SG",
                "ewma_minutes": 34.0,
                "orderbook": {"yes_bid_dollars": "0.35", "yes_ask_dollars": "0.40", "timestamp_ms": now_ms},
            },
        ]
    }

    async def _run_cycle_test():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=rec_app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=ed_pem,
                transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"orders": [], "fills": [], "settlements": []})),
            ) as kc:
                res_mixed = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    guardrails=guardrails,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    bankroll_usd=100.0,
                    dry_run=True,
                    inference_http_client=api_client,
                )
                legs_mixed = list(rec_predictor.allocate_legs_seen)
                # Also verify 0 surviving candidates skips /v1/allocate cleanly
                rec_predictor.allocate_legs_seen.clear()
                res_none = await run_cycle(
                    kalshi_client=kc,
                    pricer=pricer,
                    guardrails=guardrails,
                    reconciler=reconciler,
                    inference_url="http://test",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat={
                        ("1641731", "pts"): [rungs_map[("1641731", "pts")][0]]
                    },
                    bankroll_usd=100.0,
                    dry_run=True,
                    inference_http_client=api_client,
                )
                return res_mixed, legs_mixed, res_none

    res_mixed, legs_mixed, res_none = asyncio.run(_run_cycle_test())
    blocked_reasons = {b["ticker"]: b["reason"] for b in res_mixed["orders_blocked"]}
    assert "KX-WIDE-SPREAD" in blocked_reasons
    assert "spread_too_wide" in blocked_reasons["KX-WIDE-SPREAD"]
    assert "KX-WIDE-SPREAD" not in legs_mixed
    assert "KX-TIGHT-OK" in legs_mixed
    assert res_mixed.get("aborted_reason") is None
    assert rec_predictor.allocate_legs_seen == []
    assert res_none["orders_submitted"] == []
    assert res_none.get("aborted_reason") is None


def test_allocate_422_does_not_cancel_orders_while_503_does(caplog, tmp_path: Path):
    import logging

    _, ed_pem = _generate_ed25519_pem()
    monitor = DriftMonitor(db_url="sqlite:///:memory:")
    reconciler = SettlementReconciler(monitor)
    pricer = LadderPricer(min_edge_bps=300.0)
    now_ms = int(time.time() * 1000)

    cancel_calls: List[str] = []

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path.endswith("/portfolio/events/orders"):
            cancel_calls.append("atomic_cancel_all")
            return httpx.Response(200, json={"orders": [{"order_id": "open-1"}]})
        return httpx.Response(200, json={"orders": [], "fills": [], "settlements": []})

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
                "ticker": "KX-ERR-TEST",
                "threshold": 25,
                "orderbook": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.44", "timestamp_ms": now_ms},
            }
        ]
    }

    def _make_api(alloc_status: int) -> httpx.AsyncClient:
        def api_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/drift":
                return httpx.Response(200, json={"action": "HEALTHY", "fallback_active": False})
            if request.url.path == "/v1/predict":
                return httpx.Response(
                    200,
                    json={
                        "schema_version": FEATURE_SCHEMA_VERSION,
                        "model_version": "test_v1",
                        "predictions": [
                            {
                                "prediction_id": "p-err",
                                "player_id": "1641731",
                                "stat": "pts",
                                "zinb": {"mu": 28.0, "alpha_disp": 0.1, "zero_inflation_prob": 0.01, "n_nb": 10.0},
                            }
                        ],
                    },
                )
            if request.url.path == "/v1/allocate":
                if alloc_status == 422:
                    return httpx.Response(422, json={"error": "validation_error", "detail": "synthetic_422_detail"})
                return httpx.Response(503, json={"error": "backend_unavailable"})
            return httpx.Response(404)

        return httpx.AsyncClient(transport=httpx.MockTransport(api_handler), base_url="http://mock-api")

    async def _run(alloc_status: int, guardrails: RiskGuardrails):
        api_client = _make_api(alloc_status)
        try:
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
                    inference_url="http://mock-api",
                    predict_requests=predict_requests,
                    market_rungs_by_player_stat=rungs_map,
                    bankroll_usd=100.0,
                    dry_run=False,
                    inference_http_client=api_client,
                )
        finally:
            await api_client.aclose()

    g422 = RiskGuardrails(limits=RiskLimits(kill_switch_file=str(tmp_path / ".ks")), drift_monitor=monitor)
    with caplog.at_level(logging.ERROR):
        res_422 = asyncio.run(_run(422, g422))
    assert cancel_calls == []
    assert g422.inference_failsafe_tripped is False
    assert res_422["cancelled_on_failsafe"] == []
    assert res_422["aborted_reason"].startswith("inference_allocate_client_error:422:")
    assert "synthetic_422_detail" in caplog.text

    g503 = RiskGuardrails(limits=RiskLimits(kill_switch_file=str(tmp_path / ".ks")), drift_monitor=monitor)
    res_503 = asyncio.run(_run(503, g503))
    assert cancel_calls == ["atomic_cancel_all"]
    assert g503.inference_failsafe_tripped is True
    assert res_503["cancelled_on_failsafe"] == ["open-1"]
    assert res_503["aborted_reason"].startswith("inference_allocate_outage:")



