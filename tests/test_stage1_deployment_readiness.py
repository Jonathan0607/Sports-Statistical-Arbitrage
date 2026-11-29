"""Offline tests for Stage 1 live deployment readiness: shutdown, injury gating, preflight & 2026-27 sync."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pandas as pd
import pytest
import sqlalchemy
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.preflight_deploy import (
    check_data_freshness,
    check_env_and_keys,
    check_kalshi_auth_and_kill_switch,
    check_registry_and_reference,
    check_serving_and_drift,
    format_preflight_table,
    run_preflight,
)
from scripts.rebuild_reference_stats import resolve_reference_seasons
from scripts.sync_daily_nba import resolve_sync_seasons
from scrapers.backfill_tracking_data import get_default_nba_seasons as tracking_default_seasons
from scrapers.fetch_recent_logs import (
    get_default_nba_seasons as logs_default_seasons,
    normalize_nba_team_abbrev,
)
from src.drift_monitor import DEFAULT_MONITORED_FEATURES, DriftMonitor
from src.feature_contract import FEATURE_SCHEMA_VERSION
from src.oms.injury_feed import NBAInjuryFeed, normalize_injury_status, parse_injury_payload
from src.oms.kalshi_client import KalshiClient
from src.oms.market_discovery import KalshiNBADiscovery
from src.oms.reconciler import SettlementReconciler
from src.oms.risk_guardrails import RiskGuardrails
from src.oms.runner import async_main, parse_args


def _write_ed25519_key(path: Path, mode: int = 0o600) -> bytes:
    priv = ed25519.Ed25519PrivateKey.generate()
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    path.write_bytes(pem)
    os.chmod(path, mode)
    return pem


def _sample_history_df(n: int = 12) -> pd.DataFrame:
    base = datetime(2026, 11, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        rows.append(
            {
                "game_id": 22600001 + i,
                "start_time": (base + timedelta(days=i)).isoformat(),
                "season": "2026-27",
                "home_team_id": 27,
                "away_team_id": 22,
                "team_id": 27,
                "opponent_team_id": 22,
                "minutes_played": 33.0,
                "points": 22.0 + (i % 5),
                "rebounds": 6.0,
                "assists": 4.0,
                "turnovers": 2.0,
                "steals": 1.0,
                "blocks": 0.5,
                "three_pointers_made": 2.0,
                "field_goals_attempted": 16.0,
                "free_throws_attempted": 4.0,
                "plus_minus": 3.0,
                "usage_rate": 0.24,
                "potential_assists": 7.0,
                "touches": 52.0,
                "passes_made": 34.0,
                "time_of_possession_sec": 210.0,
                "avg_defender_distance_ft": 4.2,
                "shorthanded_points": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _make_stub_inference_app(model_prob: float = 0.78, mu: float = 30.0) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health():
        return {
            "status": "healthy",
            "redis_connected": True,
            "cpp_eigen_available": True,
            "drift_status": "HEALTHY",
            "fallback_active": False,
            "model_version": "v-stage1-test",
            "loaded_targets": ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov"],
        }

    @app.get("/v1/drift")
    def drift():
        return {"action": "HEALTHY", "fallback_active": False}

    @app.post("/v1/predict")
    def predict(body: Dict[str, Any]):
        preds = []
        for idx, req in enumerate(body["requests"]):
            preds.append(
                {
                    "prediction_id": f"pred-{idx}",
                    "player_id": str(req["player_id"]),
                    "stat": req["stat"],
                    "league": "NBA",
                    "schema_version": FEATURE_SCHEMA_VERSION,
                    "predicted_mean": mu,
                    "residual": 0.0,
                    "xgb_residual": 0.0,
                    "lgb_residual": 0.0,
                    "ewma_baseline": mu - 1.0,
                    "zinb": {"mu": mu, "alpha_disp": 0.05, "zero_inflation_prob": 0.0, "n_nb": 20.0},
                    "survival_probabilities": [
                        {"threshold": float(t), "prob_over": model_prob, "prob_under": 1.0 - model_prob}
                        for t in req.get("thresholds", [])
                    ],
                }
            )
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "model_version": "v-stage1-test",
            "predictions": preds,
            "latency_ms": 0.9,
            "fallback_active": False,
        }

    @app.post("/v1/allocate")
    def allocate(body: Dict[str, Any]):
        bankroll = float(body.get("bankroll_usd", 100.0))
        allocs = [0.05 for _ in body["candidates"]]
        dollar_stakes = [round(0.05 * bankroll, 4) for _ in body["candidates"]]
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "solver_backend": "cpp_eigen_colpiv_qr",
            "allocations": allocs,
            "dollar_stakes": dollar_stakes,
            "total_recommended_stake": sum(dollar_stakes),
        }

    return app


def test_graceful_shutdown_sigterm_cancels_open_orders(tmp_path: Path):
    """SIGTERM during polling waits cleanly finishes and cancels resting live demo orders."""
    pem = _write_ed25519_key(tmp_path / "outside.pem")
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path / 'drift.db'}")
    app = _make_stub_inference_app(model_prob=0.78)
    future_exp = (datetime.now(timezone.utc) + timedelta(hours=8)).isoformat()
    submitted_orders: List[str] = []
    cancel_all_calls: List[str] = []
    order_submitted_evt = asyncio.Event()

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 50000})
        if request.method == "GET" and request.url.path.endswith("/markets"):
            series = request.url.params.get("series_ticker")
            if series == "KXNBAPTS":
                return httpx.Response(
                    200,
                    json={
                        "markets": [
                            {
                                "ticker": "KXNBAPTS-26NOV29ORLWAS-WASBCOULIBALY0-25",
                                "title": "Bilal Coulibaly: 25+ points",
                                "floor_strike": 24.5,
                                "expected_expiration_time": future_exp,
                                "yes_bid_dollars": "0.4000",
                                "yes_ask_dollars": "0.4500",
                            }
                        ],
                        "cursor": "",
                    },
                )
            return httpx.Response(200, json={"markets": []})
        if request.method == "GET" and "/orderbook" in request.url.path:
            return httpx.Response(
                200,
                json={"orderbook_fp": {"yes_dollars": [["0.4000", "20.00"]], "no_dollars": [["0.5500", "20.00"]]}},
            )
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            oid = f"k-ord-{len(submitted_orders) + 1}"
            submitted_orders.append(oid)
            order_submitted_evt.set()
            return httpx.Response(
                200,
                json={
                    "order": {
                        "order_id": oid,
                        "status": "resting",
                        "fill_count": 0,
                        "remaining_count": 5,
                    }
                },
            )
        if request.method == "DELETE" and request.url.path.endswith("/portfolio/events/orders"):
            cancel_all_calls.append("called")
            return httpx.Response(
                200, json={"orders": [{"order_id": oid} for oid in submitted_orders]}
            )
        if request.method == "GET" and request.url.path.endswith("/portfolio/orders"):
            return httpx.Response(200, json={"orders": []})
        return httpx.Response(200, json={"fills": [], "settlements": []})

    discovery = KalshiNBADiscovery(
        player_lookup={"bilalcoulibaly": {"player_id": "1641731", "position": "SG", "team_id": 27}},
        team_lookup={"WAS": 27, "ORL": 22},
        history_loader=lambda pid, cutoff: _sample_history_df(12),
        matchup_loader=lambda tid, oid, pos, cutoff: {
            "opp_def_rating": 114.0,
            "opp_pace_factor": 100.5,
            "opp_pos_pts_allowed": 22.0,
            "pace_differential": 0.5,
        },
        injury_loader=lambda: {},
    )
    args = parse_args(
        ["--env", "demo", "--no-dry-run", "--series", "KXNBAPTS", "--poll-interval", "30", "--max-ladders", "5"]
    )

    async def _run():
        async def _send_sigterm():
            try:
                await asyncio.wait_for(order_submitted_evt.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass
            await asyncio.sleep(0.05)
            os.kill(os.getpid(), signal.SIGTERM)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="00000000-0000-4000-8000-000000000001",
                private_key_pem=pem,
                transport=httpx.MockTransport(kalshi_handler),
            ) as kc:
                killer = asyncio.create_task(_send_sigterm())
                try:
                    return await async_main(
                        args,
                        kalshi_client=kc,
                        discovery=discovery,
                        inference_http_client=api_client,
                        drift_monitor=monitor,
                        auto_report_path=None,
                        auto_json_report_path=None,
                    )
                finally:
                    await killer

    res = asyncio.run(_run())
    assert res is not None
    assert len(submitted_orders) >= 1
    assert cancel_all_calls == ["called"]
    assert res["cancelled_on_shutdown"] == submitted_orders

    rec = SettlementReconciler(drift_monitor=monitor)
    row = rec.get_order(res["orders_submitted"][0]["client_order_id"])
    assert row is not None
    assert row["status"] == "cancelled"
    assert row["rejection_reason"] == "graceful_shutdown"


def test_graceful_shutdown_dry_run_never_cancels_orders(tmp_path: Path):
    """Dry-run mode must never send live DELETE cancel requests on shutdown."""
    pem = _write_ed25519_key(tmp_path / "outside.pem")
    monitor = DriftMonitor(db_url=f"sqlite:///{tmp_path / 'drift_dry.db'}")
    app = _make_stub_inference_app()
    delete_calls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            delete_calls.append(str(request.url))
            return httpx.Response(200, json={"cancelled_order_ids": []})
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000})
        return httpx.Response(200, json={"markets": [], "orders": [], "fills": [], "settlements": []})

    args = parse_args(["--env", "demo", "--dry-run", "--skip-discovery", "--poll-interval", "30"])
    stop_event = asyncio.Event()

    async def _run():
        stop_event.set()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api_client:
            async with KalshiClient(
                env="demo",
                api_key_id="k1",
                private_key_pem=pem,
                transport=httpx.MockTransport(handler),
            ) as kc:
                return await async_main(
                    args,
                    kalshi_client=kc,
                    inference_http_client=api_client,
                    drift_monitor=monitor,
                    auto_report_path=None,
                    auto_json_report_path=None,
                    shutdown_event=stop_event,
                )

    asyncio.run(_run())
    assert delete_calls == []


def test_injury_feed_parsing_caching_and_offline_guard():
    """Verifies ESPN/flat injury parsing, normalization, TTL caching, and offline guard."""
    espn_payload = {
        "injuries": [
            {
                "team": {"abbreviation": "WSH"},
                "injuries": [
                    {"athlete": {"displayName": "Jordan Poole"}, "status": "Out", "usage_rate": 0.28},
                    {"athlete": {"displayName": "Kyle Kuzma"}, "type": {"abbreviation": "D"}},
                    {"athlete": {"displayName": "Bilal Coulibaly"}, "status": "Questionable"},
                ],
            }
        ]
    }
    parsed = parse_injury_payload(espn_payload)
    assert parsed["jordanpoole"]["team_abbrev"] == "WAS"
    assert parsed["jordanpoole"]["status"] == "OUT"
    assert parsed["jordanpoole"]["usage_rate"] == pytest.approx(0.28)
    assert parsed["kylekuzma"]["status"] == "DOUBTFUL"
    assert parsed["bilalcoulibaly"]["status"] == "QUESTIONABLE"
    assert normalize_injury_status("Game Time Decision") == "QUESTIONABLE"
    assert normalize_injury_status("Suspended") == "OUT"

    # Without explicit transport inside pytest, NBAInjuryFeed degrades to {} offline
    assert asyncio.run(NBAInjuryFeed().fetch_injuries()) == {}

    # With MockTransport: first fetches cleanly, caches within TTL, and falls back on 503
    calls = {"n": 0}

    def transport_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json=espn_payload)
        return httpx.Response(503)

    feed = NBAInjuryFeed(ttl_seconds=60.0, transport=httpx.MockTransport(transport_handler))
    first = asyncio.run(feed.fetch_injuries())
    second = asyncio.run(feed.fetch_injuries())
    forced = asyncio.run(feed.fetch_injuries(force_refresh=True))
    assert calls["n"] == 2
    assert "jordanpoole" in first
    assert second == first
    assert forced == first


def test_discovery_blocks_injured_players_and_flows_vacated_usage():
    """OUT/DOUBTFUL targets are skipped; active teammate receives teammate vacated_usage in FeaturePayload."""
    future_exp = (datetime.now(timezone.utc) + timedelta(hours=8)).isoformat()

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/markets"):
            if request.url.params.get("series_ticker") == "KXNBAPTS":
                return httpx.Response(
                    200,
                    json={
                        "markets": [
                            {
                                "ticker": "KXNBAPTS-26NOV29ORLWAS-WASJPOOLE13-20",
                                "title": "Jordan Poole: 20+ points",
                                "floor_strike": 19.5,
                                "expected_expiration_time": future_exp,
                                "yes_bid_dollars": "0.4200",
                                "yes_ask_dollars": "0.4600",
                            },
                            {
                                "ticker": "KXNBAPTS-26NOV29ORLWAS-WASKKUZMA0-20",
                                "title": "Kyle Kuzma: 20+ points",
                                "floor_strike": 19.5,
                                "expected_expiration_time": future_exp,
                                "yes_bid_dollars": "0.4200",
                                "yes_ask_dollars": "0.4600",
                            },
                            {
                                "ticker": "KXNBAPTS-26NOV29ORLWAS-WASBCOULIBALY0-15",
                                "title": "Bilal Coulibaly: 15+ points",
                                "floor_strike": 14.5,
                                "expected_expiration_time": future_exp,
                                "yes_bid_dollars": "0.4200",
                                "yes_ask_dollars": "0.4600",
                            },
                        ],
                        "cursor": "",
                    },
                )
            return httpx.Response(200, json={"markets": []})
        if request.method == "GET" and "/orderbook" in request.url.path:
            return httpx.Response(
                200,
                json={"orderbook_fp": {"yes_dollars": [["0.4200", "15.00"]], "no_dollars": [["0.5400", "15.00"]]}},
            )
        return httpx.Response(200, json={})

    discovery = KalshiNBADiscovery(
        player_lookup={
            "jordanpoole": {"player_id": "1629673", "position": "PG", "team_id": 27, "team_abbrev": "WAS"},
            "kylekuzma": {"player_id": "1628398", "position": "PF", "team_id": 27, "team_abbrev": "WAS"},
            "bilalcoulibaly": {"player_id": "1641731", "position": "SG", "team_id": 27, "team_abbrev": "WAS"},
        },
        team_lookup={"WAS": 27, "ORL": 22},
        history_loader=lambda pid, cutoff: _sample_history_df(12),
        matchup_loader=lambda tid, oid, pos, cutoff: {
            "opp_def_rating": 114.0,
            "opp_pace_factor": 100.5,
            "opp_pos_pts_allowed": 22.0,
            "pace_differential": 0.5,
        },
        injury_loader=lambda: {
            "jordanpoole": {"status": "OUT", "team_abbrev": "WAS", "usage_rate": 0.29},
            "kylekuzma": {"status": "DOUBTFUL", "team_abbrev": "WAS"},
            "bilalcoulibaly": {"status": "QUESTIONABLE", "team_abbrev": "WAS", "usage_rate": 0.21},
        },
        teammate_usage_loader=lambda tid, exc_pid, cutoff: {"1628398": 0.27},
    )

    _, pem = ed25519.Ed25519PrivateKey.generate(), b""
    pem = ed25519.Ed25519PrivateKey.generate().private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    async def _run():
        async with KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=pem,
            transport=httpx.MockTransport(kalshi_handler),
        ) as kc:
            return await discovery.discover_slate(kc, series_tickers=["KXNBAPTS"], max_ladders=10)

    slate = asyncio.run(_run())
    assert slate["discovery_telemetry"]["skipped_injured_players"] == 2
    assert len(slate["predict_requests"]) == 1
    req = slate["predict_requests"][0]
    assert req["player_id"] == "1641731"
    # Sum of Jordan Poole (0.29 explicit) + Kyle Kuzma (0.27 DB fallback)
    assert req["features"]["vacated_usage"] == pytest.approx(0.56, abs=1e-6)


def _create_sqlite_db(tmp_path: Path, latest_dt: datetime) -> sqlalchemy.Engine:
    db_file = tmp_path / "freshness.db"
    eng = sqlalchemy.create_engine(f"sqlite:///{db_file}")
    with eng.begin() as conn:
        conn.execute(sqlalchemy.text("CREATE TABLE teams (team_id INTEGER PRIMARY KEY, abbreviation TEXT, sport TEXT)"))
        conn.execute(sqlalchemy.text("CREATE TABLE players (master_player_id TEXT PRIMARY KEY, full_name TEXT)"))
        conn.execute(sqlalchemy.text("CREATE TABLE games (game_id INTEGER PRIMARY KEY, start_time TEXT, sport TEXT)"))
        conn.execute(sqlalchemy.text("INSERT INTO teams VALUES (27, 'WAS', 'NBA')"))
        conn.execute(sqlalchemy.text("INSERT INTO players VALUES ('1641731', 'Bilal Coulibaly')"))
        conn.execute(
            sqlalchemy.text("INSERT INTO games VALUES (1, :st, 'NBA')"),
            {"st": latest_dt.isoformat()},
        )
    return eng


def _write_valid_reference_stats(path: Path, degenerate_col: str | None = None) -> Path:
    feats = {}
    for idx, col in enumerate(DEFAULT_MONITORED_FEATURES):
        feats[col] = {
            "mean": 10.0 + idx,
            "std": 0.0 if col == degenerate_col else 2.5,
            "min": 0.0,
            "max": 40.0,
            "q": [1.0] * 11,
            "bin_edges": [float(i) for i in range(11)],
            "bin_probs": [0.1] * 10,
            "degenerate": col == degenerate_col,
        }
    path.write_text(json.dumps({"features": feats, "by_target": {}}))
    return path


def test_preflight_pass_warn_and_fail_gates(tmp_path: Path, monkeypatch):
    """Tests PASS (rc=0), WARN (rc=0), and FAIL (rc=1) across all Go/No-Go readiness gates."""
    external_dir = tmp_path / "outside_keys"
    external_dir.mkdir()
    key_path = external_dir / "live_kalshi.pem"
    pem = _write_ed25519_key(key_path, mode=0o600)

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    ref_path = _write_valid_reference_stats(tmp_path / "reference_stats.json")

    monkeypatch.setenv("POSTGRES_URI", "postgresql://u:p@localhost:5432/sports_db")
    monkeypatch.setenv("REDIS_HOST", "localhost")
    monkeypatch.setenv("REDIS_PORT", "6379")
    monkeypatch.setenv("KALSHI_API_KEY", "12345678-1234-4321-8123-123456789abc")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PATH", str(key_path))
    monkeypatch.delenv("OMS_KILL_SWITCH", raising=False)
    monkeypatch.setenv("OMS_KILL_SWITCH_PATH", str(tmp_path / "no_kill_switch"))

    now_dt = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
    fresh_eng = _create_sqlite_db(tmp_path, now_dt - timedelta(hours=6))

    app = _make_stub_inference_app()
    asgi_client = TestClient(app)

    def kalshi_ok(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 10000, "portfolio_value": 2500})
        return httpx.Response(200, json={"orders": []})

    kc_ok = KalshiClient(
        env="demo",
        api_key_id="12345678-1234-4321-8123-123456789abc",
        private_key_pem=pem,
        transport=httpx.MockTransport(kalshi_ok),
    )

    try:
        rc, results = run_preflight(
            env="demo",
            inference_url="http://testserver",
            run_tests=True,
            reference_stats_path=str(ref_path),
            key_path_override=str(key_path),
            db_engine=fresh_eng,
            http_client=asgi_client,
            kalshi_client=kc_ok,
            now_utc=now_dt,
            repo_root=str(repo_dir),
            test_runner_fn=lambda: 0,
        )
        assert rc == 0, results
        assert all(r.status == "PASS" for r in results), results
        table = format_preflight_table(results, env="demo", exit_code=rc)
        assert "GO (PASS)" in table

        # Stale DB in demo -> WARN, exit_code still 0
        (tmp_path / "stale").mkdir(exist_ok=True)
        stale_eng = _create_sqlite_db(tmp_path / "stale", now_dt - timedelta(days=5))
        warn_res = check_data_freshness(env="demo", engine=stale_eng, now_utc=now_dt)
        assert warn_res.status == "WARN"

        rc_warn, _ = run_preflight(
            env="demo",
            inference_url="http://testserver",
            run_tests=False,
            reference_stats_path=str(ref_path),
            key_path_override=str(key_path),
            db_engine=stale_eng,
            http_client=asgi_client,
            kalshi_client=kc_ok,
            now_utc=now_dt,
            repo_root=str(repo_dir),
        )
        assert rc_warn == 0

        # Stale DB in prod -> FAIL
        assert check_data_freshness(env="prod", engine=stale_eng, now_utc=now_dt).status == "FAIL"
        stale_eng.dispose()

        # Bad key permissions (0644) -> FAIL
        os.chmod(key_path, 0o644)
        assert check_env_and_keys(env="demo", key_path_override=str(key_path), repo_root=str(repo_dir)).status == "FAIL"
        os.chmod(key_path, 0o600)

        # Key inside repository root -> FAIL
        in_repo_key = repo_dir / "bad.pem"
        _write_ed25519_key(in_repo_key, mode=0o600)
        assert check_env_and_keys(env="demo", key_path_override=str(in_repo_key), repo_root=str(repo_dir)).status == "FAIL"

        # Prod env pointing to demo key -> FAIL
        demo_key = external_dir / "demo.pem"
        _write_ed25519_key(demo_key, mode=0o600)
        assert check_env_and_keys(env="prod", key_path_override=str(demo_key), repo_root=str(repo_dir)).status == "FAIL"

        # Invalid UUID -> FAIL
        monkeypatch.setenv("KALSHI_API_KEY", "not-a-uuid")
        assert check_env_and_keys(env="demo", key_path_override=str(key_path), repo_root=str(repo_dir)).status == "FAIL"
        monkeypatch.setenv("KALSHI_API_KEY", "12345678-1234-4321-8123-123456789abc")

        # Degenerate zero-variance feature in reference_stats -> FAIL
        deg_ref = _write_valid_reference_stats(tmp_path / "deg_ref.json", degenerate_col="opp_def_rating")
        assert check_registry_and_reference(reference_stats_path=str(deg_ref)).status == "FAIL"

        # Unhealthy /v1/drift -> FAIL
        bad_app = FastAPI()

        @bad_app.get("/health")
        def _bad_health():
            return {"status": "healthy", "redis_connected": True, "cpp_eigen_available": True}

        @bad_app.get("/v1/drift")
        def _bad_drift():
            return {"action": "HALT", "fallback_active": True}

        with TestClient(bad_app) as bad_cli:
            assert check_serving_and_drift(inference_url="http://testserver", http_client=bad_cli).status == "FAIL"

        # Armed kill switch file (with OMS_KILL_SWITCH_PATH honored by both preflight and RiskGuardrails) -> FAIL
        ks_file = tmp_path / "active_kill_switch"
        ks_file.write_text("STOP\n")
        monkeypatch.setenv("OMS_KILL_SWITCH_PATH", str(ks_file))
        assert RiskGuardrails().is_kill_switch_active() is True
        assert check_kalshi_auth_and_kill_switch(env="demo", kalshi_client=kc_ok).status == "FAIL"
        ks_file.unlink()
        monkeypatch.setenv("OMS_KILL_SWITCH_PATH", str(tmp_path / "no_kill_switch"))

        # Kalshi 401 unauthorized -> FAIL
        kc_401 = KalshiClient(
            env="demo",
            api_key_id="k1",
            private_key_pem=pem,
            transport=httpx.MockTransport(lambda req: httpx.Response(401, json={"error": "unauthorized"})),
        )
        try:
            assert check_kalshi_auth_and_kill_switch(env="demo", kalshi_client=kc_401).status == "FAIL"
        finally:
            asyncio.run(kc_401.aclose())
    finally:
        fresh_eng.dispose()
        asgi_client.close()
        asyncio.run(kc_ok.aclose())


def test_dynamic_2026_27_ingestion_and_champion_reference_seasons():
    """Verifies 2026-27 season resolution across scrapers/CLI and champion train_seasons alignment."""
    nov_2026 = datetime(2026, 11, 29, tzinfo=timezone.utc)
    assert resolve_sync_seasons(now_dt=nov_2026) == ["2026-27"]
    assert resolve_sync_seasons(["2025-26", "2026-27"], now_dt=nov_2026) == ["2025-26", "2026-27"]
    assert logs_default_seasons(now_dt=nov_2026)[-1] == "2026-27"
    assert tracking_default_seasons(now_dt=nov_2026)[-1] == "2026-27"
    assert normalize_nba_team_abbrev("BRK") == "BKN"
    assert normalize_nba_team_abbrev("WSH") == "WAS"
    from src.model_registry import ModelRegistry

    champ = ModelRegistry().get_champion() or {}
    assert resolve_reference_seasons() == (champ.get("train_seasons") or ["2023-24", "2024-25"])
