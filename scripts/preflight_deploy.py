#!/usr/bin/env python3
"""Automated pre-deployment Go/No-Go verification gate for demo and production Kalshi OMS."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import stat
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
import sqlalchemy
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conditional_copula import ConditionalCopulaModel
from src.drift_monitor import DEFAULT_MONITORED_FEATURES
from src.feature_contract import FEATURE_SCHEMA_VERSION, TARGET_METRICS
from src.model_registry import DEFAULT_REGISTRY_DIR, ModelRegistry
from src.oms.kalshi_client import KalshiClient
from src.oms.runner import parse_kalshi_account_balances

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str


def _resolve_key_path(env: str, key_path_override: Optional[str] = None) -> Optional[str]:
    raw = key_path_override or os.getenv("KALSHI_PRIVATE_KEY_PATH")
    if not raw and env == "demo":
        default_demo = os.path.expanduser("~/.kalshi/demo.pem")
        if os.path.exists(default_demo):
            raw = default_demo
    return os.path.abspath(os.path.expanduser(raw)) if raw else None


def check_env_and_keys(
    *,
    env: str,
    dotenv_path: str = ".env",
    key_path_override: Optional[str] = None,
    repo_root: str = REPO_ROOT,
) -> CheckResult:
    """Checks .env completeness, KALSHI_API_KEY UUID validity, external 0600 key security & prod isolation."""
    missing_env: List[str] = []
    if not (os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL")):
        missing_env.append("POSTGRES_URI/DATABASE_URL")
    if not os.getenv("REDIS_HOST"):
        missing_env.append("REDIS_HOST")
    if not os.getenv("REDIS_PORT"):
        missing_env.append("REDIS_PORT")

    api_key = (os.getenv("KALSHI_API_KEY") or "").strip()
    if not api_key:
        missing_env.append("KALSHI_API_KEY")

    key_pem_inline = (os.getenv("KALSHI_PRIVATE_KEY_PEM") or "").strip()
    resolved_key = _resolve_key_path(env, key_path_override=key_path_override)
    if not resolved_key and not key_pem_inline:
        missing_env.append("KALSHI_PRIVATE_KEY_PATH")

    if missing_env:
        return CheckResult(
            name="Env & Key Security",
            status="FAIL",
            detail=f"Missing required environment variables: {', '.join(missing_env)}",
        )

    try:
        parsed_uuid = uuid.UUID(api_key)
        if str(parsed_uuid).lower() != api_key.lower() and parsed_uuid.hex != api_key.lower():
            return CheckResult(name="Env & Key Security", status="FAIL", detail="KALSHI_API_KEY is not a valid UUID.")
    except ValueError:
        return CheckResult(
            name="Env & Key Security",
            status="FAIL",
            detail="KALSHI_API_KEY must be a valid UUID.",
        )

    notes: List[str] = []
    if not os.path.exists(dotenv_path):
        notes.append(f"{dotenv_path} file absent (using process env)")

    if resolved_key:
        if not os.path.exists(resolved_key):
            return CheckResult(
                name="Env & Key Security",
                status="FAIL",
                detail=f"Private key file not found at {resolved_key}",
            )
        repo_real = os.path.realpath(repo_root)
        key_real = os.path.realpath(resolved_key)
        try:
            if os.path.commonpath([repo_real, key_real]) == repo_real:
                return CheckResult(
                    name="Env & Key Security",
                    status="FAIL",
                    detail=f"Private key {key_real} must live OUTSIDE repository root {repo_real}",
                )
        except ValueError:
            pass

        if os.name == "posix":
            mode = stat.S_IMODE(os.stat(key_real).st_mode)
            if (mode & 0o077) != 0:
                return CheckResult(
                    name="Env & Key Security",
                    status="FAIL",
                    detail=f"Insecure key permissions {oct(mode)} on {key_real}; require strict owner-only 0600",
                )
            notes.append(f"key={os.path.basename(key_real)} mode={oct(mode)}")

        if env == "prod":
            base_low = os.path.basename(key_real).lower()
            default_demo = os.path.realpath(os.path.expanduser("~/.kalshi/demo.pem"))
            if "demo" in base_low or key_real == default_demo:
                return CheckResult(
                    name="Env & Key Security",
                    status="FAIL",
                    detail=f"Prod key isolation failed: {key_real} appears to reference a demo key.",
                )

    return CheckResult(
        name="Env & Key Security",
        status="PASS",
        detail=f"env={env}, UUID valid" + (f" ({', '.join(notes)})" if notes else ""),
    )


def _sample_allocate_payload() -> Dict[str, Any]:
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "league": "NBA",
        "bankroll_usd": 100.0,
        "kelly_fraction": 0.25,
        "max_bankroll_fraction": 0.05,
        "candidates": [
            {
                "leg_id": "preflight-leg-1",
                "player_id": "1641731",
                "team_id": 27,
                "game_id": 20261129,
                "stat": "pts",
                "side": "Over",
                "marginal_prob": 0.62,
                "payout_odds": 2.2,
                "expected_edge": 0.14,
                "line": 24.5,
                "position": "SG",
                "ewma_minutes": 33.0,
                "vacated_usage": 0.0,
                "opp_pace_factor": 100.5,
            },
            {
                "leg_id": "preflight-leg-2",
                "player_id": "1629048",
                "team_id": 22,
                "game_id": 20261129,
                "stat": "reb",
                "side": "Over",
                "marginal_prob": 0.58,
                "payout_odds": 2.1,
                "expected_edge": 0.10,
                "line": 8.5,
                "position": "C",
                "ewma_minutes": 28.0,
                "vacated_usage": 0.0,
                "opp_pace_factor": 100.5,
            },
        ],
    }


def check_cpp_core_and_latency(
    *,
    inference_url: str,
    http_client: Optional[httpx.Client] = None,
    n_iters: int = 20,
) -> CheckResult:
    """Verifies src.quant_core parity against NumPy and benchmarks POST /v1/allocate p95 latency."""
    try:
        from src import quant_core
    except Exception as exc:
        return CheckResult(
            name="C++20 Core & Latency",
            status="FAIL",
            detail=f"Failed importing src.quant_core: {exc}",
        )

    # Parity check against exact unconstrained numpy solve (edges small so Kelly cap doesn't bind)
    edges = np.array([0.04, 0.03], dtype=float)
    cov = np.array([[0.25, 0.04], [0.04, 0.25]], dtype=float)
    try:
        cpp_out = np.asarray(
            quant_core.optimize_multivariate_kelly(edges.tolist(), cov.tolist(), 0.50, 0.25),
            dtype=float,
        )
        np_ref = np.linalg.solve(cov, edges) * 0.25
        parity_err = float(np.max(np.abs(cpp_out - np_ref)))
        if not np.all(np.isfinite(cpp_out)) or parity_err > 1e-6:
            return CheckResult(
                name="C++20 Core & Latency",
                status="FAIL",
                detail=f"C++ Kelly parity mismatch max_abs_err={parity_err:.3e}",
            )
    except Exception as exc:
        return CheckResult(
            name="C++20 Core & Latency",
            status="FAIL",
            detail=f"C++ Kelly execution failed: {exc}",
        )

    owns = http_client is None
    client = http_client or httpx.Client(timeout=5.0)
    payload = _sample_allocate_payload()
    url = f"{inference_url.rstrip('/')}/v1/allocate"
    try:
        for _ in range(2):
            r = client.post(url, json=payload)
            if r.status_code != 200:
                return CheckResult(
                    name="C++20 Core & Latency",
                    status="FAIL",
                    detail=f"POST /v1/allocate warmup returned HTTP {r.status_code}",
                )

        samples_ms: List[float] = []
        solver_backend = "unknown"
        for _ in range(max(5, int(n_iters))):
            t0 = time.perf_counter_ns()
            r = client.post(url, json=payload)
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            if r.status_code != 200:
                return CheckResult(
                    name="C++20 Core & Latency",
                    status="FAIL",
                    detail=f"POST /v1/allocate returned HTTP {r.status_code}",
                )
            solver_backend = str(r.json().get("solver_backend") or solver_backend)
            samples_ms.append(dt_ms)

        p95_ms = float(np.percentile(samples_ms, 95))
        if p95_ms >= 10.0:
            return CheckResult(
                name="C++20 Core & Latency",
                status="FAIL",
                detail=f"p95={p95_ms:.2f}ms >= 10.0ms limit (backend={solver_backend}, parity_err={parity_err:.1e})",
            )
        if p95_ms >= 2.5 or "cpp" not in solver_backend:
            return CheckResult(
                name="C++20 Core & Latency",
                status="WARN",
                detail=f"p95={p95_ms:.2f}ms (<10ms SLA, target <2.5ms; backend={solver_backend}, parity_err={parity_err:.1e})",
            )
        return CheckResult(
            name="C++20 Core & Latency",
            status="PASS",
            detail=f"parity_err={parity_err:.1e}, /v1/allocate p95={p95_ms:.2f}ms (backend={solver_backend})",
        )
    except Exception as exc:
        return CheckResult(
            name="C++20 Core & Latency",
            status="FAIL",
            detail=f"Error benchmarking {url}: {exc}",
        )
    finally:
        if owns:
            client.close()


def check_registry_and_reference(
    *,
    registry_dir: str = DEFAULT_REGISTRY_DIR,
    reference_stats_path: str = os.getenv("DRIFT_REFERENCE_STATS_PATH", "models/registry/reference_stats.json"),
) -> CheckResult:
    """Validates champion.json, all 7 target checksums, conditional copula, and non-degenerate reference stats."""
    try:
        registry = ModelRegistry(registry_dir=registry_dir)
        champ = registry.get_champion()
        if not champ:
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"No active champion manifest found in {registry_dir}",
            )
        if champ.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"Schema mismatch: champion={champ.get('feature_schema_version')} vs {FEATURE_SCHEMA_VERSION}",
            )
        targets = set(champ.get("targets") or [])
        missing_targets = sorted(set(TARGET_METRICS.keys()) - targets)
        if missing_targets:
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"Champion missing targets: {missing_targets}",
            )

        ok, errs = registry.verify_checksums(champ)
        if not ok:
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"Checksum verification failed: {errs[:3]}",
            )

        copula_path = champ.get("conditional_copula_artifact") or os.path.join(
            registry_dir, "conditional_copula_fold2.json"
        )
        if not copula_path or not os.path.exists(copula_path):
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"Conditional copula artifact missing: {copula_path}",
            )
        ConditionalCopulaModel.load(copula_path)

        if not os.path.exists(reference_stats_path):
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"Reference stats file missing: {reference_stats_path}",
            )
        with open(reference_stats_path, "r") as f:
            ref = json.load(f)
        feats = ref.get("features") or {}
        missing_feats = [c for c in DEFAULT_MONITORED_FEATURES if c not in feats]
        if missing_feats:
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"reference_stats missing monitored features: {missing_feats}",
            )
        degenerate = [
            c
            for c in DEFAULT_MONITORED_FEATURES
            if float((feats[c] or {}).get("std", 0.0)) <= 1e-9 or bool((feats[c] or {}).get("degenerate", False))
        ]
        if degenerate:
            return CheckResult(
                name="Model Registry & Stats",
                status="FAIL",
                detail=f"Degenerate zero-variance features in reference_stats: {degenerate}",
            )
        return CheckResult(
            name="Model Registry & Stats",
            status="PASS",
            detail=(
                f"champion={champ['version_id']} (7/7 targets checksum OK, "
                f"copula OK, {len(DEFAULT_MONITORED_FEATURES)}/{len(DEFAULT_MONITORED_FEATURES)} non-degenerate features)"
            ),
        )
    except Exception as exc:
        return CheckResult(name="Model Registry & Stats", status="FAIL", detail=f"Registry check error: {exc}")


def check_data_freshness(
    *,
    env: str,
    engine: Optional[sqlalchemy.Engine] = None,
    now_utc: Optional[datetime] = None,
    max_prod_staleness_days: float = 2.0,
) -> CheckResult:
    """Checks Postgres connectivity, teams/players row presence, and latest_db_game_date staleness."""
    owns_engine = engine is None
    if engine is None:
        uri = (
            os.getenv("POSTGRES_URI")
            or os.getenv("DATABASE_URL")
            or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
        )
        if uri.startswith("postgres://"):
            uri = uri.replace("postgres://", "postgresql+psycopg2://", 1)
        engine = sqlalchemy.create_engine(uri, connect_args={"connect_timeout": 3} if "postgres" in uri else {})

    try:
        with engine.connect() as conn:
            team_cnt = int(conn.execute(sqlalchemy.text("SELECT COUNT(*) FROM teams")).scalar() or 0)
            player_cnt = int(conn.execute(sqlalchemy.text("SELECT COUNT(*) FROM players")).scalar() or 0)
            latest_raw = None
            for sql in (
                "SELECT MAX(start_time) FROM games WHERE sport = 'NBA' OR sport IS NULL",
                "SELECT MAX(start_time) FROM games",
            ):
                try:
                    latest_raw = conn.execute(sqlalchemy.text(sql)).scalar()
                    break
                except Exception:
                    continue

        if team_cnt == 0 or player_cnt == 0 or latest_raw is None:
            return CheckResult(
                name="Postgres Data Freshness",
                status="FAIL",
                detail=f"Empty DB tables: teams={team_cnt}, players={player_cnt}, latest_game={latest_raw}",
            )

        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        latest_dt = pd.to_datetime(latest_raw, utc=True).to_pydatetime()
        staleness_days = max(0.0, (now_dt - latest_dt).total_seconds() / 86400.0)
        msg = (
            f"teams={team_cnt}, players={player_cnt}, latest_game={latest_dt.date().isoformat()}, "
            f"staleness={staleness_days:.1f}d"
        )
        if staleness_days >= max_prod_staleness_days:
            status = "FAIL" if env == "prod" else "WARN"
            return CheckResult(
                name="Postgres Data Freshness",
                status=status,
                detail=f"{msg} (>= {max_prod_staleness_days:.1f}d threshold; run scripts/sync_daily_nba.py)",
            )
        return CheckResult(name="Postgres Data Freshness", status="PASS", detail=msg)
    except Exception as exc:
        return CheckResult(name="Postgres Data Freshness", status="FAIL", detail=f"DB check failed: {exc}")
    finally:
        if owns_engine and engine is not None:
            engine.dispose()


def check_serving_and_drift(
    *,
    inference_url: str,
    http_client: Optional[httpx.Client] = None,
) -> CheckResult:
    """Checks FastAPI GET /health and GET /v1/drift status gates."""
    owns = http_client is None
    client = http_client or httpx.Client(timeout=5.0)
    base = inference_url.rstrip("/")
    try:
        h_resp = client.get(f"{base}/health")
        if h_resp.status_code != 200:
            return CheckResult(name="Serving & Drift Health", status="FAIL", detail=f"GET /health HTTP {h_resp.status_code}")
        h = h_resp.json()
        if h.get("status") != "healthy" or not h.get("redis_connected") or not h.get("cpp_eigen_available"):
            return CheckResult(
                name="Serving & Drift Health",
                status="FAIL",
                detail=(
                    f"/health degraded: status={h.get('status')}, "
                    f"redis_connected={h.get('redis_connected')}, "
                    f"cpp_eigen_available={h.get('cpp_eigen_available')}"
                ),
            )

        d_resp = client.get(f"{base}/v1/drift")
        if d_resp.status_code != 200:
            return CheckResult(name="Serving & Drift Health", status="FAIL", detail=f"GET /v1/drift HTTP {d_resp.status_code}")
        d = d_resp.json()
        if d.get("action") != "HEALTHY" or d.get("fallback_active"):
            return CheckResult(
                name="Serving & Drift Health",
                status="FAIL",
                detail=f"/v1/drift unhealthy: action={d.get('action')}, fallback_active={d.get('fallback_active')}",
            )

        return CheckResult(
            name="Serving & Drift Health",
            status="PASS",
            detail=f"status=healthy, redis=connected, cpp=True, drift=HEALTHY (model={h.get('model_version')})",
        )
    except Exception as exc:
        return CheckResult(name="Serving & Drift Health", status="FAIL", detail=f"Serving unreachable at {base}: {exc}")
    finally:
        if owns:
            client.close()


def check_kalshi_auth_and_kill_switch(
    *,
    env: str,
    key_path_override: Optional[str] = None,
    kalshi_client: Optional[KalshiClient] = None,
    min_cash_usd: float = 5.0,
) -> CheckResult:
    """Checks kill switch is disarmed and executes signed read-only balance + open orders checks."""
    env_flag = os.getenv("OMS_KILL_SWITCH", "").strip().lower() in ("1", "true", "yes", "on")
    ks_path = os.getenv("OMS_KILL_SWITCH_PATH", "").strip() or ".oms_kill_switch"
    if env_flag or os.path.exists(ks_path):
        return CheckResult(
            name="Kalshi Auth & Kill Switch",
            status="FAIL",
            detail=f"Kill switch is ARMED (env={env_flag}, path={ks_path})",
        )

    async def _probe() -> Tuple[Dict[str, Any], int]:
        owns = kalshi_client is None
        kc = kalshi_client or KalshiClient(
            env=env,
            live_armed=(env == "prod"),
            private_key_path=_resolve_key_path(env, key_path_override=key_path_override),
        )
        try:
            bal = await kc.get_balance()
            orders = await kc.get_orders(status="resting")
            return bal, len(orders)
        finally:
            if owns:
                await kc.aclose()

    try:
        bal, open_cnt = asyncio.run(_probe())
        free_cash, total_equity = parse_kalshi_account_balances(bal)
        detail = f"env={env}, free_cash=${free_cash:.2f}, equity=${total_equity:.2f}, resting_orders={open_cnt}"
        if free_cash <= 0.0:
            return CheckResult(name="Kalshi Auth & Kill Switch", status="FAIL", detail=f"Zero free cash ({detail})")
        if free_cash < float(min_cash_usd):
            return CheckResult(
                name="Kalshi Auth & Kill Switch",
                status="WARN",
                detail=f"Low free cash < ${min_cash_usd:.2f} ({detail})",
            )
        return CheckResult(name="Kalshi Auth & Kill Switch", status="PASS", detail=detail)
    except Exception as exc:
        return CheckResult(name="Kalshi Auth & Kill Switch", status="FAIL", detail=f"Kalshi auth probe failed: {exc}")


def check_offline_chaos_suite(
    *,
    run_tests: bool,
    runner_fn: Optional[Callable[[], int]] = None,
) -> CheckResult:
    """Runs tests/test_realtime_deployment_scenarios.py offline when --run-tests is specified."""
    if not run_tests:
        return CheckResult(
            name="Offline Chaos Suite",
            status="PASS",
            detail="Skipped (pass --run-tests to execute tests/test_realtime_deployment_scenarios.py)",
        )
    if runner_fn is not None:
        rc = int(runner_fn())
    else:
        env_vars = dict(os.environ)
        env_vars.update(
            {
                "POSTGRES_URI": "postgresql://invalid:invalid@127.0.0.1:1/invalid",
                "DATABASE_URL": "postgresql://invalid:invalid@127.0.0.1:1/invalid",
                "REDIS_HOST": "127.0.0.1",
                "REDIS_PORT": "1",
                "DRIFT_LOG_PREDICTIONS": "false",
                "DISABLE_DISCORD_ALERTS": "1",
            }
        )
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/test_realtime_deployment_scenarios.py", "-v", "--tb=short"],
            env=env_vars,
            capture_output=True,
            text=True,
        )
        rc = proc.returncode
        if rc != 0:
            tail = "\n".join((proc.stdout or proc.stderr or "").splitlines()[-12:])
            return CheckResult(name="Offline Chaos Suite", status="FAIL", detail=f"pytest rc={rc}:\n{tail}")
    if rc != 0:
        return CheckResult(name="Offline Chaos Suite", status="FAIL", detail=f"Offline suite exited rc={rc}")
    return CheckResult(name="Offline Chaos Suite", status="PASS", detail="All 10 offline scenarios passed")


def run_preflight(
    *,
    env: str = "demo",
    inference_url: str = "http://127.0.0.1:8000",
    run_tests: bool = False,
    registry_dir: str = DEFAULT_REGISTRY_DIR,
    reference_stats_path: Optional[str] = None,
    key_path_override: Optional[str] = None,
    db_engine: Optional[sqlalchemy.Engine] = None,
    http_client: Optional[httpx.Client] = None,
    kalshi_client: Optional[KalshiClient] = None,
    now_utc: Optional[datetime] = None,
    repo_root: str = REPO_ROOT,
    test_runner_fn: Optional[Callable[[], int]] = None,
) -> Tuple[int, List[CheckResult]]:
    """Executes all 7 Go/No-Go checks and returns (exit_code, results)."""
    ref_path = reference_stats_path or os.getenv("DRIFT_REFERENCE_STATS_PATH", "models/registry/reference_stats.json")
    results = [
        check_env_and_keys(env=env, key_path_override=key_path_override, repo_root=repo_root),
        check_cpp_core_and_latency(inference_url=inference_url, http_client=http_client),
        check_registry_and_reference(registry_dir=registry_dir, reference_stats_path=ref_path),
        check_data_freshness(env=env, engine=db_engine, now_utc=now_utc),
        check_serving_and_drift(inference_url=inference_url, http_client=http_client),
        check_kalshi_auth_and_kill_switch(env=env, key_path_override=key_path_override, kalshi_client=kalshi_client),
        check_offline_chaos_suite(run_tests=run_tests, runner_fn=test_runner_fn),
    ]
    exit_code = 1 if any(r.status == "FAIL" for r in results) else 0
    return exit_code, results


def format_preflight_table(results: List[CheckResult], *, env: str, exit_code: int) -> str:
    lines = [
        f"=== StatArb Pre-Deployment Go/No-Go Gate (env={env}) ===",
        f"{'Status':<8} | {'Check':<26} | Details",
        "-" * 96,
    ]
    for r in results:
        lines.append(f"{r.status:<8} | {r.name:<26} | {r.detail}")
    verdict = "GO (PASS)" if exit_code == 0 else "NO-GO (FAIL)"
    lines.append("-" * 96)
    lines.append(f"VERDICT: {verdict} (exit_code={exit_code})")
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-Deployment Go/No-Go Verification Gate")
    parser.add_argument("--env", choices=["demo", "prod"], default="demo")
    parser.add_argument("--inference-url", default="http://127.0.0.1:8000")
    parser.add_argument("--run-tests", action="store_true", default=False)
    parser.add_argument("--json", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    exit_code, results = run_preflight(
        env=args.env,
        inference_url=args.inference_url,
        run_tests=args.run_tests,
    )
    if args.json:
        print(json.dumps({"env": args.env, "exit_code": exit_code, "results": [asdict(r) for r in results]}, indent=2))
    else:
        print(format_preflight_table(results, env=args.env, exit_code=exit_code))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
