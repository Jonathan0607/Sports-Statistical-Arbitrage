"""Offline tests for Stage 2 hardening: NBA tracking backoff/circuit-breaker & OOS validation gate."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import sqlalchemy

from scrapers import backfill_tracking_data as btd
from scripts.create_ci_model_fixtures import seed_ci_models
from scripts.validate_2026_27_oos import (
    _compute_causal_pi_series,
    evaluate_covariate_psi,
    evaluate_promotion_gate,
)
from src.drift_monitor import (
    DEFAULT_MONITORED_FEATURES,
    DriftAction,
    DriftMonitor,
    DriftThresholds,
    build_reference_stats,
)
from src.features import ContextualFeatureEngine
from src.model_registry import ModelRegistry
from src.oms.market_discovery import KalshiNBADiscovery


def test_tracking_backoff_recovers_from_transient_timeout(monkeypatch):
    """fetch_tracking_for_game retries ReadTimeout with bounded backoff and succeeds."""
    attempts = {"n": 0}
    sample_df = pd.DataFrame(
        [
            {
                "personId": 1641731,
                "touches": 45,
                "passes": 30,
                "assists": 4,
                "secondaryAssists": 1,
                "freeThrowAssists": 0,
                "contestedFieldGoalsAttempted": 5,
                "uncontestedFieldGoalsAttempted": 7,
            }
        ]
    )

    class _FakeEndpoint:
        def __init__(self, game_id, timeout=15):
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise TimeoutError("ReadTimeout from stats.nba.com")
            self._df = sample_df

        def get_data_frames(self):
            return [self._df]

    sleeps = []
    monkeypatch.setattr(btd.boxscoreplayertrackv3, "BoxScorePlayerTrackV3", _FakeEndpoint)
    monkeypatch.setattr(btd.time, "sleep", lambda s: sleeps.append(s))

    status_out = {}
    out = btd.fetch_tracking_for_game(
        22600001,
        max_retries=2,
        base_delay=0.5,
        min_jitter_sec=0.1,
        max_jitter_sec=0.1,
        status_out=status_out,
    )
    assert attempts["n"] == 2
    assert status_out["status"] == "ok"
    assert len(out) == 1
    assert out["nba_player_id"].iloc[0] == "1641731"
    assert len(sleeps) == 2


def test_tracking_backfill_trips_circuit_breaker_and_runs_fallback(monkeypatch):
    """Consecutive Akamai timeouts trip early break cleanly and always execute SQL fallback."""
    game_ids = [22600001 + i for i in range(20)]
    monkeypatch.setattr(btd, "get_season_game_ids", lambda *args, **kwargs: game_ids)

    calls = {"n": 0}

    def _always_timeout(gid, *, status_out=None, **kwargs):
        calls["n"] += 1
        if status_out is not None:
            status_out["status"] = "transport_error"
        return pd.DataFrame()

    fallback_mock = MagicMock(return_value=42)
    monkeypatch.setattr(btd, "fetch_tracking_for_game", _always_timeout)
    monkeypatch.setattr(btd, "backfill_tracking_fallback", fallback_mock)

    summary = btd.backfill_tracking(
        seasons=["2026-27"],
        max_games=20,
        max_workers=1,
        only_missing=True,
        skip_api=False,
        max_consecutive_failures=4,
    )
    assert summary["aborted_early"] is True
    assert calls["n"] == 4
    assert summary["fallback_rows_inserted"] == 42
    fallback_mock.assert_called_once()


def test_compute_causal_pi_series_is_strictly_causal():
    """Row t zero-inflation estimate must depend only on actuals[0..t-1]."""
    actuals_a = np.array([0.0, 2.0, 0.0, 3.0, 4.0], dtype=float)
    actuals_b = np.array([0.0, 2.0, 0.0, 99.0, 0.0], dtype=float)
    mu = np.array([2.5] * 5, dtype=float)

    pi_a = _compute_causal_pi_series(actuals_a, mu, n_nb=10.0)
    pi_b = _compute_causal_pi_series(actuals_b, mu, n_nb=10.0)

    # First 4 rows (indices 0,1,2,3) depend strictly on earlier games and match identically
    assert pi_a[0] == 0.0
    assert np.allclose(pi_a[:4], pi_b[:4])


def test_oos_promotion_gate_keep_vs_retrain():
    """Gate keeps Champion only when Kalshi primary targets beat EWMA, ECE < 0.08 & PSI safe."""
    good_rows = [
        {"target": "pts", "n_rows": 500, "meta_mae": 4.2, "ewma_mae": 4.6, "ece": 0.025},
        {"target": "reb", "n_rows": 500, "meta_mae": 2.0, "ewma_mae": 2.1, "ece": 0.030},
        {"target": "ast", "n_rows": 500, "meta_mae": 1.6, "ewma_mae": 1.7, "ece": 0.028},
        {"target": "fg3m", "n_rows": 500, "meta_mae": 0.9, "ewma_mae": 0.95, "ece": 0.035},
    ]
    psi_ok = {"action": DriftAction.HEALTHY.value, "critical_features": []}
    keep_res = evaluate_promotion_gate(good_rows, psi_ok)
    assert keep_res["decision"] == "KEEP_CHAMPION"
    assert keep_res["go_for_burn_in"] is True

    # High ECE triggers challenger retrain gate
    bad_ece_rows = [dict(r, ece=0.09 if r["target"] == "pts" else r["ece"]) for r in good_rows]
    ece_fail = evaluate_promotion_gate(bad_ece_rows, psi_ok)
    assert ece_fail["decision"] == "RETRAIN_CHALLENGER"
    assert ece_fail["go_for_burn_in"] is False

    # Champion losing to EWMA triggers challenger retrain gate
    bad_mae_rows = [dict(r, meta_mae=4.9 if r["target"] == "pts" else r["meta_mae"]) for r in good_rows]
    mae_fail = evaluate_promotion_gate(bad_mae_rows, psi_ok)
    assert mae_fail["decision"] == "RETRAIN_CHALLENGER"
    assert mae_fail["go_for_burn_in"] is False

    # Critical PSI circuit-break triggers challenger retrain gate
    psi_bad = {"action": DriftAction.CIRCUIT_BREAK_FALLBACK_EWMA.value, "critical_features": ["roll_min", "roll_touches"]}
    psi_fail = evaluate_promotion_gate(good_rows, psi_bad)
    assert psi_fail["decision"] == "RETRAIN_CHALLENGER"
    assert psi_fail["go_for_burn_in"] is False


def test_drift_monitor_advisory_covariates_do_not_falsely_circuit_break(tmp_path: Path):
    """Once settled >= 30 and unique snapshots >= 100, cross-source roll_touches & vacated_usage shifts warn only, while real ECE or 2+ core shifts trip."""
    rng = np.random.default_rng(123)
    n_ref = 300
    ref_df = pd.DataFrame(
        {
            "roll_min": rng.normal(28.0, 5.0, size=n_ref).clip(15.0, 42.0),
            "roll_stat": rng.normal(18.0, 5.0, size=n_ref).clip(2.0, 40.0),
            "roll_usg": rng.normal(0.24, 0.05, size=n_ref).clip(0.10, 0.45),
            "days_rest": rng.choice([1.0, 2.0, 3.0, 4.0], size=n_ref),
            "opp_def_rating": rng.normal(114.0, 4.0, size=n_ref),
            "opp_pace_factor": rng.normal(112.0, 3.5, size=n_ref),
            "opp_pos_pts_allowed": rng.normal(25.0, 3.5, size=n_ref),
            "vacated_usage": np.where(rng.random(n_ref) < 0.45, 0.0, rng.uniform(0.26, 0.55, size=n_ref)),
            "pace_differential": rng.normal(0.0, 3.5, size=n_ref),
            "roll_stat_var": rng.normal(25.0, 8.0, size=n_ref).clip(2.0, 80.0),
            "roll_residual": rng.normal(0.0, 1.8, size=n_ref),
            "roll_ts_pct": rng.normal(0.57, 0.06, size=n_ref).clip(0.35, 0.80),
            "roll_touches": rng.normal(52.0, 10.0, size=n_ref).clip(15.0, 100.0),
        }
    )
    ref_stats = build_reference_stats(ref_df, features=DEFAULT_MONITORED_FEATURES)

    db_url = f"sqlite:///{tmp_path / 'drift_advisory.sqlite'}"
    monitor = DriftMonitor(
        db_url=db_url,
        reference_stats=ref_stats,
        thresholds=DriftThresholds(min_settled_samples=30, min_covariate_samples=100),
    )

    now = datetime.now(timezone.utc)
    records = []
    for i in range(110):
        idx = i % n_ref
        snap = {k: float(ref_df[k].iloc[idx]) for k in DEFAULT_MONITORED_FEATURES}
        # Cross-source differences + single league-pace bump
        snap["roll_touches"] = 12.0 + (i % 5)  # severe SQL proxy shift
        snap["vacated_usage"] = 0.0 if (i % 3 != 0) else 0.18  # sparse ESPN shift
        snap["opp_pace_factor"] = 124.0 + (i % 4) * 0.5  # 1 core feature shifted
        snap["game_date"] = now.date().isoformat()

        settled = i < 35
        p_hit = 0.8
        hit = 1 if (i % 5 != 0) else 0
        mu = 20.0
        realized = 20.0 + (1.0 if hit else -1.0)
        snap["player_id"] = f"p-{i}"
        records.append(
            {
                "prediction_id": f"adv-{i}",
                "timestamp": now.isoformat(),
                "player_id": f"p-{i}",
                "stat_key": "pts",
                "line": 19.5,
                "predicted_prob": p_hit,
                "predicted_mean": mu,
                "ewma_baseline": mu + 1.5,
                "feature_snapshot": snap,
                "realized_value": realized if settled else None,
                "realized_hit": hit if settled else None,
            }
        )
    monitor.log_predictions(records)
    rep = monitor.evaluate_drift(window_days=7)
    assert rep["settled_predictions"] == 35
    assert rep["covariate_drift"]["features"]["roll_touches"]["sample_count"] == 110
    assert rep["action"] == DriftAction.WARN_RETRAIN.value
    assert rep["fallback_active"] is False
    assert "roll_touches" in rep["covariate_drift"]["features"]
    assert "vacated_usage" in rep["covariate_drift"]["features"]

    # Adding a 2nd core feature shift (roll_min) strictly trips CIRCUIT_BREAK_FALLBACK_EWMA
    second_core_rows = []
    for i in range(110, 220):
        idx = i % n_ref
        snap = {k: float(ref_df[k].iloc[idx]) for k in DEFAULT_MONITORED_FEATURES}
        snap["opp_pace_factor"] = 124.0
        snap["roll_min"] = 8.0
        snap["game_date"] = now.date().isoformat()
        snap["player_id"] = f"p-{i}"
        second_core_rows.append(
            {
                "prediction_id": f"core2-{i}",
                "timestamp": now.isoformat(),
                "player_id": f"p-{i}",
                "stat_key": "pts",
                "line": 19.5,
                "predicted_prob": 0.55,
                "predicted_mean": 20.0,
                "ewma_baseline": 21.0,
                "feature_snapshot": snap,
            }
        )
    monitor.log_predictions(second_core_rows)
    rep_core2 = monitor.evaluate_drift(window_days=7)
    assert rep_core2["action"] == DriftAction.CIRCUIT_BREAK_FALLBACK_EWMA.value
    assert rep_core2["fallback_active"] is True

    # Real ECE degradation strictly trips CIRCUIT_BREAK_FALLBACK_EWMA on clean covariates
    ece_monitor = DriftMonitor(
        db_url=f"sqlite:///{tmp_path / 'drift_ece.sqlite'}",
        reference_stats=ref_stats,
        thresholds=DriftThresholds(min_settled_samples=30, min_covariate_samples=100),
    )
    bad_cal = []
    for i in range(35):
        snap = {k: float(ref_df[k].iloc[i]) for k in DEFAULT_MONITORED_FEATURES}
        snap["game_date"] = now.date().isoformat()
        snap["player_id"] = f"ep-{i}"
        bad_cal.append(
            {
                "prediction_id": f"ece-{i}",
                "timestamp": now.isoformat(),
                "player_id": f"ep-{i}",
                "stat_key": "pts",
                "line": 19.5,
                "predicted_prob": 0.92,
                "predicted_mean": 25.0,
                "ewma_baseline": 18.0,
                "feature_snapshot": snap,
                "realized_value": 10.0,
                "realized_hit": 0,
            }
        )
    ece_monitor.log_predictions(bad_cal)
    rep_ece = ece_monitor.evaluate_drift(window_days=7)
    assert rep_ece["action"] == DriftAction.CIRCUIT_BREAK_FALLBACK_EWMA.value
    assert rep_ece["fallback_active"] is True


def test_seed_ci_models_aligns_with_champion_registry_in_tmp(tmp_path: Path):
    """CI fixture seeder resolves champion.json model_dir dynamically and keeps registry checksums in sync."""
    reg_dir = tmp_path / "registry"
    (reg_dir / "releases").mkdir(parents=True)
    with open("models/registry/champion.json", "r") as f:
        champ_src = json.load(f)
    active_id = champ_src["version_id"]
    target_model_dir = str(tmp_path / "models" / "wf_fold3")

    champ_src["model_dir"] = target_model_dir
    (reg_dir / "champion.json").write_text(json.dumps(champ_src, indent=2))
    (reg_dir / "registry.json").write_text(
        json.dumps({"active_champion_id": active_id, "versions": {active_id: dict(champ_src)}, "events": []}, indent=2)
    )
    (reg_dir / "releases" / f"{active_id}.json").write_text(json.dumps(champ_src, indent=2))

    seeded_dir = seed_ci_models(
        model_dir=None,
        force=True,
        seed_ci_registry=True,
        registry_dir=str(reg_dir),
    )
    assert Path(seeded_dir) == Path(target_model_dir)

    reg = ModelRegistry(registry_dir=str(reg_dir))
    champ = reg.get_champion()
    assert champ is not None
    ok, mismatches = reg.verify_checksums(champ)
    assert ok is True, f"Mismatches: {mismatches}"
    assert Path(reg_dir / "releases" / f"{active_id}.json").exists()
    rel_data = json.loads((reg_dir / "releases" / f"{active_id}.json").read_text())
    assert rel_data["artifact_checksums"] == champ["artifact_checksums"]


def test_contextual_engine_vacated_usage_causal_roster_tenure_no_pre_trade_leak(tmp_path: Path):
    """Mid-season trade acquisitions must not backfill false vacated_usage into earlier games."""
    db_file = tmp_path / "tenure.db"
    eng = sqlalchemy.create_engine(f"sqlite:///{db_file}")
    with eng.begin() as conn:
        conn.execute(sqlalchemy.text("CREATE TABLE players (master_player_id TEXT PRIMARY KEY, current_team_id INTEGER, position TEXT)"))
        conn.execute(sqlalchemy.text("CREATE TABLE games (game_id INTEGER PRIMARY KEY, start_time TEXT, season TEXT, home_team_id INTEGER, away_team_id INTEGER)"))
        conn.execute(sqlalchemy.text("CREATE TABLE team_matchup_metrics (game_id INTEGER, team_id INTEGER, rolling_def_rating REAL, rolling_pace_factor REAL, points_allowed_vs_sg REAL)"))
        conn.execute(sqlalchemy.text("CREATE TABLE player_game_logs (game_id INTEGER, player_id TEXT, minutes_played REAL, points REAL, rebounds REAL, assists REAL, turnovers REAL, steals REAL, blocks REAL, three_pointers_made REAL, usage_rate REAL, field_goals_attempted REAL, free_throws_attempted REAL, plus_minus REAL)"))
        conn.execute(sqlalchemy.text("INSERT INTO players VALUES ('star_1', 14, 'SG')"))

        # Insert 16 games in 2025-26 plus 2 prior season games in 2024-25 on same team 14
        base_dt = datetime(2025, 10, 22, 19, 0, tzinfo=timezone.utc)
        rows = []
        played_logs = []
        # 2024-25 prior games
        for idx, g_id in enumerate([101, 102]):
            dt = (datetime(2025, 3, 1, 19, 0, tzinfo=timezone.utc) + timedelta(days=2 * idx)).isoformat()
            rows.append({"game_id": g_id, "start_time": dt, "season": "2024-25", "home_team_id": 14, "away_team_id": 2})
            played_logs.append((g_id, "core_star", 34.0))

        for pos in range(16):
            g_id = 1000 + pos
            dt = (base_dt + timedelta(days=2 * pos)).isoformat()
            rows.append({"game_id": g_id, "start_time": dt, "season": "2025-26", "home_team_id": 14, "away_team_id": 2})
            # departed_star plays games 0..3 only; deadline_acq arrives game 10 and plays 10..15 (except game 13 DNP)
            if pos <= 3:
                played_logs.append((g_id, "departed_star", 30.0))
            if pos in (10, 11, 12, 14, 15):
                played_logs.append((g_id, "deadline_acq", 32.0))
            elif pos == 13:
                played_logs.append((g_id, "deadline_acq", 0.0))
            # core_star plays 0..14 and is DNP at game 15
            played_logs.append((g_id, "core_star", 0.0 if pos == 15 else 34.0))

        for r in rows:
            conn.execute(sqlalchemy.text("INSERT INTO games VALUES (:game_id, :start_time, :season, :home_team_id, :away_team_id)"), r)
        for g_id, pid, mins in played_logs:
            conn.execute(sqlalchemy.text(
                "INSERT INTO player_game_logs VALUES (:gid, :pid, :m, 15, 4, 4, 1, 1, 0, 2, 0.30, 12, 4, 5)"
            ), {"gid": g_id, "pid": pid, "m": mins})

    fe = ContextualFeatureEngine(db_uri=f"sqlite:///{db_file}")
    fe.get_co_stars = MagicMock(
        return_value=[
            {"player_id": "deadline_acq", "avg_usg": 0.34},
            {"player_id": "departed_star", "avg_usg": 0.31},
            {"player_id": "core_star", "avg_usg": 0.28},
        ]
    )

    hist_df = pd.DataFrame(
        [
            {
                "game_id": 101 + idx if idx < 2 else 1000 + (idx - 2),
                "start_time": (
                    datetime(2025, 3, 1, 19, 0, tzinfo=timezone.utc) + timedelta(days=2 * idx)
                    if idx < 2
                    else base_dt + timedelta(days=2 * (idx - 2))
                ).isoformat(),
                "season": "2024-25" if idx < 2 else "2025-26",
                "home_team_id": 14,
                "away_team_id": 2,
                "minutes_played": 34.0,
                "points": 22.0,
                "rebounds": 5.0,
                "assists": 4.0,
                "turnovers": 2.0,
                "steals": 1.0,
                "blocks": 0.0,
                "three_pointers_made": 2.0,
                "usage_rate": 0.26,
            }
            for idx in range(18)
        ]
    )
    def _exec_sql(stmt, params=None):
        sql_txt = str(stmt)
        res = MagicMock()
        if "FROM player_game_logs" in sql_txt:
            res.fetchall.return_value = played_logs
        else:
            res.fetchall.return_value = []
        return res

    mock_conn = MagicMock()
    mock_conn.execute.side_effect = _exec_sql
    with patch.object(fe.engine, "connect") as mock_connect:
        mock_connect.return_value.__enter__.return_value = mock_conn
        out = fe.build_player_feature_matrix("star_1", hist_df)
    vu = dict(zip(out["game_id"], out["vacated_usage"]))
    # Games 1000..1003: departed_star active, deadline_acq not yet arrived -> 0.0
    for g in range(1000, 1004):
        assert vu[g] == pytest.approx(0.0, abs=1e-9), f"Game {g} leaked future/absent player: {vu[g]}"
    # Games 1004..1009: within departed_star (+10) window (0.31), but deadline_acq (0.34) MUST NOT backfill
    for g in range(1004, 1010):
        assert vu[g] == pytest.approx(0.31, abs=1e-9), f"Game {g} leaked deadline_acq before debut: {vu[g]}"
    # Game 1013 (pos=13 <= l_pos+10): deadline_acq DNP (0.34) + departed_star (0.31)
    assert vu[1013] == pytest.approx(0.65, abs=1e-9)
    # Game 1014 (pos=14 > departed_star l_pos+10=13): departed_star dropped cleanly
    assert vu[1014] == pytest.approx(0.0, abs=1e-9)
    # Game 1015: counts core_star (0.28) ONLY
    assert vu[1015] == pytest.approx(0.28, abs=1e-9)


def test_live_discovery_teammate_usage_ignores_bench_when_engine_present(tmp_path: Path):
    """DB teammate usage alignment restricts live vacated_usage to true co-stars (>25 mpg, >0.25 usg)."""
    db_file = tmp_path / "live_vacated.db"
    eng = sqlalchemy.create_engine(f"sqlite:///{db_file}")
    with eng.begin() as conn:
        conn.execute(sqlalchemy.text("CREATE TABLE players (master_player_id TEXT PRIMARY KEY, current_team_id INTEGER, full_name TEXT)"))
        conn.execute(sqlalchemy.text("CREATE TABLE games (game_id INTEGER PRIMARY KEY, start_time TEXT)"))
        conn.execute(sqlalchemy.text("CREATE TABLE player_game_logs (game_id INTEGER, player_id TEXT, minutes_played REAL, usage_rate REAL)"))
        conn.execute(sqlalchemy.text("INSERT INTO players VALUES ('target_p', 14, 'Target Player'), ('star_teammate', 14, 'Star Teammate'), ('bench_p', 14, 'Bench Player')"))
        for i in range(6):
            gid = 900 + i
            dt = f"2026-11-0{i + 1}T19:00:00+00:00"
            conn.execute(sqlalchemy.text("INSERT INTO games VALUES (:gid, :dt)"), {"gid": gid, "dt": dt})
            conn.execute(sqlalchemy.text("INSERT INTO player_game_logs VALUES (:gid, 'star_teammate', 32.0, 0.31)"), {"gid": gid})
            conn.execute(sqlalchemy.text("INSERT INTO player_game_logs VALUES (:gid, 'bench_p', 10.0, 0.16)"), {"gid": gid})

    disc = KalshiNBADiscovery(
        engine=eng,
        player_lookup={
            "starteammate": {"player_id": "star_teammate", "position": "PG", "team_id": 14, "team_abbrev": "LAL"},
            "benchplayer": {"player_id": "bench_p", "position": "PF", "team_id": 14, "team_abbrev": "LAL"},
        },
        team_lookup={"LAL": 14},
    )
    vac = disc._compute_live_vacated_usage(
        player_id="target_p",
        team_id=14,
        player_team_abbr="LAL",
        cutoff_iso="2026-11-29T19:00:00+00:00",
        injury_map={
            "starteammate": {"status": "OUT", "team_abbrev": "LAL"},
            "benchplayer": {"status": "OUT", "team_abbrev": "LAL"},
        },
    )
    assert vac == pytest.approx(0.31, abs=1e-6)

