"""Offline tests for Stage 2 hardening: NBA tracking backoff/circuit-breaker & OOS validation gate."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from scrapers import backfill_tracking_data as btd
from scripts.validate_2026_27_oos import (
    _compute_causal_pi_series,
    evaluate_promotion_gate,
)
from src.drift_monitor import DriftAction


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
