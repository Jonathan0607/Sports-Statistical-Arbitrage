#!/usr/bin/env python3
"""Strict point-in-time out-of-sample 2026-27 NBA validation of active Registry Champion vs EWMA."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sqlalchemy
from dotenv import load_dotenv
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.drift_monitor import (
    DEFAULT_MONITORED_FEATURES,
    DriftAction,
    DriftMonitor,
    DriftThresholds,
    compute_brier_score,
    compute_ece,
    compute_log_loss,
)
from src.evaluate_fast import _compute_crps_batch
from src.feature_contract import (
    TARGET_METRICS,
    compute_causal_player_features,
    compute_target_rolling_features,
    get_active_feature_columns,
    predict_meta_ensemble,
)
from src.features import ContextualFeatureEngine
from src.model_registry import ModelRegistry
from src.models import get_default_priors
from src.serving.predictor import InferencePredictor

KALSHI_PRIMARY_TARGETS: Tuple[str, ...] = ("pts", "reb", "ast", "fg3m")
ALL_TARGETS: Tuple[str, ...] = ("pts", "reb", "ast", "fg3m", "stl", "blk", "tov")


def _compute_causal_pi_series(actuals: np.ndarray, mu_preds: np.ndarray, n_nb: float) -> np.ndarray:
    """Computes strict causal zero-inflation prob pi[t] using only rows < t for one player."""
    n_rows = len(actuals)
    if n_rows == 0:
        return np.zeros(0, dtype=float)
    zeros = (np.asarray(actuals, dtype=float) == 0.0).astype(float)
    prior_zeros = np.concatenate(([0.0], np.cumsum(zeros[:-1])))
    prior_counts = np.arange(n_rows, dtype=float)
    pi_raw = np.where(prior_counts > 0, prior_zeros / np.maximum(1.0, prior_counts), 0.0)
    mu_safe = np.maximum(np.asarray(mu_preds, dtype=float), 1e-6)
    p_nb = float(n_nb) / (float(n_nb) + mu_safe)
    p_zero_nb = np.power(p_nb, float(n_nb))
    pi = np.maximum(0.0, (pi_raw - p_zero_nb) / np.maximum(1e-9, 1.0 - p_zero_nb))
    return np.clip(pi, 0.0, 0.95)


def evaluate_target_frame(
    df_target: pd.DataFrame,
    *,
    target_key: str,
    model_bundle: Dict[str, Any],
    crps_sims: int = 5000,
    rng_seed: int = 42,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Evaluates Champion Meta-Ensemble vs EWMA and probabilistic calibration for one stat."""
    stat_col = TARGET_METRICS[target_key]
    active_cols = get_active_feature_columns(league="NBA", stat_col=stat_col)
    required = list(dict.fromkeys(active_cols + [stat_col, "bayesian_roll_stat", "roll_min"]))
    sub = df_target.dropna(subset=required).copy()
    sub = sub.sort_values(["player_id", "start_time", "game_id"], kind="mergesort").reset_index(drop=True)

    if sub.empty:
        return {
            "target": target_key,
            "n_rows": 0,
            "meta_mae": math.nan,
            "ewma_mae": math.nan,
            "mae_improvement_pct": 0.0,
            "meta_crps": math.nan,
            "ewma_crps": math.nan,
            "crps_improvement_pct": 0.0,
            "brier": math.nan,
            "log_loss": math.nan,
            "ece": math.nan,
        }, pd.DataFrame()

    ewma_base = sub["bayesian_roll_stat"].to_numpy(dtype=float)
    preds = predict_meta_ensemble(
        sub,
        active_cols,
        xgb_model=model_bundle.get("xgb"),
        lgb_model=model_bundle.get("lgb"),
        meta_data=model_bundle.get("meta", {}),
        ewma_baseline=ewma_base,
        league="NBA",
        stat_col=stat_col,
        roll_min=sub["roll_min"].to_numpy(dtype=float),
        xgb_categories=model_bundle.get("xgb_categories"),
    )
    meta_pred = np.maximum(0.001, np.asarray(preds["meta_prediction"], dtype=float))
    ewma_pred = np.maximum(0.001, np.asarray(ewma_base, dtype=float))
    actuals = sub[stat_col].to_numpy(dtype=float)

    meta_data = model_bundle.get("meta", {})
    alpha = float(meta_data.get("alpha", 0.25))
    n_nb = 1.0 / max(alpha, 1e-6)

    meta_crps = _compute_crps_batch(meta_pred, actuals, alpha, n_iters=crps_sims, rng_seed=rng_seed)
    ewma_crps = _compute_crps_batch(ewma_pred, actuals, alpha, n_iters=crps_sims, rng_seed=rng_seed + 1)

    # Synthetic Kalshi half-point threshold anchored cleanly to causal EWMA baseline
    thresholds = np.maximum(0.5, np.floor(ewma_pred) + 0.5)
    cutoffs = np.floor(thresholds).astype(int)
    pi_vals = sub.get("_causal_pi", pd.Series(np.zeros(len(sub)))).to_numpy(dtype=float)
    p_nb = n_nb / (n_nb + np.maximum(meta_pred, 1e-9))
    nb_cdfs = stats.nbinom.cdf(cutoffs, n_nb, p_nb)
    cdfs = pi_vals + (1.0 - pi_vals) * nb_cdfs
    probs_over = np.clip(1.0 - cdfs, 0.0, 1.0)
    outcomes = (actuals > thresholds).astype(float)

    meta_mae = float(np.mean(np.abs(meta_pred - actuals)))
    ewma_mae = float(np.mean(np.abs(ewma_pred - actuals)))
    mae_imp = ((ewma_mae - meta_mae) / max(1e-9, ewma_mae)) * 100.0
    m_crps = float(np.mean(meta_crps))
    e_crps = float(np.mean(ewma_crps))
    crps_imp = ((e_crps - m_crps) / max(1e-9, e_crps)) * 100.0
    ece, _ = compute_ece(probs_over, outcomes, n_bins=10)
    brier = compute_brier_score(probs_over, outcomes)
    logloss = compute_log_loss(probs_over, outcomes)

    sub["_stat_key"] = target_key
    summary = {
        "target": target_key,
        "n_rows": int(len(sub)),
        "meta_mae": meta_mae,
        "ewma_mae": ewma_mae,
        "mae_improvement_pct": mae_imp,
        "meta_crps": m_crps,
        "ewma_crps": e_crps,
        "crps_improvement_pct": crps_imp,
        "brier": brier,
        "log_loss": logloss,
        "ece": ece,
        "alpha": alpha,
    }
    return summary, sub


def evaluate_covariate_psi(
    snapshot_df: pd.DataFrame,
    *,
    reference_stats_path: str = "models/registry/reference_stats.json",
    thresholds: Optional[DriftThresholds] = None,
) -> Dict[str, Any]:
    """Evaluates covariate PSI & KS across monitored features using DriftMonitor stratification."""
    thresh = thresholds or DriftThresholds()
    monitor = DriftMonitor(db_url="sqlite:///:memory:", reference_stats_path=reference_stats_path, thresholds=thresh)
    ref_payload = monitor.reference_stats or {}
    ref_feats = ref_payload.get("features", {})
    by_target = ref_payload.get("by_target", {})

    feature_reports: Dict[str, Dict[str, Any]] = {}
    critical_features: List[str] = []
    warn_features: List[str] = []
    advisory_set = set(thresh.advisory_only_covariate_features or ())

    for feat_name in DEFAULT_MONITORED_FEATURES:
        ref_info = ref_feats.get(feat_name, {})
        rep, skipped = monitor._evaluate_feature_drift(
            feat_name=feat_name,
            ref_info=ref_info,
            snap_df=snapshot_df,
            by_target=by_target,
            min_samples=min(30, thresh.min_covariate_samples),
        )
        if skipped or rep is None:
            continue
        feature_reports[feat_name] = rep
        is_crit = rep["psi"] >= thresh.critical_psi or (
            rep["ks_pvalue"] <= thresh.critical_ks_pvalue and rep["ks_stat"] >= thresh.ks_critical_min_stat
        )
        if is_crit:
            if feat_name in advisory_set:
                warn_features.append(feat_name)
            else:
                critical_features.append(feat_name)
        elif rep["psi"] >= thresh.warn_psi:
            warn_features.append(feat_name)

    action = DriftAction.HEALTHY.value
    if len(critical_features) >= thresh.min_critical_covariate_features:
        action = DriftAction.CIRCUIT_BREAK_FALLBACK_EWMA.value
    elif critical_features or warn_features:
        action = DriftAction.WARN_RETRAIN.value

    return {
        "action": action,
        "critical_features": critical_features,
        "warn_features": warn_features,
        "features": feature_reports,
    }


def evaluate_promotion_gate(
    metrics_rows: Sequence[Dict[str, Any]],
    psi_report: Dict[str, Any],
    *,
    ece_limit: float = 0.08,
) -> Dict[str, Any]:
    """Strict Champion vs Challenger gate: keep Champion unless Kalshi props lose to EWMA or fail calibration."""
    primary = [r for r in metrics_rows if r["target"] in KALSHI_PRIMARY_TARGETS and r["n_rows"] > 0]
    failures: List[str] = []
    warnings: List[str] = []

    for r in primary:
        if r["meta_mae"] > r["ewma_mae"]:
            failures.append(f"{r['target']} Meta MAE ({r['meta_mae']:.3f}) worse than EWMA ({r['ewma_mae']:.3f})")
        if r["ece"] >= ece_limit:
            failures.append(f"{r['target']} ECE ({r['ece']:.4f}) >= {ece_limit:.2f}")

    if psi_report.get("action") == DriftAction.CIRCUIT_BREAK_FALLBACK_EWMA.value:
        failures.append(f"Covariate PSI critical features >= 2: {psi_report.get('critical_features')}")
    elif psi_report.get("critical_features"):
        warnings.append(f"Single critical PSI feature: {psi_report.get('critical_features')}")

    decision = "KEEP_CHAMPION" if not failures else "RETRAIN_CHALLENGER"
    return {
        "decision": decision,
        "go_for_burn_in": not failures,
        "failures": failures,
        "warnings": warnings,
    }


def run_2026_27_oos_validation(
    *,
    db_uri: str,
    model_dir: Optional[str] = None,
    eval_seasons: Sequence[str] = ("2026-27",),
    min_roll_min: float = 15.0,
    reference_stats_path: str = "models/registry/reference_stats.json",
    output_md_path: Optional[str] = "docs/oos_2026_27_validation.md",
    crps_sims: int = 5000,
) -> Dict[str, Any]:
    """Loads Postgres histories, computes causal 2026-27 features, evaluates Champion vs EWMA & PSI."""
    predictor = InferencePredictor(model_dir=model_dir, auto_connect_redis=False, log_predictions=False)
    registry = ModelRegistry()
    champ = registry.get_champion() or {}
    champ_id = predictor.model_version if model_dir is None else f"challenger:{model_dir}"

    engine = sqlalchemy.create_engine(db_uri)
    fe = ContextualFeatureEngine(db_uri=db_uri, league="NBA")
    priors = get_default_priors("NBA")

    with engine.connect() as conn:
        stmt = sqlalchemy.text(
            "SELECT DISTINCT g.player_id FROM player_game_logs g "
            "JOIN games gm ON g.game_id = gm.game_id "
            "WHERE (gm.sport = 'NBA' OR gm.sport IS NULL) AND gm.season IN :seasons"
        ).bindparams(sqlalchemy.bindparam("seasons", expanding=True))
        player_ids = [str(r[0]) for r in conn.execute(stmt, {"seasons": list(eval_seasons)}).fetchall()]
        pos_rows = conn.execute(sqlalchemy.text("SELECT master_player_id, position FROM players")).fetchall()
        player_positions = {str(r[0]): str(r[1] or "SG") for r in pos_rows}
        latest_game_dt = conn.execute(
            sqlalchemy.text(
                "SELECT MAX(start_time) FROM games WHERE (sport = 'NBA' OR sport IS NULL) AND season IN :seasons"
            ).bindparams(sqlalchemy.bindparam("seasons", expanding=True)),
            {"seasons": list(eval_seasons)},
        ).scalar()

    causal_player_frames: Dict[str, pd.DataFrame] = {}
    for pid in player_ids:
        df_p = fe.build_player_feature_matrix(pid, pd.DataFrame(), target_date=None)
        if df_p.empty or len(df_p) < 2:
            continue
        df_p = compute_causal_player_features(df_p, league="NBA")
        for stat_col in TARGET_METRICS.values():
            if stat_col not in df_p.columns:
                df_p[stat_col] = 0.0
        if "season" in df_p.columns and df_p["season"].isin(list(eval_seasons)).any():
            causal_player_frames[pid] = df_p

    metrics_rows: List[Dict[str, Any]] = []
    psi_frames: List[pd.DataFrame] = []

    for target_key in ALL_TARGETS:
        bundle = predictor.models.get(target_key)
        if not bundle:
            continue
        stat_col = TARGET_METRICS[target_key]
        alpha = float(bundle.get("meta", {}).get("alpha", 0.25))
        n_nb = 1.0 / max(alpha, 1e-6)

        target_chunks: List[pd.DataFrame] = []
        for pid, df_p in causal_player_frames.items():
            pos = player_positions.get(pid, "SG")
            df_t = compute_target_rolling_features(
                df_p,
                stat_col=stat_col,
                position=pos,
                cached_priors=priors,
                league="NBA",
            )
            df_t["_causal_pi"] = _compute_causal_pi_series(
                df_t[stat_col].to_numpy(dtype=float),
                df_t["bayesian_roll_stat"].to_numpy(dtype=float),
                n_nb=n_nb,
            )
            sub_t = df_t[df_t["season"].isin(list(eval_seasons))].copy()
            if not sub_t.empty:
                target_chunks.append(sub_t)

        if not target_chunks:
            continue
        eval_df = pd.concat(target_chunks, ignore_index=True)
        rot_df = eval_df[pd.to_numeric(eval_df["roll_min"], errors="coerce") >= float(min_roll_min)].copy()

        row_metrics, evaluated_df = evaluate_target_frame(
            rot_df,
            target_key=target_key,
            model_bundle=bundle,
            crps_sims=crps_sims,
        )
        metrics_rows.append(row_metrics)
        if not evaluated_df.empty and target_key in KALSHI_PRIMARY_TARGETS:
            keep_cols = ["player_id", "game_id", "_stat_key"] + [
                c for c in DEFAULT_MONITORED_FEATURES if c in evaluated_df.columns
            ]
            psi_frames.append(evaluated_df[keep_cols])

    psi_input = pd.concat(psi_frames, ignore_index=True) if psi_frames else pd.DataFrame()
    psi_report = evaluate_covariate_psi(psi_input, reference_stats_path=reference_stats_path)
    gate = evaluate_promotion_gate(metrics_rows, psi_report)

    first_bundle = next(iter(predictor.models.values()), {})
    resolved_train_seasons = (
        first_bundle.get("meta", {}).get("train_seasons")
        or champ.get("train_seasons")
        or ["2023-24", "2024-25"]
    )
    report_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion_version": champ_id,
        "train_seasons": list(resolved_train_seasons),
        "eval_seasons": list(eval_seasons),
        "latest_db_game_date": str(latest_game_dt) if latest_game_dt is not None else None,
        "min_roll_min": float(min_roll_min),
        "players_evaluated": len(causal_player_frames),
        "metrics": metrics_rows,
        "psi": psi_report,
        "gate": gate,
    }

    if output_md_path:
        md = format_validation_markdown(report_payload)
        out_p = Path(output_md_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")

    return report_payload


def format_validation_markdown(payload: Dict[str, Any]) -> str:
    """Renders structured Markdown validation scorecard for docs/oos_2026_27_validation.md."""
    gate = payload["gate"]
    psi = payload["psi"]
    lines = [
        "# 2026-27 NBA Out-of-Sample Champion Validation",
        "",
        f"- **Evaluated At (UTC):** `{payload['evaluated_at_utc']}`",
        f"- **Deployed Champion:** `{payload['champion_version']}` (trained on `{', '.join(payload.get('train_seasons', []))}`)",
        f"- **OOS Evaluation Season(s):** `{', '.join(payload['eval_seasons'])}` (latest game `{payload.get('latest_db_game_date')}`)",
        f"- **Filter:** Strict causal point-in-time (`roll_min >= {payload['min_roll_min']:.1f}`, zero future leakage), `{payload['players_evaluated']}` players",
        f"- **Gate Verdict:** **{gate['decision']}** (`go_for_burn_in={gate['go_for_burn_in']}`)",
        "",
        "## Per-Target Champion vs. EWMA Baseline & Calibration",
        "",
        "| Target | Scope | Rotation Rows (`n`) | Champion MAE | EWMA MAE | MAE Imp (%) | Champion CRPS | EWMA CRPS | Brier | Log Loss | ECE |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in payload["metrics"]:
        scope = "Kalshi Prop" if r["target"] in KALSHI_PRIMARY_TARGETS else "Secondary"
        lines.append(
            f"| `{r['target']}` | {scope} | {r['n_rows']} | {r['meta_mae']:.3f} | {r['ewma_mae']:.3f} | "
            f"{r['mae_improvement_pct']:+.2f}% | {r['meta_crps']:.3f} | {r['ewma_crps']:.3f} | "
            f"{r['brier']:.4f} | {r['log_loss']:.4f} | {r['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2026-27 Covariate PSI vs. Champion Reference Stats",
            "",
            f"- **Drift Governance Action:** `{psi['action']}`",
            f"- **Critical Features:** `{psi['critical_features']}` | **Warn Features:** `{psi['warn_features']}`",
            "",
            "| Feature | Samples | Stratified | Ref Mean | 2026-27 Mean | PSI | KS Stat | KS p-val |",
            "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for feat_name, rep in psi.get("features", {}).items():
        lines.append(
            f"| `{feat_name}` | {rep['sample_count']} | {'Yes' if rep.get('stratified') else 'No'} | "
            f"{rep['reference_mean']:.3f} | {rep['current_mean']:.3f} | {rep['psi']:.4f} | "
            f"{rep['ks_stat']:.4f} | {rep['ks_pvalue']:.2e} |"
        )

    lines.extend(["", "## Go / No-Go Decision Notes", ""])
    if gate["failures"]:
        lines.append("**Failures:**")
        for fmsg in gate["failures"]:
            lines.append(f"- {fmsg}")
    else:
        lines.append("- Champion strictly outperforms EWMA MAE on all primary Kalshi prop targets (`pts`, `reb`, `ast`, `fg3m`) with `ECE < 0.08` and healthy 2026-27 covariate governance.")
    if gate["warnings"]:
        lines.append("- **Warnings:** " + "; ".join(gate["warnings"]))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Out-of-sample 2026-27 Champion vs EWMA evaluation")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--seasons", nargs="+", default=["2026-27"])
    parser.add_argument("--min-roll-min", type=float, default=15.0)
    parser.add_argument("--crps-sims", type=int, default=5000)
    parser.add_argument("--output", default="docs/oos_2026_27_validation.md")
    args = parser.parse_args()

    db_uri = (
        os.getenv("POSTGRES_URI")
        or os.getenv("DATABASE_URL")
        or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
    )
    if db_uri.startswith("postgres://"):
        db_uri = db_uri.replace("postgres://", "postgresql+psycopg2://", 1)

    res = run_2026_27_oos_validation(
        db_uri=db_uri,
        model_dir=args.model_dir,
        eval_seasons=args.seasons,
        min_roll_min=args.min_roll_min,
        output_md_path=args.output or None,
        crps_sims=args.crps_sims,
    )
    print(format_validation_markdown(res))


if __name__ == "__main__":
    main()
