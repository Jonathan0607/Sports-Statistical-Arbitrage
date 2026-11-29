"""Rebuild stratified DriftMonitor reference distributions from PostgreSQL sports_db."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import sqlalchemy
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.drift_monitor import (
    DEFAULT_MONITORED_FEATURES,
    STRATIFIED_MONITORED_FEATURES,
    build_reference_stats,
)
from src.feature_contract import (
    TARGET_METRICS,
    compute_causal_player_features,
    compute_target_rolling_features,
)
from src.features import ContextualFeatureEngine
from src.model_registry import ModelRegistry
from src.models import get_default_priors

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RebuildReferenceStats")


def rebuild_nba_reference_stats(
    *,
    db_uri: str,
    output_path: str = "models/registry/reference_stats.json",
    train_seasons: List[str] = ("2023-24", "2024-25"),
    min_roll_min: float = 15.0,
    targets: List[str] = ("pts", "reb", "ast", "fg3m"),
) -> Dict:
    engine = sqlalchemy.create_engine(db_uri)
    fe = ContextualFeatureEngine(db_uri=db_uri, league="NBA")
    priors = get_default_priors("NBA")

    with engine.connect() as conn:
        stmt = sqlalchemy.text(
            "SELECT DISTINCT g.player_id FROM player_game_logs g "
            "JOIN games gm ON g.game_id = gm.game_id "
            "WHERE gm.sport = 'NBA' AND gm.season IN :train_seasons"
        ).bindparams(sqlalchemy.bindparam("train_seasons", expanding=True))
        player_ids = [str(r[0]) for r in conn.execute(stmt, {"train_seasons": list(train_seasons)}).fetchall()]

        cutoff_stmt = sqlalchemy.text(
            "SELECT MAX(start_time) FROM games WHERE sport = 'NBA' AND season IN :train_seasons"
        ).bindparams(sqlalchemy.bindparam("train_seasons", expanding=True))
        max_dt = conn.execute(cutoff_stmt, {"train_seasons": list(train_seasons)}).scalar()
        train_cutoff = (
            (pd.to_datetime(max_dt, utc=True) + pd.Timedelta(seconds=1)).isoformat()
            if max_dt is not None
            else None
        )

        pos_rows = conn.execute(sqlalchemy.text("SELECT master_player_id, position FROM players")).fetchall()
        player_positions = {str(r[0]): str(r[1] or "SG") for r in pos_rows}

    logger.info(f"Building feature matrices for {len(player_ids)} NBA players (seasons={list(train_seasons)})...")
    player_frames: Dict[str, pd.DataFrame] = {}
    for pid in player_ids:
        try:
            df_p = fe.build_player_feature_matrix(pid, pd.DataFrame(), target_date=train_cutoff)
            if train_seasons and not df_p.empty and "season" in df_p.columns:
                df_p = df_p[df_p["season"].isin(list(train_seasons))].copy()
            if df_p.empty or len(df_p) < 5:
                continue
            df_p = compute_causal_player_features(df_p, league="NBA")
            for stat_col in TARGET_METRICS.values():
                if stat_col not in df_p.columns:
                    df_p[stat_col] = 0.0
            player_frames[pid] = df_p
        except Exception as exc:
            logger.warning(f"Skipping player {pid} during reference build: {exc}")

    # Align target-specific frames for prop-eligible rotation players (roll_min >= min_roll_min)
    combined_chunks: List[pd.DataFrame] = []
    monitored_cols = list(DEFAULT_MONITORED_FEATURES)
    for target_key in targets:
        stat_col = TARGET_METRICS[target_key]
        t_rows: List[pd.DataFrame] = []
        for pid, df_p in player_frames.items():
            pos = player_positions.get(pid, "SG")
            df_t = compute_target_rolling_features(
                df_p,
                stat_col=stat_col,
                position=pos,
                cached_priors=priors,
                league="NBA",
            )
            valid_mask = pd.to_numeric(df_t["roll_min"], errors="coerce") >= float(min_roll_min)
            sub = df_t.loc[valid_mask].copy()
            if sub.empty:
                continue
            sub["stat_key"] = target_key
            keep = ["stat_key"] + [c for c in monitored_cols if c in sub.columns]
            t_rows.append(sub[keep])
        if t_rows:
            combined_chunks.append(pd.concat(t_rows, ignore_index=True))

    if not combined_chunks:
        raise RuntimeError("No valid rotation feature rows built from database.")

    full_df = pd.concat(combined_chunks, ignore_index=True)
    champion = ModelRegistry().get_champion()
    champ_id = champion.get("version_id") if isinstance(champion, dict) else None

    payload = build_reference_stats(
        full_df,
        features=DEFAULT_MONITORED_FEATURES,
        stratify_col="stat_key",
        stratified_features=STRATIFIED_MONITORED_FEATURES,
        output_path=output_path,
        metadata={
            "train_seasons": list(train_seasons),
            "champion_version": champ_id,
            "min_roll_min": float(min_roll_min),
            "targets": list(targets),
            "stratified_features": list(STRATIFIED_MONITORED_FEATURES),
            "rotation_filtered": True,
        },
    )
    return payload


def resolve_reference_seasons(explicit_seasons: List[str] | None = None) -> List[str]:
    """Defaults to the active champion's train_seasons so covariate PSI stays aligned with deployed weights."""
    if explicit_seasons:
        return list(explicit_seasons)
    champion = ModelRegistry().get_champion()
    if isinstance(champion, dict) and champion.get("train_seasons"):
        return [str(s) for s in champion["train_seasons"]]
    return ["2023-24", "2024-25"]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Rebuild stratified DriftMonitor reference_stats.json")
    parser.add_argument("--output", default="models/registry/reference_stats.json")
    parser.add_argument("--min-roll-min", type=float, default=15.0)
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=None,
        help="Explicit NBA seasons; defaults to champion.json train_seasons so PSI matches deployed weights.",
    )
    args = parser.parse_args()

    db_uri = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL") or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
    if db_uri.startswith("postgres://"):
        db_uri = db_uri.replace("postgres://", "postgresql+psycopg2://", 1)

    seasons = resolve_reference_seasons(args.seasons)
    payload = rebuild_nba_reference_stats(
        db_uri=db_uri,
        output_path=args.output,
        train_seasons=seasons,
        min_roll_min=args.min_roll_min,
    )
    print("Rebuilt reference_stats:", args.output, "seasons:", seasons, "n_rows:", payload["n_rows"])
    for k, v in payload["features"].items():
        print(f"  {k}: mean={v['mean']:.4f}, std={v['std']:.4f}, degenerate={v['degenerate']}")
    print("Stratified targets:", list(payload.get("by_target", {}).keys()))


if __name__ == "__main__":
    main()
