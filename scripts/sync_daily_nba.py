"""Unified idempotent daily/backfill NBA ingestion CLI for PostgreSQL sports_db + Redis."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from typing import List, Optional

import sqlalchemy
from dotenv import load_dotenv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(REPO_ROOT)
load_dotenv(os.path.join(REPO_ROOT, ".env"))

from src.feature_contract import infer_season_from_timestamp

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("SyncDailyNBA")


def resolve_sync_seasons(
    explicit_seasons: Optional[List[str]] = None,
    *,
    now_dt: Optional[datetime] = None,
) -> List[str]:
    """Resolves seasons to sync, defaulting cleanly to the active NBA season (e.g. '2026-27')."""
    if explicit_seasons:
        return [str(s).strip() for s in explicit_seasons if str(s).strip()]
    return [infer_season_from_timestamp(now_dt or datetime.now(timezone.utc))]


def sync_nba_pipeline(
    *,
    seasons: Optional[List[str]] = None,
    skip_tracking_api: bool = False,
    max_tracking_api_games: Optional[int] = 150,
    max_workers: int = 1,
    refresh_redis: bool = True,
    rebuild_ref_stats: bool = False,
) -> dict:
    """Runs idempotent NBA box-score, matchup metrics, tracking logs, and Redis sync in dependency order."""
    from scrapers.backfill_games_and_metrics import backfill_matchup_metrics
    from scrapers.backfill_tracking_data import backfill_tracking, backfill_tracking_fallback
    from scrapers.fetch_recent_logs import backfill_all_seasons

    target_seasons = resolve_sync_seasons(seasons)
    workers = min(2, max(1, int(max_workers or 1)))
    logger.info(f"Starting idempotent NBA data sync for seasons={target_seasons} (max_workers={workers})...")

    # 1 & 2. Upsert parent games, players, player_mappings, and player_game_logs
    logs_df = backfill_all_seasons(seasons=target_seasons)

    # 3. Recompute and upsert team_matchup_metrics + player positions cleanly
    if not logs_df.empty:
        backfill_matchup_metrics(logs_df)

    # 4. Sync missing player_tracking_logs (rate-limit resilient API calls + guaranteed SQL fallback)
    tracking_summary: dict = {}
    try:
        tracking_summary = backfill_tracking(
            seasons=target_seasons,
            max_games=max_tracking_api_games,
            max_workers=workers,
            only_missing=True,
            skip_api=skip_tracking_api,
        )
    except Exception as exc:
        logger.warning(f"Tracking API sync failed ({exc}); running SQL tracking proxy fallback...")
        fb_rows = backfill_tracking_fallback()
        tracking_summary = {"error": str(exc), "fallback_rows_inserted": fb_rows}

    # 5. Refresh Redis feature store history windows
    if refresh_redis:
        from src.sync_feature_store import sync_postgres_to_redis

        asyncio.run(sync_postgres_to_redis("NBA"))

    # 6. Optional reference stats rebuild when retraining/updating champion seasons
    if rebuild_ref_stats:
        from scripts.rebuild_reference_stats import rebuild_nba_reference_stats, resolve_reference_seasons

        db_uri = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL") or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
        if db_uri.startswith("postgres://"):
            db_uri = db_uri.replace("postgres://", "postgresql+psycopg2://", 1)
        rebuild_nba_reference_stats(
            db_uri=db_uri,
            train_seasons=resolve_reference_seasons(None),
        )

    db_uri = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL") or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
    if db_uri.startswith("postgres://"):
        db_uri = db_uri.replace("postgres://", "postgresql+psycopg2://", 1)
    engine = sqlalchemy.create_engine(db_uri)
    with engine.connect() as conn:
        latest_dt = conn.execute(
            sqlalchemy.text("SELECT MAX(start_time) FROM games WHERE sport = 'NBA' OR sport IS NULL")
        ).scalar()
        cov_row = conn.execute(
            sqlalchemy.text(
                """
                SELECT
                    COUNT(g.log_id) FILTER (WHERE gm.season IN :seasons AND g.minutes_played > 0) AS active_target,
                    COUNT(t.game_id) FILTER (WHERE gm.season IN :seasons AND g.minutes_played > 0) AS tracked_target,
                    COUNT(g.log_id) FILTER (WHERE g.minutes_played > 0) AS active_all,
                    COUNT(t.game_id) FILTER (WHERE g.minutes_played > 0) AS tracked_all
                FROM player_game_logs g
                JOIN games gm ON g.game_id = gm.game_id
                LEFT JOIN player_tracking_logs t ON g.game_id = t.game_id AND g.player_id = t.player_id
                WHERE (gm.sport = 'NBA' OR gm.sport IS NULL)
                """
            ).bindparams(sqlalchemy.bindparam("seasons", expanding=True)),
            {"seasons": target_seasons},
        ).fetchone()

    active_target = int(cov_row[0] or 0) if cov_row else 0
    tracked_target = int(cov_row[1] or 0) if cov_row else 0
    active_all = int(cov_row[2] or 0) if cov_row else 0
    tracked_all = int(cov_row[3] or 0) if cov_row else 0
    cov_pct_target = round((100.0 * tracked_target / active_target), 2) if active_target else 0.0
    cov_pct_all = round((100.0 * tracked_all / active_all), 2) if active_all else 0.0

    summary = {
        "seasons": target_seasons,
        "rows_synced": int(len(logs_df)),
        "latest_db_game_date": str(latest_dt) if latest_dt is not None else None,
        "tracking": tracking_summary,
        "tracking_coverage_pct_target": cov_pct_target,
        "tracking_coverage_pct_all": cov_pct_all,
        "active_logs_target": active_target,
        "tracked_logs_target": tracked_target,
    }
    logger.info(f"Daily NBA sync complete: {summary}")
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incremental NBA 2026-27+ Postgres & Redis sync CLI")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=None,
        help="Seasons to sync (defaults to active NBA season from current date, e.g. 2026-27)",
    )
    parser.add_argument(
        "--skip-tracking-api",
        action="store_true",
        default=False,
        help="Skip BoxScorePlayerTrackV3 HTTP calls and use instant SQL tracking fallback only",
    )
    parser.add_argument("--max-tracking-api-games", type=int, default=150)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--no-redis", action="store_true", default=False)
    parser.add_argument("--rebuild-reference-stats", action="store_true", default=False)
    return parser.parse_args(argv)


if __name__ == "__main__":
    load_dotenv()
    args = parse_args()
    sync_nba_pipeline(
        seasons=args.seasons,
        skip_tracking_api=args.skip_tracking_api,
        max_tracking_api_games=args.max_tracking_api_games,
        max_workers=args.max_workers,
        refresh_redis=not args.no_redis,
        rebuild_ref_stats=args.rebuild_reference_stats,
    )
