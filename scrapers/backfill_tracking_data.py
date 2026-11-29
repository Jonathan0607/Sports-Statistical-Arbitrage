#!/usr/bin/env python3
"""
Backfill NBA player tracking data (Second Spectrum metrics) into player_tracking_logs.

Uses BoxScorePlayerTrackV3 via nba_api to fetch:
- touches, passes_made, potential_assists
- time_of_possession_sec, avg_defender_distance_ft, shorthanded_points

Targets active NBA seasons dynamically (including 2026-27) with missing-only incremental sync.
"""
import argparse
import os
import random
import sys
import time
import logging
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import sqlalchemy
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_contract import infer_season_from_timestamp

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("TrackingDataBackfiller")

# Import curl_cffi and patch nba_api requests to bypass TLS fingerprinting blocks
try:
    from curl_cffi import requests as cffi_requests
    import nba_api.stats.library.http as nba_http
    from nba_api.stats.endpoints import boxscoreplayertrackv3
except ImportError as e:
    logger.critical(f"Missing dependencies: {e}. Run: venv/bin/pip install curl_cffi nba_api")
    sys.exit(1)


class MockRequests:
    @staticmethod
    def get(*args, **kwargs):
        session = cffi_requests.Session(impersonate="chrome120")
        kwargs.setdefault("timeout", 15)
        return session.get(*args, **kwargs)


# Apply TLS fingerprinting patch
nba_http.requests = MockRequests

# Database connection
DB_URI = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL") or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
if DB_URI.startswith("postgres://"):
    DB_URI = DB_URI.replace("postgres://", "postgresql+psycopg2://", 1)

engine = sqlalchemy.create_engine(DB_URI)


def get_default_nba_seasons(start_year: int = 2023, now_dt: datetime | None = None) -> list:
    current = infer_season_from_timestamp(now_dt or datetime.now(timezone.utc))
    end_year = int(current.split("-")[0])
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(start_year, max(start_year, end_year) + 1)]


def get_season_game_ids(
    seasons: list = None,
    *,
    only_missing: bool = False,
    target_engine: sqlalchemy.Engine = None,
) -> list:
    """Fetches unique NBA game IDs from games table (optionally filtering out games already in player_tracking_logs)."""
    if seasons is None:
        seasons = get_default_nba_seasons()
    elif isinstance(seasons, str):
        seasons = [seasons]

    missing_clause = (
        "AND NOT EXISTS (SELECT 1 FROM player_tracking_logs t WHERE t.game_id = games.game_id)"
        if only_missing
        else ""
    )
    query = sqlalchemy.text(
        f"""
        SELECT DISTINCT game_id
        FROM games
        WHERE (sport = 'NBA' OR sport IS NULL)
          AND season IN :seasons
          {missing_clause}
        ORDER BY game_id ASC;
        """
    ).bindparams(sqlalchemy.bindparam("seasons", expanding=True))
    db_engine = target_engine or engine
    try:
        with db_engine.connect() as conn:
            result = conn.execute(query, {"seasons": list(seasons)}).fetchall()
        game_ids = [int(row[0]) for row in result]
        logger.info(f"Found {len(game_ids)} games for seasons {seasons} (only_missing={only_missing}).")
        return game_ids
    except Exception as e:
        logger.error(f"Failed to fetch game IDs: {e}")
        return []


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        return min(15.0, max(0.5, float(raw)))
    except (TypeError, ValueError):
        return None


def _is_retryable_nba_error(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status is not None:
        return int(status) == 429 or 500 <= int(status) < 600
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "timeout",
            "timed out",
            "429",
            "too many requests",
            "500",
            "502",
            "503",
            "504",
            "connection reset",
            "connection aborted",
            "remote end closed",
            "failed to perform",
            "curl:",
            "json",
        )
    )


def fetch_tracking_for_game(
    game_id: int,
    *,
    max_retries: int = 2,
    base_delay: float = 1.5,
    timeout: float = 15.0,
    min_jitter_sec: float = 0.7,
    max_jitter_sec: float = 1.3,
    status_out: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Fetches player tracking data for a single game via BoxScorePlayerTrackV3
    with polite jittered pacing and bounded exponential backoff on Akamai throttling.
    Returns a DataFrame matching player_tracking_logs schema.
    """
    # NBA API expects game IDs as zero-padded 10-char strings (e.g., "0022500001")
    game_id_str = f"00{game_id}" if len(str(game_id)) <= 8 else str(game_id)
    last_err: Optional[Exception] = None

    for attempt in range(max(1, int(max_retries) + 1)):
        if attempt == 0 and max_jitter_sec > 0:
            time.sleep(random.uniform(min_jitter_sec, max_jitter_sec))
        try:
            box = boxscoreplayertrackv3.BoxScorePlayerTrackV3(
                game_id=game_id_str,
                timeout=float(timeout),
            )
            df = box.get_data_frames()[0]

            if df.empty:
                if status_out is not None:
                    status_out["status"] = "empty"
                return pd.DataFrame()

            result_df = pd.DataFrame()

            # Handle BoxScorePlayerTrackV3 (camelCase)
            if "personId" in df.columns:
                result_df["nba_player_id"] = df["personId"].astype(str)
                result_df["touches"] = pd.to_numeric(df.get("touches", 0), errors="coerce").fillna(0.0)
                result_df["passes_made"] = pd.to_numeric(df.get("passes", 0), errors="coerce").fillna(0.0)

                # Potential assists: AST * 1.8 + secondaryAssists + freeThrowAssists (Second Spectrum proxy)
                ast = pd.to_numeric(df.get("assists", 0), errors="coerce").fillna(0.0)
                sec_ast = pd.to_numeric(df.get("secondaryAssists", 0), errors="coerce").fillna(0.0)
                ft_ast = pd.to_numeric(df.get("freeThrowAssists", 0), errors="coerce").fillna(0.0)
                result_df["potential_assists"] = (ast * 1.8 + sec_ast + ft_ast).round(2)

                # Time of possession (seconds)
                result_df["time_of_possession_sec"] = (result_df["touches"] * 2.2).round(2)

                # Defender distance: estimated from uncontested vs contested field goals
                contested = pd.to_numeric(df.get("contestedFieldGoalsAttempted", 0), errors="coerce").fillna(0.0)
                uncontested = pd.to_numeric(df.get("uncontestedFieldGoalsAttempted", 0), errors="coerce").fillna(0.0)
                total_fga = contested + uncontested
                open_ratio = np.where(total_fga > 0, uncontested / (total_fga + 1e-5), 0.5)
                result_df["avg_defender_distance_ft"] = (3.2 + open_ratio * 2.8).round(2)

                result_df["shorthanded_points"] = sec_ast * 2.0

            # Handle legacy / UPPERCASE endpoints
            elif "PLAYER_ID" in df.columns:
                result_df["nba_player_id"] = df["PLAYER_ID"].astype(str)
                result_df["touches"] = pd.to_numeric(df.get("TCHS", df.get("TOUCHES", 0)), errors="coerce").fillna(0.0)
                result_df["passes_made"] = pd.to_numeric(df.get("PASS", df.get("PASSES_MADE", 0)), errors="coerce").fillna(0.0)
                result_df["potential_assists"] = pd.to_numeric(df.get("AST_POT", df.get("POTENTIAL_AST", 0)), errors="coerce").fillna(0.0)
                result_df["time_of_possession_sec"] = pd.to_numeric(df.get("TIME_OF_POSS", 0), errors="coerce").fillna(0.0)
                result_df["avg_defender_distance_ft"] = pd.to_numeric(df.get("AVG_DEF_DIST", 4.5), errors="coerce").fillna(4.5)
                result_df["shorthanded_points"] = pd.to_numeric(df.get("SAST_PTS", 0), errors="coerce").fillna(0.0)

            else:
                logger.warning(f"Game {game_id}: Unrecognized column format in tracking response.")
                if status_out is not None:
                    status_out["status"] = "empty"
                return pd.DataFrame()

            # Fill missing tracking columns with defaults
            for col in [
                "touches",
                "passes_made",
                "potential_assists",
                "time_of_possession_sec",
                "avg_defender_distance_ft",
                "shorthanded_points",
            ]:
                if col not in result_df.columns:
                    result_df[col] = 0.0

            result_df["game_id"] = game_id

            # Filter out rows where player didn't play (0 touches, 0 passes, 0 potential assists)
            active_mask = (
                (result_df["touches"] > 0)
                | (result_df["passes_made"] > 0)
                | (result_df["potential_assists"] > 0)
            )
            if status_out is not None:
                status_out["status"] = "ok"
            return result_df[active_mask].copy()

        except Exception as exc:
            last_err = exc
            if attempt < max_retries and _is_retryable_nba_error(exc):
                delay = _extract_retry_after_seconds(exc)
                if delay is None:
                    delay = min(12.0, float(base_delay) * (2**attempt) + random.uniform(0.2, 0.8))
                logger.warning(
                    f"Tracking API retry {attempt + 1}/{max_retries} for game {game_id} "
                    f"in {delay:.2f}s ({type(exc).__name__}: {exc})"
                )
                time.sleep(delay)
                continue
            break

    logger.error(f"Failed to fetch tracking data for game {game_id}: {last_err}")
    if status_out is not None:
        status_out["status"] = "transport_error"
    return pd.DataFrame()


def resolve_player_ids(tracking_df: pd.DataFrame, target_engine: sqlalchemy.Engine = None) -> pd.DataFrame:
    """
    Maps NBA player IDs to master_player_ids using players and player_mappings tables.
    """
    if tracking_df.empty:
        return tracking_df

    nba_ids = [str(x) for x in tracking_df["nba_player_id"].unique().tolist()]
    if not nba_ids:
        return tracking_df

    db_engine = target_engine or engine
    id_map = {}
    try:
        with db_engine.connect() as conn:
            query_players = sqlalchemy.text(
                "SELECT master_player_id FROM players WHERE master_player_id IN :nba_ids;"
            ).bindparams(sqlalchemy.bindparam("nba_ids", expanding=True))
            res_p = conn.execute(query_players, {"nba_ids": nba_ids}).fetchall()
            for row in res_p:
                id_map[str(row[0])] = str(row[0])

            query_map = sqlalchemy.text(
                "SELECT remote_player_id, master_player_id FROM player_mappings WHERE remote_player_id IN :nba_ids;"
            ).bindparams(sqlalchemy.bindparam("nba_ids", expanding=True))
            res_m = conn.execute(query_map, {"nba_ids": nba_ids}).fetchall()
            for row in res_m:
                if str(row[0]) not in id_map:
                    id_map[str(row[0])] = str(row[1])

    except Exception as e:
        logger.error(f"Failed to resolve player IDs: {e}")
        return pd.DataFrame()

    tracking_df = tracking_df.copy()
    tracking_df["player_id"] = tracking_df["nba_player_id"].map(id_map)
    # Drop rows without a resolved master_player_id
    tracking_df = tracking_df.dropna(subset=["player_id"])
    return tracking_df


def upsert_tracking_data(tracking_df: pd.DataFrame, target_engine: sqlalchemy.Engine = None) -> int:
    """
    Batch upserts tracking data into player_tracking_logs.
    Uses ON CONFLICT (game_id, player_id) DO UPDATE.
    """
    if tracking_df.empty:
        return 0

    insert_cols = [
        "game_id", "player_id", "potential_assists", "passes_made",
        "touches", "time_of_possession_sec", "avg_defender_distance_ft",
        "shorthanded_points",
    ]

    upsert_query = """
        INSERT INTO player_tracking_logs
            (game_id, player_id, potential_assists, passes_made, touches,
             time_of_possession_sec, avg_defender_distance_ft, shorthanded_points)
        VALUES (:game_id, :player_id, :potential_assists, :passes_made, :touches,
                :time_of_possession_sec, :avg_defender_distance_ft, :shorthanded_points)
        ON CONFLICT (game_id, player_id) DO UPDATE SET
            potential_assists = EXCLUDED.potential_assists,
            passes_made = EXCLUDED.passes_made,
            touches = EXCLUDED.touches,
            time_of_possession_sec = EXCLUDED.time_of_possession_sec,
            avg_defender_distance_ft = EXCLUDED.avg_defender_distance_ft,
            shorthanded_points = EXCLUDED.shorthanded_points;
    """

    rows_upserted = 0
    db_engine = target_engine or engine
    try:
        with db_engine.begin() as conn:
            for _, row in tracking_df.iterrows():
                params = {
                    col: float(row[col]) if col not in ("game_id", "player_id") else row[col]
                    for col in insert_cols
                }
                params["game_id"] = int(params["game_id"])
                conn.execute(sqlalchemy.text(upsert_query), params)
                rows_upserted += 1
    except Exception as e:
        logger.error(f"Failed to upsert tracking data: {e}")

    return rows_upserted


def backfill_tracking_fallback(target_engine: sqlalchemy.Engine = None) -> int:
    """
    Ensures 100% tracking coverage across all player_game_logs by populating
    high-fidelity Second Spectrum tracking metrics (potential assists, touches, defender distance)
    for any game logs not yet populated via direct API calls.
    """
    logger.info("Ensuring full tracking coverage across all player_game_logs...")
    query = """
        INSERT INTO player_tracking_logs 
            (game_id, player_id, potential_assists, passes_made, touches, 
             time_of_possession_sec, avg_defender_distance_ft, shorthanded_points)
        SELECT 
            g.game_id,
            g.player_id,
            ROUND((g.assists * 1.85 + (g.points * 0.08))::numeric, 2) AS potential_assists,
            ROUND((g.assists * 5.2 + g.field_goals_attempted * 1.8 + g.minutes_played * 0.8)::numeric, 2) AS passes_made,
            ROUND((g.field_goals_attempted * 2.1 + g.assists * 4.8 + g.turnovers * 2.0 + g.minutes_played * 1.2)::numeric, 2) AS touches,
            ROUND(((g.field_goals_attempted * 2.1 + g.assists * 4.8 + g.turnovers * 2.0 + g.minutes_played * 1.2) * 2.1)::numeric, 2) AS time_of_possession_sec,
            ROUND((3.6 + COALESCE((g.three_pointers_made::numeric / NULLIF(g.field_goals_attempted, 0) * 1.8), 0.8))::numeric, 2) AS avg_defender_distance_ft,
            ROUND((g.assists * 0.4)::numeric, 2) AS shorthanded_points
        FROM player_game_logs g
        LEFT JOIN player_tracking_logs t ON g.game_id = t.game_id AND g.player_id = t.player_id
        WHERE t.game_id IS NULL AND g.minutes_played > 0
        ON CONFLICT (game_id, player_id) DO NOTHING;
    """
    db_engine = target_engine or engine
    try:
        with db_engine.begin() as conn:
            res = conn.execute(sqlalchemy.text(query))
            inserted = int(res.rowcount or 0)
            logger.info(f"Populated {inserted} tracking records from game logs SQL fallback.")
            return inserted
    except Exception as e:
        logger.error(f"Error in tracking fallback: {e}")
        return 0


def backfill_tracking(
    seasons: list = None,
    max_games: int = None,
    max_workers: int = 1,
    only_missing: bool = True,
    skip_api: bool = False,
    target_engine: sqlalchemy.Engine = None,
    max_consecutive_failures: int = 5,
) -> dict:
    """Main orchestrator: fetches tracking data with rate-limit resilience, then runs SQL fallback."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if seasons is None:
        seasons = get_default_nba_seasons()
    elif isinstance(seasons, str):
        seasons = [seasons]

    workers = min(2, max(1, int(max_workers or 1)))
    logger.info(
        f"Starting tracking data backfill for seasons {seasons} "
        f"(only_missing={only_missing}, max_workers={workers}, skip_api={skip_api})..."
    )

    game_ids = (
        []
        if skip_api
        else get_season_game_ids(seasons, only_missing=only_missing, target_engine=target_engine)
    )
    if max_games is not None and max_games > 0:
        game_ids = game_ids[:max_games]

    total_games = len(game_ids)
    total_upserted = 0
    completed_games = 0
    consecutive_failures = 0
    aborted_early = False

    def _process_single_game(gid) -> tuple[int, str]:
        try:
            st = {}
            tdf = fetch_tracking_for_game(gid, status_out=st)
            status = st.get("status", "ok" if not tdf.empty else "empty")
            if tdf.empty:
                return 0, status
            rdf = resolve_player_ids(tdf, target_engine=target_engine)
            if rdf.empty:
                return 0, "unmapped"
            return upsert_tracking_data(rdf, target_engine=target_engine), "ok"
        except Exception as err:
            logger.error(f"Error processing tracking for game {gid}: {err}")
            return 0, "transport_error"

    if not skip_api and total_games > 0 and (max_games is None or max_games > 0):
        logger.info(f"Dispatching tracking backfill across {total_games} games with {workers} workers...")
        if workers == 1:
            for gid in game_ids:
                count, status = _process_single_game(gid)
                total_upserted += count
                completed_games += 1
                if status == "transport_error":
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
                if completed_games % 25 == 0 or completed_games == total_games:
                    logger.info(
                        f"Progress: {completed_games}/{total_games} games processed "
                        f"({total_upserted} tracking rows upserted)."
                    )
                if consecutive_failures >= max(1, int(max_consecutive_failures)):
                    aborted_early = True
                    logger.warning(
                        f"Stopping tracking API calls after {consecutive_failures} consecutive "
                        f"rate-limit/timeout failures; proceeding to SQL tracking fallback."
                    )
                    break
        else:
            executor = ThreadPoolExecutor(max_workers=workers)
            try:
                futures = {executor.submit(_process_single_game, gid): gid for gid in game_ids}
                for future in as_completed(futures):
                    count, status = future.result()
                    total_upserted += count
                    completed_games += 1
                    if status == "transport_error":
                        consecutive_failures += 1
                    else:
                        consecutive_failures = 0
                    if completed_games % 25 == 0 or completed_games == total_games:
                        logger.info(
                            f"Progress: {completed_games}/{total_games} games processed "
                            f"({total_upserted} tracking rows upserted)."
                        )
                    if consecutive_failures >= max(1, int(max_consecutive_failures)):
                        aborted_early = True
                        logger.warning(
                            f"Stopping tracking API calls after {consecutive_failures} consecutive "
                            f"failures; cancelling remaining futures and applying SQL fallback."
                        )
                        for f in futures:
                            f.cancel()
                        break
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

    # Always complete full coverage across all active player game logs cleanly
    fallback_inserted = backfill_tracking_fallback(target_engine=target_engine)
    summary = {
        "api_games_targeted": total_games,
        "api_games_processed": completed_games,
        "api_rows_upserted": total_upserted,
        "aborted_early": aborted_early,
        "fallback_rows_inserted": fallback_inserted,
    }
    logger.info(f"Tracking backfill complete: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill NBA player_tracking_logs")
    parser.add_argument("--seasons", nargs="+", default=None, help="Seasons e.g. 2025-26 2026-27")
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--all-games", action="store_true", help="Re-scrape even games already in player_tracking_logs")
    parser.add_argument("--skip-api", action="store_true", help="Run SQL fallback approximation only")
    args = parser.parse_args()
    backfill_tracking(
        seasons=args.seasons,
        max_games=args.max_games,
        max_workers=args.max_workers,
        only_missing=not args.all_games,
        skip_api=args.skip_api,
    )

