#!/usr/bin/env python3
import argparse
import os
import sys
import logging
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import sqlalchemy
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_contract import infer_season_from_timestamp

# Load environment variables
load_dotenv()

# Initialize explicit logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DataBackfiller")

# Import curl_cffi and patch nba_api requests to bypass TLS fingerprinting blocks
try:
    from curl_cffi import requests as cffi_requests
    import nba_api.stats.library.http as nba_http
    from nba_api.stats.endpoints import leaguegamelog
except ImportError as e:
    logger.critical(f"Missing dependencies: {e}. Run: venv/bin/pip install curl_cffi nba_api")
    sys.exit(1)

class MockRequests:
    @staticmethod
    def get(*args, **kwargs):
        session = cffi_requests.Session(impersonate="chrome120")
        if 'timeout' not in kwargs:
            kwargs['timeout'] = 30
        return session.get(*args, **kwargs)

# Apply TLS fingerprinting patch
nba_http.requests = MockRequests

# Normalizing connection string for SQLAlchemy context managers
DB_URI = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL") or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
if DB_URI.startswith("postgres://"):
    DB_URI = DB_URI.replace("postgres://", "postgresql+psycopg2://", 1)

engine = sqlalchemy.create_engine(DB_URI)

_TEAM_ABBR_MAP = {
    "BRK": "BKN",
    "PHO": "PHX",
    "CHO": "CHA",
    "GS": "GSW",
    "NY": "NYK",
    "NO": "NOP",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}


def get_default_nba_seasons(start_year: int = 2023, now_dt: datetime | None = None) -> list[str]:
    """Builds NBA season tags dynamically from start_year through current active NBA season."""
    current = infer_season_from_timestamp(now_dt or datetime.now(timezone.utc))
    end_start_year = int(current.split("-")[0])
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(start_year, max(start_year, end_start_year) + 1)]


def normalize_nba_team_abbrev(abbrev: str | None) -> str:
    raw = str(abbrev or "").strip().upper()
    return _TEAM_ABBR_MAP.get(raw, raw)

def extract_minutes(min_str) -> float:
    """Parses string 'MM:SS' or raw float values from NBA API logs safely."""
    if pd.isna(min_str) or not min_str:
        return 0.0
    if isinstance(min_str, (int, float)):
        return float(min_str)
    try:
        if ":" in str(min_str):
            parts = str(min_str).split(":")
            return float(parts[0]) + (float(parts[1]) / 60.0)
        return float(min_str)
    except Exception:
        return 0.0

def _parse_matchup_teams(matchup: str, team_map: dict[str, int]) -> tuple[int | None, int | None]:
    raw = str(matchup or "")
    if " @ " in raw:
        away_raw, home_raw = raw.split(" @ ", 1)
    elif " vs. " in raw:
        home_raw, away_raw = raw.split(" vs. ", 1)
    else:
        return None, None
    home_id = team_map.get(normalize_nba_team_abbrev(home_raw))
    away_id = team_map.get(normalize_nba_team_abbrev(away_raw))
    return home_id, away_id


def backfill_season_logs(season: str, season_type: str, target_engine: sqlalchemy.Engine | None = None) -> pd.DataFrame:
    """Fetches full box score logs from API for a specific season and upserts games/players/logs to Postgres."""
    db_engine = target_engine or engine
    logger.info(f"Querying stats.nba.com for {season} {season_type} dataset...")

    try:
        raw_log = leaguegamelog.LeagueGameLog(
            season=season,
            player_or_team_abbreviation='P',
            season_type_all_star=season_type
        )
        df = raw_log.get_data_frames()[0]
    except Exception as e:
        logger.error(f"Failed pulling data from NBA API endpoint for {season} {season_type}: {e}")
        return pd.DataFrame()

    if df.empty:
        logger.warning(f"No records returned for {season} {season_type}")
        return pd.DataFrame()

    df = df.copy()
    df["season"] = season
    logger.info(f"Ingesting {len(df)} prospective logs for {season} {season_type}...")

    with db_engine.begin() as conn:
        team_rows = conn.execute(
            sqlalchemy.text("SELECT team_id, abbreviation FROM teams WHERE sport = 'NBA' OR sport IS NULL")
        ).fetchall()
        team_map = {normalize_nba_team_abbrev(r[1]): int(r[0]) for r in team_rows if r[1]}

        # Step 0: Upsert parent game rows first so player_game_logs FK always succeeds
        unique_games = df[['GAME_ID', 'GAME_DATE', 'MATCHUP']].drop_duplicates(subset=['GAME_ID'])
        for _, g_row in unique_games.iterrows():
            home_id, away_id = _parse_matchup_teams(str(g_row['MATCHUP']), team_map)
            if not home_id or not away_id:
                continue
            conn.execute(
                sqlalchemy.text("""
                    INSERT INTO games (game_id, sport, home_team_id, away_team_id, game_status, start_time, season)
                    VALUES (:game_id, 'NBA', :home_id, :away_id, 'FINAL', :start_time, :season)
                    ON CONFLICT (game_id) DO UPDATE SET
                        season = EXCLUDED.season,
                        start_time = EXCLUDED.start_time,
                        home_team_id = EXCLUDED.home_team_id,
                        away_team_id = EXCLUDED.away_team_id;
                """),
                {
                    "game_id": int(g_row['GAME_ID']),
                    "home_id": home_id,
                    "away_id": away_id,
                    "start_time": pd.to_datetime(g_row['GAME_DATE'], utc=True),
                    "season": season,
                },
            )

        # Step 1: Ensure missing entities & rookies are registered in 'players' with resolved current_team_id
        unique_players = df[['PLAYER_ID', 'PLAYER_NAME', 'TEAM_ABBREVIATION']].drop_duplicates()
        for _, row in unique_players.iterrows():
            pid = str(row['PLAYER_ID'])
            pname = str(row['PLAYER_NAME'])
            team = normalize_nba_team_abbrev(row['TEAM_ABBREVIATION'])
            tid = team_map.get(team)

            conn.execute(
                sqlalchemy.text("""
                    INSERT INTO players (master_player_id, full_name, team_abbrev, position, sport, is_active, current_team_id)
                    VALUES (:pid, :name, :team, 'SG', 'NBA', TRUE, :tid)
                    ON CONFLICT (master_player_id) DO UPDATE
                    SET full_name = EXCLUDED.full_name,
                        team_abbrev = EXCLUDED.team_abbrev,
                        current_team_id = COALESCE(EXCLUDED.current_team_id, players.current_team_id),
                        is_active = TRUE;
                """),
                {"pid": pid, "name": pname, "team": team, "tid": tid}
            )

            for book in ['DraftKings', 'PrizePicks', 'Pinnacle', 'Kalshi']:
                conn.execute(
                    sqlalchemy.text("""
                        INSERT INTO player_mappings (book_name, remote_player_name, master_player_id, remote_player_id)
                        VALUES (:book, :remote_name, :pid, :pid)
                        ON CONFLICT (book_name, remote_player_name) DO NOTHING;
                    """),
                    {"book": book, "remote_name": pname, "pid": pid}
                )
                conn.execute(
                    sqlalchemy.text("""
                        INSERT INTO player_mappings (book_name, remote_player_name, master_player_id, remote_player_id)
                        VALUES (:book, :remote_name, :pid, :pid)
                        ON CONFLICT (book_name, remote_player_name) DO NOTHING;
                    """),
                    {"book": book, "remote_name": pname.lower(), "pid": pid}
                )

        # Step 2: Batch upsert player_game_logs with ON CONFLICT (game_id, player_id)
        records = []
        for _, log in df.iterrows():
            game_id = int(log['GAME_ID'])
            player_id = str(log['PLAYER_ID'])
            mp = extract_minutes(log['MIN'])
            pts = int(log['PTS']) if not pd.isna(log['PTS']) else 0
            reb = int(log['REB']) if not pd.isna(log['REB']) else 0
            ast = int(log['AST']) if not pd.isna(log['AST']) else 0
            tov = int(log['TOV']) if not pd.isna(log['TOV']) else 0
            stl = int(log['STL']) if not pd.isna(log['STL']) else 0
            blk = int(log['BLK']) if not pd.isna(log['BLK']) else 0
            fgm = int(log['FGM']) if not pd.isna(log['FGM']) else 0
            fga = int(log['FGA']) if not pd.isna(log['FGA']) else 0
            fg3m = int(log['FG3M']) if not pd.isna(log['FG3M']) else 0
            ftm = int(log['FTM']) if not pd.isna(log['FTM']) else 0
            fta = int(log['FTA']) if not pd.isna(log['FTA']) else 0
            pm = int(log['PLUS_MINUS']) if not pd.isna(log['PLUS_MINUS']) else 0

            # Compute usage_rate
            usg = float(np.clip((pts + 1.5 * ast + tov) / (mp * 2.0 + 1e-5), 0.05, 0.45)) if mp > 0 else 0.05

            records.append({
                "game_id": game_id,
                "player_id": player_id,
                "mp": mp,
                "pts": pts,
                "reb": reb,
                "ast": ast,
                "tov": tov,
                "stl": stl,
                "blk": blk,
                "fgm": fgm,
                "fga": fga,
                "fg3m": fg3m,
                "ftm": ftm,
                "fta": fta,
                "pm": pm,
                "usg": usg
            })

        upsert_stmt = sqlalchemy.text("""
            INSERT INTO player_game_logs (
                game_id, player_id, minutes_played, points, rebounds, assists,
                turnovers, steals, blocks, field_goals_made, field_goals_attempted,
                three_pointers_made, free_throws_made, free_throws_attempted, plus_minus, usage_rate
            ) VALUES (
                :game_id, :player_id, :mp, :pts, :reb, :ast,
                :tov, :stl, :blk, :fgm, :fga,
                :fg3m, :ftm, :fta, :pm, :usg
            )
            ON CONFLICT (game_id, player_id) DO UPDATE SET
                minutes_played = EXCLUDED.minutes_played,
                points = EXCLUDED.points,
                rebounds = EXCLUDED.rebounds,
                assists = EXCLUDED.assists,
                turnovers = EXCLUDED.turnovers,
                steals = EXCLUDED.steals,
                blocks = EXCLUDED.blocks,
                field_goals_made = EXCLUDED.field_goals_made,
                field_goals_attempted = EXCLUDED.field_goals_attempted,
                three_pointers_made = EXCLUDED.three_pointers_made,
                free_throws_made = EXCLUDED.free_throws_made,
                free_throws_attempted = EXCLUDED.free_throws_attempted,
                plus_minus = EXCLUDED.plus_minus,
                usage_rate = EXCLUDED.usage_rate;
        """)

        batch_size = 2000
        for i in range(0, len(records), batch_size):
            conn.execute(upsert_stmt, records[i:i+batch_size])

        logger.info(f"Successfully upserted {len(records)} game logs for {season} {season_type}.")
    return df


def backfill_all_seasons(seasons: list | None = None, target_engine: sqlalchemy.Engine | None = None) -> pd.DataFrame:
    """Executes full backfill sweep across requested seasons for Regular Season and Playoffs."""
    if seasons is None:
        seasons = get_default_nba_seasons()

    frames = []
    for season in seasons:
        for stype in ('Regular Season', 'Playoffs'):
            sub = backfill_season_logs(season, stype, target_engine=target_engine)
            if not sub.empty:
                frames.append(sub)
    logger.info("Multi-season player game logs ingestion sync complete.")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill NBA player box-score logs cleanly")
    parser.add_argument("--seasons", nargs="+", default=None, help="Explicit seasons e.g. 2025-26 2026-27")
    args = parser.parse_args()
    backfill_all_seasons(seasons=args.seasons)
