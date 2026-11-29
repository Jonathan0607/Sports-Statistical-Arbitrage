"""Live Kalshi NBA prop market discovery and point-in-time feature hydration."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sqlalchemy

from infrastructure.entity_resolver import clean_player_name
from src.feature_contract import (
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    TARGET_METRICS,
    build_online_feature_row,
    infer_season_from_timestamp,
)
from src.models import get_default_priors
from src.oms.injury_feed import BLOCKED_INJURY_STATUSES, NBAInjuryFeed
from src.oms.kalshi_client import KalshiClient
from src.serving.schemas import FeaturePayload, PredictionItemRequest

logger = logging.getLogger("KalshiNBADiscovery")

KALSHI_NBA_SERIES_TO_STAT: Dict[str, str] = {
    "KXNBAPTS": "pts",
    "KXNBAREB": "reb",
    "KXNBAAST": "ast",
    "KXNBA3PT": "fg3m",
}

_MONTH_MAP: Dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

_TEAM_ABBR_ALIASES: Dict[str, str] = {
    "GS": "GSW",
    "NY": "NYK",
    "NO": "NOP",
    "SA": "SAS",
    "PHO": "PHX",
    "BRK": "BKN",
    "CHO": "CHA",
    "WSH": "WAS",
    "UTAH": "UTA",
}

_EVENT_CODE_RE = re.compile(r"^(?P<yy>\d{2})(?P<mon>[A-Z]{3})(?P<dd>\d{2})(?P<teams>[A-Z]{4,8})$")
_THRESHOLD_TITLE_RE = re.compile(r":\s*(\d+(?:\.\d+)?)\s*(?:\+|or\s+more)\b", re.IGNORECASE)
_WILL_THRESHOLD_RE = re.compile(
    r"(?:score|record|make|get|have)\s+(\d+(?:\.\d+)?)\s*(?:\+|or\s+more)\b",
    re.IGNORECASE,
)
_ET_TZ = ZoneInfo("America/New_York")


@dataclass
class ParsedNBAMarket:
    ticker: str
    series_ticker: str
    stat_target: str
    player_name: str
    player_clean_name: str
    threshold: int
    game_date: str
    cutoff_iso: str
    player_team_abbr: Optional[str] = None
    opponent_team_abbr: Optional[str] = None
    home_team_abbr: Optional[str] = None
    away_team_abbr: Optional[str] = None
    is_home_game: Optional[float] = None
    market_dict: Dict[str, Any] = None  # type: ignore[assignment]


def _normalize_team_abbr(abbr: Optional[str]) -> Optional[str]:
    if not abbr:
        return None
    up = str(abbr).strip().upper()
    return _TEAM_ABBR_ALIASES.get(up, up)


def _split_matchup_teams(
    teams_blob: str, player_token: Optional[str] = None
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Splits a Kalshi matchup string like 'ORLWAS' into (away, home, player_team, opp_team)."""
    blob = (teams_blob or "").strip().upper()
    away: Optional[str] = None
    home: Optional[str] = None
    if len(blob) == 6:
        away = _normalize_team_abbr(blob[:3])
        home = _normalize_team_abbr(blob[3:])
    else:
        for split_idx in range(2, len(blob) - 1):
            left = _normalize_team_abbr(blob[:split_idx])
            right = _normalize_team_abbr(blob[split_idx:])
            if left and right and len(left) == 3 and len(right) == 3:
                away, home = left, right
                break

    player_team: Optional[str] = None
    opp_team: Optional[str] = None
    tok = (player_token or "").strip().upper()
    if away and home and tok:
        for candidate in (away, home):
            raw_cand = blob[:3] if candidate == away else blob[len(blob) - 3 :]
            if tok.startswith(candidate) or tok.startswith(raw_cand):
                player_team = candidate
                opp_team = home if candidate == away else away
                break
    return away, home, player_team, opp_team


def _extract_player_name(market: Dict[str, Any], player_token: str, player_team_abbr: Optional[str]) -> str:
    for field_name in ("title", "yes_sub_title", "no_sub_title"):
        raw = str(market.get(field_name) or "").strip()
        if ":" in raw:
            cand = raw.split(":", 1)[0].strip()
            if cand and " vs " not in cand.lower():
                return cand
    rules = str(market.get("rules_primary") or "").strip()
    m_rules = re.match(
        r"^If\s+(.+?)\s+(?:records|scores|makes|has|gets)\s+\d+\+",
        rules,
        re.IGNORECASE,
    )
    if m_rules:
        return m_rules.group(1).strip()

    # Ticker slug fallback (only when structured titles are absent)
    slug = re.sub(r"\d+$", "", player_token.strip().upper())
    if player_team_abbr and slug.startswith(player_team_abbr):
        slug = slug[len(player_team_abbr) :]
    return slug


def _extract_threshold(market: Dict[str, Any], ticker_parts: List[str]) -> Optional[int]:
    floor_strike = market.get("floor_strike")
    if floor_strike is not None and floor_strike != "":
        val = float(floor_strike)
        if abs(val - round(val)) > 1e-6:
            return int(math.floor(val) + 1)
        return int(round(val))

    for field_name in ("yes_sub_title", "title", "subtitle"):
        raw = str(market.get(field_name) or "")
        m = _THRESHOLD_TITLE_RE.search(raw) or _WILL_THRESHOLD_RE.search(raw)
        if m:
            val = float(m.group(1))
            if abs(val - round(val)) > 1e-6:
                return int(math.floor(val) + 1)
            return int(round(val))

    if len(ticker_parts) >= 4 and ticker_parts[-1].isdigit():
        return int(ticker_parts[-1])
    return None


def _parse_iso_dt_utc(raw: Any) -> Optional[datetime]:
    if not raw:
        return None
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_cutoff_and_date(
    market: Dict[str, Any], date_token: Optional[Tuple[int, str, int]]
) -> Tuple[str, str]:
    # Prefer explicit start/tipoff timestamp when provided by exchange payload
    for key in ("game_start_time", "tipoff_time"):
        tip_dt = _parse_iso_dt_utc(market.get(key))
        if tip_dt is not None:
            if date_token is not None:
                yy, mon_str, dd = date_token
                mon = _MONTH_MAP.get(mon_str, tip_dt.astimezone(_ET_TZ).month)
                game_date = f"{2000 + yy:04d}-{mon:02d}-{dd:02d}"
            else:
                game_date = tip_dt.astimezone(_ET_TZ).strftime("%Y-%m-%d")
            return game_date, tip_dt.isoformat()

    for key in ("expected_expiration_time", "close_time"):
        dt = _parse_iso_dt_utc(market.get(key))
        if dt is not None:
            tip_proxy = dt - timedelta(hours=3)
            if date_token is not None:
                yy, mon_str, dd = date_token
                mon = _MONTH_MAP.get(mon_str, tip_proxy.astimezone(_ET_TZ).month)
                game_date = f"{2000 + yy:04d}-{mon:02d}-{dd:02d}"
            else:
                game_date = tip_proxy.astimezone(_ET_TZ).strftime("%Y-%m-%d")
            return game_date, tip_proxy.isoformat()

    if date_token is not None:
        yy, mon_str, dd = date_token
        mon = _MONTH_MAP.get(mon_str, 1)
        game_date = f"{2000 + yy:04d}-{mon:02d}-{dd:02d}"
        dt_et = datetime(2000 + yy, mon, dd, 23, 59, 59, tzinfo=_ET_TZ)
        return game_date, dt_et.astimezone(timezone.utc).isoformat()

    now_utc = datetime.now(timezone.utc)
    return now_utc.astimezone(_ET_TZ).strftime("%Y-%m-%d"), now_utc.isoformat()


def parse_kalshi_nba_market(
    market: Dict[str, Any], series_hint: Optional[str] = None
) -> Optional[ParsedNBAMarket]:
    """Parses a Kalshi NBA player-prop market payload into canonical stat/player/threshold metadata."""
    ticker = str(market.get("ticker") or "").strip()
    if not ticker:
        return None
    parts = ticker.split("-")
    series = (series_hint or (parts[0] if parts else "")).strip().upper()
    stat_target = KALSHI_NBA_SERIES_TO_STAT.get(series)
    if not stat_target:
        return None

    threshold = _extract_threshold(market, parts)
    if threshold is None or threshold <= 0:
        return None

    away_abbr = None
    home_abbr = None
    player_team_abbr = None
    opp_team_abbr = None
    date_token: Optional[Tuple[int, str, int]] = None

    event_seg = parts[1] if len(parts) >= 2 else ""
    player_seg = parts[2] if len(parts) >= 3 else ""
    ev_match = _EVENT_CODE_RE.match(event_seg)
    if ev_match:
        date_token = (int(ev_match.group("yy")), ev_match.group("mon"), int(ev_match.group("dd")))
        away_abbr, home_abbr, player_team_abbr, opp_team_abbr = _split_matchup_teams(
            ev_match.group("teams"), player_token=player_seg
        )

    player_name = _extract_player_name(market, player_seg, player_team_abbr)
    player_clean = clean_player_name(player_name)
    if not player_clean:
        return None

    game_date, cutoff_iso = _extract_cutoff_and_date(market, date_token)
    is_home = (
        1.0
        if (player_team_abbr and home_abbr and player_team_abbr == home_abbr)
        else (0.0 if (player_team_abbr and away_abbr and player_team_abbr == away_abbr) else None)
    )

    return ParsedNBAMarket(
        ticker=ticker,
        series_ticker=series,
        stat_target=stat_target,
        player_name=player_name,
        player_clean_name=player_clean,
        threshold=int(threshold),
        game_date=game_date,
        cutoff_iso=cutoff_iso,
        player_team_abbr=player_team_abbr,
        opponent_team_abbr=opp_team_abbr,
        home_team_abbr=home_abbr,
        away_team_abbr=away_abbr,
        is_home_game=is_home,
        market_dict=dict(market),
    )


def has_active_quote(market: Dict[str, Any]) -> bool:
    """Returns True when a market summary either lacks pre-quote fields or has active pricing."""
    quote_keys = ("yes_bid_dollars", "yes_ask_dollars", "no_bid_dollars", "no_ask_dollars", "yes_bid", "yes_ask")
    if not any(k in market for k in quote_keys):
        return True

    def _f(k: str) -> Optional[float]:
        v = market.get(k)
        if v is None or v == "":
            return None
        val = float(v)
        return val / 100.0 if ("dollars" not in k and val > 1.0) else val

    yb = _f("yes_bid_dollars")
    if yb is None:
        yb = _f("yes_bid")
    ya = _f("yes_ask_dollars")
    if ya is None:
        ya = _f("yes_ask")
    nb = _f("no_bid_dollars")

    if yb is not None and 0.0 < yb < 1.0:
        return True
    if ya is not None and 0.0 < ya < 1.0:
        return True
    if nb is not None and 0.0 < nb < 1.0:
        return True
    return False


def _market_summary_spread(market: Dict[str, Any]) -> float:
    yb_raw = market.get("yes_bid_dollars")
    ya_raw = market.get("yes_ask_dollars")
    try:
        yb = float(yb_raw) if yb_raw is not None else 0.0
        ya = float(ya_raw) if ya_raw is not None else 1.0
        if 0.0 < yb <= ya < 1.0:
            return round(ya - yb, 4)
    except (TypeError, ValueError):
        pass
    return 1.0


class KalshiNBADiscovery:
    """Discovers live Kalshi NBA prop ladders and hydrates schema-v1.0.0 PIT features."""

    def __init__(
        self,
        *,
        db_uri: Optional[str] = None,
        engine: Optional[sqlalchemy.Engine] = None,
        min_history_games: int = 3,
        semaphore_limit: int = 8,
        player_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
        team_lookup: Optional[Dict[str, int]] = None,
        history_loader: Optional[Callable[[str, str], pd.DataFrame]] = None,
        matchup_loader: Optional[Callable[[int, int, str, str], Dict[str, float]]] = None,
        injury_loader: Optional[Callable[[], Any]] = None,
        teammate_usage_loader: Optional[Callable[[int, str, str], Dict[str, float]]] = None,
        injury_feed: Optional[NBAInjuryFeed] = None,
    ):
        self.min_history_games = max(1, int(min_history_games))
        self.semaphore_limit = max(1, int(semaphore_limit))
        self.cached_priors = get_default_priors("NBA")
        self._history_loader = history_loader
        self._matchup_loader = matchup_loader
        self._injury_loader = injury_loader
        self._teammate_usage_loader = teammate_usage_loader
        self.injury_feed = injury_feed or NBAInjuryFeed()

        self.engine = engine
        if self.engine is None and (
            player_lookup is None or team_lookup is None or history_loader is None
        ):
            raw_uri = (
                db_uri
                or os.getenv("POSTGRES_URI")
                or os.getenv("DATABASE_URL")
                or "postgresql+psycopg2://postgres:password@localhost:5432/sports_db"
            )
            if raw_uri.startswith("postgres://"):
                raw_uri = raw_uri.replace("postgres://", "postgresql+psycopg2://", 1)
            try:
                self.engine = sqlalchemy.create_engine(raw_uri)
            except Exception as exc:
                logger.warning(f"Discovery failed creating DB engine: {exc}")
                self.engine = None

        self.team_abbr_to_id: Dict[str, int] = dict(team_lookup or {})
        self.player_name_to_info: Dict[str, Dict[str, Any]] = dict(player_lookup or {})
        if not self.team_abbr_to_id or not self.player_name_to_info:
            self._load_reference_maps()

    def _load_reference_maps(self) -> None:
        if self.engine is None:
            return
        try:
            with self.engine.connect() as conn:
                if not self.team_abbr_to_id:
                    t_rows = conn.execute(
                        sqlalchemy.text(
                            "SELECT team_id, abbreviation FROM teams WHERE sport = 'NBA' OR sport IS NULL"
                        )
                    ).fetchall()
                    for tid, abbr in t_rows:
                        norm = _normalize_team_abbr(abbr)
                        if norm and tid is not None:
                            self.team_abbr_to_id[norm] = int(tid)
                            if abbr:
                                self.team_abbr_to_id[str(abbr).strip().upper()] = int(tid)

                if not self.player_name_to_info:
                    p_rows = conn.execute(
                        sqlalchemy.text(
                            "SELECT master_player_id, full_name, team_abbrev, position, current_team_id "
                            "FROM players WHERE sport = 'NBA' OR sport IS NULL"
                        )
                    ).fetchall()
                    by_pid: Dict[str, Dict[str, Any]] = {}
                    for pid, full_name, tabbr, pos, cur_tid in p_rows:
                        pid_s = str(pid)
                        norm_abbr = _normalize_team_abbr(tabbr)
                        resolved_tid = (
                            int(cur_tid)
                            if cur_tid is not None
                            else (self.team_abbr_to_id.get(norm_abbr) if norm_abbr else None)
                        )
                        info = {
                            "player_id": pid_s,
                            "full_name": str(full_name or ""),
                            "team_abbrev": norm_abbr,
                            "position": str(pos or "SG"),
                            "team_id": resolved_tid,
                        }
                        by_pid[pid_s] = info
                        cname = clean_player_name(str(full_name or ""))
                        if cname and cname not in self.player_name_to_info:
                            self.player_name_to_info[cname] = info

                    try:
                        m_rows = conn.execute(
                            sqlalchemy.text(
                                "SELECT remote_player_name, master_player_id FROM player_mappings"
                            )
                        ).fetchall()
                        for rname, pid in m_rows:
                            cname = clean_player_name(str(rname or ""))
                            info = by_pid.get(str(pid))
                            if cname and info and cname not in self.player_name_to_info:
                                self.player_name_to_info[cname] = info
                    except Exception:
                        pass
        except Exception as exc:
            logger.warning(f"Discovery failed loading player/team reference maps from DB: {exc}")

    def resolve_player_and_teams(self, parsed: ParsedNBAMarket) -> Optional[Dict[str, Any]]:
        info = self.player_name_to_info.get(parsed.player_clean_name)
        if not info:
            return None

        team_id = (
            self.team_abbr_to_id.get(parsed.player_team_abbr)
            if parsed.player_team_abbr
            else None
        )
        if team_id is None:
            team_id = info.get("team_id")
        if team_id is None and info.get("team_abbrev"):
            team_id = self.team_abbr_to_id.get(str(info["team_abbrev"]).upper())

        opp_id = (
            self.team_abbr_to_id.get(parsed.opponent_team_abbr)
            if parsed.opponent_team_abbr
            else None
        )
        if team_id is None:
            team_id = 0
        if opp_id is None:
            opp_id = 0

        return {
            "player_id": str(info["player_id"]),
            "position": str(info.get("position") or "SG"),
            "team_id": int(team_id),
            "opponent_team_id": int(opp_id),
        }

    def _fetch_player_history(self, player_id: str, cutoff_iso: str) -> pd.DataFrame:
        if self._history_loader is not None:
            return self._history_loader(player_id, cutoff_iso)
        if self.engine is None:
            return pd.DataFrame()
        query = """
            SELECT g.game_id, gm.start_time, gm.season, gm.home_team_id, gm.away_team_id,
                   g.minutes_played, g.points, g.rebounds, g.assists, g.turnovers,
                   g.steals, g.blocks, g.three_pointers_made, g.usage_rate,
                   g.field_goals_attempted, g.free_throws_attempted, g.plus_minus,
                   COALESCE(t.potential_assists, 0.0) AS potential_assists,
                   COALESCE(t.touches, 0.0) AS touches,
                   COALESCE(t.passes_made, 0.0) AS passes_made,
                   COALESCE(t.time_of_possession_sec, 0.0) AS time_of_possession_sec,
                   COALESCE(t.avg_defender_distance_ft, 4.5) AS avg_defender_distance_ft,
                   COALESCE(t.shorthanded_points, 0.0) AS shorthanded_points
            FROM player_game_logs g
            JOIN games gm ON g.game_id = gm.game_id
            LEFT JOIN player_tracking_logs t ON g.game_id = t.game_id AND g.player_id = t.player_id
            WHERE g.player_id = :player_id
              AND gm.start_time < :cutoff_time
            ORDER BY gm.start_time ASC;
        """
        try:
            with self.engine.connect() as conn:
                return pd.read_sql(
                    sqlalchemy.text(query),
                    conn,
                    params={"player_id": player_id, "cutoff_time": cutoff_iso},
                )
        except Exception as exc:
            logger.warning(f"History lookup failed for player_id={player_id}: {exc}")
            return pd.DataFrame()

    def _fetch_pregame_matchup(
        self, team_id: int, opponent_team_id: int, position: str, cutoff_iso: str
    ) -> Dict[str, float]:
        if self._matchup_loader is not None:
            return self._matchup_loader(team_id, opponent_team_id, position, cutoff_iso)

        fallback_pos = {"PG": 24.0, "SG": 22.0, "SF": 21.0, "PF": 22.0, "C": 23.0}
        defaults = {
            "opp_def_rating": 115.0,
            "opp_pace_factor": 99.0,
            "opp_pos_pts_allowed": fallback_pos.get((position or "SG").upper(), 22.0),
            "pace_differential": 0.0,
        }
        if self.engine is None or not opponent_team_id:
            return defaults

        pos_col = f"points_allowed_vs_{(position or 'sg').lower()}"
        if pos_col not in (
            "points_allowed_vs_pg",
            "points_allowed_vs_sg",
            "points_allowed_vs_sf",
            "points_allowed_vs_pf",
            "points_allowed_vs_c",
        ):
            pos_col = "points_allowed_vs_sg"

        query = f"""
            SELECT m.rolling_def_rating, m.rolling_pace_factor, m.{pos_col}
            FROM team_matchup_metrics m
            JOIN games g ON m.game_id = g.game_id
            WHERE m.team_id = :tid
              AND g.start_time < :cutoff_time
            ORDER BY g.start_time DESC
            LIMIT 1;
        """
        try:
            with self.engine.connect() as conn:
                opp_row = conn.execute(
                    sqlalchemy.text(query), {"tid": int(opponent_team_id), "cutoff_time": cutoff_iso}
                ).fetchone()
                own_row = (
                    conn.execute(
                        sqlalchemy.text(query), {"tid": int(team_id), "cutoff_time": cutoff_iso}
                    ).fetchone()
                    if team_id
                    else None
                )
            if opp_row:
                defaults["opp_def_rating"] = max(50.0, float(opp_row[0]))
                defaults["opp_pace_factor"] = max(50.0, float(opp_row[1]))
                defaults["opp_pos_pts_allowed"] = max(0.0, float(opp_row[2]))
                if own_row and own_row[1] is not None:
                    defaults["pace_differential"] = float(own_row[1]) - defaults["opp_pace_factor"]
        except Exception as exc:
            logger.warning(f"Matchup lookup failed for team={team_id} vs opp={opponent_team_id}: {exc}")
        return defaults

    async def _fetch_injury_map(self) -> Dict[str, Dict[str, Any]]:
        if self._injury_loader is not None:
            raw = self._injury_loader()
            if inspect.isawaitable(raw):
                raw = await raw
            return dict(raw or {})
        return await self.injury_feed.fetch_injuries()

    def _fetch_teammate_usage_map(
        self, team_id: int, exclude_player_id: str, cutoff_iso: str
    ) -> Dict[str, float]:
        if self._teammate_usage_loader is not None:
            return dict(self._teammate_usage_loader(team_id, exclude_player_id, cutoff_iso) or {})
        if self.engine is None or not team_id:
            return {}
        # Align live co-star selection with offline ContextualFeatureEngine.get_co_stars()
        # (avg minutes > 25.0, avg usage > 0.25, >= 5 games) so injured deep-bench players do not
        # inflate live vacated_usage beyond training semantics.
        query = """
            SELECT g.player_id, COALESCE(AVG(NULLIF(g.usage_rate, 0)), 0.25) AS avg_usg
            FROM player_game_logs g
            JOIN games gm ON g.game_id = gm.game_id
            JOIN players p ON g.player_id = p.master_player_id
            WHERE p.current_team_id = :team_id
              AND g.player_id != :exclude_pid
              AND gm.start_time < :cutoff_time
            GROUP BY g.player_id
            HAVING AVG(COALESCE(g.minutes_played, 0)) > 25.0
               AND AVG(NULLIF(g.usage_rate, 0)) > 0.25
               AND COUNT(*) >= 5;
        """
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(
                    sqlalchemy.text(query),
                    {
                        "team_id": int(team_id),
                        "exclude_pid": str(exclude_player_id),
                        "cutoff_time": cutoff_iso,
                    },
                ).fetchall()
            return {str(r[0]): float(r[1]) for r in rows if r[1] is not None}
        except Exception as exc:
            logger.warning(f"Teammate usage lookup failed for team={team_id}: {exc}")
            return {}

    def _compute_live_vacated_usage(
        self,
        *,
        player_id: str,
        team_id: int,
        player_team_abbr: Optional[str],
        cutoff_iso: str,
        injury_map: Optional[Dict[str, Dict[str, Any]]],
    ) -> float:
        if not injury_map:
            return 0.0
        target_abbr = _normalize_team_abbr(player_team_abbr)
        usage_by_pid: Optional[Dict[str, float]] = None
        total_vacated = 0.0

        for cname, inj in injury_map.items():
            if not isinstance(inj, dict):
                continue
            if str(inj.get("status") or "").upper() not in BLOCKED_INJURY_STATUSES:
                continue
            tm_info = self.player_name_to_info.get(cname)
            tm_pid = str((tm_info or {}).get("player_id") or "")
            if tm_pid and tm_pid == str(player_id):
                continue

            tm_abbr = _normalize_team_abbr(inj.get("team_abbrev") or (tm_info or {}).get("team_abbrev"))
            tm_tid = (tm_info or {}).get("team_id") or (self.team_abbr_to_id.get(tm_abbr) if tm_abbr else None)

            same_team = (
                bool(team_id and tm_tid is not None and int(tm_tid) == int(team_id))
                or bool(target_abbr and tm_abbr and tm_abbr == target_abbr)
            )
            if not same_team:
                continue

            explicit_usg = inj.get("usage_rate")
            if explicit_usg is not None:
                usg = float(explicit_usg)
            else:
                if usage_by_pid is None:
                    usage_by_pid = self._fetch_teammate_usage_map(team_id, player_id, cutoff_iso)
                using_db_costars = (
                    self._teammate_usage_loader is None
                    and self.engine is not None
                    and bool(team_id)
                )
                if tm_pid and tm_pid in usage_by_pid:
                    usg = float(usage_by_pid[tm_pid])
                elif cname in usage_by_pid:
                    usg = float(usage_by_pid[cname])
                elif using_db_costars:
                    # DB co-star query excludes benchwarmers (<25 mpg / <0.25 usg); do not add synthetic 0.20.
                    usg = 0.0
                elif tm_info and tm_info.get("avg_usg") is not None:
                    usg = float(tm_info["avg_usg"])
                elif tm_info and tm_info.get("usage_rate") is not None:
                    usg = float(tm_info["usage_rate"])
                else:
                    usg = 0.20
            total_vacated += max(0.0, usg)

        return float(min(2.0, max(0.0, total_vacated)))

    def hydrate_player_features(
        self,
        *,
        player_id: str,
        stat_target: str,
        position: str,
        team_id: int,
        opponent_team_id: int,
        cutoff_iso: str,
        is_home_game: Optional[float] = None,
        player_team_abbr: Optional[str] = None,
        injury_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Builds and validates a v1.0.0 PIT FeaturePayload strictly from historical rows."""
        stat_col = TARGET_METRICS.get(stat_target)
        if not stat_col:
            return None

        hist = self._fetch_player_history(player_id, cutoff_iso)
        if hist is None or len(hist) < self.min_history_games:
            return None

        hist = hist.copy()
        hist["start_time"] = pd.to_datetime(hist["start_time"], utc=True)
        hist = hist.sort_values("start_time").reset_index(drop=True)
        # Ensure historical rows carry causal team_id/opponent_team_id if omitted
        if "team_id" not in hist.columns:
            hist["team_id"] = int(team_id)
        if "opponent_team_id" not in hist.columns and "home_team_id" in hist.columns and "away_team_id" in hist.columns:
            hist["opponent_team_id"] = hist.apply(
                lambda r: int(r["away_team_id"])
                if int(r["home_team_id"]) == int(r["team_id"])
                else int(r["home_team_id"]),
                axis=1,
            )

        cutoff_dt = pd.to_datetime(cutoff_iso, utc=True)
        target_season = infer_season_from_timestamp(cutoff_dt)
        last_dt = hist["start_time"].iloc[-1]
        last_season = str(hist["season"].iloc[-1]) if "season" in hist.columns else infer_season_from_timestamp(last_dt)
        if target_season != last_season:
            days_rest = 3.0
        else:
            days_rest = float(min(365.0, max(0.0, (cutoff_dt - last_dt).days)))
        is_b2b = 1.0 if days_rest == 1.0 else 0.0

        # If target_season has 0 played games in DB (e.g. season opener / un-ingested current season),
        # preserve prior-season causal rolling state via last_season partition rather than NaN-resetting to 0.
        effective_season = target_season
        if "season" in hist.columns and not (hist["season"].astype(str) == target_season).any():
            effective_season = last_season

        matchup = self._fetch_pregame_matchup(team_id, opponent_team_id, position, cutoff_iso)
        vacated_usg = self._compute_live_vacated_usage(
            player_id=str(player_id),
            team_id=int(team_id),
            player_team_abbr=player_team_abbr,
            cutoff_iso=cutoff_iso,
            injury_map=injury_map,
        )
        target_context: Dict[str, Any] = {
            "start_time": cutoff_dt,
            "season": effective_season,
            "player_id": str(player_id),
            "team_id": int(team_id),
            "opponent_team_id": int(opponent_team_id),
            "days_rest": days_rest,
            "is_back_to_back": is_b2b,
            "is_home_game": float(is_home_game) if is_home_game is not None else 0.0,
            "opp_def_rating": matchup["opp_def_rating"],
            "opp_pace_factor": matchup["opp_pace_factor"],
            "opp_pos_pts_allowed": matchup["opp_pos_pts_allowed"],
            "pace_differential": matchup["pace_differential"],
            "vacated_usage": vacated_usg,
        }

        feat_row, _ = build_online_feature_row(
            player_id=str(player_id),
            history_df=hist,
            target_context=target_context,
            stat_col=stat_col,
            position=position,
            cached_priors=self.cached_priors,
            league="NBA",
        )

        payload: Dict[str, Any] = {}
        for col in FEATURE_COLUMNS:
            val = feat_row.get(col)
            if col == "player_id":
                payload[col] = str(player_id)
            elif col in ("team_id", "opponent_team_id", "player_tier"):
                if pd.isna(val):
                    return None
                payload[col] = int(val)
            else:
                if pd.isna(val) or not math.isfinite(float(val)):
                    return None
                payload[col] = float(val)

        if not pd.isna(feat_row.get("bayesian_roll_stat")):
            b_val = float(feat_row["bayesian_roll_stat"])
            if math.isfinite(b_val) and 0.0 <= b_val <= 150.0:
                payload["bayesian_roll_stat"] = b_val

        try:
            validated = FeaturePayload(**payload)
        except Exception as exc:
            logger.warning(f"FeaturePayload validation failed for player={player_id} ({stat_target}): {exc}")
            return None

        return {
            "features": validated.model_dump(exclude_none=True),
            "ewma_minutes": float(validated.roll_min),
            "vacated_usage": float(validated.vacated_usage),
            "opp_pace_factor": float(validated.opp_pace_factor),
        }

    async def _fetch_orderbook_merged(
        self,
        kalshi_client: KalshiClient,
        sem: asyncio.Semaphore,
        parsed: ParsedNBAMarket,
    ) -> Dict[str, Any]:
        merged = dict(parsed.market_dict)
        merged["quote_timestamp_ms"] = int(time.time() * 1000)
        try:
            async with sem:
                ob = await kalshi_client.get_orderbook(parsed.ticker)
            if isinstance(ob, dict):
                merged.update(ob)
                merged["quote_timestamp_ms"] = int(time.time() * 1000)
        except Exception as exc:
            logger.warning(f"Orderbook fetch failed for {parsed.ticker} (using market summary): {exc}")
        return merged

    def get_latest_db_game_date(self) -> Optional[datetime]:
        """Queries latest historical NBA game timestamp from DB for staleness telemetry."""
        if self.engine is None:
            return None
        for sql in (
            "SELECT MAX(start_time) FROM games WHERE sport = 'NBA' OR sport IS NULL",
            "SELECT MAX(start_time) FROM games",
        ):
            try:
                with self.engine.connect() as conn:
                    raw = conn.execute(sqlalchemy.text(sql)).scalar()
                if raw is None:
                    return None
                parsed = pd.to_datetime(raw, utc=True, errors="coerce")
                if pd.isna(parsed):
                    return None
                return parsed.to_pydatetime().astimezone(timezone.utc)
            except Exception:
                continue
        return None

    async def discover_slate(
        self,
        kalshi_client: KalshiClient,
        *,
        series_tickers: Optional[List[str]] = None,
        max_ladders: Optional[int] = 25,
        min_seconds_to_tipoff: Optional[int] = 300,
        max_data_staleness_days: Optional[float] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Discovers open Kalshi NBA prop ladders and returns ready predict_requests & rungs map."""
        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        latest_db_dt = self.get_latest_db_game_date()
        data_staleness_days = (
            round(max(0.0, (now_dt - latest_db_dt).total_seconds() / 86400.0), 3)
            if latest_db_dt is not None
            else None
        )
        latest_db_game_date = latest_db_dt.isoformat() if latest_db_dt is not None else None

        requested = [
            s.strip().upper()
            for s in (series_tickers or list(KALSHI_NBA_SERIES_TO_STAT.keys()))
            if s.strip()
        ]

        if (
            max_data_staleness_days is not None
            and data_staleness_days is not None
            and data_staleness_days > float(max_data_staleness_days)
        ):
            reason = (
                f"stale_db_data:{data_staleness_days:.1f}d>{float(max_data_staleness_days):.1f}d"
            )
            logger.error(f"Aborting slate discovery ({reason}; latest_db_game_date={latest_db_game_date})")
            return {
                "predict_requests": [],
                "market_rungs_by_player_stat": {},
                "discovery_telemetry": {
                    "markets_scanned": 0,
                    "markets_parsed": 0,
                    "ladders_grouped": 0,
                    "ladders_hydrated": 0,
                    "rungs_hydrated": 0,
                    "unmatched_players": 0,
                    "missing_features": 0,
                    "skipped_in_play_or_imminent": 0,
                    "skipped_injured_players": 0,
                    "failed_ladders": 0,
                    "latest_db_game_date": latest_db_game_date,
                    "data_staleness_days": data_staleness_days,
                    "stale_db_blocked": True,
                    "aborted_reason": reason,
                },
            }
        if data_staleness_days is not None and data_staleness_days > 7.0:
            logger.warning(
                f"Historical sports DB is {data_staleness_days:.1f} days behind live slate "
                f"(latest_db_game_date={latest_db_game_date})."
            )

        raw_markets: List[Tuple[str, Dict[str, Any]]] = []
        for series in requested:
            if series not in KALSHI_NBA_SERIES_TO_STAT:
                continue
            try:
                mkts = await kalshi_client.get_all_markets(
                    series_ticker=series, status="open", limit=100
                )
                for m in mkts:
                    raw_markets.append((series, m))
            except Exception as exc:
                logger.warning(f"Failed scanning Kalshi series {series}: {exc}")

        ladders: Dict[Tuple[str, str, str], List[ParsedNBAMarket]] = {}
        markets_parsed = 0
        skipped_in_play = 0
        for series, m in raw_markets:
            parsed = parse_kalshi_nba_market(m, series_hint=series)
            if parsed is None:
                continue
            markets_parsed += 1
            if min_seconds_to_tipoff is not None and int(min_seconds_to_tipoff) >= 0:
                tip_dt = _parse_iso_dt_utc(parsed.cutoff_iso)
                if tip_dt is not None and (tip_dt - now_dt).total_seconds() < float(min_seconds_to_tipoff):
                    skipped_in_play += 1
                    continue
            if not has_active_quote(m):
                continue
            key = (parsed.player_clean_name, parsed.stat_target, parsed.game_date)
            ladders.setdefault(key, []).append(parsed)

        # Rank tighter spreads first so capped discovery inspects the highest-quality quotes first
        ordered_keys = sorted(
            ladders.keys(),
            key=lambda k: (min(_market_summary_spread(p.market_dict) for p in ladders[k]), k[2], k[1], k[0]),
        )

        injury_map = await self._fetch_injury_map()

        unmatched_players = 0
        missing_features = 0
        skipped_injured = 0
        failed_ladders = 0
        selected_ladders: List[Tuple[Tuple[str, str, str], List[ParsedNBAMarket], Dict[str, Any], Dict[str, Any]]] = []
        seen_player_stat_keys: set[Tuple[str, str]] = set()

        for key in ordered_keys:
            try:
                rungs = sorted(ladders[key], key=lambda r: r.threshold)
                rep = rungs[0]
                inj_entry = injury_map.get(rep.player_clean_name)
                if inj_entry and str(inj_entry.get("status") or "").upper() in BLOCKED_INJURY_STATUSES:
                    skipped_injured += 1
                    logger.info(
                        f"Skipping injured player {rep.player_name} "
                        f"({inj_entry.get('status')}) for {rep.stat_target} ladder."
                    )
                    continue

                resolved = self.resolve_player_and_teams(rep)
                if resolved is None:
                    unmatched_players += 1
                    continue

                ps_key = (resolved["player_id"], rep.stat_target)
                if ps_key in seen_player_stat_keys:
                    continue

                hydrated = self.hydrate_player_features(
                    player_id=resolved["player_id"],
                    stat_target=rep.stat_target,
                    position=resolved["position"],
                    team_id=resolved["team_id"],
                    opponent_team_id=resolved["opponent_team_id"],
                    cutoff_iso=rep.cutoff_iso,
                    is_home_game=rep.is_home_game,
                    player_team_abbr=rep.player_team_abbr,
                    injury_map=injury_map,
                )
                if hydrated is None:
                    missing_features += 1
                    continue

                seen_player_stat_keys.add(ps_key)
                selected_ladders.append((key, rungs, resolved, hydrated))
                if max_ladders is not None and len(selected_ladders) >= int(max_ladders):
                    break
            except Exception as exc:
                failed_ladders += 1
                logger.warning(f"Isolated ladder hydration failure for {key}: {exc}")
                continue

        sem = asyncio.Semaphore(self.semaphore_limit)
        ob_tasks: List[Any] = []
        task_owners: List[Tuple[int, ParsedNBAMarket]] = []
        for idx, (_, rungs, _, _) in enumerate(selected_ladders):
            for rung in rungs:
                ob_tasks.append(self._fetch_orderbook_merged(kalshi_client, sem, rung))
                task_owners.append((idx, rung))

        fetched_books = await asyncio.gather(*ob_tasks, return_exceptions=True) if ob_tasks else []
        books_by_ladder: Dict[int, List[Tuple[ParsedNBAMarket, Dict[str, Any]]]] = {
            i: [] for i in range(len(selected_ladders))
        }
        for (idx, rung), merged_book in zip(task_owners, fetched_books):
            if isinstance(merged_book, BaseException):
                logger.warning(f"Orderbook task raised exception for {rung.ticker}: {merged_book}")
                fallback_book = dict(rung.market_dict)
                fallback_book["quote_timestamp_ms"] = int(time.time() * 1000)
                books_by_ladder[idx].append((rung, fallback_book))
            else:
                books_by_ladder[idx].append((rung, merged_book))

        predict_requests: List[Dict[str, Any]] = []
        market_rungs_by_player_stat: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        rungs_hydrated = 0

        for idx, (_, rungs, resolved, hydrated) in enumerate(selected_ladders):
            rep = rungs[0]
            thresholds = [float(r.threshold) - 0.5 for r in rungs[:32]]
            try:
                item = PredictionItemRequest(
                    schema_version=FEATURE_SCHEMA_VERSION,
                    league="NBA",
                    stat=rep.stat_target,
                    player_id=resolved["player_id"],
                    features=hydrated["features"],
                    thresholds=thresholds,
                )
            except Exception as exc:
                logger.warning(f"PredictionItemRequest validation failed for {resolved['player_id']}: {exc}")
                missing_features += 1
                continue

            predict_requests.append(item.model_dump(mode="json"))
            game_id_proxy = int(rep.game_date.replace("-", ""))
            ladder_entries: List[Dict[str, Any]] = []
            for rung, merged_book in books_by_ladder[idx]:
                ladder_entries.append(
                    {
                        "ticker": rung.ticker,
                        "threshold": int(rung.threshold),
                        "cutoff_iso": rung.cutoff_iso,
                        "team_id": resolved["team_id"],
                        "game_id": game_id_proxy,
                        "position": resolved["position"],
                        "ewma_minutes": hydrated["ewma_minutes"],
                        "vacated_usage": hydrated["vacated_usage"],
                        "opp_pace_factor": hydrated["opp_pace_factor"],
                        "orderbook": merged_book,
                    }
                )
                rungs_hydrated += 1
            market_rungs_by_player_stat[(resolved["player_id"], rep.stat_target)] = ladder_entries

        telemetry = {
            "markets_scanned": len(raw_markets),
            "markets_parsed": markets_parsed,
            "ladders_grouped": len(ladders),
            "ladders_hydrated": len(predict_requests),
            "rungs_hydrated": rungs_hydrated,
            "unmatched_players": unmatched_players,
            "missing_features": missing_features,
            "skipped_in_play_or_imminent": skipped_in_play,
            "skipped_injured_players": skipped_injured,
            "failed_ladders": failed_ladders,
            "latest_db_game_date": latest_db_game_date,
            "data_staleness_days": data_staleness_days,
            "stale_db_blocked": False,
        }
        return {
            "predict_requests": predict_requests,
            "market_rungs_by_player_stat": market_rungs_by_player_stat,
            "discovery_telemetry": telemetry,
        }
