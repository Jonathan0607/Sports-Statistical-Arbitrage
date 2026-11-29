"""Live NBA injury feed ingestion and vacated usage helpers for OMS discovery."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

import httpx

from infrastructure.entity_resolver import clean_player_name

logger = logging.getLogger("NBAInjuryFeed")

DEFAULT_NBA_INJURY_FEED_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
)
BLOCKED_INJURY_STATUSES = frozenset({"OUT", "DOUBTFUL"})

_TEAM_ABBR_ALIASES: Dict[str, str] = {
    "GS": "GSW",
    "NY": "NYK",
    "NO": "NOP",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
    "BRK": "BKN",
    "CHO": "CHA",
}


def _norm_team(abbr: Optional[str]) -> Optional[str]:
    if not abbr:
        return None
    up = str(abbr).strip().upper()
    return _TEAM_ABBR_ALIASES.get(up, up)


def normalize_injury_status(raw_status: Any) -> str:
    """Normalizes free-form exchange/feed injury labels into canonical status tags."""
    s = str(raw_status or "").strip().upper()
    if not s:
        return "UNKNOWN"
    if s in ("O", "OUT") or s.startswith("OUT") or "SUSPEND" in s or "INACTIVE" in s:
        return "OUT"
    if s in ("D", "DOUBTFUL") or "DOUBT" in s:
        return "DOUBTFUL"
    if s in ("Q", "GTD", "QUESTIONABLE") or "QUESTION" in s or "GAME TIME" in s or "DAY-TO-DAY" in s:
        return "QUESTIONABLE"
    if s in ("P", "PROBABLE") or "PROB" in s:
        return "PROBABLE"
    return s


def parse_injury_payload(payload: Any) -> Dict[str, Dict[str, Any]]:
    """Parses ESPN NBA injury JSON or structured list/dict fixtures into clean_player_name map."""
    if not isinstance(payload, dict):
        return {}

    out: Dict[str, Dict[str, Any]] = {}

    def _record(name: str, status_raw: Any, team_raw: Optional[str] = None, usg_raw: Any = None) -> None:
        cname = clean_player_name(str(name or ""))
        if not cname:
            return
        entry: Dict[str, Any] = {
            "player_name": str(name).strip(),
            "player_clean_name": cname,
            "team_abbrev": _norm_team(team_raw),
            "status": normalize_injury_status(status_raw),
            "raw_status": str(status_raw or "").strip(),
        }
        if usg_raw is not None:
            try:
                entry["usage_rate"] = float(usg_raw)
            except (TypeError, ValueError):
                pass
        out[cname] = entry

    # Format 1: ESPN /injuries grouped by team
    for team_block in payload.get("injuries", []) or []:
        if not isinstance(team_block, dict):
            continue
        team_obj = team_block.get("team") if isinstance(team_block.get("team"), dict) else {}
        team_abbr = team_obj.get("abbreviation") or team_block.get("teamAbbreviation")
        team_entries = team_block.get("injuries")
        if isinstance(team_entries, list):
            for inj in team_entries:
                if not isinstance(inj, dict):
                    continue
                athlete = inj.get("athlete") if isinstance(inj.get("athlete"), dict) else {}
                pname = athlete.get("displayName") or athlete.get("fullName") or inj.get("player_name")
                t_abbr = (
                    (athlete.get("team") or {}).get("abbreviation")
                    if isinstance(athlete.get("team"), dict)
                    else None
                ) or team_abbr
                _record(
                    str(pname or ""),
                    inj.get("status") or (inj.get("type") or {}).get("abbreviation"),
                    t_abbr,
                    inj.get("usage_rate"),
                )
        else:
            athlete = team_block.get("athlete") if isinstance(team_block.get("athlete"), dict) else {}
            pname = athlete.get("displayName") or team_block.get("player_name")
            _record(str(pname or ""), team_block.get("status"), team_abbr, team_block.get("usage_rate"))

    # Format 2: flat list under "players"
    for p_entry in payload.get("players", []) or []:
        if isinstance(p_entry, dict):
            _record(
                str(p_entry.get("player_name") or p_entry.get("full_name") or ""),
                p_entry.get("status"),
                p_entry.get("team_abbrev") or p_entry.get("team"),
                p_entry.get("usage_rate"),
            )

    return out


class NBAInjuryFeed:
    """Async TTL-cached live NBA injury provider with safe offline/error degradation."""

    def __init__(
        self,
        *,
        feed_url: Optional[str] = None,
        timeout: float = 3.0,
        ttl_seconds: float = 120.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.feed_url = (feed_url or os.getenv("INJURY_FEED_URL") or DEFAULT_NBA_INJURY_FEED_URL).strip()
        self.timeout = float(timeout)
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._transport = transport
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._cache_ts: float = 0.0

    async def fetch_injuries(self, force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
        """Fetches live injury statuses; returns {} gracefully offline or on feed failure."""
        now = time.monotonic()
        if not force_refresh and self._cache and (now - self._cache_ts) < self.ttl_seconds:
            return dict(self._cache)

        if os.getenv("PYTEST_CURRENT_TEST") and self._transport is None:
            return {}

        if not self.feed_url:
            return {}

        client_kwargs: Dict[str, Any] = {
            "timeout": self.timeout,
            "headers": {"Accept": "application/json", "User-Agent": "StatArbEngine/1.0"},
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.get(self.feed_url)
                resp.raise_for_status()
                parsed = parse_injury_payload(resp.json())
            self._cache = parsed
            self._cache_ts = time.monotonic()
            return dict(parsed)
        except Exception as exc:
            logger.warning(f"NBA injury feed unavailable ({self.feed_url}): {exc}")
            return dict(self._cache)
