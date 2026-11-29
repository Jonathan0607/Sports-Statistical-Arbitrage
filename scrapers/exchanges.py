import os
import sys
import json
import logging
import asyncio
import re
from curl_cffi.requests import AsyncSession, Session
from curl_cffi.requests.errors import RequestsError

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infrastructure.entity_resolver import clean_player_name
from src.config import LEAGUE_CONFIG

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# ══════════════════════════════════════════════════════════════════════════════
# KALSHI CLIENT
# ══════════════════════════════════════════════════════════════════════════════
logger_kalshi = logging.getLogger("KalshiClob")
KALSHI_BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
KALSHI_ORIGIN = "https://kalshi.com"
KALSHI_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/148.0.0.0 Safari/537.36"
)
KALSHI_SERIES_TICKERS = ["KXNBAPTS", "KXNBAAST", "KXNBAREB", "KXNBA3PT"]

class KalshiClobClient:
    def __init__(self):
        self.headers = {
            "Origin": KALSHI_ORIGIN,
            "User-Agent": KALSHI_USER_AGENT,
            "Accept": "application/json",
            "Accept-Language": "en-US,en;q=0.9",
        }

    def parse_nba_contract(self, title: str):
        text = title.strip().rstrip('?').strip()

        def clean_stat(s: str) -> str:
            s_lower = s.lower().strip()
            if "point" in s_lower and "rebound" in s_lower and "assist" in s_lower:
                return "PRA"
            elif "point" in s_lower and "rebound" in s_lower:
                return "Pts+Rebs"
            elif "point" in s_lower and "assist" in s_lower:
                return "Pts+Asts"
            elif "rebound" in s_lower and "assist" in s_lower:
                return "Rebs+Asts"
            elif "point" in s_lower:
                return "Points"
            elif "assist" in s_lower:
                return "Assists"
            elif "rebound" in s_lower:
                return "Rebounds"
            elif "three" in s_lower or "3pt" in s_lower or "3-pointer" in s_lower or "threes" in s_lower:
                return "3-Pointers Made"
            elif "turnover" in s_lower:
                return "Turnovers"
            return s.title()

        def is_matchup(p: str) -> bool:
            p_lower = p.lower()
            return any(marker in p_lower for marker in [" vs ", " vs.", " v ", "@", "spread", "1h", "2h", "quarter", "half", "team", "total"])

        player, stat, line = None, None, None

        if ":" in text:
            parts = text.split(":", 1)
            player_candidate = parts[0].strip()
            if is_matchup(player_candidate):
                return None, None, None
            
            rest = parts[1].strip()
            
            match_ou = re.search(
                r"([\w\s\-+]+?)\s+(?:o/u|over/under|over\s+or\s+under)\s+(\d+(?:\.\d+)?)",
                rest, re.IGNORECASE
            )
            if match_ou:
                player = player_candidate
                stat = clean_stat(match_ou.group(1))
                line = float(match_ou.group(2))
            
            if line is None:
                match_kplus = re.search(
                    r"(\d+(?:\.\d+)?)\+\s*(.+)$",
                    rest, re.IGNORECASE
                )
                if match_kplus:
                    player = player_candidate
                    threshold = float(match_kplus.group(1))
                    stat = clean_stat(match_kplus.group(2))
                    line = threshold - 0.5
            
            if line is None:
                match_or_more = re.search(
                    r"(\d+(?:\.\d+)?)\s+or\s+more\s*(.+)$",
                    rest, re.IGNORECASE
                )
                if match_or_more:
                    player = player_candidate
                    threshold = float(match_or_more.group(1))
                    stat = clean_stat(match_or_more.group(2))
                    line = threshold - 0.5
                    
            if line is None:
                match_over_under = re.search(
                    r"(?:over|under)\s+(\d+(?:\.\d+)?)\s*(.+)$",
                    rest, re.IGNORECASE
                )
                if match_over_under:
                    player = player_candidate
                    line = float(match_over_under.group(1))
                    stat = clean_stat(match_over_under.group(2))
        else:
            match_will_over = re.search(
                r"^will\s+(.+?)\s+(?:score|record|make|get|have)\s+(?:over|under)\s+(\d+(?:\.\d+)?)\s+(.+)$",
                text, re.IGNORECASE
            )
            if match_will_over:
                player_candidate = match_will_over.group(1).strip()
                if not is_matchup(player_candidate):
                    player = player_candidate
                    line = float(match_will_over.group(2))
                    stat = clean_stat(match_will_over.group(3))

            if line is None:
                match_will_kplus = re.search(
                    r"^will\s+(.+?)\s+(?:score|record|make|get|have)\s+(\d+(?:\.\d+)?)\+\s*(.+)$",
                    text, re.IGNORECASE
                )
                if match_will_kplus:
                    player_candidate = match_will_kplus.group(1).strip()
                    if not is_matchup(player_candidate):
                        player = player_candidate
                        threshold = float(match_will_kplus.group(2))
                        stat = clean_stat(match_will_kplus.group(3))
                        line = threshold - 0.5

            if line is None:
                match_will_ormore = re.search(
                    r"^will\s+(.+?)\s+(?:score|record|make|get|have)\s+(\d+(?:\.\d+)?)\s+or\s+more\s+(.+)$",
                    text, re.IGNORECASE
                )
                if match_will_ormore:
                    player_candidate = match_will_ormore.group(1).strip()
                    if not is_matchup(player_candidate):
                        player = player_candidate
                        threshold = float(match_will_ormore.group(2))
                        stat = clean_stat(match_will_ormore.group(3))
                        line = threshold - 0.5

        if player and stat and line is not None:
            stat_clean = re.split(r"\s+(?:against|in\s+game|vs\.?|@)\s+", stat, flags=re.IGNORECASE)[0].strip()
            player_clean = clean_player_name(player)
            return player_clean, stat_clean, line

        return None, None, None

    async def fetch_current_lines(self, session: AsyncSession) -> dict:
        url = f"{KALSHI_BASE_URL}/markets"
        parsed_props = {}
        for ticker in KALSHI_SERIES_TICKERS:
            params = {
                "limit": "100",
                "status": "open",
                "series_ticker": ticker
            }
            max_retries = 2
            for attempt in range(max_retries + 1):
                try:
                    resp = await session.get(url, params=params, headers=self.headers, timeout=10.0)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        logger_kalshi.warning(
                            f"Kalshi API returned {resp.status_code} for {ticker} (attempt {attempt + 1}/{max_retries + 1})"
                        )
                        if attempt < max_retries:
                            retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
                            delay = min(5.0, float(retry_after)) if retry_after else (0.5 * (2 ** attempt))
                            await asyncio.sleep(delay)
                            continue
                        break
                    if resp.status_code != 200:
                        logger_kalshi.warning(f"Kalshi API returned {resp.status_code} for series {ticker}")
                        break

                    data = resp.json()
                    markets = data.get("markets", [])
                    for m in markets:
                        title = m.get("title", "")
                        player, stat, line = self.parse_nba_contract(title)

                        if player and stat and line is not None:
                            yes_ask = float(m.get("yes_ask_dollars", 0.0))
                            yes_bid = float(m.get("yes_bid_dollars", 0.0))
                            no_ask = float(m.get("no_ask_dollars", 0.0))
                            no_bid = float(m.get("no_bid_dollars", 0.0))

                            if yes_ask > 0.0 or yes_bid > 0.0:
                                yes_ask_size = float(m.get("yes_ask_size_fp") or 0.0)
                                yes_bid_size = float(m.get("yes_bid_size_fp") or 0.0)
                                ask_usd = yes_ask * yes_ask_size
                                bid_usd = yes_bid * yes_bid_size
                                mid_prob = (yes_ask + yes_bid) / 2.0

                                if player not in parsed_props:
                                    parsed_props[player] = {}
                                if stat not in parsed_props[player]:
                                    parsed_props[player][stat] = {}

                                parsed_props[player][stat][line] = {
                                    "player": player,
                                    "prop": stat,
                                    "line": line,
                                    "yes_ask": yes_ask,
                                    "yes_bid": yes_bid,
                                    "no_ask": no_ask,
                                    "no_bid": no_bid,
                                    "odds_type": "implied_prob",
                                    "book": "Kalshi",
                                    "prob": mid_prob,
                                    "ask_liquidity_usd": ask_usd,
                                    "bid_liquidity_usd": bid_usd
                                }
                    break
                except Exception as e:
                    logger_kalshi.error(f"Error fetching/parsing Kalshi series {ticker} (attempt {attempt + 1}): {e}")
                    if attempt < max_retries:
                        await asyncio.sleep(0.5 * (2 ** attempt))
                        continue

            # The Micro-Sleep: Stagger requests by 0.5 seconds to respect rate limits
            await asyncio.sleep(0.5)

        logger_kalshi.info(f"Retrieved {len(parsed_props)} active translated players from Kalshi.")
        return parsed_props

    def fetch_projections_sync(self) -> list:
        with Session(impersonate="chrome120", headers=self.headers) as s:
            url = f"{KALSHI_BASE_URL}/markets"
            results = []
            for ticker in KALSHI_SERIES_TICKERS:
                params = {"limit": "100", "status": "open", "series_ticker": ticker}
                try:
                    resp = s.get(url, params=params)
                    if resp.status_code == 200:
                        markets = resp.json().get("markets", [])
                        for m in markets:
                            title = m.get("title", "")
                            player, stat, line = self.parse_nba_contract(title)
                            if player and stat and line is not None:
                                results.append({
                                    "ticker": m.get("ticker"),
                                    "player": player,
                                    "stat": stat,
                                    "line": line,
                                    "yes_ask": float(m.get("yes_ask_dollars", 0.0)),
                                    "yes_bid": float(m.get("yes_bid_dollars", 0.0))
                                })
                except Exception as e:
                    logger_kalshi.error(f"Sync fetch error for {ticker}: {e}")
            return results


# ══════════════════════════════════════════════════════════════════════════════
# POLYMARKET CLIENT
# ══════════════════════════════════════════════════════════════════════════════
logger_poly = logging.getLogger("PolymarketClob")
POLY_GAMMA_URL = "https://gamma-api.polymarket.com/events"
POLY_CLOB_URL = "https://clob.polymarket.com/book"
POLY_ORIGIN = "https://polymarket.com"
POLY_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/148.0.0.0 Safari/537.36"
)
POLY_NBA_SERIES_ID = 10345

class PolymarketClobClient:
    def __init__(self):
        self.headers = {
            "Origin": POLY_ORIGIN,
            "User-Agent": POLY_USER_AGENT,
            "Accept": "application/json",
            "Accept-Language": "en-US,en;q=0.9",
        }

    def parse_nba_contract(self, title: str):
        text = title.strip().rstrip('?').strip()

        def clean_stat(s: str) -> str:
            s_lower = s.lower().strip()
            if "point" in s_lower and "rebound" in s_lower and "assist" in s_lower:
                return "PRA"
            elif "point" in s_lower and "rebound" in s_lower:
                return "Pts+Rebs"
            elif "point" in s_lower and "assist" in s_lower:
                return "Pts+Asts"
            elif "rebound" in s_lower and "assist" in s_lower:
                return "Rebs+Asts"
            elif "point" in s_lower:
                return "Points"
            elif "assist" in s_lower:
                return "Assists"
            elif "rebound" in s_lower:
                return "Rebounds"
            elif "three" in s_lower or "3pt" in s_lower or "3-pointer" in s_lower or "threes" in s_lower:
                return "3-Pointers Made"
            elif "turnover" in s_lower:
                return "Turnovers"
            return s.title()

        def is_matchup(p: str) -> bool:
            p_lower = p.lower()
            return any(marker in p_lower for marker in [" vs ", " vs.", " v ", "@", "spread", "1h", "2h", "quarter", "half", "team", "total"])

        player, stat, line = None, None, None

        if ":" in text:
            parts = text.split(":", 1)
            player_candidate = parts[0].strip()
            if is_matchup(player_candidate):
                return None, None, None
            
            rest = parts[1].strip()
            
            match_ou = re.search(
                r"([\w\s\-+]+?)\s+(?:o/u|over/under|over\s+or\s+under)\s+(\d+(?:\.\d+)?)",
                rest, re.IGNORECASE
            )
            if match_ou:
                player = player_candidate
                stat = clean_stat(match_ou.group(1))
                line = float(match_ou.group(2))
            
            if line is None:
                match_kplus = re.search(
                    r"(\d+(?:\.\d+)?)\+\s*(.+)$",
                    rest, re.IGNORECASE
                )
                if match_kplus:
                    player = player_candidate
                    threshold = float(match_kplus.group(1))
                    stat = clean_stat(match_kplus.group(2))
                    line = threshold - 0.5
            
            if line is None:
                match_or_more = re.search(
                    r"(\d+(?:\.\d+)?)\s+or\s+more\s*(.+)$",
                    rest, re.IGNORECASE
                )
                if match_or_more:
                    player = player_candidate
                    threshold = float(match_or_more.group(1))
                    stat = clean_stat(match_or_more.group(2))
                    line = threshold - 0.5
                    
            if line is None:
                match_over_under = re.search(
                    r"(?:over|under)\s+(\d+(?:\.\d+)?)\s*(.+)$",
                    rest, re.IGNORECASE
                )
                if match_over_under:
                    player = player_candidate
                    line = float(match_over_under.group(1))
                    stat = clean_stat(match_over_under.group(2))
        else:
            match_will_over = re.search(
                r"^will\s+(.+?)\s+(?:score|record|make|get|have)\s+(?:over|under)\s+(\d+(?:\.\d+)?)\s+(.+)$",
                text, re.IGNORECASE
            )
            if match_will_over:
                player_candidate = match_will_over.group(1).strip()
                if not is_matchup(player_candidate):
                    player = player_candidate
                    line = float(match_will_over.group(2))
                    stat = clean_stat(match_will_over.group(3))

            if line is None:
                match_will_kplus = re.search(
                    r"^will\s+(.+?)\s+(?:score|record|make|get|have)\s+(\d+(?:\.\d+)?)\+\s*(.+)$",
                    text, re.IGNORECASE
                )
                if match_will_kplus:
                    player_candidate = match_will_kplus.group(1).strip()
                    if not is_matchup(player_candidate):
                        player = player_candidate
                        threshold = float(match_will_kplus.group(2))
                        stat = clean_stat(match_will_kplus.group(3))
                        line = threshold - 0.5

            if line is None:
                match_will_ormore = re.search(
                    r"^will\s+(.+?)\s+(?:score|record|make|get|have)\s+(\d+(?:\.\d+)?)\s+or\s+more\s+(.+)$",
                    text, re.IGNORECASE
                )
                if match_will_ormore:
                    player_candidate = match_will_ormore.group(1).strip()
                    if not is_matchup(player_candidate):
                        player = player_candidate
                        threshold = float(match_will_ormore.group(2))
                        stat = clean_stat(match_will_ormore.group(3))
                        line = threshold - 0.5

        if player and stat and line is not None:
            stat_clean = re.split(r"\s+(?:against|in\s+game|vs\.?|@)\s+", stat, flags=re.IGNORECASE)[0].strip()
            player_clean = clean_player_name(player)
            return player_clean, stat_clean, line

        return None, None, None

    async def fetch_book(self, session: AsyncSession, token_id: str) -> dict | None:
        try:
            url = f"{POLY_CLOB_URL}?token_id={token_id}"
            resp = await session.get(url, timeout=5.0, headers=self.headers)
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger_poly.debug(f"Error fetching Polymarket CLOB book for {token_id}: {e}")
        return None

    async def fetch_current_lines(self, session: AsyncSession) -> dict | None:
        url = POLY_GAMMA_URL
        params = {
            "series_id": str(POLY_NBA_SERIES_ID),
            "active": "true",
            "closed": "false"
        }

        parsed_props = {}
        try:
            resp = await session.get(url, params=params, timeout=10.0, headers=self.headers)
            if resp.status_code != 200:
                logger_poly.warning(f"Polymarket Gamma API returned status {resp.status_code}")
                return None

            events = resp.json()
        except Exception as e:
            logger_poly.error(f"Failed to fetch Polymarket Gamma API: {e}")
            return None

        markets_to_fetch = []
        for event in events:
            for m in event.get("markets", []):
                question = m.get("question", "")
                player, stat, line = self.parse_nba_contract(question)

                if player and stat and line is not None:
                    clob_tokens = []
                    clob_str = m.get("clobTokenIds", "")
                    if clob_str:
                        try:
                            clob_tokens = json.loads(clob_str)
                        except Exception:
                            pass

                    outcome_prices_str = m.get("outcomePrices")
                    gamma_yes = None
                    gamma_no = None
                    if outcome_prices_str:
                        try:
                            if isinstance(outcome_prices_str, str):
                                outcome_prices = json.loads(outcome_prices_str)
                            else:
                                outcome_prices = outcome_prices_str
                            if outcome_prices and len(outcome_prices) >= 2:
                                gamma_yes = float(outcome_prices[0])
                                gamma_no = float(outcome_prices[1])
                        except Exception:
                            pass

                    markets_to_fetch.append({
                        "market_id": m.get("id"),
                        "player": player,
                        "prop": stat,
                        "line": line,
                        "yes_token": clob_tokens[0] if clob_tokens else None,
                        "gamma_yes": gamma_yes,
                        "gamma_no": gamma_no
                    })

        if not markets_to_fetch:
            return {}

        tasks = []
        for item in markets_to_fetch:
            if item["yes_token"]:
                tasks.append(self.fetch_book(session, item["yes_token"]))
            else:
                tasks.append(asyncio.sleep(0, result=None))

        books = await asyncio.gather(*tasks, return_exceptions=True)

        for item, book_data in zip(markets_to_fetch, books):
            player = item["player"]
            stat = item["prop"]
            line = item["line"]

            yes_bid = 0.0
            yes_ask = 0.0
            no_bid = 0.0
            no_ask = 0.0
            ask_usd = 0.0
            bid_usd = 0.0

            resolved_via_clob = False

            if book_data and not isinstance(book_data, Exception):
                bids = book_data.get("bids", [])
                asks = book_data.get("asks", [])
                if bids or asks:
                    if bids:
                        best_bid = max(bids, key=lambda x: float(x.get("price", 0.0)))
                        yes_bid = float(best_bid.get("price", 0.0))
                        yes_bid_size = float(best_bid.get("size", 0.0))
                        bid_usd = yes_bid * yes_bid_size
                    if asks:
                        best_ask = min(asks, key=lambda x: float(x.get("price", 0.0)))
                        yes_ask = float(best_ask.get("price", 0.0))
                        yes_ask_size = float(best_ask.get("size", 0.0))
                        ask_usd = yes_ask * yes_ask_size
                    no_bid = 1.0 - yes_ask if yes_ask > 0.0 else 0.0
                    no_ask = 1.0 - yes_bid if yes_bid > 0.0 else 0.0
                    resolved_via_clob = True

            if not resolved_via_clob or (yes_ask == 0.0 and yes_bid == 0.0):
                if item["gamma_yes"] is not None:
                    yes_bid = item["gamma_yes"]
                    yes_ask = item["gamma_yes"]
                    no_bid = item["gamma_no"] if item["gamma_no"] is not None else 1.0 - yes_bid
                    no_ask = no_bid
                    ask_usd = 0.0
                    bid_usd = 0.0

            if yes_ask > 0.0 or yes_bid > 0.0:
                mid_prob = (yes_ask + yes_bid) / 2.0
                if player not in parsed_props:
                    parsed_props[player] = {}
                if stat not in parsed_props[player]:
                    parsed_props[player][stat] = {}
                
                parsed_props[player][stat][line] = {
                    "player": player,
                    "prop": stat,
                    "line": line,
                    "yes_ask": yes_ask,
                    "yes_bid": yes_bid,
                    "no_ask": no_ask,
                    "no_bid": no_bid,
                    "odds_type": "implied_prob",
                    "book": "Polymarket",
                    "prob": mid_prob,
                    "ask_liquidity_usd": ask_usd,
                    "bid_liquidity_usd": bid_usd
                }

        logger_poly.info(f"Retrieved {len(parsed_props)} active translated player props from Polymarket.")
        return parsed_props

    def fetch_projections_sync(self) -> list:
        with Session(impersonate="chrome120", headers=self.headers) as s:
            url = POLY_GAMMA_URL
            params = {
                "series_id": str(POLY_NBA_SERIES_ID),
                "active": "true",
                "closed": "false"
            }
            results = []
            try:
                resp = s.get(url, params=params)
                if resp.status_code == 200:
                    events = resp.json()
                    for event in events:
                        for m in event.get("markets", []):
                            question = m.get("question", "")
                            player, stat, line = self.parse_nba_contract(question)
                            if player and stat and line is not None:
                                outcome_prices_str = m.get("outcomePrices")
                                yes_price = 0.0
                                if outcome_prices_str:
                                    try:
                                        if isinstance(outcome_prices_str, str):
                                            outcome_prices = json.loads(outcome_prices_str)
                                        else:
                                            outcome_prices = outcome_prices_str
                                        if outcome_prices and len(outcome_prices) >= 2:
                                            yes_price = float(outcome_prices[0])
                                    except Exception:
                                        pass
                                results.append({
                                    "market_id": m.get("id"),
                                    "player": player,
                                    "stat": stat,
                                    "line": line,
                                    "yes_price": yes_price,
                                    "question": question
                                })
            except Exception as e:
                logger_poly.error(f"Polymarket sync fetch error: {e}")
            return results


