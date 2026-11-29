"""ZINB-to-Kalshi Multi-Threshold Ladder Pricer and /v1/allocate portfolio sizer."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np
from scipy import stats

from src.feature_contract import FEATURE_SCHEMA_VERSION


def calculate_kalshi_fee(
    contracts: int,
    price: float,
    rate: float = 0.07,
    multiplier: float = 1.0,
) -> float:
    """Computes ceiling-rounded Kalshi contract fee in dollars.

    Formula: ceil(100 * multiplier * rate * contracts * price * (1 - price)) / 100.
    Supports both taker (rate=0.07) and passive maker (e.g. rate=0.0175 or 0.0).
    """
    c = int(contracts)
    p = float(price)
    r = float(rate)
    m = float(multiplier)
    if c <= 0 or r <= 0.0 or m <= 0.0 or p <= 0.0 or p >= 1.0:
        return 0.0
    raw_cents = 100.0 * m * r * c * p * (1.0 - p)
    return float(round(math.ceil(max(0.0, raw_cents - 1e-12)) / 100.0, 2))


def zinb_survival_at_least(
    threshold: int,
    mu: float,
    alpha_disp: float,
    zero_inflation_prob: float = 0.0,
) -> float:
    """Computes exact ZINB discrete survival probability P(X >= threshold)."""
    k = int(threshold)
    if k <= 0:
        return 1.0
    n_nb = 1.0 / max(float(alpha_disp), 1e-6)
    p_nb = n_nb / (n_nb + max(float(mu), 1e-9))
    pi = float(np.clip(zero_inflation_prob, 0.0, 0.999))
    cutoff = k - 1
    nb_cdf = float(stats.nbinom.cdf(cutoff, n_nb, p_nb))
    cdf = pi + (1.0 - pi) * nb_cdf
    return float(np.clip(1.0 - cdf, 1e-6, 1.0 - 1e-6))


def _best_bid_from_levels(levels: Any) -> Optional[float]:
    """Extracts the highest bid price in [0, 1] from ascending or descending Kalshi book levels."""
    if not levels:
        return None
    prices: List[float] = []
    for lvl in levels:
        if not isinstance(lvl, (list, tuple)) or len(lvl) < 1:
            continue
        raw_s = str(lvl[0]).strip()
        if not raw_s:
            continue
        val = float(raw_s)
        if "." not in raw_s and val > 1.0:
            val /= 100.0
        elif val > 1.0:
            val /= 100.0
        prices.append(val)
    return max(prices) if prices else None


def parse_orderbook_quotes(book: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
    """Normalizes Kalshi market summary or V2 L2 orderbook_fp/orderbook payload into [0, 1] quotes."""
    now_ms = int(time.time() * 1000)
    ts_ms = int(book.get("quote_timestamp_ms") or book.get("timestamp_ms") or now_ms)

    def _f(val: Any) -> Optional[float]:
        if val is None or val == "":
            return None
        return float(val)

    yes_bid = _f(book.get("yes_bid_dollars")) or _f(book.get("best_yes_bid"))
    yes_ask = _f(book.get("yes_ask_dollars")) or _f(book.get("best_yes_ask"))
    no_bid = _f(book.get("no_bid_dollars")) or _f(book.get("best_no_bid"))
    no_ask = _f(book.get("no_ask_dollars")) or _f(book.get("best_no_ask"))

    ob_fp = book.get("orderbook_fp")
    if isinstance(ob_fp, dict):
        fp_yes_bid = _best_bid_from_levels(ob_fp.get("yes_dollars"))
        fp_no_bid = _best_bid_from_levels(ob_fp.get("no_dollars"))
        if fp_yes_bid is not None:
            yes_bid = fp_yes_bid
        if fp_no_bid is not None:
            no_bid = fp_no_bid

    ob = book.get("orderbook")
    if isinstance(ob, dict):
        ob_yes_bid = _best_bid_from_levels(ob.get("yes") or ob.get("yes_dollars"))
        ob_no_bid = _best_bid_from_levels(ob.get("no") or ob.get("no_dollars"))
        if yes_bid is None and ob_yes_bid is not None:
            yes_bid = ob_yes_bid
        if no_bid is None and ob_no_bid is not None:
            no_bid = ob_no_bid

    # Cross-derive asks from reciprocal bids when L2 orderbook supplies bid ladders
    if yes_ask is None and no_bid is not None:
        yes_ask = round(1.0 - no_bid, 4)
    if no_ask is None and yes_bid is not None:
        no_ask = round(1.0 - yes_bid, 4)
    if yes_bid is None and no_ask is not None:
        yes_bid = round(1.0 - no_ask, 4)
    if no_bid is None and yes_ask is not None:
        no_bid = round(1.0 - yes_ask, 4)

    return (
        float(yes_bid or 0.0),
        float(yes_ask or 1.0),
        float(no_bid or 0.0),
        float(no_ask or 1.0),
        ts_ms,
    )


@dataclass
class LadderRungCandidate:
    ticker: str
    player_id: str
    stat_key: str
    threshold: int
    side: str  # "bid" (buy YES) or "ask" (sell YES == buy NO at 1 - order_price)
    execution_mode: str  # "taker" or "maker"
    time_in_force: str  # "immediate_or_cancel" or "good_till_canceled"
    post_only: bool
    order_price: float  # Kalshi limit price on YES book
    effective_cost: float  # Cost per contract (order_price for YES, 1 - order_price for NO)
    unit_fee: float
    model_prob: float  # P(winning contract)
    yes_prob: float  # P(X >= threshold)
    ev_edge: float  # net EV per contract in dollars: p_model - (effective_cost + unit_fee)
    spread: float
    quote_timestamp_ms: int
    yes_bid: float = 0.0
    yes_ask: float = 1.0
    market_mid: Optional[float] = None
    prediction_id: Optional[str] = None
    team_id: Optional[int] = None
    game_id: Optional[int] = None
    position: Optional[str] = None
    ewma_minutes: Optional[float] = None
    vacated_usage: Optional[float] = None
    opp_pace_factor: Optional[float] = None
    team_strength: Optional[float] = None
    recommended_count: int = 0
    allocated_dollars: float = 0.0


class LadderPricer:
    """Evaluates Kalshi multi-threshold prop ladders from ZINB parameters and sizes via /v1/allocate."""

    def __init__(
        self,
        *,
        min_edge_bps: float = 300.0,
        taker_fee_rate: float = 0.07,
        maker_fee_rate: float = 0.0175,
        fee_multiplier: float = 1.0,
        min_spread_for_maker: float = 0.02,
        round_half_up_min_contract: bool = True,
    ):
        self.min_edge_bps = float(min_edge_bps)
        self.min_edge_dollars = self.min_edge_bps / 10000.0
        self.taker_fee_rate = float(taker_fee_rate)
        self.maker_fee_rate = float(maker_fee_rate)
        self.fee_multiplier = float(fee_multiplier)
        self.min_spread_for_maker = float(min_spread_for_maker)
        self.round_half_up_min_contract = bool(round_half_up_min_contract)

    def evaluate_rung(
        self,
        *,
        ticker: str,
        player_id: str,
        stat_key: str,
        threshold: int,
        mu: float,
        alpha_disp: float,
        zero_inflation_prob: float,
        orderbook: Dict[str, Any],
        prediction_id: Optional[str] = None,
        team_id: Optional[int] = None,
        game_id: Optional[int] = None,
        position: Optional[str] = None,
        ewma_minutes: Optional[float] = None,
        vacated_usage: Optional[float] = None,
        opp_pace_factor: Optional[float] = None,
        team_strength: Optional[float] = None,
    ) -> List[LadderRungCandidate]:
        """Scores YES ('bid') and NO ('ask') across taker and passive maker modes for a single rung."""
        yes_bid, yes_ask, no_bid, no_ask, ts_ms = parse_orderbook_quotes(orderbook)
        if yes_bid <= 0.0 or yes_ask >= 1.0 or yes_ask < yes_bid:
            return []

        spread = round(yes_ask - yes_bid, 4)
        market_mid = round((yes_bid + yes_ask) / 2.0, 6)
        p_yes = zinb_survival_at_least(threshold, mu, alpha_disp, zero_inflation_prob)
        p_no = float(np.clip(1.0 - p_yes, 1e-6, 1.0 - 1e-6))

        common = {
            "ticker": ticker,
            "player_id": str(player_id),
            "stat_key": str(stat_key),
            "threshold": int(threshold),
            "yes_prob": p_yes,
            "spread": spread,
            "quote_timestamp_ms": ts_ms,
            "yes_bid": float(yes_bid),
            "yes_ask": float(yes_ask),
            "market_mid": market_mid,
            "prediction_id": prediction_id,
            "team_id": team_id,
            "game_id": game_id,
            "position": position,
            "ewma_minutes": ewma_minutes,
            "vacated_usage": vacated_usage,
            "opp_pace_factor": opp_pace_factor,
            "team_strength": team_strength,
        }

        candidates: List[LadderRungCandidate] = []

        # 1. YES Taker (bid @ best_yes_ask, IOC)
        fee_yes_t = calculate_kalshi_fee(1, yes_ask, rate=self.taker_fee_rate, multiplier=self.fee_multiplier)
        ev_yes_t = p_yes - (yes_ask + fee_yes_t)
        candidates.append(
            LadderRungCandidate(
                side="bid",
                execution_mode="taker",
                time_in_force="immediate_or_cancel",
                post_only=False,
                order_price=round(yes_ask, 4),
                effective_cost=round(yes_ask, 4),
                unit_fee=fee_yes_t,
                model_prob=p_yes,
                ev_edge=float(ev_yes_t),
                **common,
            )
        )

        # 2. YES Passive Maker (bid @ min(best_bid + 0.01, best_ask - 0.01), GTC post_only)
        if spread >= self.min_spread_for_maker - 1e-9:
            yes_maker = round(min(yes_bid + 0.01, yes_ask - 0.01), 4)
            if yes_maker < yes_ask - 1e-9 and yes_maker > 0.0:
                fee_yes_m = calculate_kalshi_fee(
                    1, yes_maker, rate=self.maker_fee_rate, multiplier=self.fee_multiplier
                )
                ev_yes_m = p_yes - (yes_maker + fee_yes_m)
                candidates.append(
                    LadderRungCandidate(
                        side="bid",
                        execution_mode="maker",
                        time_in_force="good_till_canceled",
                        post_only=True,
                        order_price=yes_maker,
                        effective_cost=yes_maker,
                        unit_fee=fee_yes_m,
                        model_prob=p_yes,
                        ev_edge=float(ev_yes_m),
                        **common,
                    )
                )

        # 3. NO Taker (ask @ best_yes_bid -> effective NO cost = 1 - best_yes_bid, IOC)
        no_taker_cost = round(1.0 - yes_bid, 4)
        if 0.0 < no_taker_cost < 1.0:
            fee_no_t = calculate_kalshi_fee(
                1, no_taker_cost, rate=self.taker_fee_rate, multiplier=self.fee_multiplier
            )
            ev_no_t = p_no - (no_taker_cost + fee_no_t)
            candidates.append(
                LadderRungCandidate(
                    side="ask",
                    execution_mode="taker",
                    time_in_force="immediate_or_cancel",
                    post_only=False,
                    order_price=round(yes_bid, 4),
                    effective_cost=no_taker_cost,
                    unit_fee=fee_no_t,
                    model_prob=p_no,
                    ev_edge=float(ev_no_t),
                    **common,
                )
            )

        # 4. NO Passive Maker (improved NO cost = min(no_bid + 0.01, no_ask - 0.01), order_price = 1 - no_maker)
        if spread >= self.min_spread_for_maker - 1e-9:
            no_maker_cost = round(min(no_bid + 0.01, no_ask - 0.01), 4)
            yes_ask_maker = round(1.0 - no_maker_cost, 4)
            if yes_ask_maker > yes_bid + 1e-9 and 0.0 < no_maker_cost < 1.0:
                fee_no_m = calculate_kalshi_fee(
                    1, no_maker_cost, rate=self.maker_fee_rate, multiplier=self.fee_multiplier
                )
                ev_no_m = p_no - (no_maker_cost + fee_no_m)
                candidates.append(
                    LadderRungCandidate(
                        side="ask",
                        execution_mode="maker",
                        time_in_force="good_till_canceled",
                        post_only=True,
                        order_price=yes_ask_maker,
                        effective_cost=no_maker_cost,
                        unit_fee=fee_no_m,
                        model_prob=p_no,
                        ev_edge=float(ev_no_m),
                        **common,
                    )
                )

        return candidates

    def select_optimal_rungs(
        self,
        *,
        player_id: str,
        stat_key: str,
        mu: float,
        alpha_disp: float,
        zero_inflation_prob: float,
        rungs: List[Dict[str, Any]],
        prediction_id: Optional[str] = None,
        quote_quality_fn: Optional[Callable[[LadderRungCandidate], Any]] = None,
    ) -> List[LadderRungCandidate]:
        """Selects optimal non-dominated execution candidates exceeding min_edge_bps across ladder rungs."""
        best_per_rung: List[LadderRungCandidate] = []
        rejected_by_quote: List[LadderRungCandidate] = []
        for rung in rungs:
            evaluated = self.evaluate_rung(
                ticker=str(rung["ticker"]),
                player_id=player_id,
                stat_key=stat_key,
                threshold=int(rung["threshold"]),
                mu=mu,
                alpha_disp=alpha_disp,
                zero_inflation_prob=zero_inflation_prob,
                orderbook=rung["orderbook"],
                prediction_id=prediction_id or rung.get("prediction_id"),
                team_id=rung.get("team_id"),
                game_id=rung.get("game_id"),
                position=rung.get("position"),
                ewma_minutes=rung.get("ewma_minutes"),
                vacated_usage=rung.get("vacated_usage"),
                opp_pace_factor=rung.get("opp_pace_factor"),
                team_strength=rung.get("team_strength"),
            )
            eligible = [c for c in evaluated if c.ev_edge >= self.min_edge_dollars]
            if not eligible:
                continue
            if quote_quality_fn is not None:
                ok_eligible = [c for c in eligible if quote_quality_fn(c).approved]
                pool = ok_eligible if ok_eligible else eligible
            else:
                pool = eligible
            # Prefer highest net EV edge; tie-break toward passive maker to minimize spread crossing
            best = max(pool, key=lambda c: (round(c.ev_edge, 6), 1 if c.execution_mode == "maker" else 0))
            if quote_quality_fn is not None and not quote_quality_fn(best).approved:
                rejected_by_quote.append(best)
            else:
                best_per_rung.append(best)

        # Prune strictly dominated rungs within quote-valid legs so illiquid rungs never hide valid ones
        non_dominated: List[LadderRungCandidate] = []
        for cand in sorted(best_per_rung, key=lambda c: c.ev_edge, reverse=True):
            c_total_cost = cand.effective_cost + cand.unit_fee
            dominated = False
            for kept in non_dominated:
                if kept.side == cand.side:
                    kept_cost = kept.effective_cost + kept.unit_fee
                    if kept.model_prob >= cand.model_prob + 1e-6 and kept_cost <= c_total_cost + 1e-6:
                        dominated = True
                        break
            if not dominated:
                non_dominated.append(cand)
        return non_dominated + rejected_by_quote

    async def size_with_allocator(
        self,
        candidates: List[LadderRungCandidate],
        *,
        inference_url: str = "http://localhost:8000",
        bankroll_usd: float,
        kelly_fraction: float = 0.25,
        max_bankroll_fraction: float = 0.05,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> List[LadderRungCandidate]:
        """Routes selected Kalshi ladder legs through POST /v1/allocate and sets contract counts."""
        if not candidates:
            return []
        if bankroll_usd is None or float(bankroll_usd) <= 0.0:
            raise ValueError(f"bankroll_usd must be positive, got {bankroll_usd!r}.")
        resolved_bankroll = float(bankroll_usd)

        req_candidates = []
        for c in candidates:
            unit_outlay = max(float(c.effective_cost) + float(c.unit_fee), 1e-4)
            prob_clamped = float(np.clip(float(c.model_prob), 1e-4, 1.0 - 1e-4))
            odds_clamped = float(np.clip(1.0 / unit_outlay, 1.0001, 1000.0))
            edge_clamped = float(np.clip(float(c.ev_edge) / unit_outlay, -1.0, 10.0))
            line_val = float(np.clip(float(c.threshold) - 0.5, 0.0, 200.0))
            ewma_min = (
                float(np.clip(float(c.ewma_minutes), 0.0, 65.0))
                if c.ewma_minutes is not None
                else None
            )
            vac_usg = (
                float(np.clip(float(c.vacated_usage), 0.0, 2.0))
                if c.vacated_usage is not None
                else None
            )
            opp_pace = (
                float(np.clip(float(c.opp_pace_factor), 1e-3, 200.0))
                if c.opp_pace_factor is not None
                else None
            )
            team_str = (
                float(np.clip(float(c.team_strength), -100.0, 100.0))
                if c.team_strength is not None
                else None
            )
            req_candidates.append(
                {
                    "leg_id": str(c.ticker),
                    "player_id": str(c.player_id) or "unknown",
                    "team_id": c.team_id,
                    "game_id": c.game_id,
                    "stat": str(c.stat_key) or "points",
                    "side": "Over" if c.side == "bid" else "Under",
                    "marginal_prob": prob_clamped,
                    "payout_odds": odds_clamped,
                    "expected_edge": edge_clamped,
                    "line": line_val,
                    "position": c.position,
                    "ewma_minutes": ewma_min,
                    "vacated_usage": vac_usg,
                    "opp_pace_factor": opp_pace,
                    "team_strength": team_str,
                }
            )

        # Enforce AllocateRequest max_length=100 by batching safely if needed
        dollar_stakes: List[float] = []
        kelly_weights: List[float] = []

        async def _post_chunk(client: httpx.AsyncClient, chunk: List[Dict[str, Any]]) -> None:
            payload = {
                "schema_version": FEATURE_SCHEMA_VERSION,
                "league": "NBA",
                "bankroll_usd": resolved_bankroll,
                "kelly_fraction": float(kelly_fraction),
                "max_bankroll_fraction": float(max_bankroll_fraction),
                "candidates": chunk,
            }
            resp = await client.post(f"{inference_url.rstrip('/')}/v1/allocate", json=payload)
            resp.raise_for_status()
            body = resp.json()
            dollar_stakes.extend(float(x) for x in body.get("dollar_stakes", []))
            kw_raw = body.get("allocations", body.get("kelly_weights", []))
            kelly_weights.extend(float(x) for x in kw_raw)

        if http_client is not None:
            for start in range(0, len(req_candidates), 100):
                await _post_chunk(http_client, req_candidates[start : start + 100])
        else:
            async with httpx.AsyncClient(timeout=5.0) as client:
                for start in range(0, len(req_candidates), 100):
                    await _post_chunk(client, req_candidates[start : start + 100])

        sized: List[LadderRungCandidate] = []
        for idx, cand in enumerate(candidates):
            dollars = float(dollar_stakes[idx]) if idx < len(dollar_stakes) else 0.0
            kw = (
                float(kelly_weights[idx])
                if idx < len(kelly_weights)
                else (dollars / resolved_bankroll)
            )
            unit_outlay = cand.effective_cost + cand.unit_fee
            count = int(math.floor(max(0.0, dollars) / max(unit_outlay, 1e-4)))
            if (
                count == 0
                and self.round_half_up_min_contract
                and cand.ev_edge >= self.min_edge_dollars
                and kw > 0.0
                and dollars >= 0.5 * cand.effective_cost - 1e-9
            ):
                count = 1
            cand.allocated_dollars = dollars
            cand.recommended_count = count
            sized.append(cand)
        return sized
