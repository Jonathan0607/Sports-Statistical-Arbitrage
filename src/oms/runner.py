"""Sandbox-first CLI execution runner for Kalshi ZINB multi-threshold ladders."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import os
import signal
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from src.drift_monitor import DriftMonitor
from src.feature_contract import FEATURE_SCHEMA_VERSION
from src.oms.kalshi_client import KalshiAmbiguousWriteError, KalshiAPIError, KalshiClient
from src.oms.ladder_pricer import LadderPricer
from src.oms.market_discovery import KALSHI_NBA_SERIES_TO_STAT, KalshiNBADiscovery
from src.oms.reconciler import SettlementReconciler
from src.oms.risk_guardrails import RiskGuardrails, RiskLimits

logger = logging.getLogger("KalshiOMSRunner")


def parse_kalshi_balance_usd(balance_payload: Dict[str, Any]) -> float:
    """Extracts available cash in USD from Kalshi /portfolio/balance (cents or *_dollars)."""
    if not isinstance(balance_payload, dict):
        return 0.0
    for key in ("available_cash_usd", "balance_dollars", "cash_dollars", "available_balance_dollars"):
        raw = balance_payload.get(key)
        if raw is not None and raw != "":
            return max(0.0, float(raw))
    raw_cents = balance_payload.get("balance")
    if raw_cents is not None and raw_cents != "":
        return max(0.0, float(raw_cents) / 100.0)
    return 0.0


def parse_kalshi_account_balances(balance_payload: Dict[str, Any]) -> Tuple[float, float]:
    """Returns (available_cash_usd, total_equity_usd) separating locked position collateral."""
    available_cash = parse_kalshi_balance_usd(balance_payload)
    if not isinstance(balance_payload, dict):
        return available_cash, available_cash

    if balance_payload.get("total_equity_usd") is not None and balance_payload.get("total_equity_usd") != "":
        equity = max(available_cash, float(balance_payload["total_equity_usd"]))
        return available_cash, equity

    locked_val = 0.0
    for key in ("portfolio_value_dollars", "portfolio_value_usd"):
        raw = balance_payload.get(key)
        if raw is not None and raw != "":
            locked_val = max(0.0, float(raw))
            break
    else:
        raw_pv = balance_payload.get("portfolio_value")
        if raw_pv is not None and raw_pv != "":
            locked_val = max(0.0, float(raw_pv) / 100.0)

    return available_cash, max(available_cash, available_cash + locked_val)


def build_deterministic_client_order_id(
    *,
    ticker: str,
    side: str,
    execution_mode: str,
    limit_price: float,
    bucket_seconds: int = 300,
    now_ts: Optional[float] = None,
) -> str:
    """Builds a deterministic bucketed client_order_id to pair local pre-write intent with Kalshi 409 idempotency."""
    ts = time.time() if now_ts is None else float(now_ts)
    bucket = int(ts // max(1, int(bucket_seconds)))
    price_cents = int(round(float(limit_price) * 100.0))
    raw = f"live|{ticker}|{side}|{execution_mode}|{price_cents}|{bucket}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"oms-{bucket}-{digest}"


async def _handle_inference_error(
    exc: Exception,
    *,
    endpoint: str,
    dry_run: bool,
    active_guardrails: RiskGuardrails,
    kalshi_client: KalshiClient,
    summary: Dict[str, Any],
) -> None:
    """Separates 4xx schema/client errors from 5xx/network outages before cancelling open orders."""
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        detail = exc.response.text
        logger.error(f"Inference /v1/{endpoint} HTTP {status_code}: {detail}")
        if 400 <= status_code < 500:
            summary["aborted_reason"] = f"inference_{endpoint}_client_error:{status_code}:{detail[:300]}"
            return
    logger.error(f"Inference /v1/{endpoint} outage ({exc}); cancelling open orders={not dry_run}.")
    if not dry_run:
        summary["cancelled_on_failsafe"] = await active_guardrails.handle_inference_failure(
            kalshi_client
        )
    summary["aborted_reason"] = f"inference_{endpoint}_outage:{exc}"


async def _cancel_stale_resting_orders(
    *,
    kalshi_client: KalshiClient,
    reconciler: SettlementReconciler,
    resting_orders: List[Dict[str, Any]],
    ev_by_ticker_side: Dict[Tuple[str, str], float],
    cutoff_by_ticker: Dict[str, str],
    min_seconds_to_tipoff: int,
    maker_cancel_ev_threshold: float,
    active_tickers: set[str],
    by_ticker: Dict[str, float],
    total_exp: float,
    remaining_cash_usd: Optional[float],
    summary: Dict[str, Any],
) -> Tuple[float, Optional[float]]:
    """Cancels resting maker orders whose EV flipped negative or whose tip-off is imminent."""
    now_utc = datetime.now(timezone.utc)
    for ro in resting_orders:
        ro_id = ro.get("order_id") or ro.get("id")
        ro_ticker = str(ro.get("ticker") or "")
        if not ro_id or not ro_ticker:
            continue
        ro_side_raw = str(ro.get("side") or "yes").strip().lower()
        ro_side = "bid" if ro_side_raw in ("yes", "bid") else "ask"
        cancel_reason: Optional[str] = None

        cutoff_s = cutoff_by_ticker.get(ro_ticker)
        if cutoff_s and min_seconds_to_tipoff >= 0:
            tip_dt = pd.to_datetime(cutoff_s, utc=True, errors="coerce")
            if not pd.isna(tip_dt):
                secs_rem = (tip_dt.to_pydatetime() - now_utc).total_seconds()
                if secs_rem < float(min_seconds_to_tipoff):
                    cancel_reason = f"imminent_tipoff:{secs_rem:.0f}s<{min_seconds_to_tipoff}s"

        cur_ev = ev_by_ticker_side.get((ro_ticker, ro_side))
        if cancel_reason is None and cur_ev is not None and cur_ev <= float(maker_cancel_ev_threshold):
            cancel_reason = f"negative_ev:{cur_ev:.4f}<={maker_cancel_ev_threshold:.4f}"

        if not cancel_reason:
            continue

        try:
            await kalshi_client.cancel_order(str(ro_id), market_ticker=ro_ticker)
            ro_cid = ro.get("client_order_id")
            if ro_cid:
                reconciler.update_order_submission(
                    str(ro_cid),
                    kalshi_order_id=str(ro_id),
                    status="cancelled",
                    rejection_reason=cancel_reason,
                )
            cnt_c, cost_c = reconciler._extract_order_notional(ro)
            freed = cnt_c * cost_c
            by_ticker[ro_ticker] = max(0.0, by_ticker.get(ro_ticker, 0.0) - freed)
            total_exp = max(0.0, total_exp - freed)
            if remaining_cash_usd is not None:
                remaining_cash_usd += freed
            active_tickers.discard(ro_ticker)
            summary["orders_cancelled"].append(
                {"order_id": str(ro_id), "ticker": ro_ticker, "reason": cancel_reason}
            )
        except KalshiAPIError as exc:
            logger.warning(f"Failed cancelling stale order {ro_id} ({ro_ticker}): {exc}")
    return total_exp, remaining_cash_usd


async def run_cycle(
    *,
    kalshi_client: KalshiClient,
    pricer: LadderPricer,
    guardrails: Optional[RiskGuardrails] = None,
    reconciler: SettlementReconciler,
    inference_url: str = "http://localhost:8000",
    predict_requests: Optional[List[Dict[str, Any]]] = None,
    market_rungs_by_player_stat: Optional[Dict[tuple, List[Dict[str, Any]]]] = None,
    bankroll_usd: Optional[float] = None,
    dry_run: bool = True,
    inference_http_client: Optional[httpx.AsyncClient] = None,
    discovery_telemetry: Optional[Dict[str, Any]] = None,
    min_seconds_to_tipoff: int = 300,
    maker_cancel_ev_threshold: float = 0.0,
    idempotency_bucket_seconds: int = 300,
) -> Dict[str, Any]:
    """Executes one complete inference -> ladder pricing -> Kelly allocation -> risk -> OMS cycle."""
    summary: Dict[str, Any] = {
        "dry_run": bool(dry_run),
        "bankroll_usd": float(bankroll_usd) if bankroll_usd is not None else None,
        "available_cash_usd": None,
        "discovery": dict(discovery_telemetry) if discovery_telemetry is not None else None,
        "predicted_edges": [],
        "orders_submitted": [],
        "orders_blocked": [],
        "orders_ambiguous": [],
        "orders_cancelled": [],
        "cancelled_on_failsafe": [],
        "reconciliation": {},
        "fills_sync": {},
        "settlements_sync": {},
    }

    active_guardrails = guardrails or RiskGuardrails(drift_monitor=reconciler.drift_monitor)

    if active_guardrails.is_kill_switch_active():
        if not dry_run:
            summary["cancelled_on_failsafe"] = await active_guardrails.enforce_kill_switch_cancel_all(
                kalshi_client
            )
        summary["aborted_reason"] = "kill_switch_active"
        return summary

    if discovery_telemetry and discovery_telemetry.get("stale_db_blocked"):
        summary["aborted_reason"] = str(
            discovery_telemetry.get("aborted_reason") or "stale_db_data"
        )
        return summary

    owns_client = inference_http_client is None
    client = inference_http_client or httpx.AsyncClient(timeout=5.0)
    try:
        try:
            drift_resp = await client.get(f"{inference_url.rstrip('/')}/v1/drift")
            drift_resp.raise_for_status()
            drift_report = drift_resp.json()
        except Exception as exc:
            await _handle_inference_error(
                exc,
                endpoint="drift",
                dry_run=dry_run,
                active_guardrails=active_guardrails,
                kalshi_client=kalshi_client,
                summary=summary,
            )
            return summary

        if drift_report.get("fallback_active"):
            summary["aborted_reason"] = "drift_circuit_breaker_fallback_active"
            return summary

        try:
            pre_fills = await reconciler.sync_fills(kalshi_client)
            pre_recon = await reconciler.reconcile_open_orders(kalshi_client)
            summary["reconciliation"] = {
                "resting_count": len(pre_recon["resting_orders"]),
                "positions_count": len(pre_recon["positions"]),
                "promoted_orders": pre_recon["promoted_orders"],
                "resolved_absent_orders": pre_recon["resolved_absent_orders"],
                "exchange_untracked_exposure_usd": round(pre_recon["exchange_untracked_exposure_usd"], 4),
                "pre_fills_inserted": pre_fills.get("fills_inserted", 0),
            }
        except KalshiAPIError as exc:
            logger.error(f"Exchange reconciliation failed ({exc}); aborting cycle fail-closed.")
            summary["aborted_reason"] = f"kalshi_reconciliation_failed:{exc}"
            return summary

        if not predict_requests or not market_rungs_by_player_stat:
            summary["fills_sync"] = pre_fills
            summary["closing_lines_sync"] = await reconciler.capture_closing_lines(kalshi_client)
            summary["shadow_settlements_sync"] = await reconciler.sync_shadow_settlements(kalshi_client)
            summary["settlements_sync"] = await reconciler.sync_settlements(kalshi_client)
            return summary

        if bankroll_usd is None:
            bal_payload = await kalshi_client.get_balance()
            available_cash_usd, total_equity_usd = parse_kalshi_account_balances(bal_payload)
            resolved_bankroll_usd = total_equity_usd
            remaining_cash_usd: Optional[float] = available_cash_usd
        else:
            resolved_bankroll_usd = float(bankroll_usd)
            total_equity_usd = resolved_bankroll_usd
            remaining_cash_usd = resolved_bankroll_usd

        summary["bankroll_usd"] = resolved_bankroll_usd
        summary["available_cash_usd"] = remaining_cash_usd
        if resolved_bankroll_usd <= 0.0:
            summary["aborted_reason"] = "insufficient_balance"
            return summary

        if guardrails is None:
            scaled_limits = RiskLimits.for_equity(total_equity_usd)
            active_guardrails = RiskGuardrails(
                limits=scaled_limits,
                drift_monitor=reconciler.drift_monitor,
            )
        summary["risk_limits"] = {
            "max_order_notional_usd": active_guardrails.limits.max_order_notional_usd,
            "max_market_exposure_usd": active_guardrails.limits.max_market_exposure_usd,
            "max_total_exposure_usd": active_guardrails.limits.max_total_exposure_usd,
            "max_daily_loss_usd": active_guardrails.limits.max_daily_loss_usd,
        }

        try:
            pred_resp = await client.post(
                f"{inference_url.rstrip('/')}/v1/predict",
                json={"schema_version": FEATURE_SCHEMA_VERSION, "requests": predict_requests},
            )
            pred_resp.raise_for_status()
            pred_body = pred_resp.json()
        except Exception as exc:
            await _handle_inference_error(
                exc,
                endpoint="predict",
                dry_run=dry_run,
                active_guardrails=active_guardrails,
                kalshi_client=kalshi_client,
                summary=summary,
            )
            return summary

        model_version = str(pred_body.get("model_version") or "") or None
        all_candidates = []
        ev_by_ticker_side: Dict[Tuple[str, str], float] = {}
        cutoff_by_ticker: Dict[str, str] = {}
        for pred in pred_body.get("predictions", []):
            key = (str(pred["player_id"]), str(pred["stat"]))
            rungs = market_rungs_by_player_stat.get(key, [])
            if not rungs:
                continue
            zinb = pred["zinb"]
            mu_val = float(zinb["mu"])
            alpha_val = float(zinb["alpha_disp"])
            pi_val = float(zinb["zero_inflation_prob"])

            for r_info in rungs:
                tkr = str(r_info["ticker"])
                if r_info.get("cutoff_iso"):
                    cutoff_by_ticker[tkr] = str(r_info["cutoff_iso"])
                for ev_cand in pricer.evaluate_rung(
                    ticker=tkr,
                    player_id=str(pred["player_id"]),
                    stat_key=str(pred["stat"]),
                    threshold=int(r_info["threshold"]),
                    mu=mu_val,
                    alpha_disp=alpha_val,
                    zero_inflation_prob=pi_val,
                    orderbook=r_info["orderbook"],
                    prediction_id=pred.get("prediction_id"),
                ):
                    ts_key = (ev_cand.ticker, ev_cand.side)
                    if ts_key not in ev_by_ticker_side or ev_cand.ev_edge > ev_by_ticker_side[ts_key]:
                        ev_by_ticker_side[ts_key] = float(ev_cand.ev_edge)

            selected = pricer.select_optimal_rungs(
                player_id=str(pred["player_id"]),
                stat_key=str(pred["stat"]),
                mu=mu_val,
                alpha_disp=alpha_val,
                zero_inflation_prob=pi_val,
                rungs=rungs,
                prediction_id=pred.get("prediction_id"),
                quote_quality_fn=active_guardrails.check_quote_quality,
            )
            for cand in selected:
                summary["predicted_edges"].append(
                    {
                        "ticker": cand.ticker,
                        "player_id": cand.player_id,
                        "stat": cand.stat_key,
                        "side": cand.side,
                        "mode": cand.execution_mode,
                        "ev_edge": round(cand.ev_edge, 4),
                        "spread": round(cand.spread, 4),
                    }
                )
            all_candidates.extend(selected)

        active_tickers: set[str] = set(pre_recon["active_tickers"])
        by_ticker = dict(pre_recon["by_ticker"])
        total_exp = float(pre_recon["total_exposure_usd"])
        realized_pnl = float(pre_recon["realized_daily_pnl_usd"])

        if not dry_run and pre_recon["resting_orders"]:
            total_exp, remaining_cash_usd = await _cancel_stale_resting_orders(
                kalshi_client=kalshi_client,
                reconciler=reconciler,
                resting_orders=pre_recon["resting_orders"],
                ev_by_ticker_side=ev_by_ticker_side,
                cutoff_by_ticker=cutoff_by_ticker,
                min_seconds_to_tipoff=min_seconds_to_tipoff,
                maker_cancel_ev_threshold=maker_cancel_ev_threshold,
                active_tickers=active_tickers,
                by_ticker=by_ticker,
                total_exp=total_exp,
                remaining_cash_usd=remaining_cash_usd,
                summary=summary,
            )

        # Pre-filter illiquid/stale/out-of-bounds quotes BEFORE calling /v1/allocate
        allocatable_candidates = []
        for cand in all_candidates:
            q_dec = active_guardrails.check_quote_quality(cand)
            if not q_dec.approved:
                rej_cid = f"rej-{uuid.uuid4().hex[:24]}"
                reconciler.record_order(
                    client_order_id=rej_cid,
                    ticker=cand.ticker,
                    player_id=cand.player_id,
                    stat_key=cand.stat_key,
                    threshold=cand.threshold,
                    side=cand.side,
                    execution_mode=cand.execution_mode,
                    limit_price=cand.order_price,
                    effective_cost=cand.effective_cost,
                    requested_count=0,
                    model_prob=cand.model_prob,
                    expected_ev=cand.ev_edge,
                    prediction_id=cand.prediction_id,
                    status="rejected",
                    env=kalshi_client.env,
                    model_version=model_version,
                    best_bid_at_entry=cand.yes_bid,
                    best_ask_at_entry=cand.yes_ask,
                    market_mid_at_entry=cand.market_mid,
                    rejection_reason=q_dec.reason,
                )
                summary["orders_blocked"].append({"ticker": cand.ticker, "reason": q_dec.reason})
                continue
            allocatable_candidates.append(cand)

        if allocatable_candidates:
            try:
                sized_candidates = await pricer.size_with_allocator(
                    allocatable_candidates,
                    inference_url=inference_url,
                    bankroll_usd=resolved_bankroll_usd,
                    http_client=client,
                )
            except Exception as exc:
                await _handle_inference_error(
                    exc,
                    endpoint="allocate",
                    dry_run=dry_run,
                    active_guardrails=active_guardrails,
                    kalshi_client=kalshi_client,
                    summary=summary,
                )
                summary["fills_sync"] = await reconciler.sync_fills(kalshi_client)
                summary["closing_lines_sync"] = await reconciler.capture_closing_lines(kalshi_client)
                summary["shadow_settlements_sync"] = await reconciler.sync_shadow_settlements(kalshi_client)
                summary["settlements_sync"] = await reconciler.sync_settlements(kalshi_client)
                return summary

            for cand in sized_candidates:
                req_cnt = int(cand.recommended_count)
                if req_cnt <= 0:
                    summary["orders_blocked"].append(
                        {"ticker": cand.ticker, "reason": "zero_contracts_allocated"}
                    )
                    continue
                if not dry_run and cand.ticker in active_tickers:
                    summary["orders_blocked"].append(
                        {"ticker": cand.ticker, "reason": "active_order_or_position_exists"}
                    )
                    continue

                decision = active_guardrails.evaluate_order(
                    requested_count=req_cnt,
                    effective_cost=cand.effective_cost,
                    spread=cand.spread,
                    quote_timestamp_ms=cand.quote_timestamp_ms,
                    current_market_exposure_usd=by_ticker.get(cand.ticker, 0.0),
                    current_total_exposure_usd=total_exp,
                    available_cash_usd=remaining_cash_usd,
                    realized_daily_pnl_usd=realized_pnl,
                    drift_report=drift_report,
                )
                if not decision.approved:
                    rej_cid = f"rej-{uuid.uuid4().hex[:24]}"
                    reconciler.record_order(
                        client_order_id=rej_cid,
                        ticker=cand.ticker,
                        player_id=cand.player_id,
                        stat_key=cand.stat_key,
                        threshold=cand.threshold,
                        side=cand.side,
                        execution_mode=cand.execution_mode,
                        limit_price=cand.order_price,
                        effective_cost=cand.effective_cost,
                        requested_count=req_cnt,
                        model_prob=cand.model_prob,
                        expected_ev=cand.ev_edge,
                        prediction_id=cand.prediction_id,
                        status="rejected",
                        env=kalshi_client.env,
                        model_version=model_version,
                        best_bid_at_entry=cand.yes_bid,
                        best_ask_at_entry=cand.yes_ask,
                        market_mid_at_entry=cand.market_mid,
                        rejection_reason=decision.reason,
                    )
                    summary["orders_blocked"].append({"ticker": cand.ticker, "reason": decision.reason})
                    continue

                if dry_run:
                    cid = f"dry-{uuid.uuid4().hex[:24]}"
                    reconciler.record_order(
                        client_order_id=cid,
                        ticker=cand.ticker,
                        player_id=cand.player_id,
                        stat_key=cand.stat_key,
                        threshold=cand.threshold,
                        side=cand.side,
                        execution_mode=cand.execution_mode,
                        limit_price=cand.order_price,
                        effective_cost=cand.effective_cost,
                        requested_count=decision.adjusted_count,
                        model_prob=cand.model_prob,
                        expected_ev=cand.ev_edge,
                        prediction_id=cand.prediction_id,
                        status="dry_run",
                        env=kalshi_client.env,
                        model_version=model_version,
                        best_bid_at_entry=cand.yes_bid,
                        best_ask_at_entry=cand.yes_ask,
                        market_mid_at_entry=cand.market_mid,
                    )
                    summary["orders_submitted"].append(
                        {
                            "client_order_id": cid,
                            "ticker": cand.ticker,
                            "count": decision.adjusted_count,
                            "dry_run": True,
                        }
                    )
                else:
                    cid = build_deterministic_client_order_id(
                        ticker=cand.ticker,
                        side=cand.side,
                        execution_mode=cand.execution_mode,
                        limit_price=cand.order_price,
                        bucket_seconds=idempotency_bucket_seconds,
                    )
                    existing_order = reconciler.get_order(cid)
                    if existing_order is not None:
                        if existing_order["status"] in reconciler._OPEN_STATUSES:
                            summary["orders_blocked"].append(
                                {"ticker": cand.ticker, "reason": "duplicate_client_order_id"}
                            )
                            continue
                        cid = f"{cid}-{uuid.uuid4().hex[:6]}"

                    reconciler.record_order(
                        client_order_id=cid,
                        ticker=cand.ticker,
                        player_id=cand.player_id,
                        stat_key=cand.stat_key,
                        threshold=cand.threshold,
                        side=cand.side,
                        execution_mode=cand.execution_mode,
                        limit_price=cand.order_price,
                        effective_cost=cand.effective_cost,
                        requested_count=decision.adjusted_count,
                        model_prob=cand.model_prob,
                        expected_ev=cand.ev_edge,
                        prediction_id=cand.prediction_id,
                        status="pending",
                        env=kalshi_client.env,
                        model_version=model_version,
                        best_bid_at_entry=cand.yes_bid,
                        best_ask_at_entry=cand.yes_ask,
                        market_mid_at_entry=cand.market_mid,
                    )
                    try:
                        resp = await kalshi_client.create_order(
                            ticker=cand.ticker,
                            side=cand.side,
                            count=decision.adjusted_count,
                            price=cand.order_price,
                            time_in_force=cand.time_in_force,
                            post_only=cand.post_only,
                            client_order_id=cid,
                        )
                        if resp.get("idempotent_already_submitted"):
                            koid = None
                            try:
                                matching_orders = await kalshi_client.get_orders(
                                    status="resting", ticker=cand.ticker
                                )
                                for mo in matching_orders:
                                    if str(mo.get("client_order_id") or "") == cid:
                                        koid = mo.get("order_id") or mo.get("id")
                                        break
                            except Exception:
                                pass
                            reconciler.update_order_submission(
                                cid,
                                kalshi_order_id=str(koid) if koid else None,
                                status="submitted",
                                rejection_reason="idempotent_409_already_submitted",
                            )
                            active_tickers.add(cand.ticker)
                            notional = decision.adjusted_count * cand.effective_cost
                            by_ticker[cand.ticker] = by_ticker.get(cand.ticker, 0.0) + notional
                            total_exp += notional
                            if remaining_cash_usd is not None:
                                remaining_cash_usd = max(0.0, remaining_cash_usd - notional)
                            summary["orders_blocked"].append(
                                {"ticker": cand.ticker, "reason": "idempotent_409_duplicate_conflict"}
                            )
                            continue

                        koid = (resp.get("order") or {}).get("order_id") or resp.get("order_id")
                        reconciler.update_order_submission(
                            cid, kalshi_order_id=koid, status="submitted"
                        )
                        active_tickers.add(cand.ticker)
                        notional = decision.adjusted_count * cand.effective_cost
                        by_ticker[cand.ticker] = by_ticker.get(cand.ticker, 0.0) + notional
                        total_exp += notional
                        if remaining_cash_usd is not None:
                            remaining_cash_usd = max(0.0, remaining_cash_usd - notional)
                        summary["orders_submitted"].append(
                            {
                                "client_order_id": cid,
                                "kalshi_order_id": koid,
                                "ticker": cand.ticker,
                                "count": decision.adjusted_count,
                                "dry_run": False,
                            }
                        )
                    except KalshiAmbiguousWriteError as exc:
                        reconciler.update_order_submission(
                            cid, status="submitted_unknown", rejection_reason=str(exc)
                        )
                        active_tickers.add(cand.ticker)
                        notional = decision.adjusted_count * cand.effective_cost
                        by_ticker[cand.ticker] = by_ticker.get(cand.ticker, 0.0) + notional
                        total_exp += notional
                        if remaining_cash_usd is not None:
                            remaining_cash_usd = max(0.0, remaining_cash_usd - notional)
                        summary["orders_ambiguous"].append(
                            {
                                "client_order_id": cid,
                                "ticker": cand.ticker,
                                "count": decision.adjusted_count,
                                "reason": str(exc),
                            }
                        )
                        summary["orders_blocked"].append(
                            {"ticker": cand.ticker, "reason": f"ambiguous_write:{exc}"}
                        )
                    except KalshiAPIError as exc:
                        reconciler.update_order_submission(
                            cid, status="rejected", rejection_reason=str(exc)
                        )
                        summary["orders_blocked"].append({"ticker": cand.ticker, "reason": str(exc)})

        summary["fills_sync"] = await reconciler.sync_fills(kalshi_client)
        summary["closing_lines_sync"] = await reconciler.capture_closing_lines(kalshi_client)
        summary["shadow_settlements_sync"] = await reconciler.sync_shadow_settlements(kalshi_client)
        summary["settlements_sync"] = await reconciler.sync_settlements(kalshi_client)
        return summary
    finally:
        if owns_client:
            await client.aclose()


async def preflight_sandbox_connectivity(kalshi_client: KalshiClient) -> Dict[str, Any]:
    """Verifies signed balance access and public market/orderbook fetch without writing orders."""
    balance = await kalshi_client.get_balance()
    markets_resp = await kalshi_client.get_markets(status="open", limit=5)
    markets = list(markets_resp.get("markets", []))
    sample_ticker = markets[0].get("ticker") if markets else None
    sample_book = await kalshi_client.get_orderbook(sample_ticker) if sample_ticker else None
    return {
        "env": kalshi_client.env,
        "key_algorithm": kalshi_client.key_algorithm,
        "balance": balance,
        "open_markets_sampled": len(markets),
        "sample_ticker": sample_ticker,
        "orderbook_loaded": bool(sample_book),
    }


def _install_shutdown_handlers(
    loop: asyncio.AbstractEventLoop,
    stop_event: asyncio.Event,
) -> list[tuple[signal.Signals, Any]]:
    """Installs non-blocking SIGTERM/SIGINT handlers that trigger graceful runner shutdown."""
    registered: list[tuple[signal.Signals, Any]] = []

    def _request_stop(signum: int) -> None:
        if not stop_event.is_set():
            logger.warning(f"Received shutdown signal ({signum}); finishing cycle cleanly...")
            stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_stop, sig.value)
            registered.append((sig, "loop"))
        except (NotImplementedError, RuntimeError, ValueError):
            prev = signal.getsignal(sig)
            signal.signal(sig, lambda s, _f: _request_stop(s))
            registered.append((sig, prev))
    return registered


def _cleanup_shutdown_handlers(
    loop: asyncio.AbstractEventLoop,
    registered: list[tuple[signal.Signals, Any]],
) -> None:
    for sig, mode in registered:
        try:
            if mode == "loop":
                loop.remove_signal_handler(sig)
            else:
                signal.signal(sig, mode)
        except Exception:
            pass


async def async_main(
    args: argparse.Namespace,
    *,
    kalshi_client: Optional[KalshiClient] = None,
    discovery: Optional[KalshiNBADiscovery] = None,
    inference_http_client: Optional[httpx.AsyncClient] = None,
    drift_monitor: Optional[DriftMonitor] = None,
    auto_report_path: Optional[str] = "docs/sandbox_performance.md",
    auto_json_report_path: Optional[str] = "benchmarks/sandbox_performance.json",
    shutdown_event: Optional[asyncio.Event] = None,
) -> Optional[Dict[str, Any]]:
    dry_run = not args.no_dry_run
    default_demo_key = os.path.expanduser("~/.kalshi/demo.pem")
    key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")
    if not key_path and not os.getenv("KALSHI_PRIVATE_KEY_PEM") and args.env == "demo":
        if os.path.exists(default_demo_key):
            key_path = default_demo_key

    monitor = drift_monitor or DriftMonitor()
    pricer = LadderPricer(min_edge_bps=args.min_edge_bps)
    reconciler = SettlementReconciler(
        drift_monitor=monitor,
        auto_report_path=auto_report_path,
        auto_json_report_path=auto_json_report_path,
    )

    series_list = [s.strip().upper() for s in str(args.series).split(",") if s.strip()]
    disc_engine = None
    if not getattr(args, "skip_discovery", False):
        disc_engine = discovery or KalshiNBADiscovery()

    owns_kc = kalshi_client is None
    kc = kalshi_client or KalshiClient(
        env=args.env,
        live_armed=args.live_armed,
        private_key_path=key_path,
    )
    stop_event = shutdown_event or asyncio.Event()
    loop = asyncio.get_running_loop()
    signal_regs = _install_shutdown_handlers(loop, stop_event)
    last_res: Optional[Dict[str, Any]] = None
    try:
        preflight = await preflight_sandbox_connectivity(kc)
        logger.info(f"Kalshi preflight connectivity verified: {preflight}")
        min_tip_sec = int(getattr(args, "min_seconds_to_tipoff", 300))
        max_stale_days = getattr(args, "max_data_staleness_days", None)
        if max_stale_days is None and args.env == "prod":
            max_stale_days = 7.0
        maker_cancel_ev = float(getattr(args, "maker_cancel_ev_threshold", 0.0))

        while not stop_event.is_set():
            predict_reqs: Optional[List[Dict[str, Any]]] = None
            rungs_map: Optional[Dict[tuple, List[Dict[str, Any]]]] = None
            disc_telemetry: Optional[Dict[str, Any]] = None
            if disc_engine is not None:
                slate = await disc_engine.discover_slate(
                    kc,
                    series_tickers=series_list,
                    max_ladders=args.max_ladders,
                    min_seconds_to_tipoff=min_tip_sec,
                    max_data_staleness_days=max_stale_days,
                )
                predict_reqs = slate["predict_requests"]
                rungs_map = slate["market_rungs_by_player_stat"]
                disc_telemetry = slate["discovery_telemetry"]

            res = await run_cycle(
                kalshi_client=kc,
                pricer=pricer,
                guardrails=None,
                reconciler=reconciler,
                inference_url=args.inference_url,
                predict_requests=predict_reqs,
                market_rungs_by_player_stat=rungs_map,
                bankroll_usd=args.bankroll_usd,
                dry_run=dry_run,
                inference_http_client=inference_http_client,
                discovery_telemetry=disc_telemetry,
                min_seconds_to_tipoff=min_tip_sec,
                maker_cancel_ev_threshold=maker_cancel_ev,
            )
            last_res = res
            logger.info(f"OMS cycle completed: {res}")
            if args.once or stop_event.is_set():
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=float(args.poll_interval))
            except asyncio.TimeoutError:
                continue
    finally:
        if stop_event.is_set() and not dry_run:
            try:
                cancelled_ids = await kc.cancel_all_open_orders()
                if last_res is not None:
                    last_res["cancelled_on_shutdown"] = list(cancelled_ids)
                for oid in cancelled_ids:
                    reconciler.mark_order_cancelled_by_kalshi_id(oid, reason="graceful_shutdown")
                logger.warning(f"Graceful shutdown cancelled {len(cancelled_ids)} resting open orders.")
            except Exception as exc:
                logger.error(f"Graceful shutdown cancel-all failed: {exc}")
        _cleanup_shutdown_handlers(loop, signal_regs)
        if owns_kc:
            await kc.aclose()
    return last_res


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sandbox-first Kalshi OMS Runner")
    parser.add_argument("--env", choices=["demo", "prod"], default="demo")
    parser.add_argument("--live-armed", action="store_true", default=False)
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", default=True)
    parser.add_argument("--no-dry-run", action="store_true", default=False)
    parser.add_argument("--once", action="store_true", default=False)
    parser.add_argument("--inference-url", default="http://localhost:8000")
    parser.add_argument("--min-edge-bps", type=float, default=300.0)
    parser.add_argument("--bankroll-usd", type=float, default=None)
    parser.add_argument(
        "--series",
        default=",".join(KALSHI_NBA_SERIES_TO_STAT.keys()),
        help="Comma-separated Kalshi NBA series tickers to discover",
    )
    parser.add_argument("--max-ladders", type=int, default=25)
    parser.add_argument("--skip-discovery", action="store_true", default=False)
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--min-seconds-to-tipoff", type=int, default=300)
    parser.add_argument("--max-data-staleness-days", type=float, default=None)
    parser.add_argument("--maker-cancel-ev-threshold", type=float, default=0.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    asyncio.run(async_main(parse_args()))
