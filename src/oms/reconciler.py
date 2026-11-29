"""SQLAlchemy OMS order/fill ledger and closed-loop settlement reconciliation into DriftMonitor."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import sqlalchemy

from src.drift_monitor import DriftMonitor, enable_sqlite_wal
from src.oms.kalshi_client import KalshiClient

logger = logging.getLogger("SettlementReconciler")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_utc(raw: Optional[str]) -> Optional[datetime]:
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


def compute_clv_bps(
    side: str, effective_entry_price: float, closing_mid_price: float
) -> float:
    """Computes side-adjusted Closing Line Value in basis points against YES-side prices."""
    entry = float(effective_entry_price)
    close = float(closing_mid_price)
    if str(side).strip().lower() == "bid":
        return float((close - entry) * 10000.0)
    return float((entry - close) * 10000.0)


class SettlementReconciler:
    """Persists OMS orders/fills and reconciles settled outcomes directly into DriftMonitor."""

    _MIGRATION_COLUMNS: tuple[tuple[str, sqlalchemy.Column, str], ...] = (
        ("env", sqlalchemy.Column("env", sqlalchemy.String(16), nullable=True), "VARCHAR(16)"),
        ("model_version", sqlalchemy.Column("model_version", sqlalchemy.String(64), nullable=True), "VARCHAR(64)"),
        ("best_bid_at_entry", sqlalchemy.Column("best_bid_at_entry", sqlalchemy.Float, nullable=True), "FLOAT"),
        ("best_ask_at_entry", sqlalchemy.Column("best_ask_at_entry", sqlalchemy.Float, nullable=True), "FLOAT"),
        ("market_mid_at_entry", sqlalchemy.Column("market_mid_at_entry", sqlalchemy.Float, nullable=True), "FLOAT"),
        ("closing_mid_price", sqlalchemy.Column("closing_mid_price", sqlalchemy.Float, nullable=True), "FLOAT"),
        ("clv_bps", sqlalchemy.Column("clv_bps", sqlalchemy.Float, nullable=True), "FLOAT"),
        ("rejection_reason", sqlalchemy.Column("rejection_reason", sqlalchemy.Text, nullable=True), "TEXT"),
    )

    def __init__(
        self,
        drift_monitor: DriftMonitor,
        *,
        auto_report_path: Optional[str] = None,
        auto_json_report_path: Optional[str] = None,
    ):
        self.drift_monitor = drift_monitor
        self.engine = drift_monitor.engine
        enable_sqlite_wal(self.engine)
        self.metadata = drift_monitor.metadata
        self.auto_report_path = auto_report_path
        self.auto_json_report_path = auto_json_report_path

        if "oms_orders" not in self.metadata.tables:
            self.orders_table = sqlalchemy.Table(
                "oms_orders",
                self.metadata,
                sqlalchemy.Column("client_order_id", sqlalchemy.String(64), primary_key=True),
                sqlalchemy.Column("kalshi_order_id", sqlalchemy.String(64), nullable=True, index=True),
                sqlalchemy.Column(
                    "prediction_id",
                    sqlalchemy.String(64),
                    sqlalchemy.ForeignKey("prediction_telemetry.prediction_id"),
                    nullable=True,
                    index=True,
                ),
                sqlalchemy.Column("ticker", sqlalchemy.String(128), nullable=False, index=True),
                sqlalchemy.Column("player_id", sqlalchemy.String(64), nullable=False),
                sqlalchemy.Column("stat_key", sqlalchemy.String(32), nullable=False),
                sqlalchemy.Column("threshold", sqlalchemy.Integer, nullable=False),
                sqlalchemy.Column("side", sqlalchemy.String(16), nullable=False),
                sqlalchemy.Column("execution_mode", sqlalchemy.String(16), nullable=False),
                sqlalchemy.Column("limit_price", sqlalchemy.Float, nullable=False),
                sqlalchemy.Column("effective_cost", sqlalchemy.Float, nullable=False),
                sqlalchemy.Column("requested_count", sqlalchemy.Integer, nullable=False),
                sqlalchemy.Column("filled_count", sqlalchemy.Integer, nullable=False, default=0),
                sqlalchemy.Column("avg_fill_price", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("fees_paid", sqlalchemy.Float, nullable=False, default=0.0),
                sqlalchemy.Column("slippage", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("model_prob", sqlalchemy.Float, nullable=False),
                sqlalchemy.Column("expected_ev", sqlalchemy.Float, nullable=False),
                sqlalchemy.Column("status", sqlalchemy.String(32), nullable=False, index=True),
                sqlalchemy.Column("created_at", sqlalchemy.String(64), nullable=False),
                sqlalchemy.Column("settled_at", sqlalchemy.String(64), nullable=True),
                sqlalchemy.Column("realized_pnl", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("env", sqlalchemy.String(16), nullable=True),
                sqlalchemy.Column("model_version", sqlalchemy.String(64), nullable=True),
                sqlalchemy.Column("best_bid_at_entry", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("best_ask_at_entry", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("market_mid_at_entry", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("closing_mid_price", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("clv_bps", sqlalchemy.Float, nullable=True),
                sqlalchemy.Column("rejection_reason", sqlalchemy.Text, nullable=True),
            )
        else:
            self.orders_table = self.metadata.tables["oms_orders"]
            for col_name, col_obj, _ in self._MIGRATION_COLUMNS:
                if col_name not in self.orders_table.c:
                    self.orders_table.append_column(col_obj.copy())

        if "oms_fills" not in self.metadata.tables:
            self.fills_table = sqlalchemy.Table(
                "oms_fills",
                self.metadata,
                sqlalchemy.Column("fill_id", sqlalchemy.String(64), primary_key=True),
                sqlalchemy.Column("client_order_id", sqlalchemy.String(64), nullable=True, index=True),
                sqlalchemy.Column("kalshi_order_id", sqlalchemy.String(64), nullable=True, index=True),
                sqlalchemy.Column("ticker", sqlalchemy.String(128), nullable=False, index=True),
                sqlalchemy.Column("side", sqlalchemy.String(16), nullable=False),
                sqlalchemy.Column("fill_count", sqlalchemy.Integer, nullable=False),
                sqlalchemy.Column("fill_price", sqlalchemy.Float, nullable=False),
                sqlalchemy.Column("fee_paid", sqlalchemy.Float, nullable=False, default=0.0),
                sqlalchemy.Column("slippage", sqlalchemy.Float, nullable=False, default=0.0),
                sqlalchemy.Column("filled_at", sqlalchemy.String(64), nullable=False),
            )
        else:
            self.fills_table = self.metadata.tables["oms_fills"]

        self.metadata.create_all(self.engine)
        self._ensure_orders_columns()

    def _ensure_orders_columns(self) -> None:
        """Backward-compatible ALTER TABLE migration for existing SQLite/SQL oms_orders tables."""
        insp = sqlalchemy.inspect(self.engine)
        existing = {col["name"] for col in insp.get_columns("oms_orders")}
        missing = [
            (col_name, sql_type)
            for col_name, _, sql_type in self._MIGRATION_COLUMNS
            if col_name not in existing
        ]
        if not missing:
            return
        with self.engine.begin() as conn:
            for col_name, sql_type in missing:
                conn.execute(
                    sqlalchemy.text(f"ALTER TABLE oms_orders ADD COLUMN {col_name} {sql_type}")
                )

    def record_order(
        self,
        *,
        client_order_id: str,
        ticker: str,
        player_id: str,
        stat_key: str,
        threshold: int,
        side: str,
        execution_mode: str,
        limit_price: float,
        effective_cost: float,
        requested_count: int,
        model_prob: float,
        expected_ev: float,
        prediction_id: Optional[str] = None,
        kalshi_order_id: Optional[str] = None,
        status: str = "submitted",
        created_at: Optional[str] = None,
        env: str = "demo",
        model_version: Optional[str] = None,
        best_bid_at_entry: Optional[float] = None,
        best_ask_at_entry: Optional[float] = None,
        market_mid_at_entry: Optional[float] = None,
        closing_mid_price: Optional[float] = None,
        clv_bps: Optional[float] = None,
        rejection_reason: Optional[str] = None,
    ) -> str:
        computed_clv = clv_bps
        if computed_clv is None and closing_mid_price is not None:
            computed_clv = compute_clv_bps(side, limit_price, closing_mid_price)

        row = {
            "client_order_id": str(client_order_id),
            "kalshi_order_id": str(kalshi_order_id) if kalshi_order_id else None,
            "prediction_id": str(prediction_id) if prediction_id else None,
            "ticker": str(ticker),
            "player_id": str(player_id),
            "stat_key": str(stat_key),
            "threshold": int(threshold),
            "side": str(side),
            "execution_mode": str(execution_mode),
            "limit_price": float(limit_price),
            "effective_cost": float(effective_cost),
            "requested_count": int(requested_count),
            "filled_count": 0,
            "avg_fill_price": None,
            "fees_paid": 0.0,
            "slippage": None,
            "model_prob": float(model_prob),
            "expected_ev": float(expected_ev),
            "status": str(status),
            "created_at": created_at or _utc_now_iso(),
            "settled_at": None,
            "realized_pnl": None,
            "env": str(env or "demo"),
            "model_version": str(model_version) if model_version else None,
            "best_bid_at_entry": float(best_bid_at_entry) if best_bid_at_entry is not None else None,
            "best_ask_at_entry": float(best_ask_at_entry) if best_ask_at_entry is not None else None,
            "market_mid_at_entry": float(market_mid_at_entry) if market_mid_at_entry is not None else None,
            "closing_mid_price": float(closing_mid_price) if closing_mid_price is not None else None,
            "clv_bps": float(computed_clv) if computed_clv is not None else None,
            "rejection_reason": str(rejection_reason) if rejection_reason else None,
        }
        with self.engine.begin() as conn:
            conn.execute(self.orders_table.insert(), row)
        return str(client_order_id)

    def update_order_submission(
        self,
        client_order_id: str,
        *,
        kalshi_order_id: Optional[str] = None,
        status: str = "submitted",
        rejection_reason: Optional[str] = None,
    ) -> None:
        vals: Dict[str, Any] = {"status": str(status)}
        if kalshi_order_id is not None:
            vals["kalshi_order_id"] = str(kalshi_order_id)
        if rejection_reason is not None:
            vals["rejection_reason"] = str(rejection_reason)
        with self.engine.begin() as conn:
            conn.execute(
                self.orders_table.update()
                .where(self.orders_table.c.client_order_id == client_order_id)
                .values(**vals)
            )

    def get_order(self, client_order_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.connect() as conn:
            row = conn.execute(
                sqlalchemy.select(self.orders_table).where(
                    self.orders_table.c.client_order_id == client_order_id
                )
            ).mappings().first()
        return dict(row) if row else None

    def mark_order_cancelled_by_kalshi_id(
        self, kalshi_order_id: str, reason: str = "graceful_shutdown"
    ) -> int:
        """Marks matching unresolved local orders cancelled by exchange order_id."""
        if not kalshi_order_id:
            return 0
        with self.engine.begin() as conn:
            res = conn.execute(
                self.orders_table.update()
                .where(
                    sqlalchemy.and_(
                        self.orders_table.c.kalshi_order_id == str(kalshi_order_id),
                        self.orders_table.c.status.in_(["pending", "submitted", "submitted_unknown", "partially_filled"]),
                    )
                )
                .values(status="cancelled", rejection_reason=str(reason))
            )
        return int(res.rowcount or 0)

    _OPEN_STATUSES: tuple[str, ...] = (
        "pending",
        "submitted",
        "submitted_unknown",
        "partially_filled",
        "filled",
    )

    @staticmethod
    def _extract_order_notional(order: Dict[str, Any]) -> Tuple[int, float]:
        """Extracts remaining contract count and per-contract cost in [0, 1] from a Kalshi order dict."""
        rem = order.get("remaining_count")
        if rem is None:
            rem = order.get("count") or 0
        cnt = max(0, int(float(rem)))

        side = str(order.get("side") or "yes").strip().lower()
        if side in ("yes", "bid"):
            raw_px = order.get("yes_price_dollars") or order.get("price")
            if raw_px is None and order.get("yes_price") is not None:
                raw_px = float(order["yes_price"]) / 100.0
            cost = float(raw_px) if raw_px is not None else 0.50
        else:
            raw_px = order.get("no_price_dollars")
            if raw_px is None and order.get("no_price") is not None:
                raw_px = float(order["no_price"]) / 100.0
            if raw_px is None:
                yp = order.get("yes_price_dollars") or (
                    float(order["yes_price"]) / 100.0 if order.get("yes_price") is not None else None
                )
                raw_px = (1.0 - float(yp)) if yp is not None else (order.get("price") or 0.50)
            cost = float(raw_px)
        if cost > 1.0:
            cost /= 100.0
        return cnt, max(0.0, min(1.0, cost))

    @staticmethod
    def _extract_position_notional(pos: Dict[str, Any]) -> Tuple[int, float]:
        """Extracts absolute position contract count and total USD notional from Kalshi position dict."""
        raw_cnt = pos.get("position")
        if raw_cnt is None:
            raw_cnt = pos.get("contracts") or 0
        abs_cnt = abs(int(float(raw_cnt)))
        if abs_cnt <= 0:
            return 0, 0.0
        for key in ("market_exposure_dollars", "position_cost_dollars", "total_cost_dollars"):
            if pos.get(key) is not None and pos.get(key) != "":
                return abs_cnt, max(0.0, abs(float(pos[key])))
        for key in ("market_exposure", "position_cost", "total_traded"):
            if pos.get(key) is not None and pos.get(key) != "":
                return abs_cnt, max(0.0, abs(float(pos[key])) / 100.0)
        return abs_cnt, abs_cnt * 0.50

    def get_exposure_snapshot(self) -> Dict[str, Any]:
        """Aggregates open market/total notional exposure and settled daily realized PnL."""
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.engine.connect() as conn:
            rows = conn.execute(sqlalchemy.select(self.orders_table)).mappings().all()

        by_ticker: Dict[str, float] = {}
        filled_by_ticker: Dict[str, int] = {}
        active_tickers: set[str] = set()
        total_exposure = 0.0
        realized_daily_pnl = 0.0

        for r in rows:
            status = r["status"]
            ticker = str(r["ticker"])
            if status in self._OPEN_STATUSES:
                active_tickers.add(ticker)
                if status == "filled":
                    cnt = int(r["filled_count"] or r["requested_count"] or 0)
                    filled_by_ticker[ticker] = filled_by_ticker.get(ticker, 0) + cnt
                else:
                    cnt = max(int(r["filled_count"] or 0), int(r["requested_count"] or 0))
                    if status == "partially_filled":
                        filled_by_ticker[ticker] = filled_by_ticker.get(ticker, 0) + int(r["filled_count"] or 0)
                notional = cnt * float(r["effective_cost"])
                by_ticker[ticker] = by_ticker.get(ticker, 0.0) + notional
                total_exposure += notional
            elif status == "settled" and r["realized_pnl"] is not None:
                settled_ts = str(r["settled_at"] or "")
                if settled_ts.startswith(today_prefix):
                    realized_daily_pnl += float(r["realized_pnl"])

        return {
            "by_ticker": by_ticker,
            "filled_by_ticker": filled_by_ticker,
            "active_tickers": sorted(active_tickers),
            "total_exposure_usd": float(total_exposure),
            "realized_daily_pnl_usd": float(realized_daily_pnl),
        }

    async def reconcile_open_orders(
        self,
        kalshi_client: KalshiClient,
        *,
        resting_orders: Optional[List[Dict[str, Any]]] = None,
        positions: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Reconciles pending/ambiguous local orders with live Kalshi resting orders & positions."""
        if resting_orders is None:
            resting_orders = await kalshi_client.get_orders(status="resting")
        if positions is None:
            positions = await kalshi_client.get_positions()

        resting_by_cid: Dict[str, Dict[str, Any]] = {}
        resting_by_koid: Dict[str, Dict[str, Any]] = {}
        for ro in resting_orders:
            if ro.get("client_order_id"):
                resting_by_cid[str(ro["client_order_id"])] = ro
            if ro.get("order_id") or ro.get("id"):
                resting_by_koid[str(ro.get("order_id") or ro.get("id"))] = ro

        promoted = 0
        resolved_absent = 0
        with self.engine.connect() as conn:
            unresolved = conn.execute(
                sqlalchemy.select(self.orders_table).where(
                    self.orders_table.c.status.in_(["pending", "submitted_unknown", "submitted"])
                )
            ).mappings().all()

        # Check ambiguous or pending local orders cleanly
        tickers_to_verify: set[str] = set()
        for r in unresolved:
            cid = str(r["client_order_id"])
            koid = str(r["kalshi_order_id"]) if r["kalshi_order_id"] else None
            match = resting_by_cid.get(cid) or (resting_by_koid.get(koid) if koid else None)
            if match is not None:
                if r["status"] in ("pending", "submitted_unknown"):
                    matched_koid = match.get("order_id") or match.get("id") or koid
                    self.update_order_submission(
                        cid,
                        kalshi_order_id=str(matched_koid) if matched_koid else None,
                        status="submitted",
                    )
                    promoted += 1
            elif r["status"] in ("pending", "submitted_unknown") or (
                r["status"] == "submitted" and str(r["execution_mode"]) == "taker"
            ):
                tickers_to_verify.add(str(r["ticker"]))

        ticker_orders_cache: Dict[str, List[Dict[str, Any]]] = {}
        for ticker in tickers_to_verify:
            try:
                ticker_orders_cache[ticker] = await kalshi_client.get_orders(status=None, ticker=ticker)
            except Exception as exc:
                logger.warning(f"Failed verifying ambiguous orders for {ticker}: {exc}")

        with self.engine.begin() as conn:
            for r in unresolved:
                cid = str(r["client_order_id"])
                koid = str(r["kalshi_order_id"]) if r["kalshi_order_id"] else None
                ticker = str(r["ticker"])
                if cid in resting_by_cid or (koid and koid in resting_by_koid):
                    continue
                if ticker not in ticker_orders_cache:
                    continue
                exchange_list = ticker_orders_cache[ticker]
                matched = next(
                    (
                        o
                        for o in exchange_list
                        if (o.get("client_order_id") and str(o["client_order_id"]) == cid)
                        or (koid and str(o.get("order_id") or o.get("id") or "") == koid)
                    ),
                    None,
                )
                if matched is not None:
                    ex_status = str(matched.get("status") or "").lower()
                    ex_koid = matched.get("order_id") or matched.get("id") or koid
                    if ex_status == "resting":
                        conn.execute(
                            self.orders_table.update()
                            .where(self.orders_table.c.client_order_id == cid)
                            .values(status="submitted", kalshi_order_id=str(ex_koid) if ex_koid else koid)
                        )
                        promoted += 1
                    elif ex_status in ("canceled", "cancelled", "expired") and int(r["filled_count"] or 0) == 0:
                        conn.execute(
                            self.orders_table.update()
                            .where(self.orders_table.c.client_order_id == cid)
                            .values(status="cancelled", kalshi_order_id=str(ex_koid) if ex_koid else koid)
                        )
                        resolved_absent += 1
                elif r["status"] in ("pending", "submitted_unknown") and int(r["filled_count"] or 0) == 0:
                    conn.execute(
                        self.orders_table.update()
                        .where(self.orders_table.c.client_order_id == cid)
                        .values(status="rejected", rejection_reason="ambiguous_write_absent_from_exchange")
                    )
                    resolved_absent += 1

        # Build unified local + exchange exposure snapshot so restarts respect Kalshi state
        local_snap = self.get_exposure_snapshot()
        by_ticker = dict(local_snap["by_ticker"])
        filled_by_ticker = dict(local_snap["filled_by_ticker"])
        total_exposure = float(local_snap["total_exposure_usd"])
        active_tickers: set[str] = set(local_snap["active_tickers"])

        with self.engine.connect() as conn:
            open_rows = conn.execute(
                sqlalchemy.select(
                    self.orders_table.c.client_order_id,
                    self.orders_table.c.kalshi_order_id,
                ).where(self.orders_table.c.status.in_(list(self._OPEN_STATUSES)))
            ).fetchall()
        tracked_cids = {str(r[0]) for r in open_rows if r[0]}
        tracked_koids = {str(r[1]) for r in open_rows if r[1]}

        exchange_untracked_notional = 0.0
        for ro in resting_orders:
            ticker = str(ro.get("ticker") or "")
            if not ticker:
                continue
            active_tickers.add(ticker)
            cid = str(ro.get("client_order_id") or "")
            koid = str(ro.get("order_id") or ro.get("id") or "")
            if (cid and cid in tracked_cids) or (koid and koid in tracked_koids):
                continue
            cnt, cost = self._extract_order_notional(ro)
            notional = cnt * cost
            if notional > 0.0:
                by_ticker[ticker] = by_ticker.get(ticker, 0.0) + notional
                total_exposure += notional
                exchange_untracked_notional += notional

        for pos in positions:
            ticker = str(pos.get("ticker") or "")
            if not ticker:
                continue
            abs_cnt, pos_notional = self._extract_position_notional(pos)
            if abs_cnt <= 0:
                continue
            active_tickers.add(ticker)
            tracked_filled = filled_by_ticker.get(ticker, 0)
            if abs_cnt > tracked_filled:
                ratio = (abs_cnt - tracked_filled) / float(abs_cnt)
                extra_notional = pos_notional * ratio
                by_ticker[ticker] = by_ticker.get(ticker, 0.0) + extra_notional
                total_exposure += extra_notional
                exchange_untracked_notional += extra_notional

        return {
            "resting_orders": resting_orders,
            "positions": positions,
            "active_tickers": active_tickers,
            "by_ticker": by_ticker,
            "total_exposure_usd": float(total_exposure),
            "realized_daily_pnl_usd": float(local_snap["realized_daily_pnl_usd"]),
            "promoted_orders": promoted,
            "resolved_absent_orders": resolved_absent,
            "exchange_untracked_exposure_usd": float(exchange_untracked_notional),
        }

    async def sync_fills(
        self, kalshi_client: KalshiClient, min_ts: Optional[int] = None
    ) -> Dict[str, Any]:
        """Ingests /portfolio/fills, updates order fill stats and slippage deterministically."""
        fills = await kalshi_client.get_fills(min_ts=min_ts)
        inserted = 0
        updated_orders = 0

        with self.engine.begin() as conn:
            existing_fill_ids = {
                r[0] for r in conn.execute(sqlalchemy.select(self.fills_table.c.fill_id)).fetchall()
            }

            touched_cids = set()
            for f in fills:
                fid = str(f.get("fill_id") or f.get("trade_id") or f.get("id") or uuid.uuid4().hex)
                if fid in existing_fill_ids:
                    continue

                koid = f.get("order_id")
                cid = f.get("client_order_id")
                order_row = None
                if cid:
                    order_row = conn.execute(
                        sqlalchemy.select(self.orders_table).where(
                            self.orders_table.c.client_order_id == str(cid)
                        )
                    ).mappings().first()
                if order_row is None and koid:
                    order_row = conn.execute(
                        sqlalchemy.select(self.orders_table).where(
                            self.orders_table.c.kalshi_order_id == str(koid)
                        )
                    ).mappings().first()

                resolved_cid = str(order_row["client_order_id"]) if order_row else (str(cid) if cid else None)
                resolved_koid = str(koid) if koid else (str(order_row["kalshi_order_id"]) if order_row else None)

                raw_price = f.get("yes_price_dollars") or f.get("price") or (
                    float(f["yes_price"]) / 100.0 if f.get("yes_price") is not None else 0.0
                )
                fill_price = float(raw_price)
                fill_count = int(float(f.get("count") or f.get("fill_count") or 0))
                fee_paid = float(f.get("fee_paid") or f.get("fee_dollars") or 0.0)
                limit_p = float(order_row["limit_price"]) if order_row else fill_price
                slip = float(fill_price - limit_p)

                conn.execute(
                    self.fills_table.insert(),
                    {
                        "fill_id": fid,
                        "client_order_id": resolved_cid,
                        "kalshi_order_id": resolved_koid,
                        "ticker": str(f.get("ticker") or (order_row["ticker"] if order_row else "")),
                        "side": str(f.get("side") or (order_row["side"] if order_row else "bid")),
                        "fill_count": fill_count,
                        "fill_price": fill_price,
                        "fee_paid": fee_paid,
                        "slippage": slip,
                        "filled_at": str(f.get("created_time") or _utc_now_iso()),
                    },
                )
                existing_fill_ids.add(fid)
                inserted += 1
                if resolved_cid:
                    touched_cids.add(resolved_cid)

            for cid in touched_cids:
                order_row = conn.execute(
                    sqlalchemy.select(self.orders_table).where(
                        self.orders_table.c.client_order_id == cid
                    )
                ).mappings().first()
                if not order_row:
                    continue

                order_fills = conn.execute(
                    sqlalchemy.select(self.fills_table).where(
                        self.fills_table.c.client_order_id == cid
                    )
                ).mappings().all()

                total_cnt = sum(int(x["fill_count"]) for x in order_fills)
                if total_cnt <= 0:
                    continue
                weighted_px = sum(int(x["fill_count"]) * float(x["fill_price"]) for x in order_fills) / total_cnt
                total_fees = sum(float(x["fee_paid"]) for x in order_fills)
                slippage = float(weighted_px - float(order_row["limit_price"]))
                new_status = (
                    "settled"
                    if order_row["status"] == "settled"
                    else ("filled" if total_cnt >= int(order_row["requested_count"]) else "partially_filled")
                )

                update_vals: Dict[str, Any] = {
                    "filled_count": total_cnt,
                    "avg_fill_price": weighted_px,
                    "fees_paid": total_fees,
                    "slippage": slippage,
                    "status": new_status,
                }
                if order_row["closing_mid_price"] is not None:
                    update_vals["clv_bps"] = compute_clv_bps(
                        order_row["side"],
                        weighted_px,
                        float(order_row["closing_mid_price"]),
                    )

                conn.execute(
                    self.orders_table.update()
                    .where(self.orders_table.c.client_order_id == cid)
                    .values(**update_vals)
                )
                updated_orders += 1

        return {"fills_inserted": inserted, "orders_updated": updated_orders}

    async def capture_closing_lines(
        self,
        kalshi_client: KalshiClient,
        *,
        close_window_minutes: float = 15.0,
    ) -> Dict[str, Any]:
        """Captures closing_mid_price & side-adjusted clv_bps via GET /markets/{ticker} once pre-close."""
        now_utc = datetime.now(timezone.utc)
        with self.engine.connect() as conn:
            pending_rows = conn.execute(
                sqlalchemy.select(self.orders_table).where(
                    sqlalchemy.and_(
                        self.orders_table.c.closing_mid_price.is_(None),
                        self.orders_table.c.status.in_(
                            ["pending", "submitted", "partially_filled", "filled", "dry_run"]
                        ),
                    )
                )
            ).mappings().all()

        if not pending_rows:
            return {"tickers_checked": 0, "orders_updated": 0}

        by_ticker: Dict[str, List[Dict[str, Any]]] = {}
        for row in pending_rows:
            by_ticker.setdefault(str(row["ticker"]), []).append(dict(row))

        updated_orders = 0
        for ticker, rows in by_ticker.items():
            try:
                mkt = await kalshi_client.get_market(ticker)
            except Exception as exc:
                logger.warning(f"Failed fetching market snapshot for {ticker}: {exc}")
                continue

            closing_mid = mkt.get("market_mid")
            if closing_mid is None:
                closing_mid = mkt.get("last_price")
            if closing_mid is None:
                continue

            status = str(mkt.get("status") or "").lower()
            result = mkt.get("result")
            close_dt = _parse_iso_utc(mkt.get("close_time"))
            within_close_window = (
                close_dt is None
                or now_utc >= (close_dt - timedelta(minutes=float(close_window_minutes)))
            )
            market_closed_or_resolved = status in ("closed", "determined", "settled", "finalized") or result in ("yes", "no")
            if not (market_closed_or_resolved or within_close_window):
                continue

            with self.engine.begin() as conn:
                for row in rows:
                    entry_px = (
                        float(row["avg_fill_price"])
                        if row["avg_fill_price"] is not None
                        else float(row["limit_price"])
                    )
                    clv = compute_clv_bps(str(row["side"]), entry_px, float(closing_mid))
                    conn.execute(
                        self.orders_table.update()
                        .where(
                            sqlalchemy.and_(
                                self.orders_table.c.client_order_id == row["client_order_id"],
                                self.orders_table.c.closing_mid_price.is_(None),
                            )
                        )
                        .values(closing_mid_price=float(closing_mid), clv_bps=float(clv))
                    )
                    updated_orders += 1

        return {"tickers_checked": len(by_ticker), "orders_updated": updated_orders}

    async def sync_shadow_settlements(self, kalshi_client: KalshiClient) -> Dict[str, Any]:
        """Evaluates dry_run orders against GET /markets/{ticker} result without mixing into live P&L."""
        now_iso = _utc_now_iso()
        with self.engine.connect() as conn:
            dry_rows = conn.execute(
                sqlalchemy.select(self.orders_table).where(
                    sqlalchemy.and_(
                        self.orders_table.c.status == "dry_run",
                        self.orders_table.c.realized_pnl.is_(None),
                    )
                )
            ).mappings().all()

        if not dry_rows:
            return {"dry_run_settled": 0}

        by_ticker: Dict[str, List[Dict[str, Any]]] = {}
        for r in dry_rows:
            by_ticker.setdefault(str(r["ticker"]), []).append(dict(r))

        shadow_settled = 0
        for ticker, rows in by_ticker.items():
            try:
                mkt = await kalshi_client.get_market(ticker)
            except Exception as exc:
                logger.warning(f"Shadow market lookup failed for {ticker}: {exc}")
                continue
            result = mkt.get("result")
            if result not in ("yes", "no"):
                continue
            yes_won = result == "yes"
            closing_mid = mkt.get("market_mid") if mkt.get("market_mid") is not None else mkt.get("last_price")

            with self.engine.begin() as conn:
                for row in rows:
                    cnt = int(row["requested_count"] or 0)
                    side = str(row["side"]).lower()
                    cost_per = float(row["effective_cost"])
                    payout_per = 1.0 if ((side == "bid" and yes_won) or (side == "ask" and not yes_won)) else 0.0
                    shadow_pnl = float((payout_per - cost_per) * cnt - float(row["fees_paid"] or 0.0))
                    upd: Dict[str, Any] = {
                        "settled_at": now_iso,
                        "realized_pnl": shadow_pnl,
                    }
                    if row["closing_mid_price"] is None and closing_mid is not None:
                        upd["closing_mid_price"] = float(closing_mid)
                        upd["clv_bps"] = compute_clv_bps(side, float(row["limit_price"]), float(closing_mid))
                    conn.execute(
                        self.orders_table.update()
                        .where(self.orders_table.c.client_order_id == row["client_order_id"])
                        .values(**upd)
                    )
                    shadow_settled += 1

        return {"dry_run_settled": shadow_settled}

    async def sync_settlements(
        self, kalshi_client: KalshiClient, min_ts: Optional[int] = None
    ) -> Dict[str, Any]:
        """Reconciles /portfolio/settlements into oms_orders PnL and DriftMonitor telemetry."""
        settlements = await kalshi_client.get_settlements(min_ts=min_ts)
        settled_orders = 0
        drift_updates = 0
        now_iso = _utc_now_iso()

        pending_drift: List[Dict[str, Any]] = []
        with self.engine.begin() as conn:
            for s in settlements:
                ticker = str(s.get("ticker", ""))
                if not ticker:
                    continue
                market_result = str(s.get("market_result") or s.get("result") or "").strip().lower()
                if market_result not in ("yes", "no"):
                    continue

                yes_won = market_result == "yes"
                orders = conn.execute(
                    sqlalchemy.select(self.orders_table).where(
                        sqlalchemy.and_(
                            self.orders_table.c.ticker == ticker,
                            self.orders_table.c.status.in_(
                                ["pending", "submitted", "submitted_unknown", "partially_filled", "filled"]
                            ),
                        )
                    )
                ).mappings().all()

                for o in orders:
                    filled = int(o["filled_count"] or 0)
                    avg_px = float(o["avg_fill_price"]) if o["avg_fill_price"] is not None else float(o["limit_price"])
                    fees = float(o["fees_paid"] or 0.0)
                    if filled > 0:
                        if str(o["side"]).lower() == "bid":
                            payout_per = 1.0 if yes_won else 0.0
                            cost_per = avg_px
                        else:
                            payout_per = 1.0 if (not yes_won) else 0.0
                            cost_per = 1.0 - avg_px
                        pnl = float((payout_per - cost_per) * filled - fees)
                    else:
                        pnl = 0.0

                    settled_ts = str(s.get("settled_time") or now_iso)
                    conn.execute(
                        self.orders_table.update()
                        .where(self.orders_table.c.client_order_id == o["client_order_id"])
                        .values(
                            status="settled",
                            settled_at=settled_ts,
                            realized_pnl=pnl,
                        )
                    )
                    settled_orders += 1

                    if o["prediction_id"]:
                        thresh = int(o["threshold"])
                        realized_val = s.get("settlement_value")
                        if realized_val is None:
                            realized_val = float(thresh) if yes_won else float(max(0, thresh - 1))
                        pending_drift.append(
                            {
                                "prediction_id": str(o["prediction_id"]),
                                "realized_value": float(realized_val),
                                "realized_hit": bool(yes_won),
                            }
                        )

        for item in pending_drift:
            ok = self.drift_monitor.record_settlement(
                prediction_id=item["prediction_id"],
                realized_value=item["realized_value"],
                realized_hit=item["realized_hit"],
            )
            if ok:
                drift_updates += 1

        report_written = None
        if self.auto_report_path:
            from src.oms.report import PerformanceReporter

            reporter = PerformanceReporter(self.drift_monitor, reconciler=self)
            reporter.write_report(
                env=kalshi_client.env,
                md_path=self.auto_report_path,
                json_path=self.auto_json_report_path,
            )
            report_written = self.auto_report_path

        return {
            "orders_settled": settled_orders,
            "drift_telemetry_settled": drift_updates,
            "report_written": report_written,
        }
