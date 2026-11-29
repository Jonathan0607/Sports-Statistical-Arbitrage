"""Sandbox-first Kalshi Order Management System (OMS) package."""

from src.oms.kalshi_client import (
    DEMO_BASE_URL,
    PROD_BASE_URL,
    KalshiClient,
    KalshiAPIError,
)
from src.oms.ladder_pricer import LadderPricer, LadderRungCandidate, calculate_kalshi_fee
from src.oms.market_discovery import (
    KALSHI_NBA_SERIES_TO_STAT,
    KalshiNBADiscovery,
    ParsedNBAMarket,
    parse_kalshi_nba_market,
)
from src.oms.reconciler import SettlementReconciler, compute_clv_bps
from src.oms.report import PerformanceReporter
from src.oms.risk_guardrails import RiskDecision, RiskGuardrails, RiskLimits

__all__ = [
    "DEMO_BASE_URL",
    "PROD_BASE_URL",
    "KALSHI_NBA_SERIES_TO_STAT",
    "KalshiClient",
    "KalshiAPIError",
    "KalshiNBADiscovery",
    "LadderPricer",
    "LadderRungCandidate",
    "ParsedNBAMarket",
    "calculate_kalshi_fee",
    "parse_kalshi_nba_market",
    "PerformanceReporter",
    "RiskDecision",
    "RiskGuardrails",
    "RiskLimits",
    "SettlementReconciler",
    "compute_clv_bps",
]
