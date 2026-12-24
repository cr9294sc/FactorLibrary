"""A 股单期 Barra 组合优化、风险控制与持仓反馈。"""

from .config import (
    BarraOptimizerConfig,
    ConvexOptimizerConfig,
    DynamicRiskGuardConfig,
    SignalShaperConfig,
)
from .drift import PositionDriftTracker, drift_positions, realized_weights_from_ledger
from .guard import DynamicRiskGuard, RiskGuardState
from .portfolio import BarraPortfolioOptimizer
from .shaper import SignalShaper, centered_rank_scores, soft_industry_neutralize
from .solver import ConvexOptimizer, OptimizerResult, available_cvxpy_solvers
from .solver import cp as cp

__all__ = [
    "BarraOptimizerConfig",
    "BarraPortfolioOptimizer",
    "ConvexOptimizer",
    "ConvexOptimizerConfig",
    "DynamicRiskGuard",
    "DynamicRiskGuardConfig",
    "OptimizerResult",
    "PositionDriftTracker",
    "RiskGuardState",
    "SignalShaper",
    "SignalShaperConfig",
    "available_cvxpy_solvers",
    "centered_rank_scores",
    "drift_positions",
    "realized_weights_from_ledger",
    "soft_industry_neutralize",
]
