"""FactorLibrary 各领域的公共异常。"""

__all__ = [
    "ConfigError",
    "DataAlignmentError",
    "FactorLibError",
    "LookaheadViolationError",
    "RegistryError",
    "SolverError",
]


class FactorLibError(Exception):
    """FactorLibrary 领域异常基类。"""


class ConfigError(FactorLibError, ValueError):
    """配置缺失或取值非法。"""


class DataAlignmentError(FactorLibError):
    """数据轴或交易时钟无法对齐。"""


class LookaheadViolationError(FactorLibError):
    """使用了决策时点尚不可知的数据。"""


class SolverError(FactorLibError):
    """组合优化求解失败。"""


class RegistryError(FactorLibError):
    """因子库操作失败。"""
