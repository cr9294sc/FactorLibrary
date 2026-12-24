"""复用股期共享的因果信号塑形与截面变换。"""

from factorlib.core.optimizer_base import (
    BaseSignalShaper,
    centered_rank_scores,
    soft_industry_neutralize,
)

from .config import SignalShaperConfig


class SignalShaper(BaseSignalShaper):
    def __init__(self, cfg: SignalShaperConfig | None = None) -> None:
        super().__init__(cfg if cfg is not None else SignalShaperConfig())


__all__ = ["SignalShaper", "SignalShaperConfig", "centered_rank_scores", "soft_industry_neutralize"]
