"""tw-balance: Balanced A/B covariate matching via Bisection SDP + Top-Waterfill rounding."""

from .core import (
    BalanceMetrics,
    SplitResult,
    balance_metrics,
    balance_split,
    top_waterfill_bias,
)
from .inference import (
    FisherResult,
    PoolResult,
    fisher_test,
    randomization_pool,
)

__all__ = [
    "BalanceMetrics",
    "FisherResult",
    "PoolResult",
    "SplitResult",
    "balance_metrics",
    "balance_split",
    "fisher_test",
    "randomization_pool",
    "top_waterfill_bias",
]
__version__ = "0.1.0"
