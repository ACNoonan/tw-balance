"""tw-balance: Balanced A/B covariate matching via Bisection SDP + Top-Waterfill rounding."""

from .core import (
    BalanceMetrics,
    MultiArmResult,
    SplitResult,
    balance_metrics,
    balance_multi_arm,
    balance_split,
    top_waterfill_bias,
)
from .inference import (
    FisherCIResult,
    FisherResult,
    PoolResult,
    fisher_ci,
    fisher_test,
    randomization_pool,
)

__version__ = "0.2.0"

__all__ = [
    "BalanceMetrics",
    "FisherCIResult",
    "FisherResult",
    "MultiArmResult",
    "PoolResult",
    "SplitResult",
    "__version__",
    "balance_metrics",
    "balance_multi_arm",
    "balance_split",
    "fisher_ci",
    "fisher_test",
    "randomization_pool",
    "top_waterfill_bias",
]
