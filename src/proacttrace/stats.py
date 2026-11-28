"""Statistical Rigor Utilities (Section 6.1 & Appendix D.3).

Implements:
  - 95% paired bootstrap confidence intervals (default 10,000 trace-level resamples)
  - Two-sided Wilcoxon signed-rank test (exact for small n <= 16, normal
    approximation with tie & continuity correction for larger n)
  - Holm-Bonferroni step-down multiple-comparison p-value adjustment
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class BootstrapCI:
    """Mean and 95% confidence interval from paired/single bootstrap resampling."""

    mean: float
    ci_low: float
    ci_high: float
    half_width: float


def bootstrap_ci(
    values: Sequence[float],
    num_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute bootstrap confidence interval for the sample mean."""
    n = len(values)
    if n == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0.0)
    mean_val = sum(values) / n
    if n == 1:
        return BootstrapCI(mean_val, mean_val, mean_val, 0.0)

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(num_resamples):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * num_resamples)))
    hi_idx = min(num_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * num_resamples)) - 1)
    lo = boot_means[lo_idx]
    hi = boot_means[hi_idx]
    return BootstrapCI(mean=mean_val, ci_low=lo, ci_high=hi, half_width=0.5 * (hi - lo))


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    num_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute 95% paired bootstrap CI for mean(A - B) across traces."""
    if len(values_a) != len(values_b):
        raise ValueError("Paired sequences must have identical length.")
    diffs = [a - b for a, b in zip(values_a, values_b)]
    return bootstrap_ci(diffs, num_resamples=num_resamples, alpha=alpha, seed=seed)


def wilcoxon_signed_rank_pvalue(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> float:
    """Two-sided Wilcoxon signed-rank test p-value for paired samples (A - B)."""
    if len(values_a) != len(values_b):
        raise ValueError("Paired sequences must have identical length.")
    diffs = [a - b for a, b in zip(values_a, values_b) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0

    # Assign average ranks to |diff|
    abs_indexed = sorted(enumerate(diffs), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    tie_sizes: List[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(abs_indexed[j + 1][1]) - abs(abs_indexed[i][1])) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        count = j - i + 1
        if count > 1:
            tie_sizes.append(count)
        for k in range(i, j + 1):
            ranks[abs_indexed[k][0]] = avg_rank
        i = j + 1

    w_pos = sum(r for d, r in zip(diffs, ranks) if d > 0)
    w_neg = sum(r for d, r in zip(diffs, ranks) if d < 0)
    w_stat = min(w_pos, w_neg)

    # Exact enumeration for small n <= 14 when no ties
    if n <= 14 and not tie_sizes:
        total = 1 << n
        # DP over signed-rank sums scaled by 2
        max_sum = n * (n + 1) // 2
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        for r in range(1, n + 1):
            for s in range(max_sum, r - 1, -1):
                dp[s] += dp[s - r]
        w_int = int(round(w_stat))
        tail = sum(dp[: w_int + 1])
        return min(1.0, 2.0 * tail / total)

    # Normal approximation with tie & continuity correction
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if tie_sizes:
        var_w -= sum(t * (t * t - 1) for t in tie_sizes) / 48.0
    if var_w <= 1e-12:
        return 1.0
    z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjustment for multiple comparisons (Table tab:stat-tests)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, max(running_max, p * factor))
        running_max = val
        adjusted[orig_idx] = val
    return adjusted
