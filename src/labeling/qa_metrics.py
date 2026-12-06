"""Inter-annotator agreement metrics (Cohen's Kappa, Krippendorff's Alpha, Bootstrap CI).

Adapted from `aliabbas-muhammadi/judgelab` (`src/judgelab/stats/agreement.py`,
`krippendorff.py`, `bootstrap.py`) — pure Python, zero heavy dependencies.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import Any

from sklearn.metrics import f1_score

from src.core.io_utils import write_json


def _paired_len(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    if len(a) != len(b):
        raise ValueError(f"Paired sequences differ in length: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("Need at least one paired observation.")
    return len(a)


def raw_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    n = _paired_len(a, b)
    return sum(1 for x, y in zip(a, b) if x == y) / n


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's (1960) kappa for two nominal raters; returns NaN when p_e == 1.0."""
    n = _paired_len(a, b)
    p_o = raw_agreement(a, b)
    count_a = Counter(a)
    count_b = Counter(b)
    labels = count_a.keys() | count_b.keys()
    p_e = sum((count_a.get(lbl, 0) / n) * (count_b.get(lbl, 0) / n) for lbl in labels)
    if math.isclose(p_e, 1.0):
        return math.nan
    return (p_o - p_e) / (1.0 - p_e)


def krippendorff_alpha(reliability_data: Sequence[Sequence[Hashable | None]]) -> float:
    """Nominal Krippendorff's alpha for >=2 raters with optional missing ratings (`None`).

    `reliability_data` has shape `(n_raters, n_units)`.
    """
    if not reliability_data:
        raise ValueError("reliability_data must be non-empty.")
    n_units = len(reliability_data[0])
    for row in reliability_data:
        if len(row) != n_units:
            raise ValueError("All rater rows must have equal length.")

    # Collect per-unit valid ratings (units with >=2 ratings contribute)
    unit_counts: list[Counter[Hashable]] = []
    total_counts: Counter[Hashable] = Counter()
    total_n = 0

    for u in range(n_units):
        vals = [row[u] for row in reliability_data if row[u] is not None]
        if len(vals) < 2:
            continue
        c = Counter(vals)
        unit_counts.append(c)
        total_counts.update(c)
        total_n += len(vals)

    if total_n < 2:
        return math.nan

    # Observed disagreement D_o
    d_o_num = 0.0
    for c in unit_counts:
        m_u = sum(c.values())
        pairs_disagree = m_u * (m_u - 1) - sum(v * (v - 1) for v in c.values())
        d_o_num += pairs_disagree / (m_u - 1)
    d_o = d_o_num / total_n

    # Expected disagreement D_e
    d_e_num = total_n * (total_n - 1) - sum(v * (v - 1) for v in total_counts.values())
    if d_e_num == 0:
        return math.nan
    d_e = d_e_num / (total_n * (total_n - 1))

    return 1.0 - (d_o / d_e)


def bootstrap_ci(
    a: Sequence[Hashable],
    b: Sequence[Hashable],
    metric_fn: Callable[[Sequence[Hashable], Sequence[Hashable]], float] = cohen_kappa,
    *,
    n_resamples: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a paired agreement metric."""
    n = _paired_len(a, b)
    rng = random.Random(seed)
    scores: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        sa = [a[i] for i in idxs]
        sb = [b[i] for i in idxs]
        val = metric_fn(sa, sb)
        if not math.isnan(val):
            scores.append(val)
    if not scores:
        return (math.nan, math.nan)
    scores.sort()
    lo = scores[max(0, int((alpha / 2) * len(scores)))]
    hi = scores[min(len(scores) - 1, int((1 - alpha / 2) * len(scores)))]
    return (round(lo, 4), round(hi, 4))


def generate_qa_report(
    *,
    gold_human: Sequence[str],
    gold_llm: Sequence[str],
    review_rate: float,
    min_kappa_threshold: float = 0.75,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute and optionally save `qa_report.json`."""
    kappa = cohen_kappa(gold_human, gold_llm)
    raw_acc = raw_agreement(gold_human, gold_llm)
    ci_lo, ci_hi = bootstrap_ci(gold_human, gold_llm, cohen_kappa)
    macro_f1 = float(f1_score(gold_human, gold_llm, average="macro", zero_division=0))

    report = {
        "n_gold_samples": len(gold_human),
        "cohen_kappa": None if math.isnan(kappa) else round(kappa, 4),
        "cohen_kappa_ci95": [ci_lo, ci_hi],
        "raw_agreement": round(raw_acc, 4),
        "llm_macro_f1_on_gold": round(macro_f1, 4),
        "review_rate": round(float(review_rate), 4),
        "passes_threshold": (not math.isnan(kappa)) and (kappa >= min_kappa_threshold),
        "min_kappa_threshold": min_kappa_threshold,
    }
    if out_path is not None:
        write_json(out_path, report)
    return report
