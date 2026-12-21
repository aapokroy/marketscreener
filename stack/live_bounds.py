"""Sensitivity of Direction scores to unknown labels on already issued windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from mock_receiver import STATES


def _class_bounds(rows: pd.DataFrame, label: str) -> NDArray[np.float64]:
    """Column k assumes exactly k missing outcomes belong to this class."""
    actual = rows.actual_state.eq(label)
    missing = rows.actual_state.isna()
    model, baseline = rows.state.eq(label), rows.momentum.eq(label)
    n = int(missing.sum())
    k = np.arange(n + 1)
    both = int((missing & model & baseline).sum())
    neither = int((missing & ~model & ~baseline).sum())

    def f1(pred: pd.Series, hits: NDArray[np.int64]) -> NDArray[np.float64]:
        # A zero denominator implies zero hits, matching zero_division=0.
        return 2 * ((pred & actual).sum() + hits) / np.maximum(1, pred.sum() + actual.sum() + k)

    def max_gain(left: pd.Series, right: pd.Series) -> NDArray[np.float64]:
        # For fixed k each hit has constant weight 2 / (predicted + actual + k).
        # Take left-only rows first and right-only last. A shared hit beats
        # a shared miss iff the left predictor has a smaller denominator.
        first = int((missing & left).sum()) - both
        last = int((missing & right).sum()) - both
        shared = np.clip(k - first - (neither if left.sum() > right.sum() else 0), 0, both)
        return f1(left, np.minimum(k, first) + shared) - f1(right, np.maximum(0, k + last - n) + shared)

    predicted = int((missing & model).sum())
    return np.stack(
        [
            f1(model, np.maximum(0, k + predicted - n)),
            f1(model, np.minimum(k, predicted)),
            -max_gain(baseline, model),
            max_gain(model, baseline),
        ]
    )


def _macro(curves: NDArray[np.float64], *, lower: bool) -> float:
    """Combine three class bounds subject to k1 + k2 + k3 = n, using linear space."""
    extreme = np.minimum if lower else np.maximum
    n = curves.shape[1] - 1
    step = n // 4096 + 1
    if step > 1:
        # Bound work for large gaps by taking extrema in bins of adjacent k.
        # The three floor-divided counts sum to n // step, or one or two less.
        curves = extreme.reduceat(curves, np.arange(0, n + 1, step), axis=1)
        c = curves[2]
        c[2:] = extreme(c[2:], extreme(c[1:-1], c[:-2]))
        c[1] = extreme(c[1], c[0])
    a, b, c = curves
    values = [x + extreme.reduce(b[:i] + c[i - 1 :: -1]) for i, x in enumerate(a[::-1], 1)]
    return float(extreme.reduce(values) / len(STATES))


def direction_bounds(rows: pd.DataFrame) -> dict[str, list[float] | None]:
    """Outer bounds on model macro-F1 and its gain over mom_5, both in fractions.

    Known labels stay fixed. Each unknown can take any of the three states.
    Different classes may select overlapping rows, so endpoints need not be
    attainable. These are sensitivity bounds, not confidence intervals.
    """
    if rows.empty:
        return {'macro_f1': None, 'gain': None}
    low, high, low_gain, high_gain = np.stack([_class_bounds(rows, label) for label in STATES], axis=1)
    return {
        'macro_f1': [_macro(low, lower=True), _macro(high, lower=False)],
        'gain': [_macro(low_gain, lower=True), _macro(high_gain, lower=False)],
    }
