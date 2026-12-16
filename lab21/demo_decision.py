"""Experimental, offline LocalDecision in batches. No signal delivery."""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from labels_v1 import HISTORY, MINUTE_MS
from stack.engine import _design
from tf_bars import AGG
from tf_combine import combine, inputs
from tf_local import Higher, LocalDecision
from tf_models import compact
from window64 import validate


@cache
def _model() -> LocalDecision:
    # Only the weights are cached. Every request supplies its own minute bars.
    return LocalDecision()


def _higher(block: pd.DataFrame, model: Higher) -> pd.DataFrame:
    """Gather exactly the latest closed UTC buckets wholly inside each window."""
    size, count = model.size, model.count
    ends = np.arange(HISTORY, len(block) + 1, HISTORY)
    closes = block.timestamp.to_numpy()[ends - 1] // MINUTE_MS + 1
    right = ends - closes % size
    length = size * count
    indices = right[:, None] + np.arange(-length, 0)
    if np.any(indices[:, 0] < ends - HISTORY):
        raise ValueError('insufficient_history')
    bins = block.iloc[indices.ravel()]
    # The same pandas reductions as tf_bars.aggregate, including volume summation.
    candles = bins.groupby(np.arange(len(bins)) // size, sort=False).agg(
        **{key: AGG[key] for key in ('open', 'high', 'low', 'close', 'volume')}
    )
    return compact(candles, count).iloc[count - 1 :: count]


def _probabilities(
    windows: list[pd.DataFrame], model: LocalDecision
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    # This meta-model was trained on raw direction probabilities and the earlier turn_0.
    design = _design(windows, model.direct, model.turn)
    direct = model.direct.model.predict_proba(design.state.iloc[3::4], thread_count=1)
    active = design.side != 0
    event = np.zeros(len(windows))
    if active.any():
        event[active] = model.turn.model.predict_proba(design.event.loc[active], thread_count=1)[:, 1]
    values = [direct[:, 0], direct[:, 2], event * (design.side < 0), event * (design.side > 0)]
    block = pd.concat(windows, ignore_index=True)
    for higher in model.higher.values():
        x = _higher(block, higher)
        for task in ('direction', 'turn'):
            head = higher.models[task]
            if list(x) != head.feature_names_ or not np.isfinite(x.to_numpy()).all():
                raise ValueError('invalid_features')
            p = head.predict_proba(x, thread_count=1)
            values.extend((p[:, 0], p[:, 2]))
    meta = pd.DataFrame(np.column_stack(values), columns=inputs('multi'), dtype='float32')
    if list(meta) != model.net.feature_names_ or not np.isfinite(meta.to_numpy()).all():
        raise ValueError('invalid_decision_features')
    return model.net.predict_proba(meta, thread_count=1), design.usable


def decisions(windows: list[pd.DataFrame]) -> list[str | None]:
    """Return no decision for zero ATR or a neutral output. Malformed input raises."""
    if not windows:
        return []
    model = _model()
    out: list[str | None] = []
    for start in range(0, len(windows), 512):
        subset = windows[start : start + 512]
        for window in subset:
            if len(window) != HISTORY:
                raise ValueError('invalid_window')
            validate(window, 'READY', '1m', int(window.timestamp.iloc[-1]))
        probs, valid = _probabilities(subset, model)
        labels = combine(probs, model.meta['weight'])
        out.extend(
            ('SELL', None, 'BUY')[k + 1] if ok else None for k, ok in zip(labels, valid, strict=True)
        )
    return out
