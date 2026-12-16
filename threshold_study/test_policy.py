"""Pure synthetic checks of selection, time support and resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from labels_v1 import MINUTE_MS
from threshold_study.blocks import (
    LENGTHS,
    alternatives,
    curve,
    lower_bounds,
    moving_blocks,
    pick,
)
from threshold_study.validation import calibration, exact_cut, turn_metrics


def test_turn_gate_false_negative_and_score_ties() -> None:
    df = pd.DataFrame(
        {'side': [1, 1, -1, -1, 0], 'p_turn': [0.8, 0.7, 0.7, 0.6, 0.0], 'turn': [1, 0, -1, 0, 0]}
    )
    cut = exact_cut(df)
    m = turn_metrics(df, cut)
    assert cut == 0.7 and m['hits'] == 2 and m['alarms'] == 3 and m['f1'] == 0.8


def test_blocks_are_shared_and_truncated() -> None:
    n = 11
    matrix = moving_blocks(n, 4, np.random.default_rng(73), repeats=20)
    start = np.random.default_rng(73).integers(0, 8, size=(20, 3))
    for i, s in enumerate(start):
        ids = np.r_[s[0] : s[0] + 4, s[1] : s[1] + 4, s[2] : s[2] + 3]
        np.testing.assert_array_equal(matrix[i], np.bincount(ids, minlength=n))
    np.testing.assert_array_equal(matrix.sum(axis=1), n)


def test_exact_ties_match_replayed_minutes_and_missed_events() -> None:
    score = np.array([0.2, 0.8, 0.8, 0.1, 0.6, 0.8])
    ok = np.array([0, 0, 1, 0, 1, 1])
    minute = np.array([2, 1, 1, 1, 4, 3])
    result, calls, hits, _ = curve(score, ok, minute, 8, 5, 4)
    assert result.iloc[0].calls == 3
    assert result.recall.max() == 0.75  # one event never reached Decision
    for j, c in enumerate(result.cut):
        live = score >= c
        np.testing.assert_array_equal(calls[:, j], np.bincount(minute[live], minlength=5))
        np.testing.assert_array_equal(hits[:, j], np.bincount(minute[live], weights=ok[live], minlength=5))


def test_paired_advantage_needs_a_positive_lower_bound() -> None:
    g = pd.DataFrame(
        {
            'method': ['joint', 'joint', 'counter', 'counter', 'turn_only', 'joint'],
            'side': ['BUY', 'SELL', 'BUY', 'SELL', 'BUY', 'SELL'],
            'hits': [7, 7, 5, 5, 10, 9],
            'events': [10] * 6,
            'calls': [15, 15, 12, 12, 11, 20],
            'lower_120': [0.3, 0.31, 0.3, 0.3, 0.65, 0.24],
        }
    )
    assert set(pick(g, 'joint', 'lower_120', 0.25)) == {0, 1}
    draws = np.tile(g.hits.to_numpy() / 20, (100, 1))
    boot = {b: draws for b in LENGTHS}
    _, a = alternatives(g, boot, 'lower_120', 0.25)
    assert a['choice'] == 'joint' and a['difference'] == pytest.approx(0.20)
    draws[:10, 0] = 0
    _, a = alternatives(g, boot, 'lower_120', 0.25)
    assert a['choice'] == 'counter' and float(a['delta_lower_120']) < 0
    _, a = alternatives(g, boot, 'lower_120', 0.45)
    assert a['choice'] == 'abstain'


def test_bands_are_no_less_conservative_than_percentiles() -> None:
    p = np.array([0.4, 0.5, 0.6])
    samples = np.random.default_rng(30).uniform(0.1, 0.7, (100, 3))
    samples[:9, 1] = 0
    lo, sim, _ = lower_bounds(p, samples, np.array([True, True, False]))
    assert (sim <= lo).all() and lo[1] == 0
    np.testing.assert_allclose(lo, np.quantile(samples, 0.05, axis=0))


def test_calibration_support_does_not_overlap() -> None:
    ts = np.arange(1000) * MINUTE_MS
    y = np.arange(1000) % 2
    p = np.tile([0.44, 0.56], (len(y), 1))
    out = calibration(p, y, ts, 500 * MINUTE_MS)
    assert out['n_fit'] == 495 and out['n_check'] == 437
    assert out['raw']['brier'] == pytest.approx(np.mean((y[563:] - 0.56) ** 2))
