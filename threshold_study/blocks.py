"""Pair whole-market minutes across scores, sides and cutoffs in every resample."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Float = NDArray[np.float64]
Int = NDArray[np.int64]

LENGTHS = (120, 60, 240)
REPEATS = 5000
SIDES = {'BUY': 1, 'SELL': -1}
RULES = ('counter', 'product')
REFERENCE = 'turn_only'
LEVELS = (0.18, 0.19, 0.2, 0.21, 0.22, 0.225, 0.23, 0.24, 0.25, 0.275, 0.3)


def moving_blocks(n: int, block: int, rng: np.random.Generator, repeats: int = REPEATS) -> Float:
    """Ordinary overlapping blocks, replacement, last block truncated to length n."""
    if not 0 < block <= n:
        raise ValueError('block length')
    sizes = np.minimum(block, n - np.arange(0, n, block))
    start = rng.integers(0, n - block + 1, size=(repeats, len(sizes)))
    delta = np.zeros((repeats, n + 1), dtype=np.int16)
    row = np.arange(repeats)[:, None]
    np.add.at(delta, (row, start), 1)
    np.add.at(delta, (row, start + sizes), -1)
    return np.cumsum(delta[:, :-1], axis=1, dtype=np.float64)


def ratio(num: Float, den: Float) -> Float:
    # A resample without calls provides no evidence for positive precision.
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def budget_grid(n: int, available: int) -> Int:
    # Pre-specified resolution in share of ALL validation windows. No outcome-based pruning.
    bp = np.r_[
        np.arange(1, 101), np.arange(105, 501, 5), np.arange(510, 1001, 10), np.arange(1025, 3001, 25)
    ]
    return np.unique(np.r_[1, np.minimum((n * bp + 9999) // 10000, available), available]).astype('int64')


def curve(
    scores: Float, target: Int, minute: Int, n: int, minutes: int, events: int
) -> tuple[pd.DataFrame, Float, Float, pd.DataFrame]:
    """Full empirical PR for all distinct scores and exact counts at practical operating points."""
    if not len(scores) or not np.isfinite(scores).all() or not events:
        raise ValueError('missing scores or events')
    order = np.argsort(-scores)
    p, y = scores[order], target[order]
    ends = np.r_[np.flatnonzero(p[1:] != p[:-1]) + 1, len(p)]
    tp = np.cumsum(y)[ends - 1]
    # End of a tie, never split an equal score to reach a budget.
    indexes = np.unique(np.searchsorted(ends, budget_grid(n, len(p))))
    calls = ends[indexes]
    cuts = p[calls - 1]
    bins = np.searchsorted(calls, np.arange(len(p)), side='right')
    positions = minute[order] * len(calls) + bins
    shape = (minutes, len(calls))
    count = np.bincount(positions, minlength=minutes * len(calls)).reshape(shape)
    correct = np.bincount(positions, weights=y, minlength=minutes * len(calls)).reshape(shape)
    alarms, hits = [np.cumsum(x, axis=1, dtype=np.float64) for x in (count, correct)]
    np.testing.assert_array_equal(alarms.sum(axis=0), calls)
    np.testing.assert_array_equal(hits.sum(axis=0), tp[indexes])
    grid = pd.DataFrame(
        {
            'cut': cuts,
            'calls': calls,
            'hits': tp[indexes],
            'events': events,
            'precision': tp[indexes] / calls,
            'recall': tp[indexes] / events,
            'coverage': calls / n,
        }
    )
    # Export at most one point per 0.1 pp of recall for plotting. No downsampling before scoring.
    idx = np.unique(np.r_[0, np.searchsorted(tp, np.ceil(np.arange(1, 1001) * events / 1000)), len(tp) - 1])
    idx = idx[idx < len(tp)]
    plot = pd.DataFrame(
        {
            'cut': p[ends[idx] - 1],
            'precision': tp[idx] / ends[idx],
            'recall': tp[idx] / events,
            'distinct_scores': len(ends),
        }
    )
    return grid, alarms, hits, plot


def lower_bounds(
    precision: Float, boot: Float, selectable: NDArray[np.bool_]
) -> tuple[Float, Float, float]:
    """One-sided percentile plus a simultaneous, standardised max-deviation sensitivity band."""
    pointwise = np.quantile(boot, 0.05, axis=0)
    # Centre on the resample mean because ordinary MBB downweights endpoints.
    sd = boot.std(axis=0, ddof=1)
    z = ratio(boot - boot.mean(axis=0), sd)
    critical = float(np.quantile(z[:, selectable].max(axis=1), 0.95))
    lower = np.minimum(pointwise, precision - critical * sd).clip(0.0, 1.0)
    return pointwise, lower, critical


def evaluate_grid(
    tune: pd.DataFrame,
    live: pd.DataFrame,
    scores: pd.DataFrame,
    minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, Float], dict[int, float]]:
    if not scores.index.equals(live.index):
        raise ValueError('misaligned scores')
    minute = tune.minute.to_numpy(dtype='int64')
    truth = tune.joint.to_numpy()
    grids, plots, counts = [], [], []
    for name, sign in SIDES.items():
        allowed = live.side.eq(sign)
        part = live.loc[allowed]
        if not part.joint.isin([0, sign]).all():
            raise ValueError('mismatched label sign')
        for method in scores:
            grid, alarms, hits, plot = curve(
                scores.loc[allowed, method].to_numpy(dtype=float),
                part.joint.eq(sign).to_numpy(dtype='int64'),
                part.minute.to_numpy(dtype='int64'),
                len(tune),
                minutes,
                int((truth == sign).sum()),
            )
            grids.append(grid.assign(method=method, side=name))
            plots.append(plot.assign(method=method, side=name))
            counts.extend([alarms, hits])
    grid = pd.concat(grids, ignore_index=True)
    alarm_min = np.concatenate(counts[::2], axis=1)
    hit_min = np.concatenate(counts[1::2], axis=1)
    del counts
    total_min = np.bincount(minute[truth != 0], minlength=minutes)
    bootstrap: dict[int, Float] = {}
    critical = {}
    for block in LENGTHS:
        weights = moving_blocks(minutes, block, np.random.default_rng(20261216 + block))
        totals = weights @ total_min
        if not np.all(totals > 0):
            raise ValueError('no events in a resample')
        boot_hits = weights @ hit_min
        p = ratio(boot_hits, weights @ alarm_min)
        raw, band, k = lower_bounds(grid.precision.to_numpy(), p, grid.method.ne(REFERENCE).to_numpy())
        grid[f'lower_{block}'] = raw
        grid[f'family_{block}'] = band
        critical[block] = k
        # Denominator includes the missed events that failed the Turn gate.
        bootstrap[block] = boot_hits / totals[:, None]
        del weights, p, boot_hits
    return grid, pd.concat(plots, ignore_index=True), bootstrap, critical


def pick(grid: pd.DataFrame, method: str, column: str, floor: float) -> list[int]:
    eligible = grid.loc[(grid.method == method) & (grid[column] >= floor)]
    # Maximise recall independently. On a recall tie prefer fewer alerts.
    return (
        eligible.sort_values(['hits', 'calls'], ascending=[False, True])
        .drop_duplicates('side')
        .index.tolist()
    )


def alternatives(
    grid: pd.DataFrame,
    bootstrap: dict[int, Float],
    column: str,
    floor: float,
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    picks = {k: pick(grid, k, column, floor) for k in (*RULES, 'joint', REFERENCE)}
    totals = grid.drop_duplicates('side').events.sum()

    def objective(method: str) -> tuple[int, int]:
        group = grid.loc[picks[method]]
        return (int(group.hits.sum()), -int(group.calls.sum()))

    simple = max(RULES, key=objective)
    advantage: dict[str, float | str] = {
        'rule': simple,
        'difference': float((objective('joint')[0] - objective(simple)[0]) / totals),
    }
    lower: dict[int, float] = {}
    for block, samples in bootstrap.items():
        delta = samples[:, picks['joint']].sum(axis=1) - samples[:, picks[simple]].sum(axis=1)
        lower[block] = float(np.quantile(delta, 0.05))
        advantage[f'delta_lower_{block}'] = lower[block]
    choice = 'joint' if lower[120] > 0 or not picks[simple] else simple
    if not picks[choice]:
        choice = 'abstain'
    advantage['choice'] = choice
    selected = grid.loc[[i for group in picks.values() for i in group]].copy()
    selected['chosen'] = selected.method.eq(choice)
    selected['selected_rule'] = selected.method.eq(simple)
    return selected, advantage
