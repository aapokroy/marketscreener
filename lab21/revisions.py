"""Synthetic last-candle stress, paired on one 64-minute observation per symbol and time."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aligned_features import oriented
from continuous_data import day_frame, midnight, past_moments, support
from ds64 import DSModel
from features import Float, _computed, lag, rolling
from fit_continuous import design
from lab21.confirmation import Confirmation
from labels_v1 import ATR_PERIOD, DAY_MS, HISTORY, MINUTE_MS
from market_study import FOLDS
from prepare import OUT, save
from robustness import windows
from signals64 import extra
from window64 import COLUMNS

Summary = dict[str, Any]
SCENARIOS = ('rd_plus_one', 'volume_minus_25pct', 'close_down', 'close_up')
BATCH = 768
BUCKETS = 120
KEYS = ['symbol', 'ts']


def paired_sample(days: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hash the *end* of both windows identically, then pair t and t-2 by exact timestamp."""
    parts: dict[int, list[pd.DataFrame]] = {0: [], 2: []}
    for day in days:
        frame = day_frame(day, days)
        for delay, selected in parts.items():
            keys = frame[KEYS].copy()
            keys.ts += delay * MINUTE_MS
            bucket = pd.util.hash_pandas_object(keys, index=False).to_numpy() % BUCKETS
            mask = (bucket == 0) & frame.scale.gt(0)
            drop = ['turn', 'direction', *(f'next_{i}' for i in range(delay + 1, 6))]
            selected.append(frame.loc[mask].drop(columns=drop))
        del frame
    now, old = (pd.concat(parts[k], ignore_index=True) for k in (0, 2))
    target = now[KEYS].copy()
    target.ts -= 2 * MINUTE_MS
    idx = pd.MultiIndex.from_frame(old[KEYS]).get_indexer(pd.MultiIndex.from_frame(target))
    now = now.loc[idx >= 0].reset_index(drop=True)
    old = old.iloc[idx[idx >= 0]].reset_index(drop=True)
    np.testing.assert_array_equal(now.symbol, old.symbol)
    np.testing.assert_array_equal(now.ts - old.ts, 2 * MINUTE_MS)
    np.testing.assert_array_equal(now.close, old.next_2)
    return now, old


def revise(last: Float, scale: Float, scenario: str) -> Float:
    """One intervention per row. ATR is computed through t-1 and held fixed."""
    if last.shape != (len(scale), len(COLUMNS)) or not np.all(scale > 0):
        raise ValueError('invalid_last_bars')
    result = last.copy()
    rd, opening, high, low, close, volume = result.T
    if scenario == 'rd_plus_one':
        rd += 1.0
    elif scenario == 'volume_minus_25pct':
        volume *= 0.75
    elif scenario in ('close_up', 'close_down'):
        shift = 0.1 if scenario == 'close_up' else -0.1
        close[:] = np.clip(close + shift * scale, low, high)
    else:
        raise ValueError('invalid_scenario')
    assert np.isfinite(result).all() and np.all((low > 0) & (volume >= 0))
    assert np.all((low <= np.minimum(opening, close)) & (np.maximum(opening, close) <= high))
    return result


def rebuild(block: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the two anchors from the same raw 64-bar blocks, never using a shifted request."""
    if not len(block) or len(block) % HISTORY:
        raise ValueError('expected_complete_windows')
    end = np.arange(HISTORY - 1, len(block), HISTORY)
    rows = np.r_[end, end - 2]
    frame = pd.concat(
        [
            _computed(block, 0).iloc[rows].astype('float32'),
            extra(block, use_rd=False).iloc[rows],
            past_moments(block).iloc[rows],
        ],
        axis=1,
    ).reset_index(drop=True)
    high, low, close = block[['high', 'low', 'close']].to_numpy(float).T
    prev = lag(close, 1)
    atr = rolling(lag(np.maximum(high, prev) - np.minimum(low, prev), 1), ATR_PERIOD)
    frame['ts'] = block.timestamp.to_numpy()[rows]
    frame['scale'] = atr[rows].mean(axis=1)
    frame['close'] = close[rows]
    now, old = frame.iloc[: len(end)].copy(), frame.iloc[len(end) :].reset_index(drop=True)
    # This one 63-difference feature does not fit at t-2. The delayed model must exclude it.
    old['s_step'] = np.nan
    old['next_1'] = close[end - 1]
    old['next_2'] = close[end]
    return now, old


def predict(frame: pd.DataFrame, model: DSModel, threshold: float) -> pd.DataFrame:
    if model.delay == 0:
        side = frame.side.to_numpy(dtype='int8')
        x = oriented(frame.loc[side != 0])
    else:
        x, side = design(frame, model.name)
        assert model.delay == 2 and 's_step' not in x
    assert list(x) == model.model.feature_names_ and np.isfinite(x.to_numpy()).all()
    score = np.zeros(len(frame))
    if len(x):
        score[side != 0] = model.model.predict_proba(x, thread_count=1)[:, 1]
    return pd.DataFrame({'gate': side, 'score': score, 'call': np.where(score >= threshold, side, 0)})


def stress(
    block: pd.DataFrame,
    current: DSModel,
    confirmation: Confirmation,
) -> pd.DataFrame:
    block = block.reset_index(drop=True)
    ends = np.arange(HISTORY - 1, len(block), HISTORY)
    original = block.loc[ends, COLUMNS].to_numpy(float, copy=True)
    result = pd.DataFrame(index=np.arange(len(ends)))
    base, delayed = rebuild(block)
    scale = base.scale.to_numpy()
    for scenario in ('archive', *SCENARIOS):
        if scenario != 'archive':
            new = revise(original, scale, scenario)
            result[f'{scenario}_modified'] = (original != new).any(axis=1)
            block.loc[ends, COLUMNS] = new
            base, delayed = rebuild(block)
            np.testing.assert_array_equal(base.scale, scale)
        a = predict(base, current, current.policy['cut'])
        b = predict(delayed, confirmation.head, confirmation.threshold)
        for task, pred in [('immediate', a), ('confirmation', b)]:
            result = pd.concat([result, pred.add_prefix(f'{task}_{scenario}_')], axis=1)
    return result


def changes(original: pd.DataFrame, variant: pd.DataFrame, modified: NDArray[np.bool_]) -> Summary:
    before, after = original.call.to_numpy(), variant.call.to_numpy()
    flip = before != after
    gate = original.gate.to_numpy() != variant.gate.to_numpy()
    delta = abs(original.score.to_numpy() - variant.score.to_numpy())
    assert not np.any((flip | gate | (delta != 0)) & ~modified)
    lost = int(((before != 0) & (after == 0)).sum())
    new = int(((before == 0) & (after != 0)).sum())
    reversed_sign = int((before * after == -1).sum())
    assert lost + new + reversed_sign == flip.sum()
    return {
        'flips': int(flip.sum()),
        'flip_rate': round(float(flip.mean()), 6),
        'flip_rate_on_modified': round(float(flip[modified].mean()), 6) if modified.any() else None,
        'lost': lost,
        'new': new,
        'reversed_sign': reversed_sign,
        'flips_with_gate_change': int((gate & flip).sum()),
        'scores_changed': int((delta != 0).sum()),
        'mean_absolute_score_change': round(float(delta.mean()), 8),
    }


def evaluate(fold: str) -> Summary:
    current = DSModel('turn', aligned=True, fold=fold)
    confirmation = Confirmation(2, fold)
    days = FOLDS[fold]['test']
    now, old = paired_sample(days)
    result = []
    for day in days:
        anchors = now.loc[now.ts.between(midnight(day), midnight(day) + DAY_MS - 1)].copy()
        bars = support(day)[['symbol', 'timestamp', *COLUMNS]]
        source = pd.MultiIndex.from_frame(bars[['symbol', 'timestamp']])
        anchors['end'] = source.get_indexer(pd.MultiIndex.from_frame(anchors[KEYS]))
        assert (anchors.end >= HISTORY - 1).all()
        np.testing.assert_array_equal(bars.close.to_numpy()[anchors.end], anchors.close)
        for start in range(0, len(anchors), BATCH):
            block = windows(anchors.iloc[start : start + BATCH], bars)
            result.append(stress(block, current, confirmation))
        print(fold, day, len(anchors), flush=True)
    table = pd.concat(result, ignore_index=True)

    def outputs(task: str, scenario: str) -> pd.DataFrame:
        prefix = f'{task}_{scenario}_'
        fields = ['gate', 'score', 'call']
        return table[[prefix + field for field in fields]].set_axis(fields, axis=1)

    report: Summary = {'days': days, 'n': len(now), 'symbols': int(now.symbol.nunique())}
    for task, frame, model, cut in (
        ('immediate', now, current, current.policy['cut']),
        ('confirmation', old, confirmation.head, confirmation.threshold),
    ):
        reference = predict(frame, model, cut)
        pd.testing.assert_frame_equal(reference, outputs(task, 'archive'), check_exact=True)
        report[task] = {
            'version': model.version,
            'cut': cut,
            'target_lag_minutes': model.delay,
            'alerts': int(reference.call.ne(0).sum()),
            'offline_equal': len(reference),
        }
    for scenario in SCENARIOS:
        modified = table[f'{scenario}_modified'].to_numpy()
        entry: Summary = {
            'modified': int(modified.sum()),
            'modified_fraction': round(float(modified.mean()), 6),
        }
        for task in ('immediate', 'confirmation'):
            base, variant = outputs(task, 'archive'), outputs(task, scenario)
            entry[task] = changes(base, variant, modified)
            if scenario == 'rd_plus_one' or (task == 'confirmation' and scenario == 'volume_minus_25pct'):
                pd.testing.assert_frame_equal(base, variant, check_exact=True)
        report[scenario] = entry
    return report


if __name__ == '__main__':
    dest = OUT / 'lab21'
    dest.mkdir(exist_ok=True)
    save(
        dest / 'revisions.json',
        {
            'purpose': 'Synthetic sensitivity to independent edits of the last candle only. No revision frequencies or accuracy estimates.',
            'sample': f'pandas hash(symbol, end timestamp) modulo {BUCKETS} = 0, both offline anchors available with positive ATR.',
            'timing': 'One request ending at t. Immediate predicts t. Confirmation predicts t-2 at the frozen validation recall 0.5 cut.',
            'edits': 'RD +1, volume x0.75, close ±0.1 previous ATR30 clipped to [low, high]. No rounding to a tick grid.',
            'parity': 'Archive side after gating, probability and call equal the offline day_frame result exactly on every pair.',
            'folds': {fold: evaluate(fold) for fold in FOLDS},
        },
    )
