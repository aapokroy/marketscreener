"""Event-indexed confirmation curves. Run as python -m lab21.confirmation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aligned_features import oriented
from continuous_data import FUTURE, PAST, day_frame, midnight
from ds64 import DSModel
from fit_continuous import design
from labels_v1 import DAY_MS, HISTORY, MINUTE_MS
from market_study import FOLDS
from mock_receiver import EVENTS
from prepare import OUT, save

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
TARGETS = (0.25, 0.50, 0.75, 0.90)
REPORT = OUT / 'lab21' / 'confirmation.json'
DELAYS = {'aligned': 0, 'rule1': 1, 'ml1': 1, 'rule2': 2, 'ml2': 2, 'blend': 2, 'adaptive': 2}


def bounds(t: int, delay: int) -> tuple[int, int, int]:
    """First and last bar opening times and earliest emission after the last close."""
    if delay not in (0, 1, 2):
        raise ValueError('unsupported_delay')
    last = t + delay * MINUTE_MS
    return last - PAST, last, last + MINUTE_MS


class Confirmation:
    """Optional retrospective signal. Input must already consist of 64 closed 1m bars."""

    def __init__(self, delay: int = 2, fold: str = 'late') -> None:
        if type(delay) is not int or delay not in (1, 2):
            raise ValueError('unsupported_delay')
        self.head = DSModel('turn', delay=delay, fold=fold)
        report = json.loads(REPORT.read_text())['folds'][fold]
        self.threshold = float(report['curves']['0.5'][f'ml{delay}']['cut'])
        if not 0 < self.threshold <= 1 or report['models'][delay] != self.head.version:
            raise ValueError('incompatible_confirmation_policy')
        self.delay = delay

    def predict(self, bars: pd.DataFrame) -> dict[str, Any]:
        if len(bars) != HISTORY:
            raise ValueError('expected_64_bars')
        result = self.head.predict(bars)
        target = result['eventTimestamp']
        _, end, closed = bounds(target, self.delay)
        assert end == result['windowEndTimestamp']
        # Use the validation recall operating point, not the original DSModel F1 cut.
        down, _, up = result['probabilities']
        probability = down + up
        sign = (1 if up > down else -1) if probability >= self.threshold else 0
        return {
            'symbol': result['symbol'],
            'timeframe': '1m',
            'targetTimestamp': target,
            'eventTimestamp': target,
            'windowEndTimestamp': end,
            'closedAt': closed,
            'delayMinutes': self.delay,
            'prediction': sign,
            'event': EVENTS[sign + 1],
            'score': probability,
            'threshold': self.threshold,
            'probabilities': result['probabilities'],
            'modelVersion': self.head.version,
        }


def bounce(df: pd.DataFrame, delay: int) -> Float:
    """Sign-adjusted maximum bounce in ATR, zero on a retest of the candidate close."""
    move = df.side.to_numpy() * (df.next_1.to_numpy() - df.close.to_numpy())
    if delay == 2:
        last = df.side.to_numpy() * (df.next_2.to_numpy() - df.close.to_numpy())
        move = np.where(np.minimum(move, last) > 0, np.maximum(move, last), 0.0)
    elif delay != 1:
        raise ValueError('unsupported_delay')
    return np.maximum(move, 0) / df.scale.to_numpy()


def score(df: pd.DataFrame, models: list[DSModel]) -> pd.DataFrame:
    """Rows already gated on a t-only signed extremum. No indexing by shifted row number."""
    result = pd.DataFrame(index=df.index)
    result['aligned'] = models[0].model.predict_proba(oriented(df), thread_count=1)[:, 1]
    for delay in (1, 2):
        head = models[delay]
        x, side = design(df, head.name)
        assert head.delay == delay and list(x) == head.model.feature_names_ and 's_step' not in x
        result[f'rule{delay}'] = bounce(df, delay)
        np.testing.assert_array_equal(result[f'rule{delay}'] > 0, side != 0)
        result[f'ml{delay}'] = 0.0
        if len(x):
            result.loc[side != 0, f'ml{delay}'] = head.model.predict_proba(x, thread_count=1)[:, 1]
    # At t+2 both heads use t-60..t+d, inside the single request starting at t-61.
    result['blend'] = np.where(result.ml2 > 0, 0.75 * result.ml2 + 0.25 * result.ml1, 0.0)
    return result


def load(days: list[int], models: list[DSModel]) -> tuple[pd.DataFrame, dict[str, int]]:
    parts = []
    n = 0
    crossings = 0
    for day in days:
        frame = day_frame(day, days)
        assert bounds(int(frame.ts.min()), 0)[0] >= midnight(min(days))
        assert int(frame.ts.max()) + FUTURE + MINUTE_MS <= midnight(max(days)) + DAY_MS
        # The offline label supplies all five later closes in the same contiguous run.
        # They are not required to be eligible *anchors* themselves, even at split end.
        n += int(frame.turn.ne(9).sum())
        crossings += int((frame.turn.ne(9) & (frame.ts + 2 * MINUTE_MS >= midnight(day) + DAY_MS)).sum())
        assert (frame.turn.isin([0, 9]) | frame.turn.eq(frame.side)).all()
        candidates = frame.loc[frame.side.ne(0)].copy()
        del frame
        truth = candidates.turn.eq(candidates.side).to_numpy()
        assert candidates.turn.ne(9).all() and (candidates.scale > 0).all()
        # Neither the label nor any unobserved close is needed by these heads.
        x = candidates.drop(columns=['turn', 'direction', 'next_3', 'next_4', 'next_5'])
        del candidates
        scores = score(x, models)
        assert (scores.loc[truth] > 0).all().all()
        parts.append(scores.assign(truth=truth))
        del x, scores
    data = pd.concat(parts, ignore_index=True)
    return data, {
        'n': n,
        'candidates': len(data),
        'events': int(data.truth.sum()),
        'crosses_midnight_d2': crossings,
    }


@dataclass(frozen=True)
class Policy:
    method: str
    cut: float
    early: float | None = None


def top(scores: Float, hits: int) -> float:
    """Largest inclusive threshold reaching at least the requested true-positive count."""
    if hits <= 0 or hits > len(scores):
        raise ValueError('unreachable_recall')
    cut = float(np.partition(scores, -hits)[-hits])
    if not cut > 0:
        raise ValueError('a rejected candidate cannot be issued')
    return cut


def calibrate(data: pd.DataFrame, method: str, recall: float) -> Policy:
    events = data.loc[data.truth]
    target = ceil(len(events) * recall)
    if method != 'adaptive':
        return Policy(method, top(events[method].to_numpy(), target))
    early = top(events.ml1.to_numpy(), ceil(len(events) * recall / 2))
    remaining = events.ml1.lt(early)
    needed = target - int((~remaining).sum())
    cut = top(events.ml2[remaining].to_numpy(), needed) if needed > 0 else 2.0
    return Policy(method, cut, early)


def calls(data: pd.DataFrame, policy: Policy) -> tuple[Mask, Mask]:
    """No t+1 alert can ever be withdrawn using t+2 information."""
    if policy.early is None:
        issued = data[policy.method].to_numpy() >= policy.cut
        return issued, np.zeros(len(data), dtype=bool)
    early = data.ml1.to_numpy() >= policy.early
    late = ~early & (data.ml2.to_numpy() >= policy.cut)
    return early | late, early


def metrics(data: pd.DataFrame, n: int, policy: Policy) -> dict[str, float | int]:
    truth = data.truth.to_numpy()
    issued, early = calls(data, policy)
    tp = int((issued & truth).sum())
    alarms, positives = int(issued.sum()), int(truth.sum())
    return {
        'tp': tp,
        'alerts': alarms,
        'precision': round(tp / max(alarms, 1), 6),
        'recall': round(tp / positives, 6),
        'f1': round(2 * tp / (positives + alarms), 6),
        'false_per_1000': round(1000 * (alarms - tp) / n, 3),
        'mean_extra_minutes': round(DELAYS[policy.method] - float(early.sum()) / max(alarms, 1), 4),
    }


def evaluate(fold: str) -> dict[str, Any]:
    models = [DSModel('turn', fold=fold, aligned=d == 0, delay=d) for d in (0, 1, 2)]
    valid, vc = load(FOLDS[fold]['validation'], models)
    plan = {str(target): [calibrate(valid, name, target) for name in DELAYS] for target in TARGETS}
    plan['deployed_cut'] = [Policy('aligned', models[0].policy['cut'])]
    curves: dict[str, Any] = {}
    for key, policies in plan.items():
        curves[key] = {}
        for policy in policies:
            m = metrics(valid, vc['n'], policy)
            item = {'cut': policy.cut, 'val_precision': m['precision'], 'val_recall': m['recall']}
            if policy.early is not None:
                item['early_cut'] = policy.early
            curves[key][policy.method] = item
    del valid
    test, tc = load(FOLDS[fold]['test'], models)
    for key, policies in plan.items():
        for policy in policies:
            m = metrics(test, tc['n'], policy)
            curves[key][policy.method]['test'] = m
            if key == '0.5':
                print(fold, policy.method, m, flush=True)
    return {
        'days': FOLDS[fold],
        'models': [m.version for m in models],
        'validation': vc,
        'test': tc,
        'curves': curves,
    }


if __name__ == '__main__':
    report = {
        'label': 'exact signed Turn at open time t; no matching tolerance; label earliest at t+6m',
        'timing': 'delay d: 64 closed bars [t+d-63,t+d]; earliest issue t+(d+1)m, excluding processing',
        'extra_minutes': 'relative to the immediate forecast, averaged over all alerts',
        'calibration': 'highest inclusive cut reaching target recall on validation, frozen on test',
        'methods': 'rule=max strict bounce in ATR; blend=.75*ml2+.25*ml1 on d2 survivors',
        'adaptive': 'half target recall from ml1 then remaining hits from ml2. No retractions. Assumes unrevised bars.',
        'delays': DELAYS,
        'folds': {fold: evaluate(fold) for fold in FOLDS},
    }
    REPORT.parent.mkdir(exist_ok=True)
    save(REPORT, report)
