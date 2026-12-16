"""Paired last-bar perturbations. All targets and model policies remain frozen."""

from __future__ import annotations

from hashlib import sha256
import json
from time import monotonic
from typing import Any

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

from continuous_data import WORK, day_frame, past_moments, support
from ds64 import DSModel
from evaluate import confusion, scores
from features import Float, _computed
from labels_v1 import HISTORY, MINUTE_MS
from market_study import FOLDS
from prepare import OUT, save
from signals64 import extra
from stability_continuous import decide
from train import Labels
from turn_candidate import OUT as DELIVERY, oriented
from window64 import COLUMNS

DEST = OUT / 'robustness'
SCENARIOS = ('archive', 'down', 'up', 'volume', 'close_to_open', 'mid', 'opening')
METHODS = ('original', 'weighted')
TASKS = ('turn', 'direction', 'candidate')
OHLCV = COLUMNS[1:]
BATCH = 1024
Summary = dict[str, Any]


def sample(day: int, fold: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose one hash bucket from the evaluation split without consulting labels."""
    frame = day_frame(day, FOLDS[fold]['test'])
    keys = ['symbol', 'ts']
    indices = pd.util.hash_pandas_object(frame[keys], index=False).to_numpy() % 64 == 0
    anchors = frame.loc[indices, [*keys, 'direction', 'turn', 'scale', 'side', 'close']].copy()
    anchors[['p0', 'p1', 'p2']] = np.load(WORK / f'{fold}_direction_ols_{day}.npy')[indices]
    anchors['event'] = np.load(WORK / f'{fold}_turn_0_{day}.npy')[indices]
    del frame
    bars = support(day)[['symbol', 'timestamp', *COLUMNS]]
    anchors['end'] = pd.MultiIndex.from_frame(bars[['symbol', 'timestamp']]).get_indexer(
        pd.MultiIndex.from_frame(anchors[keys])
    )
    end = anchors.end.to_numpy()
    assert np.all(end >= HISTORY - 1)
    np.testing.assert_array_equal(bars.close.to_numpy()[end], anchors.close.to_numpy())
    assert np.array_equal(anchors.scale.to_numpy() > 0, anchors.turn.to_numpy() != 9)
    return anchors.reset_index(drop=True), bars


def windows(anchors: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    idx = anchors.end.to_numpy()[:, None] + np.arange(1 - HISTORY, 1)
    block = bars.iloc[idx.ravel()].reset_index(drop=True)
    assert np.all(np.diff(block.timestamp.to_numpy().reshape(-1, HISTORY), axis=1) == MINUTE_MS)
    assert np.all(block.symbol.to_numpy().reshape(-1, HISTORY) == anchors.symbol.to_numpy()[:, None])
    return block


def revise(last: Float, scale: Float, scenario: str, method: str) -> Float:
    """Synthetic OHLCV rows. ATR excludes the last candle in every scenario."""
    changed = last.copy()
    o, h, low, c, v = changed.T
    if scenario == 'volume':
        v *= 0.5
    elif scenario in ('down', 'up'):
        sign = -1 if scenario == 'down' else 1
        c[:] = np.clip(c + sign * 0.1 * scale, low, h)
    elif scenario == 'close_to_open':
        c[:] = o
    elif scenario == 'mid':
        changed[:, 1:4] = (changed[:, 1:4] + o[:, None]) * 0.5
        v *= 0.5
    elif scenario == 'opening':
        changed[:, 1:4] = o[:, None]
        v[:] = 0
    elif scenario != 'archive':
        raise ValueError(scenario)
    if method == 'weighted':
        c[:] = 0.5 * (c + 0.5 * (h + low))
    elif method != 'original':
        raise ValueError(method)
    assert np.all((low > 0) & (low <= np.minimum(c, o)) & (np.maximum(c, o) <= h) & (v >= 0))
    return changed


class Models:
    def __init__(self, fold: str) -> None:
        self.direction = DSModel('direction', fold=fold)
        self.turn = DSModel('turn', fold=fold)
        path = DELIVERY / f'{fold}_candidate.cbm'
        self.candidate = CatBoostClassifier().load_model(str(path))
        self.digest = sha256(path.read_bytes()).hexdigest()
        policy = json.loads((DELIVERY / 'reports' / f'{fold}_candidate.json').read_text())
        self.cut: float = policy['policies']['aligned']['matched']

    def predict(self, block: pd.DataFrame) -> pd.DataFrame:
        """All four 61-bar direction rows and the single 64-bar turn row stay inside each block."""
        end = np.arange(HISTORY - 1, len(block), HISTORY)
        rows = (end[:, None] + np.arange(-3, 1)).ravel()
        base = _computed(block, 0).iloc[rows].astype('float32')
        x = pd.concat([base, past_moments(block).iloc[rows]], axis=1)
        assert list(x) == self.direction.model.feature_names_
        seq = self.direction.model.predict_proba(x, thread_count=2).reshape(-1, 4, 3)
        decisions = decide(seq, self.direction.policy['weight'], self.direction.margin)
        x = pd.concat([x.loc[end], extra(block, use_rd=False).iloc[end]], axis=1)
        x['ts'] = block.timestamp.loc[end]
        side = x.side.to_numpy(dtype='int8')
        event = np.zeros(len(side))
        aligned = np.zeros(len(side))
        if np.any(side):
            active = x.loc[side != 0, self.turn.model.feature_names_]
            event[side != 0] = self.turn.model.predict_proba(active, thread_count=2)[:, 1]
            candidate = oriented(x.loc[side != 0])
            assert list(candidate) == self.candidate.feature_names_
            aligned[side != 0] = self.candidate.predict_proba(candidate, thread_count=2)[:, 1]
        pred = pd.DataFrame(
            dict(
                direction=decisions,
                turn=np.where(event >= self.turn.policy['cut'], side, 0),
                candidate=np.where(aligned >= self.cut, side, 0),
                aligned=aligned,
                side=side,
                event=event,
            )
        )
        pred[['p0', 'p1', 'p2']] = seq[:, -1]
        return pred


def run_batch(anchors: pd.DataFrame, bars: pd.DataFrame, models: Models) -> pd.DataFrame:
    block = windows(anchors, bars)
    ends = np.arange(HISTORY - 1, len(block), HISTORY)
    last = block.loc[ends, OHLCV].to_numpy(float, copy=True)
    scale = anchors.scale.to_numpy()
    results = anchors[['symbol', 'direction', 'turn']].reset_index(drop=True)
    for scenario in SCENARIOS:
        for method in METHODS:
            variant = revise(last, scale, scenario, method)
            if method == 'original':
                results[f'{scenario}_modified'] = (variant != last).any(axis=1)
            block.loc[ends, OHLCV] = variant
            pred = models.predict(block)
            if scenario == 'archive' and method == 'original':
                for field in ('p0', 'p1', 'p2', 'event', 'side'):
                    np.testing.assert_allclose(pred[field], anchors[field], rtol=1e-11, atol=1e-12)
            for key in (*TASKS, 'side'):
                results[f'{method}_{scenario}_{key}'] = pred[key]
    return results


def paired(block: pd.DataFrame, task: str, method: str, scenario: str) -> Summary:
    target = 'turn' if task == 'candidate' else task
    valid = block.loc[block[target] != 9] if target == 'turn' else block
    y: Labels = valid[target].to_numpy(dtype='int8')
    base = valid[f'{method}_archive_{task}'].to_numpy(dtype='int8')
    pred = valid[f'{method}_{scenario}_{task}'].to_numpy(dtype='int8')
    modified = valid[f'{scenario}_modified'].to_numpy()
    flips = base != pred
    assert not np.any(flips & ~modified)
    quality = scores(confusion(y, pred))
    stat: Summary = dict(
        n=len(y),
        changed_inputs=int(modified.sum()),
        flips=int(flips.sum()),
        flip_rate=float(flips.mean()),
        flips_on_changed=float(flips.sum() / max(modified.sum(), 1)),
        improved=int(np.count_nonzero(flips & (y == pred))),
        worsened=int(np.count_nonzero(flips & (y == base))),
        matrix=quality['matrix'],
    )
    if task == 'direction':
        stat['macro_f1'] = quality['macro_f1']
    else:
        gate_flip = valid[f'{method}_archive_side'] != valid[f'{method}_{scenario}_side']
        hits = (y == pred) & (y != 0)
        stat.update(
            event_f1=quality['event_f1'],
            precision=float(hits.sum() / max(np.count_nonzero(pred), 1)),
            recall=float(hits.sum() / max(np.count_nonzero(y), 1)),
            gate_flips=int(gate_flip.sum()),
            flips_with_gate_change=int(np.count_nonzero(flips & gate_flip.to_numpy())),
            lost_events=int(np.count_nonzero((y != 0) & (y == base) & flips)),
            gained_events=int(np.count_nonzero(hits & flips)),
        )
    return stat


def summarize(block: pd.DataFrame) -> Summary:
    return dict(
        symbols=int(block.symbol.nunique()),
        scenarios={
            method: {
                scenario: {task: paired(block, task, method, scenario) for task in TASKS}
                for scenario in SCENARIOS
            }
            for method in METHODS
        },
    )


def study(fold: str) -> None:
    models = Models(fold)
    parts: list[pd.DataFrame] = []
    per_day: dict[str, Summary] = {}
    for day in FOLDS[fold]['test']:
        start = monotonic()
        anchors, bars = sample(day, fold)
        block = pd.concat(
            [run_batch(anchors.iloc[i : i + BATCH], bars, models) for i in range(0, len(anchors), BATCH)],
            ignore_index=True,
        )
        per_day[str(day)] = summarize(block)
        parts.append(block)
        print(fold, day, len(block), round(monotonic() - start, 1), 'seconds', flush=True)
    report = summarize(pd.concat(parts, ignore_index=True))
    report.update(
        days=per_day,
        models=dict(
            direction=models.direction.version,
            turn=models.turn.version,
            candidate=dict(sha256=models.digest, matched=models.cut),
        ),
        input='frozen October test windows, 1/64 hash bucket, synthetic last-bar stress',
    )
    save(DEST / f'{fold}.json', report)


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    for key in FOLDS:
        study(key)
