"""Decision conditional on a predicted Turn. Frozen earlier weights, out-of-time meta fit."""

from __future__ import annotations

from hashlib import sha256
from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from aligned_features import oriented
from continuous_data import day_frame
from ds64 import DSModel
from followup import event_metrics
from lab21.immediate import top
from lab21.path import RESULT
from market_study import FOLDS
from prepare import save
from tf_combine import combine, inputs, load
from tf_local import LocalDecision
from tf_stack_data import partitions

Float = NDArray[np.float64]
Labels = NDArray[np.int8]
Record = dict[str, Any]
COLS = inputs('multi')
META = ('move', 'joint', 'joint_tf')
METHODS = ('direction', 'turn_rank', 'product', 'counter', 'old_side', *META)
ACTIONS = ('SELL', None, 'BUY')


def target(move: Labels, turn: Labels) -> Labels:
    """An exact extremum AND a material displacement at the end of the horizon."""
    return np.where(turn == move, turn, 0).astype('int8')


def oriented_meta(df: pd.DataFrame, multi: bool) -> pd.DataFrame:
    """Rotate a downward candidate to the upward hypothesis. No class or true label inputs."""
    side = df.side.to_numpy()
    if not np.all(np.abs(side) == 1):
        raise ValueError('missing_candidate')
    columns = {'p_turn': df.p_turn.to_numpy()}
    for tf in ('', '5m_', '15m_') if multi else ('',):
        for name in ['direction', 'turn'] if tf else ['direction']:
            prefix = tf + name
            up, down = df[prefix + '2'].to_numpy(), df[prefix + '0'].to_numpy()
            columns[prefix + '_agree'] = np.where(side > 0, up, down)
            columns[prefix + '_oppose'] = np.where(side > 0, down, up)
    x = pd.DataFrame(columns, index=df.index, dtype='float32')
    if not (x.ge(0) & x.le(1)).all().all():
        raise ValueError('invalid_probability')
    return x


def panel(fold: str, split: str, base: DSModel) -> tuple[pd.DataFrame, pd.DataFrame]:
    history = load(fold, split, 'short')
    keys = ['symbol', 'ts']
    daily = []
    days = partitions(fold)[split]
    for day in days:
        frame = day_frame(day, days)
        df = frame.loc[frame.side.ne(0)]
        p = base.model.predict_proba(oriented(df), thread_count=2)[:, 1]
        daily.append(df[keys + ['side', 'turn']].assign(p_turn=p))
    eligible = history.loc[history.side.ne(0)].copy()
    joined = pd.concat(daily, ignore_index=True)
    for k in keys + ['side', 'turn']:
        np.testing.assert_array_equal(eligible[k], joined[k])
    assert (history.turn.eq(0) | history.turn.eq(history.side)).all()
    truth = history[['day', 'decision', 'turn']].copy()
    truth['joint'] = target(truth.decision.to_numpy(), truth.turn.to_numpy())
    return eligible.assign(p_turn=joined.p_turn.to_numpy()), truth


def train(fold: str, frame: pd.DataFrame) -> Record:
    info: Record = {}
    for key in META:
        x = oriented_meta(frame, key == 'joint_tf')
        y = frame.decision.eq(frame.side)
        if key != 'move':
            y &= frame.turn.eq(frame.side)
        model = CatBoostClassifier(
            iterations=90,
            learning_rate=0.11,
            depth=4,
            has_time=True,
            border_count=64,
            allow_writing_files=False,
            verbose=False,
            thread_count=2,
        )
        model.fit(x, y.astype('int8'))
        location = RESULT / f'{fold}_select_{key}.cbm'
        model.save_model(str(location))
        info[key] = {
            'sha256': sha256(location.read_bytes()).hexdigest(),
            'count': len(y),
            'positives': int(y.sum()),
            'columns': list(x),
        }
    return info


def rank(df: pd.DataFrame, models: dict[str, CatBoostClassifier], old: LocalDecision) -> pd.DataFrame:
    x = oriented_meta(df, False)
    p = old.net.predict_proba(df[COLS].astype('float32'), thread_count=2)
    raw = combine(p, old.meta['weight'])
    side = df.side.to_numpy()
    result = pd.DataFrame(
        {
            'direction': x.direction_agree,
            'turn_rank': df.p_turn,
            'product': df.p_turn * x.direction_agree,
            'counter': df.p_turn * x.direction_oppose,
            'old_side': np.where(side > 0, p[:, 2], p[:, 0]),
            'agree': raw == side,
        },
        index=df.index,
    )
    for key, model in models.items():
        design = oriented_meta(df, True) if key == 'joint_tf' else x
        if model.feature_names_ != list(design):
            raise ValueError('meta_schema')
        result[key] = model.predict_proba(design, thread_count=2)[:, 1]
    return result


def assessments(y: Labels, pred: Labels, *, movement: bool) -> Record:
    stats = event_metrics(y, pred)
    opposite = int((y * pred < 0).sum())
    result = dict(
        **stats,
        coverage=stats['alarms'] / len(y),
        opposite=opposite,
        neutral_truth=int(((y == 0) & (pred != 0)).sum()),
        sell=int((pred < 0).sum()),
    )
    # Joint truth already requires an extremum of the proposed sign.
    # Conditional sign skill is only meaningful for unrestricted movement.
    if movement:
        moved = stats['hits'] + opposite
        result['sign_accuracy'] = stats['hits'] / moved if moved else None
    return result


def evaluate_group(truth: pd.DataFrame, pred: Labels) -> Record:
    move = truth.decision.to_numpy()
    turn = truth.turn.to_numpy()
    joint = truth.joint.to_numpy()
    return {
        'move': assessments(move, pred, movement=True),
        'joint': assessments(joint, pred, movement=False),
        'true_turns': int(((pred != 0) & (turn == pred)).sum()),
    }


def issue(idx: NDArray[np.int64], side: Labels, selected: NDArray[np.bool_], n: int) -> Labels:
    pred = np.zeros(n, dtype='int8')
    pred[idx[selected]] = side[selected]
    return pred


def run(fold: str) -> Record:
    base = DSModel('turn', fold=fold, aligned=True)
    old = LocalDecision(fold)
    df, _ = panel(fold, 'fit', base)
    info = train(fold, df)
    del df
    models = {k: CatBoostClassifier().load_model(str(RESULT / f'{fold}_select_{k}.cbm')) for k in META}
    report: Record = {
        'fold': fold,
        'periods': partitions(fold),
        'heads': info,
        'base': base.version,
        'direction': old.direct.version,
        'cut': base.policy['cut'],
    }
    policies: Record = {}
    for split in ('tune', 'test'):
        candidates, truth = panel(fold, split, base)
        live = candidates.loc[candidates.p_turn >= base.policy['cut']]
        scores = rank(live, models, old)
        n = len(truth)
        idx = live.index.to_numpy()
        side = live.side.to_numpy(dtype='int8')
        guard = issue(idx, side, scores.agree.to_numpy(), n)
        all_signals = issue(idx, side, np.ones(len(idx), dtype=bool), n)
        if split == 'tune':
            budget = int(np.count_nonzero(guard))
            for key in METHODS:
                p = scores[key].to_numpy()
                policies[key] = {'matched': top(p, budget), 'rare': top(p, ceil(0.05 * n))}
            report['policies'] = policies
        out: Record = {
            'n': n,
            'active': len(live),
            'guard': evaluate_group(truth, guard),
            'gate_ceiling': evaluate_group(truth, all_signals),
            'move_events': int(truth.decision.ne(0).sum()),
            'joint_events': int(truth.joint.ne(0).sum()),
            'turn_events': int(truth.turn.ne(0).sum()),
        }
        for key in METHODS:
            p = scores[key].to_numpy()
            data: Record = {}
            for task in ('decision', 'joint'):
                ok = truth[task].to_numpy()[idx] == side
                data[task + '_ap_active'] = float(average_precision_score(ok, p))
                if (task == 'decision' and key in ('move', 'old_side')) or (
                    task == 'joint' and key in ('joint', 'joint_tf')
                ):
                    data[task + '_brier_active'] = float(np.mean((ok - p) ** 2))
            for name, cut in policies[key].items():
                if cut is None:
                    raise ValueError('unreachable_budget')
                pred = issue(idx, side, p >= cut, n)
                data[name] = evaluate_group(truth, pred)
                if split == 'test':
                    data[name]['by_day'] = {}
                    for day in partitions(fold)[split]:
                        mask = truth.day.to_numpy() == day
                        item = evaluate_group(truth.loc[mask], pred[mask])
                        data[name]['by_day'][str(day)] = {
                            k: {
                                j: item[k][j]
                                for j in ('alarms', 'hits', 'precision_events', 'coverage', 'opposite')
                            }
                            for k in ('move', 'joint')
                        }
            out[key] = data
        if split == 'tune':
            report['selected'] = max(('joint', 'joint_tf'), key=lambda k: out[k]['joint_ap_active'])
        report[split] = out
        print(fold, split, n, report['selected'], flush=True)
    return report


if __name__ == '__main__':
    RESULT.mkdir(exist_ok=True, parents=True)
    save(RESULT / 'selective.json', {fold: run(fold) for fold in FOLDS})
