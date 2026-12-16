"""Delayed Decision on frozen short-stack inputs. Run python -m lab21.decision_delay.

Requires the research cache from audit_rd.py and tf_stack_data.py. Outputs
aggregate October diagnostics and validation-selected experimental weights.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from audit_rd import WORK as RAW
from continuous_data import midnight
from labels_v1 import ATR_PERIOD, DAY_MS, HISTORY
from labels_v1 import MINUTE_MS as M
from prepare import OUT, save
from tf_bars import DEST, SHORT, TF
from tf_combine import combine, decision_stats, inputs, load, neutral_weight
from tf_local import verified
from tf_stack_data import partitions

Float = NDArray[np.float64]
Labels = NDArray[np.int8]
Record = dict[str, Any]
COLS = inputs('multi')
FUTURE = 10
TARGETS = ('d0', 'd4', 'd5', 'slope4')
PRIMARY = ('direct4', 'two_stage4')
OUTPUT = OUT / 'lab21' / 'decision_delay.json'


def classify(move: Float, scale: Float) -> Labels:
    return np.where(move >= scale, 1, np.where(move <= -scale, -1, 0)).astype('int8')


def targets(raw: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """Match exact (symbol, minute) keys inside this split only. No gap filling."""
    bars = raw.sort_values(['symbol', 'timestamp'], ignore_index=True)
    symbols = bars.symbol.to_numpy()
    ts = bars.timestamp.to_numpy()
    ix = pd.MultiIndex.from_arrays([symbols, ts]).get_indexer(
        pd.MultiIndex.from_frame(keys[['symbol', 'ts']])
    )
    if (ix < 0).any() or (ts % M != 0).any():
        raise ValueError('missing or off-grid anchor')
    runs = np.r_[0, np.cumsum((symbols[1:] != symbols[:-1]) | (np.diff(ts) != M))]
    selected = np.flatnonzero((ix >= HISTORY - 1) & (ix + FUTURE < len(bars)))
    i = ix[selected]
    selected = selected[runs[i - HISTORY + 1] == runs[i + FUTURE]]
    i = ix[selected]
    h, low, c = bars[['high', 'low', 'close']].to_numpy(float).T
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(low[1:], c[:-1])
    atr = sliding_window_view(tr, ATR_PERIOD).mean(axis=1)[i - ATR_PERIOD - 1]
    if not np.all(atr > 0):
        raise ValueError('nonpositive ATR in cached Decision inputs')
    moves = {f'd{d}': c[i + d + 5] - c[i + d] for d in (0, 4, 5)}
    # Five times the OLS slope on six equally spaced closes t+4..t+9.
    moves['slope4'] = (5 * moves['d4'] + 3 * (c[i + 8] - c[i + 5]) + (c[i + 7] - c[i + 6])) / 7
    return pd.DataFrame(
        {
            **{key: classify(move, atr) for key, move in moves.items()},
            'momentum': (c[i] - c[i - 5]) / atr,
        },
        index=selected,
    )


def panel(fold: str, split: str) -> tuple[pd.DataFrame, Record]:
    days = partitions(fold)[split]
    data = load(fold, split, 'short')
    if not data.ts.is_monotonic_increasing or data.duplicated(['symbol', 'ts']).any():
        raise ValueError('unordered or duplicate cache keys')
    if not (data.issued == data.ts + M).all():
        raise ValueError('unexpected issue time')
    for size, n in SHORT.items():
        step = size * M
        avail = data[TF[size] + '_available']
        if (
            not (avail == data.issued // step * step).all()
            or (avail - n * step < data.issued - HISTORY * M).any()
        ):
            raise ValueError('higher timeframe outside 64 closed minutes')
    raw = pd.concat(
        [
            pd.read_pickle(RAW / f'raw_{day}.pkl')[['symbol', 'timestamp', 'high', 'low', 'close']]
            for day in days
        ],
        ignore_index=True,
    )
    if not raw.timestamp.between(midnight(days[0]), midnight(days[-1]) + DAY_MS - 1).all():
        raise ValueError('cross-split label context')
    labels = targets(raw, data)
    np.testing.assert_array_equal(labels.d0, data.decision.iloc[labels.index])
    df = data.loc[labels.index, [*COLS, 'day', 'ts']].join(labels).reset_index(drop=True)
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError('non-finite sample')
    return df, {
        'days': days,
        'input': len(data),
        'n': len(df),
        'excluded_additional_support': len(data) - len(df),
    }


@dataclass
class Model:
    net: CatBoostClassifier
    sign: CatBoostClassifier | None = None

    def predict(self, x: pd.DataFrame) -> Float:
        if list(x) != COLS or not np.isfinite(x.to_numpy()).all():
            raise ValueError('invalid Decision features')
        p = self.net.predict_proba(x, thread_count=2)
        if self.sign is None:
            return p
        up = self.sign.predict_proba(x, thread_count=2)[:, 1]
        return np.column_stack((p[:, 1] * (1 - up), p[:, 0], p[:, 1] * up))


def save_selected(fold: str, selected: str, model: Model) -> Record:
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    weights = {}
    for key, head in [('net', model.net), ('sign', model.sign)]:
        if head is not None:
            path = OUTPUT.parent / f'{fold}_{selected}_{key}.cbm'
            head.save_model(str(path))
            weights[key] = {'file': path.name, 'sha256': sha256(path.read_bytes()).hexdigest()}
    return weights


def load_selected(fold: str = 'late') -> tuple[Model, Record]:
    """Use p = model.predict(x[COLS]), then combine(p, policy['weight']) for -1, 0, +1."""
    data = json.loads(OUTPUT.read_text())['folds'][fold]
    key = data['selected']
    if key not in PRIMARY:
        raise ValueError('unknown delayed Decision model')
    heads = {}
    for name in ('net', 'sign') if key == 'two_stage4' else ('net',):
        entry = data['weights'][name]
        head = verified(OUTPUT.parent / entry['file'], entry['sha256'])
        labels = [0, 1] if key == 'two_stage4' else [-1, 0, 1]
        if head.feature_names_ != COLS or head.classes_.tolist() != labels:
            raise ValueError('unexpected Decision model schema')
        heads[name] = head
    return Model(heads['net'], heads.get('sign')), data['validation'][key]


def fit(x: pd.DataFrame, y: Labels, binary: bool = False) -> CatBoostClassifier:
    # Same capacity, input columns, temporal row order and objective family as tf_combine.
    model = CatBoostClassifier(
        iterations=65,
        depth=5,
        learning_rate=0.15,
        border_count=64,
        has_time=True,
        loss_function='Logloss' if binary else 'MultiClass',
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y)
    np.testing.assert_array_equal(model.classes_, [0, 1] if binary else [-1, 0, 1])
    return model


def train(fold: str, df: pd.DataFrame) -> dict[str, Model]:
    meta = json.loads((DEST / f'{fold}_short_combined.json').read_text())['decision']['multi']
    legacy = verified(DEST / f'{fold}_short_multi_decision.cbm', meta['sha256'])
    x = df[COLS]
    y = df.d4.to_numpy()
    active = y != 0
    return {
        'legacy0': Model(legacy),
        'direct4': Model(fit(x, y)),
        'two_stage4': Model(
            fit(x, active.astype('int8'), binary=True),
            fit(x.loc[active], (y[active] > 0).astype('int8'), binary=True),
        ),
        'slope4': Model(fit(x, df.slope4.to_numpy())),
    }


def calls(y: Labels, pred: Labels) -> Record:
    stats = decision_stats(y, pred)
    return {
        'macro_f1': stats['macro_f1'],
        'coverage': stats['alarms'] / len(y),
        'sell_share_of_calls': float((pred[pred != 0] < 0).mean()) if stats['alarms'] else None,
        'precision': stats['precision_events'],
        'recall': stats['recall_events'],
        'event_f1': stats['event_f1'],
        'opposite_per_call': stats['opposite'] / stats['alarms'] if stats['alarms'] else None,
    }


def tune(fold: str, df: pd.DataFrame, models: dict[str, Model]) -> tuple[Record, str]:
    result = {}
    for name, model in models.items():
        p = model.predict(df[COLS])
        key = 'slope4' if name == 'slope4' else 'd4'
        if name == 'legacy0':
            # Keep even the historical d=0 operating points unchanged.
            config = json.loads((DEST / f'{fold}_short_combined.json').read_text())
            budget = json.loads((DEST / f'{fold}_short_budget.json').read_text())
            weight = config['decision']['multi']['weight']
            cut = budget['multi']['0.05']['cut']
        else:
            weight = neutral_weight(df[key].to_numpy(), p)
            cut = float(np.quantile(np.maximum(p[:, 0], p[:, 2]), 0.95))
        result[name] = {
            'target': 'd0' if name == 'legacy0' else key,
            'weight': weight,
            'rare_cut': cut,
            'on_d4': calls(df.d4.to_numpy(), combine(p, weight)),
        }
    selected = max(PRIMARY, key=lambda k: result[k]['on_d4']['macro_f1'])
    return result, selected


def calibration(y: NDArray[np.bool_], p: Float, prior: float) -> Record:
    """Raw (unweighted) binary probabilities. Equal-width ECE with ten bins."""
    b = np.minimum((10 * p).astype(int), 9)
    obs = float(y.mean())
    brier = float(np.mean((y - p) ** 2))
    ref = obs * (1 - prior) ** 2 + (1 - obs) * prior**2
    return {
        'auc': float(roc_auc_score(y, p)),
        'observed': obs,
        'mean_p': float(p.mean()),
        'brier': brier,
        'skill_vs_fit_prior': 1 - brier / ref,
        'ece10': float(np.abs(np.bincount(b, weights=y - p)).sum() / len(y)),
    }


def base_rates(y: Labels) -> tuple[float, float]:
    return float((y != 0).mean()), float((y[y != 0] > 0).mean())


def evaluate(y: Labels, p: Float, policy: Record, prior: tuple[float, float]) -> Record:
    move = p[:, 0] + p[:, 2]
    active = y != 0
    side = p[active, 2] / move[active]
    rare = np.maximum(p[:, 0], p[:, 2]) >= policy['rare_cut']
    sign = np.where(p[:, 2] > p[:, 0], 1, -1)
    return {
        **calls(y, combine(p, policy['weight'])),
        'move': calibration(active, move, prior[0]),
        'up_given_move': {
            **calibration(y[active] > 0, side, prior[1]),
            'accuracy': float(np.mean((side > 0.5) == (y[active] > 0))),
        },
        'rare': {
            'coverage': float(rare.mean()),
            'precision': float((sign[rare] == y[rare]).mean()),
            'opposite': float((sign[rare] == -y[rare]).mean()),
            'accuracy_given_move': float((sign[rare & active] == y[rare & active]).mean()),
        },
    }


def daily(df: pd.DataFrame, p: Float, policy: Record) -> Record:
    values = {}
    for day, part in df.groupby('day'):
        y = part.d4.to_numpy()
        prob = p[part.index]
        move = prob[:, 0] + prob[:, 2]
        active = y != 0
        m = calls(y, combine(prob, policy['weight']))
        values[str(day)] = {
            'n': len(part),
            'macro_f1': m['macro_f1'],
            'precision': m['precision'],
            'move_auc': float(roc_auc_score(active, move)),
            'sign_auc': float(roc_auc_score(y[active] > 0, prob[active, 2] / move[active])),
        }
    return values


def run(fold: str) -> Record:
    fit_df, fit_info = panel(fold, 'fit')
    train_end = fit_df.ts.max() + FUTURE * M
    prior = {key: base_rates(fit_df[key].to_numpy()) for key in TARGETS}
    print(fold, 'fit', fit_info, flush=True)
    models = train(fold, fit_df)
    del fit_df
    val, tune_info = panel(fold, 'tune')
    if train_end >= val.ts.min() - (HISTORY - 1) * M:
        raise ValueError('fit/tune overlap')
    policy, selected = tune(fold, val, models)
    weights = save_selected(fold, selected, models[selected])
    tune_end = val.ts.max() + FUTURE * M
    del val
    print(fold, 'selected', selected, 'on validation', flush=True)
    test, test_info = panel(fold, 'test')
    if tune_end >= test.ts.min() - (HISTORY - 1) * M:
        raise ValueError('tune/test overlap')
    scores: Record = {key: {} for key in TARGETS}
    by_day = {}
    m = test.momentum.to_numpy()
    for key in TARGETS:
        y = test[key].to_numpy()
        a = y != 0
        scores[key]['momentum5'] = {
            **calls(y, classify(m, np.ones_like(m))),
            'move_auc': float(roc_auc_score(a, abs(m))),
            'sign_auc': float(roc_auc_score(y[a] > 0, m[a])),
        }
    for name, model in models.items():
        p = model.predict(test[COLS])
        for key in TARGETS:
            if key in ('d0', 'd5') and name not in ('legacy0', selected):
                continue
            if key == 'slope4' and name not in ('slope4', selected):
                continue
            scores[key][name] = evaluate(test[key].to_numpy(), p, policy[name], prior[key])
        if name in ('legacy0', selected):
            by_day[name] = daily(test, p, policy[name])
        print(fold, name, 'd4 macro F1', scores['d4'][name]['macro_f1'], flush=True)
    return {
        'splits': {'fit': fit_info, 'tune': tune_info, 'test': test_info},
        'fit_priors_move_and_conditional_up': prior,
        'validation': policy,
        'selected': selected,
        'weights': weights,
        'test': scores,
        'daily_d4': by_day,
    }


def main() -> None:
    result = {
        'protocol': {
            'period': 'Previously studied October 2026 UTC folds, not an independent holdout.',
            'input': COLS,
            'support': '64 closed bars through t. Short higher intervals close by t. No RD.',
            'target': 'Sign of close[t+d+5]-close[t+d] if abs(move) >= mean TR over t-30 to t-1, else 0.',
            'slope4': 'Five times OLS slope of six closes from t+4 through t+9. Same ATR deadband.',
            'purge': 'All new fits and all paired scores require t-63 through t+10 in one run within split.',
            'legacy0': 'Frozen short multi Decision and its original d0 operating points on t-63 through t+5.',
            'momentum5': 'Sign of close[t]-close[t-5] with the same prior ATR deadband.',
            'selection': 'Best tune macro F1 on d4 among direct4 and two_stage4. No adaptation on test.',
            'two_stage4': 'Independent classifiers for movement and conditional sign. Joint probabilities by product.',
            'policies': 'Neutral class weight maximizes tune macro F1. Rare cut is validation q95 of max side p.',
            'metrics': 'Coverage and precision for non-neutral calls. Hits require exact signed target.',
            'calibration': 'Unweighted movement and conditional up probabilities. Brier skill vs target fit prior.',
            'scope': 'Final historical closes. Integer delays from nominal close, no financial simulation.',
        },
        'folds': {fold: run(fold) for fold in ('early', 'late')},
    }
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    save(OUTPUT, result)


if __name__ == '__main__':
    main()
