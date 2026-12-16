"""Frozen 1m models. Only the two October validation intervals enter this study."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from aligned_features import oriented
from continuous_data import FUTURE, PAST, day_frame, midnight
from ds64 import DSModel
from fit_continuous import design
from lab21.path import RESULT
from lab21.selective import oriented_meta, target
from labels_v1 import DAY_MS, MINUTE_MS
from market_study import FOLDS
from prepare import OUT
from tf_stack_data import partitions
from threshold_study.blocks import Float, Int, moving_blocks

DEST = OUT / 'threshold_study'
Record = dict[str, Any]
DIR = ['direction0', 'direction1', 'direction2']


def data(fold: str, turn: DSModel, direction: DSModel) -> pd.DataFrame:
    days = FOLDS[fold]['validation']
    parts = []
    for day in days:
        raw = day_frame(day, days)
        x, _ = design(raw, direction.name)
        if list(x) != direction.model.feature_names_:
            raise ValueError('direction_schema')
        r = raw[['symbol', 'ts', 'direction', 'side', 'turn']].copy()
        r[DIR] = direction.model.predict_proba(x, thread_count=2)
        candidate = r.side.ne(0)
        r['p_turn'] = 0.0
        r.loc[candidate, 'p_turn'] = turn.model.predict_proba(oriented(raw[candidate]), thread_count=2)[
            :, 1
        ]
        if not r.turn.ne(9).equals(raw.scale.gt(0)) or not (r.turn.isin([0, 9]) | r.turn.eq(r.side)).all():
            raise ValueError('turn_gate')
        move = raw.next_5 - raw.close
        y = np.where(move >= raw.scale, 1, np.where(move <= -raw.scale, -1, 0)).astype('int8')
        r['joint'] = target(y, r.turn.to_numpy())
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def exact_cut(valid: pd.DataFrame) -> float:
    """Maximise signed event F1 over complete score ties. Prefer fewer alerts on equality."""
    candidates = valid[valid.side.ne(0)]
    events = int(valid.turn.ne(0).sum())
    if not events or candidates.empty or not valid.turn.isin([-1, 0, 1]).all():
        raise ValueError('invalid turn validation set')
    scores = candidates.p_turn.to_numpy()
    hit = candidates.turn.eq(candidates.side).to_numpy()
    idx = np.argsort(-scores)
    p = scores[idx]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    f1 = 2 * hit[idx].cumsum()[ends] / (events + ends + 1)
    return float(p[ends[f1.argmax()]])


def turn_metrics(df: pd.DataFrame, cut: float) -> Record:
    call = df.side.ne(0) & df.p_turn.ge(cut)
    truth = df.turn.ne(0)
    tp = int((call & df.side.eq(df.turn)).sum())
    alarms, events = int(call.sum()), int(truth.sum())
    return {
        'cut': cut,
        'windows': len(df),
        'alarms': alarms,
        'events': events,
        'hits': tp,
        'precision': tp / alarms,
        'recall': tp / events,
        'f1': 2 * tp / (events + alarms),
        'false_per_1000': (alarms - tp) * 1000 / len(df),
    }


def decision_scores(fold: str, live: pd.DataFrame) -> pd.DataFrame:
    path = RESULT / f'{fold}_select_joint.cbm'
    spec = json.loads((RESULT / 'selective.json').read_text())[fold]['heads']['joint']
    model = CatBoostClassifier().load_model(str(path))
    x = oriented_meta(live, False)
    if sha256(path.read_bytes()).hexdigest() != spec['sha256'] or model.feature_names_ != list(x):
        raise ValueError('decision_model')
    return pd.DataFrame(
        {
            'joint': model.predict_proba(x, thread_count=2)[:, 1],
            'product': live.p_turn * x.direction_agree,
            'counter': live.p_turn * x.direction_oppose,
            'turn_only': live.p_turn,
        },
        index=live.index,
    )


def temperature_fit(p: Float, y: Int) -> float:
    logits = np.log(np.clip(p, 1e-15, 1))
    rows = np.arange(len(y))
    result = minimize_scalar(
        lambda t: -log_softmax(logits / t, axis=1)[rows, y].mean(), method='bounded', bounds=(0.25, 4.0)
    )
    if not result.success:
        raise ValueError('temperature_fit')
    return float(result.x)


def reliability(p: Float, y: Int) -> Record:
    """Binary reliability on the positive event. Direction uses classwise ECE."""
    one = np.eye(p.shape[1])[y]
    bins: list[Record] = []
    errors = []
    for i in [1] if p.shape[1] == 2 else range(3):
        group = np.minimum((p[:, i] * 20).astype(int), 19)
        count = np.bincount(group, minlength=20)
        pred = np.bincount(group, weights=p[:, i], minlength=20)
        obs = np.bincount(group, weights=one[:, i], minlength=20)
        errors.append(float(abs(pred - obs).sum() / len(y)))
        for j in np.flatnonzero(count):
            bins.append(
                {
                    'label': i,
                    'bin': int(j),
                    'n': int(count[j]),
                    'mean': float(pred[j] / count[j]),
                    'rate': float(obs[j] / count[j]),
                }
            )
    return {
        'log_loss': float(-np.log(p[np.arange(len(y)), y].clip(1e-15)).mean()),
        'brier': float(((p - one) ** 2).sum(axis=1).mean() / (2 if p.shape[1] == 2 else 1)),
        'ece': float(np.mean(errors)),
        'bins': bins,
    }


def calibration(p: Float, y: Int, timestamps: Int, boundary: int) -> Record:
    # Both 64-bar inputs and five-minute label horizons must fit their own subperiod.
    fit = timestamps + FUTURE < boundary
    check = timestamps - PAST >= boundary
    temp = temperature_fit(p[fit], y[fit])
    q = p[check]
    scaled = np.exp(log_softmax(np.log(q.clip(1e-15)) / temp, axis=1))
    # Positive paired gain means smaller log loss after scaling. Pool whole market minutes.
    truth = y[check]
    rows = np.arange(len(truth))
    delta = np.log(scaled[rows, truth]) - np.log(q[rows, truth].clip(1e-15))
    minute = (timestamps[check] - timestamps[check].min()) // MINUTE_MS
    totals = np.bincount(minute)
    weights = moving_blocks(len(totals), 120, np.random.default_rng(20261336))
    gains = (weights @ np.bincount(minute, weights=delta)) / (weights @ totals)
    return {
        'gain_lower_120': float(np.quantile(gains, 0.05)),
        'n_fit': int(fit.sum()),
        'n_check': int(check.sum()),
        'boundary_ms': boundary,
        'temperature': temp,
        'raw': reliability(q, y[check]),
        'scaled': reliability(scaled, y[check]),
    }


def binary(p: pd.Series) -> Float:
    return np.column_stack((1 - p, p))


def validation(fold: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Record]:
    turn = DSModel('turn', fold=fold, aligned=True)
    direction = DSModel('direction', fold=fold)
    days = partitions(fold)
    df = data(fold, turn, direction)
    ts = df.ts.to_numpy()
    valid = df[df.turn.ne(9)]
    c = valid[valid.side.ne(0)]
    cut = exact_cut(valid)
    start = midnight(days['tune'][0])
    stop = midnight(days['tune'][-1]) + DAY_MS
    tune = valid[(valid.ts >= start + PAST) & (valid.ts < stop - FUTURE)].copy()
    tune['minute'] = (tune.ts - start - PAST) // MINUTE_MS
    if tune.duplicated(['symbol', 'ts']).any():
        raise ValueError('duplicate')
    live = tune[tune.side.ne(0) & tune.p_turn.ge(cut)]
    scores = decision_scores(fold, live)
    all_candidates = tune[tune.side.ne(0)]
    candidate_score = decision_scores(fold, all_candidates).joint
    np.testing.assert_allclose(candidate_score.loc[live.index], scores.joint, rtol=0, atol=1e-12)
    # Decision already learned from 'fit'. Use two disjoint halves of 'tune' for its diagnostic.
    cal = {
        'direction': calibration(df[DIR].to_numpy(), df.direction.to_numpy(dtype='int64') + 1, ts, start),
        'turn': calibration(binary(c.p_turn), c.turn.ne(0).to_numpy(dtype='int64'), c.ts.to_numpy(), start),
        'all_candidates': calibration(
            binary(candidate_score),
            all_candidates.joint.eq(all_candidates.side).to_numpy(dtype='int64'),
            all_candidates.ts.to_numpy(),
            (start + stop) // 2,
        ),
        'decision': calibration(
            binary(scores.joint),
            live.joint.eq(live.side).to_numpy(dtype='int64'),
            live.ts.to_numpy(),
            (start + stop) // 2,
        ),
    }
    out = {
        'validation': FOLDS[fold]['validation'],
        'tune': days['tune'],
        'turn_version': turn.version,
        'direction_version': direction.version,
        'previous': turn_metrics(valid, turn.policy['cut']),
        'optimum': turn_metrics(valid, cut),
        'calibration': cal,
        'minutes': (stop - start - PAST - FUTURE) // MINUTE_MS,
        'windows': len(tune),
        'symbols': int(tune.symbol.nunique()),
        'live': len(live),
        'events': int(tune.joint.ne(0).sum()),
    }
    return tune, live, scores, out
