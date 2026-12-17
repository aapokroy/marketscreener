"""Frozen Turn estimator. The score does not depend on the requested operating point."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.typing import NDArray

from features import Float
from stack.turn_features import Heads, align, compute

DEFAULT = Path(__file__).resolve().parents[1] / 'experiment/turn_range/bundle'
BUDGET = 5.0
BALANCE_CUT = 0.22031776786204213


def combine(raw: Float, cuts: Float, left: int, right: int, weight: float, lock: bool) -> Float:
    if not lock:
        raise ValueError('expected fixed buckets')
    low, base, high = raw
    near, far = cuts[1, [left, right]]
    top = (1 - weight) * base + weight * low
    bottom = (1 - weight) * base + weight * high
    return np.where(
        base >= near,
        2 + top / (1 + top),
        np.where(base < far, 0.01 + 0.98 * bottom / (1 + bottom), 1 + (base - far) / (near - far)),
    )


class LocalHeads(Heads):
    def __init__(self, models: list[CatBoostClassifier], weight: float) -> None:
        self.models = models
        self.weight = weight


def rank(v: Float, h: Float, p: dict[str, float]) -> Float:
    spec = h[:, 1] + p['group_mix'] * (h[:, 2] - h[:, 1])
    model = h[:, 0] + p['specialist'] * (spec - h[:, 0])
    s = v[:, 0] + p['mix'] * (model - v[:, 0])
    s += p['event'] * (h[:, 3] - s)
    mult = (
        1
        + p['atr'] * v[:, 4]
        + p['flat'] * v[:, 5]
        + p['adj'] * v[:, 6]
        + p['step'] * v[:, 17]
        + p['risk'] * h[:, 4]
    )
    w = np.power(p['decay'], np.arange(5))
    w[3:] *= p['tail']
    z = v[:, [1, 2, 3, 10, 11]]
    a = (
        w
        / (1 + np.exp((p['center'] - z.clip(0)) * np.exp(-p['log_temp'])))
        / (1 + p['reset'] * v[:, 12:17])
    )
    a[z <= 0] = 0
    peak = a.max(1)
    pressure = peak + p['cluster'] * (1 - np.prod(1 - a, axis=1) - peak)
    q = s * (1 - p['strength'] * pressure) / np.maximum(0.25, mult)
    return np.where(q < 1e-10, 0, q)


class Turn:
    def __init__(self, folder: Path = DEFAULT) -> None:
        payload = (folder / 'family.json').read_bytes()
        digest = sha256(payload)
        self.cfg = json.loads(payload)
        self.knots = np.asarray(self.cfg['budget'])
        self.cuts = np.asarray(self.cfg['threshold'])
        if not (
            np.isfinite(self.cuts).all()
            and (self.cuts > 0).all()
            and (np.diff(self.cuts) <= 0).all()
            and self.knots[0] == 1
            and self.knots[-1] == 10
            and (np.diff(self.knots) > 0).all()
            and self.cuts.shape == self.knots.shape
        ):
            raise ValueError('invalid calibration')

        def load(k: str) -> CatBoostClassifier:
            path = folder / (k + '.cbm')
            digest.update(path.read_bytes())
            return CatBoostClassifier().load_model(str(path))

        self.old = LocalHeads([load(k) for k in ['event', 'sign', 'large']], self.cfg['weight'])
        self.primary = load('primary')
        self.dm = [load(f'dm{i}') for i in range(8)]
        self.version = 'turn-range/' + digest.hexdigest()[:16]

    def cut(self, fp_hour: float) -> float:
        if not 1 <= fp_hour <= 10:
            raise ValueError('fp_hour must be in [1, 10]')
        return float(np.interp(fp_hour, self.knots, self.cuts))

    def score(self, block: pd.DataFrame, end: NDArray[np.int64], frame: pd.DataFrame) -> pd.DataFrame:
        """Call only on validated anchors, with 63 contiguous preceding minutes per row."""
        if list(frame) != self.old.models[0].feature_names_ or len(frame) != len(end):
            raise ValueError('invalid turn design')
        active = frame.side.ne(0).to_numpy()
        result = pd.DataFrame(
            {
                'side': frame.side.to_numpy('int8'),
                'score': np.zeros(len(frame)),
                'balance': np.zeros(len(frame)),
                'event': np.zeros(len(frame)),
                'up': np.zeros(len(frame)),
                'initial': np.zeros(len(frame)),
            }
        )
        if not active.any():
            return result
        end = end[active]
        x = frame.loc[active]
        data = x.to_numpy('float32')
        aligned = align(data, list(x))
        s = np.stack(
            [
                m.predict_proba(aligned, thread_count=2)[:, 1] / n
                for m, n in zip(self.dm, self.cfg['norm'], strict=True)
            ]
        )
        h = np.column_stack(
            [
                self.primary.predict_proba(data, thread_count=2)[:, 1] / self.cfg['primary_norm'],
                s[:3].mean(0),
                s[3:6].mean(0),
                s[6],
                np.clip(s[7] - 1, -0.8, 1),
            ]
        )
        v = np.zeros((len(x), 18))
        history = self.old.four(block, end)
        v[:, :4] = history * x.side.to_numpy()[:, None] / self.cfg['anchor']
        # Balance uses the three preceding scores matching the current sign.
        prev = v[:, 1:4]
        cost = np.where(prev > 0, 1 / (1 + np.exp((0.5 - prev) / 0.6)), 0.0)
        initial = abs(history[:, 0])
        result.loc[active, 'initial'] = initial
        result.loc[active, 'balance'] = initial * (1 - 0.7 * (cost * (0.85 ** np.arange(3))).max(1))
        result.loc[active, 'event'] = self.old.models[0].predict_proba(x, thread_count=2)[:, 1]
        result.loc[active, 'up'] = self.old.models[1].predict_proba(x, thread_count=2)[:, 1]
        v[:, 4] = np.clip(np.log(np.maximum(x.atr_pct.to_numpy(), 1e-7) / 0.0012), -1, 1)
        v[:, 5] = x.flat_returns.to_numpy() - 0.4
        v[:, 6] = x.side == x.cand1
        lagged = compute(block, end, self.old)
        lagged[:, :2] /= self.cfg['anchor']
        v[:, 10:17] = lagged
        v[:, 17] = np.clip(np.log1p(x.s_step.to_numpy()) - 0.22, -0.22, 1)
        raw = np.stack([rank(v, h, p) for p in self.cfg['coefficients']])
        q = raw[0] if len(raw) == 1 else combine(raw, np.array(self.cfg['cuts']), *self.cfg['mix'])
        if not np.isfinite(q).all():
            raise ValueError('invalid score')
        result.loc[active, 'score'] = q
        return result
