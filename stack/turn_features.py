"""Causal 53-feature design and five within-window proxies for Turn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.typing import NDArray

from features import Float, _computed, ratio, rolling
from features import lag as shift
from signals64 import extra

Ints = NDArray[np.int64]
X = NDArray[np.float32]
BASE = [
    'atr_pct',
    'body',
    'range',
    'upper',
    'lower',
    'volume_ratio',
    'zero_volume',
    'flat_returns',
    'mom_1',
    'mom_2',
    'mom_3',
    'mom_5',
    'mom_10',
    'mom_20',
    'mom_60',
    'from_low_5',
    'from_high_5',
    'eff_5',
    'eff_10',
    'slope_6',
    'r2_6',
    'slope_11',
    'r2_11',
    'side',
    'v_recent',
    'v_jump',
    's_loc',
    's_step',
    's_accel',
    's_ties',
    's_age_min',
    's_age_max',
    's_micro',
    'v_flow5',
    'v_conc5',
    's_span5',
    's_flat5',
]
SHAPE = [
    'body',
    'mom_1',
    'mom_2',
    'mom_3',
    'mom_5',
    'mom_10',
    'mom_20',
    'mom_60',
    'eff_5',
    'eff_10',
    'slope_6',
    'slope_11',
    's_loc',
    's_accel',
    'v_flow5',
]


def recent(b: pd.DataFrame, end: Ints) -> pd.DataFrame:
    c, h, l = b[['close', 'high', 'low']].to_numpy(float).T
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])
    d = {}
    for lag in [1, 2, 3]:
        anchor = end - lag
        start = c[anchor]
        scale = tr[anchor[:, None] - np.arange(31, 1, -1)].mean(axis=1)
        left = c[anchor[:, None] - np.arange(1, 6)]
        lo, hi = left.min(axis=1), left.max(axis=1)
        up = (start <= lo) & (hi - start >= 0.65 * scale)
        down = (start >= hi) & (start - lo >= 0.65 * scale)
        sign = (up.astype('int8') - down.astype('int8')) * (scale > 0)
        move = (c[anchor[:, None] + np.arange(1, lag + 1)] - start[:, None]) * sign[:, None]
        d[f'cand{lag}'] = sign
        d[f'live{lag}'] = sign * (move.min(axis=1) > 0)
        d[f'gap{lag}'] = ratio(c[end] - start, scale)
        d[f'left{lag}'] = ratio(hi - lo, scale)
        if lag > 1:
            d[f'low{lag}'] = ratio(move.min(axis=1), scale)
            d[f'high{lag}'] = ratio(move.max(axis=1), scale)
    return pd.DataFrame(d, dtype='float32')


def align(x: X, names: list[str]) -> X:
    a = x.copy()
    s = x[:, names.index('side')]
    for key in SHAPE + [f'{k}{i}' for k in ['gap', 'cand', 'live'] for i in (1, 2, 3)]:
        a[:, names.index(key)] *= s
    for k, l, sign in [
        ('upper', 'lower', 1),
        ('from_high_5', 'from_low_5', -1),
        ('s_age_min', 's_age_max', 1),
    ]:
        i, j = names.index(k), names.index(l)
        a[:, i] = np.where(s > 0, x[:, i], sign * x[:, j])
        a[:, j] = np.where(s > 0, x[:, j], sign * x[:, i])
    return a


class Heads:
    models: list[CatBoostClassifier]
    weight: float

    def four(self, b: pd.DataFrame, end: Ints) -> Float:
        assert (end >= 63).all()
        # Current head keeps 63 differences. Older estimates share one 60-difference proxy.
        idx = end[:, None] - np.arange(4)
        needed = np.unique(idx)
        x = pd.concat(
            [_computed(b, 0).iloc[needed].astype('float32'), extra(b, use_rd=False).iloc[needed]], axis=1
        )
        x = pd.concat([x[BASE].reset_index(drop=True), recent(b, needed)], axis=1)
        side = x.side.to_numpy()
        take = side != 0
        pos = needed[take]
        x = x.loc[take].copy()

        def score(frame: pd.DataFrame) -> Float:
            if not len(frame):
                return np.zeros(0)
            if not np.isfinite(frame.to_numpy()).all():
                raise ValueError('nonfinite proxy')
            assert all(m.feature_names_ == list(frame) for m in self.models)
            p, u, q = [m.predict_proba(frame, thread_count=4)[:, 1] for m in self.models]
            sign = frame.side.to_numpy()
            return np.where(
                np.where(u > 0.5, 1, -1) == sign, sign * (p * np.maximum(u, 1 - u) + self.weight * q), 0.0
            )

        h, l, c = b[['high', 'low', 'close']].to_numpy(float).T
        tr = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])
        scale = tr[pos[:, None] - np.arange(31, 1, -1)].mean(axis=1)
        diff = np.abs(np.diff(c))
        diff[diff == 0] = np.inf
        st = diff[pos[:, None] - np.arange(1, 61)].min(axis=1)
        step = ratio(np.where(np.isfinite(st), st, 0), scale).astype('float32')
        original = x.s_step.to_numpy().copy()
        x['s_step'] = step
        v = np.zeros(len(b))
        v[pos] = score(x)
        out = v[idx]
        # Only current anchors have their full lookback, never use 63 changes in lagged scores.
        changed = (step != original) & np.isin(pos, end)
        x['s_step'] = original
        v[pos[changed]] = score(x.loc[changed])
        out[:, 0] = v[end]
        return out


def compute(b: pd.DataFrame, end: NDArray[np.int64], m: Heads) -> NDArray[np.float32]:
    assert end.min() >= 63
    side = extra(b, use_rd=False)
    idx = end[:, None] - np.arange(1, 6)
    sign = side.side.to_numpy()[end]
    assert np.all(abs(sign) == 1)
    close = b.close.to_numpy(float)
    base = _computed(b, 0)
    price = close[end]
    scale = base.atr_pct.to_numpy()[end] * price
    extension = (price[:, None] - close[idx]) * sign[:, None] / scale[:, None]
    valid = side.side.to_numpy()[idx] == sign[:, None]
    pos = np.unique(idx[:, 3:][valid[:, 3:]])
    result = np.zeros(len(b))
    if len(pos):
        x = pd.concat([base.iloc[pos].astype('float32'), side.iloc[pos]], axis=1)
        x = pd.concat([x[BASE].reset_index(drop=True), recent(b, pos)], axis=1)
        log = np.log(close)
        prev = shift(close, 1)
        high = b.high.to_numpy(float)
        low = b.low.to_numpy(float)
        den = rolling(shift(np.log(np.maximum(prev, high)) - np.log(np.minimum(prev, low)), 1), 30).mean(
            axis=1
        )
        x['mom_60'] = ratio(log[pos] - log[pos - 58], den[pos]).astype('float32')
        diff = np.abs(np.diff(close))
        diff[diff == 0] = np.inf
        step = diff[pos[:, None] - np.arange(1, 59)].min(1)
        x['s_step'] = ratio(
            np.where(np.isfinite(step), step, 0), base.atr_pct.to_numpy()[pos] * close[pos]
        ).astype('float32')
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError('nonfinite proxy')
        p, u, q = [model.predict_proba(x, thread_count=3)[:, 1] for model in m.models]
        result[pos] = np.where(
            np.where(u > 0.5, 1, -1) == x.side.to_numpy(), p * np.maximum(u, 1 - u) + m.weight * q, 0.0
        )
    return np.c_[result[idx[:, 3:]] * valid[:, 3:], np.clip(-extension, 0, 3) / 3].astype('float32')
