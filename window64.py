"""Single-request scoring on verified closed minutes. No per-symbol state."""

from __future__ import annotations

from collections.abc import Sequence
import json
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from features import inside_window
from labels_v1 import HISTORY, MINUTE_MS
from prepare import ART
from train import Float, Labels, predict

COLUMNS = ['rd_value', 'open', 'high', 'low', 'close', 'volume']


def local_direction(
    p: Float, method: str, value: float, transition: Float | None = None, prior: Float | None = None
) -> Labels:
    """p has shape (requests, 4, 3), from oldest to latest. Reset at each row."""
    if p.shape[1:] != (4, 3) or not 0 <= value <= 1:
        raise ValueError('Expected four probability triples and weight in [0,1]')
    if method == 'raw':
        return predict(p[:, -1], None)
    state = p[:, 0]
    if method == 'margin':
        prev = state.argmax(axis=1)
        rows = np.arange(len(prev))
        for current in p[:, 1:].transpose(1, 0, 2):
            best = current.argmax(axis=1)
            prev = np.where(current[rows, best] - current[rows, prev] > value, best, prev)
        return (prev - 1).astype('int8')
    for current in p[:, 1:].transpose(1, 0, 2):
        if method == 'ema':
            state = value * current + (1 - value) * state
        elif method == 'markov' and transition is not None and prior is not None:
            forecast = np.einsum('ij,jk->ik', state, transition)
            state = current * (1 - value + value * forecast / prior)
            state /= state.sum(axis=1, keepdims=True)
        else:
            raise ValueError('Unknown filter or missing transition statistics')
    return predict(state, None)


def validate(bars: pd.DataFrame, state: str, timeframe: str, expected_end_ms: int) -> None:
    """The adapter supplies observed timestamps and the latest eligible minute."""
    if state != 'READY' or timeframe != '1m' or len(bars) != HISTORY:
        raise ValueError('Expected a READY window of 64 closed minutes')
    if list(bars) != ['symbol', 'timestamp', *COLUMNS]:
        raise ValueError('Wrong input schema or column order')
    symbol = bars.symbol.iloc[0]
    if (
        not isinstance(symbol, str)
        or not symbol.strip()
        or bars.symbol.isna().any()
        or not bars.symbol.eq(symbol).all()
    ):
        raise ValueError('One nonempty symbol required')
    ts = bars.timestamp.to_numpy()
    if ts.dtype.kind != 'i' or ts[0] < 0 or ts[0] % MINUTE_MS or (np.diff(ts) != MINUTE_MS).any():
        raise ValueError('Missing or invalid observed UTC minutes')
    if ts[-1] != expected_end_ms:
        raise ValueError('Unexpected window end')
    if (
        any(d.kind not in 'iuf' for d in bars[COLUMNS].dtypes)
        or not np.isfinite(bars[COLUMNS].to_numpy(float)).all()
    ):
        raise ValueError('Expected a finite numeric [64][6] matrix')
    if (
        (bars.low <= 0).any()
        or (bars.volume < 0).any()
        or not (bars.open.between(bars.low, bars.high) & bars.close.between(bars.low, bars.high)).all()
    ):
        raise ValueError('Invalid OHLCV')


class WindowModel:
    """Independent 1m output. Optional turn confirmation has a distinct event timestamp."""

    def __init__(self, task: str, *, delay: int = 0, margin: float = 0.0) -> None:
        if (
            task not in ('turn', 'direction')
            or delay not in range(4)
            or (task == 'direction' and delay)
            or (task == 'turn' and margin)
            or not 0 <= margin <= 1
        ):
            raise ValueError('Unsupported request')
        self.task, self.delay, self.margin = task, delay, margin
        self.name = f'{task}_{delay}'
        self.meta = json.loads((ART / f'{self.name}.json').read_text())
        self.model = CatBoostClassifier()
        self.model.load_model(str(ART / f'{self.name}.cbm'))
        if (self.meta['task'], self.meta['delay'], self.meta['columns'], self.meta['classes']) != (
            task,
            delay,
            self.model.feature_names_,
            self.model.classes_.tolist(),
        ):
            raise ValueError('Model metadata mismatch')

    def score_matrix(
        self,
        matrix: Sequence[Sequence[float]],
        *,
        columns: Sequence[str],
        symbol: str,
        timestamps_ms: Sequence[int],
        state: str,
        timeframe: str,
        expected_end_ms: int,
    ) -> dict[str, Any]:
        """Six payload columns plus separately verified minute timestamps from the adapter."""
        if list(columns) != COLUMNS or len(matrix) != HISTORY or len(timestamps_ms) != HISTORY:
            raise ValueError('Expected the 1m schema with 64 observed timestamps')
        values = np.asarray(matrix)
        ts = np.asarray(timestamps_ms)
        if values.shape != (HISTORY, 6) or values.dtype.kind not in 'iuf' or ts.shape != (HISTORY,):
            raise ValueError('Invalid matrix or timestamps')
        bars = pd.DataFrame(values, columns=COLUMNS)
        bars.insert(0, 'timestamp', ts)
        bars.insert(0, 'symbol', symbol)
        return self.score(bars, state=state, timeframe=timeframe, expected_end_ms=expected_end_ms)

    def score(
        self, bars: pd.DataFrame, *, state: str, timeframe: str, expected_end_ms: int
    ) -> dict[str, Any]:
        validate(bars, state, timeframe, expected_end_ms)
        x = inside_window(bars, self.delay)
        if not self.margin:
            x = x.iloc[[-1]]
        if self.task == 'turn' and x.atr_pct.iloc[-1] <= 0:
            raise ValueError('Turn unavailable at zero ATR')
        if list(x) != self.meta['columns'] or not np.isfinite(x.to_numpy()).all():
            raise ValueError('Invalid feature row')
        p = self.model.predict_proba(x, thread_count=1)
        if not np.isfinite(p).all():
            raise ValueError('Invalid scores')
        decision = (
            local_direction(p[None, :, :], 'margin', self.margin)
            if self.margin
            else predict(p, self.meta['threshold'])
        )
        return dict(
            symbol=bars.symbol.iloc[0],
            task=self.task,
            model=self.name,
            margin=self.margin,
            event_bar_ms=int(bars.timestamp.iloc[-1 - self.delay]),
            window_end_ms=int(bars.timestamp.iloc[-1]),
            delay=self.delay,
            prediction=int(decision[-1]),
            classes=self.meta['classes'],
            raw_probabilities=p[-1].tolist(),
        )
