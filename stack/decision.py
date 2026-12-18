"""An optional five-minute directional alert, based solely on the two frozen 1m outputs."""

from __future__ import annotations

import json
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from labels_v1 import ATR_PERIOD, HISTORY, RADIUS, _previous_atr
from stack.turn import BUDGET

ACTIONS = ('SELL', 'NONE', 'BUY')
FEATURES = ('turn_score', 'event_along', 'state_along', 'state_against')
MODEL = Path(__file__).resolve().parents[1] / 'configs/decision.json'


def actual(bars: pd.DataFrame, anchors: NDArray[np.int64]) -> NDArray[np.int8]:
    """Score t+5 on anchors already checked by label_bars for full contiguous support."""
    if not len(anchors):
        return np.empty(0, dtype=np.int8)
    if anchors.min() < HISTORY - 1 or anchors.max() + RADIUS >= len(bars):
        raise ValueError('missing_decision_support')
    high, low, close = bars[['high', 'low', 'close']].to_numpy(float).T
    atr = _previous_atr(high, low, close)[anchors - (HISTORY - 1)]
    change = close[anchors + RADIUS] - close[anchors]
    # Subtraction of similar prices can lose a few ulps at equality.
    tolerance = 4 * np.spacing(np.maximum(close[anchors], close[anchors + RADIUS]))
    hit = (np.abs(change) + tolerance >= atr) & (change != 0)
    return np.where(atr > 0, np.where(hit, np.sign(change), 0), 9).astype('int8')


class Decision:
    def __init__(self, path: Path = MODEL) -> None:
        payload = path.read_bytes()
        spec = json.loads(payload)
        self.version = 'decision-1m-v1/' + sha256(payload).hexdigest()[:16]
        self.threshold = float(spec['threshold'])
        self.coef = tuple(float(v) for v in spec['coef'])
        self.intercept = float(spec['intercept'])
        self.base = str(spec['base_model'])
        if (
            spec['features'] != list(FEATURES)
            or len(self.coef) != len(FEATURES)
            or not all(map(isfinite, (*self.coef, self.intercept)))
            or not 0 < self.threshold < 1
            or spec['turn_fp_per_hour'] != BUDGET
            or spec['atr_period'] != ATR_PERIOD
            or spec['horizon_minutes'] != RADIUS
        ):
            raise ValueError('invalid_decision_model')

    def joint_version(self, base: str) -> str:
        if self.base.partition('/')[0] != base.partition('/')[0]:
            raise ValueError('incompatible_decision_base')
        return 'market-1m-v32/' + sha256(f'{base}:{self.version}'.encode()).hexdigest()[:16]

    def predict(self, item: dict[str, Any]) -> dict[str, Any]:
        event = item['predicted_turn_event']
        out: dict[str, Any] = {
            'decision': None,
            'decision_reason': 'zero_atr' if event is None else 'no_turn',
            'decision_probability': None,
            'decision_threshold': self.threshold,
            'decision_model_version': self.version,
        }
        if event in (None, 'NO_TURN'):
            return out
        along, against, action = {
            'TURN_UP': ('UP', 'DOWN', 'BUY'),
            'TURN_DOWN': ('DOWN', 'UP', 'SELL'),
        }[event]
        state = item['state_probabilities']
        features = (item['turn_score'], item['event_probabilities'][event], state[along], state[against])
        logit = self.intercept + sum(w * v for w, v in zip(self.coef, features, strict=True))
        if not isfinite(logit):
            raise ValueError('invalid_decision_features')
        probability = 1 / (1 + exp(-max(-700.0, logit)))
        emit = probability >= self.threshold
        out.update(
            decision=action if emit else None,
            decision_reason='signal' if emit else 'below_threshold',
            decision_probability=probability,
        )
        return out
