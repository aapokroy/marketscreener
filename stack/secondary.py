"""Experimental signed Decision on top of the two primary forecasts."""

from __future__ import annotations

from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.typing import NDArray

from labels_v1 import HISTORY, RADIUS
from labels_v1 import MINUTE_MS as M
from mock_receiver import EVENTS
from prepare import OUT
from stack.engine import Engine, InvalidFeatures
from stack.frozen import DECISION_POLICY

Record = dict[str, Any]
Float = NDArray[np.float64]
Labels = NDArray[np.int8]
_DIR_COLUMNS = ['p_turn', 'direction_agree', 'direction_oppose']
_ACTIONS = ('SELL', None, 'BUY')
_LAB = OUT / 'lab21'


def _positive(model: CatBoostClassifier, x: pd.DataFrame, indices: NDArray[np.int64]) -> Float:
    if list(x) != model.feature_names_:
        raise ValueError('invalid_secondary_schema')
    bad = ~np.isfinite(x.to_numpy()).all(axis=1)
    if bad.any():
        raise InvalidFeatures(set(indices[bad].tolist()))
    p = model.predict_proba(x, thread_count=1)[:, 1]
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError('invalid_probabilities')
    return p


class Secondary:
    """Consume Engine.predict outputs in input order. Storage applies the receipt clock."""

    def __init__(self, engine: Engine) -> None:
        self._primary = engine.version
        self.decision_cuts = engine.spec['cuts']['joint']
        path = _LAB / 'late_select_joint.cbm'
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != engine.spec['sha256']:
            raise ValueError('decision_hash_mismatch')
        self._decision = CatBoostClassifier().load_model(str(path))
        if self._decision.classes_.tolist() != [0, 1] or self._decision.feature_names_ != _DIR_COLUMNS:
            raise ValueError('invalid_secondary_schema')
        self.decision_version = DECISION_POLICY + '/' + self._primary.split('/')[-1]

    def _decide(self, rows: list[Record], indices: NDArray[np.int64]) -> tuple[Labels, Float]:
        side = np.array(
            [EVENTS.index(r['predicted_turn_event'] or 'NO_TURN') - 1 for r in rows], dtype='int8'
        )
        active = np.flatnonzero(side)
        p = np.zeros(len(rows))
        if len(active):
            # The meta model uses raw probabilities before state hysteresis.
            q, down, up = np.array(
                [
                    (
                        r['event_probabilities']['TURN_DOWN'] + r['event_probabilities']['TURN_UP'],
                        r['state_probabilities']['DOWN'],
                        r['state_probabilities']['UP'],
                    )
                    for r in (rows[i] for i in active)
                ],
                dtype='float32',
            ).T
            positive = side[active] > 0
            x = pd.DataFrame(
                {
                    'p_turn': q,
                    'direction_agree': np.where(positive, up, down),
                    'direction_oppose': np.where(positive, down, up),
                }
            )
            if not (x.ge(0) & x.le(1)).all().all():
                raise ValueError('invalid_primary_probabilities')
            p[active] = _positive(self._decision, x, indices[active])
        return side, p

    def predict(self, windows: list[pd.DataFrame], primary: list[Record | None]) -> list[Record | None]:
        if len(windows) != len(primary):
            raise ValueError('misaligned_windows')
        indices = np.array([i for i, row in enumerate(primary) if row is not None], dtype='int64')
        output: list[Record | None] = [None] * len(primary)
        if not len(indices):
            return output
        rows = [r for r in primary if r is not None]
        if any(r['model_version'] != self._primary for r in rows):
            raise ValueError('incompatible_primary')
        if any(len(windows[i]) != HISTORY for i in indices):
            raise ValueError('invalid_window')
        block = pd.concat([windows[i] for i in indices], ignore_index=True)
        times = block.timestamp.to_numpy().reshape(-1, HISTORY)
        symbols = block.symbol.to_numpy().reshape(-1, HISTORY)
        if np.any(np.diff(times, axis=1) != M) or np.any(symbols != symbols[:, :1]):
            raise ValueError('invalid_window')
        side, p = self._decide(rows, indices)
        for j, index in enumerate(indices):
            t = int(times[j, -1])
            action = _ACTIONS[side[j] + 1]
            threshold = self.decision_cuts.get(action)
            reason = rows[j].get('event_reason') or (
                'no_turn'
                if action is None
                else 'no_threshold'
                if threshold is None
                else 'below_cut'
                if p[j] < threshold
                else None
            )
            output[index] = {
                'decision': action if reason is None else None,
                'decision_info': {
                    'score': float(p[j]) if side[j] else None,
                    'threshold': threshold,
                    'policy': DECISION_POLICY,
                    'version': self.decision_version,
                    'reason': reason,
                    'label_available_at': t + (RADIUS + 1) * M,
                },
            }
        return output
