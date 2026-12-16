"""Stateless 1m inference for batches of independently validated 64-bar windows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
from catboost import Pool
from numpy.typing import NDArray

from aligned_features import oriented
from continuous_data import past_moments
from ds64 import DSModel
from features import _computed
from labels_v1 import ATR_PERIOD, HISTORY, MINUTE_MS
from mock_receiver import EVENTS, FEATURE_SCHEMA_VERSION, STATES
from signals64 import extra
from stability_continuous import decide
from stack.frozen import policy
from window64 import COLUMNS

BASELINE_SCHEMA = 'ohlcv-64x6-1m-v1.2.0'
Payload = dict[str, Any]
Float = NDArray[np.float64]
Labels = NDArray[np.int8]


class InvalidFeatures(ValueError):
    """Finite raw prices can still overflow when features are converted to float32."""

    def __init__(self, indices: set[int]) -> None:
        self.indices = indices
        super().__init__('invalid_design')


@dataclass(frozen=True)
class _Design:
    state: pd.DataFrame
    event: pd.DataFrame
    side: Labels
    usable: NDArray[np.bool_]


def _version(turn: DSModel, direction: DSModel, schema: str) -> str:
    versions = [turn.version, direction.version, schema]
    return 'joint-1m-v1/' + sha256(json.dumps(versions).encode()).hexdigest()[:16]


def _design(windows: list[pd.DataFrame], direction: DSModel, turn: DSModel) -> _Design:
    """Select only complete rows from concatenated runs. No lag can cross a block edge."""
    if any(len(w) != HISTORY or list(w) != ['symbol', 'timestamp', *COLUMNS] for w in windows):
        raise ValueError('invalid_window')
    block = pd.concat(windows, ignore_index=True)
    symbols = block.symbol.to_numpy().reshape(-1, HISTORY)
    times = block.timestamp.to_numpy().reshape(-1, HISTORY)
    if np.any(symbols != symbols[:, :1]) or np.any(np.diff(times, axis=1) != MINUTE_MS):
        raise ValueError('invalid_window')

    # State uses at most 60 lags, so t-3..t are complete. Turn needs 63 lags.
    end = np.arange(HISTORY - 1, len(block), HISTORY)
    idx = (end[:, None] + np.arange(-3, 1)).ravel()
    state = pd.concat(
        [_computed(block, 0).iloc[idx].astype('float32'), past_moments(block).iloc[idx]], axis=1
    )
    row = pd.concat([state.loc[end], extra(block, use_rd=False).iloc[end]], axis=1)
    row['ts'] = times[:, -1]
    event = oriented(row) if turn.name == 'turn_aligned' else row[turn.model.feature_names_]
    invalid: set[int] = set()
    for x, head in [(state, direction), (event, turn)]:
        if list(x) != head.model.feature_names_:
            raise ValueError('invalid_design')
        finite = np.isfinite(x.to_numpy()).reshape(len(windows), -1).all(axis=1)
        invalid.update(np.flatnonzero(~finite).tolist())
    if invalid:
        raise InvalidFeatures(invalid)

    # Detect zero ATR from the prior 30 true ranges, before any float32 conversion.
    high, low, close = block[['high', 'low', 'close']].to_numpy(float).T.reshape(3, -1, HISTORY)
    prev = close[:, -ATR_PERIOD - 2 : -2]
    true_range = np.maximum(high[:, -ATR_PERIOD - 1 : -1], prev) - np.minimum(
        low[:, -ATR_PERIOD - 1 : -1], prev
    )
    return _Design(state, event, row.side.to_numpy(dtype='int8'), true_range.mean(axis=1) > 0)


def _shap(head: DSModel, x: pd.DataFrame, state_index: int | None = None) -> tuple[dict[str, float], float]:
    pool = Pool(x, thread_count=1)
    values = head.model.get_feature_importance(data=pool, type='ShapValues', thread_count=1)[0]
    if state_index is not None:
        values = values[state_index]
    return dict(zip(x.columns, values[:-1].tolist(), strict=True)), float(values[-1])


class Engine:
    """Consume read_item outputs. Time checks and idempotent delivery belong to the receiver."""

    def __init__(self) -> None:
        self.direction = DSModel('direction')
        self.turn = DSModel('turn', aligned=True)
        self.baseline = DSModel('turn')
        self.source_version = _version(self.turn, self.direction, FEATURE_SCHEMA_VERSION)
        record = policy('late', self.turn, self.direction)
        self.spec = record['policy']
        self.version = record['version']
        self.turn.policy = {**self.turn.policy, 'cut': self.spec['turn_cut']}
        self.turn.version = 'turn-1m-v2/' + self.version.split('/')[-1]
        self.baseline_version = _version(self.baseline, self.direction, BASELINE_SCHEMA + self.version)

    def _states(self, design: _Design) -> tuple[Float, Labels]:
        head = self.direction
        p = head.model.predict_proba(design.state, thread_count=1).reshape(-1, 4, 3)
        return p[:, -1], decide(p, head.policy['weight'], head.margin)

    def predict(self, windows: list[pd.DataFrame], *, baseline: bool = False) -> list[Payload | None]:
        if not windows:
            return []
        turn = self.baseline if baseline else self.turn
        design = _design(windows, self.direction, turn)
        probs, states = self._states(design)
        event = np.zeros(len(windows))
        active = design.side != 0
        if active.any():
            event[active] = turn.model.predict_proba(design.event.loc[active], thread_count=1)[:, 1]
        if not (
            np.isfinite(event).all()
            and ((event >= 0) & (event <= 1)).all()
            and np.isfinite(probs).all()
            and ((probs >= 0) & (probs <= 1)).all()
            and np.allclose(probs.sum(axis=1), 1.0, atol=1e-9, rtol=0)
        ):
            raise ValueError('invalid_probabilities')
        calls = np.where(event >= turn.policy['cut'], design.side, 0)
        output: list[Payload | None] = []
        for i, p in enumerate(event.tolist()):
            sign = design.side[i]
            event_p = [p if sign < 0 else 0.0, 1 - p, p if sign > 0 else 0.0]
            output.append(
                {
                    'predicted_turn_event': EVENTS[calls[i] + 1] if design.usable[i] else None,
                    **({} if design.usable[i] else {'event_reason': 'zero_atr'}),
                    'predicted_turn_state': STATES[states[i] + 1],
                    'event_probabilities': dict(zip(EVENTS, event_p, strict=True))
                    if design.usable[i]
                    else None,
                    'state_probabilities': dict(zip(STATES, probs[i].tolist(), strict=True)),
                    'model_version': self.baseline_version if baseline else self.version,
                    'event_model_version': turn.version,
                    'state_model_version': self.direction.version,
                    'feature_schema_version': BASELINE_SCHEMA if baseline else FEATURE_SCHEMA_VERSION,
                }
            )
        return output

    def inspect(self, window: pd.DataFrame, *, baseline: bool = False) -> Payload:
        turn = self.baseline if baseline else self.turn
        design = _design([window], self.direction, turn)
        _, states = self._states(design)
        state_index = int(states[0]) + 1
        last = design.state.tail(1)
        state_shap, state_base = _shap(self.direction, last, state_index)
        values = last.iloc[0].to_dict()
        side = int(design.side[0])
        event_shap: dict[str, float] = {}
        event_base = None
        if not design.usable[0]:
            note = 'ATR за предыдущие 30 минут равен нулю. Доступен только Direction.'
        elif not side:
            note = (
                'NO_TURN задан правилом отбора. Последнее закрытие не образует экстремум '
                'с размахом от 0,65 ATR по пяти предыдущим закрытиям. Модель события не вызывалась.'
            )
        else:
            values.update(design.event.iloc[0].to_dict())
            event_shap, event_base = _shap(turn, design.event)
            note = (
                f'Экстремум прошёл отбор. SHAP события объясняет логит {EVENTS[side + 1]} '
                f'до применения порога вероятности {turn.policy["cut"]:.6f}.'
            )
        note += (
            f' SHAP состояния объясняет логит {STATES[state_index]} на последней свече '
            'до поправки на FLAT и гистерезиса по четырём оценкам.'
        )
        return {
            'features': values,
            'shap': {'event': event_shap, 'state': state_shap},
            'base_values': {'event': event_base, 'state': state_base},
            'gate': bool(side),
            'note': note,
        }
