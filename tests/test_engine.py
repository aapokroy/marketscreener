"""Portable scalar parity, SHAP additivity and in-process latency of the 64-bar engine."""

from __future__ import annotations

import json
import unittest
from contextlib import closing
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from check_period import synthetic
from ds64 import DSModel, one_anchor
from mock_receiver import EVENTS, STATES, MockReceiver
from stack.engine import Engine


def windows(count: int) -> list[pd.DataFrame]:
    raw = synthetic('001', 63 + count)
    result = []
    for i in range(count):
        window = raw.iloc[i : i + 64].copy()
        window['symbol'] = f'00{i}'
        result.append(window)
    return result


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = Engine()

    engine: Engine

    def assert_scalar(
        self, actual: dict[str, Any] | None, state: dict[str, Any], turn: dict[str, Any], baseline: bool
    ) -> None:
        assert actual is not None
        self.assertEqual(
            set(actual),
            {
                'predicted_turn_event',
                'turn_score',
                'turn_threshold',
                'target_fp_hour',
                'predicted_turn_state',
                'event_probabilities',
                'state_probabilities',
                'model_version',
                'event_model_version',
                'state_model_version',
                'feature_schema_version',
                'decision',
                'decision_probability',
                'decision_threshold',
                'decision_model_version',
                'decision_reason',
            },
        )
        expected_version = self.engine.baseline_version if baseline else self.engine.version
        self.assertEqual(actual['model_version'], expected_version)
        self.assertEqual(actual['turn_score'], turn['score'])
        self.assertEqual(actual['target_fp_hour'], 5.0)
        for field, expected in self.engine.decision.predict(actual).items():
            self.assertEqual(actual[field], expected)
        self.assertEqual(actual['turn_threshold'], self.engine.turn.policy['cut'])
        self.assertEqual(actual['state_model_version'], state['modelVersion'])
        self.assertEqual(actual['event_model_version'], turn['modelVersion'])
        self.assertEqual(actual['predicted_turn_event'], EVENTS[turn['prediction'] + 1])
        self.assertEqual(actual['predicted_turn_state'], STATES[state['prediction'] + 1])
        self.assertEqual(
            actual['event_probabilities'], dict(zip(EVENTS, turn['probabilities'], strict=True))
        )
        self.assertEqual(
            actual['state_probabilities'], dict(zip(STATES, state['probabilities'], strict=True))
        )

    def test_batch_and_scalar_timing(self) -> None:
        # Exclude model loading, envelope checks, transport and persistence from both paths.
        blocks = windows(250)
        with closing(MockReceiver()) as mock:
            self.assertEqual(self.engine.version, mock.model_version)
            self.assertEqual(mock.turn.version, self.engine.turn.version)
            self.assertEqual(mock.turn.policy['cut'], self.engine.turn.policy['cut'])
            self.assertNotEqual(self.engine.version, self.engine.baseline_version)
            self.engine.predict(blocks[:1])
            mock.turn.predict(blocks[0])
            mock.direction.predict(blocks[0])
            for n in (1, 32, 250):
                subset = blocks[:n]
                timings = []
                for _ in range(5):
                    start = perf_counter()
                    batch = self.engine.predict(subset)
                    timings.append((perf_counter() - start) * 1000)
                start = perf_counter()
                scalar = [(mock.direction.predict(w), mock.turn.predict(w)) for w in subset]
                scalar_ms = (perf_counter() - start) * 1000
                print(f'n={n} batch_median_ms={median(timings):.2f} scalar_ms={scalar_ms:.2f}')
                json.dumps(batch, allow_nan=False)
                for actual, (state, turn) in zip(batch, scalar, strict=True):
                    self.assert_scalar(actual, state, turn, False)
                    assert actual is not None
                    self.assertEqual(actual['feature_schema_version'], mock.feature_schema_version)

    def test_baseline_and_isolation(self) -> None:
        direct = DSModel('direction')
        blocks = windows(21)
        tiny = blocks[3].copy()
        tiny[['open', 'low', 'high', 'close']] *= 1e-7
        blocks.insert(5, tiny)
        batch = self.engine.predict(blocks, baseline=True)
        for actual, w in zip(batch, blocks, strict=True):
            assert actual is not None
            self.assertEqual(actual['model_version'], self.engine.baseline_version)
            self.assertEqual(actual['predicted_turn_state'], STATES[direct.predict(w)['prediction'] + 1])
            self.assertEqual(actual, self.engine.predict([w], baseline=True)[0])
            self.assertIsNone(actual['target_fp_hour'])
            self.assertIsNone(actual['decision'])
            self.assertIsNone(actual['decision_model_version'])
            self.assertIsNone(actual['decision_probability'])
            self.assertIsNone(actual['decision_threshold'])
            self.assertEqual(actual['decision_reason'], 'not_applicable')
        for baseline in (False, True):
            reference = self.engine.predict(blocks, baseline=baseline)
            swapped = [w.assign(rd_value=-9999.0) for w in blocks[::-1]]
            self.assertEqual(reference, self.engine.predict(swapped, baseline=baseline)[::-1])
            self.assertEqual(self.engine.predict([], baseline=baseline), [])

    def test_zero_atr_and_gaps(self) -> None:
        active = windows(1)[0]
        zero = synthetic('ZERO', 64)
        # ATR ends at t-1, even if the latest bar has a large range.
        zero.loc[63, ['close', 'high']] = 20.0
        for baseline in (False, True):
            result = self.engine.predict([active, zero, active], baseline=baseline)
            self.assertIsNone(result[1]['predicted_turn_event'])
            self.assertEqual(result[1]['event_reason'], 'zero_atr')
            self.assertIsNone(result[1]['event_probabilities'])
            self.assertIsNone(result[1]['decision'])
            self.assertEqual(result[1]['decision_reason'], 'not_applicable' if baseline else 'zero_atr')
            self.assertEqual(
                list(result[1]['state_probabilities'].values()),
                self.engine.direction.predict(zero)['probabilities'],
            )
            self.assertIsNotNone(result[0])
            self.assertEqual(result[0], result[2])
            self.assertFalse(self.engine.inspect(zero, baseline=baseline)['gate'])
        gap = active.copy()
        gap.loc[10, 'timestamp'] += 60_000
        mixed = active.copy()
        mixed.loc[25, 'symbol'] = 'another'
        for invalid in [active.iloc[:-1], gap, mixed]:
            with self.assertRaises(ValueError):
                self.engine.predict([active, invalid])

    def test_explanation(self) -> None:
        blocks = windows(65)
        for baseline in (False, True):
            # Two signs, closed gate, eligible but low confidence, and a postprocessed state.
            for i in (0, 2, 3, 5, 64):
                w = blocks[i]
                result = self.engine.predict([w], baseline=baseline)[0]
                assert result is not None
                info = self.engine.inspect(w, baseline=baseline)
                json.dumps(info, allow_nan=False)
                self.assertNotIn('rd_value', info['features'])
                state = STATES.index(result['predicted_turn_state'])
                self.assertIn(STATES[state], info['note'])
                direction = self.engine.direction.model
                raw = one_anchor(w, 0)
                logits = direction.predict(
                    raw[direction.feature_names_], prediction_type='RawFormulaVal', thread_count=1
                )[0]
                state_logit = info['base_values']['state'] + sum(info['shap']['state'].values())
                self.assertAlmostEqual(state_logit, logits[state], places=10)
                self.assertEqual(set(info['shap']['state']), set(direction.feature_names_))
                self.assertEqual(info['gate'], bool(raw.side.iloc[0]))
                if info['gate']:
                    event_model = self.engine.baseline.model if baseline else self.engine.turn.model
                    self.assertEqual(set(info['shap']['event']), set(event_model.feature_names_))
                    event_logit = info['base_values']['event'] + sum(info['shap']['event'].values())
                    self.assertAlmostEqual(
                        1 / (1 + np.exp(-event_logit)),
                        1 - result['event_probabilities']['NO_TURN'],
                        places=10,
                    )
                else:
                    self.assertEqual(info['shap']['event'], {})
                    self.assertIsNone(info['base_values']['event'])
                    self.assertEqual(result['predicted_turn_event'], 'NO_TURN')
                self.assertEqual(
                    set(info['features']), set(info['shap']['event']) | set(info['shap']['state'])
                )


if __name__ == '__main__':
    unittest.main()
