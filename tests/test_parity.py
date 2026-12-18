"""Replay support and joint-service metrics on a portable, mixed-scale tape."""

from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, select

from check_period import MIDNIGHT, MINUTE, START, synthetic
from mock_receiver import EVENTS, STATES, MockReceiver
from score_period import metrics, predict_chunk
from stack import schema
from stack.decision import actual
from stack.engine import Engine
from stack.evaluator import evaluate
from stack.storage import candles
from window64 import COLUMNS


@pytest.fixture
def tape() -> pd.DataFrame:
    large = synthetic('001', 105)
    small = synthetic('Q', 155)  # minute 75 is missing
    prices = ['open', 'high', 'low', 'close']
    large[prices] *= 600
    small[prices] *= 1e-6
    small['volume'] *= 1e9
    flat = synthetic('ZERO', 105)
    # One jump followed by a gap back to 5. TR is positive only at 65 and 66.
    # Thus ATR(t-30..t-1) first permits t=66 and last permits t=96 via close[t-31].
    flat.loc[65, ['high', 'close']] = 20
    return pd.concat([small, flat, large], ignore_index=True)


def test_joint_replay_mixed_scales_and_missing_atr(tape: pd.DataFrame) -> None:
    with closing(MockReceiver(legacy=True)) as receiver:
        rows = predict_chunk(tape, receiver, Engine().family)
    expected = {
        '001': range(63, 100),
        'Q': [*range(63, 70), *range(139, 150)],
        'ZERO': range(63, 100),
    }
    keys = [(s, START + i * MINUTE) for s, offsets in expected.items() for i in offsets]
    assert list(zip(rows.symbol, rows.ts, strict=True)) == keys
    assert ('001', MIDNIGHT) in keys
    skipped = [('ZERO', START + i * MINUTE) for i in [63, 64, 65, 97, 98, 99]]
    assert [k for k, turn in zip(keys, rows.ty, strict=True) if turn == 9] == skipped

    history = {s: raw.set_index('timestamp', drop=False) for s, raw in tape.groupby('symbol')}
    windows = [history[s].loc[t - 63 * MINUTE : t] for s, t in keys]
    engine = Engine()
    ordered = engine.predict(windows)
    # Mix prices around 0.0001 and 65,000. No batch state may carry over.
    order = np.random.default_rng(42).permutation(len(windows))
    shuffled = engine.predict([windows[i] for i in order])
    assert shuffled == [ordered[i] for i in order]

    state = np.zeros((3, 3), dtype=np.int64)
    event = np.zeros_like(state)
    for key, output, row in zip(keys, ordered, rows.itertuples(), strict=True):
        if key in skipped:
            assert output['predicted_turn_event'] is None
            assert output['predicted_turn_state'] == STATES[row.direction + 1]
            assert output['event_reason'] == 'zero_atr'
            continue
        assert output is not None
        assert output['predicted_turn_state'] == STATES[row.direction + 1]
        assert output['predicted_turn_event'] == EVENTS[row.turn + 1]
        assert output['state_probabilities']['DOWN'] == row.down
        assert output['state_probabilities']['UP'] == row.up
        assert output['event_probabilities']['TURN_DOWN'] == row.prob * (1 - row.sign_prob)
        assert output['event_probabilities']['TURN_UP'] == row.prob * row.sign_prob
        state[row.dy + 1, STATES.index(output['predicted_turn_state'])] += 1
        event[row.ty + 1, EVENTS.index(output['predicted_turn_event'])] += 1

    report = metrics(rows)
    assert report['joint_skipped_zero_atr'] == len(skipped)
    assert report['direction']['direction']['n'] == len(keys)
    joint = report['direction_joint']
    turn = report['turn']['turn']
    assert joint['n'] == turn['n'] == len(keys) - len(skipped)
    assert joint['matrix'] == state.tolist()
    assert turn['matrix'] == event.tolist()
    assert joint['macro_f1'] == pytest.approx((2 * state.diagonal() / (state.sum(0) + state.sum(1))).mean())
    hits = event[0, 0] + event[2, 2]
    assert turn['event_f1'] == pytest.approx(2 * hits / (event[::2, :].sum() + event[:, ::2].sum()))


def test_decision_uses_prior_atr_and_only_the_fifth_close() -> None:
    # A 1-unit ATR at t, despite a wide bar at t and a large transient drop at t+1.
    bars = synthetic('001', 69)
    bars[['high', 'low', 'close']] = [100.5, 99.5, 100.0]
    bars.loc[63, ['high', 'low']] = [120.0, 80.0]
    bars.loc[64, ['low', 'close']] = 95.0
    idx = np.array([63], dtype=np.int64)
    for close, expected in [(101.0, 1), (100.99, 0), (100, 0), (99.01, 0), (99.0, -1)]:
        bars.loc[68, ['high', 'low', 'close']] = close
        assert actual(bars, idx).tolist() == [expected]
    bars.loc[:62, ['high', 'low']] = 100.0
    assert actual(bars, idx).tolist() == [9]
    with pytest.raises(ValueError, match='missing_decision_support'):
        actual(bars.iloc[:-1], idx)


def test_delayed_labels_match_replay_across_gap_and_midnight(tape: pd.DataFrame) -> None:
    with closing(MockReceiver(legacy=True)) as receiver:
        rows = predict_chunk(tape, receiver, Engine().family)
    expected = {
        (r.symbol, r.ts): (
            STATES[r.dy + 1],
            None if r.ty == 9 else EVENTS[r.ty + 1],
            r.ts + 6 * MINUTE,
        )
        for r in rows.itertuples()
    }
    db = create_engine('sqlite://')
    with db.begin() as c:
        schema.metadata.create_all(c)
        changes = {
            (s, t): {
                'run': 'test',
                'symbol': s,
                'ts': t,
                'values6': values,
                'received_at': t + MINUTE,
                'generated_at': t + MINUTE,
            }
            for s, t, *values in tape[['symbol', 'timestamp', *COLUMNS]].itertuples(index=False, name=None)
        }
        candles(c, 'test', changes)
        assert evaluate(c) == len(expected)
        confirmed = {
            (r.symbol, r.ts): (r.actual_state, r.actual_event, r.available_at)
            for r in c.execute(select(schema.labels))
        }
        assert confirmed == expected
        for row in c.execute(select(schema.labels)):
            assert (row.decision_5m is None) == (row.actual_event is None)
            if row.decision_5m is not None:
                assert row.decision_5m in ('BUY', 'SELL', 'NONE')

        # A late observation now completes exactly 69 supports, from t+5 to t-63.
        gap = START + 75 * MINUTE
        arrived = START + 180 * MINUTE
        restored = dict(changes['Q', gap - MINUTE], ts=gap, received_at=arrived, generated_at=arrived)
        candles(c, 'test', {('Q', gap): restored})
        assert evaluate(c) == 69
        available = {
            r.ts: r.available_at
            for r in c.execute(select(schema.labels).where(schema.labels.c.symbol == 'Q'))
        }
        assert available == {
            START + i * MINUTE: arrived if 70 <= i <= 138 else START + (i + 6) * MINUTE
            for i in range(63, 150)
        }
