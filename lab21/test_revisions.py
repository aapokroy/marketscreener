"""Last-candle controls and independent single-window inference as the oracle."""

import numpy as np
import pandas as pd
import pytest

from ds64 import DSModel
from lab21.confirmation import Confirmation
from lab21.revisions import SCENARIOS, changes, rebuild, revise, stress
from labels_v1 import HISTORY, MINUTE_MS
from window64 import COLUMNS


def window(side: int, lag: int) -> pd.DataFrame:
    close = 100.0 + 0.02 * np.arange(HISTORY)
    close[-3:] = [100.0, 101.0, 101.5] if lag == 2 else [101.0, 100.5, 99.0]
    if side == -1:
        close = 300.0 - close
    return pd.DataFrame(
        {
            'symbol': f'X{side}{lag}',
            'timestamp': 1_792_713_600_000 + MINUTE_MS * np.arange(HISTORY),
            'rd_value': 0.5,
            'open': close,
            'high': close + 0.1,
            'low': close - 0.1,
            'close': close,
            'volume': np.arange(HISTORY, dtype=float),
        }
    )


def test_single_field_and_clipping() -> None:
    last = np.array(
        [
            [0.1, 100, 101, 99, 101, 4],
            [0.0, 100, 101, 99, 99, 0],
            [0.0, 100, 100, 100, 100, 8],
            [0.0, 100, 101, 99, 100.9, 3],
        ]
    )
    base = last.copy()
    scale = np.full(len(last), 2.0)
    for scenario, index, value in (
        ('rd_plus_one', 0, [1.1, 1, 1, 1]),
        ('volume_minus_25pct', 5, [3, 0, 6, 2.25]),
        ('close_down', 4, [100.8, 99, 100, 100.7]),
        ('close_up', 4, [101, 99.2, 100, 101]),
    ):
        result = revise(last, scale, scenario)
        expected = base.copy()
        expected[:, index] = value
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(last, base)
    with pytest.raises(ValueError, match='invalid_scenario'):
        revise(last, scale, 'other')


@pytest.mark.parametrize('fold', ['early', 'late'])
def test_all_variants_match_single_window_predictions(fold: str) -> None:
    current = DSModel('turn', aligned=True, fold=fold)
    delayed = Confirmation(2, fold)
    blocks = [window(side, lag) for side in (-1, 1) for lag in (0, 2)]
    block = pd.concat(blocks, ignore_index=True)
    table = stress(block, current, delayed)
    assert (table.immediate_archive_score > 0).any()
    assert (table.confirmation_archive_score > 0).any()
    for i, original in enumerate(blocks):
        now, old = rebuild(original)
        assert old.ts[0] == now.ts[0] - 2 * MINUTE_MS
        assert old.next_2[0] == now.close[0]
        for scenario in ('archive', *SCENARIOS):
            raw = original.copy()
            if scenario != 'archive':
                last = raw[COLUMNS].tail(1).to_numpy(float)
                raw.loc[HISTORY - 1, COLUMNS] = revise(last, now.scale.to_numpy(), scenario)[0]
            direct, confirmed = current.predict(raw), delayed.predict(raw)
            assert direct['eventTimestamp'] == now.ts[0]
            assert confirmed['eventTimestamp'] == old.ts[0]
            for task, result in [('immediate', direct), ('confirmation', confirmed)]:
                down, _, up = result['probabilities']
                assert table.loc[i, f'{task}_{scenario}_score'] == down + up
                assert table.loc[i, f'{task}_{scenario}_call'] == result['prediction']
    with pytest.raises(ValueError, match='complete_windows'):
        rebuild(block.iloc[:-1])


def test_lost_new_reversed_and_denominators() -> None:
    initial = pd.DataFrame({'call': [-1, 1, 0, 0], 'gate': [-1, 1, 1, 0], 'score': [0.4, 0.3, 0.1, 0]})
    revised = pd.DataFrame({'call': [1, 0, 1, 0], 'gate': [1, 1, 1, 0], 'score': [0.4, 0.1, 0.2, 0]})
    result = changes(initial, revised, np.array([True, True, True, False]))
    assert result['flips'] == 3 and result['flips_with_gate_change'] == 1
    assert result['new'] == result['lost'] == result['reversed_sign'] == 1
    assert result['flip_rate'] == 0.75 and result['flip_rate_on_modified'] == 1.0
    assert changes(initial, initial, np.zeros(4, dtype=bool))['flip_rate_on_modified'] is None
