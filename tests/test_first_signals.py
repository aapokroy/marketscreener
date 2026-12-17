import pandas as pd

from audit_final import first_signals


def test_signed_prior_false_call_with_breaks() -> None:
    df = pd.DataFrame(
        {
            'symbol': ['a'] * 8 + ['b'] * 4,
            'ts': [i * 60000 for i in [0, 1, 2, 3, 4, 5, 6, 8, 0, 1, 2, 3]],
            'turn': [1, 0, 0, 0, 0, 1, -1, -1, 1, 0, 1, -1],
            'ty': [0, 0, 0, 0, 0, 1, 0, -1, 0, 9, 1, -1],
        }
    )
    assert first_signals(df) == {'hits': 4, 'fp_in_runs_3plus': 0, 'preceded': 1, 'first': 3}


def test_false_runs_count_members_once() -> None:
    df = pd.DataFrame(
        {
            'symbol': 'a',
            'ts': [i * 60000 for i in range(10)],
            'turn': [1, 1, 1, 1, -1, -1, -1, 1, 1, 1],
            'ty': [0, 0, 0, 0, 0, 0, -1, 0, 0, 0],
        }
    )
    assert first_signals(df)['fp_in_runs_3plus'] == 7
