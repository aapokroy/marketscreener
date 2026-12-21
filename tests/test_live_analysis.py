"""Supplementary analyses never change the official checkpoint or infer unknown prices."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pandas as pd
import pytest
from sqlalchemy import create_engine

from labels_v1 import MINUTE_MS as M
from stack.db import Record
from stack.live_analysis import _signals, availability


def panel(slots: Sequence[str | None], start: int = 0) -> Record:
    entries: list[Record] = []
    polls: list[Record] = []
    for minute, names in enumerate(slots):
        if names is None:
            polls.append({'minute': minute, 'http': 503})
            continue
        time = start + minute * M + 35_000
        duplicate = '*' in names
        polls.append(
            {
                'minute': minute,
                'received_ms': time,
                'items': len(names),
                'outcomes': {'duplicate': 1} if duplicate else {'OK': len(names)},
            }
        )
        for symbol in names.replace('*', ''):
            entries.append(
                {
                    'symbol': symbol,
                    'received_at': time,
                    'labeled': True,
                    'actual_state': 'UP',
                    'state': 'UP',
                    'zero_volume_bars': 3,
                    'log_atr_bp': 10.0,
                }
            )
    return availability(pd.DataFrame(entries), {'start_ms': start, 'end_ms': start + M * len(slots)}, polls)


def test_missing_edges_return_and_correct_hour() -> None:
    result = panel(['A', 'AB'] + ['A'] * 64 + ['AB', 'A'], start=58 * M)
    assert result['complete_gaps'] == result['gaps_64m'] == 1
    assert result['inside'] == 64 and result['median_gap_minutes'] == 64
    assert result['before_first'] == result['after_last'] == 1
    assert result['total']['exits'] == 2
    assert [h['first_absences'] for h in result['hours']] == [0, 1, 1]
    for group in ('log_atr_bp', 'zero_volume_bars', 'exits_per_symbol'):
        assert sum(s['windows'] for s in result[group]) == result['total']['windows']
        assert sum(s['exits'] for s in result[group]) == 2
    assert result['log_atr_bp'][1]['windows'] == 70
    assert result['zero_volume_bars'][1]['windows'] == 70
    assert result['exits_per_symbol'][2]['windows'] == 2


def test_bad_or_duplicate_poll_is_not_an_exit_or_recovery() -> None:
    result = panel(['AB', None, 'A', 'AB', '*', 'A', 'AB', ''])
    assert result['clean_polls'] == 6 and result['clean_pairs'] == 3
    assert result['complete_gaps'] == 0
    assert result['total']['exits'] == 2  # Both lost only on the final, successful empty reply.
    assert result['total']['transitions'] == 4
    assert result['hours'][0]['mean_items'] == pytest.approx(9 / 7)
    assert result['panel_symbols'] * result['clean_polls'] == sum(
        result[key] for key in ('before_first', 'inside', 'after_last', 'panel_windows')
    )


def test_no_clean_pairs_or_no_usable_labels() -> None:
    assert panel(['A*'])['total']['exit_rate'] is None
    db = create_engine('sqlite://')
    rows = pd.DataFrame([{'labeled': True, 'symbol': 'A', 'action': 'BUY', 'decision_5m': None}])
    result = _signals(db, rows, 'decision', 0)
    assert result['precision'] is result['recall'] is None
    assert result['excluded_known_invalid'] == 1
    assert result['bounds']['precision'] == [None, None]
    json.dumps(result, allow_nan=False)


def test_weight_by_scored_observations_with_unknown_action_outcome() -> None:
    db = create_engine('sqlite://')
    rows = pd.DataFrame(
        {
            'symbol': ['A', 'A', 'A', 'B', 'A'],
            'labeled': [True] * 4 + [False],
            'action': ['BUY', 'BUY', 'NONE', 'BUY', 'SELL'],
            'decision_5m': ['BUY', 'BUY', 'NONE', 'SELL', None],
        }
    )
    result = _signals(db, rows, 'decision', 0)
    assert result['precision'] == pytest.approx(2 / 5)
    assert result['recall'] == pytest.approx(2 / 5)
    assert result['bounds']['precision'] == pytest.approx([0.5, 0.75])
    assert result['bounds']['recall'] == pytest.approx([0.5, 0.75])
    assert result['bounds']['ticker_fp_hour'] == pytest.approx([30, 37.5])


def test_partial_turn_tie_after_close_and_later_information() -> None:
    db = create_engine('sqlite://')
    rows = pd.DataFrame(
        {
            'symbol': ['A', 'B', 'C'],
            'ts': [31 * M] * 3,
            'labeled': [False] * 3,
            'event': ['TURN_DOWN', 'TURN_DOWN', 'TURN_UP'],
            'actual_event': [None] * 3,
        }
    )
    with db.begin() as c:
        c.exec_driver_sql('CREATE TABLE candles(run TEXT,symbol TEXT,ts INT,received_at INT,values6 TEXT)')
        for symbol in rows.symbol:
            for j in range(33):
                close = 103 if j >= 31 else 100
                received = 40 * M if j == 32 and symbol != 'A' else (j + 1) * M
                bar = json.dumps([0, close, close + 1, close - 1, close, 1])
                c.exec_driver_sql(
                    'INSERT INTO candles VALUES (?,?,?,?,?)', ('api', symbol, j * M, received, bar)
                )
    early = _signals(db, rows, 'turn', 39 * M)
    # A ties the peak on the right. B and C are still possible peaks, but C called a trough.
    assert early['possible_extra_hits'] == early['possible_extra_misses'] == 1
    assert early['bounds']['precision'] == pytest.approx([0, 1 / 3])
    assert early['bounds']['recall'] == [0, 1]
    late = _signals(db, rows, 'turn', 40 * M)
    assert late['possible_extra_hits'] == late['possible_extra_misses'] == 0
    assert late['bounds']['recall'] == [None, None]
