"""Check the published aggregates offline, without model weights, raw candles or API access."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / 'experiment'
RUN = ROOT / 'live_20261220'


def test_comparison_counts_and_scores() -> None:
    data = json.loads((RUN / 'comparison.json').read_text())
    for period in ('october', 'live'):
        for scope in ('all', 'common'):
            results = data[period][scope]
            for key in ('direction', 'mom_5'):
                score = results[key]
                matrix = np.array(score['matrix'])
                assert matrix.sum() == score['windows']
                f1 = 2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))
                assert score['macro_f1'] == pytest.approx(f1.mean())
            for key in ('turn', 'all_turn', 'decision'):
                score = results[key]
                assert score['precision'] == pytest.approx(score['hits'] / score['signals'])
                assert score['recall'] == pytest.approx(score['hits'] / score['opportunities'])
                assert score['false_positives'] == score['signals'] - score['hits']
            assert results['turn']['signals'] == results['all_turn']['signals']
            assert results['decision']['opportunities'] == results['all_turn']['opportunities']


def test_live_comparison_matches_checkpoints() -> None:
    comparison = json.loads((RUN / 'comparison.json').read_text())['live']
    primary = json.loads((RUN / 'final.json').read_text())
    extra = json.loads((RUN / 'final-details.json').read_text())
    assert primary['prospective'] == primary['before_next_close']['prospective']
    assert primary['prospective'] == extra['committed_before_next_close']
    assert primary['labeled'] + primary['overdue_unlabeled'] == primary['prospective']
    assert comparison['all']['mom_5']['macro_f1'] == pytest.approx(extra['momentum_f1'])
    assert comparison['all']['all_turn']['hits'] == extra['all_turn_hits']
    for scope, ref in [('all', primary), ('common', extra['cohorts']['archive'])]:
        results = comparison[scope]
        assert results['symbols'] == ref['symbols']
        assert results['direction']['macro_f1'] == pytest.approx(ref['direction']['macro_f1'])
        for task in ('turn', 'decision'):
            for key, value in results[task].items():
                assert value == pytest.approx(ref[task][key]), (scope, task, key)
