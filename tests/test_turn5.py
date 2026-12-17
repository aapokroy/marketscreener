"""Check the archived frontier, calibrated decision and latest-period tallies."""

import json

import numpy as np
import pandas as pd

from prepare import ROOT
from stack.engine import Engine
from stack.turn import BUDGET


def test_turn_family() -> None:
    grid = pd.read_csv(ROOT / 'experiment/turn_range/front.csv')
    objective = grid[['fp_h', 'J90', 'first']].to_numpy() * [1, 1, -1]
    dominated = [
        ((objective <= x).all(axis=1) & (objective < x).any(axis=1)).any()
        for x in objective
    ]
    np.testing.assert_array_equal(grid.front, ~np.array(dominated))
    assert len(grid) == 91 and grid.front.sum() == 80 and grid.eligible.sum() == 44
    assert grid.threshold.is_monotonic_decreasing
    engine = Engine()
    assert BUDGET == 5.0
    point = grid[grid.b == BUDGET].iloc[0]
    assert point.front and point.eligible and point.passes == 4
    assert np.isclose(engine.spec['turn_cut'], point.threshold)
    np.testing.assert_allclose([engine.family.cut(b) for b in grid.b], grid.threshold)
    assert grid.version.eq(engine.family.version).all()


def test_turn_late_counts() -> None:
    folder = ROOT / 'experiment/validation'
    result = json.loads((folder / 'turn5.json').read_text())
    table = pd.read_csv(folder / 'turn5_instruments.csv')
    assert result['version'] == Engine().version
    assert result['budget'] == BUDGET
    assert table.n.sum() == result['summary']['eligible']
    assert table.hits.sum() == result['first_signals']['hits']
    assert np.isclose((60 * table.fp / table.n).mean(), result['macro_fp_h'])
    assert np.isclose(table.hits.sum() / table.events.sum(), result['summary']['turn_recall_events'])
