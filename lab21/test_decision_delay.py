"""Synthetic delay, purge, probability and scoring tests. No archive or cache required."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lab21 import decision_delay as dd
from labels_v1 import MINUTE_MS as M

T = int(pd.Timestamp('2026-10-12', tz='UTC').value // 1_000_000)


def bars() -> pd.DataFrame:
    close = np.full(74, 100.0)
    close[67:74] = [100, 101, 100, 100, 101, 99, 101]
    return pd.DataFrame(
        {
            'symbol': 'A',
            'timestamp': T + (np.arange(74) - 63) * M,
            'high': close + 0.5,
            'low': close - 0.5,
            'close': close,
        }
    )


def anchor() -> pd.DataFrame:
    return pd.DataFrame({'symbol': ['A'], 'ts': [T]})


def test_delay_endpoints_exact_atr_and_ols() -> None:
    raw = bars()
    raw.loc[63, 'high'] = 1e5  # t must not affect its own threshold.
    y = dd.targets(raw, anchor())
    assert y.loc[0, list(dd.TARGETS)].tolist() == [1, -1, 0, 0]
    raw.loc[72, 'close'] = 102
    raw.loc[72, 'high'] = 102.5
    later = dd.targets(raw, anchor())
    assert later.loc[0, list(dd.TARGETS)].tolist() == [1, 1, 0, 1]
    assert later.momentum.iat[0] == y.momentum.iat[0] == 0
    # t-31 is the previous close in TR(t-30). Increasing it raises the threshold.
    raw.loc[32, ['high', 'close']] = 105
    assert dd.targets(raw, anchor()).d0.iat[0] == 0


@pytest.mark.parametrize('bad', [0, 62, 69, 73])
def test_purge_missing_minute_and_symbol(bad: int) -> None:
    # Midnight must not split an otherwise complete window.
    raw = bars()
    assert len(dd.targets(raw, anchor())) == 1
    assert dd.targets(raw.drop(bad), anchor()).empty
    raw.loc[bad, 'symbol'] = 'B'
    assert dd.targets(raw, anchor()).empty


def test_ols_matches_linear_regression_and_key_order() -> None:
    rng = np.random.default_rng(42)
    pieces = []
    expected = []
    for i in range(24):
        raw = bars().assign(symbol=str(i))
        x = 100 + rng.normal(size=6)
        raw.loc[67:72, ['low', 'close', 'high']] = np.column_stack((x - 0.5, x, x + 0.5))
        slope = np.polyfit(np.arange(6), x, deg=1)[0]
        expected.append(int(np.sign(slope)) if abs(slope * 5) >= 1 else 0)
        pieces.append(raw)
    keys = pd.DataFrame({'symbol': [str(i) for i in range(len(pieces))], 'ts': T})
    y = dd.targets(pd.concat(pieces).sample(frac=1, random_state=5), keys)
    assert y.slope4.tolist() == expected


def test_conditional_sign_uses_only_moves() -> None:
    p = np.array([[0.05, 0.2, 0.75], [0.75, 0.2, 0.05], [0.02, 0.92, 0.06], [0.06, 0.92, 0.02]])
    y = np.array([1, -1, 0, 0], dtype='int8')
    result = dd.evaluate(y, p, {'weight': 1.0, 'rare_cut': 0.6}, dd.base_rates(y))
    assert result['macro_f1'] == 1
    assert result['coverage'] == result['rare']['coverage'] == 0.5
    assert result['move']['auc'] == result['up_given_move']['auc'] == 1
    assert result['move']['ece10'] == pytest.approx(0.14)
    assert result['up_given_move']['brier'] == pytest.approx((0.05 / 0.8) ** 2)


def test_two_stage_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dd, 'OUTPUT', tmp_path / 'result.json')
    x = pd.DataFrame(np.random.default_rng(3).uniform(size=(120, len(dd.COLS))), columns=dd.COLS)
    movement = (x.iloc[:, 0].to_numpy() > 0.5).astype('int8')
    sign = (x.iloc[:, 1].to_numpy() > 0.5).astype('int8')
    model = dd.Model(dd.fit(x, movement, True), dd.fit(x, sign, True))
    selected = 'two_stage4'
    weights = dd.save_selected('late', selected, model)
    meta = {'selected': selected, 'weights': weights, 'validation': {selected: {'weight': 0.7}}}
    dd.OUTPUT.write_text(json.dumps({'folds': {'late': meta}}))
    restored, policy = dd.load_selected()
    assert policy['weight'] == 0.7
    p = restored.predict(x)
    np.testing.assert_array_equal(p, model.predict(x))
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert model.sign is not None
    np.testing.assert_allclose(p[:, 1], model.net.predict_proba(x, thread_count=1)[:, 0])
    np.testing.assert_allclose(
        p[:, 2] / (p[:, 0] + p[:, 2]), model.sign.predict_proba(x, thread_count=1)[:, 1]
    )
    with pytest.raises(ValueError, match='invalid Decision features'):
        restored.predict(x.iloc[:, ::-1])
    (tmp_path / weights['net']['file']).write_bytes(b'bad')
    with pytest.raises(ValueError, match='model_hash'):
        dd.load_selected()
