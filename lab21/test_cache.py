"""Small cache checks without the October archive or the user's research cache."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ds64 import one_anchor
from lab21 import cache
from labels_v1 import DAY_MS, HISTORY
from labels_v1 import MINUTE_MS as M
from tf_bars import SHORT, TF
from tf_combine import inputs
from tf_local import LocalDecision


def window(phase: int) -> pd.DataFrame:
    close = 100.0 + np.sin(np.arange(HISTORY))
    close[-1] = 90.0
    return pd.DataFrame(
        {
            'symbol': 'A',
            'timestamp': DAY_MS + (np.arange(-HISTORY, 0) + phase) * M,
            'rd_value': 0.0,
            'open': close,
            'high': close + 0.2,
            'low': close - 0.2,
            'close': close,
            'volume': np.arange(HISTORY, dtype='float64'),
        }
    )


@pytest.mark.parametrize('fold', ['early', 'late'])
@pytest.mark.parametrize('phase', [0, 4, 14])
def test_short_inputs_match_independent_64_bar_model(fold: str, phase: int) -> None:
    model = LocalDecision(fold)
    bars = window(phase)
    t = int(bars.timestamp.iat[-1])
    row = one_anchor(bars, 0).assign(ts=t, symbol='A', turn=1, direction=-1, next_5=91.0)
    base = cache.minute_inputs(row.reset_index(drop=True), model, 1)
    assert base.decision.iat[0] == 1
    pieces = [base, *(cache.higher_inputs(bars, base, head) for head in model.higher.values())]
    actual = pd.concat(pieces, axis=1)
    reference = model.score(bars, t + M)['inputs']
    expected = []
    for tag in ('1m', *(TF[size] for size in SHORT)):
        for task in ('direction', 'turn'):
            expected.extend(reference[tag][task][i] for i in (0, 2))
        if tag != '1m':
            assert actual[tag + '_available'].iat[0] == reference[tag]['available']
    np.testing.assert_array_equal(actual[inputs('multi')].iloc[0], np.array(expected, dtype='float32'))


@pytest.mark.parametrize('size', list(SHORT))
def test_higher_bars_reject_hidden_gap(size: int) -> None:
    raw = window(0)
    base = pd.DataFrame({'symbol': ['A'], 'ts': [DAY_MS - M], 'issued': [DAY_MS]})
    with pytest.raises(ValueError, match='missing or discontinuous'):
        cache.higher_inputs(raw.drop(index=35), base, LocalDecision().higher[size])


def test_reject_bad_zip_or_existing_cache_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    private = tmp_path / 'cache'
    monkeypatch.setattr(cache, 'CACHE', private)
    monkeypatch.setattr(cache, 'OUT', tmp_path)
    archive = tmp_path / 'fixture.zip'
    archive.write_bytes(b'wrong')
    digest = sha256(b'known').hexdigest()
    (tmp_path / 'dataset-manifest.json').write_text(json.dumps({'sha256': digest}))
    monkeypatch.delenv('TMPDIR', raising=False)
    with pytest.raises(ValueError, match='TMPDIR'):
        cache.build_minutes(archive)
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    with pytest.raises(ValueError, match='October ZIP'):
        cache.build_minutes(archive)
    assert not private.exists()
    private.mkdir()
    (private / 'preserve').write_text('existing')
    archive.write_bytes(b'known')
    with pytest.raises(FileExistsError):
        cache.build_minutes(archive)
    assert (private / 'preserve').read_text() == 'existing'
