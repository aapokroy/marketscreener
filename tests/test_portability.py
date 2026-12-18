"""Accept repacked datasets and estimators without weakening the input contracts."""

import json
from contextlib import closing
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import pandas as pd
import pytest
from catboost import CatBoostClassifier

import audit_rd
import ds64
import prepare
from check_period import synthetic
from mock_receiver import MockReceiver
from score_period import score
from stack.engine import Engine
from stack.runtime import verify_release


def test_data_without_checksum_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ('CACHE', 'ART', 'REPORTS', 'OUT'):
        monkeypatch.setattr(prepare, name, tmp_path)
    monkeypatch.setattr(prepare, 'SPLITS', {'train': [1]})
    bars = synthetic('DEMO', 90)
    bars['timestamp'] += pd.Timestamp('2026-10-01', tz='UTC').value // 1_000_000 - bars.timestamp.iloc[0]
    archive = tmp_path / 'sample.zip'
    with ZipFile(archive, 'w') as z:
        z.writestr('data/1m/2026-10-01/DEMO.csv', bars.to_csv(index=False))
    prepare.build(archive)
    assert len(pd.read_pickle(tmp_path / '1.pkl')) == 22

    # The synthetic RD increases at every step, so its change always has the same sign.
    for name in ('CACHE', 'WORK', 'DEST'):
        monkeypatch.setattr(audit_rd, name, tmp_path)
    monkeypatch.setattr(audit_rd, 'DAYS', [1])
    audit_rd.audit(archive)
    day = json.loads((tmp_path / 'rd_audit.json').read_text())['1']
    assert day['anchors'] == 22
    assert day['corr'] == {str(k): None for k in range(-5, 6)}


def test_repacked_weights_and_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = Engine()
    for name in ('late_policy.json', 'late_stability.json'):
        copyfile(ds64.DEST / name, tmp_path / name)
    stem = 'late_direction_ols'
    metadata = json.loads((ds64.DEST / f'{stem}.json').read_text())
    path = tmp_path / f'{stem}.json'
    path.write_text(json.dumps(metadata))
    model = CatBoostClassifier().load_model(str(ds64.DEST / f'{stem}.cbm'))
    model.get_metadata()['export'] = 'repacked'
    model.save_model(str(tmp_path / f'{stem}.cbm'))
    monkeypatch.setattr(ds64, 'DEST', tmp_path)
    engine = Engine()
    verify_release(prepare.ROOT, engine.version)
    assert original.version != engine.version
    with closing(MockReceiver()) as receiver:
        assert receiver.model_version == engine.version
        assert score(synthetic('DEMO', 90), receiver)['raw'] == 90
    metadata['columns'].reverse()
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='model_schema_mismatch'):
        ds64.DSModel('direction')
