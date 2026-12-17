"""Record the active two heads separately from their legacy training metadata."""

import json
from hashlib import file_digest

from mock_receiver import EXTERNAL, OUTPUT_CONTRACT
from prepare import ROOT, save
from stack.engine import Engine


def write_manifest() -> None:
    e = Engine()
    path = ROOT / 'manifests/model-manifest.json'
    m = json.loads(path.read_text())
    m.update(
        release='MarketScreener-3.1.0',
        model_version=e.version,
        base_version=e.source_version,
        output_contract=OUTPUT_CONTRACT,
    )
    m['event'].update(
        cut=e.spec['turn_cut'],
        version=e.turn.version,
        unavailable='zero_atr',
        estimator='experiment/turn_range/bundle/family.json',
        fp_hour=e.spec['fp_hour'],
        comparison=e.baseline_version,
        balance_cut=e.baseline.policy['cut'],
        probabilities='auxiliary 3C',
        calibration_days=[20, 21],
    )
    m['state'].update(
        classes=list(EXTERNAL.values()), internal_to_public=EXTERNAL, version=e.direction.version
    )
    for name in [
        *m['files'],
        *[
            str(p.relative_to(ROOT))
            for p in (ROOT / 'experiment/turn_range/bundle').glob('*')
            if p.suffix in {'.cbm', '.json'}
        ],
        'experiment/turn_range/front.csv',
        'stack/turn.py',
        'stack/turn_features.py',
        'manifests/service-model.json',
        'experiment/continuous64/late_turn_0.cbm',
        'experiment/continuous64/late_turn_0.json',
    ]:
        with (ROOT / name).open('rb') as stream:
            m['files'][name] = file_digest(stream, 'sha256').hexdigest()
    save(path, m)


if __name__ == '__main__':
    write_manifest()
