"""Record the active three heads separately from their legacy training metadata."""

import json
from hashlib import file_digest

from mock_receiver import EXTERNAL, OUTPUT_CONTRACT
from prepare import ROOT, save
from stack.engine import Engine
from stack.secondary import Secondary


def write_manifest() -> None:
    e = Engine()
    d = Secondary(e)
    path = ROOT / 'manifests/model-manifest.json'
    m = json.loads(path.read_text())
    m.update(
        release='MarketScreener-2.4.0',
        model_version=e.version,
        base_version=e.source_version,
        output_contract=OUTPUT_CONTRACT,
    )
    m['event'].update(cut=e.spec['turn_cut'], version=e.turn.version, unavailable='zero_atr')
    m['state'].update(
        classes=list(EXTERNAL.values()), internal_to_public=EXTERNAL, version=e.direction.version
    )
    m['decision'] = {
        'estimator': 'experiment/lab21/late_select_joint.cbm',
        'version': d.decision_version,
        'cuts': d.decision_cuts,
        'horizon_minutes': 5,
        'validation_precision_lower_bound': 0.225,
    }
    for name in [
        *m['files'],
        'manifests/service-model.json',
        m['decision']['estimator'],
        'experiment/continuous64/late_turn_0.cbm',
        'experiment/continuous64/late_turn_0.json',
    ]:
        with (ROOT / name).open('rb') as stream:
            m['files'][name] = file_digest(stream, 'sha256').hexdigest()
    save(path, m)


if __name__ == '__main__':
    write_manifest()
