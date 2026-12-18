"""Record the active models separately from their legacy training metadata."""

import json

from mock_receiver import EXTERNAL, OUTPUT_CONTRACT
from prepare import ROOT, save
from stack.engine import Engine


def write_manifest() -> None:
    e = Engine()
    path = ROOT / 'manifests/model-manifest.json'
    m = json.loads(path.read_text())
    m.update(
        release='MarketScreener-3.2.0',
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
    m['decision'] = {
        'version': e.decision.version,
        'class_order': ['SELL', 'NONE', 'BUY'],
        'wire_abstention': None,
        'estimator': 'configs/decision.json',
        'threshold': e.decision.threshold,
        'input': 'frozen Direction and primary Turn alerts on the same snapshot',
        'base_model': e.decision.base,
        'target': 'signed change of close at t+5 >= one prior ATR(30), no truth gate on Turn',
        'available_after_ms_from_open': 360000,
        'meta_train_days': [17, 18, 19],
        'calibration_days': [20, 21],
        'retention_on_validation': 0.25,
    }
    m['state'].update(
        classes=list(EXTERNAL.values()), internal_to_public=EXTERNAL, version=e.direction.version
    )
    m.pop('files', None)
    save(path, m)


if __name__ == '__main__':
    write_manifest()
