"""Produce the deployment manifest exclusively from validation and trained weights."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from prepare import OUT
from stack.frozen import DECISION_POLICY, PATH, identifier


def freeze(fold: str) -> dict[str, Any]:
    folder = OUT / 'threshold_study'
    cal = json.loads((folder / f'{fold}_calibration.json').read_text())
    df = pd.read_csv(folder / f'{fold}_options.csv', float_precision='round_trip')
    rows = df[(df['bound'] == 'lower') & (df.minimum == 0.225)]
    if (rows.lower_120 < 0.225).any() or set(rows[rows.chosen].method) != {'joint'}:
        raise ValueError('invalid_selection')
    cuts = {
        method: group.set_index('side', verify_integrity=True).cut.to_dict()
        for method, group in rows.groupby('method')
    }
    model = json.loads((OUT / 'lab21/selective.json').read_text())[fold]['heads']['joint']
    spec = {
        'turn': cal['turn_version'],
        'direction': cal['direction_version'],
        'turn_cut': cal['optimum']['cut'],
        'decision': DECISION_POLICY,
        'sha256': model['sha256'],
        'minimum': 0.225,
        'cuts': cuts,
    }
    return {'version': identifier(spec), 'policy': spec}


if __name__ == '__main__':
    PATH.write_text(json.dumps({fold: freeze(fold) for fold in ('early', 'late')}, indent=2) + '\n')
