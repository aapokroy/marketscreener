"""Validation-only policy and the two immutable base classifiers it requires."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

from ds64 import DSModel
from prepare import ROOT

PATH = ROOT / 'manifests/service-model.json'
DECISION_POLICY = 'joint-1m-p225'


def identifier(spec: dict[str, Any]) -> str:
    return (
        'joint-1m-v2/' + sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
    )


def policy(fold: str, turn: DSModel, direction: DSModel) -> dict[str, Any]:
    record = json.loads(PATH.read_text())[fold]
    spec = record['policy']
    if (
        record['version'] != identifier(spec)
        or spec['turn'] != turn.version
        or spec['direction'] != direction.version
        or spec['minimum'] != 0.225
        or spec['decision'] != DECISION_POLICY
        or not 0 < spec['turn_cut'] < 1
        or not set(spec['cuts']['joint']) <= {'BUY', 'SELL'}
        or not all(0 < cut < 1 for cut in spec['cuts']['joint'].values())
    ):
        raise ValueError('incompatible_service_policy')
    return record
