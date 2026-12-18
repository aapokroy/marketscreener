"""Legacy validation policy for reproducing the F1 baseline."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

from ds64 import DSModel
from prepare import ROOT

PATH = ROOT / 'manifests/service-model.json'


def identifier(spec: dict[str, Any]) -> str:
    return (
        'market-1m-v3/'
        + sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
    )


def policy(fold: str, turn: DSModel, direction: DSModel) -> dict[str, Any]:
    record = json.loads(PATH.read_text())[fold]
    spec = record['policy']
    if (
        set(spec) != {'turn', 'direction', 'turn_cut'}
        or spec['turn'].rpartition('/')[0] != turn.version.rpartition('/')[0]
        or spec['direction'].rpartition('/')[0] != direction.version.rpartition('/')[0]
        or not 0 < spec['turn_cut'] < 1
    ):
        raise ValueError('incompatible_service_policy')
    spec.update(turn=turn.version, direction=direction.version)
    record['version'] = identifier(spec)
    return record
