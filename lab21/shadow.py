"""Offline demo of independent outputs on ONE 64-bar request. No DB, API calls or orders."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostError

from aligned_features import oriented
from ds64 import DSModel, envelope_time, one_anchor, read_item
from lab21.confirmation import Confirmation
from lab21.immediate import HEADS, scores
from lab21.path import RESULT, path_features
from lab21.selective import ACTIONS, oriented_meta
from labels_v1 import MINUTE_MS as M
from mock_receiver import EVENTS, SKIPS, STATES, named
from tf_local import verified

Record = dict[str, Any]
SCHEMA = 'ms-lab-shadow-1m-v1'


def version(parts: list[Any]) -> str:
    return sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def reject(reason: str, *, error: bool = False) -> Record:
    return {'status': 'ERROR' if error else 'SKIP', 'reason': reason, 'decision': None}


class Shadow:
    """A read-only replay. Independent of other items and production storage."""

    def __init__(self, fold: str = 'late') -> None:
        self.turn = DSModel('turn', aligned=True, fold=fold)
        self.direction = DSModel('direction', fold=fold)
        self.confirm = Confirmation(2, fold)
        trial = json.loads((RESULT / 'immediate.json').read_text())[fold]
        policy = json.loads((RESULT / 'selective.json').read_text())[fold]
        if (
            trial['version'] != self.turn.version
            or policy['base'] != self.turn.version
            or policy['direction'] != DSModel('direction', fold=fold, stabilize=False).version
            or policy['cut'] != self.turn.policy['cut']
            or policy['selected'] != 'joint'
            or trial['selected_by_validation_ap'] != 'average'
        ):
            raise ValueError('unsupported_version_or_policy')
        self.ensemble = {
            k: verified(RESULT / f'{fold}_{k}.cbm', trial['heads'][k]['sha256']) for k in HEADS
        }
        self.alert_cut = trial['policies']['average']['matched']['cut']
        self.rare_cut = policy['policies']['joint']['rare']
        spec = policy['heads']['joint']
        self.net = verified(RESULT / f'{fold}_select_joint.cbm', spec['sha256'])
        if (
            self.net.feature_names_ != spec['columns']
            or any(m.classes_.tolist() != [0, 1] for m in [*self.ensemble.values(), self.net])
            or not 0 < self.alert_cut < 1
            or not 0 < self.rare_cut < 1
        ):
            raise ValueError('unsupported_schema')
        self.model = version(
            [
                SCHEMA,
                fold,
                self.turn.version,
                self.direction.version,
                self.confirm.head.version,
                self.confirm.threshold,
                trial['heads'],
                self.alert_cut,
                spec,
                self.rare_cut,
            ]
        )

    def estimate(self, bars: pd.DataFrame, now: int) -> Record:
        end = int(bars.timestamp.iloc[-1])
        closed = end + M
        if not closed <= now <= closed + 5 * M:
            return reject('outside_replay_interval')
        event = self.turn.predict(bars)
        state = self.direction.predict(bars)
        event_label, pt = named(event, EVENTS)
        state_label, ps = named(state, STATES)
        q = pt['TURN_DOWN'] + pt['TURN_UP']
        sign = event['prediction']
        alt, side = 0.0, 0
        if q > 0:
            anchor = one_anchor(bars, 0).assign(ts=end)
            side = int(anchor.side.iloc[0])
            path = path_features(bars.reset_index(drop=True)).tail(1)
            if path.pop('candidate').iloc[0] != side:
                raise ValueError('inconsistent_candidate')
            x = pd.concat([oriented(anchor), path], axis=1)
            alt = float(scores(x, np.array([q]), self.ensemble).average.iloc[0])
        # Only the frozen instantaneous gate and raw current-state probabilities enter Decision.
        # The alternative model and earlier event are separate diagnostics.
        probability = None
        decision = None
        reason = 'no_turn'
        if sign:
            row = pd.DataFrame(
                [{'side': sign, 'p_turn': q, 'direction0': ps['DOWN'], 'direction2': ps['UP']}]
            )
            probability = float(self.net.predict_proba(oriented_meta(row, False), thread_count=1)[0, 1])
            reason = 'below_cut'
            if probability >= self.rare_cut:
                decision, reason = ACTIONS[sign + 1], None
        if now >= closed + 5 * M:
            decision, reason = None, 'expired_horizon'
        try:
            confirmation = self.confirm.predict(bars)
            maturity = confirmation['targetTimestamp'] + 6 * M
            confirmation['labelAvailableAt'] = maturity
            confirmation['retrospective'] = now >= maturity
        except ValueError as exc:
            if str(exc) != 'zero_atr':
                raise
            confirmation = reject('zero_atr')
        symbol = str(bars.symbol.iat[-1])
        return {
            'contractVersion': SCHEMA,
            'status': 'DRY_RUN',
            'symbol': symbol,
            'timeframe': '1m',
            'processingId': version([symbol, '1m', end, self.model]),
            'modelVersion': self.model,
            'windowEndTimestamp': end,
            'windowCloseTimestamp': closed,
            'receivedAt': now,
            'createdAt': now,
            'earliestInputsAt': closed,
            'retrospective': now >= closed + 5 * M,
            'labelAvailableAt': closed + 5 * M,
            'state': {'label': state_label, 'probabilities': ps, 'version': self.direction.version},
            'turn': {'label': event_label, 'probabilities': pt, 'version': self.turn.version},
            'alternativeTurn': {
                'score': alt,
                'threshold': self.alert_cut,
                'label': EVENTS[1 + (side if alt >= self.alert_cut else 0)],
            },
            'earlierEvent': confirmation,
            'decision': decision,
            'reason': reason,
            'decisionPolicy': 'joint-1m-val05',
            'probabilityOfJointEvent': probability,
            'threshold': self.rare_cut,
        }

    def replay(self, request: Record, now: int) -> list[Record]:
        try:
            generated = envelope_time(request, now)
        except ValueError as exc:
            return [reject(str(exc), error=True)]
        results = []
        accepted: set[str] = set()
        for item in request['items']:
            if not isinstance(item, dict):
                results.append(reject('invalid_item', error=True))
                continue
            try:
                bars = read_item(item, generated, now)
                answer = self.estimate(bars, now)
                answer['generatedAt'] = generated
                if answer['status'] == 'DRY_RUN':
                    key = answer['processingId']
                    if key in accepted:
                        answer = reject('duplicate')
                    else:
                        accepted.add(key)
            except ValueError as exc:
                cause = str(exc)
                answer = reject(cause, error=cause not in (*SKIPS, 'not_ready'))
            except (CatBoostError, ArithmeticError, TypeError, LookupError, RuntimeError):
                answer = reject('model_or_input_error', error=True)
            results.append(answer)
        return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('--as-of-ms', type=int, required=True, help='Simulated UTC receipt time in ms')
    args = parser.parse_args()
    try:
        model = Shadow()
        request = json.loads(args.request.read_text())
        output = model.replay(request, args.as_of_ms)
        print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, LookupError, CatBoostError):
        print(json.dumps([reject('model_or_input_unavailable', error=True)]))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
