"""Local 1m dry run. Score one DS snapshot and accept each key once."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
from hashlib import sha256
from math import isclose
from threading import Lock

import numpy as np
import pandas as pd
from catboost import CatBoostError

from continuous_data import MOMENTS
from ds64 import (
    DEFAULT_MAX_DELAY_MS,
    DSModel,
    Payload,
    envelope_time,
    read_item,
    timestamp,
)
from features import _computed
from labels_v1 import MINUTE_MS
from signals64 import extra
from stack.decision import Decision
from stack.turn import BUDGET, Turn
from stack.turn_features import BASE, recent
from train import NAMES

OUTPUT_CONTRACT = 'marketscreener-mock-1m-v3'
FEATURE_SCHEMA_VERSION = 'ohlcv-64x6-1m-v1.3.0'
EVENTS = ('TURN_DOWN', 'NO_TURN', 'TURN_UP')
STATES = ('DOWN', 'FLAT', 'UP')
EXTERNAL = dict(zip(STATES, ('SELL_HOLD', 'NEUTRAL', 'BUY_HOLD'), strict=True))


def model_version(prefix: str, turn: str, direction: str) -> str:
    versions = [turn, direction, FEATURE_SCHEMA_VERSION]
    return prefix + '/' + sha256(json.dumps(versions).encode()).hexdigest()[:16]


def suppress_expired(result: Payload) -> None:
    """The fifth future close occurs six minutes after the anchor's opening."""
    if (
        result.get('decision_model_version') is not None
        and result['createdAt'] >= result['windowEndTimestamp'] + 6 * MINUTE_MS
    ):
        result.update(decision=None, decision_reason='expired', decision_probability=None)


def public_result(result: Payload) -> Payload:
    if result.get('status') != 'OK':
        return result
    return {
        **result,
        'predicted_turn_state': EXTERNAL[result['predicted_turn_state']],
        'state_probabilities': {EXTERNAL[k]: p for k, p in result['state_probabilities'].items()},
    }


SKIPS = ('stale_data', 'model_delay_exceeded', 'open_bar', 'zero_atr')
WARMUP = ('missing_joined_rows', 'gap_detected', 'stale_data', 'not_enough_points')


def utc_ms() -> int:
    return time.time_ns() // 1_000_000


def rejected(reason: str, *, skip: bool = False, symbol: object = None) -> Payload:
    result: Payload = {
        'contractVersion': OUTPUT_CONTRACT,
        'status': 'SKIP' if skip else 'ERROR',
        'reason': reason,
    }
    if isinstance(symbol, str) and symbol.strip() and symbol.isprintable():
        result['symbol'] = symbol
    return result


def named(head: Payload, labels: tuple[str, ...]) -> tuple[str, dict[str, float]]:
    probabilities = dict(zip(labels, head['probabilities'], strict=True))
    if (
        head['classes'] != [-1, 0, 1]
        or head['prediction'] not in (-1, 0, 1)
        or not all(0 <= p <= 1 for p in probabilities.values())
        or not isclose(sum(probabilities.values()), 1)
    ):
        raise ValueError('invalid_head')
    return labels[head['prediction'] + 1], probabilities


class ScalarTurn:
    """Scalar reference for the public mock, independent of the service batch adapter."""

    def __init__(self) -> None:
        self.family = Turn()
        self.version = f'{self.family.version}@{BUDGET}'
        self.policy = {'cut': self.family.cut(BUDGET)}

    def predict(self, bars: pd.DataFrame) -> Payload:
        b = bars.reset_index(drop=True)
        idx = np.array([63])
        design = pd.concat(
            [_computed(b, 0).iloc[idx].astype('float32'), extra(b, use_rd=False).iloc[idx]], axis=1
        )
        frame = pd.concat([design[BASE].reset_index(drop=True), recent(b, idx)], axis=1)
        if not frame.atr_pct.iloc[0]:
            raise ValueError('zero_atr')
        r = self.family.score(b, idx, frame).iloc[0]
        p, u = float(r.event), float(r.up)
        return {
            'classes': [-1, 0, 1],
            'probabilities': [p * (1 - u), 1 - p, p * u],
            'prediction': int(r.side) if r.score >= self.policy['cut'] else 0,
            'modelVersion': self.version,
            'score': float(r.score),
        }


class MockReceiver:
    """One local recipient. Provide a persistent SQLite path to deduplicate across restarts."""

    feature_schema_version = FEATURE_SCHEMA_VERSION

    def __init__(
        self,
        *,
        max_delay_ms: int = DEFAULT_MAX_DELAY_MS,
        legacy: bool = False,
        db_path: str = ':memory:',
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        if type(max_delay_ms) is not int or max_delay_ms < 0:
            raise ValueError('invalid_delay_limit')
        self.max_delay_ms = max_delay_ms
        self.clock_ms = clock_ms
        self.turn = DSModel('turn', aligned=True) if legacy else ScalarTurn()
        self.direction = DSModel('direction')
        if (
            self.direction.name != 'direction_ols'
            or self.direction.model.feature_names_ != [*NAMES, *MOMENTS]
            or not 0 < self.direction.policy['weight'] <= 1
            or not 0 < self.direction.margin <= 1
            or not 0 < self.turn.policy['cut']
        ):
            raise ValueError('incompatible_models')
        self.decision = None if legacy else Decision()
        prefix = 'joint-1m-v1' if legacy else 'market-1m-v31'
        self.model_version = model_version(prefix, self.turn.version, self.direction.version)
        if self.decision is not None:
            self.model_version = self.decision.joint_version(self.model_version)
        self._lock = Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        try:
            self._db.execute('CREATE TABLE IF NOT EXISTS accepted (processing_id TEXT PRIMARY KEY)')
            self._db.execute('SELECT processing_id FROM accepted LIMIT 0')
        except sqlite3.Error:
            self._db.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def score_envelope(self, request: Payload, *, now_ms: int) -> list[Payload]:
        """now_ms is receipt time. With no clock, replay freezes time at receipt."""
        try:
            generated = envelope_time(request, now_ms)
        except ValueError as error:
            results = [rejected(str(error))]
        else:
            results = [public_result(self._item(item, generated, now_ms)) for item in request['items']]
        if self.decision is None:
            for row in results:
                row['contractVersion'] = 'marketscreener-mock-1m-v2'
        return results

    def _item(self, item: object, generated: int, received: int) -> Payload:
        if not isinstance(item, dict):
            return rejected('invalid_item')
        symbol = item.get('symbol')
        if item.get('state') == 'WARMUP':
            reason = item.get('reason')
            return rejected(reason if reason in WARMUP else 'warmup', skip=True, symbol=symbol)
        try:
            bars = read_item(item, generated, received, max_delay_ms=self.max_delay_ms)
        except (ValueError, TypeError, OverflowError) as error:
            reason = str(error) if isinstance(error, ValueError) else 'invalid_matrix'
            return rejected(reason, skip=reason in SKIPS, symbol=symbol)
        end = item['windowEndTimestamp']
        key = json.dumps([symbol, '1m', end, self.model_version])
        processing_id = sha256(key.encode()).hexdigest()
        with self._lock:
            try:
                direction = self.direction.predict(bars)
                try:
                    head = self.turn.predict(bars)
                    event, event_p = named(head, EVENTS)
                except ValueError as error:
                    if str(error) != 'zero_atr':
                        raise
                    event, event_p = None, None
                state, state_p = named(direction, STATES)
                heads: Payload = {
                    'predicted_turn_event': event,
                    **({'event_reason': 'zero_atr'} if event is None else {}),
                    'event_probabilities': event_p,
                    'predicted_turn_state': state,
                    'state_probabilities': state_p,
                    'model_version': self.model_version,
                    'feature_schema_version': self.feature_schema_version,
                    'event_model_version': self.turn.version,
                    'state_model_version': self.direction.version,
                }
                if self.decision is not None:
                    heads.update(
                        turn_score=head['score'] if event is not None else None,
                        turn_threshold=self.turn.policy['cut'],
                        target_fp_hour=BUDGET,
                    )
                    heads.update(self.decision.predict(heads))
                created = received if self.clock_ms is None else timestamp(self.clock_ms())
                if created < received:
                    return rejected('invalid_clock', symbol=symbol)
            except (
                CatBoostError,
                ValueError,
                ArithmeticError,
                LookupError,
                TypeError,
                RuntimeError,
            ):
                return rejected('model_error', symbol=symbol)
            result = {
                'contractVersion': OUTPUT_CONTRACT,
                'status': 'OK',
                'processingId': processing_id,
                'symbol': symbol,
                'timeframe': '1m',
                'windowEndTimestamp': end,
                'windowCloseTimestamp': end + MINUTE_MS,
                'generatedAt': generated,
                'receivedAt': received,
                'createdAt': created,
                'ageFromCloseMs': received - end - MINUTE_MS,
                'price': float(bars.close.iloc[-1]),
                **heads,
            }
            suppress_expired(result)
            # Accepted IDs only. Neither past bars nor past predictions enter inference.
            try:
                with self._db:
                    insert = self._db.execute(
                        'INSERT INTO accepted(processing_id) VALUES (?) ON CONFLICT DO NOTHING',
                        (processing_id,),
                    )
            except sqlite3.Error:
                return rejected('receipt_error', symbol=symbol)
            if not insert.rowcount:
                return rejected('duplicate', skip=True, symbol=symbol)
            return result


def main() -> int:
    parser = argparse.ArgumentParser(description='Score stdin locally. No outbound transport.')
    parser.add_argument('--as-of-ms', type=int, help='Fixed receipt and creation time for replay')
    parser.add_argument('--max-delay-ms', type=int, default=DEFAULT_MAX_DELAY_MS)
    parser.add_argument('--db-path', default=':memory:', help='Optional SQLite path for persistent IDs')
    args = parser.parse_args()
    clock = utc_ms if args.as_of_ms is None else None
    try:
        request = json.load(sys.stdin)
        received = utc_ms() if args.as_of_ms is None else args.as_of_ms
    except (ValueError, RecursionError):
        print(json.dumps([rejected('invalid_json')]))
        return 1
    try:
        with closing(
            MockReceiver(
                db_path=args.db_path,
                max_delay_ms=args.max_delay_ms,
                clock_ms=clock,
            )
        ) as mock:
            responses = mock.score_envelope(request, now_ms=received)
    except (OSError, sqlite3.Error, ValueError, LookupError, TypeError, CatBoostError):
        print(json.dumps([rejected('receiver_unavailable')]))
        return 1
    print(json.dumps(responses, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
