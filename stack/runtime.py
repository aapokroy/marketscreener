"""Independent delivery namespaces. Replay time is separate from system time."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from threading import RLock
from uuid import uuid4

import numpy as np
import pandas as pd
from catboost import CatBoostError
from sqlalchemy import Connection, select
from sqlalchemy import Engine as Database

from continuous_data import LABEL_VERSION
from ds64 import CONTRACT, DEFAULT_MAX_DELAY_MS, envelope_time, read_item
from labels_v1 import MINUTE_MS as M
from mock_receiver import FEATURE_SCHEMA_VERSION, OUTPUT_CONTRACT, SKIPS, WARMUP, rejected, utc_ms
from prepare import ROOT
from stack import metrics as met
from stack import schema as s
from stack.db import Record, write
from stack.engine import Engine, InvalidFeatures
from stack.evaluator import evaluate
from stack.secondary import Secondary
from stack.storage import observations, persist, put
from stack.tape import load_tape
from window64 import COLUMNS


def verify_release(root: Path, model_version: str) -> None:
    manifest = json.loads((root / 'manifests/model-manifest.json').read_text())
    if (
        manifest['model_version'] != model_version
        or manifest['label_version'] != LABEL_VERSION
        or manifest['schema'] != FEATURE_SCHEMA_VERSION
        or manifest['output_contract'] != OUTPUT_CONTRACT
    ):
        raise ValueError('incompatible_release')
    for path, digest in manifest['files'].items():
        if sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'release_file_mismatch: {path}')


class Runtime:
    def __init__(self, db: Database, mode: str, tape_path: Path | None = None) -> None:
        met.register_skip_reasons(*SKIPS, *WARMUP, 'duplicate', 'warmup')
        self.db = db
        self.lock = RLock()
        self.engine = Engine()
        verify_release(ROOT, self.engine.version)
        self.secondary = Secondary(self.engine)
        self.versions = [self.engine.version, self.engine.baseline_version]
        self.delay = int(os.getenv('MS_MAX_DELAY_MS', str(DEFAULT_MAX_DELAY_MS)))
        if self.delay < 0:
            raise ValueError('invalid_delay_limit')
        self.profile = mode
        self.demo = mode != 'minimal'
        self.synthetic = tape_path is None
        self.tape = load_tape(tape_path) if self.demo else {}
        with write(db) as c:
            for head, turn in zip(self.versions, [self.engine.turn, self.engine.baseline], strict=True):
                if not c.scalar(select(s.models.c.version).filter_by(version=head)):
                    put(
                        c,
                        s.models,
                        [
                            {
                                'version': head,
                                'info': {
                                    'event': turn.version,
                                    'state': self.engine.direction.version,
                                    'cut': turn.policy['cut'],
                                    'weight': self.engine.direction.policy['weight'],
                                    'margin': self.engine.direction.margin,
                                },
                            }
                        ],
                    )
            if self.demo:
                self.grid = next(iter(self.tape.values())).timestamp.to_numpy()
                h = sha256(str(self.versions).encode())
                for symbol, df in self.tape.items():
                    h.update(symbol.encode())
                    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
                # Old demo predictions are immutable. Reproduce the same prefix in a
                # new namespace on upgrade, retaining its cursor only for the same tape.
                legacy = h.hexdigest()
                h.update(self.secondary.decision_version.encode())
                self.fingerprint = h.hexdigest()
                old = c.execute(select(s.replay)).mappings().first()
                if old and old.fingerprint == legacy:
                    self._reset(c, position=old.position, speed=old.speed)
                elif not old or old.fingerprint != self.fingerprint:
                    self._reset(c)
                else:
                    c.execute(s.replay.update().values(playing=False, updated=utc_ms()))

    def _infer(self, windows: list[pd.DataFrame]) -> tuple[list[Record | None], list[Record | None]]:
        with self.lock, met.inference.time(), np.errstate(over='ignore', invalid='ignore'):
            main = self.engine.predict(windows)
            comparison = self.engine.predict(windows, baseline=True)
            additions = self.secondary.predict(windows, main)
            for forecast, extra in zip(main, additions, strict=True):
                if forecast is not None:
                    if extra is None:
                        raise ValueError('missing_secondary')
                    forecast.update(extra)
            return main, comparison

    def receive(self, body: Record, now: int) -> list[Record]:
        return self._process([(body, now)])

    def _process(
        self, packets: list[tuple[Record, int]], *, run: str = 'api', connection: Connection | None = None
    ) -> list[Record]:
        items: list[Record] = []
        generated: list[int] = []
        received: list[int] = []
        for body, now in packets:
            stamp = envelope_time(body, now)
            count = len(body['items'])
            met.size.observe(count)
            items.extend(body['items'])
            generated.extend([stamp] * count)
            received.extend([now] * count)
        results = [rejected('invalid_item') for _ in items]
        frames = []
        indices = []
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            symbol = item.get('symbol')
            if item.get('state') == 'WARMUP':
                reason = item.get('reason')
                results[i] = rejected(reason if reason in WARMUP else 'warmup', skip=True, symbol=symbol)
                continue
            try:
                if isinstance(symbol, str) and len(symbol) > 100:
                    raise ValueError('invalid_symbol')
                frames.append(read_item(item, generated[i], received[i], max_delay_ms=self.delay))
                indices.append(i)
            except (TypeError, ValueError, OverflowError) as ex:
                reason = str(ex) if isinstance(ex, ValueError) else 'invalid_matrix'
                results[i] = rejected(reason, skip=reason in SKIPS, symbol=symbol)
        # Different heads can reject different blocks. Each retry must shrink the batch.
        try:
            while True:
                try:
                    main, alt = self._infer(frames)
                    break
                except InvalidFeatures as exc:
                    if not exc.indices or not exc.indices.issubset(range(len(frames))):
                        raise
                    for j in sorted(exc.indices, reverse=True):
                        idx = indices.pop(j)
                        frames.pop(j)
                        results[idx] = rejected('invalid_features', symbol=items[idx]['symbol'])
        except (CatBoostError, ValueError, ArithmeticError, RuntimeError) as exc:
            met.log.error('inference_failed', error=type(exc).__name__, windows=len(indices))
            for idx in indices:
                results[idx] = rejected('model_error', symbol=items[idx]['symbol'])
            indices, frames, main, alt = [], [], [], []
        transaction = write(self.db) if connection is None else nullcontext(connection)
        with met.db_time.time(), transaction as c:
            valid = persist(
                c, run, frames, main, alt, [generated[i] for i in indices], [received[i] for i in indices]
            )
            for i, output in zip(indices, valid, strict=True):
                results[i] = output
            observations(c, run, items, results, generated, received)
            if not self.demo:
                # Minimal mode has no background worker to drain any remaining instruments.
                evaluate(c, limit=None)
        return results

    def _advance(self, c: Connection, run: str, start: int, end: int) -> None:
        packets: list[tuple[Record, int]] = []
        for i in range(start, end + 1):
            items = []
            t = int(self.grid[i])
            for symbol, history in self.tape.items():
                w = history.iloc[i - 63 : i + 1].copy()
                # For the synthetic tape only, occasionally revise an initial close on the next tick.
                if self.synthetic and i % 17 == 0:
                    w.at[w.index[-1], 'close'] = float((w.high.iloc[-1] + w.low.iloc[-1]) / 2)
                    w.at[w.index[-1], 'rd_value'] += 0.5
                items.append(
                    {
                        'state': 'READY',
                        'reason': None,
                        'symbol': symbol,
                        'pointsCollected': 64,
                        'expectedPoints': 64,
                        'windowStartTimestamp': t - 63 * M,
                        'windowEndTimestamp': t,
                        'features': w[COLUMNS].to_numpy().tolist(),
                    }
                )
            body = {
                'contractVersion': CONTRACT,
                'timeframe': '1m',
                'lookbackSteps': 64,
                'featureColumns': COLUMNS,
                'generatedAt': t + M,
                'items': items,
            }
            packets.append((body, t + M))
        results = self._process(packets, run=run, connection=c)
        if any(row['status'] == 'ERROR' for row in results):
            raise ValueError('replay_failed')

    def _reset(self, c: Connection, position: int = 179, speed: float = 2.0) -> None:
        run = uuid4().hex
        pos = min(position, len(self.grid) - 1)
        for start in range(63, pos + 1, 120):
            self._advance(c, run, start, min(pos, start + 119))
        evaluate(c)
        put(
            c,
            s.replay,
            [
                {
                    'id': 1,
                    'run': run,
                    'position': pos,
                    'playing': False,
                    'speed': speed,
                    'updated': utc_ms(),
                    'fingerprint': self.fingerprint,
                }
            ],
            replace=True,
        )

    def control(self, action: str, speed: float | None = None) -> None:
        if not self.demo:
            raise ValueError('no_demo')
        with write(self.db) as c:
            if action == 'restart':
                self._reset(c)
                return
            row = c.execute(select(s.replay)).mappings().one()
            now = utc_ms()
            pos, playing, rate, updated = row.position, row.playing, row.speed, now
            advance = 0
            if action == 'play':
                playing = True
            elif action == 'pause':
                playing = False
            elif action == 'step':
                playing, advance = False, 1
            elif action == 'speed' and speed:
                rate = speed
            elif action == 'tick':
                if not playing:
                    return
                advance = min(30, int((now - row.updated) * rate / 1000))
                if advance < 1:
                    return
                updated = row.updated + round(advance * 1000 / rate)
            else:
                raise ValueError('invalid_replay_action')
            if advance and pos < len(self.grid) - 1:
                last = min(len(self.grid) - 1, pos + advance)
                self._advance(c, row.run, pos + 1, last)
                pos = last
            c.execute(
                s.replay.update().values(
                    position=pos, playing=playing and pos < len(self.grid) - 1, speed=rate, updated=updated
                )
            )
