"""Read only the authorised minute windows. Persist via the existing local receiver."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import ssl
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from shutil import disk_usage

import httpx

from continuous_data import LABEL_VERSION
from ds64 import DEFAULT_MAX_DELAY_MS
from labels_v1 import MINUTE_MS as M
from mock_receiver import utc_ms
from stack.db import Record, connect, migrate
from stack.live_evaluation import evaluate_live
from stack.runtime import Runtime

URL = 'https://ms.2eng.ru/api/ml/ds/feature-windows'
PARAMS = {'contractVersion': 'model-window-64x6-v1', 'lookbackSteps': 64, 'readyOnly': 'true'}
VERSION = 'market-1m-v32/d305a18cad554db8'
OFFSET_MS = 35_000
TAIL = 10
MAX_BODY = 8 * 1024**2


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).isoformat(timespec='seconds')


def save(path: Path, data: Record) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def request_once(client: httpx.Client, receiver: Runtime) -> Record:
    """Only one GET. Do not follow redirects or log server payloads."""
    with client.stream('GET', URL, params=PARAMS) as response:
        if response.status_code != 200:
            return {'http': response.status_code}
        buf = bytearray()
        for chunk in response.iter_bytes():
            if len(buf) + len(chunk) > MAX_BODY:
                raise ValueError('oversize')
            buf.extend(chunk)
        received = utc_ms()
    body = json.loads(buf)
    if not isinstance(body, dict) or not isinstance(body.get('items'), list) or len(body['items']) > 1024:
        raise ValueError('invalid_envelope')
    results = receiver.receive(body, received)
    return {
        'http': 200,
        'received_ms': received,
        'committed_ms': utc_ms(),
        'bytes': len(buf),
        'items': len(results),
        'outcomes': dict(Counter(r.get('reason') or r['status'] for r in results)),
    }


def checkpoint(rt: Runtime, folder: Path, start: int, minutes: int, *, final: bool = False) -> None:
    until = start + minutes * M
    cutoff = utc_ms()
    metrics = evaluate_live(rt.db, rt.engine.version, start, until, as_of_ms=cutoff)
    metrics['before_next_close'] = evaluate_live(
        rt.db,
        rt.engine.version,
        start,
        until,
        max_latency_ms=M,
        as_of_ms=cutoff,
    )
    name = 'final' if final else f'first-{minutes}m'
    save(folder / f'{name}.json', metrics)


def collect(folder: Path, client: httpx.Client, minutes: int) -> None:
    if minutes < 1 or minutes > 1440:
        raise ValueError('duration_out_of_range')
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / 'holdout.sqlite'
    path.touch(mode=0o600, exist_ok=False)
    db = connect('sqlite:///' + str(path.resolve()))
    migrate(db)
    rt = Runtime(db, 'minimal')
    model = rt.engine
    if model.version != VERSION or rt.delay != DEFAULT_MAX_DELAY_MS or LABEL_VERSION != '1.2.1':
        raise ValueError('changed_protocol')
    start = (utc_ms() // M + 1) * M
    end = start + minutes * M
    save(
        folder / 'plan.json',
        {
            'start_ms': start,
            'end_ms': end,
            'start_utc': iso(start),
            'end_utc': iso(end),
            'stop_utc': iso(end + TAIL * M),
            'duration_minutes': minutes,
            'offset_ms': OFFSET_MS,
            'version': model.version,
            'label_version': LABEL_VERSION,
            'policy': model.spec,
            'decision_version': model.decision.version,
            'decision_threshold': model.decision.threshold,
            'max_delay_ms': rt.delay,
            'pid': os.getpid(),
        },
    )
    failures = 0
    reason = 'complete'
    with (folder / 'polls.jsonl').open('x') as log:
        for i in range(minutes + TAIL):
            due = start + i * M + OFFSET_MS
            time.sleep(max(0, due - utc_ms()) / 1000)
            if disk_usage(folder).free < 2 * 1024**3:
                reason = 'low_disk_space'
                break
            now = utc_ms()
            row: Record = {'minute': i, 'started_ms': now, 'scheduled_ms': due}
            if now - due > 10_000:
                row['error'] = 'missed_slot'
            else:
                try:
                    row.update(request_once(client, rt))
                except (httpx.HTTPError, ValueError, RecursionError) as exc:
                    row['error'] = type(exc).__name__
            row['finished_ms'] = utc_ms()
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            success = 'received_ms' in row
            if row.get('error') != 'missed_slot':
                failures = 0 if success else failures + 1
            if row.get('http', 200) in range(300, 500) or failures >= 5:
                reason = 'http_or_contract_failure'
                break
            if i + 1 in (15, 65) and i + 1 - 5 < minutes:
                checkpoint(rt, folder, start, i + 1 - 5)
    if reason == 'complete':
        checkpoint(rt, folder, start, minutes, final=True)
    save(folder / 'finished.json', {'reason': reason, 'time_utc': iso(utc_ms())})
    db.dispose()
    if reason != 'complete':
        raise RuntimeError(reason)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--minutes', type=int, default=1440)
    args = parser.parse_args()
    os.umask(0o077)
    value = getpass.getpass('API login:password (hidden): ') if sys.stdin.isatty() else sys.stdin.readline()
    login, _, password = value.rstrip('\r\n').partition(':')
    if not (login and password):
        parser.error('Expected a non-empty login and password separated by a colon')
    with httpx.Client(
        auth=(login, password),
        verify=ssl.create_default_context(),
        timeout=15.0,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        collect(args.folder, client, args.minutes)


if __name__ == '__main__':
    main()
