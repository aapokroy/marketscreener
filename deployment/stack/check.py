"""Validate all Compose profiles without starting containers. Optionally emit dashboard SQL for psql."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DASHBOARDS = HERE.parents[1] / 'monitoring/grafana/dashboards'


def config(mode: str, tape: str = '') -> dict[str, Any]:
    raw = subprocess.check_output(
        ['sh', str(HERE / 'run.sh'), mode, 'config', '--format', 'json'],
        env={**os.environ, 'MS_TAPE_FILE': tape},
    )
    return json.loads(raw)


def check_stack() -> None:
    expected: set[str] = set()
    for mode, extra in (
        ('minimal', {'api'}),
        ('demo', {'postgres', 'collector', 'evaluator'}),
        ('full', {'prometheus', 'grafana'}),
        ('testing', {'locust'}),
    ):
        expected.update(extra)
        stack = config(mode)
        services = stack['services']
        assert set(services) == expected
        assert stack['name'] == f'marketscreener-{mode}'
        for service in services.values():
            assert all(port['host_ip'] == '127.0.0.1' for port in service.get('ports', []))
        assert not services.get('postgres', {}).get('ports')
        env = services['api']['environment']
        assert env['MS_MODE'] == mode
        if mode == 'minimal':
            assert env['MS_DATABASE_URL'] == 'sqlite:////data/market.db'
        else:
            assert '@postgres:5432/market' in env['MS_DATABASE_URL']
        print(mode, sorted(expected))
    api = config('demo', '/tmp/demo.json')['services']['api']
    assert api['environment']['MS_TAPE'] == '/data/demo.json'
    assert any(v.get('read_only') and v['target'] == '/data/demo.json' for v in api['volumes'])


def queries(
    source: str = 'demo',
    start: int = 0,
    stop: int = 253402300799999,
) -> Iterator[tuple[str, int, str]]:
    if source not in ('demo', 'api') or type(start) is not int or type(stop) is not int:
        raise ValueError('Invalid dashboard filters')
    uids = set()
    for path in sorted(DASHBOARDS.glob('*.json')):
        dashboard = json.loads(path.read_text())
        uids.add(dashboard['uid'])
        occupied: set[tuple[int, int]] = set()
        for panel in dashboard['panels']:
            grid = panel['gridPos']
            for x in range(grid['x'], grid['x'] + grid['w']):
                for y in range(grid['y'], grid['y'] + grid['h']):
                    assert 0 <= x < 24 and (x, y) not in occupied
                    occupied.add((x, y))
            for target in panel['targets']:
                uid = target['datasource']['uid']
                if uid == 'ms-prometheus':
                    assert target['expr']
                else:
                    assert uid == 'ms-postgres'
                    sql = target['rawSql'].replace('${source:sqlstring}', f"'{source}'")
                    sql = sql.replace('${__from}', str(start)).replace('${__to}', str(stop))
                    assert '${' not in sql and ';' not in sql
                    yield dashboard['uid'], panel['id'], sql
    assert uids == {'ms-data', 'ms-service', 'ms-quality'}


def fixture_sql() -> str:
    """Check signs, misses, empty classes, pending labels and source/version isolation in PostgreSQL."""
    panels = {i: sql for uid, i, sql in queries() if uid == 'ms-quality'}
    secondary = {i: sql for uid, i, sql in queries('demo', 180000, 180000) if uid == 'ms-quality'}
    # For A, one hit, one wrong sign, one missed event and two extra alarms.
    # Per-class state F1 values are 1/2, 3/4 and 0, including the absent class.
    return f"""
DO $fixture$
BEGIN
  IF NOT (
    WITH ms_quality(version,mode,ts,event,actual_event,state,actual_state) AS (
      VALUES
        ('v/aaaaaaa1','demo',1,'TURN_UP',  'TURN_UP',  'UP',  'UP'),
        ('v/aaaaaaa1','demo',2,'TURN_UP',  'TURN_DOWN','UP',  'DOWN'),
        ('v/aaaaaaa1','demo',3,'NO_TURN',  'TURN_UP',  'DOWN','UP'),
        ('v/aaaaaaa1','demo',4,'TURN_DOWN','NO_TURN',  'DOWN','DOWN'),
        ('v/aaaaaaa1','demo',5,'NO_TURN',  'NO_TURN',  'DOWN','DOWN'),
        ('v/aaaaaaa1','demo',6,'TURN_DOWN',NULL,       'DOWN','DOWN'),
        ('v/aaaaaaa1','demo',7,'TURN_DOWN','NO_TURN',  'FLAT',NULL),
        ('v/bbbbbbb2','demo',1,'NO_TURN',  'NO_TURN',  'FLAT','FLAT'),
        ('v/ccccccc3','demo',1,'TURN_UP',  NULL,       'UP',  NULL),
        ('v/ddddddd4','api', 1,'TURN_DOWN','TURN_DOWN','DOWN','DOWN')
    ), turn(v,label,n,p,prec,rec,f1) AS (
      {panels[2]}
    ), state_scores(v,label,n,p,prec,rec,f1) AS (
      {panels[4]}
    )
    SELECT
      (SELECT count(*) = 8 FROM turn)
      AND (SELECT count(*) = 8 FROM state_scores)
      AND EXISTS (SELECT FROM turn WHERE v='aaaaaaa' AND label='TURN ±' AND n=3 AND p=4
                  AND prec=0.25 AND rec=0.3333 AND f1=0.2857)
      AND EXISTS (SELECT FROM turn WHERE v='bbbbbbb' AND label='TURN ±' AND n=0 AND p=0
                  AND prec IS NULL AND rec IS NULL AND f1=0)
      AND EXISTS (SELECT FROM state_scores WHERE v='aaaaaaa' AND label='Макро'
                  AND n=6 AND p=6 AND f1=0.4167)
      AND EXISTS (SELECT FROM state_scores WHERE v='bbbbbbb' AND label='Макро' AND f1=0.3333)
  ) THEN RAISE EXCEPTION 'Unexpected event F1 or state macro F1'; END IF;
  IF NOT (
    WITH ms_quality(version,mode,ts,symbol,event,actual_event) AS (
      SELECT v, 'demo', 1, 'TEST' || i, 'TURN_DOWN', 'TURN_DOWN'
      FROM generate_series(1,31) AS series(i) CROSS JOIN (VALUES ('v/aaaaaaa1'), ('v/bbbbbbb2')) AS pair(v)
    ), busiest_tickers(v,ticker,n,events,f1) AS (
      {panels[7]}
    )
    SELECT count(*)=60 AND count(DISTINCT ticker)=30 AND min(f1)=1 FROM busiest_tickers
  ) THEN RAISE EXCEPTION 'Expected 30 tickers with both model versions'; END IF;
  IF NOT (
    WITH ms_secondary(version, mode, ts, decision_version, decision, decision_reason) AS (
      VALUES
        ('v/x','demo',300000,'d/b','SELL',NULL),
        ('v/x','demo',180000,'d/b','BUY',NULL),
        ('v/x','demo',180000,'d/b',NULL,'expired_horizon'),
        ('v/x','api', 180000,'d/b','SELL',NULL)
    ), decisions(v,d,missing,n,buys,sells,abstained,expired,pct) AS (
      {secondary[9]}
    )
    SELECT EXISTS (SELECT FROM decisions WHERE d='b' AND n=1 AND missing=0 AND buys=1 AND sells=0
                   AND abstained=0 AND expired=1 AND pct=100)
  ) THEN RAISE EXCEPTION 'Unexpected secondary target, skip, expiry or decision rate'; END IF;
  IF NOT (
    WITH ms_decision_quality(version, decision_version, mode, ts, decision, actual_decision) AS (
      VALUES
        ('v/x','d/b','demo',180000,'BUY', 'BUY'),
        ('v/x','d/b','demo',180000,'BUY', 'SELL'),
        ('v/x','d/b','demo',180000,'BUY', 'NONE'),
        ('v/x','d/b','demo',180000,'SELL','SELL'),
        ('v/x','d/b','demo',180000,'NONE','BUY'),
        ('v/x','d/b','demo',180000,'NONE','BUY'),
        ('v/x','d/b','demo',180000,'NONE','NONE'),
        ('v/x','d/c','demo',180000,'NONE','NONE'),
        ('v/y','d/b','demo',180000,'BUY', 'BUY'),
        ('v/x','d/b','api', 180000,'BUY', 'BUY'),
        ('v/x','d/b','demo', 60000,'BUY', 'BUY')
    ), scores(v,d,label,scored,n,p,tp,prec,rec,f1) AS (
      {secondary[10]}
    )
    SELECT (SELECT count(*)=12 FROM scores)
      AND EXISTS (SELECT FROM scores WHERE v='x' AND d='b' AND label='BUY + SELL' AND scored=7
                  AND n=5 AND p=4 AND tp=2 AND prec=0.5 AND rec=0.4 AND f1=0.4444)
      AND EXISTS (SELECT FROM scores WHERE v='x' AND d='b' AND label='NONE'
                  AND n=2 AND p=3 AND tp=1 AND prec=0.3333 AND rec=0.5 AND f1=0.4)
      AND EXISTS (SELECT FROM scores WHERE v='x' AND d='c' AND label='BUY + SELL'
                  AND n=0 AND p=0 AND tp=0 AND prec IS NULL AND rec IS NULL AND f1=0)
      AND EXISTS (SELECT FROM scores WHERE v='y' AND d='b' AND label='BUY' AND tp=1 AND prec=1)
  ) THEN RAISE EXCEPTION 'Unexpected signed Decision quality, NONE or model version'; END IF;
END
$fixture$;
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--emit-sql', action='store_true')
    mode.add_argument('--fixture-sql', action='store_true')
    args = parser.parse_args()
    if args.emit_sql or args.fixture_sql:
        print('BEGIN READ ONLY;')
        if args.fixture_sql:
            print(fixture_sql())
        else:
            for _, _, query in queries():
                print(query + ';')
        print('ROLLBACK;')
    else:
        check_stack()
        print('dashboard SQL queries', len(list(queries())))
        fixture_sql()
