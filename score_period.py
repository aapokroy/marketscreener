"""Frozen offline replay. Archive candles are assumed final at nominal close."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from aligned_features import oriented
from continuous_data import LABEL_VERSION, past_moments
from ds64 import DSModel
from evaluate import contiguous
from features import _computed
from followup import direction_metrics, event_metrics
from labels_v1 import MINUTE_MS, label_bars
from mock_receiver import MockReceiver, ScalarTurn
from prepare import ROOT
from signals64 import extra
from stability_continuous import decide
from stack.turn import BALANCE_CUT, BUDGET, Turn
from stack.turn_features import BASE, recent
from window64 import COLUMNS

Payload = dict[str, Any]


def read_archive(path: Path, start: int, stop: int) -> pd.DataFrame:
    fields = ['symbol', 'timestamp', *COLUMNS]
    parts = []
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            if not entry.filename.endswith('.csv'):
                continue
            df = pd.read_csv(
                BytesIO(archive.read(entry)), usecols=fields, dtype={'symbol': str}, keep_default_na=False
            )
            if df.timestamp.dtype.kind not in 'iu':
                raise ValueError('invalid_timestamp')
            rows = df.loc[df.timestamp.between(start, stop - 1), fields]
            if not rows.empty:
                parts.append(rows)
    if not parts:
        raise ValueError('no rows in requested period')
    raw = pd.concat(parts, ignore_index=True)
    if (
        raw.duplicated(['symbol', 'timestamp']).any()
        or (raw.timestamp % MINUTE_MS != 0).any()
        or not raw.symbol.str.strip().ne('').all()
        or not raw.symbol.map(str.isprintable).all()
        or any(d.kind not in 'iuf' for d in raw[COLUMNS].dtypes)
        or not np.isfinite(raw[COLUMNS].to_numpy(float)).all()
        or not raw.open.between(raw.low, raw.high).all()
        or not raw.close.between(raw.low, raw.high).all()
        or raw.low.le(0).any()
        or raw.volume.lt(0).any()
    ):
        raise ValueError('invalid candles or duplicate keys')
    days = set(raw.timestamp // 86_400_000)
    if days != set(range(start // 86_400_000, stop // 86_400_000)):
        raise ValueError('missing entire UTC dates')
    raw[COLUMNS] = raw[COLUMNS].astype('float64')
    return raw.sort_values(['symbol', 'timestamp'], ignore_index=True)


def symbol_batches(raw: pd.DataFrame, size: int) -> Iterator[pd.DataFrame]:
    """Keep each instrument intact even when it crosses the target batch size."""
    groups = raw.groupby('symbol', sort=False).size().cumsum() // size
    for _, batch in raw.groupby(raw.symbol.map(groups)):
        yield batch


def predict_chunk(b: pd.DataFrame, receiver: MockReceiver, family: Turn | None = None) -> pd.DataFrame:
    turn = receiver.turn.family if isinstance(receiver.turn, ScalarTurn) else receiver.turn
    return predict_models(b, receiver.direction, family if family is not None else turn)


def predict_models(b: pd.DataFrame, direction: DSModel, turn: DSModel | Turn) -> pd.DataFrame:
    b = b.sort_values(['symbol', 'timestamp'], ignore_index=True)
    y = label_bars(b, cross_midnight=True)
    idx = np.flatnonzero(y.direction.notna())
    if not len(idx):
        return pd.DataFrame()
    ts = b.timestamp.to_numpy()
    np.testing.assert_array_equal(y.label_available_timestamp.iloc[idx].to_numpy(), ts[idx] + 6 * MINUTE_MS)
    # For each eligible anchor, the four fully observable rows t-3..t share one 64-bar window.
    x = pd.concat([_computed(b, 0), past_moments(b)], axis=1).astype('float32')
    post = direction.model.predict_proba(x[direction.model.feature_names_], thread_count=2)
    seq = sliding_window_view(post, 4, axis=0).swapaxes(1, 2)[idx - 3]
    pred = decide(seq, direction.policy['weight'], direction.margin)
    row = pd.concat([x.iloc[idx], extra(b, use_rd=False).iloc[idx]], axis=1)
    row['ts'] = ts[idx]
    side = row.side.to_numpy('int8')
    detail: Payload = {}
    if isinstance(turn, DSModel):
        t = oriented(row)
        if list(t) != turn.model.feature_names_ or not np.isfinite(t.to_numpy()).all():
            raise ValueError('bad feature schema')
        p = turn.model.predict_proba(t, thread_count=2)[:, 1]
        p[side == 0] = 0
        calls = np.where(p >= turn.policy['cut'], side, 0)
    else:
        frame = pd.concat([row[BASE].reset_index(drop=True), recent(b, idx)], axis=1)
        result = turn.score(b, idx, frame)
        p = result.event.to_numpy()
        calls = np.where(result.score >= turn.cut(BUDGET), side, 0)
        detail = {
            'turn_score': result.score.to_numpy(),
            'sign_prob': result.up.to_numpy(),
            'balance': np.where(result.balance >= BALANCE_CUT, side, 0),
        }
    return pd.DataFrame(
        dict(
            symbol=b.symbol.to_numpy()[idx],
            ts=ts[idx],
            dy=y.direction.iloc[idx].to_numpy('int8'),
            direction=pred,
            momentum=np.where(row.mom_5.abs() >= 1, np.sign(row.mom_5), 0).astype('int8'),
            ty=y.turn.iloc[idx].to_numpy('int8', na_value=9),
            candidate=side,
            turn=calls,
            **detail,
            prob=p,
            up=post[idx, 2],
            down=post[idx, 0],
        )
    )


def metrics(data: pd.DataFrame) -> Payload:
    df = data.assign(run=pd.factorize(data.symbol)[0])
    ids = contiguous(df)
    dy = df.dy.to_numpy()
    result: Payload = {'direction': {}, 'turn': {}, 'n_symbols': int(df.symbol.nunique())}
    for key in ('direction', 'momentum', 'flat'):
        pred = np.zeros_like(dy) if key == 'flat' else df[key].to_numpy()
        result['direction'][key] = direction_metrics(dy, pred, ids)
    z = df[df.ty != 9]
    result['joint_skipped_zero_atr'] = len(df) - len(z)
    if len(z):
        result['direction_joint'] = direction_metrics(
            z.dy.to_numpy(), z.direction.to_numpy(), contiguous(z)
        )
        ty = z.ty.to_numpy()
        for key in ('turn', 'candidate', 'none'):
            pred = np.zeros_like(ty) if key == 'none' else z[key].to_numpy()
            result['turn'][key] = event_metrics(ty, pred)
        result['event_brier'] = float(np.mean((z.prob.to_numpy() - abs(ty)) ** 2))
    return result


def score(raw: pd.DataFrame, receiver: MockReceiver) -> Payload:
    blocks = [predict_chunk(b, receiver) for b in symbol_batches(raw, 100_000)]
    data = pd.concat(blocks, ignore_index=True)
    if data.empty:
        raise ValueError('no complete windows')
    return {
        'raw': len(raw),
        'excluded_support': len(raw) - len(data),
        'overall': metrics(data),
        'days': {
            str(day): metrics(d)
            for day, d in data.groupby(pd.to_datetime(data.ts, unit='ms', utc=True).dt.date)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--october', action='store_true', help='Replay the already studied Oct 22–27 slice')
    args = parser.parse_args()
    protocol = json.loads((ROOT / 'configs/holdout.json').read_text())
    if args.october:
        protocol.update(
            start_utc='2026-10-22T00:00:00Z',
            stop_exclusive_utc='2026-10-28T00:00:00Z',
            role='historical development replay only',
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    with closing(MockReceiver()) as receiver:
        if (
            protocol['model_version'].partition('/')[0] != receiver.model_version.partition('/')[0]
            or protocol['label_version'] != LABEL_VERSION
            or protocol['feature_schema_version'] != receiver.feature_schema_version
        ):
            raise ValueError('version mismatch')
        protocol['model_version'] = receiver.model_version
        start, stop = (
            pd.Timestamp(protocol[k]).value // 1_000_000 for k in ('start_utc', 'stop_exclusive_utc')
        )
        raw = read_archive(args.archive, start, stop)
        report = score(raw, receiver)
    report.update(protocol=protocol, source_hash=sha256(args.archive.read_bytes()).hexdigest())
    with args.output.open('x') as out:
        json.dump(report, out, allow_nan=False, indent=2)
    print(
        report['raw'],
        report['overall']['direction']['direction']['macro_f1'],
        report['overall']['turn'].get('turn', {}).get('event_f1'),
    )


if __name__ == '__main__':
    main()
