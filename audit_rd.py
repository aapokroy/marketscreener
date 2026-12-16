"""Inspect the supplied static RD series and cache only verified inputs."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from prepare import CACHE, OUT, SPLITS, save
from window64 import COLUMNS

WORK = CACHE / 'signals64'
DEST = OUT / 'signals64'
DAYS = sum(SPLITS.values(), [])


def audit(archive: Path) -> None:
    WORK.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    if (
        sha256(archive.read_bytes()).hexdigest()
        != json.loads((OUT / 'dataset-manifest.json').read_text())['sha256']
    ):
        raise ValueError('Unexpected archive')
    summary = {}
    with ZipFile(archive) as z:
        for day in DAYS:
            parts = []
            fields = ['symbol', 'timestamp', *COLUMNS]
            for name in sorted(
                n for n in z.namelist() if f'/2026-10-{day:02d}/' in n and n.endswith('.csv')
            ):
                f = pd.read_csv(
                    BytesIO(z.read(name)), usecols=fields, dtype={'symbol': str}, keep_default_na=False
                )
                assert f.symbol.eq(Path(name).stem).all()
                parts.append(f[fields])
            raw = pd.concat(parts, ignore_index=True)
            assert np.isfinite(raw[COLUMNS].to_numpy(float)).all()
            start = raw.symbol.ne(raw.symbol.shift()) | raw.timestamp.diff().ne(60_000)
            offset = np.arange(len(raw)) - np.maximum.accumulate(np.where(start, np.arange(len(raw)), 0))
            valid = (offset >= 63) & (start.cumsum().shift(-5) == start.cumsum()).to_numpy()
            df = pd.read_pickle(CACHE / f'{day}.pkl')
            for a, b in [('ts', 'timestamp'), ('symbol', 'symbol'), ('close', 'close')]:
                np.testing.assert_array_equal(df[a].to_numpy(), raw[b].to_numpy()[valid])
            raw['anchor'] = valid
            raw.to_pickle(WORK / f'raw_{day}.pkl')
            rd = raw.rd_value.to_numpy()
            dr = np.diff(rd, prepend=np.nan)
            ret = np.sign(np.diff(raw.close.to_numpy(), prepend=np.nan))
            idx = np.flatnonzero(valid)
            corr = {str(k): float(np.corrcoef(np.sign(dr[idx]), ret[idx + k])[0, 1]) for k in range(-5, 6)}
            summary[str(day)] = dict(
                n=len(raw),
                anchors=len(idx),
                zero_volume=int((raw.volume == 0).sum()),
                zero_rd=int((rd == 0).sum()),
                rd_quantiles=np.quantile(rd, [0, 0.01, 0.5, 0.99, 1]).tolist(),
                corr=corr,
                unchanged=int((dr[idx] == 0).sum()),
            )
            print(
                day, np.round(summary[str(day)]['rd_quantiles'], 4), np.round(list(corr.values())[4:7], 4)
            )
    save(DEST / 'rd_audit.json', summary)


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
