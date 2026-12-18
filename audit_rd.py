"""Inspect the supplied static RD series and cache only verified inputs."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from prepare import CACHE, OUT, save, split_days, window_support
from window64 import COLUMNS

WORK = CACHE / 'signals64'
DEST = OUT / 'signals64'
DAYS = split_days()


def correlation(x: NDArray[np.float64], y: NDArray[np.float64]) -> float | None:
    """A constant sign has no defined correlation. Store JSON null in that case."""
    if not x.size or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def audit(archive: Path) -> None:
    WORK.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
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
            history, future = window_support(raw)
            valid = history & future
            df = pd.read_pickle(CACHE / f'{day}.pkl')
            for a, b in [('ts', 'timestamp'), ('symbol', 'symbol'), ('close', 'close')]:
                np.testing.assert_array_equal(df[a].to_numpy(), raw[b].to_numpy()[valid])
            raw['anchor'] = valid
            raw.to_pickle(WORK / f'raw_{day}.pkl')
            rd = raw.rd_value.to_numpy()
            dr = np.diff(rd, prepend=np.nan)
            ret = np.sign(np.diff(raw.close.to_numpy(), prepend=np.nan))
            idx = np.flatnonzero(valid)
            signs = np.sign(dr[idx])
            corr = {str(k): correlation(signs, ret[idx + k]) for k in range(-5, 6)}
            summary[str(day)] = {
                'n': len(raw),
                'anchors': len(idx),
                'zero_volume': int((raw.volume == 0).sum()),
                'zero_rd': int((rd == 0).sum()),
                'rd_quantiles': np.quantile(rd, [0, 0.01, 0.5, 0.99, 1]).tolist(),
                'corr': corr,
                'unchanged': int((signs == 0).sum()),
            }
            print(day, 'anchors', len(idx), 'correlation at lag 0', corr['0'])
    save(DEST / 'rd_audit.json', summary)


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
