"""Support for a shorter 4h lookback. Retain the original ATR(30) and five-bar horizon."""

import sys
from pathlib import Path

import pandas as pd

from continuous_data import midnight
from market_study import FOLDS
from prepare import OUT, save
from score_period import read_archive
from tf_bars import aggregate


def study(bars: pd.DataFrame) -> None:
    records = []
    for fold, partitions in FOLDS.items():
        for split, days in partitions.items():
            subset = bars[
                bars.complete
                & (bars.start >= midnight(days[0]))
                & (bars.available <= midnight(days[-1] + 1))
            ]
            ids = (subset.symbol.ne(subset.symbol.shift()) | subset.start.diff().ne(14400000)).cumsum()
            for lookback in (64, 32, 12):
                # True range at t−30 needs the preceding close at t−31.
                past = max(32, lookback)
                runs = subset.groupby(ids)
                valid = (runs.cumcount() >= past - 1) & (runs.cumcount(ascending=False) >= 5)
                records.append(
                    {
                        'fold': fold,
                        'split': split,
                        'lookback': lookback,
                        'support': past + 5,
                        'longest': int(runs.size().max()),
                        'windows': int(valid.sum()),
                        'unique': int(subset.loc[valid, 'available'].nunique()),
                        'disjoint': int((runs.size() // (past + 5)).sum()),
                    }
                )
    save(OUT / 'validation/4h.json', records)
    print(pd.DataFrame(records))


if __name__ == '__main__':
    path = Path(sys.argv[1])
    if path.suffix == '.zip':
        data = pd.concat(
            [aggregate(read_archive(path, midnight(a), midnight(b)), 240) for a, b in [(1, 16), (17, 28)]]
        )
        data = data.sort_values(['symbol', 'start'], ignore_index=True)
    else:
        data = pd.read_csv(path, dtype={'symbol': str}, keep_default_na=False)
    study(data)
