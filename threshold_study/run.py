"""Run from the project root with python -m threshold_study.run after lab21.cache."""

from __future__ import annotations

import pandas as pd

from prepare import save
from threshold_study.blocks import LENGTHS, LEVELS, REPEATS, SIDES, alternatives, evaluate_grid
from threshold_study.validation import DEST, Record, validation


def by_symbol(
    tune: pd.DataFrame, live: pd.DataFrame, scores: pd.DataFrame, picked: pd.DataFrame
) -> pd.DataFrame:
    action = pd.Series(0, index=tune.index, dtype='int8')
    for row in picked.itertuples():
        mask = live.side.eq(SIDES[row.side]) & scores[row.method].ge(row.cut)
        action.loc[mask.index[mask]] = SIDES[row.side]
    hits = action.ne(0) & action.eq(tune.joint)
    stats = pd.DataFrame(
        {'symbol': tune.symbol, 'calls': action.ne(0), 'hits': hits, 'events': tune.joint.ne(0)}
    )
    out = stats.groupby('symbol', observed=True).sum()
    if out.calls.sum() != picked.calls.sum() or out.hits.sum() != picked.hits.sum():
        raise ValueError('threshold replay mismatch')
    out['precision'] = out.hits / out.calls
    out['recall'] = out.hits / out.events
    return out.reset_index()


def run(fold: str) -> None:
    tune, live, scores, meta = validation(fold)
    grid, plot, samples, critical = evaluate_grid(tune, live, scores, meta['minutes'])
    meta.update(draws=REPEATS, critical=critical)
    save(DEST / f'{fold}_calibration.json', meta)
    grid.to_csv(DEST / f'{fold}_grid.csv', index=False)
    plot.to_csv(DEST / f'{fold}_pr.csv', index=False)
    selected, summaries, instruments = [], [], []
    for band in ['lower', 'family']:
        for floor in LEVELS:
            policies, adv = alternatives(grid, samples, f'{band}_120', floor)
            final = policies[policies.chosen]
            selected.append(policies.assign(bound=band, minimum=floor))
            hits, calls = int(final.hits.sum()), int(final.calls.sum())
            summary: Record = {
                'bound': band,
                'minimum': floor,
                **adv,
                'calls': calls,
                'hits': hits,
                'precision': hits / calls if calls else None,
                'recall': hits / meta['events'],
                'coverage': calls / len(tune),
                'false_per_1000': (calls - hits) * 1000 / len(tune),
            }
            for method in scores:
                summary['recall_' + method] = (
                    policies.loc[policies.method == method, 'hits'].sum() / meta['events']
                )
            for name in SIDES:
                row = final[final.side == name]
                for key in ['cut', 'calls', 'precision', 'recall', *[f'{band}_{b}' for b in LENGTHS]]:
                    summary[name + '_' + key] = row[key].iat[0] if len(row) else None
            symbols = by_symbol(tune, live, scores, final)
            instruments.append(symbols.assign(bound=band, minimum=floor))
            summary['symbols_with_calls'] = int(symbols.calls.gt(0).sum())
            summary['median_recall'] = float(symbols.recall.median())
            summaries.append(summary)
    pd.concat(selected, ignore_index=True).to_csv(DEST / f'{fold}_options.csv', index=False)
    pd.concat(instruments, ignore_index=True).to_csv(DEST / f'{fold}_symbols.csv', index=False)
    df = pd.DataFrame(summaries)
    df.to_csv(DEST / f'{fold}_comparison.csv', index=False)
    print(fold, meta['optimum'], flush=True)
    print(
        df.loc[
            df.minimum.isin([0.2, 0.225, 0.25, 0.3]),
            ['bound', 'minimum', 'choice', 'calls', 'precision', 'recall', 'delta_lower_120'],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    for name in ('early', 'late'):
        run(name)
