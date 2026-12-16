"""Build a standalone validation report, without raw prices or external resources."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from threshold_study.validation import DEST, Record


def payload(fold: str) -> Record:
    raw = json.loads((DEST / f'{fold}_calibration.json').read_text())
    summary = pd.read_csv(DEST / f'{fold}_comparison.csv')
    pr = pd.read_csv(DEST / f'{fold}_pr.csv')
    lines = {}
    for (method, side), rows in pr.groupby(['method', 'side']):
        pairs = rows.loc[rows.recall >= 0.001, ['recall', 'precision']]
        lines[method + side] = pairs.round(6).values.tolist()
    return {
        'summary': json.loads(summary.to_json(orient='records', double_precision=9)),
        'lines': lines,
        'study': raw,
    }


if __name__ == '__main__':
    data = {fold: payload(fold) for fold in ('early', 'late')}
    text = Path(__file__).with_name('template.html').read_text()
    (DEST / 'index.html').write_text(
        text.replace('__REPORT_DATA__', json.dumps(data, allow_nan=False, separators=(',', ':')))
    )
