"""Rebuild Decision using the frozen 3.1 Direction and Turn outputs, without refitting either."""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from continuous_data import midnight
from labels_v1 import ATR_PERIOD, RADIUS
from mock_receiver import FEATURE_SCHEMA_VERSION, MockReceiver
from prepare import ROOT
from score_period import predict_chunk, read_archive
from stack.decision import FEATURES, actual
from stack.turn import BUDGET, Turn

Record = dict[str, Any]
SPLITS = {'meta': (17, 19), 'calibration': (20, 21), 'evaluation': (22, 27)}
BASE = 'market-1m-v31/c54b7a9b27d8dc98'
RATE = 0.25


def compute(archive: Path, work: Path) -> None:
    with archive.open('rb') as source:
        digest = file_digest(source, 'sha256').hexdigest()
    if digest != json.loads((ROOT / 'experiment/dataset-manifest.json').read_text())['sha256']:
        raise ValueError('wrong_dataset')
    work.mkdir(parents=True, exist_ok=True)
    family = Turn()
    raw = read_archive(archive, midnight(17), midnight(28))
    with closing(MockReceiver(legacy=True)) as receiver:
        versions = [f'{family.version}@{BUDGET}', receiver.direction.version, FEATURE_SCHEMA_VERSION]
        base = 'market-1m-v31/' + sha256(json.dumps(versions).encode()).hexdigest()[:16]
        if base != BASE:
            raise ValueError('unexpected_frozen_base')
        for name, (a, b) in SPLITS.items():
            segment = raw[raw.timestamp.between(midnight(a), midnight(b + 1) - 1)]
            batches = segment.groupby('symbol').size().cumsum() // 60_000
            outputs = []
            for _, g in segment.groupby(segment.symbol.map(batches)):
                bars = g.reset_index(drop=True)
                df = predict_chunk(bars, receiver, family)
                if df.empty:
                    continue
                idx = pd.MultiIndex.from_frame(bars[['symbol', 'timestamp']]).get_indexer(
                    pd.MultiIndex.from_frame(df[['symbol', 'ts']])
                )
                df['target'] = actual(bars, idx)
                np.testing.assert_array_equal(df.target == 9, df.ty == 9)
                outputs.append(df)
            out = pd.concat(outputs, ignore_index=True)
            print(name, len(out), int((out.turn.ne(0) & out.target.ne(9)).sum()), flush=True)
            out.to_pickle(work / f'{name}.pkl')


def candidates(rows: pd.DataFrame) -> pd.DataFrame:
    x = rows.loc[rows.turn.ne(0) & rows.target.ne(9)].copy()
    sign = x.turn.gt(0)
    x['event_along'] = x.prob * np.where(sign, x.sign_prob, 1 - x.sign_prob)
    x['state_along'] = np.where(sign, x.up, x.down)
    x['state_against'] = np.where(sign, x.down, x.up)
    x['hit'] = x.target.eq(x.turn)
    return x


def ranking(x: pd.DataFrame, fit: LogisticRegression) -> pd.DataFrame:
    # Direction-only scores are projected onto the allowed sign to respect the Turn gate.
    return pd.DataFrame(
        {
            'direction': x.state_along,
            'turn': x.turn_score,
            'auxiliary': x.event_along,
            'prior_state': x.state_against,
            'rule': x.event_along * x.state_against,
            'agreement': x.event_along * x.state_along,
            'decision': fit.predict_proba(x[list(FEATURES)])[:, 1],
        },
        index=x.index,
    )


def cutoff(values: pd.Series, rate: float) -> float:
    # Fit on calibration only. At a tie, exclude the whole boundary rather than using row order.
    count = int(rate * len(values))
    top = values.nlargest(count + 1)
    lo, hi = float(top.iloc[-1]), float(top.iloc[-2])
    return (lo + hi) / 2 if hi > lo else float(np.nextafter(hi, np.inf))


def evaluate(rows: pd.DataFrame, calls: pd.Series) -> Record:
    y = rows.target
    hit = (calls == y) & calls.ne(0)
    sent = calls.ne(0)
    false = sent & ~hit
    n = int(sent.sum())
    tp = int(hit.sum())
    by_symbol = pd.DataFrame({'hit': hit, 'false': false, 'sent': sent}, index=rows.index).groupby(
        rows.symbol
    )
    ticker = by_symbol.sum()
    result: Record = {
        'windows': len(rows),
        'opportunities': int(y.ne(0).sum()),
        'signals': n,
        'hits': tp,
        'wrong_sign': int((false & y.ne(0)).sum()),
        'flat': int((false & y.eq(0)).sum()),
        'precision': tp / n if n else None,
        'recall': tp / max(1, int(y.ne(0).sum())),
        'no_signal': 1 - n / len(rows),
        'false': n - tp,
        'ticker_fp_hour': float((60 * ticker.false / by_symbol.size()).mean()),
        'ticker_signals_hour': float((60 * ticker.sent / by_symbol.size()).mean()),
        'ticker_precision': float((ticker.hit / ticker.sent).mean()) if n else None,
        'symbols_covered': int(ticker.sent.gt(0).sum()),
        'symbols': len(ticker),
    }
    for name, side in [('buy', 1), ('sell', -1)]:
        m = calls.eq(side)
        result[name] = {
            'count': int(m.sum()),
            'hits': int(hit[m].sum()),
            'precision': float(hit[m].mean()) if m.any() else None,
            'recall': int(hit[m].sum()) / max(1, int(y.eq(side).sum())),
        }
    return result


def compare(rows: pd.DataFrame, fit: LogisticRegression, cuts: dict[str, float]) -> Record:
    data = rows.loc[rows.target.ne(9)]
    x = candidates(data)
    ranks = ranking(x, fit)
    results = {'all_turn': evaluate(data, data.turn)}
    for method, threshold in cuts.items():
        keep = ranks[method].ge(threshold)
        calls = data.turn.where(keep.reindex(data.index, fill_value=False), 0)
        report = evaluate(data, calls)
        report['ap_candidates'] = float(average_precision_score(x.hit, ranks[method]))
        report['recall_candidates'] = int(report['hits']) / int(x.hit.sum())
        results[method] = report
    return results


def study(work: Path) -> None:
    frames = {key: pd.read_pickle(work / f'{key}.pkl') for key in SPLITS}
    train, calibration, evaluation = frames.values()
    a = candidates(train)
    v = candidates(calibration)
    fit = LogisticRegression(C=1.0, max_iter=500, tol=1e-10)
    fit.fit(a[list(FEATURES)], a.hit)
    val = ranking(v, fit)
    thresholds = {
        str(rate): {key: cutoff(col, rate) for key, col in val.items()} for rate in (0.1, RATE, 0.5)
    }
    cuts = thresholds[str(RATE)]
    artifact = {
        'base_model': BASE,
        'features': list(FEATURES),
        'coef': fit.coef_[0].tolist(),
        'intercept': float(fit.intercept_[0]),
        'threshold': cuts['decision'],
        'turn_fp_per_hour': BUDGET,
        'horizon_minutes': RADIUS,
        'atr_period': ATR_PERIOD,
        'fraction_on_validation': RATE,
        'train_october': list(SPLITS['meta']),
        'calibration_october': list(SPLITS['calibration']),
    }
    write(work / 'decision.json', artifact)
    print(artifact, flush=True)
    t = candidates(evaluation)
    proba = ranking(t, fit).decision
    # Retrospective ranking diagnostic at exactly the same K, never a serving rule.
    ranks = ranking(t, fit)
    top_k = {}
    for rate in thresholds:
        k = int(float(rate) * len(t))
        top_k[rate] = {
            'k': k,
            'precision': {
                key: float(t.loc[col.nlargest(k).index, 'hit'].mean()) for key, col in ranks.items()
            },
        }
    result: Record = {
        'precision_at_k': top_k,
        'periods_october_2026': SPLITS,
        'thresholds': thresholds,
        'model': artifact,
        'counts': {
            key: {'complete': len(d), 'valid': int(d.target.ne(9).sum()), 'alerts': len(candidates(d))}
            for key, d in frames.items()
        },
        'quality_given_turn': {
            'roc_auc': float(roc_auc_score(t.hit, proba)),
            'ap': float(average_precision_score(t.hit, proba)),
            'brier': float(brier_score_loss(t.hit, proba)),
            'constant_brier': float(brier_score_loss(t.hit, np.full(len(t), a.hit.mean()))),
        },
        'validation': compare(calibration, fit, cuts),
        'evaluation': {key: compare(evaluation, fit, values) for key, values in thresholds.items()},
        'by_day': {
            str(k): compare(d, fit, cuts)
            for k, d in evaluation.groupby(pd.to_datetime(evaluation.ts, unit='ms', utc=True).dt.day)
        },
        'nominal_delay_minutes': 0,
    }
    write(work / 'decision-results.json', result)
    for rate, values in result['evaluation'].items():
        for k, row in values.items():
            print(
                rate,
                k,
                row['signals'],
                round(100 * row['precision'], 3),
                round(100 * row['recall'], 3),
                round(row['ticker_fp_hour'], 4),
            )


def write(path: Path, record: Record) -> None:
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('work', type=Path)
    options = parser.parse_args()
    if options.work.exists():
        raise FileExistsError('Use a new directory for local predictions')
    compute(options.archive, options.work)
    study(options.work)
