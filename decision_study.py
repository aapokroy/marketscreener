"""Rebuild Decision using the frozen 3.1 Direction and Turn outputs, without refitting either."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from continuous_data import midnight
from ds64 import DSModel
from labels_v1 import ATR_PERIOD, RADIUS
from mock_receiver import model_version
from prepare import save
from score_period import predict_models, read_archive, symbol_batches
from stack.decision import FEATURES, actual
from stack.turn import BUDGET, Turn

Record = dict[str, Any]
SPLITS = {'meta': (17, 19), 'calibration': (20, 21), 'evaluation': (22, 27)}
RATE = 0.25


def compute(archive: Path, work: Path) -> str:
    work.mkdir(parents=True, exist_ok=True)
    direction = DSModel('direction')
    family = Turn()
    base = model_version('market-1m-v31', f'{family.version}@{BUDGET}', direction.version)
    raw = read_archive(archive, midnight(17), midnight(28))
    for name, (a, b) in SPLITS.items():
        segment = raw[raw.timestamp.between(midnight(a), midnight(b + 1) - 1)]
        outputs = []
        for bars in symbol_batches(segment, 60_000):
            df = predict_models(bars, direction, family)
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
    return base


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
    opportunities = int(y.ne(0).sum())
    sent = calls.ne(0)
    hit = sent & calls.eq(y)
    false = sent & ~hit
    n = int(sent.sum())
    tp = int(hit.sum())
    by_symbol = pd.DataFrame({'hit': hit, 'false': false, 'sent': sent}, index=rows.index).groupby(
        rows.symbol
    )
    ticker = by_symbol.sum()
    minutes = by_symbol.size()
    result: Record = {
        'windows': len(rows),
        'opportunities': opportunities,
        'signals': n,
        'hits': tp,
        'wrong_sign': int((false & y.ne(0)).sum()),
        'flat': int((false & y.eq(0)).sum()),
        'precision': tp / n if n else None,
        'recall': tp / max(1, opportunities),
        'no_signal': 1 - n / len(rows),
        'false': n - tp,
        'ticker_fp_hour': float((60 * ticker.false / minutes).mean()),
        'ticker_signals_hour': float((60 * ticker.sent / minutes).mean()),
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


def compare(rows: pd.DataFrame, ranks: pd.DataFrame, cuts: dict[str, float]) -> Record:
    data = rows.loc[rows.target.ne(9)]
    alerts = data.loc[data.turn.ne(0)]
    hit = alerts.turn.eq(alerts.target)
    available = int(hit.sum())
    ranks = ranks.loc[alerts.index]
    results = {'all_turn': evaluate(data, data.turn)}
    for method, threshold in cuts.items():
        keep = ranks[method].ge(threshold).reindex(data.index, fill_value=False)
        calls = data.turn.where(keep, 0)
        report = evaluate(data, calls)
        report['ap_candidates'] = float(average_precision_score(hit, ranks[method])) if available else None
        report['recall_candidates'] = int(report['hits']) / available if available else None
        results[method] = report
    return results


def study(work: Path, base: str) -> None:
    frames = {key: pd.read_pickle(work / f'{key}.pkl') for key in SPLITS}
    alerts = {key: candidates(rows) for key, rows in frames.items()}
    train = alerts['meta']
    fit = LogisticRegression(C=1.0, max_iter=500, tol=1e-10)
    fit.fit(train[list(FEATURES)], train.hit)
    val = ranking(alerts['calibration'], fit)
    thresholds = {
        str(rate): {key: cutoff(col, rate) for key, col in val.items()} for rate in (0.1, RATE, 0.5)
    }
    cuts = thresholds[str(RATE)]
    artifact = {
        'base_model': base,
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
    save(work / 'decision.json', artifact)
    print(artifact, flush=True)
    evaluation = frames['evaluation']
    test = alerts['evaluation']
    ranks = ranking(test, fit)
    proba = ranks.decision
    # Retrospective ranking diagnostic at exactly the same K, never a serving rule.
    top_k = {}
    for rate in thresholds:
        k = int(float(rate) * len(test))
        top_k[rate] = {
            'k': k,
            'precision': {
                key: float(test.loc[col.nlargest(k).index, 'hit'].mean()) for key, col in ranks.items()
            },
        }
    result: Record = {
        'precision_at_k': top_k,
        'periods_october_2026': SPLITS,
        'thresholds': thresholds,
        'model': artifact,
        'counts': {
            key: {'complete': len(d), 'valid': int(d.target.ne(9).sum()), 'alerts': len(alerts[key])}
            for key, d in frames.items()
        },
        'quality_given_turn': {
            'roc_auc': float(roc_auc_score(test.hit, proba)),
            'ap': float(average_precision_score(test.hit, proba)),
            'brier': float(brier_score_loss(test.hit, proba)),
            'constant_brier': float(brier_score_loss(test.hit, np.full(len(test), train.hit.mean()))),
        },
        'validation': compare(frames['calibration'], val, cuts),
        'evaluation': {key: compare(evaluation, ranks, values) for key, values in thresholds.items()},
        'by_day': {
            str(k): compare(d, ranks, cuts)
            for k, d in evaluation.groupby(pd.to_datetime(evaluation.ts, unit='ms', utc=True).dt.day)
        },
        'nominal_delay_minutes': 0,
    }
    save(work / 'decision-results.json', result)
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('work', type=Path)
    options = parser.parse_args()
    if options.work.exists():
        raise FileExistsError('Use a new directory for local predictions')
    base = compute(options.archive, options.work)
    study(options.work, base)
