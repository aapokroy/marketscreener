"""Retrospective checks for selection effects in a fixed, locally recorded READY stream."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sqlalchemy import Engine, text

from labels_v1 import ATR_PERIOD, MIN_TURN_ATR, RADIUS
from labels_v1 import MINUTE_MS as M
from mock_receiver import EVENTS, STATES
from stack.db import Record
from stack.decision import ACTIONS
from stack.live_bounds import direction_bounds


def _support(rows: pd.DataFrame) -> Record:
    counts = rows.groupby('symbol').size()
    return {
        'symbols': len(counts),
        'windows': len(rows),
        'min': int(counts.min()) if len(counts) else None,
        'median': float(counts.median()) if len(counts) else None,
        'max': int(counts.max()) if len(counts) else None,
        'under_60': int((counts < 60).sum()),
    }


def _weights(rows: pd.DataFrame) -> pd.Series:
    return 1 / rows.groupby('symbol').symbol.transform('size')


def _rate(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def _possible_turns(db: Engine, unknown: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Rule out only impossible signs using the label-side HLC available at the checkpoint."""
    possible = pd.DataFrame(True, index=unknown.index, columns=['TURN_DOWN', 'TURN_UP'])
    if unknown.empty:
        return possible
    q = text("""
        SELECT symbol, ts, json_extract(values6, '$[2]') AS high,
               json_extract(values6, '$[3]') AS low, json_extract(values6, '$[4]') AS close
        FROM candles WHERE run='api' AND received_at <= :cutoff AND ts BETWEEN :lo AND :hi
    """)
    params = {
        'lo': int(unknown.ts.min()) - (ATR_PERIOD + 1) * M,
        'hi': int(unknown.ts.max()) + RADIUS * M,
        'cutoff': cutoff,
    }
    bars = pd.read_sql_query(q, db, params=params, index_col=['symbol', 'ts'])
    offsets = np.arange(-ATR_PERIOD - 1, RADIUS + 1)
    keys = pd.MultiIndex.from_arrays(
        [
            np.repeat(unknown.symbol.to_numpy(), len(offsets)),
            (unknown.ts.to_numpy()[:, None] + offsets * M).ravel(),
        ]
    )
    values = bars.reindex(keys).to_numpy(dtype=float).reshape(len(unknown), len(offsets), 3)
    high, low, close = values.transpose(2, 0, 1)
    t = ATR_PERIOD + 1
    previous = close[:, : t - 1]
    ranges = np.maximum(high[:, 1:t], previous) - np.minimum(low[:, 1:t], previous)
    atr = ranges.mean(axis=1)
    center = close[:, t]
    left, right = close[:, t - RADIUS : t], close[:, t + 1 :]
    # No inference from t+1..t+5 beyond the marks actually present. A tie on the right rules out a turn.
    known = np.isfinite(atr) & (atr > 0) & np.isfinite(center)
    floor, peak = left.min(axis=1), left.max(axis=1)
    possible.loc[known, 'TURN_UP'] = (
        (center <= floor) & (peak - center >= MIN_TURN_ATR * atr) & ~(right <= center[:, None]).any(axis=1)
    )[known]
    possible.loc[known, 'TURN_DOWN'] = (
        (center >= peak) & (center - floor >= MIN_TURN_ATR * atr) & ~(right >= center[:, None]).any(axis=1)
    )[known]
    return possible


def _signals(db: Engine, rows: pd.DataFrame, task: str, cutoff: int) -> Record:
    if task == 'turn':
        pred, target, classes = 'event', 'actual_event', EVENTS
    else:
        pred, target, classes = 'action', 'decision_5m', ACTIONS
    scored = rows[rows.labeled & rows[target].isin(classes)]
    missing = rows[~rows.labeled]
    sent = scored[pred].ne(classes[1])
    hit = sent & scored[pred].eq(scored[target])
    event = scored[target].ne(classes[1])
    w = _weights(scored)
    unscored = missing[pred].ne(classes[1])
    if task == 'turn':
        possible = _possible_turns(db, missing, cutoff)
        down, up = classes[0], classes[2]
        can_hit = (possible[up] & missing[pred].eq(up)) | (possible[down] & missing[pred].eq(down))
        can_miss = (possible[up] & missing[pred].ne(up)) | (possible[down] & missing[pred].ne(down))
    else:
        # For the outer envelope allow either sign or NONE for each missing Decision outcome.
        can_hit = unscored
        can_miss = pd.Series(True, index=missing.index)
    hits, issued, opportunities = int(hit.sum()), int(sent.sum() + unscored.sum()), int(event.sum())
    extra, misses = int(can_hit.sum()), int(can_miss.sum())
    fp = sent & ~hit
    bounds = []
    for errors in (unscored & ~can_hit, unscored):
        counts = pd.concat([fp, errors])
        by_symbol = counts.groupby(rows.loc[counts.index, 'symbol']).mean()
        bounds.append(float(60 * by_symbol.mean()) if len(by_symbol) else None)
    return {
        **_support(scored),
        'precision': _rate(w[hit].sum(), w[sent].sum()),
        'recall': _rate(w[hit].sum(), w[event].sum()),
        'unlabeled': len(missing),
        'unscored_signals': int(unscored.sum()),
        'excluded_known_invalid': len(rows) - len(scored) - len(missing),
        'possible_extra_hits': extra,
        'possible_extra_misses': misses,
        'bounds': {
            'precision': [_rate(hits, issued), _rate(hits + extra, issued)],
            'recall': [_rate(hits, opportunities + misses), _rate(hits + extra, opportunities + extra)],
            'ticker_fp_hour': bounds,
        },
    }


def _slice(group: pd.DataFrame) -> Record:
    transitions, exits = int(group.paired.sum()), int(group.exit.sum())
    valid = group[group.labeled & group.actual_state.isin(STATES) & group.state.isin(STATES)]
    signals = {}
    for task in ('turn', 'decision'):
        if f'{task}_scored' not in group:
            continue
        counts = {
            name: int(group[f'{task}_{name}'].sum()) for name in ('scored', 'signals', 'hits', 'events')
        }
        signals[task] = {
            **counts,
            'precision': _rate(counts['hits'], counts['signals']),
            'recall': _rate(counts['hits'], counts['events']),
        }
    return {
        **signals,
        'symbols': int(group.symbol.nunique()),
        'windows': len(group),
        'labeled': int(group.labeled.sum()),
        'label_rate': _rate(group.labeled.sum(), len(group)),
        'transitions': transitions,
        'exits': exits,
        'exit_rate': _rate(exits, transitions),
        'direction_f1': float(
            f1_score(valid.actual_state, valid.state, labels=STATES, average='macro', zero_division=0)
        )
        if len(valid)
        else None,
    }


def availability(rows: pd.DataFrame, scores: Record, polls: list[Record]) -> Record:
    """Compare adjacent clean polls only. A missing symbol is not necessarily an upstream gap."""
    start, end = scores['start_ms'], scores['end_ms']
    span = (end - start) // M
    rows = rows.copy()
    rows['slot'] = (rows.received_at - start) // M
    counts = rows.groupby('slot').size().to_dict()
    ok = {p['minute']: p for p in polls if 'received_ms' in p and 0 <= p['minute'] < span}
    clean = {
        i
        for i, p in ok.items()
        if (p['received_ms'] - start) // M == i
        and p['items'] == p['outcomes'].get('OK', 0)
        and p['items'] == counts.get(i, 0)
    }
    pairs = {i for i in clean if i + 1 in clean}
    rows['paired'] = rows.slot.isin(pairs)
    seen = pd.MultiIndex.from_frame(rows[['symbol', 'slot']])
    following = pd.MultiIndex.from_arrays([rows.symbol, rows.slot + 1])
    rows['exit'] = rows.paired & ~following.isin(seen)
    exits = rows.groupby('symbol').exit.transform('sum')
    definitions = {
        'log_atr_bp': (rows.log_atr_bp, [0, 10, 20]),
        'zero_volume_bars': (rows.zero_volume_bars, [0, 3]),
        'exits_per_symbol': (exits, [0, 1]),
    }
    groups = {}
    for name, (value, limits) in definitions.items():
        ids = np.searchsorted(limits, value)
        groups[name] = [_slice(rows[ids == i]) for i in range(len(limits) + 1)]
    hours = []
    hour = 60 * M
    for h in range(start // hour * hour, end, hour):
        left, right = (max(h, start) - start) // M, (min(h + hour, end) - start) // M
        slots = set(range(left, right))
        part = rows[rows.slot.isin(slots)]
        hours.append(
            {
                'start_ms': start + left * M,
                'end_ms': start + right * M,
                'first_absences': int((rows.exit & (rows.slot + 1).isin(slots)).sum()),
                'scheduled': len(slots),
                'successful': len(slots.intersection(ok)),
                'clean': len(slots & clean),
                'mean_items': _rate(
                    sum(ok[s]['items'] for s in slots.intersection(ok)), len(slots.intersection(ok))
                ),
                **_slice(part),
            }
        )
    # Positions before entry and after the last appearance are censored. Count them separately.
    observed = rows[rows.slot.isin(clean)].sort_values(['symbol', 'slot'])
    ranks = observed.slot.map({v: i for i, v in enumerate(sorted(clean))})
    support = ranks.groupby(observed.symbol)
    first, last = support.min(), support.max()
    inside = int((last - first + 1).sum()) - len(observed)
    distances = observed.groupby('symbol').slot.diff()
    gaps = distances[(distances > 1) & (distances == support.diff())] - 1
    return {
        'hours': hours,
        **groups,
        'clean_polls': len(clean),
        'clean_pairs': len(pairs),
        'panel_symbols': len(first),
        'panel_windows': len(observed),
        'before_first': int(first.sum()),
        'after_last': int((len(clean) - 1 - last).sum()),
        'inside': inside,
        'complete_gaps': len(gaps),
        'median_gap_minutes': float(gaps.median()) if len(gaps) else None,
        'gaps_64m': int((gaps == 64).sum()),
        'total': _slice(rows),
    }


def analyze(db: Engine, rows: pd.DataFrame, scores: Record, polls: list[Record]) -> Record:
    """Use the same time-valid forecasts as the frozen checkpoint. Never fill holes in the primary score."""
    rows = rows.copy()
    usable = rows[rows.state.isin(STATES)]
    scored = usable[usable.labeled & usable.actual_state.isin(STATES)]
    direction = _support(scored)
    w = _weights(scored)
    for name in ('state', 'momentum'):
        direction[name] = (
            float(
                f1_score(
                    scored.actual_state,
                    scored[name],
                    labels=STATES,
                    average='macro',
                    zero_division=0,
                    sample_weight=w,
                )
            )
            if len(scored)
            else None
        )
    direction['bounds'] = direction_bounds(usable[~usable.labeled | usable.actual_state.isin(STATES)])
    turn = rows.event.isin(EVENTS)
    decision = turn & (
        (rows.reason.isin(['no_turn', 'below_threshold']) & rows.action.isna())
        | (rows.reason.eq('signal') & rows.action.isin(['BUY', 'SELL']))
    )
    rows['action'] = rows.action.fillna('NONE')
    for task, eligible, pred, target, classes in (
        ('turn', turn, 'event', 'actual_event', EVENTS),
        ('decision', decision, 'action', 'decision_5m', ACTIONS),
    ):
        scored_task = eligible & rows.labeled & rows[target].isin(classes)
        sent = scored_task & rows[pred].ne(classes[1])
        rows[f'{task}_scored'] = scored_task
        rows[f'{task}_signals'] = sent
        rows[f'{task}_hits'] = sent & rows[pred].eq(rows[target])
        rows[f'{task}_events'] = scored_task & rows[target].ne(classes[1])
    result = {
        'direction': direction,
        'availability': availability(rows, scores, polls),
        'turn': _signals(db, rows[turn], 'turn', scores['as_of_ms']),
        'decision': _signals(db, rows[decision], 'decision', scores['as_of_ms']),
    }
    if (
        len(rows) != scores['prospective']
        or rows.labeled.sum() != scores['labeled']
        or any(
            result[name]['windows'] != scores[name]['windows'] for name in ('direction', 'turn', 'decision')
        )
        or any(
            result['availability']['total'][name][key] != scores[name][key]
            for name in ('turn', 'decision')
            for key in ('hits', 'signals')
        )
    ):
        raise ValueError('analysis_checkpoint_mismatch')
    return result
