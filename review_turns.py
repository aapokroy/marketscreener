"""Recheck turn definitions against the two small, deliberately selected review sets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuous_data import DEST, RAW
from labels_v1 import MINUTE_MS, label_bars
from prepare import save

Event = tuple[int, int]
RULES = {
    'chosen': (5, 0.65, 0),
    'all_gap': (5, 0.65, 4),
    'strong': (5, 1.0, 0),
    'brief': (3, 0.65, 4),
    'short': (3, 0.65, 0),
}


def events(c: NDArray[np.float64], atr: NDArray[np.float64], r: int, k: float, gap: int) -> list[Event]:
    hits: list[Event] = []
    for i in range(63, len(c) - r):
        if not atr[i] > 0 or (hits and i - hits[-1][0] < gap):
            continue
        a, b = c[i - r : i], c[i + 1 : i + r + 1]
        if c[i] <= min(a) and c[i] < min(b) and min(max(a), max(b)) - c[i] >= k * atr[i]:
            hits.append((i, 1))
        if c[i] >= max(a) and c[i] > max(b) and c[i] - max(min(a), min(b)) >= k * atr[i]:
            hits.append((i, -1))
    return hits


def tally(human: list[Event], predicted: list[Event], tol: int) -> Counter[str]:
    remaining = sorted(predicted)
    for i, sign in sorted(human):
        for j, s in remaining:
            if abs(i - j) <= tol and sign == s:
                remaining.remove((j, s))
                break
    return Counter(
        cards=1,
        events=len(human),
        calls=len(predicted),
        hits=len(predicted) - len(remaining),
    )


def review(directory: str, answers: Path) -> dict[str, Any]:
    src = json.loads((Path(__file__).parent / directory / 'sample.json').read_text())
    labels = json.loads(answers.read_text())
    assert labels['sample_id'] == src['sample_id']
    results: dict[str, Any] = {}
    counts = {(key, tol): Counter() for key in RULES for tol in (0, 1)}
    for card in src['cards']:
        a = labels['answers'][card['id']]
        if not a['done'] or a['mode'] == 'unsure':
            continue
        first = pd.to_datetime(card['start'], unit='ms', utc=True)
        raw = pd.read_pickle(RAW / f'raw_{first.day}.pkl')
        b = raw[raw.symbol.eq(card['symbol'])].reset_index(drop=True)
        offset = int(np.flatnonzero(b.timestamp == card['start'])[0])
        lo, hi = offset + src['score_from'], offset + src['score_to']
        assert lo >= 63 and hi + 5 < len(b)
        np.testing.assert_allclose(
            b[src['fields']].iloc[offset : offset + len(card['candles'])],
            card['candles'],
            atol=0,
        )
        c = b.close.to_numpy()
        tr = np.maximum(b.high, b.close.shift()) - np.minimum(b.low, b.close.shift())
        atr = tr.shift().rolling(30).mean().to_numpy()
        human = [(i + offset, sign) for i, sign in a['events']]
        assert all(lo <= i <= hi for i, _ in human)
        split = np.flatnonzero(b.timestamp.diff().to_numpy() != MINUTE_MS)
        start = int(split[split <= lo][-1])
        assert lo - start >= 63 and not np.any((split > lo) & (split <= hi + 5))
        ref = label_bars(b, cross_midnight=True).turn
        for key, rule in RULES.items():
            found = [
                (i + start, sign)
                for i, sign in events(c[start : hi + 6], atr[start : hi + 6], *rule)
                if lo <= i + start <= hi
            ]
            if key == 'chosen':
                assert found == [(i, int(ref[i])) for i in range(lo, hi + 1) if ref[i] in (-1, 1)]
            for tol in (0, 1):
                counts[key, tol].update(tally(human, found, tol))
    for (key, tol), count in counts.items():
        results.setdefault(key, {})[str(tol)] = dict(
            count, f1=2 * count['hits'] / (count['events'] + count['calls'])
        )
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('answers', type=Path)
    folder = parser.parse_args().answers
    result = {
        name: review(name, folder / f'marketscreener-turn-{suffix}.json')
        for name, suffix in [
            ('manual-turn-pilot', '25'),
            ('manual-turn-thresholds', 'thresholds-16'),
        ]
    }
    path = DEST.parent / 'delivery' / 'reports' / 'manual.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, result)
    print(result)
