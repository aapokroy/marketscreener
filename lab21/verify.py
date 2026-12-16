"""Replay saved weights without fitting. Compare whole-fold totals and raw 64-bar requests."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from aligned_features import oriented
from lab21.immediate import scores
from lab21.path import RESULT, candidates, past
from lab21.selective import ACTIONS, oriented_meta, target
from lab21.shadow import Shadow
from labels_v1 import HISTORY
from labels_v1 import MINUTE_MS as M
from market_study import FOLDS
from prepare import save
from tf_combine import load
from window64 import COLUMNS

Record = dict[str, Any]


def replay(fold: str) -> Record:
    model = Shadow(fold)
    trial = json.loads((RESULT / 'immediate.json').read_text())[fold]['test']['average']['matched']
    selective = json.loads((RESULT / 'selective.json').read_text())[fold]['test']['joint']['rare']
    source = load(fold, 'test', 'short')
    stats = {'n': 0, 'alarms': 0, 'hits': 0, 'decisions': 0, 'joint_hits': 0, 'checked': 0}
    days = FOLDS[fold]['test']
    for day in days:
        df, path, n = candidates(day, days)
        xf = oriented(df)
        prob = model.turn.model.predict_proba(xf, thread_count=2)[:, 1]
        estimate = scores(pd.concat([xf, path], axis=1), prob, model.ensemble).average.to_numpy()
        chosen = estimate >= model.alert_cut
        stats['n'] += n
        stats['alarms'] += int(chosen.sum())
        stats['hits'] += int((chosen & (df.turn == df.side)).sum())
        meta = source.loc[(source.day == day) & source.side.ne(0)].reset_index(drop=True)
        for col in ('ts', 'symbol', 'side', 'turn'):
            np.testing.assert_array_equal(df[col], meta[col])
        live = prob >= model.turn.policy['cut']
        p = model.net.predict_proba(oriented_meta(meta.assign(p_turn=prob), False), thread_count=2)[:, 1]
        actions = np.where(live & (p >= model.rare_cut), meta.side, 0).astype('int8')
        joint = target(meta.decision.to_numpy(), meta.turn.to_numpy())
        stats['decisions'] += int(np.count_nonzero(actions))
        stats['joint_hits'] += int(((actions != 0) & (actions == joint)).sum())
        # Exercise pass, reject and both sides of each policy on real first/last windows.
        keep = set()
        for mask in (actions == 1, actions == -1, ~live, live & (actions == 0), live != chosen, chosen):
            subset = np.flatnonzero(mask)
            if subset.size:
                keep.update(subset[[0, len(subset) // 2, -1]].tolist())
        raw = past(day)
        index = pd.MultiIndex.from_frame(raw[['symbol', 'timestamp']])
        for i in sorted(keep):
            end = int(meta.ts.iat[i])
            pos = index.get_loc((meta.symbol.iat[i], end))
            sample = raw.iloc[pos - HISTORY + 1 : pos + 1][['symbol', 'timestamp', *COLUMNS]]
            obs = model.estimate(sample, end + M)
            assert obs['symbol'] == meta.symbol.iat[i] and obs['status'] == 'DRY_RUN'
            assert obs['decision'] == ACTIONS[actions[i] + 1]
            np.testing.assert_allclose(obs['alternativeTurn']['score'], estimate[i], rtol=0, atol=1e-12)
            if live[i]:
                np.testing.assert_allclose(obs['probabilityOfJointEvent'], p[i], rtol=0, atol=1e-12)
            else:
                assert obs['probabilityOfJointEvent'] is None
            stats['checked'] += 1
        print(fold, day, stats, flush=True)
    for k in ('n', 'alarms', 'hits'):
        assert stats[k] == trial[k]
    assert stats['decisions'] == selective['joint']['alarms']
    assert stats['joint_hits'] == selective['joint']['hits']
    return {**stats, 'version': model.model}


if __name__ == '__main__':
    save(RESULT / 'parity.json', {fold: replay(fold) for fold in FOLDS})
