"""Causal transform for eligible extremum candidates."""

import numpy as np
import pandas as pd


def oriented(df: pd.DataFrame) -> pd.DataFrame:
    """Align the hypothesized bounce upward, independently at every eligible minute."""
    side = df.side
    x = df[
        [
            'side',
            'range',
            'volume_ratio',
            'zero_volume',
            'flat_returns',
            'atr_pct',
            'v_recent',
            'v_jump',
            'v_time',
            'v_ratio5',
            'v_ratio20',
            'v_conc5',
            's_overlap',
            's_flat5',
            's_flat20',
            's_range3',
            's_ties',
            's_span5',
            's_span20',
            's_step',
            's_micro',
            's_alt',
            's_last_share',
            'vol_5',
            'vol_30',
            'r2_6',
        ]
    ].copy()
    for col in (
        'body',
        'mom_1',
        'mom_2',
        'mom_3',
        'mom_5',
        'mom_10',
        'mom_20',
        'mom_60',
        's_prev_loc',
        's_loc',
        's_body',
        's_accel',
        'eff_5',
        'eff_10',
        'v_flow5',
        'v_flow20',
        'v_loc5',
        'slope_6',
        'slope_11',
        'past_linear',
    ):
        x['aligned_' + col] = df[col] * side
    x['wick'] = np.where(side > 0, df.lower, df.upper)
    x['counter_wick'] = np.where(side > 0, df.upper, df.lower)
    for n in (5, 10, 30, 60):
        high, low = df[f'from_high_{n}'], df[f'from_low_{n}']
        x[f'extension_{n}'] = np.where(side > 0, -low, high)
        x[f'leg_{n}'] = np.where(side > 0, -high, low)
    for n in (5, 15, 60):
        x[f'phase_{n}'] = (df.ts // 60000 + 1) % n
    return x.astype('float32')
