"""One common evaluation panel. No pooled prices or instrument identifiers."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from lab21.path import RESULT

NAVY = '#152c40'
TEAL = '#007969'
ORANGE = '#b34819'
GREY = '#486178'


def percent(x: float) -> str:
    return f'{x:.1%}'.replace('.', ',')


def plot() -> None:
    data = json.loads((RESULT / 'after_confirmation.json').read_text())['folds']['late']
    cols = [data['heads'][m] for m in ['aligned', 'ml1', 'ml2']]
    rows = [d['all_alerts'] for d in cols]
    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'text.color': NAVY,
            'axes.labelcolor': NAVY,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.spines.left': False,
            'axes.spines.bottom': False,
            'xtick.color': GREY,
            'ytick.color': NAVY,
            'font.size': 11,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.55), dpi=140)
    fig.subplots_adjust(left=0.128, right=0.973, top=0.679, bottom=0.245, wspace=0.18)
    fig.text(
        0.037,
        0.93,
        'MARKETSCREENER    /    22–27 ОКТЯБРЯ 2026    /    1 953 574 ОКНА',
        fontsize=10,
        color=TEAL,
        weight='bold',
    )
    fig.text(
        0.036,
        0.848,
        'Подтверждение точнее находит перелом. Продолжится ли движение?',
        weight='bold',
        fontsize=18,
    )
    fig.text(
        0.037,
        0.785,
        'Для каждого варианта порог подобран на валидации под recall 50%. У каждого свой набор срабатываний.',
        color=GREY,
        fontsize=11.4,
    )
    y = np.array([2.0, 1.0, 0.0])
    for ax in (a, b):
        ax.set_xlim(0, 1.005)
        ax.set_ylim(-0.48, 2.52)
        ax.set_xticks(np.arange(6) / 5)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, pad=8, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dfe6ea', linewidth=0.8)
        ax.set_yticks(y)
    a.set_yticklabels(['Сразу', 'Через 1 мин', 'Через 2 мин'], fontsize=11)
    b.set_yticklabels([])
    a.set_title('Точная минута и знак перелома', loc='left', size=13, pad=13, weight='bold')
    b.set_title('Движение в ту же сторону за 5 минут', loc='left', size=13, pad=13, weight='bold')
    for ax, first, second, labels in (
        (a, [c['turn_precision'] for c in cols], [c['turn_recall'] for c in cols], ('Precision', 'Recall')),
        (
            b,
            [r['from_t']['same_rate'] for r in rows],
            [r['from_issue']['same_rate'] for r in rows],
            ('От свечи t', 'От выдачи'),
        ),
    ):
        for v, offset, color, label in ((first, 0.18, TEAL, labels[0]), (second, -0.18, ORANGE, labels[1])):
            ax.barh(y + offset, v, height=0.26, color=color, label=label)
            for yi, x in zip(y + offset, v, strict=True):
                ax.text(x + 0.016, yi, percent(x), color=color, size=10.4, weight='bold', va='center')
        ax.legend(
            ncol=2,
            frameon=False,
            loc='upper left',
            bbox_to_anchor=(0, -0.153),
            borderaxespad=0,
            handlelength=1,
            fontsize=10.3,
        )
    fig.text(
        0.037,
        0.061,
        'Справа показана доля всех тревог с изменением close минимум на 1 ATR в указанном направлении.',
        fontsize=10.3,
        color=GREY,
    )
    fig.text(
        0.037,
        0.024,
        'Отсчёт от выдачи начинается после закрытия последней доступной свечи. Сетевая задержка не моделировалась.',
        fontsize=10.3,
        color=GREY,
    )
    fig.savefig(RESULT / 'time-origin.png', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
