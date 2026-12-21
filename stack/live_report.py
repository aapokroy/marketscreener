"""Build local, quote-free summaries of the predeclared live checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sqlalchemy import Engine, text

from features import ratio
from labels_v1 import MINUTE_MS as M
from mock_receiver import STATES
from prepare import ROOT
from stack.db import Record, connect
from stack.live import save
from stack.live_analysis import analyze
from stack.live_evaluation import evaluate_live


def local(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, ZoneInfo('Europe/Moscow')).strftime('%d.%m %H:%M')


def percent(rate: float | None) -> str:
    return '—' if rate is None else f'{100 * rate:.2f}%'.replace('.', ',')


def momentum(windows: list[list[list[float]]]) -> list[str]:
    """The October mom_5 baseline on original, as-received windows."""
    return _features(windows).momentum.tolist()


def _features(windows: list[list[list[float]]]) -> pd.DataFrame:
    x = np.asarray(windows, dtype=np.float64)
    previous = x[:, -32:-2, 4]
    high = np.maximum(x[:, -31:-1, 2], previous)
    low = np.minimum(x[:, -31:-1, 3], previous)
    scale = (np.log(high) - np.log(low)).mean(axis=1)
    change = np.log(x[:, -1, 4]) - np.log(x[:, -6, 4])
    value = ratio(change, scale).astype(np.float32)
    return pd.DataFrame(
        {
            'momentum': np.where(value >= 1, 'UP', np.where(value <= -1, 'DOWN', 'FLAT')),
            'log_atr_bp': 1e4 * scale,
            'zero_volume_bars': (x[:, -30:, 5] == 0).sum(axis=1),
        }
    )


def diagnostics(db: Engine, scores: Record, polls: list[Record]) -> Record:
    """Use unchanged snapshots for the baseline. Never materialise tickers or candles in reports."""
    q = text("""
        SELECT x.symbol, x.ts, x.received_at, x.generated_at, p.created_at, x.matrix,
               y.actual_state, y.actual_event, y.decision_5m, y.available_at IS NOT NULL AS labeled,
               p.event, p.state, json_extract(p.result, '$.decision') AS action,
               json_extract(p.result, '$.decision_reason') AS reason
        FROM snapshots x JOIN predictions p USING(run, symbol, ts, version)
        LEFT JOIN labels y ON y.run=x.run AND y.symbol=x.symbol AND y.ts=x.ts
          AND y.version=:label_version AND y.available_at BETWEEN x.ts+360000 AND :as_of_ms
        WHERE x.run='api' AND x.version=:model_version AND p.snapshot_version=p.version
          AND x.received_at >= :start_ms AND x.received_at < :end_ms
          AND x.ts+60000 <= x.received_at AND x.received_at <= p.created_at
          AND p.created_at < x.ts+360000
          AND coalesce(json_extract(p.result, '$.decision_reason'), '') != 'expired'
    """)
    parts = []
    for part in pd.read_sql_query(q, db, params=scores, chunksize=512):
        if not part.empty:
            features = _features([json.loads(x) for x in part.pop('matrix')])
            parts.append(part.reset_index(drop=True).join(features))
    if not parts:
        return {}
    rows = pd.concat(parts, ignore_index=True)
    rows['labeled'] = rows.labeled.astype(bool)
    close = rows.ts + M
    commit = rows.received_at.map(
        {p['received_ms']: p['committed_ms'] for p in polls if 'received_ms' in p}
    )
    previous = json.loads((ROOT / 'manifests/dataset-manifest.json').read_text())
    old = {Path(item['file']).stem for item in previous['files']}
    symbols = set(rows.symbol)
    cohorts = {}
    for name, subset in [('archive', symbols & old), ('new', symbols - old)]:
        cohorts[name] = evaluate_live(
            db,
            scores['model_version'],
            scores['start_ms'],
            scores['end_ms'],
            symbols=subset,
            as_of_ms=scores['as_of_ms'],
        )
    matched = rows.dropna(subset=['actual_state'])
    cases = rows.loc[rows.event.notna() & rows.decision_5m.notna()]
    calls = cases.loc[cases.event.isin(['TURN_UP', 'TURN_DOWN'])]
    hits = calls.event.map({'TURN_UP': 'BUY', 'TURN_DOWN': 'SELL'}).eq(calls.decision_5m)
    return {
        'cohorts': cohorts,
        'analysis': analyze(db, rows, scores, polls),
        'received_ms_p50': float((rows.received_at - close).median()),
        'created_ms_p95': float((rows.created_at - close).quantile(0.95)),
        'committed_before_next_close': int((commit < close + M).sum()),
        'committed_after_horizon': int((commit >= close + 5 * M).sum()),
        'unknown_commit': int(commit.isna().sum()),
        'before_start': int((close < scores['start_ms']).sum()),
        'momentum_f1': float(
            f1_score(
                matched.actual_state, matched.momentum, labels=STATES, average='macro', zero_division=0
            )
        )
        if len(matched)
        else None,
        'momentum_n': len(matched),
        'all_turn_hits': int(hits.sum()),
        'all_turn_issued': len(calls),
        'all_turn_precision': float(hits.mean()) if len(calls) else None,
    }


def decimal(number: float | None) -> str:
    return '—' if number is None else f'{number:.2f}'.replace('.', ',')


def _interval(values: list[float | None] | None, unit: str = '%') -> str:
    if not values or None in values:
        return '—'
    ends = [decimal(v * (100 if unit else 1)) for v in values if v is not None]
    return (ends[0] if values[0] == values[1] else ' … '.join(ends)) + unit


def render_analysis(scores: Record, details: Record) -> str:
    result = details['analysis']
    a, direction = result['availability'], result['direction']
    b = direction['bounds']
    comparison = [
        f'| Direction, macro F1 | {percent(scores["direction"]["macro_f1"])} | {percent(direction["state"])} |',
        f'| mom_5, macro F1 | {percent(details["momentum_f1"])} | {percent(direction["momentum"])} |',
    ]
    sizes, sensitivity = [], []
    for title in ('Direction', 'Turn', 'Decision'):
        k = title.lower()
        s = result[k]
        sizes.append(
            f'| {title} | {s["windows"]} | {s["symbols"]} | {s["under_60"]} | '
            f'{s["min"] if s["min"] is not None else "—"} / {decimal(s["median"])} / '
            f'{s["max"] if s["max"] is not None else "—"} |'
        )
        if k == 'direction':
            continue
        for metric in ('precision', 'recall'):
            comparison.append(
                f'| {title}, {metric} | {percent(scores[k][metric])} | {percent(s[metric])} |'
            )
        limits = s['bounds']
        sensitivity.append(
            f'| {title} | {s["unlabeled"]} | {s["unscored_signals"]} | {_interval(limits["precision"])} | '
            f'{_interval(limits["recall"])} | {_interval(limits["ticker_fp_hour"], "")} |'
        )
    slices = []
    definitions = {
        'log_atr_bp': ['log-ATR = 0', '0 < log-ATR ≤ 10', '10 < log-ATR ≤ 20', 'log-ATR > 20'],
        'zero_volume_bars': [
            'Нулевой объём, 0 минут',
            'Нулевой объём, 1–3 минуты',
            'Нулевой объём, ≥ 4 минут',
        ],
        'exits_per_symbol': ['Без выпадений', 'Одно выпадение', 'Повторные выпадения'],
    }
    for key, labels in definitions.items():
        for label, part in zip(labels, a[key], strict=True):
            slices.append(
                f'| {label} | {part["symbols"]} | {part["windows"]} | {percent(part["label_rate"])} | '
                f'{part["exits"]} / {part["transitions"]} | {percent(part["exit_rate"])} | '
                f'{percent(part["direction_f1"])} |'
            )
    hours = []
    for h in a['hours']:
        interval = f'{local(h["start_ms"])}–{local(h["end_ms"])[-5:]}'
        hours.append(
            f'| {interval} | {h["successful"]} / {h["scheduled"]} | {decimal(h["mean_items"])} | '
            f'{h["symbols"]} | {h["windows"]} | {percent(h["label_rate"])} | '
            f'{h["first_absences"]} | {percent(h["direction_f1"])} |'
        )
    total = a['total']
    gaps = (
        (
            f'Медианная длительность — {decimal(a["median_gap_minutes"])} мин. '
            f'Ровно 64 минуты длились {a["gaps_64m"]} из них.'
        )
        if a['complete_gaps']
        else ''
    )
    return f"""
## Влияние состава выборки

Эти разрезы добавили после первого часа наблюдений. Основные метрики и правила допуска остались прежними.

| Метрика | По окнам | Равный вес тикеров |
| --- | ---: | ---: |
{chr(10).join(comparison)}

Для каждой задачи вес одного размеченного окна равен 1 / n, где n — число пригодных окон этого тикера. По взвешенным счётчикам считаем метрики. Для Direction усредняем F1 по трём классам. В основной оценке FP/час каждый тикер уже имеет одинаковый вес.

| Задача | Окон с оценкой | Тикеров | Тикеров с менее чем 60 окнами | Окон на тикер, мин. / медиана / макс. |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(sizes)}

Инструменты с короткой историей сохранены. Тикер без единой пригодной метки в соответствующую оценку не входит.

## Что меняют пропущенные метки

Всего выдано прогнозов — {scores['prospective']}. Без метки через пять минут или позже осталось {scores['overdue_unlabeled']}. Ожидают пятого закрытия — {scores['pending']}. При произвольном заполнении пропусков macro F1 модели Direction лежит в пределах **{_interval(b['macro_f1'])}**. Разность macro F1 модели и mom_5 при общей разметке лежит в пределах **{_interval(b['gain'], ' п. п.')}**

| Задача | Окон без метки | Сигналов в них | Precision | Recall | FP/час |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(sensitivity)}

Для Turn исключаем переломы, которые противоречат известным ценам. Верхняя граница числа дополнительных попаданий равна {result['turn']['possible_extra_hits']}, числа пропущенных событий — {result['turn']['possible_extra_misses']}. Для Decision допускаем любой исход. В сценариях FP/час учитываем все допущенные окна, включая окна без метки. При этом у каждого тикера может измениться знаменатель и в среднее могут войти новые тикеры.

Границы относятся к выданным прогнозам при фиксированных известных исходах. Оценки консервативны. Для Direction допустимые попадания ограничиваем по каждому классу отдельно, сохраняя общее число меток. Крайние значения могут быть недостижимы. Статистическую неопределённость и качество в отсутствие окна эти границы не описывают.

## Доступность инструментов

Сравниваем только соседние минуты без ошибок опроса, дублей и отсева окон. Число пар таких опросов — {a['clean_pairs']}. Инструмент исчезал из ответа READY на следующей минуте в **{total['exits']} из {total['transitions']}** наблюдаемых переходов ({percent(total['exit_rate'])}). Причину по этому потоку определить нельзя.

Сетка наблюдений охватывает {a['panel_symbols']} инструментов и {a['clean_polls']} пригодных опросов. Получено окон — {a['panel_windows']}. До первого появления тикеров пустовало {a['before_first']} ячеек, между появлениями — {a['inside']}, после последнего — {a['after_last']}. Число внутренних разрывов с полностью наблюдаемой длительностью — {a['complete_gaps']}. {gaps}

### Рыночные условия перед выпадением

| Группа | Тикеров | Окон | С меткой | Выпадений / переходов | Доля | F1 Direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(slices)}

Волатильность измеряем средним истинным диапазоном логарифмов цен за 30 предшествующих минут в базисных пунктах. Число свечей без объёма за последние 30 минут служит косвенной мерой торговой активности. Оба признака взяты из исходного окна до возможного исчезновения. Группы по числу выпадений определены за весь период. Один тикер может попадать в разные режимы рынка.

### Доступность по времени суток

| Интервал, мск | Опросы | READY в среднем | Тикеров | Окон | С меткой | Выпадений | F1 Direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(hours)}

Время получения определяет интервал прогноза. Выпадение отнесено к первой минуте отсутствия. Опросы показаны как число успешных из запланированных. READY — среднее число элементов ответа на успешный опрос до локальных проверок. Доля окон с меткой рассчитана среди допущенных прогнозов. Полный состав списка поставщика неизвестен. В JSON для каждого разреза приведены также число сигналов, попадания, события, precision и recall для Turn и Decision.
"""


def render(title: str, x: Record, d: Record, polls: list[Record]) -> str:
    span = (x['end_ms'] - x['start_ms']) // M
    ok = [p for p in polls if 'received_ms' in p and x['start_ms'] <= p['received_ms'] < x['end_ms']]
    duplicates = sum(p['outcomes'].get('duplicate', 0) for p in ok)
    received = sum(p['items'] for p in ok)
    header = f"""# MarketScreener. Проверка на потоке 2engine

**{title}**. Прогнозы по запросам с {local(x['start_ms'])} до {local(x['end_ms'])} мск, правая граница не включена. Метки на {local(x['as_of_ms'])} мск. [Параметры прогона](plan.json) сохранены до первого запроса. Версия `{x['model_version']}`.

| Приём и проверка | Количество |
| --- | ---: |
| Успешные опросы / запланированные | {len(ok)} / {span} |
| Полученные окна / дубли / прочие пропуски и ошибки | {received} / {duplicates} / {received - duplicates - x['predictions']} |
| Уникальные прогнозы / инструменты | {x['predictions']} / {x['symbols']} |
| Просроченные прогнозы / ошибки временного порядка | {x['expired']} / {x['invalid_time']} |
| Известны все пять следующих свечей / прогнозы до исхода | {x['labeled']} / {x['prospective']} |
| Ещё не наступило пятое закрытие / всё ещё нет метки после него | {x['pending']} / {x['overdue_unlabeled']} |
| Нулевой ATR на входе | {x['zero_atr']} |
"""
    if not d:
        return header + '\nНет доступных для оценки прогнозов.\n'
    quality = []
    for task in ('Turn', 'Decision'):
        s = x[task.lower()]
        quality.append(
            f'| {task} | {s["windows"]} | {s["signals"]} | {s["hits"]} | {s["opportunities"]} | '
            f'{percent(s["precision"])} | {percent(s["recall"])} | {decimal(s["ticker_fp_hour"])} |'
        )
    cohorts = []
    for k, name in [('archive', 'Есть в октябрьском архиве'), ('new', 'Отсутствуют в архиве')]:
        r = d['cohorts'][k]
        a, b = r['turn'], r['decision']
        cohorts.append(
            f'| {name} | {r["symbols"]} | {r["direction"]["windows"]} | {percent(r["direction"]["macro_f1"])} | '
            f'{a["hits"]} / {a["signals"]} | {b["hits"]} / {b["signals"]} |'
        )
    strict = x['before_next_close']
    return (
        header
        + f"""
## Результаты

Для Direction macro F1 по трём классам составила **{percent(x['direction']['macro_f1'])}**. Правило по изменению цены за пять минут дало {percent(d['momentum_f1'])}. Число проверенных окон в каждом расчёте — {x['direction']['windows']} и {d['momentum_n']} соответственно.

| Задача | Окон с меткой | Сигналов | Попаданий | Событий | Precision | Recall | Ложных в час |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(quality)}

Для Turn должны совпасть минута и знак. Для Decision проверяем знак сдвига не менее 1 ATR к пятому закрытию. В знаменатель полноты входят все целевые события, включая пропущенные. Частоту ошибок на 60 размеченных минут усредняем по инструментам. Прочерк означает пустой знаменатель.

При выдаче решения на каждом сигнале Turn к пятому закрытию подтвердились бы {d['all_turn_hits']} из {d['all_turn_issued']} сигналов ({percent(d['all_turn_precision'])}).

## Состав потока

| Тикеры | Инструментов | Окон Direction | Macro F1 | Turn, верных / выдано | Decision, верных / выдано |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(cohorts)}

Группы определены по точному коду инструмента в октябрьском архиве. Это дополнительный разрез. Совпадение кода не гарантирует тождества актива.

## Время получения и выдачи

От закрытия свечи до получения пакета по медиане прошло {decimal(d['received_ms_p50'] / 1000)} с. 95-й перцентиль задержки до создания прогноза составил {decimal(d['created_ms_p95'] / 1000)} с. Время включает ожидание опроса на 35-й секунде минуты.

| Контроль времени | Число прогнозов |
| --- | ---: |
| Созданы до следующего закрытия | {strict['prospective']} |
| Записаны в базу до следующего закрытия | {d['committed_before_next_close']} |
| Записаны при пятом закрытии или позднее | {d['committed_after_horizon']} |
| Неизвестно время записи | {d['unknown_commit']} |
| Последняя входная свеча закрылась до начала периода | {d['before_start']} |

Модели и пороги зафиксированы до сбора. Метки рассчитаны по истории API с учётом исправлений свечей. Прогнозы не менялись. Проверка охватывает только доступные окна READY. Соседние окна зависимы. На коротком интервале доли по нескольким сигналам не дают устойчивой оценки качества. Доходность и исполнение сделок не проверяли.
"""
    )


def publish(folder: Path, name: str, title: str) -> None:
    scores = json.loads((folder / f'{name}.json').read_text())
    polls = [
        json.loads(row) for row in (folder / 'polls.jsonl').read_text().splitlines() if row.endswith('}')
    ]
    db = connect(f'sqlite:///file:{folder.resolve()}/holdout.sqlite?mode=ro&uri=true')
    try:
        extra = diagnostics(db, scores, polls)
    finally:
        db.dispose()
    save(folder / f'{name}-details.json', extra)
    doc = render(title, scores, extra, polls)
    if name == 'final' and extra:
        doc += render_analysis(scores, extra)
    for part in (name, 'latest'):
        tmp = folder / f'{part}.part'
        tmp.write_text(doc)
        tmp.replace(folder / f'{part}.md')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument(
        '--watch', action='store_true', help='Report only the two interim checkpoints during collection'
    )
    args = parser.parse_args()
    os.umask(0o077)
    f = args.folder
    if not args.watch:
        if not (f / 'final.json').exists():
            parser.error('No final checkpoint. Check finished.json or pass --watch while collecting.')
        publish(f, 'final', 'Итоговый период')
        return

    # The final report belongs to the main process. Historical labels may have been revised.
    plan = json.loads((f / 'plan.json').read_text())
    names = {'first-10m': 'Первые десять минут', 'first-60m': 'Первый час'}
    while not (f / 'final.json').exists() and not (f / 'finished.json').exists():
        for name, title in names.items():
            if (f / f'{name}.json').exists() and not (f / f'{name}.md').exists():
                publish(f, name, title)
        if time.time() > plan['end_ms'] / 1000 + 15 * 60:
            break
        time.sleep(10)


if __name__ == '__main__':
    main()
