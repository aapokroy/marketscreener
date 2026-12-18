import { useEffect, useMemo, useRef, useState } from 'react'
import { SlidersHorizontal } from 'lucide-react'
import * as echarts from 'echarts/core'
import { BarChart } from 'echarts/charts'
import { TooltipComponent, GridComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import {
  actual,
  CLASSES,
  comparable,
  defaultFilters,
  diagnosed,
  performance,
  percent,
  predicted,
  prob,
  updateFilters,
  type AnalysisTask,
  type ErrorFilters,
  type Row,
} from './domain'
import { Pick } from './shared'
echarts.use([BarChart, TooltipComponent, GridComponent, CanvasRenderer])

const tasks = [
  ['event', 'Перелом'],
  ['state', 'Состояние'],
  ['decision', 'Решение'],
] as const
const scoreLabel = {
  event: 'исходной оценке перелома',
  state: 'P(состояние)',
  decision: 'P(движение ≥ 1 ATR)',
}
function Counts({ rows, task }: { rows: Row[]; task: AnalysisTask }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const chart = echarts.init(ref.current)
    const bins = [Array<number>(10).fill(0), Array<number>(10).fill(0)]
    rows.forEach((r) => {
      const score = prob(r, task)
      if (score == null) return
      bins[Number(actual(r, task) === predicted(r, task))][Math.min(9, Math.floor(score * 10))]++
    })
    chart.setOption({
      grid: { left: 44, top: 15, bottom: 25, right: 14 },
      tooltip: { trigger: 'axis', confine: true },
      textStyle: { fontFamily: 'Inter Variable, sans-serif', color: '#141414' },
      xAxis: { type: 'category', data: bins[0].map((_, i) => i * 10 + '%'), axisLabel: { color: '#4b4b4b' } },
      yAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: '#e9e9e9' } },
        axisLabel: { color: '#4b4b4b' },
      },
      series: bins.map((data, i) => ({
        type: 'bar',
        name: i ? 'Совпадения' : 'Ошибки',
        stack: 'n',
        data,
        color: i ? '#24876e' : '#cc5360',
      })),
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current!)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [rows, task])
  return <div style={{ height: 210 }} ref={ref} />
}
export default function Errors({
  rows,
  hasDecision,
  secondaryName,
  others,
  filters,
  setFilters,
}: {
  rows: Row[]
  hasDecision: boolean
  secondaryName: string
  others?: Row[]
  filters: ErrorFilters
  setFilters: (next: ErrorFilters) => void
}) {
  const { task, threshold, vol, liquid, mismatch } = filters
  const [expanded, setExpanded] = useState(false)
  const activeFilters = [threshold > 0, vol !== 'all', liquid !== 'all', others && mismatch].filter(
    Boolean,
  ).length
  const patch = (change: Partial<ErrorFilters>) => setFilters(updateFilters(filters, change))
  const labels = CLASSES[task]
  const { alt, eligible } = useMemo(() => {
    const alt = new Map(others?.map((r) => [r.ts, r]))
    const median = (vals: number[]) => vals.sort((a, b) => a - b)[Math.floor(vals.length / 2)]
    const spread = (r: Row) => (r.high - r.low) / r.open
    const range = median(rows.map(spread)),
      volume = median(rows.map((r) => r.volume))
    const eligible = rows.filter(
      (r) =>
        diagnosed(r, task) &&
        (prob(r, task) ?? 0) >= threshold / 100 &&
        (vol === 'all' || (vol === 'high') === spread(r) >= range) &&
        (liquid === 'all' || (liquid === 'high') === r.volume >= volume) &&
        (!others ||
          (comparable(r, alt.get(r.ts), task) &&
            (!mismatch || predicted(alt.get(r.ts)!, task) !== predicted(r, task)))),
    )
    return { alt, eligible }
  }, [rows, others, task, threshold, vol, liquid, mismatch])
  const current = performance(eligible, task)
  const other =
    others &&
    performance(
      eligible.map((r) => alt.get(r.ts)!),
      task,
    )
  const metrics =
    task === 'decision'
      ? [
          ['Precision', 'precision'],
          ['Recall', 'recall'],
          ['Сигналы', 'alerts'],
          ['Верные сигналы', 'hits'],
        ]
      : task === 'event'
        ? [
            ['Строгий F1', 'f1'],
            ['Precision', 'precision'],
            ['Recall', 'recall'],
            ['События', 'truths'],
          ]
        : [
            ['macro F1', 'f1'],
            ['Accuracy', 'accuracy'],
            ['Совпадения', 'hits'],
          ]
  return (
    <>
      <section className="panel flex flex-wrap items-center gap-3 p-3">
        <div className="seg analysis-tasks">
          {tasks.filter(([t]) => t !== 'decision' || hasDecision).map(([t, label]) => (
            <button
              key={t}
              aria-pressed={task === t}
              className={task === t ? 'active' : ''}
              onClick={() => {
                if (task !== t) patch({ task: t })
              }}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="analysis-filter-toggle"
          aria-expanded={expanded}
          aria-controls="analysis-filters"
          onClick={() => setExpanded(!expanded)}
        >
          <SlidersHorizontal size={14} />
          Фильтры
          {activeFilters > 0 && <span>{activeFilters}</span>}
        </button>
        <div id="analysis-filters" className="analysis-filters" hidden={!expanded}>
          <label className="muted" title="Ограничивает выборку. Классы прогнозов не меняются.">
            {task === 'event' ? 'Исходная оценка перелома' : scoreLabel[task]} ≥{' '}
            <input
              type="number"
              min={0}
              max={100}
              value={threshold}
              onChange={(e) => patch({ threshold: Math.min(100, Math.max(0, +e.target.value)) })}
            />{' '}
            %
          </label>
          <Pick
            title="Размах (H−L)/O относительно медианы периода"
            value={vol}
            onChange={(e) => patch({ vol: e.target.value })}
          >
            <option value="all">Любая волатильность</option>
            <option value="high">Размах ≥ медианы</option>
            <option value="low">Размах &lt; медианы</option>
          </Pick>
          <Pick
            title="Ликвидность по объёму"
            value={liquid}
            onChange={(e) => patch({ liquid: e.target.value })}
          >
            <option value="all">Любой объём</option>
            <option value="high">Объём ≥ медианы</option>
            <option value="low">Объём &lt; медианы</option>
          </Pick>
          {others && (
            <label>
              <input
                type="checkbox"
                checked={mismatch}
                onChange={(e) => patch({ mismatch: e.target.checked })}
              />{' '}
              Расхождения версий
            </label>
          )}
          <button
            type="button"
            className="analysis-filter-reset"
            disabled={!activeFilters}
            onClick={() => setFilters({ ...defaultFilters, task })}
          >
            Сбросить
          </button>
        </div>
      </section>
      {task === 'decision' && (
        <p className="muted mt-2">
          Проверяем сдвиг цены закрытия на 1 ATR и более через 5 минут. Отказ от сигнала учитываем как NONE.
          На гистограмме только окна с прогнозом перелома.
        </p>
      )}
      {threshold > 0 && (
        <p className="muted mt-2">
          Метрики рассчитаны на окнах, прошедших фильтр по оценке выбранной версии. Классы остались исходными.
        </p>
      )}
      <div className="stats panel mt-3">
        {[...metrics, [task === 'decision' ? 'Окон с фактом' : 'С оценкой', 'n']].map(([label, key]) => {
          const format = (m: typeof current) =>
            ['n', 'truths', 'hits', 'alerts'].includes(key) ? String(m[key as 'n']) : percent(m[key as 'f1'])
          return (
            <div key={key}>
              {label}
              <b>{format(current)}</b>
              {other && <small>{secondaryName} · {format(other)}</small>}
            </div>
          )
        })}
      </div>
      <div className="split">
        <section className="panel">
          <div className="line">
            <h2>Матрица ошибок</h2>
            <span className="muted right">Строки · факт / столбцы · прогноз</span>
          </div>
          <div className="matrix">
            <span />
            {labels.map((k) => (
              <span key={k}>{k}</span>
            ))}
            {labels.map((y, i) => [
              <span key={y}>{y}</span>,
              ...labels.map((p, j) => {
                const n = current.matrix[i][j]
                return (
                  <div
                    key={y + p}
                    title={'Факт ' + y + ', прогноз ' + p}
                    style={{
                      backgroundColor: n
                        ? `color-mix(in srgb, var(--${i === j ? 'up' : 'down'}) ${5 + 31 * Math.sqrt(n / current.n)}%, white)`
                        : undefined,
                    }}
                  >
                    {n}
                  </div>
                )
              }),
            ])}
          </div>
        </section>
        <section className="panel">
          <div className="line">
            <h2>{task === 'decision' ? 'Вероятность движения в сторону перелома' : 'Окон по ' + scoreLabel[task]}</h2>
            <span className="up right">Совпали</span>
            <span className="down">Ошибки</span>
          </div>
          <Counts rows={eligible} task={task} />
        </section>
      </div>
    </>
  )
}
