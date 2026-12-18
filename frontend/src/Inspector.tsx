import { useMemo, useState } from 'react'
import { useIsMutating, useMutation, useQueryClient } from '@tanstack/react-query'
import { ChevronDown, ChevronLeft, ChevronRight, Eye, Save } from 'lucide-react'
import { MarketChart } from './chart'
import { Button } from './components/ui/button'
import {
  amount,
  detailKey,
  draftKey,
  displayTime,
  rating,
  snapshotRows,
  time,
  turnProfiles,
  type Review,
  type Annotation,
  type Selection,
  type Detail,
  type Row,
  type Task,
} from './domain'
import { Signals } from './Signals'
import { api, RunChanged } from './api'

type Props = {
  blind: boolean
  setBlind: (b: boolean) => void
  row: Row
  rows: Row[]
  d?: Detail
  failure: boolean
  selection: Selection
  mode: Record<string, string>
  draft?: Annotation
  setDraft: (value?: Annotation) => void
  onConflict: () => void
  other?: Row
  pick: (ts: number) => void
}
function ReviewForm({ d, selection, mode, draft, setDraft, onConflict }: Props & { d: Detail }) {
  const qc = useQueryClient()
  const { review, comment } = draft ?? d
  const key = detailKey(selection)
  const busy = useIsMutating({ mutationKey: key }) > 0
  const save = useMutation({
    mutationKey: key,
    mutationFn: (value: Annotation) => api('review', mode, { ...selection, ...value }),
    onSuccess: async (_, value) => {
      await qc.cancelQueries({ queryKey: key })
      qc.setQueryData<Detail>(key, (previous) => previous && { ...previous, ...value })
      setDraft()
      void qc.invalidateQueries({ queryKey: ['series', selection.run] })
    },
    onError: (error) => {
      if (error instanceof RunChanged) onConflict()
    },
  })
  return (
    <details className="review-panel disclosure">
      <summary>
        <ChevronDown size={14} />
        Ручная оценка
        {draft ? (
          <span className="faint right">Черновик</span>
        ) : (
          review && <span className="muted right">{rating[review]}</span>
        )}
      </summary>
      <div className="review-body">
        <div className="seg my-3">
          {(Object.keys(rating) as NonNullable<Review>[]).map((k) => (
            <button
              key={k}
              className={k === review ? 'active' : ''}
              aria-pressed={k === review}
              disabled={busy}
              onClick={() => {
                setDraft({ review: k === review ? null : k, comment })
                save.reset()
              }}
            >
              {rating[k]}
            </button>
          ))}
        </div>
        <textarea
          value={comment}
          disabled={busy}
          aria-label="Комментарий"
          placeholder="Комментарий к прогнозу"
          onChange={(e) => {
            setDraft({ review, comment: e.target.value })
            save.reset()
          }}
          maxLength={2000}
        />
        <Button className="w-full mt-2" onClick={() => save.mutate({ review, comment })} disabled={busy}>
          <Save />
          {busy ? 'Сохраняю…' : save.isSuccess ? 'Сохранено' : 'Сохранить'}
        </Button>
        {save.isError && <p className="down">Не удалось сохранить оценку.</p>}
      </div>
    </details>
  )
}

function matrixValue(before: number, after: number) {
  const original = amount(before)
  if (before === after) return original
  const latest = amount(after)
  const exact = (value: number) => String(value).replace('.', ',')
  const roundedEqual = original === latest
  return (
    <>
      {roundedEqual ? exact(before) : original}
      <span className="down"> → {roundedEqual ? exact(after) : latest}</span>
    </>
  )
}

export default function Inspector(props: Props) {
  const { d, row: r, rows, pick, selection, failure, other } = props
  const { blind, setBlind } = props
  const [primary] = turnProfiles(selection.version)
  const [task, setTask] = useState<Task>('event')
  const [filter, setFilter] = useState('')
  const before = rows.filter((b) => b.ts < r.ts && b.state).at(-1)
  const after = rows.find((b) => b.ts > r.ts && b.state)
  const bars = useMemo(() => (d ? snapshotRows(d, r, blind) : []), [d, r, blind])
  const parts = task === 'event' ? d?.components : undefined
  const values = Object.entries(parts ?? d?.shap[task] ?? {})
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 10)
  const max = Math.abs(values[0]?.[1] ?? 0) || 1
  const contributions = values.map(([k, v]) => (
    <div className="shap" key={k}>
      <span>{k}</span>
      <div>
        <i
          className={v > 0 ? 'up' : 'down'}
          style={{ [v > 0 ? 'left' : 'right']: '50%', width: (Math.abs(v) / max) * 50 + '%' }}
        />
      </div>
      <b>{v.toFixed(4)}</b>
    </div>
  ))
  const changes = d?.window.filter((b, i) =>
    Object.entries(b).some(([k, v]) => bars[i][k as keyof typeof b] !== v),
  )
  return (
    <div className="board inspect">
      <div className="wide">
        <div className="panel line">
          <h2>
            {selection.symbol} · {displayTime(r.ts)} UTC
          </h2>
          <Button
            size="icon"
            title="Предыдущий прогноз"
            variant="ghost"
            disabled={!before}
            onClick={() => before && pick(before.ts)}
          >
            <ChevronLeft />
          </Button>
          <Button
            size="icon"
            title="Следующий прогноз"
            variant="ghost"
            disabled={!after}
            onClick={() => after && pick(after.ts)}
          >
            <ChevronRight />
          </Button>
          <Button
            variant={blind ? 'secondary' : 'outline'}
            size="sm"
            className="right"
            aria-pressed={blind}
            onClick={() => setBlind(!blind)}
          >
            <Eye />
            Глазами модели
          </Button>
        </div>
        {!d ? (
          <div className="panel empty">
            {!r.state ? 'У этой свечи нет прогноза' : failure ? 'Снимок недоступен' : 'Загрузка снимка…'}
          </div>
        ) : (
          <>
            <section className="panel">
              <div className="line">
                <h2>{blind ? 'Снимок при получении' : 'Последние значения'} · 64 свечи</h2>
                {!blind && (
                  <span className="muted right">
                    {changes?.length ? 'Пересмотрено ' + changes.length : 'Без пересмотров'}
                  </span>
                )}
              </div>
              <MarketChart
                key={blind ? 'original' : 'latest'}
                rows={bars}
                version={selection.version}
                selected={r.ts}
                inspector
                showActual={!blind}
              />
              <details className="disclosure clock-info">
                <summary>
                  <ChevronDown size={14} />
                  Время обработки
                </summary>
                <div className="stats">
                  {(
                    [
                      ['Создание окна', d.generated_at],
                      ['Получение', d.received_at],
                      ['Ответ', d.created_at],
                      ...(blind ? [] : [['Разметка t', d.label_available_at]]),
                      ...(!blind && d.decision_reason && d.decision_reason !== 'not_applicable'
                        ? [['Факт решения', d.decision_available_at]]
                        : []),
                    ] as [string, number | null][]
                  ).map(([k, v]) => (
                    <div key={k} title={displayTime(v)}>
                      {k}
                      <b>{v == null ? '—' : time(v, true)}</b>
                    </div>
                  ))}
                </div>
              </details>
            </section>
            <details className="panel disclosure">
              <summary>
                <ChevronDown size={14} />
                Признаки · {Object.keys(d.features).length}
              </summary>
              <div className="feature-search">
                <input
                  placeholder="Найти признак"
                  className="right"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                />
              </div>
              <div className="features">
                {Object.entries(d.features)
                  .filter(([k]) => k.includes(filter.trim().toLowerCase()))
                  .map(([k, v]) => (
                    <div className="kv" key={k}>
                      <span>{k}</span>
                      <b>{amount(v)}</b>
                    </div>
                  ))}
              </div>
            </details>
            <details className="panel disclosure">
              <summary>
                <ChevronDown size={14} />
                Входная матрица 64 × 6 {blind ? '' : 'и изменения'}
              </summary>
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      {['UTC', 'RD', 'Open', 'High', 'Low', 'Close', 'Volume'].map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {d.window.map((b, i) => (
                      <tr key={b.ts}>
                        <td>{time(b.ts)}</td>
                        {(['rd', 'open', 'high', 'low', 'close', 'volume'] as const).map((k) => (
                          <td key={k}>{blind ? amount(b[k]) : matrixValue(b[k], bars[i][k])}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </>
        )}
      </div>
      {d && (
        <aside className="explanation">
          <section className="panel summary">
            <div className="line">
              <h2>Прогноз</h2>
              <span className="muted right">1м · {time(r.ts)}</span>
            </div>
            <Signals version={selection.version} row={r} detail={d} other={other} blind={blind} />
            {!blind && <ReviewForm key={draftKey(selection)} {...props} d={d} />}
          </section>
          <section className="panel attribution">
            <div className="line">
              <h2 title="Вклад признаков в оценку модели">{parts ? primary.scoreTitle : 'Вклады SHAP'}</h2>
              <div className="seg right">
                {(['event', 'state'] as const).map((t) => (
                  <button key={t} className={task === t ? 'active' : ''} onClick={() => setTask(t)}>
                    {t === 'event' ? 'Перелом' : 'Состояние'}
                  </button>
                ))}
              </div>
            </div>
            <div className="inset">
              {contributions.slice(0, 5)}
              {!values.length && (
                <p className="muted">
                  {task === 'event' && !d.gate
                    ? 'NO_TURN определён правилом отбора. Модель перелома не запускалась.'
                    : 'Нет вкладов для этого прогноза.'}
                </p>
              )}
            </div>
            <details className="disclosure shap-detail" open={!!parts}>
              <summary>
                <ChevronDown size={14} />
                {values.length && !parts ? 'Подробнее о SHAP' : 'Как принято решение'}
              </summary>
              <div className="inset muted">
                {contributions.slice(5)}
                {!parts && values.length > 0 && (
                  <p className="mt-2">
                    Базовый логит {amount(d.base_values[task])} · {values.length} самых сильных вкладов
                  </p>
                )}
                <p className="mt-2">{d.note}</p>
              </div>
            </details>
          </section>
        </aside>
      )}
    </div>
  )
}
