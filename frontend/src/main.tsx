import React, { useEffect, useMemo, useRef, useState, Suspense, lazy } from 'react'
import { createRoot } from 'react-dom/client'
import * as Tabs from '@radix-ui/react-tabs'
import {
  QueryClient,
  QueryClientProvider,
  useQueryClient,
  useQuery,
  useMutation,
  queryOptions,
} from '@tanstack/react-query'
import {
  Play,
  Pause,
  RotateCcw,
  StepForward,
  CircleHelp,
  X,
  Search,
  ChartCandlestick,
  ScanSearch,
  TableProperties,
  ChevronRight,
  Clock3,
  Columns2,
  SlidersHorizontal,
} from 'lucide-react'
import { Button } from './components/ui/button'
import { MarketChart } from './chart'
import { Pick } from './shared'
import { Signals } from './Signals'
import { api, RunChanged } from './api'
import {
  activeSymbol,
  aggregate,
  amount,
  defaultFilters,
  detailKey,
  draftKey,
  parseEnd,
  displayTime,
  selectionAt,
  seriesEnd,
  turnProfiles,
  updateDraft,
  updateFilters,
  utcInput,
  versionTitle,
  type Row,
  type Detail,
  type Drafts,
  type Meta,
} from './domain'
import Inspector from './Inspector'
import '@fontsource-variable/inter'
import '@fontsource/ibm-plex-mono/latin-500.css'
import './style.css'

const Errors = lazy(() => import('./Errors'))
const client = new QueryClient({
  defaultOptions: {
    queries: {
      retry: (count, error) => !(error instanceof RunChanged) && count < 1,
      refetchOnWindowFocus: false,
    },
  },
})
const empty: Row[] = []
type Control = { action: 'play' | 'pause' | 'step' | 'restart' | 'speed'; speed?: number }
type Source = 'api' | 'demo'
const tabs = [
  ['market', 'Рынок', ChartCandlestick],
  ['inspect', 'Инспектор', ScanSearch],
  ['errors', 'Анализ ошибок', TableProperties],
] as const

function App() {
  const qc = useQueryClient()
  const [page, setPage] = useState('market')
  const [source, setSource] = useState<Source>('demo')
  const [symbolKey, setSymbol] = useState('')
  const [ver, setVer] = useState(0)
  const [compare, setCompare] = useState(false)
  const [settings, setSettings] = useState(false)
  const [tf, setTF] = useState(1)
  const [end, setEnd] = useState('')
  const [count, setCount] = useState(600)
  const [focus, setFocus] = useState<{ run: string; symbol: string; ts: number }>()
  const [blind, setBlind] = useState(false)
  const [drafts, setDrafts] = useState<Drafts>({})
  const [filters, setFilters] = useState(defaultFilters)
  const [notice, setNotice] = useState('')
  const help = useRef<HTMLDialogElement>(null)
  const mode: Record<string, string> = source === 'api' ? { mode: 'api' } : {}
  const meta = useQuery({
    queryKey: ['meta', source],
    queryFn: () => api<Meta>('meta', mode),
    refetchInterval: (q) => (q.state.data?.replay?.playing ? 800 : 3500),
  })
  const data = meta.data
  const run = data?.run ?? ''
  const replay = data?.replay
  const symbol = activeSymbol(data?.symbols ?? [], symbolKey)
  const at = focus?.run === run && focus.symbol === symbol ? focus.ts : undefined
  const setAt = (ts?: number) => setFocus(ts == null ? undefined : { run, symbol, ts })
  const versions = data?.versions ?? []
  const version = versions[ver] ?? versions[0]
  const second = versions[ver === 0 ? 1 : 0]
  const control = useMutation({
    mutationFn: (b: Control) => api<Meta>('replay', {}, b),
    onSuccess: async (m) => {
      await qc.cancelQueries({ queryKey: ['meta', 'demo'] })
      qc.setQueryData(['meta', 'demo'], m)
      void qc.invalidateQueries({ queryKey: ['series', m.run] })
    },
  })
  useEffect(() => {
    // Pin the default too. An incoming ticker may sort before the one being viewed.
    if (symbol) setSymbol(symbol)
  }, [symbol])
  useEffect(() => {
    setEnd('')
  }, [source, run])
  const until = parseEnd(end)
  const canFetch = !!symbol && !!version && !!run && until !== null
  const last = seriesEnd(until ?? undefined, replay?.cursor)
  function series(v: string, enabled: boolean) {
    // Keep the last frame only while this same feed moves forward.
    const identity = ['series', run, v, symbol, count, until]
    return queryOptions({
      queryKey: [...identity, last],
      queryFn: () =>
        api<{ rows: Row[] }>('series', {
          ...mode,
          symbol,
          version: v,
          run,
          limit: count,
          ...(last != null ? { end: last } : {}),
        }),
      placeholderData: (previous, query) =>
        query && identity.every((item, i) => item === query.queryKey[i]) ? previous : undefined,
      gcTime: 15_000,
      enabled: enabled && canFetch,
      refetchInterval: page === 'inspect' && blind ? false : 4000,
    })
  }
  const main = useQuery(series(version, true))
  const [primary, secondary] = turnProfiles(version)
  const decisionAnalysis = page === 'errors' && filters.task === 'decision'
  const comparing = compare && !!second && !decisionAnalysis
  const alt = useQuery(series(second, comparing))
  const rows = main.data?.rows ?? empty
  const others = comparing ? alt.data?.rows : undefined
  const initial = symbol === 'ASTR' && !end && !replay?.playing &&
    replay?.cursor === Date.parse('2026-10-26T04:24:00Z') ? replay.cursor - 63 * 60000 : undefined
  const current = selectionAt(rows, at ?? initial, page === 'inspect')
  useEffect(() => {
    if (page !== 'inspect' || !rows.length || main.isPlaceholderData) return
    if (at == null) setAt(current?.ts)
    if (at != null && !current && rows[0].ts > at) {
      setEnd(utcInput(Math.min(at + Math.floor(count / 2) * 60_000, 253402300799999)))
    }
  }, [page, at, current, rows, count, main.isPlaceholderData])
  const other = others?.find((r) => r.ts === current?.ts)
  const selection = { run, symbol, version, ts: current?.ts ?? -1 }
  const reviewId = draftKey(selection)
  const details = useQuery({
    queryKey: detailKey(selection),
    enabled: !!current?.state && page !== 'errors',
    queryFn: () => api<Detail>('detail', { ...mode, ...selection }),
    refetchInterval: page === 'inspect' && !blind ? 5000 : false,
  })
  const view = useMemo(() => aggregate(rows, tf), [rows, tf])
  const chosen = tf === 1 ? current : (view.find((b) => b.ts === at) ?? view.at(-1))
  const inspect = (ts: number) => {
    setAt(ts)
    setTF(1)
    setSettings(false)
    setPage('inspect')
    window.scrollTo(0, 0)
  }
  const chartId = [run, symbol, tf, count, end].join(':')
  const progress = replay ? (replay.cursor - replay.start) / Math.max(replay.end - replay.start, 1) : 0
  const issue = control.error ?? meta.error ?? main.error ?? (comparing ? alt.error : null) ?? details.error
  useEffect(() => {
    if (issue instanceof RunChanged) {
      setNotice((old) => old || 'Прогон сменился в другой вкладке. Показываем активный прогон.')
      void qc.invalidateQueries({ queryKey: ['meta', source] })
    }
  }, [qc, issue, source])
  const onReplay = (action: Control['action'], speed?: number) => {
    if (action !== 'pause' && (page !== 'inspect' || action === 'restart')) {
      setEnd('')
      setAt(undefined)
    }
    control.mutate({ action, speed })
  }
  const shift = chosen ? (chosen.close / chosen.open - 1) * 100 : 0
  return (
    <Tabs.Root
      value={page}
      onValueChange={(v) => {
        setSettings(false)
        setPage(v)
        if (v === 'inspect') {
          setTF(1)
          setAt(current?.ts)
        }
      }}
    >
      <header>
        <div className="brand">
          <img width={30} height={30} alt="" src="/mark.svg" />
          MarketScreener
        </div>
        <Tabs.List className="nav" aria-label="Разделы">
          {tabs.map(([k, t, I]) => (
            <Tabs.Trigger key={k} value={k}>
              <I size={16} />
              {t}
            </Tabs.Trigger>
          ))}
        </Tabs.List>
        <div className="source">
          <span className={'lamp ' + (issue ? 'broken' : '')} />
          {data?.demo_available ? (
            <Pick title="Источник" value={source} onChange={(e) => setSource(e.target.value as Source)}>
              <option value="demo">Демо</option>
              <option value="api">Входящие</option>
            </Pick>
          ) : (
            <span>{data ? 'Входящие' : 'Сервис'}</span>
          )}
          <Button variant="ghost" size="icon" title="Справка" onClick={() => help.current?.showModal()}>
            <CircleHelp />
          </Button>
        </div>
      </header>
      <main>
        <div className="toolbar">
          <div className="select symbol">
            <Search size={16} />
            <Pick title="Инструмент" value={symbol} onChange={(e) => setSymbol(e.target.value)}>
              {!symbol && <option>Нет данных</option>}
              {data?.symbols.map((s) => (
                <option key={s}>{s}</option>
              ))}
            </Pick>
          </div>
          {page === 'market' && (
            <div className="seg">
              {[1, 5, 15].map((n) => (
                <button
                  key={n}
                  className={tf === n ? 'active' : ''}
                  onClick={() => {
                    setTF(n)
                    setAt(undefined)
                  }}
                >
                  {n}м
                </button>
              ))}
            </div>
          )}
          <div className="settings-status">
            <span>{primary.name}</span>
            {comparing && <span>с {secondary.name}</span>}
            <span className={end ? 'fixed-end' : undefined}>
              {count / 60} ч{end && ' · до ' + end.replace('T', ' ') + ' UTC'}
            </span>
          </div>
          <Button
            size="sm"
            variant={settings ? 'secondary' : 'outline'}
            aria-label="Настройки"
            aria-expanded={settings}
            aria-controls="settings"
            title="Период, модель и сравнение"
            onClick={() => setSettings(!settings)}
          >
            <SlidersHorizontal />
            <span>Настройки</span>
          </Button>
        </div>
        <section id="settings" className="panel settings" hidden={!settings}>
          <div className="setting">
            <span>Период</span>
            <Pick title="Длина периода в минутах" value={count} onChange={(e) => setCount(+e.target.value)}>
              {[60, 180, 360, 600, 1440, 3000].map((n) => (
                <option key={n} value={n}>
                  {n < 1440 ? n / 60 + ' ч' : n === 1440 ? '24 ч' : '50 ч'}
                </option>
              ))}
            </Pick>
          </div>
          <div className="setting">
            <span>До, UTC</span>
            <label className="date" title="Конец периода UTC">
              <Clock3 size={15} />
              <input
                aria-label="Конец периода UTC"
                type="datetime-local"
                min="1970-01-01T00:00"
                max="9999-12-31T23:59"
                value={end}
                onChange={(e) => {
                  if (!e.target.validity.valid || parseEnd(e.target.value) === null) return
                  setEnd(e.target.value)
                  setAt(undefined)
                }}
              />
              {end && (
                <button
                  title="Сбросить дату"
                  onClick={() => {
                    setEnd('')
                    setAt(undefined)
                  }}
                >
                  <X size={14} />
                </button>
              )}
            </label>
          </div>
          <div className="setting">
            <span>Модель</span>
            <Pick title={version || 'Версия модели'} value={ver} onChange={(e) => {
              const next = Number(e.target.value)
              setVer(next)
              if (filters.task === 'decision' && !turnProfiles(versions[next])[0].hasDecision) {
                setFilters(updateFilters(filters, { task: 'event' }))
              }
            }}>
              {versions.map((v, i) => (
                <option key={v} value={i}>
                  {versionTitle(v, i)}
                </option>
              ))}
            </Pick>
          </div>
          <Button
            size="sm"
            title={decisionAnalysis ? 'Решение доступно только для 5 FP/час' : 'Сравнить версии моделей на тех же минутах'}
            variant={comparing ? 'secondary' : 'outline'}
            disabled={!second || decisionAnalysis}
            aria-pressed={comparing}
            onClick={() => {
              if (compare && filters.mismatch) setFilters(updateFilters(filters, { mismatch: false }))
              setCompare(!compare)
            }}
          >
            <Columns2 />
            {comparing ? 'Сравнение' : 'Сравнить'}
          </Button>
          {replay && (
            <Button
              size="sm"
              variant="ghost"
              disabled={control.isPending}
              title="Новый прогон"
              onClick={() => {
                if (window.confirm('Начать новый прогон? Текущие оценки останутся в предыдущем прогоне.'))
                  onReplay('restart')
              }}
            >
              <RotateCcw /> Новый прогон
            </Button>
          )}
        </section>
        {replay && (
          <div className="replay">
            <Button
              size="icon"
              title={replay.playing ? 'Пауза' : 'Воспроизвести'}
              disabled={progress >= 1 || control.isPending}
              onClick={() => onReplay(replay.playing ? 'pause' : 'play')}
            >
              {replay.playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
            </Button>
            <Button
              size="icon"
              title="На одну свечу вперёд"
              variant="ghost"
              disabled={progress >= 1 || control.isPending}
              onClick={() => onReplay('step')}
            >
              <StepForward />
            </Button>
            <Pick
              title="Свечей в секунду"
              value={replay.speed}
              onChange={(e) => control.mutate({ action: 'speed', speed: +e.target.value })}
            >
              {[0.25, 0.5, 1, 2, 5, 10, 20, 30].map((n) => (
                <option key={n} value={n}>
                  {n}×
                </option>
              ))}
            </Pick>
            <span className="src">{data?.source}</span>
            <progress value={progress} max={1} aria-label="Ход воспроизведения" />
            <span className="mono">{displayTime(replay.cursor)} UTC</span>
          </div>
        )}
        {notice && (
          <div className="warning" role="status">
            {notice}{' '}
            <Button size="sm" variant="ghost" onClick={() => setNotice('')}>
              Закрыть
            </Button>
          </div>
        )}
        {issue && !(issue instanceof RunChanged) && (
          <div className="warning">
            {issue.message}{' '}
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                control.reset()
                void qc.invalidateQueries()
              }}
            >
              Повторить
            </Button>
          </div>
        )}
        {meta.isLoading || main.isLoading ? (
          <div className="empty">Загрузка данных…</div>
        ) : !rows.length ? (
          <div className="empty">
            <ChartCandlestick size={36} />
            <h2>Нет свечей</h2>
            {end ? 'Попробуйте другой период.' : 'Здесь появятся принятые окна POST /predict.'}
          </div>
        ) : (
          <>
            <Tabs.Content value="market">
              <div className="board">
                <section className="panel wide">
                  <div className="line">
                    <h2>
                      {symbol} <span className="muted">· {tf}м</span>
                    </h2>
                    {chosen && (
                      <>
                        <b className="mono price">{amount(chosen.close)}</b>
                        <span className={shift >= 0 ? 'up mono' : 'down mono'}>
                          {shift > 0 ? '+' : ''}
                          {shift.toFixed(2)}%
                        </span>
                      </>
                    )}
                    <span className="faint right">{view.length} свечей · UTC</span>
                  </div>
                  {chosen ? (
                    <MarketChart
                      key={chartId}
                      rows={view}
                      selected={chosen.ts}
                      pick={setAt}
                      compare={others}
                      version={version}
                      overlay={tf === 1}
                    />
                  ) : (
                    <div className="empty">Недостаточно завершённых интервалов</div>
                  )}
                </section>
                <aside className="panel summary">
                  <div className="line">
                    <h2>{tf === 1 ? 'Прогноз' : 'Агрегация'}</h2>
                    <span className="muted right">{chosen && displayTime(chosen.ts)}</span>
                  </div>
                  {tf === 1 && current?.state ? (
                    <>
                      <Signals version={version} row={current} detail={details.data} other={other} />
                      <Button className="cta" onClick={() => inspect(current.ts)}>
                        Разобрать прогноз <ChevronRight />
                      </Button>
                    </>
                  ) : (
                    <div className="inset muted">
                      {tf !== 1
                        ? 'Показаны полные интервалы. Прогнозы доступны на 1м.'
                        : 'На выбранной минуте нет прогноза. Для расчёта нужны 64 последовательные свечи.'}
                      {tf !== 1 && (
                        <Button className="mt-4" variant="outline" onClick={() => setTF(1)}>
                          Перейти к 1м
                        </Button>
                      )}
                    </div>
                  )}
                </aside>
              </div>
            </Tabs.Content>
            <Tabs.Content value="inspect">
              {current ? (
                <Inspector
                  row={current}
                  rows={rows}
                  blind={blind}
                  setBlind={setBlind}
                  d={details.data}
                  failure={!!details.error}
                  selection={selection}
                  mode={mode}
                  draft={drafts[reviewId]}
                  setDraft={(value) => setDrafts((existing) => updateDraft(existing, reviewId, value))}
                  onConflict={() => {
                    setNotice('Прогон сменился в другой вкладке. Оценка не сохранена в новом прогоне.')
                    void qc.invalidateQueries({ queryKey: ['meta', source] })
                  }}
                  other={other}
                  pick={setAt}
                />
              ) : (
                <div className="empty">
                  Выбранная минута вне периода.
                  <Button variant="outline" onClick={() => setAt(undefined)}>
                    К последнему прогнозу
                  </Button>
                </div>
              )}
            </Tabs.Content>
            <Tabs.Content value="errors">
              <Suspense fallback={<div className="empty">Загрузка аналитики…</div>}>
                {comparing && !others ? (
                  <div className="empty">
                    {alt.error ? 'Сравнение версий недоступно.' : 'Загрузка второй версии…'}
                  </div>
                ) : (
                  <Errors
                    hasDecision={primary.hasDecision}
                    secondaryName={secondary.name}
                    rows={rows}
                    others={others}
                    filters={filters}
                    setFilters={setFilters}
                  />
                )}
              </Suspense>
            </Tabs.Content>
          </>
        )}
        <footer>
          {data?.source} · UTC{' '}
          <span>
            Графики{' '}
            <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">
              TradingView Lightweight Charts™
            </a>{' '}
            © TradingView, Inc.
          </span>
        </footer>
      </main>
      <dialog
        ref={help}
        onClick={(e) => {
          if (e.target === help.current) help.current.close()
        }}
      >
        <article>
          <div className="line">
            <h2>Как читать график</h2>
            <Button size="icon" className="right" variant="ghost" onClick={() => help.current?.close()}>
              <X />
            </Button>
          </div>
          <p>
            В «Настройках» можно выбрать период и версию модели, включить сравнение или начать новый прогон.
            Период задаёт максимум минутных свечей до указанного времени UTC. При разрывах фактический отрезок
            может быть длиннее. Конец периода ограничивает время открытия свечей, разметка актуальна на момент
            просмотра. Пустая дата ведёт к последней доступной свече. В начале прогона часть периода ещё
            недоступна. Нажмите на свечу, чтобы выбрать прогноз. Колесо мыши меняет масштаб, перетаскивание
            двигает график.
          </p>
          <p>
            «5 FP/час» использует порог, подобранный для среднего по инструментам на валидации. На каждом отдельном участке частота ошибок может отличаться. «Баланс» учитывает три предыдущие минуты, новая версия — пять. Зелёный фон означает UP, красный DOWN, фон без заливки FLAT или отсутствие прогноза. Стрелки
            показывают прогноз основной модели, квадраты — второй модели, чёрные точки — строгую разметку. Маркер под свечой означает TURN_UP, над свечой — TURN_DOWN. Слои переключаются в легенде.
          </p>
          <p>
            На графике балл каждой модели разделён на её порог. От единицы модель выдаёт сигнал. Исходные баллы доступны в «Оценках и порогах». Фильтр ошибок перелома использует общую вспомогательную трёхклассовую оценку. Вероятность состояния относится к выбранному
            классу. Прогнозы используют пороги и могут отличаться от наиболее вероятного класса. Метка
            подтверждается после следующих пяти закрытий.
          </p>
          <p>
            «Решение» доступно в профиле «5 FP/час». При достаточной вероятности движения TURN_UP
            даёт BUY, а TURN_DOWN — SELL. NONE в прогнозе означает отказ от сигнала, прочерк — нет данных.
            Факт зависит только от изменения цены закрытия за следующие 5 минут. Рост минимум на 1 ATR(30)
            даёт BUY, снижение минимум на 1 ATR(30) — SELL, иначе NONE. ATR берём за 30 минут до выбранной
            свечи. Доходность сделок не рассчитываем.
          </p>
          <p>
            В демо скорость 1× означает одну свечу в секунду. Инспектор удерживает выбранную минуту, пока
            поток движется. В режиме «Глазами модели» видны исходный снимок и прогноз без разметки и
            комментариев. Черновики оценок хранятся до перезагрузки страницы.
          </p>
          <p>
            Анализ ошибок учитывает только окна с готовой разметкой. Зачёт строгий, без допуска по времени. F1 для переломов учитывает оба знака события. Ошибка знака даёт
            одновременно FP и FN. У состояния усредняется F1 трёх классов. Ручная оценка относится ко всему
            окну и не влияет на метрики.
          </p>
        </article>
      </dialog>
    </Tabs.Root>
  )
}
createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <QueryClientProvider client={client}>
      <App />
    </QueryClientProvider>
  </React.StrictMode>,
)
