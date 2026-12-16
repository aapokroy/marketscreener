export type Bar = {
  ts: number
  open: number
  high: number
  low: number
  close: number
  volume: number
  rd: number
}
export type EventName = 'TURN_UP' | 'TURN_DOWN' | 'NO_TURN'
export type StateName = 'UP' | 'DOWN' | 'FLAT'
export type DecisionInfo = {
  score: number | null
  threshold: number | null
  policy: 'joint-1m-p225'
  version: string
  reason: 'zero_atr' | 'no_threshold' | 'no_turn' | 'below_cut' | 'expired_horizon' | null
  label_available_at: number
}
type Outputs = {
  decision: 'BUY' | 'SELL' | null
  decision_info: DecisionInfo | null
  actual_decision: 'BUY' | 'SELL' | 'NONE' | null
}
export type Review = 'correct' | 'wrong' | 'unsure' | null
export type Annotation = { review: Review; comment: string }
export type Selection = { run: string; symbol: string; version: string; ts: number }
export const detailKey = ({ run, symbol, version, ts }: Selection) =>
  ['detail', run, symbol, version, ts] as const
export const draftKey = (selection: Selection) => JSON.stringify(detailKey(selection))
export type Drafts = Record<string, Annotation>
export function updateDraft(drafts: Drafts, key: string, value?: Annotation): Drafts {
  const next = { ...drafts }
  if (value) next[key] = value
  else delete next[key]
  return next
}
export type Row = Bar &
  Outputs & {
    revised: boolean
    event: EventName | null
    state: StateName | null
    event_prob: number | null
    state_prob: number | null
    actual_event: EventName | null
    actual_state: StateName | null
    review: Review
  }
export type Detail = Outputs & {
  raw_decision: Row['decision']
  decision_policy: string | null
  decision_version: string | null
  window: Bar[]
  latest: Bar[]
  received_at: number
  created_at: number
  generated_at: number
  label_available_at: number | null
  event_probabilities: Record<string, number> | null
  state_probabilities: Record<string, number>
  features: Record<string, number>
  shap: { event: Record<string, number>; state: Record<string, number> }
  base_values: { event: number | null; state: number }
  gate: boolean
  note: string
  review: Review
  comment: string
}
export type Replay = { start: number; end: number; cursor: number; speed: number; playing: boolean }
export type Meta = {
  symbols: string[]
  versions: string[]
  source: string
  mode: 'demo' | 'api'
  replay: Replay | null
  run: string
  demo_available: boolean
}
export type Task = 'event' | 'state'
export type AnalysisTask = Task | 'decision'
export const isSecondary = (task: AnalysisTask) => task === 'decision'
export type ErrorFilters = {
  task: AnalysisTask
  threshold: number
  vol: string
  liquid: string
  mismatch: boolean
}
export const defaultFilters: ErrorFilters = {
  task: 'event',
  threshold: 0,
  vol: 'all',
  liquid: 'all',
  mismatch: false,
}
export function updateFilters(filters: ErrorFilters, patch: Partial<ErrorFilters>): ErrorFilters {
  const taskChanged = patch.task != null && patch.task !== filters.task
  return {
    ...filters,
    ...(taskChanged ? { threshold: 0, mismatch: false } : {}),
    ...patch,
  }
}
const events = ['TURN_DOWN', 'NO_TURN', 'TURN_UP']
export const CLASSES = {
  event: events,
  state: ['DOWN', 'FLAT', 'UP'],
  decision: ['SELL', 'NONE', 'BUY'],
}
export const color = (v?: string | null) =>
  v && ['BUY', 'UP', 'TURN_UP'].includes(v)
    ? 'up'
    : v && ['SELL', 'DOWN', 'TURN_DOWN'].includes(v)
      ? 'down'
      : 'neutral'
export const percent = (v?: number | null, digits = 1) =>
  v == null || !Number.isFinite(v) ? '—' : (v * 100).toFixed(digits).replace('.', ',') + '%'
export const amount = (v?: number | null) =>
  v == null ? '—' : v.toLocaleString('ru-RU', { maximumSignificantDigits: 8 })
export const time = (ts: number, seconds = false) => new Date(ts).toISOString().slice(11, seconds ? 19 : 16)
export const date = (ts: number) =>
  new Date(ts)
    .toLocaleDateString('ru-RU', { timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric' })
    .replace(' г.', '')
export const displayTime = (ts?: number | null) => (ts == null ? '—' : date(ts) + ' · ' + time(ts))
export function relativeTime(ts: number, anchor: number) {
  const iso = new Date(ts).toISOString()
  return iso.slice(0, 10) === new Date(anchor).toISOString().slice(0, 10)
    ? time(ts)
    : iso.slice(8, 10) + '.' + iso.slice(5, 7) + ' ' + time(ts)
}
export const decisionReasons = {
  zero_atr: 'Нулевой ATR. Доступно только направление',
  no_threshold: 'Нет допустимого порога',
  no_turn: 'На t нет прогноза перелома',
  below_cut: 'Оценка ниже порога',
  expired_horizon: 'Горизонт истёк до выдачи',
}
export function decisionStatus(row: Outputs, legacy = false): string {
  if (row.decision_info?.reason === 'zero_atr' || row.decision_info?.reason === 'no_threshold') return 'Недоступно'
  if (row.decision_info?.reason === 'expired_horizon') return 'Горизонт истёк'
  if (row.decision) return row.decision
  if (row.decision_info || legacy) return 'Воздержание'
  return 'Нет данных'
}

export const utcInput = (ts: number) => new Date(ts).toISOString().slice(0, 16)
export function parseEnd(value: string) {
  if (!value) return undefined
  const ts = Date.parse(value + 'Z')
  return ts >= 0 && ts <= 253402300799999 && utcInput(ts) === value ? ts : null
}
export const activeSymbol = (symbols: string[], selected: string) =>
  symbols.includes(selected) ? selected : (symbols[0] ?? '')
export function seriesEnd(until: number | undefined, cursor?: number) {
  if (until == null) return cursor
  return cursor == null ? until : Math.min(until, cursor)
}

// Keep an inspected forecast pinned even as the left edge of the live feed advances.
export function selectionAt(rows: Row[], at: number | undefined, inspecting: boolean) {
  const match = rows.find((r) => r.ts === at)
  if (match || (inspecting && at != null)) return match
  if (inspecting) {
    for (let i = rows.length - 1; i >= 0; i--) {
      if (rows[i].state) return rows[i]
    }
  }
  return rows.at(-1)
}
export const versionTitle = (version: string, index: number) =>
  (index === 0 ? 'Основная' : index === 1 ? 'Базовая' : 'Версия') +
  ' · ' +
  version.split('/').at(-1)?.slice(0, 7)
export function direction(value: string | null) {
  const side = color(value)
  return side === 'up' ? 1 : side === 'down' ? -1 : 0
}
export const rating: Record<NonNullable<Review>, string> = {
  correct: 'Верно',
  wrong: 'Ошибка',
  unsure: 'Не уверен',
}

export function asRow(b: Bar): Row {
  return {
    ...b,
    event: null,
    state: null,
    actual_event: null,
    actual_state: null,
    decision: null,
    decision_info: null,
    actual_decision: null,
    event_prob: null,
    state_prob: null,
    review: null,
    revised: false,
  }
}
export function snapshotRows(d: Pick<Detail, 'window' | 'latest'>, r: Row, blind: boolean): Row[] {
  const latest = new Map(!blind ? d.latest.map((bar) => [bar.ts, bar]) : [])
  return d.window.map((bar) => {
    const row = asRow(blind ? bar : (latest.get(bar.ts) ?? bar))
    if (row.ts === r.ts) {
      row.state = r.state
      row.event = r.event
      row.decision_info = r.decision_info
      if (!blind || r.decision_info) row.decision = r.decision
      if (!blind) {
        row.actual_event = r.actual_event
        row.actual_decision = r.actual_decision
      }
    }
    return row
  })
}
export function aggregate(rows: Row[], minutes: number): Row[] {
  if (minutes === 1) return rows
  const result: Row[] = []
  for (let i = 0; i + minutes <= rows.length; i++) {
    if (rows[i].ts % (minutes * 60_000)) continue
    const bars = rows.slice(i, i + minutes)
    if (!bars.every((bar, j) => bar.ts === bars[0].ts + j * 60000)) continue
    result.push(
      asRow({
        ts: bars[0].ts,
        open: bars[0].open,
        close: bars[minutes - 1].close,
        high: Math.max(...bars.map((b) => b.high)),
        low: Math.min(...bars.map((b) => b.low)),
        volume: bars.reduce((s, b) => s + b.volume, 0),
        rd: bars[minutes - 1].rd,
      }),
    )
  }
  return result
}
export function actual(r: Row, task: AnalysisTask) {
  if (task === 'decision') return r.actual_decision
  return task === 'event' ? r.actual_event : r.actual_state
}
export function prob(r: Row, task: AnalysisTask) {
  if (task === 'decision') return r.decision_info?.score ?? null
  return task === 'event' ? r.event_prob : r.state_prob
}
export function predicted(r: Row, task: AnalysisTask) {
  if (task === 'decision') {
    const d = r.decision_info
    if (!d || d.policy !== 'joint-1m-p225' || d.reason === 'expired_horizon' || d.reason === 'zero_atr' || d.reason === 'no_threshold') return null
    if (d.reason === 'no_turn') return r.decision == null ? 'NONE' : null
    if (d.score == null) return null
    if (d.reason === 'below_cut') return r.decision == null ? 'NONE' : null
    return r.decision
  }
  return r[task]
}
export const diagnosed = (r: Row, task: AnalysisTask) => predicted(r, task) != null && actual(r, task) != null
export function comparable(r: Row, other: Row | undefined, task: AnalysisTask) {
  return (
    !isSecondary(task) &&
    !!other &&
    r.ts === other.ts &&
    diagnosed(r, task) &&
    diagnosed(other, task) &&
    actual(r, task) === actual(other, task)
  )
}
export function performance(rows: Row[], task: AnalysisTask) {
  const labels = CLASSES[task]
  const matrix = labels.map(() => [0, 0, 0])
  let n = 0
  for (const r of rows) {
    const i = labels.indexOf(actual(r, task) ?? '')
    const j = labels.indexOf(predicted(r, task) ?? '')
    if (i >= 0 && j >= 0) {
      matrix[i][j]++
      n++
    }
  }
  const axes = task === 'state' ? [0, 1, 2] : [0, 2]
  let hits = 0,
    truths = 0,
    alerts = 0,
    macro = 0
  for (const i of axes) {
    const correct = matrix[i][i]
    const count = matrix[i].reduce((a, b) => a + b, 0)
    const pred = matrix.reduce((s, line) => s + line[i], 0)
    hits += correct
    truths += count
    alerts += pred
    macro += (2 * correct) / Math.max(count + pred, 1)
  }
  const f1 = task === 'state' ? macro / 3 : (2 * hits) / Math.max(1, truths + alerts)
  return {
    n,
    matrix,
    hits,
    truths,
    alerts,
    f1: n ? f1 : NaN,
    accuracy: matrix.reduce((sum, line, i) => sum + line[i], 0) / n,
    precision: hits / alerts,
    recall: hits / truths,
  }
}
