import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  actual,
  aggregate,
  asRow,
  comparable,
  decisionReasons,
  decisionStatus,
  diagnosed,
  direction,
  performance,
  predicted,
  prob,
  relativeTime,
  snapshotRows,
  type DecisionInfo,
  type Row,
} from '../src/domain.ts'
import { probabilityLine } from '../src/probabilityLine.ts'

const t = Date.UTC(2026, 9, 15, 0, 1)
const minute = 60_000
const decision: DecisionInfo = {
  policy: 'joint-1m-p225',
  score: 0.35,
  threshold: 0.33,
  version: 'joint',
  reason: null,
  label_available_at: t + 6 * minute,
}
function candle(offset: number): Row {
  return asRow({ ts: t + offset * minute, open: 2, close: 2, high: 3, low: 1, rd: 0, volume: 0 })
}
const issue: Row = {
  ...candle(0),
  event: 'TURN_DOWN',
  actual_event: 'NO_TURN',
  decision: 'SELL',
  decision_info: decision,
  actual_decision: 'SELL',
}
test('inspection keeps outputs at t and never shifts them back to the target in blind mode', () => {
  const window = Array.from({ length: 64 }, (_, i) => candle(i - 63))
  const blind = snapshotRows({ window, latest: [] }, issue, true)
  assert.equal(blind[63].decision, 'SELL')
  assert.equal(blind[63].decision_info, decision)
  assert.ok(blind.every((r) => r.actual_event === null && r.actual_decision === null))
  const evaluated = snapshotRows({ window, latest: [] }, issue, false)
  assert.equal(evaluated[61].actual_event, null)
  assert.equal(evaluated[63].actual_event, 'NO_TURN')
  assert.equal(evaluated[63].actual_decision, 'SELL')
})

test('Decision distinguishes unavailable outputs, historical predictions, abstentions and signals', () => {
  const empty = candle(0)
  assert.equal(decisionStatus(empty), 'Нет данных')
  assert.equal(decisionStatus(empty, true), 'Воздержание')
  const rows = (['no_turn', 'below_cut', 'expired_horizon', 'zero_atr', 'no_threshold'] as const).map((reason) => ({
    ...empty,
    decision_info: { ...decision, reason },
  }))
  assert.equal(decisionStatus(rows[0]), 'Воздержание')
  assert.equal(decisionStatus(rows[1]), 'Воздержание')
  assert.equal(decisionStatus(rows[2]), 'Горизонт истёк')
  assert.equal(new Set(Object.values(decisionReasons)).size, 5)
  assert.equal(decisionStatus(rows[3]), 'Недоступно')
  assert.equal(decisionStatus(rows[4]), 'Недоступно')
  assert.equal(decisionStatus(issue), 'SELL')
})

test('higher timeframes never inherit either minute-level output', () => {
  const [bin] = aggregate([candle(-1), issue, candle(1), candle(2), candle(3)], 5)
  assert.equal(bin.decision, null)
  assert.equal(bin.decision_info, null)
  assert.equal(bin.actual_decision, null)
})

test('valid abstentions count as NONE, including no_turn without a numeric score', () => {
  const missed: Row = {
    ...issue,
    actual_decision: 'BUY',
    decision: null,
    decision_info: { ...decision, reason: 'no_turn', score: null, threshold: null },
  }
  const declined: Row = {
    ...issue,
    actual_decision: 'NONE',
    decision: null,
    decision_info: { ...decision, reason: 'below_cut', score: 0.1 },
  }
  const falseAlarm: Row = { ...issue, actual_decision: 'NONE' }
  const wrongSign: Row = { ...issue, actual_decision: 'BUY' }
  const rows = [missed, declined, falseAlarm, wrongSign, issue]
  assert.equal(predicted(missed, 'decision'), 'NONE')
  assert.equal(prob(missed, 'decision'), null)
  assert.equal(prob(declined, 'decision'), 0.1)
  assert.equal(comparable(issue, issue, 'decision'), false)
  const stats = performance(rows, 'decision')
  assert.deepEqual(stats.matrix, [
    [1, 0, 0],
    [1, 1, 0],
    [1, 1, 0],
  ])
  assert.equal(stats.n, 5)
  assert.equal(stats.precision, 1 / 3)
  assert.equal(stats.recall, 1 / 3)
  assert.equal(stats.f1, 1 / 3)
  assert.equal(stats.hits, 1)
  assert.equal(stats.alerts, 3)
  assert.equal(stats.truths, 3)
})

test('legacy, expired, missing and unlabelled Decision outputs never enter the matrix', () => {
  const excluded: Row[] = [
    { ...issue, decision_info: null },
    { ...issue, decision_info: { ...decision, reason: 'expired_horizon' }, decision: null },
    { ...issue, decision_info: { ...decision, score: null } },
    { ...issue, decision: null },
    { ...issue, actual_decision: null },
  ]
  assert.ok(excluded.every((r) => !diagnosed(r, 'decision')))
  assert.equal(performance(excluded, 'decision').n, 0)
  assert.equal(performance(excluded, 'event').n, excluded.length)
})

test('chart markers show upward BUY and downward SELL, skipping neutral values', () => {
  for (const key of ['BUY', 'UP', 'TURN_UP']) assert.equal(direction(key), 1)
  for (const key of ['SELL', 'DOWN', 'TURN_DOWN']) assert.equal(direction(key), -1)
  for (const key of [null, 'NONE', 'NO_TURN', 'FLAT']) assert.equal(direction(key), 0)
})

test('the comparison distinguishes late and unavailable outputs from timely ones', () => {
  const late: Row = {
    ...issue,
    decision: null,
    decision_info: { ...decision, reason: 'expired_horizon' },
  }
  assert.equal(decisionStatus(late), 'Горизонт истёк')
})

test('dense probability lines preserve all scores and need no extra markers', () => {
  const rows = [0, 1, 2].map((i) => ({ ...candle(i), state_prob: i / 2 }))
  const line = probabilityLine(rows, (r) => r.state_prob, 'blue')
  assert.deepEqual(
    line.data,
    rows.map((r) => ({ time: r.ts / 1000, value: r.state_prob })),
  )
  assert.deepEqual(line.markers, [])
  assert.deepEqual(
    probabilityLine(rows, (r) => r.event_prob, 'blue'),
    { data: [], markers: [] },
  )
})

test('lines break before missing scores and missing minutes, including sparse comparisons', () => {
  const rows = [0, 1, 2, 3, 5, 6, 8].map(candle)
  const alt = new Map(rows.filter((_, i) => i !== 2).map((r) => [r.ts, 0]))
  const line = probabilityLine(rows, (r) => alt.get(r.ts), 'orange')
  const start = t / 1000
  assert.deepEqual(line.data, [
    { time: start, value: 0 },
    { time: start + 60, value: 0, color: 'transparent' },
    { time: start + 180, value: 0, color: 'transparent' },
    { time: start + 300, value: 0 },
    { time: start + 360, value: 0, color: 'transparent' },
    { time: start + 480, value: 0 },
  ])
  assert.deepEqual(
    line.markers.map((m) => m.time),
    [start + 180, start + 480],
  )
  assert.ok(line.markers.every((m) => m.position === 'inBar' && m.color === 'orange'))
  const only = probabilityLine([candle(0)], () => 0.2, 'blue')
  assert.equal(only.markers[0].time, start)
})
