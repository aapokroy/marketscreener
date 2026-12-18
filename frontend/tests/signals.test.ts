import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  asRow,
  direction,
  snapshotRows,
  turnProfiles,
  type Row,
} from '../src/domain.ts'
import { probabilityLine } from '../src/probabilityLine.ts'

const t = Date.UTC(2026, 9, 15, 0, 1)
const minute = 60_000
function candle(offset: number): Row {
  return asRow({ ts: t + offset * minute, open: 2, close: 2, high: 3, low: 1, rd: 0, volume: 0 })
}
const issue: Row = {
  ...candle(0),
  event: 'TURN_DOWN',
  actual_event: 'NO_TURN',
}
test('inspection keeps outputs at t and never shifts them back to the target in blind mode', () => {
  const window = Array.from({ length: 64 }, (_, i) => candle(i - 63))
  const blind = snapshotRows({ window, latest: [] }, issue, true)
  assert.equal(blind[63].event, 'TURN_DOWN')
  assert.ok(blind.every((r) => r.actual_event === null))
  const evaluated = snapshotRows({ window, latest: [] }, issue, false)
  assert.equal(evaluated[61].actual_event, null)
  assert.equal(evaluated[63].actual_event, 'NO_TURN')
})

test('switching Turn versions swaps the thresholds and keeps Decision on the 5 FP/h model', () => {
  const [five, balance] = turnProfiles('market-1m-v32/example')
  assert.deepEqual(turnProfiles('local-balance/example'), [balance, five])
  assert.equal(five.hasDecision, true)
  assert.equal(balance.hasDecision, false)
  assert.notEqual(five.cut, balance.cut)
})

test('chart markers show both directions, skipping neutral values', () => {
  for (const key of ['UP', 'TURN_UP']) assert.equal(direction(key), 1)
  for (const key of ['DOWN', 'TURN_DOWN']) assert.equal(direction(key), -1)
  for (const key of [null, 'NO_TURN', 'FLAT']) assert.equal(direction(key), 0)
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
