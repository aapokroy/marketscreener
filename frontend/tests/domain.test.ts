import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  activeSymbol,
  aggregate,
  asRow,
  color,
  comparable,
  defaultFilters,
  diagnosed,
  draftKey,
  parseEnd,
  percent,
  performance,
  predicted,
  prob,
  selectionAt,
  seriesEnd,
  snapshotRows,
  time,
  updateDraft,
  updateFilters,
  utcInput,
  type Drafts,
  type Row,
} from '../src/domain.ts'
import { api, RunChanged } from '../src/api.ts'

function bar(i: number): Row {
  return {
    ...asRow({ ts: i * 60_000, open: 11 + i, close: 12 + i, high: 14 + i, low: 8 + i, volume: i, rd: 0 }),
    event: 'NO_TURN',
    state: 'DOWN',
    actual_state: 'DOWN',
    actual_event: 'NO_TURN',
  }
}

test('aggregate only closed UTC bins and clear all minute-level predictions and labels', () => {
  const rows = Array.from({ length: 10 }, (_, i) => bar(i + 1))
  assert.deepEqual(aggregate(rows, 5), [
    asRow({ ts: 300000, open: 16, close: 21, high: 23, low: 13, volume: 35, rd: 0 }),
  ])
  assert.deepEqual(
    aggregate(
      rows.filter((r) => r.ts !== 420000),
      5,
    ),
    [],
  )
  assert.deepEqual(aggregate(rows, 15), [])
  assert.equal(aggregate(rows, 1), rows)
})

test('matrix rows are actual, columns are predictions. Unknown targets never count as a match', () => {
  const rows: Row[] = [
    { ...bar(0), event: 'TURN_UP', actual_event: 'TURN_UP' },
    { ...bar(1), event: 'TURN_DOWN', actual_event: 'TURN_UP' },
    { ...bar(2), event: 'TURN_UP', actual_event: null },
    { ...bar(3), event: null, actual_event: 'TURN_DOWN' },
    bar(4),
  ]
  const stats = performance(rows, 'event')
  assert.deepEqual(stats.matrix, [
    [0, 0, 0],
    [0, 1, 0],
    [1, 0, 1],
  ])
  assert.equal(stats.n, 3)
  assert.equal(stats.f1, 0.5)
  assert.equal(stats.precision, 0.5)
  assert.equal(stats.recall, 0.5)
  assert.equal(performance(rows, 'state').n, 5)
  assert.equal(performance(rows, 'state').f1, 1 / 3)
  assert.equal(percent(performance([], 'state').precision), '—')
})

test('labels on a midnight boundary use UTC regardless of browser time zone', () => {
  const midnight = Date.parse('2026-10-12T00:00:00Z')
  assert.equal(time(midnight - 60000), '23:59')
  assert.equal(time(midnight), '00:00')
})

test('decision counts explicit abstentions and scores the signed price move independently of Turn', () => {
  const buy: Row = {
    ...bar(0),
    event: 'TURN_UP',
    actual_event: 'NO_TURN',
    decision: 'BUY',
    decision_probability: 0.6,
    decision_threshold: 0.5,
    decision_reason: 'signal',
    actual_decision: 'BUY',
  }
  const sell: Row = { ...buy, event: 'TURN_DOWN', decision: 'SELL' }
  const skipped: Row = { ...bar(2), decision_reason: 'no_turn', actual_decision: 'SELL' }
  const rejected: Row = {
    ...buy,
    decision: null,
    decision_probability: 0.3,
    decision_reason: 'below_threshold',
    actual_decision: 'NONE',
  }
  const rows: Row[] = [buy, sell, skipped, rejected, { ...sell, actual_decision: 'SELL' }]
  const stats = performance(rows, 'decision')
  assert.deepEqual(stats.matrix, [
    [1, 1, 0],
    [0, 1, 0],
    [1, 0, 1],
  ])
  assert.equal(stats.n, 5)
  assert.equal(stats.alerts, 3)
  assert.equal(stats.hits, 2)
  assert.equal(stats.precision, 2 / 3)
  assert.equal(stats.recall, 2 / 4)
  assert.equal(prob(skipped, 'decision'), null)
  assert.equal(prob(rejected, 'decision'), 0.3)
  assert.equal(predicted(skipped, 'decision'), 'NONE')
  assert.equal(predicted(rejected, 'decision'), 'NONE')
  assert.equal(color('SELL'), 'down')
  assert.equal(color('BUY'), 'up')
  assert.equal(color('NONE'), 'neutral')
})

test('missing or inapplicable decision data never become NONE, even if the other side is known', () => {
  const rows: Row[] = [
    { ...bar(0), decision_reason: 'no_turn', actual_decision: null },
    { ...bar(1), decision_reason: 'not_applicable', actual_decision: 'SELL' },
    { ...bar(2), decision_reason: 'expired', actual_decision: 'NONE' },
    { ...bar(3), decision_reason: 'zero_atr', actual_decision: 'NONE' },
    { ...bar(4), decision_reason: null, actual_decision: 'BUY' },
  ]
  assert.ok(rows.every((r) => !diagnosed(r, 'decision')))
  assert.ok(rows.slice(1).every((r) => predicted(r, 'decision') === null))
  assert.equal(performance(rows, 'decision').n, 0)
  assert.equal(performance(rows, 'event').n, rows.length)
})

test('a UTC end minute is inclusive and never ahead of the replay cursor', () => {
  const end = Date.UTC(2026, 9, 15, 23, 59)
  assert.equal(utcInput(end), '2026-10-15T23:59')
  assert.equal(parseEnd('2026-10-15T23:59'), end)
  assert.equal(parseEnd('1970-01-01T00:00'), 0)
  assert.equal(parseEnd(''), undefined)
  for (const invalid of [
    '1969-12-31T23:59',
    '2026-02-29T00:00',
    '2026-10-15T24:00',
    '2026-10-15',
    '10000-01-01T00:00',
  ]) {
    assert.equal(parseEnd(invalid), null)
  }
  assert.equal(seriesEnd(end, end - 60_000), end - 60_000)
  assert.equal(seriesEnd(undefined, end), end)
  assert.equal(seriesEnd(0, end), 0)
  assert.equal(seriesEnd(end), end)
  assert.equal(seriesEnd(undefined), undefined)
})

test('new symbols and an advancing left boundary cannot silently replace the inspected forecast', () => {
  const selected = activeSymbol(['BBB', 'CCC'], '')
  assert.equal(activeSymbol(['AAA', 'BBB', 'CCC'], selected), 'BBB')
  assert.equal(activeSymbol([], selected), '')
  const rows = [bar(8), bar(9), { ...bar(10), event: null, state: null }]
  assert.equal(selectionAt(rows, undefined, true)?.ts, bar(9).ts)
  assert.equal(selectionAt(rows, bar(8).ts, true), rows[0])
  assert.equal(selectionAt(rows.slice(1), bar(8).ts, true), undefined)
  assert.equal(selectionAt(rows.slice(1), bar(8).ts, false), rows[2])
})

test('drafts stay scoped to the run, ticker, minute and model, even if a save finishes after navigation', () => {
  const base = { run: 'demo-1', symbol: 'A/B', ts: 60_000, version: 'v1/base' }
  const ids = [
    base,
    { ...base, run: 'demo-2' },
    { ...base, run: 'api' },
    { ...base, symbol: 'A' },
    { ...base, ts: 0 },
    { ...base, version: 'v2' },
    { ...base, symbol: 'A', version: 'B/v1/base' },
  ].map(draftKey)
  let drafts: Drafts = {}
  for (const [i, key] of ids.entries()) {
    drafts = updateDraft(drafts, key, { review: 'unsure', comment: String(i) })
  }
  assert.equal(Object.keys(drafts).length, ids.length)
  const after = updateDraft(drafts, ids[0])
  assert.equal(drafts[ids[0]].comment, '0')
  assert.equal(after[ids[0]], undefined)
  assert.equal(after[ids[1]].comment, '1')
})

test('blind inspection uses the original 64 bars without confirmed labels or revised prices', () => {
  const window = Array.from({ length: 64 }, (_, i) => bar(i))
  const latest = window.map((b) => ({ ...b, close: b.close + 1 })).reverse()
  const r: Row = { ...bar(63), event: 'TURN_UP', actual_event: 'TURN_DOWN', review: 'wrong' }
  const blind = snapshotRows({ window, latest }, r, true)
  assert.equal(blind.length, 64)
  assert.deepEqual(
    blind.map((b) => b.close),
    window.map((b) => b.close),
  )
  assert.ok(
    blind.every(
      (b) => b.actual_event == null && b.actual_state == null && b.review == null,
    ),
  )
  assert.ok(blind.slice(0, 63).every((b) => b.event == null && b.state == null))
  assert.equal(blind[63].event, 'TURN_UP')
  const actual = snapshotRows({ window, latest }, r, false)
  assert.equal(actual[63].event, 'TURN_UP')
  assert.equal(actual[63].actual_event, 'TURN_DOWN')
  assert.equal(actual[63].close, window[63].close + 1)
  assert.equal(actual[0].close, window[0].close + 1)
})

test('event F1 is zero for a nonempty all-negative sample, undefined with no mature labels', () => {
  const events = performance([bar(0), bar(1)], 'event')
  assert.equal(events.f1, 0)
  assert.equal(events.accuracy, 1)
  assert.equal(percent(events.precision), '—')
  assert.equal(percent(events.recall), '—')
  assert.equal(percent(performance([{ ...bar(2), actual_event: null }], 'event').f1), '—')
})

test('state accuracy counts all three classes and macro F1 weights them equally', () => {
  const rows: Row[] = [
    bar(0),
    bar(1),
    { ...bar(2), state: 'FLAT', actual_state: 'FLAT' },
    { ...bar(3), state: 'DOWN', actual_state: 'UP' },
    { ...bar(4), state: 'UP', actual_state: null },
  ]
  const state = performance(rows, 'state')
  assert.equal(state.n, 4)
  assert.equal(state.accuracy, 0.75)
  assert.equal(state.f1, (4 / 5 + 1 + 0) / 3)
})

test('version comparison requires the same target revision, independently per task', () => {
  const original = bar(0)
  const revised: Row = { ...original, actual_event: 'TURN_DOWN' }
  assert.equal(comparable(original, revised, 'event'), false)
  assert.equal(comparable(original, revised, 'state'), true)
  assert.equal(comparable(original, { ...original, event: 'TURN_DOWN' }, 'event'), true)
  assert.equal(comparable(original, { ...original, actual_state: null }, 'state'), false)
  assert.equal(comparable(original, bar(1), 'state'), false)
  assert.equal(comparable(original, undefined, 'state'), false)
})

test('run conflict is surfaced to the reviewer without replaying the write', async (t) => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(null, { status: 409 }))
  const review = { run: 'first', symbol: 'A/B', ts: 0, version: 'v1', review: 'wrong', comment: 'abc' }
  await assert.rejects(api('review', {}, review), RunChanged)
  assert.equal(fetch.mock.callCount(), 1)
  assert.deepEqual(JSON.parse(fetch.mock.calls[0].arguments[1].body), review)
})

test('switching tasks clears score and version filters while preserving shared slices', () => {
  const event = updateFilters(defaultFilters, {
    mismatch: true,
    threshold: 25,
    vol: 'high',
    liquid: 'low',
  })
  for (const task of ['state', 'decision'] as const) {
    assert.deepEqual(updateFilters(event, { task }), { ...defaultFilters, task, vol: 'high', liquid: 'low' })
  }
  assert.deepEqual(updateFilters(event, { task: 'event' }), event)
  assert.deepEqual(updateFilters(event, { vol: 'all' }), { ...event, vol: 'all' })
  assert.equal(event.threshold, 25)
  assert.equal(event.mismatch, true)
})
