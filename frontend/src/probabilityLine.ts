import type { LineData, SeriesMarker, UTCTimestamp } from 'lightweight-charts'
import type { Row } from './domain'

export const stamp = (ts: number) => (ts / 1000) as UTCTimestamp

export function probabilityLine(rows: Row[], score: (row: Row) => number | null | undefined, color: string) {
  const data: LineData<UTCTimestamp>[] = []
  const markers: SeriesMarker<UTCTimestamp>[] = []
  for (const row of rows) {
    const value = score(row)
    if (value != null) data.push({ time: stamp(row.ts), value })
  }
  // Lightweight Charts connects consecutive defined points across whitespace.
  // The left point controls the segment colour. A lone score needs its own dot.
  data.forEach((point, i) => {
    const left = i > 0 && point.time - data[i - 1].time === 60
    const right = i + 1 < data.length && data[i + 1].time - point.time === 60
    if (!right && i + 1 < data.length) point.color = 'transparent'
    if (!left && !right)
      markers.push({ time: point.time, position: 'inBar', shape: 'circle', color, size: 0.45 })
  })
  return { data, markers }
}
