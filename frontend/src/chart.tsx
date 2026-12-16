import { useEffect, useRef, useState } from 'react'
import {
  createChart,
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  createSeriesMarkers,
  type SeriesMarker,
  type UTCTimestamp,
} from 'lightweight-charts'
import { amount, direction, time, type Row } from './domain'
import { probabilityLine, stamp } from './probabilityLine'
import { Button } from './components/ui/button'
import { Maximize, Minus, Plus } from 'lucide-react'

const green = '#39c7a2',
  red = '#f27184'
const base = { lastValueVisible: false, priceLineVisible: false }
const keyOf = (r: Row) => stamp(r.ts)

export function MarketChart({
  rows,
  selected,
  pick,
  compare,
  overlay = true,
  showActual = true,
  showDecision = false,
  inspector = false,
}: {
  rows: Row[]
  selected: number
  pick?: (ts: number) => void
  compare?: Row[]
  overlay?: boolean
  showActual?: boolean
  showDecision?: boolean
  inspector?: boolean
}) {
  const box = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<number>()
  const [layers, setLayers] = useState({
    event: true,
    actual: true,
    state: true,
    trade: inspector,
  })
  const getPick = useRef(pick)
  getPick.current = pick
  const chartRef = useRef<ReturnType<typeof mount>>(null)
  const chosen = rows.find((r) => r.ts === selected)
  const current = rows.find((r) => r.ts === hover) ?? chosen ?? rows.at(-1)
  function mount(el: HTMLElement) {
    const chart = createChart(el, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: '#12161f' },
        textColor: '#8a95a8',
        fontSize: 11,
        fontFamily: 'IBM Plex Mono, monospace',
        panes: { separatorColor: '#2b313f' },
      },
      localization: {
        locale: 'ru-RU',
        timeFormatter: (t: unknown) =>
          new Date(Number(t) * 1000).toISOString().slice(5, 16).replace('T', ' ') + ' UTC',
      },
      rightPriceScale: { borderColor: '#272f3b', minimumWidth: 68 },
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 3,
        borderColor: '#272f3b',
        minBarSpacing: 0.1,
      },
      grid: { horzLines: { color: '#222834' }, vertLines: { color: '#1e2531' } },
      crosshair: {
        mode: CrosshairMode.Normal,
        horzLine: { color: '#758096', labelBackgroundColor: '#414d61' },
        vertLine: { color: '#758096', labelBackgroundColor: '#414d61' },
      },
    })
    const background = chart.addSeries(HistogramSeries, {
      ...base,
      priceScaleId: 'state',
      autoscaleInfoProvider: () => ({ priceRange: { minValue: 0, maxValue: 1 } }),
    })
    background.priceScale().applyOptions({ scaleMargins: { top: 0, bottom: 0 } })
    const candles = chart.addSeries(CandlestickSeries, {
      upColor: green,
      downColor: red,
      wickUpColor: green,
      wickDownColor: red,
      borderVisible: false,
      priceLineColor: '#8991a4',
    })
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.1, bottom: 0.24 } })
    const volumes = chart.addSeries(HistogramSeries, {
      ...base,
      priceFormat: { type: 'volume' },
      priceScaleId: 'vol',
    })
    volumes.priceScale().applyOptions({ scaleMargins: { top: 0.84, bottom: 0 } })
    const markers = createSeriesMarkers(candles, [], { autoScale: false })
    const strip = overlay && !inspector
    const lines = strip
      ? ['#a599ff', '#58bfdf', '#ecb061'].map((col, i) =>
          chart.addSeries(
            LineSeries,
            {
              ...base,
              color: col,
              lineWidth: 2,
              lineStyle: i === 2 ? 2 : 0,
              priceFormat: {
                type: 'custom',
                minMove: 0.01,
                formatter: (v: number) => Math.round(v * 100) + '%',
              },
              autoscaleInfoProvider: () => ({ priceRange: { minValue: 0, maxValue: 1 } }),
            },
            1,
          ),
        )
      : []
    if (strip) {
      chart.panes()[0].setStretchFactor(3.6)
      chart.panes()[1].setStretchFactor(1)
    }
    const dots = lines.map((line) => createSeriesMarkers(line, [], { autoScale: false }))
    chart.subscribeClick((p) => {
      if (p.time != null) getPick.current?.(Number(p.time) * 1000)
    })
    chart.subscribeCrosshairMove((p) => setHover(p.time != null ? Number(p.time) * 1000 : undefined))
    return { chart, background, candles, volumes, markers, lines, dots, init: false }
  }
  useEffect(() => {
    const mounted = mount(box.current!)
    chartRef.current = mounted
    return () => {
      mounted.chart.remove()
      chartRef.current = null
    }
  }, [overlay, inspector])
  useEffect(() => {
    const m = chartRef.current
    if (!m || !rows.length) return
    const precision = Math.min(
      10,
      Math.max(
        2,
        ...rows
          .slice(-32)
          .flatMap((r) => [r.high, r.low])
          .map((n) => {
            const [fraction, exponent = '0'] = String(n).split('e')
            const digits = (fraction.split('.')[1]?.length ?? 0) - Number(exponent)
            return Math.min(digits, Math.max(2, 5 - Math.floor(Math.log10(Math.abs(n)))))
          }),
      ),
    )
    m.candles.applyOptions({ priceFormat: { type: 'price', precision, minMove: 10 ** -precision } })
    const range = m.chart.timeScale().getVisibleLogicalRange()
    const oldEnd = m.candles.data().length
    const following = !range || range.to >= oldEnd - 1
    m.candles.setData(
      rows.map((r) => ({ time: keyOf(r), open: r.open, close: r.close, high: r.high, low: r.low })),
    )
    m.volumes.setData(
      rows.map((r) => ({ time: keyOf(r), value: r.volume, color: (r.close >= r.open ? green : red) + '69' })),
    )
    const alt = new Map(compare?.map((r) => [r.ts, r.event_prob]))
    const scores = [(r: Row) => r.state_prob, (r: Row) => r.event_prob, (r: Row) => alt.get(r.ts)]
    m.lines.forEach((line, i) => {
      const { data, markers } = probabilityLine(rows, scores[i], line.options().color)
      line.setData(data)
      m.dots[i].setMarkers(markers)
    })
    if (!m.init) {
      const size = inspector ? rows.length : Math.min(rows.length, 110)
      m.chart.timeScale().setVisibleLogicalRange({ from: rows.length - size - 0.5, to: rows.length + 2 })
      m.init = true
    } else if (range && following && rows.length > oldEnd) {
      const shift = rows.length - oldEnd
      m.chart.timeScale().setVisibleLogicalRange({ from: range.from + shift, to: range.to + shift })
    }
  }, [rows, compare, overlay, inspector])
  useEffect(() => {
    const m = chartRef.current
    if (!m) return
    m.background.setData(
      rows.map((r) => ({
        time: keyOf(r),
        value: 1,
        color:
          r.ts === selected
            ? '#9c91ff40'
            : overlay && layers.state && direction(r.state)
              ? (r.state === 'UP' ? green : red) + '12'
              : 'transparent',
      })),
    )
    const glyphs: SeriesMarker<UTCTimestamp>[] = []
    if (overlay)
      for (const r of rows) {
        const glyph = (
          key: string | null,
          shape: 'circle' | 'arrow' | 'square',
          shade: string,
          text?: string,
        ) => {
          const d = direction(key)
          if (!d) return
          glyphs.push({
            time: keyOf(r),
            position: d === 1 ? 'belowBar' : 'aboveBar',
            color: shade,
            shape: shape === 'arrow' ? (d === 1 ? 'arrowUp' : 'arrowDown') : shape,
            size: shape === 'arrow' ? 0.65 : 0.5,
            text,
          })
        }
        if (layers.event) glyph(r.event, 'arrow', r.event === 'TURN_UP' ? '#65eac7' : '#ff8294')
        if (layers.actual && showActual) glyph(r.actual_event, 'circle', '#f3c172')
        if (showDecision && layers.trade)
          glyph(r.decision, 'square', r.decision === 'BUY' ? '#9aa7ff' : '#f3a5f2')
      }
    m.markers.setMarkers(glyphs)
  }, [layers, rows, selected, overlay, showActual, showDecision, inspector])
  useEffect(() => {
    const scale = chartRef.current?.chart.timeScale()
    const range = scale?.getVisibleLogicalRange()
    const i = rows.findIndex((r) => r.ts === selected)
    if (i >= 0 && range && (i < range.from || i > range.to)) {
      const radius = (range.to - range.from) / 2
      scale?.setVisibleLogicalRange({ from: i - radius, to: i + radius })
    }
  }, [selected])
  function zoom(mult: number) {
    const scale = chartRef.current?.chart.timeScale()
    if (!scale) return
    if (!mult) {
      scale.fitContent()
      return
    }
    const range = scale.getVisibleLogicalRange()
    if (range)
      scale.setVisibleLogicalRange({
        from: range.to - Math.max(8, Math.min(rows.length + 5, (range.to - range.from) * mult)),
        to: range.to,
      })
  }
  return (
    <div className="chart-area">
      <div className="ohlc">
        {current && (
          <>
            <b>{time(current.ts)}</b>
            {(
              [
                ['O', current.open],
                ['H', current.high],
                ['L', current.low],
                ['C', current.close],
                ['V', current.volume],
              ] as const
            ).map(([k, v]) => (
              <span key={k}>
                {k}{' '}
                <strong className={k === 'V' ? '' : current.close >= current.open ? 'up' : 'down'}>
                  {amount(v)}
                </strong>
              </span>
            ))}
          </>
        )}
        <div className="zoom">
          <Button title="Уменьшить" size="icon" variant="ghost" onClick={() => zoom(1.4)}>
            <Minus />
          </Button>
          <Button title="Увеличить" size="icon" variant="ghost" onClick={() => zoom(0.7)}>
            <Plus />
          </Button>
          <Button title="Весь период" size="icon" variant="ghost" onClick={() => zoom(0)}>
            <Maximize />
          </Button>
        </div>
      </div>
      <div className="chart-wrap" ref={box} />
      {overlay && !inspector && (
        <div className="legend">
          {(
            [
              ['state', 'Фон состояния'],
              ['event', 'Прогноз t'],
              ['actual', 'Разметка'],
              ['trade', 'BUY / SELL'],
            ] as const
          )
            .filter(([k]) => k !== 'trade' || showDecision)
            .map(([k, text]) => (
              <button
                key={k}
                className={layers[k] ? '' : 'off'}
                aria-pressed={layers[k]}
                onClick={() => setLayers({ ...layers, [k]: !layers[k] })}
              >
                <i className={'key ' + k} />
                {text}
              </button>
            ))}
          <span className="keyline">P(состояние)</span>
          <span className="keyline blue">P(перелом)</span>
          {compare && <span className="keyline orange">P(перелом) · сравнение</span>}
        </div>
      )}
    </div>
  )
}
