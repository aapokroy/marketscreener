import { color, percent } from './domain'
import { ChevronDown } from 'lucide-react'
import type { ComponentProps } from 'react'

export function Pick({ title, ...props }: ComponentProps<'select'>) {
  return (
    <label title={title} className="select">
      <select aria-label={title} {...props} />
      <ChevronDown size={13} />
    </label>
  )
}
export function Tag({ value }: { value?: string | null }) {
  return value ? <span className={'tag ' + color(value)}>{value}</span> : <span className="muted">—</span>
}
export function Probabilities({ values }: { values: Record<string, number> }) {
  return (
    <div>
      {Object.entries(values).map(([k, p]) => (
        <div key={k} className="prob">
          <span>{k}</span>
          <div>
            <i className={color(k)} style={{ width: p * 100 + '%' }} />
          </div>
          <b>{percent(p)}</b>
        </div>
      ))}
    </div>
  )
}
