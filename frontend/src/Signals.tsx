import { ChevronDown } from 'lucide-react'
import {
  balanceCut, fiveCut, percent, predicted,
  type Row,
  type Detail,
} from './domain'
import { Probabilities, Tag } from './shared'

const decisionExplanation = {
  signal: 'Вероятность движения в сторону перелома достигла порога.',
  below_threshold: 'Вероятность движения в сторону перелома ниже порога.',
  no_turn: 'Модель не предсказала перелом, поэтому сигнала нет.',
  zero_atr: 'При нулевом ATR решение недоступно.',
  expired: 'Срок действия прогноза истёк.',
  not_applicable: 'Для «Баланса» решение недоступно.',
}

export function Signals({
  row,
  version,
  detail,
  other,
  blind = false,
}: {
  version: string
  row: Row
  detail?: Detail
  other?: Row
  blind?: boolean
}) {
  const original = version.startsWith('local-balance')
  const mainName = original ? 'Баланс' : '5 FP/час'
  const otherName = original ? '5 FP/час' : 'Баланс'
  const decision = predicted(row, 'decision')
  const results = [
    { key: 'state', label: 'Состояние', value: row.state, fact: row.actual_state },
    { key: 'event', label: 'Перелом', value: row.event, fact: row.actual_event },
    ...(original ? [] : [{ key: 'decision', label: 'Решение', value: decision, fact: row.actual_decision }]),
  ]
  return (
    <>
      <div className={'outcomes' + (blind ? ' blind' : '')}>
        <div className="outcome captions">
          <span />
          <span>{mainName}</span>
          {!blind && <span>Факт</span>}
        </div>
        {results.map(({ key, label, value, fact }) => (
          <div className="outcome" key={key} data-testid={key}>
            <span>
              {label}
              {key === 'decision' && <small>на 5 мин</small>}
            </span>
            <span>
              <Tag value={value} />
            </span>
            {!blind && (
              <span data-testid={key + '-fact'} title={fact ? undefined : 'Нет разметки'}>
                <Tag value={fact} />
              </span>
            )}
          </div>
        ))}
        {other && (
          <div className="kv compare-outputs">
            <span>{otherName}</span>
            <Tag value={other.state} />
            <Tag value={other.event} />
          </div>
        )}
      </div>
      <details className="forecast-info disclosure">
        <summary>
          <ChevronDown size={14} />
          Оценки и пороги
        </summary>
        {(['state', 'event'] as const).map((task) => (
          <section className="breakdown" key={task}>
            <div className="heading">
              <span>{task === 'state' ? 'Состояние' : 'Перелом'}</span>
              <Tag value={row[task]} />
            </div>
            {task === 'event' && !row.event && row.state ? (
              <p className="muted">Перелом недоступен при нулевом ATR.</p>
            ) : detail ? (
              <Probabilities
                values={task === 'event' ? (detail.event_probabilities ?? {}) : detail.state_probabilities}
              />
            ) : (
              <p className="muted">
                {task === 'state' ? 'P(состояние)' : 'Общая оценка 3C'}{' '}
                {percent(task === 'state' ? row.state_prob : row.event_prob)}
              </p>
            )}
            {task === 'event' && row.turn_score != null && (
              <p className="muted">Балл {row.turn_score.toFixed(6)} · порог {(original ? balanceCut : fiveCut).toFixed(6)}</p>
            )}
            {other && (
              <div className="kv">
                <span>{otherName} · {task === 'event' ? (other.turn_score?.toFixed(6) ?? '—') : percent(other.state_prob)}</span>
                <Tag value={other[task]} />
              </div>
            )}
            <p className="muted">
              {task === 'state'
                ? 'Учитываем четыре последние оценки и поправку на FLAT.'
                : 'Вероятности даёт общая вспомогательная модель. На графике балл разделён на порог. Сигнал появляется от единицы.'}
            </p>
          </section>
        ))}
        {!original && (
          <section className="breakdown">
            <div className="heading" title={row.decision_model_version ?? undefined}>
              <span>Решение · 5 мин</span>
              <Tag value={decision} />
            </div>
            {row.decision_probability != null && (
              <p>
                Вероятность {percent(row.decision_probability, 4)} · порог {percent(row.decision_threshold, 4)}
              </p>
            )}
            <p className="muted">
              {row.decision_reason ? decisionExplanation[row.decision_reason] : 'Нет прогноза.'}
            </p>
            <p className="muted">
              Сравниваем закрытия сейчас и через 5 минут. Рост от 1 ATR(30) даёт BUY,
              снижение от 1 ATR(30) — SELL, иначе NONE.
            </p>
          </section>
        )}
      </details>
    </>
  )
}
