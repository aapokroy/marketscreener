import { ChevronDown } from 'lucide-react'
import {
  decisionReasons,
  decisionStatus,
  percent,
  predicted,
  relativeTime,
  type Row,
  type Detail,
} from './domain'
import { Probabilities, Tag } from './shared'

function Score({ score, threshold }: { score: number | null; threshold: number }) {
  return (
    <div className="kv" title={String(score ?? '—') + ' / ' + threshold}>
      <span>Оценка / порог</span>
      <span className="mono">
        {percent(score, 2)} / {percent(threshold, 2)}
      </span>
    </div>
  )
}

export function Signals({
  row: current,
  detail,
  other: comparison,
  blind = false,
}: {
  row: Row
  detail?: Detail
  other?: Row
  blind?: boolean
}) {
  const visible = (r: Row) => (blind && !r.decision_info && r.decision ? { ...r, decision: null } : r)
  const row = visible(current)
  const other = comparison && visible(comparison)
  const decision = row.decision_info
  const legacy = !blind && !decision && (detail?.decision_policy === 'same-turn-v1' || !!row.decision)
  const at = (ts: number) => relativeTime(ts, row.ts)
  const action = legacy ? row.decision : predicted(row, 'decision')
  const results = [
    { key: 'state', label: 'Состояние', value: row.state, fact: row.actual_state },
    { key: 'event', label: 'Перелом', value: row.event, fact: row.actual_event },
    {
      key: 'decision',
      label: 'Decision',
      hint: legacy
        ? 'Архив'
        : decision?.reason === 'expired_horizon'
          ? decisionStatus(row)
          : decision
            ? 'Эксперимент'
            : null,
      late: decision?.reason === 'expired_horizon',
      value: action,
      fact: decision && row.actual_decision,
    },
  ]
  return (
    <>
      <div className={'outcomes' + (blind ? ' blind' : '')}>
        <div className="outcome captions">
          <span />
          <span>Модель</span>
          {!blind && <span>Факт</span>}
        </div>
        {results.map(({ key, label, value, fact, hint, late }) => (
          <div className="outcome" key={key} data-testid={key}>
            <span>
              {label}
              {hint && <small className={late ? 'late' : ''}>{hint}</small>}
            </span>
            <span title={key === 'decision' ? decisionStatus(row, legacy) : undefined}>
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
            <span>Сравнение</span>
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
                {task === 'state' ? 'P(состояние)' : 'P(перелом)'}{' '}
                {percent(task === 'state' ? row.state_prob : row.event_prob)}
              </p>
            )}
            {other && (
              <div className="kv">
                <span>Сравнение · {percent(task === 'event' ? other.event_prob : other.state_prob)}</span>
                <Tag value={other[task]} />
              </div>
            )}
          </section>
        ))}
        <p className="muted">
          Показаны исходные вероятности. Для перелома применяем порог, для состояния учитываем четыре
          последние оценки и поправку на FLAT.
        </p>
        <section className="breakdown">
          <h3>Decision</h3>
          {decision ? (
            <>
              {decision.threshold !== null && <Score score={decision.score} threshold={decision.threshold} />}
              {decision.reason && <p className="muted">{decisionReasons[decision.reason]}</p>}
              <p className="muted">
                Перелом и сдвиг цены за пять минут минимум на 1 ATR в его сторону. NONE означает воздержание.
              </p>
              {!blind && (
                <div className="kv">
                  <span>Проверка не ранее</span>
                  <span className="mono">{at(decision.label_available_at)} UTC</span>
                </div>
              )}
              <p className="faint">{decision.version}</p>
            </>
          ) : legacy ? (
            <>
              <p className="muted">Архивный сигнал показывался при совпадении направления с переломом.</p>
              {detail?.raw_decision && !row.decision && (
                <p className="muted">
                  Оценка {detail.raw_decision} скрыта.{' '}
                  {row.event === 'NO_TURN'
                    ? 'Перелом не предсказан.'
                    : 'Знак прогноза перелома противоположный.'}
                </p>
              )}
              <p className="faint">
                {detail?.decision_policy} · {detail?.decision_version}
              </p>
            </>
          ) : (
            <p className="muted">У этой версии нет Decision.</p>
          )}
          {other && (
            <div className="kv">
              <span>Сравнение{other.decision_info ? ' · ' + percent(other.decision_info.score) : ''}</span>
              {other.decision ? (
                <Tag value={other.decision} />
              ) : (
                <span className={other.decision_info?.reason === 'expired_horizon' ? 'late' : undefined}>
                  {decisionStatus(other)}
                </span>
              )}
            </div>
          )}
        </section>
      </details>
    </>
  )
}
