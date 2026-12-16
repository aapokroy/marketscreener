"""Local DS-envelope adapter for independent closed-window predictions. No network access."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostError

from aligned_features import oriented
from continuous_data import DEST, VERSION, past_moments
from features import inside_window, lag, rolling
from fit_continuous import design
from labels_v1 import HISTORY, MINUTE_MS
from signals64 import extra
from stability_continuous import decide
from window64 import COLUMNS, validate

CONTRACT = 'model-window-64x6-v1'
AGE_LIMIT = 15 * MINUTE_MS
DEFAULT_MAX_DELAY_MS = 5 * MINUTE_MS
Payload = dict[str, Any]


def timestamp(value: object) -> int:
    if type(value) is not int or not 0 <= value <= 253402300799999:
        raise ValueError('invalid_timestamp')
    return value


def generated_ms(value: object) -> int:
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
            if dt.tzinfo is not None:
                elapsed = dt - datetime(1970, 1, 1, tzinfo=UTC)
                return timestamp(elapsed // timedelta(milliseconds=1))
        except (ValueError, OverflowError, OSError):
            pass
        raise ValueError('invalid_generated_at')
    return timestamp(value)


def envelope_time(request: Payload, now_ms: int) -> int:
    if (
        not isinstance(request, dict)
        or request.get('contractVersion') != CONTRACT
        or request.get('timeframe') != '1m'
        or type(request.get('lookbackSteps')) is not int
        or request['lookbackSteps'] != HISTORY
        or request.get('featureColumns') != COLUMNS
        or not isinstance(request.get('items'), list)
    ):
        raise ValueError('invalid_envelope')
    try:
        generated = generated_ms(request.get('generatedAt'))
        if generated > timestamp(now_ms):
            raise ValueError('invalid_time_order')
        return generated
    except ValueError as error:
        raise ValueError('invalid_time') from error


def read_item(
    item: Payload,
    generated: int,
    now: int,
    *,
    max_delay_ms: int = DEFAULT_MAX_DELAY_MS,
) -> pd.DataFrame:
    if item.get('state') != 'READY' or 'reason' not in item or item['reason'] is not None:
        raise ValueError('not_ready')
    symbol = item.get('symbol')
    if not isinstance(symbol, str) or not symbol.strip() or not symbol.isprintable():
        raise ValueError('invalid_symbol')
    if any(
        type(item.get(k)) is not int or item[k] != HISTORY for k in ('pointsCollected', 'expectedPoints')
    ):
        raise ValueError('invalid_point_count')
    start = timestamp(item.get('windowStartTimestamp'))
    end = timestamp(item.get('windowEndTimestamp'))
    if start % MINUTE_MS or end - start != (HISTORY - 1) * MINUTE_MS:
        raise ValueError('gap_or_invalid_bounds')
    if type(max_delay_ms) is not int or max_delay_ms < 0:
        raise ValueError('invalid_delay_limit')
    if generated > now:
        raise ValueError('invalid_time_order')
    # READY can be generated during the final minute. Network delay cannot close
    # an already captured snapshot, even if the bar closed before receipt.
    closed = end + MINUTE_MS
    if generated < closed or now < closed:
        raise ValueError('open_bar')
    if now - end > AGE_LIMIT:
        raise ValueError('stale_data')
    if now - closed > max_delay_ms:
        raise ValueError('model_delay_exceeded')
    data = item.get('features')
    if (
        not isinstance(data, list)
        or len(data) != HISTORY
        or any(
            not isinstance(row, list)
            or len(row) != len(COLUMNS)
            or any(type(v) not in (int, float) for v in row)
            for row in data
        )
    ):
        raise ValueError('invalid_matrix')
    bars = pd.DataFrame(data, columns=COLUMNS, dtype='float64')
    # The production v1 READY contract guarantees continuity; gaps cannot be inferred from prices.
    bars.insert(0, 'timestamp', start + np.arange(HISTORY) * MINUTE_MS)
    bars.insert(0, 'symbol', symbol)
    validate(bars, 'READY', '1m', end)
    return bars


def one_anchor(bars: pd.DataFrame, delay: int) -> pd.DataFrame:
    """Event at index 63-delay. Only confirmation features may see later observed closes."""
    i = HISTORY - 1 - delay
    window = bars.reset_index(drop=True)
    base = inside_window(window).iloc[[i - 60]]
    more = extra(window, use_rd=False).iloc[[i]]
    row = pd.concat([base, more, past_moments(window).iloc[[i]]], axis=1)
    c = window.close.to_numpy(float)
    prev = lag(c, 1)
    tr = np.maximum(window.high.to_numpy(), prev) - np.minimum(window.low.to_numpy(), prev)
    row['scale'] = rolling(lag(tr, 1), 30)[i].mean()
    row['close'] = c[i]
    for j in range(1, delay + 1):
        row[f'next_{j}'] = c[i + j]
    return row


class DSModel:
    def __init__(
        self,
        task: str,
        *,
        delay: int = 0,
        fold: str = 'late',
        stabilize: bool = True,
        aligned: bool = False,
    ) -> None:
        if (
            task not in ('turn', 'direction')
            or type(delay) is not int
            or delay not in range(4)
            or (task == 'direction' and delay)
            or (aligned and (task != 'turn' or delay))
            or fold not in ('early', 'late', 'w1', 'w3')
        ):
            raise ValueError('unsupported_model')
        self.task, self.delay = task, delay
        policy = json.loads((DEST / f'{fold}_policy.json').read_text())
        self.name = policy['chosen'] if task == 'direction' else f'turn_{delay}'
        self.policy = policy[self.name]
        self.margin = 0.0
        if task == 'direction' and stabilize:
            selected = json.loads((DEST / f'{fold}_stability.json').read_text())
            if selected['name'] != self.name or selected['weight'] != self.policy['weight']:
                raise ValueError('incompatible_filter')
            self.margin = selected['margin']
        path = DEST / f'{fold}_{self.name}.cbm'
        version = VERSION
        if aligned:
            self.name = 'turn_aligned'
            path = DEST.parent / 'delivery' / f'{fold}_candidate.cbm'
            version = '1.3.0'
        meta = json.loads(path.with_suffix('.json').read_text())
        if aligned:
            self.policy = meta['policy']
        digest = sha256(path.read_bytes()).hexdigest()
        if (
            meta['sha256'] != digest
            or meta['version'] != version
            or meta['name'] != self.name
            or meta['fold'] != fold
        ):
            raise ValueError('model_version_mismatch')
        self.model = CatBoostClassifier().load_model(str(path))
        classes = [-1, 0, 1] if task == 'direction' else [0, 1]
        if self.model.feature_names_ != meta['columns'] or self.model.classes_.tolist() != classes:
            raise ValueError('model_schema_mismatch')
        key = digest + json.dumps([self.policy, self.margin], sort_keys=True)
        self.version = f'{version}/{fold}/{self.name}/' + sha256(key.encode()).hexdigest()[:16]

    def predict(self, bars: pd.DataFrame) -> Payload:
        end = int(bars.timestamp.iloc[-1])
        validate(bars, 'READY', '1m', end)
        if self.task == 'direction':
            n = 4 if self.margin else 1
            window = bars.reset_index(drop=True)
            x = pd.concat([inside_window(window), past_moments(window).tail(4)], axis=1).tail(n)
            x = x[self.model.feature_names_]
        else:
            row = one_anchor(bars, self.delay)
            if row.scale.iloc[0] <= 0:
                raise ValueError('zero_atr')
            if self.name == 'turn_aligned':
                side = row.side.to_numpy(dtype='int8')
                x = oriented(row.assign(ts=end))
            else:
                x, side = design(row, self.name)
        if list(x) != self.model.feature_names_ or not np.isfinite(x.to_numpy()).all():
            raise ValueError('invalid_design')
        if self.task == 'direction':
            p = self.model.predict_proba(x, thread_count=1)
            pred = int(
                decide(p[None, :, :], self.policy['weight'], self.margin)[0]
                if self.margin
                else np.argmax(p[-1] * np.array([1.0, self.policy['weight'], 1.0])) - 1
            )
            probs = p[-1].tolist()
        else:
            sign = int(side[0])
            prob = float(self.model.predict_proba(x, thread_count=1)[0, 1]) if sign else 0.0
            pred = sign if prob >= self.policy['cut'] else 0
            probs = [prob if sign < 0 else 0.0, 1 - prob, prob if sign > 0 else 0.0]
        if not np.isfinite(probs).all():
            raise ValueError('invalid_probabilities')
        sym = bars.symbol.iloc[0]
        key = sha256(json.dumps([sym, '1m', end, self.version]).encode()).hexdigest()
        return dict(
            status='OK',
            symbol=sym,
            timeframe='1m',
            task=self.task,
            windowEndTimestamp=end,
            eventTimestamp=int(bars.timestamp.iloc[-1 - self.delay]),
            delayMinutes=self.delay,
            modelVersion=self.version,
            contractVersion=CONTRACT,
            processingId=key,
            classes=[-1, 0, 1],
            probabilities=probs,
            prediction=pred,
        )

    def score_envelope(
        self,
        request: Payload,
        *,
        now_ms: int,
        max_delay_ms: int = DEFAULT_MAX_DELAY_MS,
    ) -> list[Payload]:
        """No dispatch. Invalid envelopes fail closed; invalid items do not hide valid peers."""
        failure = dict(status='NO_SIGNAL', task=self.task)
        try:
            generated = envelope_time(request, now_ms)
        except ValueError as error:
            return [dict(failure, reason=str(error))]
        result = []
        seen: set[str] = set()
        for item in request['items']:
            if not isinstance(item, dict):
                result.append(dict(failure, reason='invalid_item'))
                continue
            if item.get('state') == 'WARMUP':
                result.append(
                    dict(
                        failure,
                        symbol=item.get('symbol'),
                        reason=item.get('reason') or 'warmup',
                    )
                )
                continue
            try:
                bars = read_item(item, generated, now_ms, max_delay_ms=max_delay_ms)
                prediction = self.predict(bars)
                if prediction['processingId'] in seen:
                    result.append(dict(failure, symbol=item['symbol'], reason='duplicate'))
                    continue
                seen.add(prediction['processingId'])
                result.append(dict(prediction, createdAt=now_ms))
            except CatBoostError:
                result.append(dict(failure, symbol=item.get('symbol'), reason='model_error'))
            except (ValueError, TypeError, OverflowError) as error:
                result.append(dict(failure, symbol=item.get('symbol'), reason=str(error)))
        return result


if __name__ == '__main__':
    import argparse
    import sys
    import time

    parser = argparse.ArgumentParser(description='Local dry run from a DS JSON envelope on stdin')
    parser.add_argument('task', choices=['direction', 'turn'])
    parser.add_argument('--delay', type=int, choices=range(4), default=0)
    parser.add_argument('--max-delay-ms', type=int, default=DEFAULT_MAX_DELAY_MS)
    parser.add_argument(
        '--as-of-ms',
        type=int,
        help='Replay clock in UTC milliseconds for archived fixtures',
    )
    args = parser.parse_args()
    try:
        model = DSModel(args.task, delay=args.delay)
        request = json.load(sys.stdin)
        now_ms = time.time_ns() // 1_000_000 if args.as_of_ms is None else args.as_of_ms
        responses = model.score_envelope(request, now_ms=now_ms, max_delay_ms=args.max_delay_ms)
    except (OSError, ValueError, KeyError, CatBoostError) as error:
        print(json.dumps([dict(status='NO_SIGNAL', reason=str(error))]))
        sys.exit(1)
    print(json.dumps(responses, ensure_ascii=False, allow_nan=False))
