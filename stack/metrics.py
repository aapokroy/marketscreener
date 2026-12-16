import logging
from collections import Counter as Counts
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import structlog
from prometheus_client import Counter, Histogram

_pending: ContextVar[Counts[Counter] | None] = ContextVar('pending_metrics', default=None)


@contextmanager
def publish_on_commit() -> Iterator[None]:
    """Keep accepted-window counters aligned with successful database transactions."""
    counts: Counts[Counter] = Counts()
    token = _pending.set(counts)
    try:
        yield
    finally:
        _pending.reset(token)
    for metric, n in counts.items():
        metric.inc(n)


def increment(metric: Counter, n: int = 1) -> None:
    pending = _pending.get()
    if pending is None:
        metric.inc(n)
    else:
        pending[metric] += n


def configure() -> None:
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt='iso', utc=True),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )


log = structlog.get_logger()
requests = Counter('ms_http_requests', 'HTTP requests', ['route', 'method', 'status'])
duration = Histogram('ms_http_duration_seconds', 'HTTP latency', ['route'])
size = Histogram('ms_batch_size', 'Windows per request', buckets=[1, 8, 32, 64, 128, 250, 512, 1024])
inference = Histogram('ms_inference_seconds', 'Classifier batch')
db_time = Histogram('ms_db_seconds', 'Persistence time')
age = Histogram(
    'ms_window_age_seconds',
    'Age from nominal close',
    buckets=[-1, 0, 1, 5, 15, 30, 60, 120, 240, 300, 600, 840, 900],
)
windows = Counter('ms_windows', 'Validation and acceptance', ['status', 'reason'])
predictions = Counter('ms_predictions', 'Published outputs of the primary model', ['task', 'label'])
secondary_skips = Counter('ms_secondary_skips', 'Suppressed decisions', ['task', 'reason'])
zero = Counter('ms_zero_volume', 'Windows ending with zero volume')
revisions = Counter('ms_revisions', 'Revised candle observations', ['field'])
delivery = Counter('ms_delivery', 'Local receiver', ['status'])
collector = Histogram('ms_collector_seconds', 'Tick time')
upstream = Histogram('ms_upstream_seconds', 'Time to poll the configured source')
mature = Counter('ms_matured', 'Label materializations, including recalculations')


def register_skip_reasons(*reasons: str) -> None:
    """Expose zeroes before the first API scrape, without loading ML dependencies in the collector."""
    for reason in sorted(set(reasons)):
        windows.labels('SKIP', reason)


# Register common series before Prometheus starts calculating deltas.
for _field in ('RD', 'OHLCV'):
    revisions.labels(_field)
windows.labels('OK', 'none')
windows.labels('ERROR', 'invalid_matrix')
delivery.labels('mock_accepted')
for _task, _classes in (
    ('event', ('TURN_UP', 'TURN_DOWN', 'NO_TURN')),
    ('state', ('SELL_HOLD', 'NEUTRAL', 'BUY_HOLD')),
    ('decision', ('BUY', 'SELL', 'NONE')),
):
    for _label in _classes:
        predictions.labels(_task, _label)
for _task, _reasons in (
    ('event', ('zero_atr',)),
    ('decision', ('no_turn', 'below_cut', 'expired_horizon', 'zero_atr', 'no_threshold')),
):
    for _reason in _reasons:
        secondary_skips.labels(_task, _reason)
requests.labels('/predict', 'POST', '200')
duration.labels('/predict')
