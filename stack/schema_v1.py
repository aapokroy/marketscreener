"""Initial, immutable schema shared by Alembic and the application."""

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
)

metadata = MetaData()


def key() -> list[Column]:
    return [
        Column('run', String(40), primary_key=True),
        Column('symbol', String(100), primary_key=True),
        Column('ts', BigInteger, primary_key=True),
    ]


def model_key() -> list[Column]:
    return [*key(), Column('version', String(100), primary_key=True)]


def payload(name: str) -> Column:
    return Column(name, JSON, nullable=False)


def counter() -> Column:
    return Column('id', Integer, primary_key=True)


replay = Table(
    'replay',
    metadata,
    counter(),
    Column('run', String(40), nullable=False),
    Column('fingerprint', String(64), nullable=False),
    Column('position', Integer, nullable=False),
    Column('playing', Boolean, nullable=False),
    Column('speed', Float, nullable=False),
    Column('updated', BigInteger, nullable=False),
)
models = Table(
    'model_versions', metadata, Column('version', String(100), primary_key=True), payload('info')
)
observations = Table(
    'inference_requests',
    metadata,
    counter(),
    Column('run', String(40)),
    Column('symbol', String(100)),
    Column('ts', BigInteger),
    Column('received_at', BigInteger),
    Column('generated_at', BigInteger),
    Column('status', String(16)),
    Column('reason', String(80)),
    Column('digest', String(64)),
)
Index('ix_request_time', observations.c.run, observations.c.received_at)
snapshots = Table(
    'snapshots',
    metadata,
    *model_key(),
    Column('generated_at', BigInteger),
    Column('received_at', BigInteger),
    payload('matrix'),
    Column('digest', String(64)),
)
bars = Table(
    'candles',
    metadata,
    *key(),
    payload('values6'),
    Column('generated_at', BigInteger),
    Column('received_at', BigInteger),
    Column('revised', Boolean, nullable=False),
)
revisions = Table(
    'candle_revisions',
    metadata,
    counter(),
    Column('run', String(40)),
    Column('symbol', String(100)),
    Column('ts', BigInteger),
    Column('received_at', BigInteger),
    payload('before'),
    payload('after'),
)
predictions = Table(
    'predictions',
    metadata,
    *model_key(),
    Column('snapshot_version', String(100), nullable=False),
    Column('event', String(16)),
    Column('state', String(16)),
    Column('event_prob', Float),
    Column('state_prob', Float),
    Column('created_at', BigInteger),
    Column('processing_id', String(64), unique=True),
    payload('result'),
)
deliveries = Table(
    'delivery_attempts',
    metadata,
    counter(),
    Column('processing_id', String(64), unique=True),
    Column('created_at', BigInteger),
    Column('status', String(16)),
)
decisions = Table(
    'decisions', metadata, *key(), Column('decision', String(8)), Column('version', String(80))
)
labels = Table(
    'labels',
    metadata,
    *key(),
    Column('actual_event', String(16)),
    Column('actual_state', String(16)),
    Column('available_at', BigInteger),
    Column('version', String(16)),
)
reviews = Table(
    'reviews',
    metadata,
    *model_key(),
    Column('review', String(16)),
    Column('comment', Text),
    Column('updated_at', BigInteger),
)
dirty = Table(
    'label_jobs',
    metadata,
    Column('run', String(40), primary_key=True),
    Column('symbol', String(100), primary_key=True),
    Column('lo', BigInteger, nullable=False),
    Column('hi', BigInteger, nullable=False),
)
