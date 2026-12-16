from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from alembic.config import Config
from sqlalchemy import Connection, Engine, create_engine, text

from alembic import command
from prepare import ROOT
from stack.metrics import publish_on_commit

Record = dict[str, Any]


def connect(url: str | None = None) -> Engine:
    uri = url or os.getenv('MS_DATABASE_URL', 'sqlite:///marketscreener.sqlite')
    if uri.startswith('sqlite'):
        return create_engine(uri, connect_args={'check_same_thread': False, 'timeout': 30})
    return create_engine(
        uri, pool_pre_ping=True, pool_size=5, max_overflow=5, connect_args={'connect_timeout': 5}
    )


def migrate(db: Engine) -> None:
    config = Config(str(ROOT / 'alembic.ini'))
    config.attributes['engine'] = db
    command.upgrade(config, 'head')


@contextmanager
def write(db: Engine) -> Iterator[Connection]:
    # One writer per project DB. No model or request history is read for feature generation.
    with publish_on_commit(), db.begin() as conn:
        if conn.dialect.name == 'postgresql':
            conn.execute(text('SELECT pg_advisory_xact_lock(7626679241)'))
        else:
            conn.exec_driver_sql('BEGIN IMMEDIATE')
        yield conn
