from alembic import context
from stack.db import connect
from stack.schema import metadata


def run() -> None:
    engine = context.config.attributes.get('engine') or connect()
    with engine.begin() as conn:
        context.configure(connection=conn, target_metadata=metadata)
        with context.begin_transaction():
            context.run_migrations()


run()
