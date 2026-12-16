"""Separate predictions from subsequent observations and immutable input snapshots."""

from alembic import op
from stack.schema_v1 import metadata

revision = '001'
down_revision = None


def upgrade() -> None:
    bind = op.get_bind()
    metadata.create_all(bind)
    op.execute("""CREATE VIEW ms_quality AS SELECT p.symbol,p.ts,p.version,p.event,p.state,p.event_prob,p.state_prob,
        l.actual_event,l.actual_state,d.decision,CASE WHEN p.run='api' THEN 'api' ELSE 'demo' END AS mode
        FROM predictions p LEFT JOIN labels l USING(run,symbol,ts)
        LEFT JOIN decisions d USING(run,symbol,ts)
        WHERE p.run='api' OR p.run=(SELECT run FROM replay WHERE id=1)""")
    op.execute("""CREATE VIEW ms_observations AS SELECT symbol,ts,received_at,status,reason,
        CASE WHEN run='api' THEN 'api' ELSE 'demo' END AS mode FROM inference_requests
        WHERE run='api' OR run=(SELECT run FROM replay WHERE id=1)""")
    if bind.dialect.name == 'postgresql':
        op.execute("""DO $$ BEGIN IF EXISTS(SELECT FROM pg_roles WHERE rolname='ms_dashboard')
        THEN GRANT SELECT ON ms_quality,ms_observations TO ms_dashboard; END IF; END $$""")


def downgrade() -> None:
    op.execute('DROP VIEW ms_quality')
    op.execute('DROP VIEW ms_observations')
    metadata.drop_all(op.get_bind())
