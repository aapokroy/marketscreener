"""Only expose state and event. Retain old data for rollback and historical audit."""

from alembic import op

revision = '006'
down_revision = '005'


def upgrade() -> None:
    op.execute('DROP VIEW ms_decision_quality')
    op.execute('DROP VIEW ms_secondary')
    op.execute('DROP VIEW ms_quality')
    op.execute("""CREATE VIEW ms_quality AS
        SELECT p.symbol,p.ts,p.version,p.event,p.state,p.event_prob,p.state_prob,
               l.actual_event,l.actual_state,CASE WHEN p.run='api' THEN 'api' ELSE 'demo' END AS mode
        FROM predictions p LEFT JOIN labels l USING(run,symbol,ts)
        WHERE p.run='api' OR p.run=(SELECT run FROM replay WHERE id=1)""")
    if op.get_bind().dialect.name == 'postgresql':
        op.execute("""DO $$ BEGIN IF EXISTS(SELECT FROM pg_roles WHERE rolname='ms_dashboard')
        THEN GRANT SELECT ON ms_quality TO ms_dashboard; END IF; END $$""")


def downgrade() -> None:
    op.execute('DROP VIEW ms_quality')
    op.execute("""CREATE VIEW ms_quality AS SELECT p.symbol,p.ts,p.version,p.event,p.state,p.event_prob,p.state_prob,
        l.actual_event,l.actual_state,d.decision,CASE WHEN p.run='api' THEN 'api' ELSE 'demo' END AS mode
        FROM predictions p LEFT JOIN labels l USING(run,symbol,ts)
        LEFT JOIN decisions d USING(run,symbol,ts)
        WHERE p.run='api' OR p.run=(SELECT run FROM replay WHERE id=1)""")
    if op.get_bind().dialect.name == 'postgresql':
        op.execute("""DO $$ BEGIN IF EXISTS(SELECT FROM pg_roles WHERE rolname='ms_dashboard')
        THEN GRANT SELECT ON ms_quality TO ms_dashboard; END IF; END $$""")
    for rev in ('002', '004', '005'):
        op.get_context().script.get_revision(rev).module.upgrade()
