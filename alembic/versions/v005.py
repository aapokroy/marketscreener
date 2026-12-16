"""Project only current-minute decisions, preserving all historical prediction JSON."""

from alembic import op

revision = '005'
down_revision = '004'


def upgrade() -> None:
    op.execute('DROP VIEW ms_decision_quality')
    op.execute('DROP VIEW ms_secondary')
    op.execute("""
        CREATE VIEW ms_secondary AS
        SELECT p.symbol, p.ts, p.version,
               CASE WHEN p.run = 'api' THEN 'api' ELSE 'demo' END AS mode,
               p.result -> 'decision_info' ->> 'version' AS decision_version,
               p.result ->> 'decision' AS decision,
               p.result -> 'decision_info' ->> 'reason' AS decision_reason
        FROM predictions p
        WHERE p.version = p.snapshot_version
          AND (p.run = 'api' OR p.run = (SELECT run FROM replay WHERE id = 1))
          AND p.result -> 'decision_info' ->> 'version' IS NOT NULL
    """)
    if op.get_bind().dialect.name == 'postgresql':
        op.execute("""DO $$ BEGIN IF EXISTS(SELECT FROM pg_roles WHERE rolname='ms_dashboard')
        THEN GRANT SELECT ON ms_secondary TO ms_dashboard; END IF; END $$""")
    op.get_context().script.get_revision('004').module.upgrade()


def downgrade() -> None:
    op.execute('DROP VIEW ms_decision_quality')
    op.execute('DROP VIEW ms_secondary')
    for rev in ('002', '004'):
        op.get_context().script.get_revision(rev).module.upgrade()
