"""Keep the historical joint labels from 003 separate from the close-to-close outcome."""

from sqlalchemy import Column, String

from alembic import op

revision = '007'
down_revision = '006'


def upgrade() -> None:
    op.add_column('labels', Column('decision_5m', String(8)))
    op.execute("""
        CREATE VIEW ms_decision_quality AS
        SELECT p.symbol, p.ts, p.version,
               CASE WHEN p.run='api' THEN 'api' ELSE 'demo' END AS mode,
               p.result ->> 'decision_model_version' AS decision_version,
               COALESCE(p.result ->> 'decision', 'NONE') AS decision,
               l.decision_5m AS actual_decision
        FROM predictions p JOIN labels l USING (run, symbol, ts)
        WHERE p.version = p.snapshot_version
          AND (p.run = 'api' OR p.run = (SELECT run FROM replay WHERE id = 1))
          AND p.result ->> 'decision_model_version' IS NOT NULL
          AND p.result ->> 'decision_reason' IN ('signal', 'below_threshold', 'no_turn')
          AND l.decision_5m IS NOT NULL
    """)
    if op.get_bind().dialect.name == 'postgresql':
        op.execute("""DO $$ BEGIN IF EXISTS(SELECT FROM pg_roles WHERE rolname='ms_dashboard')
        THEN GRANT SELECT ON ms_decision_quality TO ms_dashboard; END IF; END $$""")


def downgrade() -> None:
    op.execute('DROP VIEW ms_decision_quality')
    op.drop_column('labels', 'decision_5m')
