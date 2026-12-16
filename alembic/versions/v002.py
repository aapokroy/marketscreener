"""Published supplementary outputs. The label belongs to the confirmed minute."""

from alembic import op

revision = '002'
down_revision = '001'


def upgrade() -> None:
    # PostgreSQL and SQLite both support -> and ->>. JSON null becomes SQL NULL.
    op.execute("""
        CREATE VIEW ms_secondary AS
        WITH heads AS (
            SELECT p.run, p.symbol, p.ts, p.version,
                   p.result -> 'confirmation' ->> 'version' AS confirmation_version,
                   CAST(p.result -> 'confirmation' ->> 'target_ts' AS BIGINT) AS target_ts,
                   p.result -> 'confirmation' ->> 'event' AS event,
                   CAST(p.result -> 'confirmation' ->> 'retrospective' AS BOOLEAN) AS retrospective,
                   p.result -> 'confirmation' ->> 'reason' AS confirmation_reason,
                   p.result -> 'decision_info' ->> 'version' AS decision_version,
                   p.result ->> 'decision' AS decision,
                   p.result -> 'decision_info' ->> 'reason' AS decision_reason
            FROM predictions p
            WHERE p.version = p.snapshot_version
              AND (p.run = 'api' OR p.run = (SELECT run FROM replay WHERE id = 1))
        )
        SELECT h.symbol, h.ts, h.version,
               CASE WHEN h.run = 'api' THEN 'api' ELSE 'demo' END AS mode,
               h.confirmation_version, h.target_ts, h.event, l.actual_event,
               h.retrospective, h.confirmation_reason, h.decision_version, h.decision, h.decision_reason
        FROM heads h LEFT JOIN labels l
          ON l.run = h.run AND l.symbol = h.symbol AND l.ts = h.target_ts
         AND h.target_ts = h.ts - 120000
        WHERE h.confirmation_version IS NOT NULL OR h.decision_version IS NOT NULL
    """)
    if op.get_bind().dialect.name == 'postgresql':
        op.execute("""DO $$ BEGIN IF EXISTS(SELECT FROM pg_roles WHERE rolname='ms_dashboard')
        THEN GRANT SELECT ON ms_secondary TO ms_dashboard; END IF; END $$""")


def downgrade() -> None:
    op.execute('DROP VIEW ms_secondary')
