"""Mature decision labels at the last input minute, separate from confirmation at t-2."""

from alembic import op

revision = '004'
down_revision = '003'


def upgrade() -> None:
    op.execute("""
        CREATE VIEW ms_decision_quality AS
        SELECT h.symbol, h.ts, h.mode, h.version, h.decision_version,
               CASE WHEN h.decision_reason IS NULL AND h.decision IN ('BUY','SELL')
                    THEN h.decision ELSE 'NONE' END AS decision,
               l.actual_decision
        FROM ms_secondary h JOIN labels l
          ON l.symbol = h.symbol AND l.ts = h.ts
         AND l.run = CASE WHEN h.mode = 'api' THEN 'api' ELSE (SELECT run FROM replay WHERE id = 1) END
        WHERE h.decision_version IS NOT NULL
          AND (h.decision_reason IS NULL OR h.decision_reason IN ('no_turn','below_cut'))
          AND l.actual_decision IN ('BUY','SELL','NONE')
    """)
    if op.get_bind().dialect.name == 'postgresql':
        op.execute("""DO $$ BEGIN IF EXISTS(SELECT FROM pg_roles WHERE rolname='ms_dashboard')
        THEN GRANT SELECT ON ms_decision_quality TO ms_dashboard; END IF; END $$""")


def downgrade() -> None:
    op.execute('DROP VIEW ms_decision_quality')
