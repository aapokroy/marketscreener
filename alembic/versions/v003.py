"""Store the mature joint label. Pre-upgrade predictions have no joint evaluation."""

from sqlalchemy import Column, String

from alembic import op

revision = '003'
down_revision = '002'


def upgrade() -> None:
    op.add_column('labels', Column('actual_decision', String(8)))


def downgrade() -> None:
    op.drop_column('labels', 'actual_decision')
