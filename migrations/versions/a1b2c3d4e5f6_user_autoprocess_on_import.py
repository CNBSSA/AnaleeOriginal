"""Per-user autoprocess_on_import (Work #11287).

Revision ID: a1b2c3d4e5f6
Revises: d5e1f7a9c2b4
Create Date: 2026-12-07
"""
import sqlalchemy as sa
from alembic import op

revision = 'a1b2c3d4e5f6'
down_revision = 'd5e1f7a9c2b4'
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    insp = sa.inspect(bind)
    if 'user' not in insp.get_table_names():
        return
    cols = {c['name'] for c in insp.get_columns('user')}
    if 'autoprocess_on_import' in cols:
        return
    with op.batch_alter_table('user', schema=None) as batch_op:
        batch_op.add_column(sa.Column('autoprocess_on_import', sa.Boolean(), nullable=True))


def downgrade():
    bind = op.get_bind()
    insp = sa.inspect(bind)
    if 'user' not in insp.get_table_names():
        return
    cols = {c['name'] for c in insp.get_columns('user')}
    if 'autoprocess_on_import' not in cols:
        return
    with op.batch_alter_table('user', schema=None) as batch_op:
        batch_op.drop_column('autoprocess_on_import')