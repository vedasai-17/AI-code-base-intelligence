"""Add code_nodes table for the vectorless tree index

Revision ID: c4e8a1f20b7d
Revises: a35f777f93f0
Create Date: 2026-12-12 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c4e8a1f20b7d'
down_revision: Union[str, Sequence[str], None] = 'a35f777f93f0'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'code_nodes',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('repository_id', sa.Integer(), nullable=False),
        sa.Column('parent_id', sa.Integer(), nullable=True),
        sa.Column('code_file_id', sa.Integer(), nullable=True),
        sa.Column('node_type', sa.String(length=50), nullable=False),
        sa.Column('name', sa.String(length=500), nullable=False),
        sa.Column('path', sa.String(length=1000), nullable=False),
        sa.Column('start_line', sa.Integer(), nullable=True),
        sa.Column('end_line', sa.Integer(), nullable=True),
        sa.Column('depth', sa.Integer(), nullable=False),
        sa.Column('summary', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['repository_id'], ['repositories.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['parent_id'], ['code_nodes.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['code_file_id'], ['code_files.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_code_nodes_repository_id'), 'code_nodes', ['repository_id'], unique=False)
    op.create_index(op.f('ix_code_nodes_parent_id'), 'code_nodes', ['parent_id'], unique=False)
    op.create_index(op.f('ix_code_nodes_node_type'), 'code_nodes', ['node_type'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_code_nodes_node_type'), table_name='code_nodes')
    op.drop_index(op.f('ix_code_nodes_parent_id'), table_name='code_nodes')
    op.drop_index(op.f('ix_code_nodes_repository_id'), table_name='code_nodes')
    op.drop_table('code_nodes')
