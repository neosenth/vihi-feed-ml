"""add feed ml consumer dead letters

Revision ID: 20260525_0002
Revises: 20260408_0001
Create Date: 2026-05-25 00:00:00.000000

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "20260525_0002"
down_revision: Union[str, Sequence[str], None] = "20260408_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_consumer_dead_letters (
            id UUID PRIMARY KEY,
            subject VARCHAR(255) NOT NULL,
            payload_hash VARCHAR(128) NOT NULL,
            payload BYTEA NOT NULL,
            error_class VARCHAR(128) NOT NULL,
            error_message TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            status VARCHAR(16) NOT NULL DEFAULT 'pending',
            replay_count INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            last_replayed_at TIMESTAMPTZ,
            resolved_at TIMESTAMPTZ
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_consumer_dead_letters_status_created
            ON ml_consumer_dead_letters(status, created_at ASC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_consumer_dead_letters_subject_created
            ON ml_consumer_dead_letters(subject, created_at ASC)
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_ml_consumer_dead_letters_payload_hash
            ON ml_consumer_dead_letters(payload_hash)
        """
    )


def downgrade() -> None:
    """Downgrade schema."""

    op.execute("DROP INDEX IF EXISTS idx_ml_consumer_dead_letters_payload_hash")
    op.execute("DROP INDEX IF EXISTS idx_ml_consumer_dead_letters_subject_created")
    op.execute("DROP INDEX IF EXISTS idx_ml_consumer_dead_letters_status_created")
    op.execute("DROP TABLE IF EXISTS ml_consumer_dead_letters")
