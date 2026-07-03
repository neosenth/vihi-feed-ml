"""drop dead gig-era quote/hire columns from feed ml feature store

The gig marketplace was retired, so quote/hire events can never arrive and
these counters are permanently zero. Dev data is disposable; this migration is
destructive (no data preservation).

Revision ID: 20260703_0004
Revises: 20260624_0003
Create Date: 2026-07-03 00:00:00.000000

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "20260703_0004"
down_revision: Union[str, Sequence[str], None] = "20260624_0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Drop all quote/hire columns."""

    # ml_item_features quote/hire columns.
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS total_quote_count")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS total_hire_count")

    # ml_user_profiles quote/hire columns.
    op.execute("ALTER TABLE ml_user_profiles DROP COLUMN IF EXISTS total_quotes")
    op.execute("ALTER TABLE ml_user_profiles DROP COLUMN IF EXISTS total_hires")

    # ml_candidate_stats quote/hire columns.
    op.execute("ALTER TABLE ml_candidate_stats DROP COLUMN IF EXISTS quote_count")
    op.execute("ALTER TABLE ml_candidate_stats DROP COLUMN IF EXISTS hire_count")


def downgrade() -> None:
    """Recreate the quote/hire columns with zero defaults (best-effort)."""

    # ml_candidate_stats quote/hire columns.
    op.execute("ALTER TABLE ml_candidate_stats ADD COLUMN IF NOT EXISTS hire_count INTEGER NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE ml_candidate_stats ADD COLUMN IF NOT EXISTS quote_count INTEGER NOT NULL DEFAULT 0")

    # ml_user_profiles quote/hire columns.
    op.execute("ALTER TABLE ml_user_profiles ADD COLUMN IF NOT EXISTS total_hires INTEGER NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE ml_user_profiles ADD COLUMN IF NOT EXISTS total_quotes INTEGER NOT NULL DEFAULT 0")

    # ml_item_features quote/hire columns.
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS total_hire_count INTEGER NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS total_quote_count INTEGER NOT NULL DEFAULT 0")
