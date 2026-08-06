"""Initial catalog and recommendation schema.

Revision ID: 0001
"""
from backend.app.db import engine
from backend.app.models import Base

revision = "0001"
down_revision = None


def upgrade() -> None:
    Base.metadata.create_all(engine)


def downgrade() -> None:
    Base.metadata.drop_all(engine)
