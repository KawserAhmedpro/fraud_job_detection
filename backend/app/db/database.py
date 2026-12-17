"""SQLAlchemy engine and session lifecycle helpers."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import settings


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy ORM models."""


def _make_engine(db_url: str):
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    return create_engine(db_url, connect_args=connect_args, future=True)


engine = _make_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine=None) -> None:
    """Create tables and safely migrate legacy SQLite schemas without losing records."""
    from backend.app.db import models  # noqa: F401
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)

    inspector = inspect(eng)
    if "prediction_records" in inspector.get_table_names():
        cols = {c["name"] for c in inspector.get_columns("prediction_records")}
        if "overall_assessment" not in cols:
            with eng.begin() as conn:
                conn.execute(
                    text(
                        "ALTER TABLE prediction_records "
                        "ADD COLUMN overall_assessment VARCHAR(32) NOT NULL DEFAULT 'Low concern'"
                    )
                )
                conn.execute(
                    text(
                        "UPDATE prediction_records "
                        "SET overall_assessment = CASE "
                        "  WHEN predicted_label = 1 OR risk_level = 'High' THEN 'High concern' "
                        "  WHEN risk_level = 'Moderate' OR warning_count > 0 THEN 'Review recommended' "
                        "  ELSE 'Low concern' "
                        "END"
                    )
                )
        if "session_id" not in cols:
            with eng.begin() as conn:
                conn.execute(
                    text(
                        "ALTER TABLE prediction_records "
                        "ADD COLUMN session_id VARCHAR(64) NOT NULL DEFAULT 'local'"
                    )
                )


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session per FastAPI request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
