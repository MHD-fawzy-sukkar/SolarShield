"""Database configuration and SQLAlchemy ORM models for SolarShield."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = BACKEND_DIR / "solarshield.db"


def get_database_url() -> str:
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


DATABASE_URL = get_database_url()
IS_SQLITE = DATABASE_URL.startswith("sqlite")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if IS_SQLITE else {},
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class InspectionRecord(Base):
    """Persisted record of each Thermal or EL screening run and inspector sign-off."""

    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    inspection_mode: Mapped[str] = mapped_column(String(16), index=True)  # "thermal" | "el"
    filename: Mapped[str] = mapped_column(String(255))
    deployment_mode: Mapped[str] = mapped_column(String(64), default="soft_voting_ensemble")
    models_used_json: Mapped[str] = mapped_column(Text, default="[]")

    predicted_class_id: Mapped[int] = mapped_column(Integer)
    predicted_class: Mapped[str] = mapped_column(String(64), index=True)
    calibrated_confidence: Mapped[float] = mapped_column(Float)
    severity: Mapped[str] = mapped_column(String(32), default="medium")
    entropy_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    ensemble_disagreement: Mapped[float] = mapped_column(Float, default=0.0)

    review_flag: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    review_reasons_json: Mapped[str] = mapped_column(Text, default="[]")
    input_warnings_json: Mapped[str] = mapped_column(Text, default="[]")
    probabilities_json: Mapped[str] = mapped_column(Text, default="{}")
    image_metadata_json: Mapped[str] = mapped_column(Text, default="{}")

    xai_method: Mapped[str | None] = mapped_column(String(32), nullable=True)
    xai_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    focus_regions_json: Mapped[str] = mapped_column(Text, default="[]")
    original_image_base64: Mapped[str | None] = mapped_column(Text, nullable=True)
    attention_map_base64: Mapped[str | None] = mapped_column(Text, nullable=True)
    comparison_panel_base64: Mapped[str | None] = mapped_column(Text, nullable=True)
    ai_note_json: Mapped[str] = mapped_column(Text, default="{}")
    inference_ms: Mapped[float] = mapped_column(Float, default=0.0)

    # Qualified Inspector Review Workflow
    inspector_status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    inspector_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    inspector_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
