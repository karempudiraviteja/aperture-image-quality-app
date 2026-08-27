import os
from datetime import datetime, timezone

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:////app/data/analysis.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    quality_score = Column(Integer, nullable=False)
    quality_label = Column(String, nullable=False)
    issues_json = Column(Text, nullable=False)          # JSON-encoded list of issues
    image_stats_json = Column(Text, nullable=False)     # JSON-encoded stats dict
    explainability_json = Column(Text, nullable=False)  # JSON-encoded explainability dict
    thumbnail_b64 = Column(Text, nullable=True)          # small base64 preview for history view


def init_db():
    os.makedirs(os.path.dirname(DATABASE_URL.replace("sqlite:///", "/")), exist_ok=True) \
        if DATABASE_URL.startswith("sqlite:////") else None
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
