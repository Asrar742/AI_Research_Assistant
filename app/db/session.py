from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings


def build_engine(settings: Settings | None = None) -> Engine:
    """Create SQLAlchemy engine from Settings (PostgreSQL or override URL)."""
    cfg = settings or get_settings()
    url = cfg.database_url
    connect_args = {}
    if isinstance(url, str) and url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


def get_session_factory(settings: Settings | None = None) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy sessionmaker."""
    engine = build_engine(settings)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""
    session_local = get_session_factory()
    db = session_local()
    try:
        yield db
    finally:
        db.close()
