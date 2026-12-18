from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import get_settings
from app.db.models import Base
from app.db.session import build_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database tables on startup when the database is reachable."""
    settings = get_settings()
    try:
        engine = build_engine(settings)
        Base.metadata.create_all(bind=engine)
    except Exception:
        pass
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        description=(
            "Multi-Agent AI Research Assistant powered by LangGraph, LangChain, "
            "Gemini/OpenAI, Tavily Search, FastAPI, and PostgreSQL."
        ),
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    @application.get("/", tags=["root"])
    def home() -> dict[str, str]:
        return {
            "message": f"Welcome to {settings.APP_NAME}!",
            "docs": "/docs",
            "status": "API is running",
        }

    application.include_router(api_router, prefix="/api/v1")
    return application


app = create_app()
