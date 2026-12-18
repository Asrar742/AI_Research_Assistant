from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import Base
from app.db.session import get_db
from app.main import app
from app.schemas.research import (
    DataAnalysisResult,
    FactCheckResult,
    FinalReport,
    SourceItem,
)


def _setup_test_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app)


def test_health_and_research_lifecycle():
    client = _setup_test_db()
    try:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        fake_state = {
            "sub_questions": ["Q1"],
            "analysis": DataAnalysisResult(summary="Analysis summary", key_themes=["Theme 1"]),
            "fact_check": FactCheckResult(overall_confidence=0.9, summary="Verified"),
            "final_report": FinalReport(
                title="Test Report",
                executive_summary="Exec summary",
                markdown_report="# Test Report\n\nBody",
                key_takeaways=["Takeaway 1"],
            ),
            "sources": [
                SourceItem(
                    query="Q1",
                    title="Example",
                    url="https://example.com",
                    snippet="Evidence",
                    score=0.9,
                )
            ],
            "steps": [
                {
                    "agent_name": "supervisor",
                    "action": "create_plan",
                    "summary": "Planned 1 question.",
                }
            ],
        }

        with (
            patch("app.api.v1.research._build_clients", return_value=(type("S", (), {"MAX_RESEARCH_ITERATIONS": 6})(), "gemini", object(), object())),
            patch("app.api.v1.research.run_research_workflow", return_value=fake_state),
        ):
            create_resp = client.post(
                "/api/v1/research",
                json={"topic": "Quantum Computing 2026", "depth": "quick"},
            )
            assert create_resp.status_code == 200
            data = create_resp.json()
            run_id = data["run_id"]
            assert data["status"] == "completed"
            assert data["report_markdown"].startswith("# Test Report")

            list_resp = client.get("/api/v1/research")
            assert list_resp.status_code == 200
            assert len(list_resp.json()) == 1

            get_resp = client.get(f"/api/v1/research/{run_id}")
            assert get_resp.status_code == 200
            assert get_resp.json()["run_id"] == run_id

            missing_resp = client.get("/api/v1/research/nonexistent")
            assert missing_resp.status_code == 404
    finally:
        app.dependency_overrides.clear()
