from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.db.models import AgentStepLog, ResearchRun, ResearchSource
from app.schemas.research import (
    AgentStepSchema,
    DataAnalysisResult,
    FactCheckResult,
    ResearchRunResponse,
    ResearchRunSummary,
    SourceItem,
)


def create_research_run(
    db: Session,
    *,
    run_id: str,
    topic: str,
    depth: str,
    provider: str,
) -> ResearchRun:
    """Insert a new ResearchRun record with status='running'."""
    run = ResearchRun(
        id=run_id,
        topic=topic,
        depth=depth,
        provider=provider,
        status="running",
        sub_questions=[],
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def save_run_results(
    db: Session,
    *,
    run_id: str,
    status: str,
    sub_questions: list[str] | None = None,
    analysis: DataAnalysisResult | None = None,
    fact_check: FactCheckResult | None = None,
    report_markdown: str | None = None,
    sources: list[SourceItem] | None = None,
    steps: list[dict[str, Any]] | None = None,
    error_message: str | None = None,
) -> ResearchRun | None:
    """Persist final workflow outputs, step logs, and discovered sources to PostgreSQL."""
    run = db.get(ResearchRun, run_id)
    if run is None:
        return None

    run.status = status
    if sub_questions is not None:
        run.sub_questions = sub_questions
    if analysis is not None:
        run.analysis_summary = analysis.model_dump()
    if fact_check is not None:
        run.fact_check_summary = fact_check.model_dump()
    if report_markdown is not None:
        run.report_markdown = report_markdown
    if error_message is not None:
        run.error_message = error_message
    if status in {"completed", "failed"}:
        run.completed_at = datetime.now(timezone.utc)

    if sources:
        seen_urls: set[str] = set()
        for src in sources:
            if src.url in seen_urls:
                continue
            seen_urls.add(src.url)
            db.add(
                ResearchSource(
                    run_id=run_id,
                    query=src.query,
                    title=src.title,
                    url=src.url,
                    snippet=src.snippet,
                    score=src.score,
                    published_date=src.published_date,
                )
            )

    if steps:
        for idx, step in enumerate(steps, start=1):
            db.add(
                AgentStepLog(
                    run_id=run_id,
                    step_index=step.get("step_index", idx),
                    agent_name=step["agent_name"],
                    action=step["action"],
                    summary=step["summary"],
                    payload=step.get("payload"),
                )
            )

    db.commit()
    db.refresh(run)
    return run


def get_research_run(db: Session, run_id: str) -> ResearchRunResponse | None:
    """Fetch a complete ResearchRun with its steps and sources."""
    run = db.get(ResearchRun, run_id)
    if run is None:
        return None

    return ResearchRunResponse(
        run_id=run.id,
        topic=run.topic,
        depth=run.depth,
        provider=run.provider,
        status=run.status,
        sub_questions=run.sub_questions or [],
        analysis=(
            DataAnalysisResult.model_validate(run.analysis_summary)
            if run.analysis_summary
            else None
        ),
        fact_check=(
            FactCheckResult.model_validate(run.fact_check_summary)
            if run.fact_check_summary
            else None
        ),
        report_markdown=run.report_markdown,
        sources=[
            SourceItem(
                query=s.query,
                title=s.title,
                url=s.url,
                snippet=s.snippet,
                score=s.score,
                published_date=s.published_date,
            )
            for s in run.sources
        ],
        steps=[
            AgentStepSchema(
                step_index=st.step_index,
                agent_name=st.agent_name,
                action=st.action,
                summary=st.summary,
                payload=st.payload,
                created_at=st.created_at,
            )
            for st in run.steps
        ],
        error_message=run.error_message,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )


def list_research_runs(db: Session, limit: int = 20) -> list[ResearchRunSummary]:
    """List recent research runs ordered by creation time descending."""
    runs = (
        db.query(ResearchRun)
        .order_by(desc(ResearchRun.created_at))
        .limit(limit)
        .all()
    )
    return [
        ResearchRunSummary(
            run_id=r.id,
            topic=r.topic,
            depth=r.depth,
            provider=r.provider,
            status=r.status,
            source_count=len(r.sources),
            created_at=r.created_at,
            completed_at=r.completed_at,
        )
        for r in runs
    ]
