import json
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db
from app.schemas.research import (
    ResearchRequest,
    ResearchRunResponse,
    ResearchRunSummary,
)
from app.services.llm_client import get_llm
from app.services.repository import (
    create_research_run,
    get_research_run,
    list_research_runs,
    save_run_results,
)
from app.services.tavily_service import TavilySearchService
from app.workflows.research_graph import (
    run_research_workflow,
    stream_research_workflow,
)

router = APIRouter(prefix="/research", tags=["research"])


def _build_clients(provider_override: str | None, max_results: int):
    settings = get_settings()
    provider = (provider_override or settings.LLM_PROVIDER).strip().lower()
    llm = get_llm(settings, provider_override=provider)
    tavily = TavilySearchService(
        api_key=settings.TAVILY_API_KEY,
        max_results=max_results,
    )
    return settings, provider, llm, tavily


@router.post("", response_model=ResearchRunResponse)
def start_research(
    payload: ResearchRequest,
    db: Session = Depends(get_db),
) -> ResearchRunResponse:
    """Execute the full multi-agent research workflow and persist results."""
    try:
        settings, provider, llm, tavily = _build_clients(
            payload.provider, payload.max_results_per_query
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_id = uuid.uuid4().hex
    create_research_run(
        db,
        run_id=run_id,
        topic=payload.topic,
        depth=payload.depth,
        provider=provider,
    )

    try:
        final_state = run_research_workflow(
            run_id=run_id,
            topic=payload.topic,
            depth=payload.depth,
            max_results_per_query=payload.max_results_per_query,
            max_iterations=settings.MAX_RESEARCH_ITERATIONS,
            llm=llm,
            tavily_service=tavily,
        )
        final_report = final_state.get("final_report")
        save_run_results(
            db,
            run_id=run_id,
            status="completed",
            sub_questions=final_state.get("sub_questions", []),
            analysis=final_state.get("analysis"),
            fact_check=final_state.get("fact_check"),
            report_markdown=final_report.markdown_report if final_report else None,
            sources=final_state.get("sources", []),
            steps=final_state.get("steps", []),
        )
    except Exception as exc:
        save_run_results(
            db,
            run_id=run_id,
            status="failed",
            error_message=str(exc),
        )
        raise HTTPException(status_code=500, detail=f"Research workflow failed: {exc}") from exc

    stored = get_research_run(db, run_id)
    if stored is None:
        raise HTTPException(status_code=500, detail="Failed to retrieve saved research run.")
    return stored


@router.post("/stream")
def stream_research(
    payload: ResearchRequest,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream live multi-agent step updates via Server-Sent Events (SSE)."""
    try:
        settings, provider, llm, tavily = _build_clients(
            payload.provider, payload.max_results_per_query
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_id = uuid.uuid4().hex
    create_research_run(
        db,
        run_id=run_id,
        topic=payload.topic,
        depth=payload.depth,
        provider=provider,
    )

    def event_stream() -> Iterator[str]:
        accumulated_steps: list[dict[str, Any]] = []
        sub_questions: list[str] = []
        sources = []
        analysis = None
        fact_check = None
        final_report = None

        yield f"data: {json.dumps({'event': 'started', 'run_id': run_id})}\n\n"
        try:
            for update in stream_research_workflow(
                run_id=run_id,
                topic=payload.topic,
                depth=payload.depth,
                max_results_per_query=payload.max_results_per_query,
                max_iterations=settings.MAX_RESEARCH_ITERATIONS,
                llm=llm,
                tavily_service=tavily,
            ):
                for node_name, node_state in update.items():
                    if "sub_questions" in node_state:
                        sub_questions = node_state["sub_questions"]
                    if "sources" in node_state:
                        sources = node_state["sources"]
                    if "analysis" in node_state:
                        analysis = node_state["analysis"]
                    if "fact_check" in node_state:
                        fact_check = node_state["fact_check"]
                    if "final_report" in node_state:
                        final_report = node_state["final_report"]
                    for st in node_state.get("steps", []):
                        accumulated_steps.append(st)
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "event": "step",
                                    "run_id": run_id,
                                    "node": node_name,
                                    "step": st,
                                }
                            )
                            + "\n\n"
                        )

            save_run_results(
                db,
                run_id=run_id,
                status="completed",
                sub_questions=sub_questions,
                analysis=analysis,
                fact_check=fact_check,
                report_markdown=final_report.markdown_report if final_report else None,
                sources=sources,
                steps=accumulated_steps,
            )
            yield f"data: {json.dumps({'event': 'completed', 'run_id': run_id})}\n\n"
        except Exception as exc:
            save_run_results(
                db,
                run_id=run_id,
                status="failed",
                error_message=str(exc),
                steps=accumulated_steps,
            )
            yield f"data: {json.dumps({'event': 'error', 'run_id': run_id, 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("", response_model=list[ResearchRunSummary])
def list_runs(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[ResearchRunSummary]:
    """List recent research runs."""
    return list_research_runs(db, limit=limit)


@router.get("/{run_id}", response_model=ResearchRunResponse)
def get_run(run_id: str, db: Session = Depends(get_db)) -> ResearchRunResponse:
    """Retrieve a single research run by ID."""
    run = get_research_run(db, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Research run '{run_id}' not found.")
    return run
