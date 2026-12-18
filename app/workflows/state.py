import operator
from typing import Annotated, Any, TypedDict

from app.schemas.research import (
    DataAnalysisResult,
    FactCheckResult,
    FinalReport,
    ResearchFindings,
    SourceItem,
)


class ResearchState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes in the multi-agent workflow."""

    run_id: str
    topic: str
    depth: str
    max_results_per_query: int
    max_iterations: int
    iteration: int

    sub_questions: list[str]
    pending_queries: list[str]
    sources: list[SourceItem]
    findings: ResearchFindings | None
    analysis: DataAnalysisResult | None
    fact_check: FactCheckResult | None
    final_report: FinalReport | None

    next_agent: str
    supervisor_instructions: str
    steps: Annotated[list[dict[str, Any]], operator.add]
