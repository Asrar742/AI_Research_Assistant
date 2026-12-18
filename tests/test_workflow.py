from app.schemas.research import (
    ClaimVerification,
    DataAnalysisResult,
    FactCheckResult,
    FinalReport,
    ResearchFindings,
    ResearchPlan,
    SourceItem,
    SupervisorDecision,
)
from app.workflows.research_graph import run_research_workflow


class _FakeStructuredLLM:
    def __init__(self, schema, state_tracker):
        self._schema = schema
        self._tracker = state_tracker

    def invoke(self, _messages):
        if self._schema is ResearchPlan:
            return ResearchPlan(
                sub_questions=["What is the adoption rate?", "What are key risks?"],
                search_queries=["topic adoption rate 2025", "topic key risks"],
                rationale="Cover adoption and risks.",
            )
        if self._schema is ResearchFindings:
            return ResearchFindings(
                summary="Adoption reached 42% in 2025.",
                key_facts=["42% enterprise adoption in 2025."],
                queries_executed=[],
            )
        if self._schema is DataAnalysisResult:
            return DataAnalysisResult(
                key_themes=["Rapid enterprise adoption"],
                quantitative_highlights=["42% adoption in 2025"],
                comparisons_and_tradeoffs=["Lower latency vs higher capex"],
                trends_and_outlook=["Continued growth expected in 2026"],
                knowledge_gaps=[],
                summary="Strong momentum with clear cost trade-offs.",
            )
        if self._schema is FactCheckResult:
            self._tracker["fact_checks"] += 1
            if self._tracker["fact_checks"] == 1:
                return FactCheckResult(
                    overall_confidence=0.65,
                    verified_claims=[
                        ClaimVerification(
                            claim="42% enterprise adoption in 2025",
                            status="verified",
                            evidence="Confirmed by primary source.",
                            supporting_urls=["https://example.com/1"],
                        )
                    ],
                    flagged_issues=["Need 2026 capex benchmark"],
                    needs_more_research=True,
                    follow_up_queries=["topic 2026 capex benchmark"],
                    summary="One follow-up query recommended.",
                )
            return FactCheckResult(
                overall_confidence=0.92,
                verified_claims=[
                    ClaimVerification(
                        claim="42% enterprise adoption in 2025",
                        status="verified",
                        evidence="Confirmed by multiple sources.",
                        supporting_urls=["https://example.com/1"],
                    )
                ],
                flagged_issues=[],
                needs_more_research=False,
                follow_up_queries=[],
                summary="All major claims verified.",
            )
        if self._schema is SupervisorDecision:
            return SupervisorDecision(
                next_agent="researcher",
                instructions="Run follow-up query for 2026 capex benchmark.",
                reasoning="Fact-checker requested 2026 capex benchmark.",
            )
        if self._schema is FinalReport:
            return FinalReport(
                title="Comprehensive Research Report",
                executive_summary="42% adoption with strong 2026 outlook.",
                markdown_report="# Comprehensive Research Report\n\nVerified findings.",
                key_takeaways=["42% adoption in 2025"],
            )
        raise ValueError(f"Unexpected schema: {self._schema}")


class _FakeLLM:
    def __init__(self):
        self.tracker = {"fact_checks": 0}

    def with_structured_output(self, schema):
        return _FakeStructuredLLM(schema, self.tracker)

    def bind_tools(self, _tools):
        return self


class _FakeTavilyService:
    def search(self, query: str, *, max_results: int | None = None, search_depth: str = "advanced"):
        return [
            SourceItem(
                query=query,
                title=f"Source for {query}",
                url=f"https://example.com/{abs(hash(query)) % 10000}",
                snippet="42% enterprise adoption in 2025.",
                score=0.91,
            )
        ]

    def as_langchain_tool(self):
        return lambda q: []


def test_workflow_with_fact_check_followup_loop():
    llm = _FakeLLM()
    tavily = _FakeTavilyService()

    state = run_research_workflow(
        run_id="test-run-1",
        topic="Enterprise AI Agents",
        depth="quick",
        max_results_per_query=3,
        max_iterations=6,
        llm=llm,
        tavily_service=tavily,
    )

    assert state["final_report"] is not None
    assert state["final_report"].title == "Comprehensive Research Report"
    assert state["fact_check"].overall_confidence == 0.92
    assert len(state["sources"]) >= 2
    agent_sequence = [s["agent_name"] for s in state["steps"]]
    assert "researcher" in agent_sequence
    assert "analyst" in agent_sequence
    assert "fact_checker" in agent_sequence
    assert "writer" in agent_sequence
