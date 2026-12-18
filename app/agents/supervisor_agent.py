from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.research import ResearchPlan, SupervisorDecision

_DEPTH_QUERY_COUNTS = {
    "quick": 2,
    "standard": 3,
    "deep": 5,
}


def create_research_plan(
    topic: str,
    depth: str,
    llm: BaseChatModel,
) -> ResearchPlan:
    """Supervisor planning step: decompose topic into sub-questions and search queries."""
    target_queries = _DEPTH_QUERY_COUNTS.get(depth, 3)
    structured_llm = llm.with_structured_output(ResearchPlan)

    system_prompt = (
        "You are the Supervisor Agent leading a multi-agent AI research team "
        "(Researcher, Data Analyst, Fact-Checker, Writer).\n"
        f"Decompose the user's research topic into {target_queries} focused sub-questions "
        f"and {target_queries} concrete, high-signal web search queries.\n"
        "Make queries specific enough to surface primary data, statistics, recent developments, "
        "and authoritative viewpoints."
    )
    plan = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Research Topic: {topic}\nRequested Depth: {depth}"),
        ]
    )
    if not plan.search_queries:
        plan.search_queries = [topic]
    if not plan.sub_questions:
        plan.sub_questions = [topic]
    return plan


def route_next_step(
    *,
    topic: str,
    iteration: int,
    max_iterations: int,
    has_sources: bool,
    has_analysis: bool,
    has_fact_check: bool,
    needs_more_research: bool,
    follow_up_queries: list[str],
    has_report: bool,
    llm: BaseChatModel,
) -> SupervisorDecision:
    """Coordinate which specialized agent should execute next."""
    if has_report:
        return SupervisorDecision(
            next_agent="FINISH",
            instructions="Final report is complete.",
            reasoning="Writer Agent has produced the final report.",
        )

    if iteration >= max_iterations:
        return SupervisorDecision(
            next_agent="writer",
            instructions="Synthesize the best possible report from all gathered evidence.",
            reasoning="Reached maximum supervisor iteration budget; proceeding to Writer.",
        )

    if not has_sources:
        return SupervisorDecision(
            next_agent="researcher",
            instructions="Execute the initial search plan and gather authoritative sources.",
            reasoning="No sources have been collected yet.",
        )

    if not has_analysis:
        return SupervisorDecision(
            next_agent="analyst",
            instructions="Analyze collected sources for themes, metrics, comparisons, and gaps.",
            reasoning="Sources are ready for structured data analysis.",
        )

    if not has_fact_check:
        return SupervisorDecision(
            next_agent="fact_checker",
            instructions="Verify key claims and quantitative figures against collected sources.",
            reasoning="Analysis is complete; claims must be fact-checked before writing.",
        )

    if needs_more_research and follow_up_queries:
        structured_llm = llm.with_structured_output(SupervisorDecision)
        prompt = (
            "You are the Supervisor Agent coordinating a research workflow.\n"
            f"Topic: {topic}\n"
            f"Iteration: {iteration}/{max_iterations}\n"
            f"The Fact-Checker flagged gaps and suggested follow-up queries: {follow_up_queries}\n"
            "Decide whether to route to 'researcher' for targeted follow-up searches "
            "or proceed directly to 'writer' if enough evidence already exists."
        )
        decision = structured_llm.invoke([HumanMessage(content=prompt)])
        if decision.next_agent in {"researcher", "writer"}:
            return decision

    return SupervisorDecision(
        next_agent="writer",
        instructions="Compile the final structured Markdown report with citations.",
        reasoning="Research, analysis, and fact-checking are complete.",
    )
