from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.analyst_agent import run_data_analyst_agent
from app.agents.fact_checker_agent import run_fact_checker_agent
from app.agents.research_agent import run_research_agent
from app.agents.supervisor_agent import create_research_plan, route_next_step
from app.agents.writer_agent import run_writer_agent
from app.services.tavily_service import TavilySearchService
from app.workflows.state import ResearchState

_DEFAULT_CHECKPOINTER = MemorySaver()


def build_research_graph(
    *,
    llm: BaseChatModel,
    tavily_service: TavilySearchService,
    checkpointer: Any = None,
):
    """Build and compile the Supervisor-coordinated LangGraph StateGraph."""

    def planner_node(state: ResearchState) -> ResearchState:
        plan = create_research_plan(
            topic=state["topic"],
            depth=state.get("depth", "standard"),
            llm=llm,
        )
        return {
            "sub_questions": plan.sub_questions,
            "pending_queries": plan.search_queries,
            "iteration": 0,
            "steps": [
                {
                    "agent_name": "supervisor",
                    "action": "create_plan",
                    "summary": (
                        f"Planned {len(plan.sub_questions)} sub-questions and "
                        f"{len(plan.search_queries)} search queries."
                    ),
                    "payload": plan.model_dump(),
                }
            ],
        }

    def supervisor_node(state: ResearchState) -> ResearchState:
        iteration = state.get("iteration", 0)
        fact_check = state.get("fact_check")
        decision = route_next_step(
            topic=state["topic"],
            iteration=iteration,
            max_iterations=state.get("max_iterations", 6),
            has_sources=bool(state.get("sources")),
            has_analysis=state.get("analysis") is not None,
            has_fact_check=fact_check is not None,
            needs_more_research=bool(fact_check and fact_check.needs_more_research),
            follow_up_queries=fact_check.follow_up_queries if fact_check else [],
            has_report=state.get("final_report") is not None,
            llm=llm,
        )
        updates: ResearchState = {
            "next_agent": decision.next_agent,
            "supervisor_instructions": decision.instructions,
            "iteration": iteration + 1,
            "steps": [
                {
                    "agent_name": "supervisor",
                    "action": f"route_to_{decision.next_agent}",
                    "summary": decision.reasoning or f"Routing to {decision.next_agent}.",
                    "payload": decision.model_dump(),
                }
            ],
        }
        if decision.next_agent == "researcher" and fact_check and fact_check.follow_up_queries:
            updates["pending_queries"] = fact_check.follow_up_queries
            # Reset analysis & fact_check so new evidence is re-analyzed and re-verified
            updates["analysis"] = None
            updates["fact_check"] = None
        return updates

    def researcher_node(state: ResearchState) -> ResearchState:
        queries = state.get("pending_queries") or [state["topic"]]
        sources, findings = run_research_agent(
            topic=state["topic"],
            queries=queries,
            existing_sources=state.get("sources") or [],
            tavily_service=tavily_service,
            llm=llm,
            max_results_per_query=state.get("max_results_per_query", 5),
            instructions=state.get("supervisor_instructions", ""),
        )
        return {
            "sources": sources,
            "findings": findings,
            "pending_queries": [],
            "steps": [
                {
                    "agent_name": "researcher",
                    "action": "web_search",
                    "summary": (
                        f"Executed {len(findings.queries_executed)} queries; "
                        f"collected {len(sources)} unique sources."
                    ),
                    "payload": findings.model_dump(),
                }
            ],
        }

    def analyst_node(state: ResearchState) -> ResearchState:
        analysis = run_data_analyst_agent(
            topic=state["topic"],
            sub_questions=state.get("sub_questions") or [],
            findings=state.get("findings"),
            sources=state.get("sources") or [],
            llm=llm,
        )
        return {
            "analysis": analysis,
            "steps": [
                {
                    "agent_name": "analyst",
                    "action": "analyze_data",
                    "summary": (
                        f"Identified {len(analysis.key_themes)} themes and "
                        f"{len(analysis.quantitative_highlights)} quantitative highlights."
                    ),
                    "payload": analysis.model_dump(),
                }
            ],
        }

    def fact_checker_node(state: ResearchState) -> ResearchState:
        fact_check = run_fact_checker_agent(
            topic=state["topic"],
            analysis=state.get("analysis"),
            sources=state.get("sources") or [],
            llm=llm,
        )
        return {
            "fact_check": fact_check,
            "steps": [
                {
                    "agent_name": "fact_checker",
                    "action": "verify_claims",
                    "summary": (
                        f"Verified {len(fact_check.verified_claims)} claims "
                        f"(confidence: {fact_check.overall_confidence:.0%})."
                    ),
                    "payload": fact_check.model_dump(),
                }
            ],
        }

    def writer_node(state: ResearchState) -> ResearchState:
        report = run_writer_agent(
            topic=state["topic"],
            sub_questions=state.get("sub_questions") or [],
            findings=state.get("findings"),
            analysis=state.get("analysis"),
            fact_check=state.get("fact_check"),
            sources=state.get("sources") or [],
            llm=llm,
        )
        return {
            "final_report": report,
            "steps": [
                {
                    "agent_name": "writer",
                    "action": "generate_report",
                    "summary": f"Generated final report: '{report.title}'.",
                    "payload": {
                        "title": report.title,
                        "key_takeaways": report.key_takeaways,
                    },
                }
            ],
        }

    def route_from_supervisor(state: ResearchState) -> str:
        nxt = state.get("next_agent", "FINISH")
        if nxt == "FINISH":
            return END
        return nxt

    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("fact_checker", fact_checker_node)
    graph.add_node("writer", writer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "fact_checker": "fact_checker",
            "writer": "writer",
            END: END,
        },
    )
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("fact_checker", "supervisor")
    graph.add_edge("writer", "supervisor")

    return graph.compile(checkpointer=checkpointer or _DEFAULT_CHECKPOINTER)


def run_research_workflow(
    *,
    run_id: str,
    topic: str,
    depth: str,
    max_results_per_query: int,
    max_iterations: int,
    llm: BaseChatModel,
    tavily_service: TavilySearchService,
) -> ResearchState:
    """Execute the full multi-agent research workflow synchronously."""
    compiled = build_research_graph(llm=llm, tavily_service=tavily_service)
    initial_state: ResearchState = {
        "run_id": run_id,
        "topic": topic,
        "depth": depth,
        "max_results_per_query": max_results_per_query,
        "max_iterations": max_iterations,
        "iteration": 0,
        "sources": [],
        "steps": [],
    }
    config = {"configurable": {"thread_id": run_id}}
    return compiled.invoke(initial_state, config=config)


def stream_research_workflow(
    *,
    run_id: str,
    topic: str,
    depth: str,
    max_results_per_query: int,
    max_iterations: int,
    llm: BaseChatModel,
    tavily_service: TavilySearchService,
) -> Iterator[dict[str, Any]]:
    """Stream node-by-node execution updates for live UI / SSE progress."""
    compiled = build_research_graph(llm=llm, tavily_service=tavily_service)
    initial_state: ResearchState = {
        "run_id": run_id,
        "topic": topic,
        "depth": depth,
        "max_results_per_query": max_results_per_query,
        "max_iterations": max_iterations,
        "iteration": 0,
        "sources": [],
        "steps": [],
    }
    config = {"configurable": {"thread_id": run_id}}
    yield from compiled.stream(initial_state, config=config, stream_mode="updates")
