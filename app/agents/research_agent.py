from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.research import ResearchFindings, SourceItem
from app.services.tavily_service import TavilySearchService


def _deduplicate_sources(sources: list[SourceItem]) -> list[SourceItem]:
    """Deduplicate SourceItem list by URL while preserving order."""
    seen: set[str] = set()
    unique: list[SourceItem] = []
    for src in sources:
        if src.url not in seen:
            seen.add(src.url)
            unique.append(src)
    return unique


def run_research_agent(
    *,
    topic: str,
    queries: list[str],
    existing_sources: list[SourceItem],
    tavily_service: TavilySearchService,
    llm: BaseChatModel,
    max_results_per_query: int = 5,
    instructions: str = "",
) -> tuple[list[SourceItem], ResearchFindings]:
    """Execute web searches via Tavily and synthesize structured ResearchFindings."""
    collected: list[SourceItem] = list(existing_sources)
    executed_queries: list[str] = []

    for query in queries:
        clean_query = query.strip()
        if not clean_query:
            continue
        results = tavily_service.search(
            clean_query, max_results=max_results_per_query
        )
        collected.extend(results)
        executed_queries.append(clean_query)

    deduped = _deduplicate_sources(collected)

    # Demonstrate tool-bound LLM awareness while ensuring deterministic query execution
    _ = llm.bind_tools([tavily_service.as_langchain_tool()])

    evidence_text = "\n\n".join(
        f"[{idx}] {src.title}\nURL: {src.url}\nQuery: {src.query}\nSnippet: {src.snippet}"
        for idx, src in enumerate(deduped[:15], start=1)
    )

    structured_llm = llm.with_structured_output(ResearchFindings)
    system_prompt = (
        "You are the Research Agent. Synthesize the retrieved web sources into concise, "
        "objective research findings. Preserve specific numbers, dates, and attributions."
    )
    human_prompt = (
        f"Topic: {topic}\n"
        f"Supervisor Instructions: {instructions or 'Gather comprehensive evidence.'}\n"
        f"Queries Executed: {executed_queries}\n\n"
        f"Retrieved Sources:\n{evidence_text or 'No sources retrieved.'}"
    )

    findings = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
    )
    findings.queries_executed = executed_queries
    return deduped, findings
