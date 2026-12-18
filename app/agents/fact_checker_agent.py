from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.research import DataAnalysisResult, FactCheckResult, SourceItem


def run_fact_checker_agent(
    *,
    topic: str,
    analysis: DataAnalysisResult | None,
    sources: list[SourceItem],
    llm: BaseChatModel,
) -> FactCheckResult:
    """Verify analytical claims and figures against primary collected sources."""
    structured_llm = llm.with_structured_output(FactCheckResult)

    source_block = "\n\n".join(
        f"[{i}] {s.title}\nURL: {s.url}\nSnippet: {s.snippet}"
        for i, s in enumerate(sources[:18], start=1)
    )
    analysis_block = analysis.model_dump_json(indent=2) if analysis else "{}"

    system_prompt = (
        "You are the Fact-Checker Agent. Audit the Data Analyst's claims and quantitative "
        "highlights against the raw source snippets.\n"
        "- Classify each major claim as 'verified', 'partially_verified', 'unverified', or 'disputed'.\n"
        "- Attach supporting URLs from the provided sources.\n"
        "- Set needs_more_research=True ONLY if critical claims are unverified/disputed and "
        "1-2 targeted follow_up_queries would meaningfully resolve them."
    )
    human_prompt = (
        f"Topic: {topic}\n\n"
        f"Data Analysis Output:\n{analysis_block}\n\n"
        f"Raw Sources:\n{source_block}"
    )

    return structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
    )
