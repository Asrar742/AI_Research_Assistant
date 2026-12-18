from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.research import DataAnalysisResult, ResearchFindings, SourceItem


def run_data_analyst_agent(
    *,
    topic: str,
    sub_questions: list[str],
    findings: ResearchFindings | None,
    sources: list[SourceItem],
    llm: BaseChatModel,
) -> DataAnalysisResult:
    """Analyze collected research data for themes, metrics, comparisons, and gaps."""
    structured_llm = llm.with_structured_output(DataAnalysisResult)

    source_block = "\n\n".join(
        f"- {s.title} ({s.url}): {s.snippet}" for s in sources[:18]
    )
    findings_block = (
        f"Summary: {findings.summary}\nKey Facts: {findings.key_facts}"
        if findings
        else "No prior summary available."
    )

    system_prompt = (
        "You are the Data Analyst Agent. Analyze the collected research evidence.\n"
        "Extract:\n"
        "1. Key recurring themes\n"
        "2. Quantitative highlights (metrics, percentages, dates, benchmarks, dollar figures)\n"
        "3. Comparisons and trade-offs across approaches/options\n"
        "4. Trends and future outlook\n"
        "5. Remaining knowledge gaps or areas needing deeper verification\n"
        "Ground every point strictly in the provided sources."
    )
    human_prompt = (
        f"Topic: {topic}\n"
        f"Sub-questions: {sub_questions}\n\n"
        f"Research Findings:\n{findings_block}\n\n"
        f"Sources:\n{source_block}"
    )

    return structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
    )
