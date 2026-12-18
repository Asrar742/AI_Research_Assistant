from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.research import (
    DataAnalysisResult,
    FactCheckResult,
    FinalReport,
    ResearchFindings,
    SourceItem,
)


def run_writer_agent(
    *,
    topic: str,
    sub_questions: list[str],
    findings: ResearchFindings | None,
    analysis: DataAnalysisResult | None,
    fact_check: FactCheckResult | None,
    sources: list[SourceItem],
    llm: BaseChatModel,
) -> FinalReport:
    """Synthesize a comprehensive, well-cited Markdown research report."""
    structured_llm = llm.with_structured_output(FinalReport)

    sources_block = "\n".join(
        f"- [{s.title}]({s.url}) — {s.snippet[:280]}" for s in sources[:20]
    )

    system_prompt = (
        "You are the Writer Agent. Produce a comprehensive, executive-grade research report "
        "in clean Markdown.\n"
        "Include:\n"
        "- Clear title and Executive Summary\n"
        "- Structured sections answering the sub-questions\n"
        "- Data & Quantitative Insights (from the Data Analyst)\n"
        "- Verification & Confidence Notes (acknowledging any caveats from the Fact-Checker)\n"
        "- Key Takeaways\n"
        "- References section with clickable Markdown links `[Title](URL)`.\n"
        "Do NOT invent statistics or citations that are not present in the provided materials."
    )
    human_prompt = (
        f"Topic: {topic}\n"
        f"Sub-questions: {sub_questions}\n\n"
        f"Research Findings:\n{findings.model_dump_json(indent=2) if findings else '{}'}\n\n"
        f"Data Analysis:\n{analysis.model_dump_json(indent=2) if analysis else '{}'}\n\n"
        f"Fact-Check Report:\n{fact_check.model_dump_json(indent=2) if fact_check else '{}'}\n\n"
        f"Available Sources:\n{sources_block}"
    )

    return structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
    )
