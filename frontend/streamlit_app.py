import json
import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("RESEARCH_API_URL", "http://localhost:8000/api/v1")

st.set_page_config(
    page_title="Multi-Agent AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)

st.title("Multi-Agent AI Research Assistant")
st.caption(
    "Supervisor • Research Agent (Tavily) • Data Analyst • Fact-Checker • Writer Agent"
)


def fetch_history() -> list[dict[str, Any]]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/research", timeout=10.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return []


def fetch_run(run_id: str) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_BASE_URL}/research/{run_id}", timeout=15.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("LLM Provider", options=["gemini", "openai"], index=0)
    depth = st.selectbox(
        "Research Depth",
        options=["quick", "standard", "deep"],
        index=1,
        help="quick = 2 queries, standard = 3 queries, deep = 5 queries",
    )
    max_results = st.slider("Max Results per Query", min_value=2, max_value=10, value=5)

    st.divider()
    st.header("Recent Research Runs")
    history = fetch_history()
    if not history:
        st.info("No saved runs yet.")
    else:
        for item in history[:10]:
            label = f"{item['topic'][:42]}... ({item['status']})"
            if st.button(label, key=f"hist_{item['run_id']}", use_container_width=True):
                st.session_state["active_run"] = fetch_run(item["run_id"])


topic = st.text_area(
    "Research Topic",
    placeholder="e.g., Compare the economics and adoption of small modular reactors (SMRs) vs utility-scale battery storage in 2025–2026",
    height=90,
)

run_clicked = st.button("Start Multi-Agent Research", type="primary")

if run_clicked:
    if not topic.strip() or len(topic.strip()) < 3:
        st.warning("Please enter a research topic (at least 3 characters).")
    else:
        payload = {
            "topic": topic.strip(),
            "depth": depth,
            "provider": provider,
            "max_results_per_query": max_results,
        }
        status_box = st.status("Running multi-agent research workflow...", expanded=True)
        completed_run_id: str | None = None
        error_msg: str | None = None

        try:
            with httpx.stream(
                "POST",
                f"{API_BASE_URL}/research/stream",
                json=payload,
                timeout=300.0,
            ) as response:
                if response.status_code != 200:
                    error_msg = response.read().decode("utf-8", errors="ignore")
                else:
                    for line in response.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        event_data = json.loads(line[6:])
                        ev_type = event_data.get("event")
                        if ev_type == "step":
                            step = event_data["step"]
                            status_box.write(
                                f"**[{step['agent_name'].upper()}]** `{step['action']}` — {step['summary']}"
                            )
                        elif ev_type == "completed":
                            completed_run_id = event_data.get("run_id")
                        elif ev_type == "error":
                            error_msg = event_data.get("detail", "Unknown workflow error")
        except Exception as exc:
            error_msg = str(exc)

        if error_msg:
            status_box.update(label="Research failed", state="error")
            st.error(error_msg)
        elif completed_run_id:
            status_box.update(label="Research completed!", state="complete")
            st.session_state["active_run"] = fetch_run(completed_run_id)

active_run: dict[str, Any] | None = st.session_state.get("active_run")

if active_run:
    st.divider()
    st.subheader(f"Results: {active_run['topic']}")
    meta_cols = st.columns(4)
    meta_cols[0].metric("Status", active_run["status"].upper())
    meta_cols[1].metric("Provider", active_run["provider"].upper())
    meta_cols[2].metric("Sources", len(active_run.get("sources", [])))
    fact_check = active_run.get("fact_check") or {}
    conf = fact_check.get("overall_confidence")
    meta_cols[3].metric(
        "Fact-Check Confidence", f"{conf:.0%}" if isinstance(conf, (int, float)) else "N/A"
    )

    tab_report, tab_trace, tab_analysis, tab_sources = st.tabs(
        ["Final Report", "Agent Collaboration Trace", "Analysis & Fact-Check", "Sources"]
    )

    with tab_report:
        report_md = active_run.get("report_markdown") or "_No report generated._"
        st.download_button(
            label="Download Report (.md)",
            data=report_md,
            file_name=f"research_report_{active_run['run_id'][:8]}.md",
            mime="text/markdown",
        )
        st.markdown(report_md)

    with tab_trace:
        for step in active_run.get("steps", []):
            with st.expander(
                f"Step {step['step_index']} — {step['agent_name'].upper()} ({step['action']})",
                expanded=False,
            ):
                st.write(step["summary"])
                if step.get("payload"):
                    st.json(step["payload"])

    with tab_analysis:
        analysis = active_run.get("analysis") or {}
        if analysis:
            st.markdown("### Data Analyst Findings")
            st.write(analysis.get("summary", ""))
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Key Themes**")
                for item in analysis.get("key_themes", []):
                    st.markdown(f"- {item}")
                st.markdown("**Comparisons & Trade-offs**")
                for item in analysis.get("comparisons_and_tradeoffs", []):
                    st.markdown(f"- {item}")
            with col_b:
                st.markdown("**Quantitative Highlights**")
                for item in analysis.get("quantitative_highlights", []):
                    st.markdown(f"- {item}")
                st.markdown("**Trends & Outlook**")
                for item in analysis.get("trends_and_outlook", []):
                    st.markdown(f"- {item}")

        if fact_check:
            st.divider()
            st.markdown("### Fact-Checker Audit")
            st.write(fact_check.get("summary", ""))
            for claim in fact_check.get("verified_claims", []):
                badge = claim.get("status", "unknown").upper()
                st.markdown(f"- **[{badge}]** {claim.get('claim')} — _{claim.get('evidence')}_")

    with tab_sources:
        for idx, src in enumerate(active_run.get("sources", []), start=1):
            st.markdown(f"**{idx}. [{src['title']}]({src['url']})**")
            st.caption(f"Query: `{src['query']}` | Relevance: {src.get('score')}")
            st.write(src["snippet"])
            st.divider()
