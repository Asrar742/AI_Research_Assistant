# Multi-Agent AI Research Assistant

A production-oriented multi-agent research system where specialized AI agents collaborate via **LangGraph** to plan, search the live web (**Tavily**), analyze quantitative & qualitative findings, fact-check claims, and synthesize a cited Markdown report—backed by **FastAPI**, **PostgreSQL**, **Gemini / OpenAI**, and a **Streamlit** UI.

## Architecture

```mermaid
flowchart TB
    User["User (Streamlit UI / REST Client)"] -->|POST /api/v1/research or /stream| API["FastAPI Backend (:8000)"]
    API --> Graph["LangGraph Orchestrator (StateGraph + MemorySaver)"]
    Graph --> Sup["Supervisor Agent (Planner & Router)"]
    Sup -->|Initial & Follow-up Queries| Res["Research Agent (Tavily Search Tool)"]
    Res --> Sup
    Sup --> Ana["Data Analyst Agent (Themes, Metrics, Trade-offs)"]
    Ana --> Sup
    Sup --> FC["Fact-Checker Agent (Claim Verification & Gaps)"]
    FC -->|Needs More Research?| Sup
    Sup --> Wri["Writer Agent (Cited Markdown Report)"]
    Wri --> Sup
    API --> DB[("PostgreSQL (Runs, Agent Steps, Sources)")]
```

## Agents & Responsibilities
- **Supervisor Agent (`app/agents/supervisor_agent.py`):** Decomposes the topic into sub-questions & search queries, and dynamically routes execution across agents (including follow-up loops when the Fact-Checker flags gaps).
- **Research Agent (`app/agents/research_agent.py`):** Executes live web searches via the **Tavily Search API** (with LangChain tool binding), deduplicates URLs, and extracts structured findings.
- **Data Analyst Agent (`app/agents/analyst_agent.py`):** Extracts recurring themes, quantitative highlights, comparisons/trade-offs, trends, and remaining knowledge gaps.
- **Fact-Checker Agent (`app/agents/fact_checker_agent.py`):** Cross-verifies claims against raw source snippets, assigns an overall confidence score, and triggers targeted follow-up research when needed.
- **Writer Agent (`app/agents/writer_agent.py`):** Generates a structured, publication-ready Markdown report with clickable source citations.

## Tech Stack
- **Orchestration:** LangGraph (`StateGraph`, `MemorySaver`), LangChain
- **LLMs:** Google Gemini (`langchain-google-genai`) & OpenAI (`langchain-openai`), switchable via `.env` or per-request
- **Web Search:** Tavily Search API (`tavily-python`)
- **Backend & Persistence:** FastAPI, SQLAlchemy 2.0, PostgreSQL (`psycopg`)
- **Frontend:** Streamlit with live SSE step streaming and Markdown export
- **Testing & Deployment:** Pytest, Docker, Docker Compose

## Quickstart (Local)

1. Configure environment variables:
   ```powershell
   Copy-Item .env.example .env
   # Add your GEMINI_API_KEY (or OPENAI_API_KEY), TAVILY_API_KEY, and PostgreSQL credentials
   ```
2. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Start the FastAPI backend:
   ```powershell
   .\venv\Scripts\uvicorn app.main:app --reload
   ```
4. Start the Streamlit UI (in a second terminal):
   ```powershell
   .\venv\Scripts\streamlit run frontend\streamlit_app.py
   ```

## Quickstart (Docker Compose)

```powershell
docker-compose up --build
```
- FastAPI Swagger Docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

## Running Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v
```
