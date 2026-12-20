# LangGraph Multi-Agent Research System

A supervisor-based multi-agent workflow built with **LangGraph**, **LangChain + Ollama**, **FastAPI**, and **Streamlit**, featuring persistent **SQLite/Redis checkpointing** and **Human-in-the-Loop** approval interrupts for critical tool execution.

## Architecture

- **Supervisor Agent** (`backend/agents/supervisor.py`): Routes tasks between specialized agents and decides when the workflow is complete.
- **Research Agent** (`backend/agents/researcher.py`): Gathers research findings for the user's request.
- **Analysis Agent** (`backend/agents/analyst.py`): Analyzes findings, benefits, challenges, and insights.
- **Writer Agent** (`backend/agents/writer.py`): Produces a structured report.
- **Tool Executor Agent** (`backend/agents/tool_executor.py`): Uses `langgraph.types.interrupt` to request human approval before generating and saving the PDF report. Each task saves its own file at `data/reports/research_report_{task_id}.pdf`.

## Setup

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies (if needed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Ensure **Ollama** is running locally with the configured model (e.g., `qwen2.5:7b`).

## Checkpointing Configuration (SQLite & Redis)

By default, `backend/graph/checkpointer.py` uses **SQLite** (`checkpoints/workflow.sqlite`).

To switch to **Redis**:
```powershell
$env:CHECKPOINTER_BACKEND = "redis"
$env:REDIS_URL = "redis://localhost:6379"
```

## Running the System

1. **Start the FastAPI backend**:
   ```powershell
   .\.venv\Scripts\uvicorn.exe backend.api.main:app --reload --port 8000
   ```
2. **Start the Streamlit dashboard** (in a second terminal):
   ```powershell
   .\.venv\Scripts\streamlit.exe run frontend/app.py
   ```

## API Endpoints

- `GET /api/v1/health` — Health check
- `POST /api/v1/workflows` — Start a new multi-agent workflow
- `GET /api/v1/workflows/{thread_id}` — Get workflow status and state
- `POST /api/v1/workflows/{thread_id}/approval` — Approve or reject a paused tool execution
- `GET /api/v1/workflows/{thread_id}/report` — Retrieve the generated report
