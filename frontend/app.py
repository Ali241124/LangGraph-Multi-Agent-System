import os
import time
from pathlib import Path

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="LangGraph Multi-Agent Research System",
    page_icon="🤖",
    layout="wide",
)

st.title("LangGraph Multi-Agent Research System")
st.caption(
    "Supervisor-based multi-agent workflow with persistent checkpointing and "
    "Human-in-the-Loop approval."
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "auto_refresh" not in st.session_state:
    st.session_state.auto_refresh = False


def fetch_health() -> tuple[bool, str]:
    try:
        resp = requests.get(f"{API_BASE_URL}/api/v1/health", timeout=3)
        if resp.ok:
            return True, "Connected"
        return False, f"HTTP {resp.status_code}"
    except requests.RequestException as exc:
        return False, str(exc)


def start_workflow(user_request: str) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/api/v1/workflows",
            json={"user_request": user_request},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Failed to start workflow: {exc}")
        return None


def get_status(thread_id: str) -> dict | None:
    try:
        resp = requests.get(f"{API_BASE_URL}/api/v1/workflows/{thread_id}", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Failed to fetch workflow status: {exc}")
        return None


def submit_approval(thread_id: str, approved: bool) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/api/v1/workflows/{thread_id}/approval",
            json={"approved": approved},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Failed to submit approval: {exc}")
        return None


with st.sidebar:
    st.header("System Status")
    healthy, health_msg = fetch_health()
    if healthy:
        st.success(f"FastAPI Backend: {health_msg}")
    else:
        st.error(f"FastAPI Backend: {health_msg}")
        st.info("Start the backend with:\n`uvicorn backend.api.main:app --reload`")

    st.divider()
    st.header("Thread Controls")
    manual_thread = st.text_input(
        "Thread ID",
        value=st.session_state.thread_id or "",
        placeholder="Paste an existing thread_id",
    )
    if manual_thread and manual_thread != st.session_state.thread_id:
        st.session_state.thread_id = manual_thread

    st.session_state.auto_refresh = st.checkbox(
        "Auto-refresh while running",
        value=st.session_state.auto_refresh,
    )

st.subheader("1. Submit a Research Task")
with st.form("task_form"):
    user_request = st.text_area(
        "Research Request",
        value=(
            "Research Agentic AI applications in software engineering, "
            "analyze the benefits and challenges, prepare a report, and save it as a PDF."
        ),
        height=100,
    )
    submitted = st.form_submit_button("Start Multi-Agent Workflow", type="primary")

if submitted:
    if len(user_request.strip()) < 10:
        st.warning("Please enter at least 10 characters.")
    else:
        result = start_workflow(user_request.strip())
        if result and "thread_id" in result:
            st.session_state.thread_id = result["thread_id"]
            st.session_state.auto_refresh = True
            st.success(f"Workflow started! Thread ID: `{st.session_state.thread_id}`")

if st.session_state.thread_id:
    st.divider()
    col_header, col_btn = st.columns([4, 1])
    with col_header:
        st.subheader(f"2. Workflow Progress (`{st.session_state.thread_id}`)")
    with col_btn:
        if st.button("Refresh Status"):
            st.rerun()

    data = get_status(st.session_state.thread_id)
    if data:
        status = data.get("status", "unknown")
        state = data.get("state", {}) if isinstance(data.get("state"), dict) else data

        m1, m2, m3 = st.columns(3)
        m1.metric("Workflow Status", status)
        m2.metric("Current Agent", state.get("current_agent", "—"))
        m3.metric("Approval Status", state.get("approval_status", "not_requested"))

        completed = state.get("completed_agents", [])
        if completed:
            st.write("**Completed Agents:** " + " → ".join(completed))

        # Human-in-the-Loop Approval Panel
        if status == "paused_for_approval" or data.get("interrupted"):
            st.warning(
                "Human-in-the-Loop Approval Required: The Tool Executor wants to "
                "save the final report as a PDF."
            )
            approval_req = state.get("approval_request", {})
            if approval_req:
                st.json(approval_req)

            c1, c2 = st.columns(2)
            with c1:
                if st.button("Approve & Save PDF", type="primary", use_container_width=True):
                    submit_approval(st.session_state.thread_id, True)
                    st.session_state.auto_refresh = True
                    st.rerun()
            with c2:
                if st.button("Reject Action", use_container_width=True):
                    submit_approval(st.session_state.thread_id, False)
                    st.session_state.auto_refresh = False
                    st.rerun()

        # Agent Outputs
        tab_research, tab_analysis, tab_report, tab_logs = st.tabs(
            ["Research Findings", "Analysis", "Final Report", "Execution Log"]
        )
        with tab_research:
            st.markdown(state.get("research_findings") or "_No research findings yet._")
        with tab_analysis:
            st.markdown(state.get("analysis") or "_No analysis yet._")
        with tab_report:
            report_text = state.get("report")
            if report_text:
                st.markdown(report_text)

                # Each task saves its own PDF; prefer the path the
                # workflow recorded, then a task-based name as fallback.
                pdf_path = Path(
                    state.get("report_path")
                    or f"data/reports/research_report_{st.session_state.thread_id}.pdf"
                )
                if not pdf_path.exists():
                    pdf_path = Path("data/reports/research_report.pdf")

                if pdf_path.exists():
                    st.download_button(
                        label="Download PDF Report",
                        data=pdf_path.read_bytes(),
                        file_name=pdf_path.name,
                        mime="application/pdf",
                    )
            else:
                st.markdown("_No report generated yet._")
        with tab_logs:
            logs = state.get("execution_log", [])
            if logs:
                for entry in logs:
                    st.text(entry)
            else:
                st.write("_No execution logs yet._")

        if st.session_state.auto_refresh and status in {"pending", "running"}:
            time.sleep(2)
            st.rerun()
