# System Architecture

```mermaid
flowchart TD
    User([User / Streamlit UI]) -->|POST /api/v1/workflows| API[FastAPI Backend]
    API --> Graph[LangGraph StateGraph]
    Graph --> Sup[Supervisor Agent]
    Sup -->|researcher| Res[Research Agent]
    Sup -->|analyst| Ana[Analysis Agent]
    Sup -->|writer| Wri[Writer Agent]
    Sup -->|tool_executor| Tool[Tool Executor Agent]
    Sup -->|finish| End([END])
    Res --> Sup
    Ana --> Sup
    Wri --> Sup
    Tool -->|interrupt for approval| HITL{Human Approval}
    HITL -->|Command resume=True| SavePDF[Generate & Save PDF]
    HITL -->|Command resume=False| Cancel[Cancel Action]
    SavePDF --> Sup
    Cancel --> Sup
    Graph <--> CP[(SQLite / Redis Checkpointer)]
```
