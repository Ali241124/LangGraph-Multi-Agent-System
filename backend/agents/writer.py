
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama

from backend.state.schemas import AgentState
from backend.agents.llm_utils import invoke_structured_with_retry


# 1. WRITER CONFIGURATION

MODEL_NAME = "qwen2.5:1.5b"


# 2. STRUCTURED REPORT OUTPUT

class ReportResult(BaseModel):

    title: str = Field(
        default="",
        description="Professional title of the research report."
    )

    executive_summary: str = Field(
        default="",
        description="Concise overview of the complete report."
    )

    introduction: str = Field(
        default="",
        description="Introduction and background of the topic."
    )

    research_findings: list[str] = Field(
        default_factory=list,
        description="Important findings from the research."
    )

    benefits_and_applications: list[str] = Field(
        default_factory=list,
        description="Benefits and practical applications."
    )

    challenges_and_limitations: list[str] = Field(
        default_factory=list,
        description="Challenges and limitations."
    )

    analytical_insights: list[str] = Field(
        default_factory=list,
        description="Important insights derived from the analysis."
    )

    recommendations: list[str] = Field(
        default_factory=list,
        description="Practical recommendations."
    )

    conclusion: str = Field(
        default="",
        description="Final conclusion of the report."
    )


# 3. WRITER SYSTEM PROMPT

WRITER_PROMPT = """
You are the Writer Agent in a multi-agent AI system.

Your responsibility is to create a professional research report
using the research findings and analytical results provided.

REPORT STRUCTURE:

1. Executive Summary
2. Introduction
3. Research Findings
4. Benefits and Applications
5. Challenges and Limitations
6. Analytical Insights
7. Recommendations
8. Conclusion

WRITING RULES:

- Write in professional academic language.
- Maintain a logical flow between sections.
- Use the research and analysis provided.
- Preserve important information.
- Keep each list item to 1-2 sentences.
- Use at most 5 items per list field.
- Do not repeat or restate the same idea across items
  or sections.
- Do not invent statistics, research papers, references,
  URLs, or citations.
- Do not introduce unsupported claims.
- Clearly explain technical concepts.
- Make the report informative and readable.
- Do not execute external tools.
- Do not save or export files.

Return the completed report using the required
structured format. Fill every field, keeping the
output compact so it completes within the token limit.
"""


# 4. INITIALIZE WRITER MODEL

def build_writer_chain():

    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0,
        num_ctx=8192,
        num_predict=900,
    )

    writer = llm.with_structured_output(
        ReportResult,
        method="json_schema"
    )

    return writer


# 5. FORMAT FINAL REPORT

def format_report(response: ReportResult) -> str:

    def items(list_field: list[str]) -> str:

        if not list_field:
            return "(No items generated.)"

        return chr(10).join('- ' + item for item in list_field)

    def text(text_field: str) -> str:

        if not text_field:
            return "(No content generated.)"

        return text_field

    report = f"""
# {response.title or "Research Report"}


## 1. Executive Summary

{text(response.executive_summary)}


## 2. Introduction

{text(response.introduction)}


## 3. Research Findings

{items(response.research_findings)}


## 4. Benefits and Applications

{items(response.benefits_and_applications)}


## 5. Challenges and Limitations

{items(response.challenges_and_limitations)}


## 6. Analytical Insights

{items(response.analytical_insights)}


## 7. Recommendations

{items(response.recommendations)}


## 8. Conclusion

{text(response.conclusion)}
"""

    return report.strip()


# 6. WRITER NODE

def writer_node(state: AgentState):

    research_findings = state.get("research_findings")

    analysis = state.get("analysis")

    # Validate required inputs

    if not research_findings:
        raise ValueError(
            "Cannot write report: Research findings are missing."
        )

    if not analysis:
        raise ValueError(
            "Cannot write report: Analysis is missing."
        )

    writer = build_writer_chain()

    # Prepare input context

    context = f"""
USER REQUEST:
{state["user_request"]}

SUPERVISOR PLAN:
{state.get("plan", [])}

RESEARCH FINDINGS:
{research_findings}

ANALYST RESULTS:
{analysis}

Create a complete professional research report
based on the provided information.
"""

    # Generate report

    response = invoke_structured_with_retry(
        writer,
        [
            ("system", WRITER_PROMPT),
            ("human", context)
        ],
        [
            "title",
            "executive_summary",
            "introduction",
            "research_findings",
            "benefits_and_applications",
            "challenges_and_limitations",
            "analytical_insights",
            "recommendations",
            "conclusion"
        ]
    )

    # Format report

    report = format_report(response)

    # Update shared state

    return {
        "current_agent": "writer",
        "report": report,
        "completed_agents": ["writer"],
        "status": "running",
        "execution_log": [
            "Writer Agent started report generation.",
            "Writer Agent completed report generation."
        ]
    }
