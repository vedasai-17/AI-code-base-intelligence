from typing import Literal

from pydantic import BaseModel, Field


class RAGRequest(BaseModel):
    repository_id: int
    query: str
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
    )
    # fast     -> original pipeline: hybrid + RRF + rerank + one LLM call
    # agentic  -> LLM agent that calls vector + vectorless tools in a loop
    # auto     -> router picks fast or agentic from the question
    mode: Literal["fast", "agentic", "auto"] = "fast"
    max_steps: int | None = Field(
        default=None,
        ge=1,
        le=8,
    )


class Citation(BaseModel):
    id: int
    chunk_id: int | None = None
    path: str
    start_line: int
    end_line: int
    source: str | None = None


class AgentStep(BaseModel):
    step: int
    thought: str
    action: str
    args: dict
    evidence_added: int


class RAGResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    cache_hit: bool

    mode: str = "fast"
    route_reason: str | None = None
    steps: int | None = None
    stop_reason: str | None = None
    used_fallback: bool | None = None
    invalid_citations: list[int] | None = None
    trace: list[AgentStep] | None = None


class AgenticJobResponse(BaseModel):
    job_id: str
    status: str
