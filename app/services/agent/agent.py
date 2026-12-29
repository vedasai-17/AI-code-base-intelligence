"""Agentic RAG built with LangGraph: the LLM decides what to retrieve.

    START -> decide <--------------------+
               |  LLM picks ONE tool     |
               v                         |
            run_tool --- not done yet ---+
               |
               |  done: "finish", step limit, evidence limit
               |  or repeated bad output
               v
      evidence found? -- no --> fallback (vector + vectorless search)
               | yes                |
               v                    v
             write_answer: answer ONLY from evidence, with [n] citations
               v
              END

``AgentState`` is the data passed between the nodes. The database toolbox is
passed as LangGraph runtime context, so the state stays plain data.

Design choices for a small local model (qwen2.5-coder:3b):

* Tool calls use Ollama JSON mode and a strict schema.
* Gathering evidence and writing the answer are separate calls; a 3B model is
  much more reliable doing one job per prompt.
* Guardrails: step limit, duplicate-call detection, a parse-failure budget and
  a fallback to fused (vector + vectorless) retrieval, so a question never
  ends with no context.
"""

import json
import logging
import operator
import re
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.agent.tools import TOOL_SPECS, AgentToolbox
from app.services.fusion import line_overlap


logger = logging.getLogger(__name__)

MAX_PARSE_FAILURES = 2
OBSERVATION_CHARS = 1500


class AgentState(TypedDict):
    """Data shared by the graph nodes.

    ``operator.add`` fields are added to by each node; the others are replaced.
    """

    query: str
    max_steps: int
    call: dict | None
    trace: Annotated[list[dict], operator.add]
    evidence: list[dict]
    parse_failures: Annotated[int, operator.add]
    prompt_tokens: Annotated[int, operator.add]
    completion_tokens: Annotated[int, operator.add]
    stop_reason: str | None
    used_fallback: bool
    answer: str


@dataclass
class AgentContext:
    """Per-question resources that do not belong in the state."""

    db: Session
    repository_id: int
    toolbox: Any


def trace_step(
    step: int,
    action: str,
    thought: str = "",
    args: dict | None = None,
    observation: str = "",
    evidence_added: int = 0,
) -> dict:
    return {
        "step": step,
        "thought": thought,
        "action": action,
        "args": args or {},
        "observation": observation,
        "evidence_added": evidence_added,
    }


def parse_tool_call(raw: str) -> dict | None:
    """Extract ``{"action": ..., "args": {...}}`` from model output."""

    if not raw:
        return None

    candidates = [raw]
    match = re.search(r"\{.*\}", raw, re.DOTALL)

    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue

        if not isinstance(data, dict):
            continue

        action = str(data.get("action", "")).strip()

        if action not in TOOL_SPECS:
            continue

        args = data.get("args") or {}

        if not isinstance(args, dict):
            args = {}

        return {
            "thought": str(data.get("thought", ""))[:300],
            "action": action,
            "args": args,
        }

    return None


def check_citations(answer: str, evidence_count: int) -> dict:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    valid = {n for n in cited if 1 <= n <= evidence_count}

    return {
        "cited": sorted(valid),
        "invalid": sorted(cited - valid),
    }


class AgenticRAGService:
    def __init__(
        self,
        llm=None,
        fused_search=None,
        toolbox_factory=None,
    ):
        self._llm = llm
        self._fused = fused_search
        self.toolbox_factory = toolbox_factory or (
            lambda db, repository_id: AgentToolbox(db, repository_id)
        )
        self.graph = self._build_graph()

    @property
    def llm(self):
        if self._llm is None:
            from app.services.llm import LLMService

            self._llm = LLMService()

        return self._llm

    @property
    def fused(self):
        if self._fused is None:
            from app.services.fused_search import FusedSearchService

            self._fused = FusedSearchService()

        return self._fused

    # ------------------------------------------------------------------ #
    # Prompts
    # ------------------------------------------------------------------ #

    def _decision_prompt(
        self,
        query: str,
        trace: list[dict],
        evidence: list[dict],
        steps_left: int,
    ) -> str:
        tools = "\n".join(
            f"- {name} {json.dumps(spec['args'])}: {spec['use']}"
            for name, spec in TOOL_SPECS.items()
        )

        history = "\n\n".join(
            f"STEP {item['step']}: {item['action']} {json.dumps(item['args'])}\n"
            f"RESULT:\n{item['observation'][:OBSERVATION_CHARS]}"
            for item in trace
        ) or "(nothing yet)"

        collected = "\n".join(
            f"- {e['path']}:{e['start_line']}-{e['end_line']}"
            for e in evidence
        ) or "(none)"

        return f"""
You are a code-search agent. Collect the code needed to answer the question.
Choose ONE tool per step. Prefer find_symbol when you know a name,
tree_search for "where is X", search_code for behaviour/concepts, and
read_code to follow a call into another file. Choose finish once the
collected code is enough. Steps left: {steps_left}.

TOOLS:
{tools}

Reply ONLY with JSON:
{{"thought": "short reason", "action": "<tool>", "args": {{...}}}}

QUESTION: {query}

COLLECTED CODE:
{collected}

HISTORY:
{history}
""".strip()

    def _answer_prompt(self, query: str, evidence: list[dict]) -> str:
        context = "\n\n".join(
            f"[{index}] {e['path']}:{e['start_line']}-{e['end_line']}\n"
            f"{e['content']}"
            for index, e in enumerate(evidence, start=1)
        )

        return f"""
You are an AI codebase assistant.

Answer the user's question using ONLY the provided code context.

Rules:
- Do not invent files, functions, classes, or behavior.
- If the context does not contain enough information, say so.
- Explain the flow across files when the question spans several files.
- Cite claims using the provided citation numbers such as [1] or [2].
- Do not create citations that were not provided.

QUESTION:
{query}

CODE CONTEXT:
{context}

ANSWER:
""".strip()

    # ------------------------------------------------------------------ #
    # Graph
    # ------------------------------------------------------------------ #

    def _build_graph(self):
        builder = StateGraph(AgentState, context_schema=AgentContext)

        builder.add_node("decide", self._decide)
        builder.add_node("run_tool", self._run_tool)
        builder.add_node("fallback", self._fallback)
        builder.add_node("write_answer", self._write_answer)

        builder.add_edge(START, "decide")
        builder.add_conditional_edges(
            "decide",
            self._after_decide,
            ["run_tool", "decide", "fallback", "write_answer"],
        )
        builder.add_conditional_edges(
            "run_tool",
            self._after_step,
            ["decide", "fallback", "write_answer"],
        )
        builder.add_edge("fallback", "write_answer")
        builder.add_edge("write_answer", END)

        return builder.compile()

    def _after_decide(self, state: AgentState) -> str:
        if state["call"]:
            return "run_tool"

        return self._after_step(state)

    def _after_step(self, state: AgentState) -> str:
        if not state["stop_reason"]:
            return "decide"

        return "write_answer" if state["evidence"] else "fallback"

    # ------------------------------------------------------------------ #
    # Nodes: each one returns only the state fields it changes
    # ------------------------------------------------------------------ #

    def _decide(self, state: AgentState) -> dict:
        """Ask the LLM for the next tool call."""

        step = len(state["trace"]) + 1

        generation = self.llm.generate(
            self._decision_prompt(
                query=state["query"],
                trace=state["trace"],
                evidence=state["evidence"],
                steps_left=state["max_steps"] - step + 1,
            ),
            json_mode=True,
        )

        update = {
            "call": None,
            "prompt_tokens": generation.get("prompt_tokens", 0),
            "completion_tokens": generation.get("completion_tokens", 0),
        }
        call = parse_tool_call(generation.get("answer", ""))

        if call is None:
            update["parse_failures"] = 1
            update["trace"] = [
                trace_step(
                    step,
                    "invalid_output",
                    observation="Output was not a valid tool call.",
                )
            ]

            if state["parse_failures"] + 1 >= MAX_PARSE_FAILURES:
                update["stop_reason"] = "invalid_output"
            elif step >= state["max_steps"]:
                update["stop_reason"] = "step_limit"

        elif call["action"] == "finish":
            update["trace"] = [
                trace_step(step, "finish", thought=call["thought"])
            ]
            update["stop_reason"] = "finished"

        else:
            update["call"] = call

        return update

    def _run_tool(
        self,
        state: AgentState,
        runtime: Runtime[AgentContext],
    ) -> dict:
        """Run the chosen tool and keep any new evidence."""

        call = state["call"]
        step = len(state["trace"]) + 1

        repeated = any(
            item["action"] == call["action"] and item["args"] == call["args"]
            for item in state["trace"]
        )

        if repeated:
            observation = (
                "You already made this exact call. Use a different "
                "tool or arguments, or finish."
            )
            found = []
        else:
            observation, found = runtime.context.toolbox.run(
                call["action"],
                call["args"],
            )

        evidence = self._merge_evidence(state["evidence"], found)

        update = {
            "evidence": evidence,
            "trace": [
                trace_step(
                    step,
                    call["action"],
                    thought=call["thought"],
                    args=call["args"],
                    observation=observation,
                    evidence_added=len(evidence) - len(state["evidence"]),
                )
            ],
        }

        if len(evidence) >= settings.agent_max_evidence:
            update["stop_reason"] = "evidence_limit"
        elif step >= state["max_steps"]:
            update["stop_reason"] = "step_limit"

        return update

    def _fallback(
        self,
        state: AgentState,
        runtime: Runtime[AgentContext],
    ) -> dict:
        """The agent found nothing, so use the normal fused search."""

        try:
            hits = self.fused.search(
                db=runtime.context.db,
                repository_id=runtime.context.repository_id,
                query=state["query"],
                top_k=5,
            )
        except ValueError:
            hits = []

        return {
            "used_fallback": True,
            "evidence": self._merge_evidence(
                state["evidence"],
                [
                    {
                        "path": hit["path"],
                        "start_line": hit["start_line"],
                        "end_line": hit["end_line"],
                        "content": hit.get("content") or "",
                        "source": "fallback_fused_search",
                        "language": hit.get("language"),
                        "symbol": hit.get("symbol"),
                        "chunk_id": hit.get("chunk_id"),
                    }
                    for hit in hits
                ],
            ),
        }

    def _write_answer(self, state: AgentState) -> dict:
        """Write the final answer from the collected evidence."""

        if not state["evidence"]:
            raise ValueError("No relevant code context found")

        generation = self.llm.generate(
            self._answer_prompt(state["query"], state["evidence"])
        )

        return {
            "answer": generation.get("answer", ""),
            "prompt_tokens": generation.get("prompt_tokens", 0),
            "completion_tokens": generation.get("completion_tokens", 0),
        }

    @staticmethod
    def _merge_evidence(store: list[dict], items: list[dict]) -> list[dict]:
        merged = list(store)

        for item in items:
            if len(merged) >= settings.agent_max_evidence:
                break

            duplicate = any(
                line_overlap(existing, item) >= 0.8
                for existing in merged
            )

            if not duplicate:
                merged.append(item)

        return merged

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def answer(
        self,
        db: Session,
        repository_id: int,
        query: str,
        max_steps: int | None = None,
    ) -> dict:
        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        max_steps = max(1, max_steps or settings.agent_max_steps)

        state = self.graph.invoke(
            {
                "query": query,
                "max_steps": max_steps,
                "call": None,
                "trace": [],
                "evidence": [],
                "parse_failures": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "stop_reason": None,
                "used_fallback": False,
                "answer": "",
            },
            context=AgentContext(
                db=db,
                repository_id=repository_id,
                toolbox=self.toolbox_factory(db, repository_id),
            ),
            # Two nodes per agent step, plus fallback, answer and a margin.
            config={"recursion_limit": 2 * max_steps + 5},
        )

        evidence = state["evidence"]
        citation_check = check_citations(state["answer"], len(evidence))

        citations = [
            {
                "id": index,
                "chunk_id": item.get("chunk_id"),
                "path": item["path"],
                "start_line": item["start_line"],
                "end_line": item["end_line"],
                "source": item.get("source"),
            }
            for index, item in enumerate(evidence, start=1)
        ]

        return {
            "answer": state["answer"],
            "citations": citations,
            "retrieved_chunks": len(evidence),
            "prompt_tokens": state["prompt_tokens"],
            "completion_tokens": state["completion_tokens"],
            "estimated_cost_usd": 0.0,
            "cache_hit": False,
            "mode": "agentic",
            "steps": len(state["trace"]),
            "stop_reason": state["stop_reason"],
            "used_fallback": state["used_fallback"],
            "invalid_citations": citation_check["invalid"],
            "trace": [
                {
                    "step": item["step"],
                    "thought": item["thought"],
                    "action": item["action"],
                    "args": item["args"],
                    "evidence_added": item["evidence_added"],
                }
                for item in state["trace"]
            ],
        }
