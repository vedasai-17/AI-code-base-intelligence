"""Agentic RAG: the LLM decides what to retrieve, step by step.

    question
       v
    +---------------- loop (max AGENT_MAX_STEPS) -----------------+
    | LLM picks ONE tool as JSON:                                  |
    |   search_code | tree_search | find_symbol | read_code |      |
    |   list_dir | finish                                          |
    | run tool -> observation + evidence                           |
    | stop on "finish", step limit, or repeated bad output         |
    +--------------------------------------------------------------+
       v
    synthesis: answer ONLY from collected evidence, with [n] citations
       v
    citation check: every [n] must point to collected evidence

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
import re

from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.agent.tools import TOOL_SPECS, AgentToolbox
from app.services.fusion import line_overlap


logger = logging.getLogger(__name__)

MAX_PARSE_FAILURES = 2
OBSERVATION_CHARS = 1500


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
    # Loop
    # ------------------------------------------------------------------ #

    def _add_evidence(self, store: list[dict], items: list[dict]) -> int:
        added = 0

        for item in items:
            if len(store) >= settings.agent_max_evidence:
                break

            duplicate = any(
                line_overlap(existing, item) >= 0.8
                for existing in store
            )

            if not duplicate:
                store.append(item)
                added += 1

        return added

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

        max_steps = max_steps or settings.agent_max_steps
        toolbox = self.toolbox_factory(db, repository_id)

        trace: list[dict] = []
        evidence: list[dict] = []
        seen_calls: set[str] = set()
        parse_failures = 0
        prompt_tokens = 0
        completion_tokens = 0
        stop_reason = "step_limit"

        for step in range(1, max_steps + 1):
            prompt = self._decision_prompt(
                query=query,
                trace=trace,
                evidence=evidence,
                steps_left=max_steps - step + 1,
            )

            generation = self.llm.generate(prompt, json_mode=True)
            prompt_tokens += generation.get("prompt_tokens", 0)
            completion_tokens += generation.get("completion_tokens", 0)

            call = parse_tool_call(generation.get("answer", ""))

            if call is None:
                parse_failures += 1
                trace.append(
                    {
                        "step": step,
                        "thought": "",
                        "action": "invalid_output",
                        "args": {},
                        "observation": "Output was not a valid tool call.",
                        "evidence_added": 0,
                    }
                )

                if parse_failures >= MAX_PARSE_FAILURES:
                    stop_reason = "invalid_output"
                    break

                continue

            if call["action"] == "finish":
                trace.append(
                    {
                        "step": step,
                        "thought": call["thought"],
                        "action": "finish",
                        "args": {},
                        "observation": "",
                        "evidence_added": 0,
                    }
                )
                stop_reason = "finished"
                break

            signature = json.dumps(
                [call["action"], call["args"]],
                sort_keys=True,
            )

            if signature in seen_calls:
                observation = (
                    "You already made this exact call. Use a different "
                    "tool or arguments, or finish."
                )
                found = []
            else:
                seen_calls.add(signature)
                observation, found = toolbox.run(
                    call["action"],
                    call["args"],
                )

            added = self._add_evidence(evidence, found)

            trace.append(
                {
                    "step": step,
                    "thought": call["thought"],
                    "action": call["action"],
                    "args": call["args"],
                    "observation": observation,
                    "evidence_added": added,
                }
            )

            if len(evidence) >= settings.agent_max_evidence:
                stop_reason = "evidence_limit"
                break

        used_fallback = False

        if not evidence:
            used_fallback = True

            try:
                fallback = self.fused.search(
                    db=db,
                    repository_id=repository_id,
                    query=query,
                    top_k=5,
                )
            except ValueError:
                fallback = []

            self._add_evidence(
                evidence,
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
                    for hit in fallback
                ],
            )

        if not evidence:
            raise ValueError("No relevant code context found")

        generation = self.llm.generate(
            self._answer_prompt(query, evidence)
        )
        prompt_tokens += generation.get("prompt_tokens", 0)
        completion_tokens += generation.get("completion_tokens", 0)

        answer = generation.get("answer", "")
        citation_check = check_citations(answer, len(evidence))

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
            "answer": answer,
            "citations": citations,
            "retrieved_chunks": len(evidence),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_usd": 0.0,
            "cache_hit": False,
            "mode": "agentic",
            "steps": len(trace),
            "stop_reason": stop_reason,
            "used_fallback": used_fallback,
            "invalid_citations": citation_check["invalid"],
            "trace": [
                {
                    "step": item["step"],
                    "thought": item["thought"],
                    "action": item["action"],
                    "args": item["args"],
                    "evidence_added": item["evidence_added"],
                }
                for item in trace
            ],
        }
