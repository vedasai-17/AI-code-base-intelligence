"""Decide whether a question needs the agent or the fast RAG path.

The agent costs several LLM calls, so only questions that usually need more
than one retrieval hop are sent to it. The rules are cheap and deterministic
(no LLM call), which keeps simple questions as fast as before.
"""

import re


MULTI_HOP_PATTERNS = [
    r"\bend[- ]to[- ]end\b",
    r"\bflow\b",
    r"\btrace\b",
    r"\bstep[- ]by[- ]step\b",
    r"\bwhat happens (when|after|if)\b",
    r"\bcall(s|ed)? (chain|graph|path)\b",
    r"\bwho calls\b",
    r"\bwhere .* (used|called)\b",
    r"\bhow (do|does|is|are) .* (connect|interact|relate|work together)\b",
    r"\b(between|across) .* and\b",
    r"\bwhy\b",
    r"\bcompare\b",
    r"\bdifference\b",
    r"\blifecycle\b",
    r"\bpipeline\b",
]

IDENTIFIER = re.compile(
    r"\b[a-z]+(?:_[a-z0-9]+)+\b"      # snake_case
    r"|\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b"  # CamelCase
)


class QueryRouter:
    def route(self, query: str) -> dict:
        text = query.strip()
        lowered = text.lower()

        for pattern in MULTI_HOP_PATTERNS:
            if re.search(pattern, lowered):
                return {
                    "route": "agentic",
                    "reason": f"multi-hop cue matched: {pattern}",
                }

        identifiers = IDENTIFIER.findall(text)

        if len(identifiers) >= 2:
            return {
                "route": "agentic",
                "reason": "mentions several code identifiers",
            }

        if len(text.split()) > 25:
            return {
                "route": "agentic",
                "reason": "long, multi-part question",
            }

        return {
            "route": "fast",
            "reason": (
                "single identifier lookup"
                if identifiers
                else "single-hop question"
            ),
        }
