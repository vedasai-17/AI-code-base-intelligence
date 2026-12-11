"""Vectorless retrieval: navigate the repository tree instead of a vector index.

The search starts at the repository root and walks down the tree built by
``TreeIndexService`` (directories -> files -> classes -> functions). At every
level it scores the children and keeps the best ``beam_width`` branches, the
same way a developer would open ``app/`` then ``core/`` then ``security.py``.

Two navigation modes:

* ``lexical`` (default): children are scored by identifier-aware term overlap,
  IDF-weighted across the repository, using both the node's own text and the
  text of everything below it. Fast, deterministic, no model needed.
* ``llm``: at each level the local LLM is shown the children (name + summary)
  and picks the most promising ones. Falls back to lexical scoring if the LLM
  call or its JSON output fails.

Results come back in the same shape as the other retrievers, plus a ``trail``
showing the path the search took, which makes every hit explainable.
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.code_file import CodeFile
from app.models.code_node import CodeNode


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "code", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "of", "on", "or",
    "the", "this", "to", "used", "uses", "what", "when", "where", "which",
    "who", "why", "with", "work", "works", "app", "py",
}

NODE_TYPE_WEIGHT = {
    "function": 1.0,
    "method": 1.0,
    "class": 0.95,
    "file": 0.9,
    "directory": 0.6,
    "repository": 0.0,
}


def _stem(word: str) -> str:
    if word.endswith("ss"):  # access, class, process
        return word

    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break

    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]

    return word


def tokenize(text: str) -> list[str]:
    """Identifier-aware tokens.

    ``decode_access_token`` -> decode_access_token, decod, access, token
    ``RerankedSearchService`` -> rerankedsearchservice, rerank, search, servic
    """

    tokens: list[str] = []

    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text):
        parts = [
            part
            for piece in raw.split("_")
            for part in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", piece)
        ]

        lowered = raw.lower()

        if len(parts) > 1 and lowered not in STOPWORDS:
            tokens.append(lowered)

        for part in parts or [raw]:
            part = part.lower()

            if part in STOPWORDS or len(part) < 2:
                continue

            tokens.append(_stem(part))

    return tokens


@dataclass
class TreeNode:
    id: int
    parent_id: int | None
    node_type: str
    name: str
    path: str
    start_line: int | None
    end_line: int | None
    summary: str
    code_file_id: int | None = None
    children: list["TreeNode"] = field(default_factory=list)
    own_terms: Counter = field(default_factory=Counter)
    subtree_terms: Counter = field(default_factory=Counter)

    @property
    def label(self) -> str:
        if self.node_type in ("function", "method", "class"):
            return f"{self.path}::{self.name}"

        return self.path or self.name


class TreeNavigator:
    """Beam search over an in-memory tree. Pure Python, no database."""

    def __init__(
        self,
        nodes: list[TreeNode],
        beam_width: int = 3,
        max_depth: int = 12,
    ):
        self.nodes = {node.id: node for node in nodes}
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.root = None

        for node in nodes:
            node.children = []

        for node in nodes:
            if node.parent_id is None:
                self.root = node
            elif node.parent_id in self.nodes:
                self.nodes[node.parent_id].children.append(node)

        if self.root is None:
            raise ValueError("Tree has no root node")

        for node in nodes:
            node.own_terms = Counter(
                tokenize(f"{node.name} {node.path}")
                + tokenize(node.summary)
            )

        self._fill_subtree_terms(self.root)

        document_count = max(len(nodes), 1)
        document_frequency: Counter = Counter()

        for node in nodes:
            document_frequency.update(set(node.own_terms))

        self.idf = {
            term: math.log(1 + (document_count - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def _fill_subtree_terms(self, node: TreeNode) -> Counter:
        terms = Counter(node.own_terms)

        for child in node.children:
            terms.update(self._fill_subtree_terms(child))

        node.subtree_terms = terms

        return terms

    def expand_query(self, query_terms: list[str]) -> dict[str, float]:
        """Query terms with weights, plus abbreviation matches.

        Code abbreviates a lot (``auth`` for authentication, ``config``,
        ``repo``). A repository term that is a prefix of a query term, or the
        other way round (shorter side >= 4 chars), is added at half weight.
        """

        weights = {term: 1.0 for term in query_terms}

        for term in set(query_terms):
            for vocab in self.idf:
                if vocab == term or vocab in weights:
                    continue

                shorter, longer = sorted((term, vocab), key=len)

                if len(shorter) >= 4 and longer.startswith(shorter):
                    weights[vocab] = 0.5

        return weights

    def score(self, node: TreeNode, query_terms) -> float:
        """How promising is this node (and everything under it)?

        ``query_terms`` is a list of terms or a ``{term: weight}`` dict.
        """

        if not query_terms:
            return 0.0

        if not isinstance(query_terms, dict):
            query_terms = {term: 1.0 for term in query_terms}

        own = 0.0
        below = 0.0

        for term, weight in query_terms.items():
            idf = self.idf.get(term, 0.0) * weight

            if node.own_terms.get(term):
                own += idf * (1 + math.log(node.own_terms[term]))

            if node.subtree_terms.get(term):
                below += idf * min(1.0, math.log(1 + node.subtree_terms[term]))

        return own + 0.5 * below

    def search(
        self,
        query: str,
        top_k: int = 5,
        chooser=None,
    ) -> list[dict]:
        """Walk the tree; return the best leaves with their trails.

        ``chooser(query, candidates) -> list[TreeNode]`` can replace the
        lexical choice at each level (used for LLM navigation).
        """

        query_terms = self.expand_query(tokenize(query))

        frontier = [(self.root, 0.0, [])]
        found: dict[int, dict] = {}
        depth = 0

        while frontier and depth < self.max_depth:
            depth += 1
            candidates = []

            for parent, parent_score, trail in frontier:
                for child in parent.children:
                    child_score = (
                        self.score(child, query_terms)
                        + 0.3 * parent_score
                    )
                    candidates.append(
                        (child, child_score, trail + [child.label])
                    )

            if not candidates:
                break

            candidates.sort(key=lambda item: item[1], reverse=True)

            chosen = None

            if chooser is not None:
                try:
                    picked = chooser(query, [c[0] for c in candidates])
                    picked_ids = [node.id for node in picked]
                    by_id = {c[0].id: c for c in candidates}
                    chosen = [
                        by_id[node_id]
                        for node_id in picked_ids
                        if node_id in by_id
                    ][: self.beam_width]
                except Exception:
                    chosen = None

            if not chosen:
                chosen = [
                    candidate
                    for candidate in candidates[: self.beam_width]
                    if candidate[1] > 0
                ]

            frontier = []

            for node, node_score, trail in chosen:
                weight = NODE_TYPE_WEIGHT.get(node.node_type, 0.5)

                if node.node_type in ("file", "class", "function", "method"):
                    existing = found.get(node.id)
                    result_score = node_score * weight

                    if existing is None or existing["score"] < result_score:
                        found[node.id] = {
                            "node": node,
                            "score": result_score,
                            "trail": trail,
                        }

                if node.children:
                    frontier.append((node, node_score, trail))

        ranked = sorted(
            found.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        return ranked[:top_k]


def nodes_from_models(rows: list[CodeNode]) -> list[TreeNode]:
    return [
        TreeNode(
            id=row.id,
            parent_id=row.parent_id,
            node_type=row.node_type,
            name=row.name,
            path=row.path,
            start_line=row.start_line,
            end_line=row.end_line,
            summary=row.summary or "",
            code_file_id=row.code_file_id,
        )
        for row in rows
    ]


class LLMChooser:
    """Let the local LLM pick which branches to open at each tree level."""

    def __init__(self, llm, beam_width: int, max_candidates: int = 25):
        self.llm = llm
        self.beam_width = beam_width
        self.max_candidates = max_candidates

    def __call__(self, query: str, candidates: list[TreeNode]) -> list[TreeNode]:
        shown = candidates[: self.max_candidates]

        listing = "\n".join(
            f"{index}. [{node.node_type}] {node.label} - {node.summary[:160]}"
            for index, node in enumerate(shown)
        )

        prompt = (
            "You are navigating a code repository to answer a question.\n"
            f"Pick up to {self.beam_width} entries most likely to contain "
            "the answer.\n"
            'Reply ONLY with JSON like {"choices": [0, 3]}.\n\n'
            f"QUESTION: {query}\n\nENTRIES:\n{listing}\n"
        )

        raw = self.llm.generate(prompt, json_mode=True)["answer"]
        choices = json.loads(raw).get("choices", [])

        return [
            shown[int(index)]
            for index in choices
            if str(index).lstrip("-").isdigit()
            and 0 <= int(index) < len(shown)
        ]


class VectorlessSearchService:
    def __init__(self, llm=None):
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            from app.services.llm import LLMService

            self._llm = LLMService()

        return self._llm

    def search(
        self,
        db: Session,
        repository_id: int,
        query: str,
        top_k: int = 5,
        navigation: str | None = None,
    ) -> list[dict]:
        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        rows = db.scalars(
            select(CodeNode).where(
                CodeNode.repository_id == repository_id
            )
        ).all()

        if not rows:
            raise ValueError(
                "Repository has no tree index. Build it first "
                "(POST /tree-index/build or the indexing job)."
            )

        navigator = TreeNavigator(
            nodes_from_models(rows),
            beam_width=settings.tree_beam_width,
        )

        navigation = navigation or settings.tree_navigation_mode
        chooser = None

        if navigation == "llm":
            chooser = LLMChooser(
                llm=self.llm,
                beam_width=settings.tree_beam_width,
            )

        hits = navigator.search(
            query=query,
            top_k=top_k,
            chooser=chooser,
        )

        file_ids = {
            hit["node"].code_file_id
            for hit in hits
            if hit["node"].code_file_id is not None
        }

        files = {
            code_file.id: code_file
            for code_file in db.scalars(
                select(CodeFile).where(CodeFile.id.in_(file_ids))
            ).all()
        } if file_ids else {}

        results = []

        for hit in hits:
            node = hit["node"]
            code_file = files.get(node.code_file_id)

            if code_file is None:
                continue

            lines = code_file.content.splitlines()
            start = node.start_line or 1
            end = node.end_line or len(lines)

            results.append(
                {
                    "chunk_id": None,
                    "node_id": node.id,
                    "node_type": node.node_type,
                    "symbol": node.name if node.node_type != "file" else None,
                    "path": code_file.path,
                    "language": code_file.language,
                    "start_line": start,
                    "end_line": end,
                    "content": "\n".join(lines[start - 1:end]),
                    "score": float(hit["score"]),
                    "trail": hit["trail"],
                    "source": "vectorless",
                }
            )

        return results
