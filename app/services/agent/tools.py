"""Tools the agent can call. Each one wraps retrieval the project already has.

| tool         | backed by                                         |
|--------------|---------------------------------------------------|
| search_code  | vector side: BM25 + Pinecone hybrid, reranked     |
| tree_search  | vectorless side: tree navigation over code_nodes  |
| find_symbol  | AST symbol table (code_symbols)                   |
| read_code    | exact lines from code_files                       |
| list_dir     | file paths from code_files                        |

Every tool returns ``(observation_text, evidence_list)``. The observation is
what the LLM reads; evidence items are what the final answer may cite.
All tools are read-only and scoped to one repository.
"""

import logging
from pathlib import PurePosixPath

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.code_file import CodeFile
from app.models.code_symbol import CodeSymbol


logger = logging.getLogger(__name__)

PREVIEW_LINES = 12

TOOL_SPECS = {
    "search_code": {
        "args": {"query": "str"},
        "use": "meaning-based search (vector + keyword). Good for concepts "
               "and behaviour, e.g. 'retry failed requests'.",
    },
    "tree_search": {
        "args": {"query": "str"},
        "use": "vectorless search: walks folders -> files -> functions. Good "
               "for 'where is X handled / which module does Y'.",
    },
    "find_symbol": {
        "args": {"name": "str"},
        "use": "exact lookup of a function/class by name, e.g. "
               "'verify_password'. Use when you know an identifier.",
    },
    "read_code": {
        "args": {"path": "str", "start_line": "int", "end_line": "int"},
        "use": "read exact lines of a file to follow a call or see details.",
    },
    "list_dir": {
        "args": {"path": "str"},
        "use": "list files and folders under a path ('' for the root).",
    },
    "finish": {
        "args": {},
        "use": "stop searching when the evidence is enough to answer.",
    },
}


def _norm(path: str) -> str:
    return (path or "").replace("\\", "/").strip().strip("/")


def _preview(content: str) -> str:
    lines = (content or "").splitlines()
    shown = "\n".join(lines[:PREVIEW_LINES])

    if len(lines) > PREVIEW_LINES:
        shown += f"\n... ({len(lines) - PREVIEW_LINES} more lines)"

    return shown


def _evidence(
    path: str,
    start_line: int,
    end_line: int,
    content: str,
    source: str,
    language: str | None = None,
    symbol: str | None = None,
    chunk_id: int | None = None,
) -> dict:
    return {
        "path": path,
        "start_line": start_line,
        "end_line": end_line,
        "content": content,
        "source": source,
        "language": language,
        "symbol": symbol,
        "chunk_id": chunk_id,
    }


class AgentToolbox:
    def __init__(
        self,
        db: Session,
        repository_id: int,
        vector_search=None,
        bm25_search=None,
        vectorless_search=None,
        results_per_search: int = 3,
    ):
        self.db = db
        self.repository_id = repository_id
        self._vector = vector_search
        self._bm25 = bm25_search
        self._vectorless = vectorless_search
        self.results_per_search = results_per_search

    @property
    def vector(self):
        if self._vector is None:
            from app.services.reranked_search import RerankedSearchService

            self._vector = RerankedSearchService()

        return self._vector

    @property
    def bm25(self):
        if self._bm25 is None:
            from app.services.bm25_search import BM25SearchService

            self._bm25 = BM25SearchService()

        return self._bm25

    @property
    def vectorless(self):
        if self._vectorless is None:
            from app.services.vectorless_search import (
                VectorlessSearchService,
            )

            self._vectorless = VectorlessSearchService()

        return self._vectorless

    def run(self, action: str, args: dict) -> tuple[str, list[dict]]:
        handler = getattr(self, f"tool_{action}", None)

        if handler is None or action == "finish":
            return (f"Unknown tool '{action}'.", [])

        try:
            return handler(**(args or {}))
        except TypeError as exc:
            return (f"Bad arguments for {action}: {exc}", [])
        except ValueError as exc:
            return (f"{action} failed: {exc}", [])

    def _format_hits(self, hits: list[dict], source: str) -> tuple[str, list[dict]]:
        if not hits:
            return ("No results.", [])

        evidence = []
        lines = []

        for hit in hits[: self.results_per_search]:
            item = _evidence(
                path=hit["path"],
                start_line=hit["start_line"],
                end_line=hit["end_line"],
                content=hit.get("content") or "",
                source=source,
                language=hit.get("language"),
                symbol=hit.get("symbol"),
                chunk_id=hit.get("chunk_id"),
            )
            evidence.append(item)

            label = f"{item['path']}:{item['start_line']}-{item['end_line']}"

            if hit.get("trail"):
                label += "  (via " + " > ".join(hit["trail"]) + ")"

            lines.append(f"{label}\n{_preview(item['content'])}")

        return ("\n\n".join(lines), evidence)

    def tool_search_code(self, query: str) -> tuple[str, list[dict]]:
        try:
            hits = self.vector.search(
                db=self.db,
                repository_id=self.repository_id,
                query=query,
                top_k=self.results_per_search,
            )
        except ValueError:
            raise
        except Exception as exc:  # vector side unavailable
            logger.warning("search_code falling back to BM25: %s", exc)
            hits = self.bm25.search(
                db=self.db,
                repository_id=self.repository_id,
                query=query,
                top_k=self.results_per_search,
            )

        return self._format_hits(hits, source="search_code")

    def tool_tree_search(self, query: str) -> tuple[str, list[dict]]:
        hits = self.vectorless.search(
            db=self.db,
            repository_id=self.repository_id,
            query=query,
            top_k=self.results_per_search,
        )

        return self._format_hits(hits, source="tree_search")

    def tool_find_symbol(self, name: str) -> tuple[str, list[dict]]:
        name = (name or "").strip().split(".")[-1].split("(")[0]

        if not name:
            raise ValueError("name is required")

        rows = self.db.execute(
            select(CodeSymbol, CodeFile)
            .join(CodeFile, CodeSymbol.code_file_id == CodeFile.id)
            .where(
                CodeFile.repository_id == self.repository_id,
                CodeSymbol.symbol_type != "import",
                CodeSymbol.name.ilike(f"%{name}%"),
            )
            .limit(20)
        ).all()

        if not rows:
            return (f"No symbol matching '{name}'.", [])

        # Exact name matches first, then shorter names.
        rows = sorted(
            rows,
            key=lambda row: (row[0].name.lower() != name.lower(), len(row[0].name)),
        )

        hits = []

        for symbol, code_file in rows[: self.results_per_search]:
            lines = code_file.content.splitlines()
            start = symbol.start_line or 1
            end = symbol.end_line or start

            hits.append(
                {
                    "path": code_file.path,
                    "language": code_file.language,
                    "start_line": start,
                    "end_line": end,
                    "content": "\n".join(lines[start - 1:end]),
                    "symbol": symbol.name,
                }
            )

        return self._format_hits(hits, source="find_symbol")

    def tool_read_code(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> tuple[str, list[dict]]:
        wanted = _norm(path)

        files = self.db.scalars(
            select(CodeFile).where(
                CodeFile.repository_id == self.repository_id
            )
        ).all()

        code_file = next(
            (f for f in files if _norm(f.path) == wanted),
            None,
        ) or next(
            (f for f in files if _norm(f.path).endswith("/" + wanted)),
            None,
        )

        if code_file is None:
            return (f"File '{path}' not found.", [])

        lines = code_file.content.splitlines()
        start = max(1, int(start_line or 1))
        limit = settings.agent_read_max_lines
        end = int(end_line) if end_line else start + limit - 1
        end = min(end, start + limit - 1, max(len(lines), 1))

        if start > len(lines):
            return (f"{code_file.path} has only {len(lines)} lines.", [])

        content = "\n".join(lines[start - 1:end])

        evidence = _evidence(
            path=code_file.path,
            start_line=start,
            end_line=end,
            content=content,
            source="read_code",
            language=code_file.language,
        )

        numbered = "\n".join(
            f"{start + offset}: {line}"
            for offset, line in enumerate(lines[start - 1:end])
        )

        return (f"{code_file.path}:{start}-{end}\n{numbered}", [evidence])

    def tool_list_dir(self, path: str = "") -> tuple[str, list[dict]]:
        prefix = _norm(path)

        paths = self.db.scalars(
            select(CodeFile.path).where(
                CodeFile.repository_id == self.repository_id
            )
        ).all()

        entries = set()

        for file_path in paths:
            file_path = _norm(file_path)

            if prefix and not file_path.startswith(prefix + "/"):
                continue

            rest = file_path[len(prefix) + 1:] if prefix else file_path
            first = PurePosixPath(rest).parts[0]
            entries.add(first + "/" if "/" in rest else first)

        if not entries:
            return (f"Nothing under '{path}'.", [])

        return ("\n".join(sorted(entries)), [])
