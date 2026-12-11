"""Vectorless tree index.

Builds a navigable tree of the repository (directories -> files -> classes
-> functions) where every node carries a short summary. Retrieval then walks
the tree from the root (see ``vectorless_search.py``) instead of comparing
embedding vectors, so no embedding model or vector database is involved.

Summaries are *structural* by default: built from the AST (signature,
docstring, called functions, imports). That costs nothing at indexing time and
is deterministic. Setting ``TREE_SUMMARY_MODE=llm`` additionally asks the local
LLM for a one-line summary of every file, falling back to the structural
summary if the LLM is unavailable.
"""

import ast
from collections import Counter
from pathlib import PurePosixPath

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.code_file import CodeFile
from app.models.code_node import CodeNode
from app.models.repository import Repository


MAX_SUMMARY_CHARS = 400
MAX_CALLS_IN_SUMMARY = 8


def _first_line(text: str | None) -> str:
    if not text:
        return ""

    for line in text.strip().splitlines():
        line = line.strip()

        if line:
            return line

    return ""


def _clip(text: str) -> str:
    text = " ".join(text.split())

    if len(text) <= MAX_SUMMARY_CHARS:
        return text

    return text[: MAX_SUMMARY_CHARS - 3] + "..."


def _call_names(node: ast.AST) -> list[str]:
    """Names of functions called inside ``node``, most frequent first."""

    counter: Counter[str] = Counter()

    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue

        func = child.func

        if isinstance(func, ast.Name):
            counter[func.id] += 1

        elif isinstance(func, ast.Attribute):
            counter[func.attr] += 1

    return [name for name, _ in counter.most_common(MAX_CALLS_IN_SUMMARY)]


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = [arg.arg for arg in node.args.args]

    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)

    args.extend(arg.arg for arg in node.args.kwonlyargs)

    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"

    return f"{prefix} {node.name}({', '.join(args)})"


def _function_summary(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    parts = [_signature(node)]

    doc = _first_line(ast.get_docstring(node))

    if doc:
        parts.append(doc)

    calls = _call_names(node)

    if calls:
        parts.append("calls: " + ", ".join(calls))

    return _clip(". ".join(parts))


def _class_summary(node: ast.ClassDef) -> str:
    parts = [f"class {node.name}"]

    bases = [ast.unparse(base) for base in node.bases]

    if bases:
        parts[0] += f"({', '.join(bases)})"

    doc = _first_line(ast.get_docstring(node))

    if doc:
        parts.append(doc)

    methods = [
        child.name
        for child in node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    if methods:
        parts.append("methods: " + ", ".join(methods))

    return _clip(". ".join(parts))


def build_python_outline(content: str) -> dict:
    """Parse Python source into a file summary plus nested symbols.

    Returns ``{"summary": str, "symbols": [...]}`` where each symbol is
    ``{"name", "node_type", "start_line", "end_line", "summary", "children"}``.
    Only top-level classes/functions and class methods are kept, which is the
    level a developer navigates at.
    """

    try:
        tree = ast.parse(content)
    except SyntaxError:
        return {
            "summary": _clip(_first_line(content)),
            "symbols": [],
        }

    symbols = []
    imports = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                {
                    "name": f"{node.name}.{child.name}",
                    "node_type": "method",
                    "start_line": child.lineno,
                    "end_line": getattr(child, "end_lineno", child.lineno),
                    "summary": _function_summary(child),
                    "children": [],
                }
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            symbols.append(
                {
                    "name": node.name,
                    "node_type": "class",
                    "start_line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "summary": _class_summary(node),
                    "children": methods,
                }
            )

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(
                {
                    "name": node.name,
                    "node_type": "function",
                    "start_line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "summary": _function_summary(node),
                    "children": [],
                }
            )

        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)

        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    parts = []

    module_doc = _first_line(ast.get_docstring(tree))

    if module_doc:
        parts.append(module_doc)

    if symbols:
        parts.append("defines: " + ", ".join(s["name"] for s in symbols))

    if imports:
        parts.append("imports: " + ", ".join(dict.fromkeys(imports)))

    return {
        "summary": _clip(". ".join(parts)),
        "symbols": symbols,
    }


def build_text_summary(content: str) -> str:
    """Summary for non-Python files: the first few meaningful lines."""

    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ][:3]

    return _clip(" | ".join(lines))


class TreeIndexService:
    def __init__(self, llm=None):
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            from app.services.llm import LLMService

            self._llm = LLMService()

        return self._llm

    def build_repository(
        self,
        db: Session,
        repository_id: int,
        summary_mode: str | None = None,
    ) -> int:
        """(Re)build the tree for one repository. Returns nodes created."""

        summary_mode = summary_mode or settings.tree_summary_mode

        files = db.scalars(
            select(CodeFile)
            .where(CodeFile.repository_id == repository_id)
            .order_by(CodeFile.path)
        ).all()

        if not files:
            raise ValueError("Repository has no ingested files")

        repository = db.get(Repository, repository_id)

        db.execute(
            delete(CodeNode).where(
                CodeNode.repository_id == repository_id
            )
        )

        root = CodeNode(
            repository_id=repository_id,
            node_type="repository",
            name=repository.name if repository else str(repository_id),
            path="",
            depth=0,
            summary="",
        )
        db.add(root)
        db.flush()

        nodes_created = 1
        directories: dict[str, CodeNode] = {"": root}
        directory_children: dict[str, list[str]] = {"": []}

        for code_file in files:
            posix_path = PurePosixPath(code_file.path.replace("\\", "/"))
            directory = str(posix_path.parent)

            if directory == ".":
                directory = ""

            parent = self._ensure_directory(
                db=db,
                repository_id=repository_id,
                directory=directory,
                directories=directories,
                directory_children=directory_children,
            )
            nodes_created += parent["created"]
            parent_node = parent["node"]

            if code_file.language == "py":
                outline = build_python_outline(code_file.content)
            else:
                outline = {
                    "summary": build_text_summary(code_file.content),
                    "symbols": [],
                }

            file_summary = outline["summary"]

            if summary_mode == "llm":
                file_summary = self._llm_file_summary(
                    code_file=code_file,
                    fallback=file_summary,
                )

            line_count = max(len(code_file.content.splitlines()), 1)

            file_node = CodeNode(
                repository_id=repository_id,
                parent_id=parent_node.id,
                code_file_id=code_file.id,
                node_type="file",
                name=posix_path.name,
                path=code_file.path,
                start_line=1,
                end_line=line_count,
                depth=parent_node.depth + 1,
                summary=file_summary,
            )
            db.add(file_node)
            db.flush()
            nodes_created += 1

            directory_children[self._directory_key(parent_node)].append(
                posix_path.name
            )

            nodes_created += self._add_symbols(
                db=db,
                repository_id=repository_id,
                code_file=code_file,
                parent=file_node,
                symbols=outline["symbols"],
            )

        for key, node in directories.items():
            children = directory_children.get(key, [])
            node.summary = _clip(
                "contains: " + ", ".join(children)
            ) if children else ""

        db.commit()

        return nodes_created

    def _directory_key(self, node: CodeNode) -> str:
        return node.path

    def _ensure_directory(
        self,
        db: Session,
        repository_id: int,
        directory: str,
        directories: dict[str, CodeNode],
        directory_children: dict[str, list[str]],
    ) -> dict:
        if directory in directories:
            return {"node": directories[directory], "created": 0}

        parts = PurePosixPath(directory).parts
        created = 0
        current = ""

        for part in parts:
            parent_key = current
            current = f"{current}/{part}" if current else part

            if current in directories:
                continue

            parent = directories[parent_key]

            node = CodeNode(
                repository_id=repository_id,
                parent_id=parent.id,
                node_type="directory",
                name=part,
                path=current,
                depth=parent.depth + 1,
                summary="",
            )
            db.add(node)
            db.flush()

            directories[current] = node
            directory_children[current] = []
            directory_children[parent_key].append(part + "/")
            created += 1

        return {"node": directories[directory], "created": created}

    def _add_symbols(
        self,
        db: Session,
        repository_id: int,
        code_file: CodeFile,
        parent: CodeNode,
        symbols: list[dict],
    ) -> int:
        created = 0

        for symbol in symbols:
            node = CodeNode(
                repository_id=repository_id,
                parent_id=parent.id,
                code_file_id=code_file.id,
                node_type=symbol["node_type"],
                name=symbol["name"],
                path=code_file.path,
                start_line=symbol["start_line"],
                end_line=symbol["end_line"],
                depth=parent.depth + 1,
                summary=symbol["summary"],
            )
            db.add(node)
            db.flush()
            created += 1

            created += self._add_symbols(
                db=db,
                repository_id=repository_id,
                code_file=code_file,
                parent=node,
                symbols=symbol["children"],
            )

        return created

    def _llm_file_summary(
        self,
        code_file: CodeFile,
        fallback: str,
    ) -> str:
        prompt = (
            "Summarize what this source file does in ONE sentence "
            "(max 30 words). Mention the main responsibilities.\n\n"
            f"FILE: {code_file.path}\n\n"
            f"{code_file.content[:4000]}\n\nSUMMARY:"
        )

        try:
            summary = self.llm.generate(prompt)["answer"]
        except Exception:
            return fallback

        summary = _first_line(summary)

        if not summary:
            return fallback

        return _clip(f"{summary} ({fallback})" if fallback else summary)
