from sqlalchemy import select

from app.models.code_node import CodeNode
from app.services.tree_index import TreeIndexService, build_python_outline
from tests.conftest import AUTH_SERVICE_PY, SECURITY_PY


def test_outline_extracts_functions_with_structural_summaries():
    outline = build_python_outline(SECURITY_PY)

    names = [symbol["name"] for symbol in outline["symbols"]]

    assert names == [
        "hash_password",
        "verify_password",
        "create_access_token",
        "decode_access_token",
    ]

    decode = outline["symbols"][3]
    assert decode["node_type"] == "function"
    assert "def decode_access_token(token)" in decode["summary"]
    assert "Decode and validate a JWT access token" in decode["summary"]
    assert "calls: decode" in decode["summary"]
    assert "JWT and password helpers" in outline["summary"]


def test_outline_nests_methods_under_classes():
    outline = build_python_outline(AUTH_SERVICE_PY)

    auth = outline["symbols"][0]

    assert auth["node_type"] == "class"
    assert auth["children"][0]["name"] == "AuthService.login"
    assert auth["children"][0]["node_type"] == "method"
    assert "verify_password" in auth["children"][0]["summary"]


def test_outline_survives_syntax_errors():
    outline = build_python_outline("def broken(:\n    pass")

    assert outline["symbols"] == []


def test_build_repository_creates_directory_file_symbol_tree(db, repository):
    created = TreeIndexService().build_repository(
        db=db,
        repository_id=repository.id,
        summary_mode="structural",
    )

    nodes = db.scalars(select(CodeNode)).all()
    by_path_type = {(n.path, n.node_type, n.name): n for n in nodes}

    assert created == len(nodes)

    root = next(n for n in nodes if n.node_type == "repository")
    app_dir = by_path_type[("app", "directory", "app")]
    core_dir = by_path_type[("app/core", "directory", "core")]
    security = by_path_type[("app/core/security.py", "file", "security.py")]
    decode = by_path_type[
        ("app/core/security.py", "function", "decode_access_token")
    ]

    assert app_dir.parent_id == root.id
    assert core_dir.parent_id == app_dir.id
    assert security.parent_id == core_dir.id
    assert decode.parent_id == security.id
    assert decode.start_line < decode.end_line
    assert "security.py" in core_dir.summary


def test_build_repository_is_idempotent(db, repository):
    service = TreeIndexService()

    first = service.build_repository(db=db, repository_id=repository.id)
    second = service.build_repository(db=db, repository_id=repository.id)

    assert first == second
    assert len(db.scalars(select(CodeNode)).all()) == second


def test_llm_summary_mode_falls_back_when_llm_fails(db, repository):
    class BrokenLLM:
        def generate(self, prompt, json_mode=False):
            raise ConnectionError("ollama down")

    TreeIndexService(llm=BrokenLLM()).build_repository(
        db=db,
        repository_id=repository.id,
        summary_mode="llm",
    )

    security = db.scalar(
        select(CodeNode).where(
            CodeNode.path == "app/core/security.py",
            CodeNode.node_type == "file",
        )
    )

    assert "JWT and password helpers" in security.summary
