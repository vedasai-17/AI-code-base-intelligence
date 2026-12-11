import json

import pytest

from app.models.code_symbol import CodeSymbol
from app.services.agent.agent import (
    AgenticRAGService,
    check_citations,
    parse_tool_call,
)
from app.services.agent.tools import AgentToolbox
from app.services.metadata_extraction import MetadataExtractionService
from app.services.tree_index import TreeIndexService


class ScriptedLLM:
    """Returns pre-written outputs: tool calls first, then the final answer."""

    def __init__(self, decisions, answer="Login checks the password [1] then issues a JWT [2]."):
        self.decisions = list(decisions)
        self.answer = answer
        self.prompts = []

    def generate(self, prompt, json_mode=False):
        self.prompts.append((prompt, json_mode))

        if json_mode:
            raw = self.decisions.pop(0) if self.decisions else '{"action": "finish"}'
            return {"answer": raw, "prompt_tokens": 10, "completion_tokens": 5}

        return {"answer": self.answer, "prompt_tokens": 100, "completion_tokens": 20}


class NoVectorSearch:
    def search(self, **kwargs):
        raise ConnectionError("pinecone not configured in tests")


def call(action, **args):
    return json.dumps({"thought": "t", "action": action, "args": args})


@pytest.fixture()
def indexed(db, repository):
    MetadataExtractionService().extract_repository(db=db, repository_id=repository.id)
    TreeIndexService().build_repository(db=db, repository_id=repository.id)
    return repository


def make_service(llm, fused=None):
    return AgenticRAGService(
        llm=llm,
        fused_search=fused,
        toolbox_factory=lambda db, repo_id: AgentToolbox(
            db, repo_id, vector_search=NoVectorSearch()
        ),
    )


def test_parse_tool_call_handles_noise_and_rejects_unknown_tools():
    assert parse_tool_call('sure! {"action": "find_symbol", "args": {"name": "x"}}')["action"] == "find_symbol"
    assert parse_tool_call('{"action": "rm_rf", "args": {}}') is None
    assert parse_tool_call("not json") is None
    assert parse_tool_call('{"action": "finish", "args": "bad"}')["args"] == {}


def test_check_citations():
    result = check_citations("A [1] and B [3] and C [9]", evidence_count=3)

    assert result == {"cited": [1, 3], "invalid": [9]}


def test_agent_multi_hop_across_files(db, indexed):
    llm = ScriptedLLM(
        [
            call("tree_search", query="user login"),
            call("find_symbol", name="verify_password"),
            call("find_symbol", name="create_access_token"),
            call("finish"),
        ]
    )

    result = make_service(llm).answer(db=db, repository_id=indexed.id, query="How does login work?")

    actions = [step["action"] for step in result["trace"]]
    paths = {c["path"] for c in result["citations"]}

    assert actions == ["tree_search", "find_symbol", "find_symbol", "finish"]
    assert result["stop_reason"] == "finished"
    assert {"app/services/auth.py", "app/core/security.py"} <= paths
    assert result["mode"] == "agentic"
    assert result["invalid_citations"] == []
    assert result["used_fallback"] is False
    # the final answer prompt is a separate, non-JSON call
    assert llm.prompts[-1][1] is False


def test_agent_search_code_falls_back_to_bm25(db, indexed):
    from app.services.chunking import ChunkingService

    ChunkingService().chunk_repository(db=db, repository_id=indexed.id)

    llm = ScriptedLLM([call("search_code", query="redis cache ttl"), call("finish")])

    result = make_service(llm).answer(db=db, repository_id=indexed.id, query="How is caching done?")

    assert result["citations"]
    assert result["citations"][0]["source"] == "search_code"


def test_agent_blocks_repeated_calls(db, indexed):
    same = call("find_symbol", name="hash_password")
    llm = ScriptedLLM([same, same, call("finish")])

    result = make_service(llm).answer(db=db, repository_id=indexed.id, query="hashing?")

    assert result["trace"][1]["evidence_added"] == 0
    assert "already made this exact call" in llm.prompts[2][0]


def test_agent_falls_back_to_fused_search_after_bad_output(db, indexed):
    class FakeFused:
        def search(self, **kwargs):
            return [{"path": "app/core/security.py", "start_line": 1, "end_line": 5,
                     "content": "x", "chunk_id": None}]

    llm = ScriptedLLM(["garbage", "still garbage"])

    result = make_service(llm, fused=FakeFused()).answer(
        db=db, repository_id=indexed.id, query="anything"
    )

    assert result["stop_reason"] == "invalid_output"
    assert result["used_fallback"] is True
    assert result["citations"][0]["source"] == "fallback_fused_search"


def test_agent_respects_step_limit(db, indexed):
    llm = ScriptedLLM([call("find_symbol", name="hash_password"),
                       call("find_symbol", name="verify_password"),
                       call("find_symbol", name="login")])

    result = make_service(llm).answer(db=db, repository_id=indexed.id, query="q", max_steps=2)

    assert result["steps"] == 2
    assert result["stop_reason"] == "step_limit"
    assert [s["args"]["name"] for s in result["trace"]] == ["hash_password", "verify_password"]


def test_toolbox_read_code_and_list_dir(db, indexed):
    toolbox = AgentToolbox(db, indexed.id, vector_search=NoVectorSearch())

    observation, evidence = toolbox.run("read_code", {"path": "app/core/security.py", "start_line": 21, "end_line": 23})
    assert evidence[0]["start_line"] == 21
    assert "21: def decode_access_token(token):" in observation

    observation, _ = toolbox.run("list_dir", {"path": "app"})
    assert observation.splitlines() == ["core/", "services/"]

    observation, evidence = toolbox.run("read_code", {"path": "missing.py"})
    assert evidence == [] and "not found" in observation

    observation, _ = toolbox.run("find_symbol", {"wrong_arg": 1})
    assert "Bad arguments" in observation


def test_find_symbol_prefers_exact_match(db, indexed):
    assert db.query(CodeSymbol).count() > 0

    toolbox = AgentToolbox(db, indexed.id, vector_search=NoVectorSearch())
    _, evidence = toolbox.run("find_symbol", {"name": "AuthService.login"})

    assert evidence[0]["symbol"] == "login"
    assert evidence[0]["path"] == "app/services/auth.py"
