import pytest

from app.services.agent.router import QueryRouter


@pytest.mark.parametrize(
    "query",
    [
        "How does login work end to end?",
        "Trace what happens when a repository is indexed",
        "What happens when the cache misses?",
        "Where is decode_access_token used?",
        "How do verify_password and create_access_token work together?",
        "Why does hybrid search use RRF?",
    ],
)
def test_multi_hop_questions_go_to_agent(query):
    assert QueryRouter().route(query)["route"] == "agentic"


@pytest.mark.parametrize(
    "query",
    [
        "Where is decode_access_token?",
        "How are passwords hashed?",
        "What does CacheService do?",
    ],
)
def test_simple_questions_stay_fast(query):
    assert QueryRouter().route(query)["route"] == "fast"
