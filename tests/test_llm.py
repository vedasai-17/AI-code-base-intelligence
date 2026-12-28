import httpx
import pytest

from app.core.config import settings
from app.services import llm as llm_module
from app.services.llm import LLMService


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_gemini_provider_sends_json_mode_and_reads_usage(monkeypatch):
    calls = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.update(url=url, headers=headers, body=json)
        return FakeResponse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": ' {"action": "finish"} '}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 5,
                },
            }
        )

    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_model", "test-model")
    monkeypatch.setattr(llm_module.httpx, "post", fake_post)

    result = LLMService().generate("prompt", json_mode=True)

    assert "models/test-model:generateContent" in calls["url"]
    assert calls["headers"]["x-goog-api-key"] == "test-key"
    assert calls["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert result == {
        "answer": '{"action": "finish"}',
        "prompt_tokens": 12,
        "completion_tokens": 5,
    }


def test_ollama_stays_the_default(monkeypatch):
    calls = {}

    def fake_post(url, json=None, timeout=None):
        calls.update(url=url, body=json)
        return FakeResponse({"response": "ok", "prompt_eval_count": 3, "eval_count": 1})

    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(llm_module.httpx, "post", fake_post)

    result = LLMService().generate("prompt")

    assert calls["url"].endswith("/api/generate")
    assert result["answer"] == "ok"


def _use_gemini(monkeypatch, statuses):
    """Make Gemini answer with each status in turn; return the calls and sleeps."""
    calls, sleeps = [], []

    def fake_post(url, headers=None, json=None, timeout=None):
        status = statuses[len(calls)]
        calls.append(status)
        return httpx.Response(
            status,
            json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(llm_module.httpx, "post", fake_post)
    monkeypatch.setattr(llm_module.time, "sleep", sleeps.append)
    return calls, sleeps


def test_gemini_retries_temporary_errors(monkeypatch):
    calls, sleeps = _use_gemini(monkeypatch, [503, 429, 200])

    assert LLMService().generate("prompt")["answer"] == "ok"
    assert calls == [503, 429, 200]
    assert sleeps == [2, 5]


def test_gemini_does_not_retry_a_bad_key(monkeypatch):
    calls, sleeps = _use_gemini(monkeypatch, [403])

    with pytest.raises(httpx.HTTPStatusError):
        LLMService().generate("prompt")
    assert calls == [403]
    assert sleeps == []


def test_gemini_gives_up_after_the_last_retry(monkeypatch):
    calls, _ = _use_gemini(monkeypatch, [503] * 4)

    with pytest.raises(httpx.HTTPStatusError):
        LLMService().generate("prompt")
    assert len(calls) == 4
