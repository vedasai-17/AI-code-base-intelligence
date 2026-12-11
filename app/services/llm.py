import httpx

from app.core.config import settings


class LLMService:
    def generate(
        self,
        prompt: str,
        json_mode: bool = False,
    ) -> dict:
        """Call the local Ollama model.

        ``json_mode=True`` asks Ollama to constrain the output to valid JSON
        (``"format": "json"``). The agent and the LLM tree navigator use it
        so a small local model returns parseable tool calls.
        """

        payload = {
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
            },
        }

        if json_mode:
            payload["format"] = "json"

        response = httpx.post(
            f"{settings.ollama_url}/api/generate",
            json=payload,
            timeout=settings.llm_timeout_seconds,
        )

        response.raise_for_status()

        data = response.json()

        return {
            "answer": data.get("response", "").strip(),
            "prompt_tokens": data.get(
                "prompt_eval_count",
                0,
            ),
            "completion_tokens": data.get(
                "eval_count",
                0,
            ),
        }