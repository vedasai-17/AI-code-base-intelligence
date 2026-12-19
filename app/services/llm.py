import httpx

from app.core.config import settings


GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent"
)


class LLMService:
    def generate(
        self,
        prompt: str,
        json_mode: bool = False,
    ) -> dict:
        """Call the configured LLM (``LLM_PROVIDER``: ollama or gemini).

        ``json_mode=True`` asks the model to return valid JSON. The agent and
        the LLM tree navigator use it so tool calls are always parseable.
        """

        if settings.llm_provider.lower() == "gemini":
            return self._generate_gemini(prompt, json_mode)

        return self._generate_ollama(prompt, json_mode)

    def _generate_ollama(
        self,
        prompt: str,
        json_mode: bool,
    ) -> dict:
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

    def _generate_gemini(
        self,
        prompt: str,
        json_mode: bool,
    ) -> dict:
        if not settings.gemini_api_key:
            raise ValueError(
                "LLM_PROVIDER is gemini but GEMINI_API_KEY is not set"
            )

        generation_config = {
            "temperature": 0.1,
        }

        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        response = httpx.post(
            GEMINI_URL.format(model=settings.gemini_model),
            headers={
                "x-goog-api-key": settings.gemini_api_key,
            },
            json={
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": prompt}],
                    }
                ],
                "generationConfig": generation_config,
            },
            timeout=settings.llm_timeout_seconds,
        )

        response.raise_for_status()

        data = response.json()

        candidates = data.get("candidates") or []
        parts = (
            candidates[0].get("content", {}).get("parts", [])
            if candidates
            else []
        )
        text = "".join(part.get("text", "") for part in parts)

        usage = data.get("usageMetadata", {})

        return {
            "answer": text.strip(),
            "prompt_tokens": usage.get("promptTokenCount", 0),
            "completion_tokens": usage.get("candidatesTokenCount", 0),
        }
