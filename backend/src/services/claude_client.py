from anthropic import Anthropic, APIError
from src.config.settings import settings


class ClaudeClient:
    def __init__(self) -> None:
        settings.validate()
        self._client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        self._model = settings.MODEL_NAME

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        kwargs = {
            "model": self._model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        try:
            response = self._client.messages.create(**kwargs)
            return response.content[0].text
        except APIError as e:
            raise RuntimeError(f"Claude API error: {e}") from e


claude_client = ClaudeClient()
