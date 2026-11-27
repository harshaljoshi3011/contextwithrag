"""LLM client: text generation (via OpenAI-compatible API) and embeddings (local model).

The API key never leaves the server. Embeddings run locally with ONNX (no key needed).
"""
import logging
import time
from functools import lru_cache

from openai import OpenAI, RateLimitError, APIStatusError

from ..core.config import settings

log = logging.getLogger(__name__)

# Texts per embedding request, and the stored vector size (all-MiniLM-L6-v2: 384)
EMBED_BATCH = 50
EMBED_DIMENSIONS = 384
# A free API key allows roughly 100 texts per minute; when that is used up, wait and continue
EMBED_QUOTA_WAITS = (15, 25, 30)


class LLMError(Exception):
    """The model service could not be used; the message is safe to show to the user."""


class QuotaError(LLMError):
    pass


@lru_cache
def _client():
    return OpenAI(api_key=settings.GOOGLE_API_KEY, base_url=settings.LLM_BASE_URL)


@lru_cache
def _local_embedder():
    """ChromaDB's built-in ONNX embedding model (all-MiniLM-L6-v2). Runs locally, no API key."""
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()


def _require_key() -> None:
    if not settings.GOOGLE_API_KEY:
        raise LLMError("API key is not configured. Add GOOGLE_API_KEY to the .env file and restart the server.")


def _generate(model: str, contents, system: str, json_output: bool) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": contents if isinstance(contents, str) else str(contents)})

    kwargs = {"model": model, "messages": messages, "temperature": 0.1}
    if json_output:
        kwargs["response_format"] = {"type": "json_object"}

    # Retry on server errors (503 "high demand" etc.)
    for attempt in range(3):
        try:
            response = _client().chat.completions.create(**kwargs)
            break
        except APIStatusError as e:
            if e.status_code in (500, 502, 503) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise

    text = response.choices[0].message.content
    if not text:
        raise LLMError("The model returned an empty response (it may have been blocked by safety filters).")
    return text


def _generate_with_backup(contents, system: str, json_output: bool) -> str:
    _require_key()
    try:
        try:
            return _generate(settings.GEMINI_MODEL, contents, system, json_output)
        except APIStatusError as e:
            if e.status_code == 429 and settings.GEMINI_BACKUP_MODEL not in ("", settings.GEMINI_MODEL):
                log.warning("Model refused %s (429), trying %s: %s",
                            settings.GEMINI_MODEL, settings.GEMINI_BACKUP_MODEL, str(e))
                return _generate(settings.GEMINI_BACKUP_MODEL, contents, system, json_output)
            raise
    except RateLimitError as e:
        log.warning("API quota refusal (429): %s", str(e))
        raise QuotaError("The request quota of the API key is used up. Try again later.") from e
    except APIStatusError as e:
        if e.status_code == 429:
            log.warning("API quota refusal (429): %s", str(e))
            raise QuotaError("The request quota of the API key is used up. Try again later.") from e
        raise LLMError(f"API error ({e.status_code}): {str(e)}") from e


def generate(prompt: str, system: str, json_output: bool = False) -> str:
    return _generate_with_backup(prompt, system, json_output)


def _embed_batch(texts: list[str], task: str) -> list[list[float]]:
    """Embed a batch of texts using the local ONNX model (no API key needed)."""
    ef = _local_embedder()
    results = ef(texts)
    return [v.tolist() if hasattr(v, 'tolist') else list(v) for v in results]


def embed(texts: list[str], task: str) -> list[list[float]]:
    """Vectors for texts. task: RETRIEVAL_DOCUMENT for stored text, RETRIEVAL_QUERY for a question."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        vectors.extend(_embed_batch(texts[i:i + EMBED_BATCH], task))
    return vectors
