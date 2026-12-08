from __future__ import annotations

from collections.abc import AsyncIterable, Iterable
from typing import Any

import httpx

from llmai.shared.errors import LLMError


def model_ids(models: Iterable[Any]) -> list[str]:
    """Return unique provider model IDs while preserving provider order."""

    result: list[str] = []
    seen: set[str] = set()
    for model in models:
        model_id: Any = None
        if isinstance(model, str):
            model_id = model
        elif isinstance(model, dict):
            model_id = model.get("id") or model.get("name")
        else:
            model_id = getattr(model, "id", None) or getattr(model, "name", None)

        if not isinstance(model_id, str):
            continue
        model_id = model_id.strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        result.append(model_id)

    return result


async def amodel_ids(models: Iterable[Any] | AsyncIterable[Any]) -> list[str]:
    """Normalize model IDs, preferring native async page iteration."""

    if isinstance(models, AsyncIterable):
        return model_ids([model async for model in models])
    return model_ids(models)


def openai_compatible_model_ids(payload: Any) -> list[str] | None:
    """Parse model-list payloads from OpenAI-compatible servers.

    Accepts the standard ``{"data": [...]}`` shape, a top-level list, and the
    ``{"models": [...]}`` shape used by Ollama-style servers. Items may be
    strings or objects with an ``id``/``name``. Returns ``None`` for any other
    shape.
    """

    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("data")
        if not isinstance(items, list):
            items = payload.get("models")
        if not isinstance(items, list):
            return None
    else:
        return None

    return model_ids(items)


def openai_compatible_model_ids_from_response(
    response: httpx.Response,
    *,
    provider: str,
    provider_label: str,
) -> list[str]:
    """Parse a raw ``/models`` response, mapping unusable bodies to a 502."""

    message = f"{provider_label} returned an invalid model-list response."
    try:
        payload = response.json()
    except ValueError as exc:
        raise LLMError(502, message, provider=provider, cause=exc) from exc

    models = openai_compatible_model_ids(payload)
    if models is None:
        raise LLMError(502, message, provider=provider)
    return models
