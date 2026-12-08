from __future__ import annotations

import gc
import inspect
import types
from typing import Any

from llmai.shared.base import BaseClient


def close_sync_provider_client(
    sync_client: BaseClient,
    provider_client: Any | None = None,
) -> None:
    sync_provider_client = getattr(sync_client, "_client", None)
    if sync_provider_client is None or sync_provider_client is provider_client:
        return

    close = getattr(sync_provider_client, "close", None)
    if callable(close):
        close()


async def close_async_resource(resource: Any) -> None:
    if resource is None:
        return

    close = getattr(resource, "aclose", None)
    if not callable(close):
        close = getattr(resource, "close", None)
    if not callable(close):
        return

    result = close()
    if inspect.isawaitable(result):
        await result


async def resolve_async_result(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


_MAX_NESTED_ASYNC_GENERATORS = 32


def _suspended_nested_async_generators(agen: Any) -> list[Any]:
    """Find async generators a suspended async generator is iterating over.

    SDK streams are often several nested async generators, and the innermost
    one releases the HTTP connection in its ``finally`` block. Closing the
    outer generator does not close the inner ones: they are only finalized
    when garbage collected, which can be much later when they sit in a
    reference cycle. This walks the generator's frame (locals, closure cells,
    and the ``async for`` iterators on its value stack via
    ``gc.get_referents``), plus one level of attributes of referenced objects
    (for iterator wrappers that store their inner generator on ``self``).
    """

    found: list[Any] = []
    seen = {id(agen)}
    queue = [agen]

    def visit(value: Any) -> None:
        if (
            inspect.isasyncgen(value)
            and id(value) not in seen
            and value.ag_frame is not None
            and len(found) < _MAX_NESTED_ASYNC_GENERATORS
        ):
            seen.add(id(value))
            found.append(value)
            queue.append(value)

    while queue:
        current = queue.pop(0)
        if current.ag_frame is None:
            continue
        for referent in gc.get_referents(current):
            if isinstance(referent, types.CellType):
                try:
                    referent = referent.cell_contents
                except ValueError:
                    continue
            if inspect.isasyncgen(referent):
                visit(referent)
                continue
            if isinstance(referent, (type, types.ModuleType, types.FunctionType)):
                continue
            attributes = getattr(referent, "__dict__", None)
            if isinstance(attributes, dict):
                for attribute in list(attributes.values()):
                    visit(attribute)

    return found


async def close_async_generator_chain(resource: Any) -> None:
    """Close an async stream and, best effort, the generators nested in it.

    Used for SDK streams (google-genai) whose connection is released by an
    inner generator that ``aclose()`` on the outer one never reaches, which
    otherwise leaves the connection open until garbage collection (aiohttp
    reports this as ``Unclosed connection``). Failures while closing nested
    generators are ignored; the outer close behaves like
    :func:`close_async_resource`.
    """

    nested: list[Any] = []
    if inspect.isasyncgen(resource) and resource.ag_frame is not None:
        try:
            nested = _suspended_nested_async_generators(resource)
        except Exception:
            nested = []

    try:
        await close_async_resource(resource)
    finally:
        # Outer-to-inner: each close unwinds one level, and the innermost
        # generator's ``finally`` releases the HTTP connection.
        for agen in nested:
            if agen.ag_frame is None or agen.ag_running:
                continue
            try:
                await agen.aclose()
            except Exception:
                pass
