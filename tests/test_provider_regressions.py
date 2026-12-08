"""Regression tests for provider failures reported via Sentry.

Covers list-shaped chat-completion content, Bedrock streamed HTTP errors,
google-genai stream cleanup, tolerant OpenAI-compatible model listing, and
the Anthropic ``temperature`` request argument. Provider HTTP traffic is
served by ``httpx.MockTransport``; no credentials or network are needed.
"""

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import openai
from google import genai
from google.genai import types as genai_types

from llmai import (
    AnthropicClient,
    AnthropicClientConfig,
    AsyncBedrockClient,
    AsyncOpenAIClient,
    DeepSeekClient,
    DeepSeekClientConfig,
    LMStudioClient,
    LMStudioClientConfig,
    OpenAIClient,
    OpenAIClientConfig,
)
from llmai.async_clients import (
    AsyncAnthropicClient,
    AsyncDeepSeekClient,
    AsyncGoogleClient,
    AsyncLMStudioClient,
)
from llmai.google.client import GoogleClient
from llmai.shared import (
    BedrockClientConfig,
    GoogleClientConfig,
    JSONSchemaResponse,
    ResponseStreamContentChunk,
    UserMessage,
)
from llmai.shared.async_utils import close_async_generator_chain
from llmai.shared.errors import (
    LLMAuthenticationError,
    LLMError,
    normalize_llm_error,
)
from llmai.shared.messages import text_from_provider_content
from llmai.shared.model_listing import openai_compatible_model_ids


def mock_openai_factory(sdk_class, handler):
    """Build real OpenAI SDK clients that talk to an in-process transport."""

    def factory(**kwargs):
        transport = httpx.MockTransport(handler)
        if issubclass(sdk_class, openai.AsyncOpenAI):
            http_client = httpx.AsyncClient(transport=transport)
        else:
            http_client = httpx.Client(transport=transport)
        return sdk_class(**kwargs, http_client=http_client, max_retries=0)

    return factory


def sse(*payloads):
    lines = [f"data: {json.dumps(payload)}\n\n" for payload in payloads]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def chat_chunk(content, finish_reason=None):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


LIST_CONTENT_STREAM = sse(
    chat_chunk([{"type": "text", "text": "Hel"}]),
    chat_chunk(
        [
            {"type": "output_text", "text": "lo"},
            {"type": "image_url", "image_url": {"url": "https://x"}},
        ]
    ),
    chat_chunk("!", finish_reason="stop"),
)

LIST_CONTENT_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "output_text", "text": " world"},
                ],
            },
            "finish_reason": "stop",
        }
    ],
}


def chat_handler(request):
    body = json.loads(request.content)
    if body.get("stream"):
        return httpx.Response(
            200,
            content=LIST_CONTENT_STREAM,
            headers={"content-type": "text/event-stream"},
        )
    return httpx.Response(200, json=LIST_CONTENT_COMPLETION)


def content_chunks(chunks):
    return [
        chunk.chunk for chunk in chunks if isinstance(chunk, ResponseStreamContentChunk)
    ]


class ProviderContentNormalizationTests(unittest.TestCase):
    def test_text_from_provider_content_handles_strings_lists_and_objects(self):
        self.assertEqual(text_from_provider_content("plain"), "plain")
        self.assertIsNone(text_from_provider_content(None))
        self.assertEqual(
            text_from_provider_content(
                [
                    {"type": "text", "text": "a"},
                    SimpleNamespace(type="output_text", text="b"),
                    {"type": "image_url", "image_url": {"url": "https://x"}},
                    {"type": "thinking", "thinking": "hidden"},
                    "c",
                ]
            ),
            "abc",
        )
        self.assertIsNone(text_from_provider_content([{"type": "image_url"}]))
        self.assertIsNone(text_from_provider_content({"type": "text"}))

    def test_openai_sync_stream_accepts_list_content_deltas(self):
        with patch(
            "llmai.openai.client.OpenAI",
            side_effect=mock_openai_factory(openai.OpenAI, chat_handler),
        ):
            client = OpenAIClient(config=OpenAIClientConfig(api_key="key"))

        chunks = list(
            client.generate(
                model="test-model",
                messages=[UserMessage(content="Hi")],
                stream=True,
            )
        )

        self.assertEqual(content_chunks(chunks), ["Hel", "lo", "!"])
        self.assertEqual(chunks[-1].content[0].text, "Hello!")

    def test_openai_sync_completion_accepts_list_content(self):
        with patch(
            "llmai.openai.client.OpenAI",
            side_effect=mock_openai_factory(openai.OpenAI, chat_handler),
        ):
            client = OpenAIClient(config=OpenAIClientConfig(api_key="key"))

        result = client.generate(
            model="test-model",
            messages=[UserMessage(content="Hi")],
        )

        self.assertEqual(result.content[0].text, "Hello world")

    def test_deepseek_sync_stream_accepts_list_content_deltas(self):
        with patch(
            "llmai.deepseek.client.OpenAI",
            side_effect=mock_openai_factory(openai.OpenAI, chat_handler),
        ):
            client = DeepSeekClient(config=DeepSeekClientConfig(api_key="key"))

        chunks = list(
            client.generate(
                model="deepseek-chat",
                messages=[UserMessage(content="Hi")],
                stream=True,
            )
        )

        self.assertEqual(content_chunks(chunks), ["Hel", "lo", "!"])
        self.assertEqual(chunks[-1].content[0].text, "Hello!")


class AsyncProviderContentNormalizationTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_async_stream_accepts_list_content_deltas(self):
        with patch(
            "llmai.openai.async_client.AsyncOpenAI",
            side_effect=mock_openai_factory(openai.AsyncOpenAI, chat_handler),
        ):
            client = AsyncOpenAIClient(config=OpenAIClientConfig(api_key="key"))

        chunks = [
            chunk
            async for chunk in client.agenerate(
                model="test-model",
                messages=[UserMessage(content="Hi")],
                stream=True,
            )
        ]
        await client.aclose()

        self.assertEqual(content_chunks(chunks), ["Hel", "lo", "!"])
        self.assertEqual(chunks[-1].content[0].text, "Hello!")

    async def test_openai_async_completion_accepts_list_content(self):
        with patch(
            "llmai.openai.async_client.AsyncOpenAI",
            side_effect=mock_openai_factory(openai.AsyncOpenAI, chat_handler),
        ):
            client = AsyncOpenAIClient(config=OpenAIClientConfig(api_key="key"))

        result = await client.agenerate(
            model="test-model",
            messages=[UserMessage(content="Hi")],
        )
        await client.aclose()

        self.assertEqual(result.content[0].text, "Hello world")

    async def test_deepseek_async_stream_accepts_list_content_deltas(self):
        with patch(
            "llmai.deepseek.async_client.AsyncOpenAI",
            side_effect=mock_openai_factory(openai.AsyncOpenAI, chat_handler),
        ):
            client = AsyncDeepSeekClient(config=DeepSeekClientConfig(api_key="key"))

        chunks = [
            chunk
            async for chunk in client.agenerate(
                model="deepseek-chat",
                messages=[UserMessage(content="Hi")],
                stream=True,
            )
        ]
        await client.aclose()

        self.assertEqual(content_chunks(chunks), ["Hel", "lo", "!"])
        self.assertEqual(chunks[-1].content[0].text, "Hello!")


class UnreadStreamBody(httpx.AsyncByteStream):
    """A response body that is only available by actually reading the stream."""

    def __init__(self, body: bytes):
        self.body = body

    async def __aiter__(self):
        yield self.body

    async def aclose(self):
        return None


class BedrockStreamedErrorTests(unittest.IsolatedAsyncioTestCase):
    async def _client(self, handler):
        client = AsyncBedrockClient(
            config=BedrockClientConfig(region="us-east-1", api_key="bedrock-key"),
        )
        await client._http_client.aclose()
        client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client

    async def test_streamed_403_is_normalized_with_the_provider_message(self):
        def handler(request):
            return httpx.Response(
                403,
                headers={"content-type": "application/json"},
                stream=UnreadStreamBody(
                    b'{"message":"The security token included in the request '
                    b'is invalid."}'
                ),
            )

        client = await self._client(handler)
        with self.assertRaises(LLMAuthenticationError) as raised:
            async for _ in client.agenerate(
                model="anthropic.claude-test-v1:0",
                messages=[UserMessage(content="Hello")],
                stream=True,
            ):
                pass
        await client.aclose()

        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(
            raised.exception.message,
            "The security token included in the request is invalid.",
        )

    async def test_streamed_400_still_triggers_structured_output_fallback(self):
        requests = []

        def handler(request):
            requests.append(request.content)
            if len(requests) == 1:
                return httpx.Response(
                    400,
                    headers={"content-type": "application/json"},
                    stream=UnreadStreamBody(
                        b'{"message":"The model returned the following errors: '
                        b'output_config.format: Extra inputs are not permitted"}'
                    ),
                )
            return httpx.Response(200, stream=UnreadStreamBody(b""))

        async def iter_stream_events(response):
            del response
            yield {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {
                        "toolUse": {"toolUseId": "schema_1", "name": "final_answer"}
                    },
                }
            }
            yield {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": '{"answer":"pong"}'}},
                }
            }

        client = await self._client(handler)
        client._iter_stream_events = iter_stream_events
        chunks = [
            chunk
            async for chunk in client.agenerate(
                model="anthropic.claude-3-5-haiku",
                messages=[UserMessage(content="Answer in JSON")],
                response_format=JSONSchemaResponse(
                    name="final_answer",
                    json_schema={
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                ),
                stream=True,
            )
        ]
        await client.aclose()

        self.assertEqual(chunks[-1].content, {"answer": "pong"})
        self.assertEqual(len(requests), 2)
        self.assertIn(b'"outputConfig"', requests[0])
        self.assertNotIn(b'"outputConfig"', requests[1])


class UnreadHTTPErrorNormalizationTests(unittest.TestCase):
    def test_unread_streamed_error_body_falls_back_to_the_status_line(self):
        request = httpx.Request("POST", "https://provider.example/stream")
        response = httpx.Response(
            403,
            request=request,
            stream=UnreadStreamBody(b'{"message":"denied"}'),
        )
        error = httpx.HTTPStatusError("forbidden", request=request, response=response)

        normalized = normalize_llm_error(error, provider="bedrock")

        self.assertIsInstance(normalized, LLMAuthenticationError)
        self.assertEqual(normalized.status_code, 403)
        self.assertEqual(normalized.message, "Provider returned HTTP 403 Forbidden.")


class TrackedStreamBody(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


def gemini_sse_chunk(text):
    payload = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


class GoogleStreamCloseTests(unittest.IsolatedAsyncioTestCase):
    async def test_nested_async_generator_chain_is_closed_deterministically(self):
        released = []

        class Segments:
            # Mirrors google-genai's HttpResponse: it stores its own segment
            # generator on ``self``, forming a reference cycle that only the
            # cycle collector would otherwise finalize.
            def __aiter__(self):
                self.iterator = self.segments()
                return self

            async def __anext__(self):
                return await self.iterator.__anext__()

            async def raw(self):
                try:
                    for index in range(10):
                        yield index
                        await asyncio.sleep(0)
                finally:
                    released.append("connection")

            async def segments(self):
                async for item in self.raw():
                    yield item

        def request_streamed():
            response = Segments()

            async def generator():
                async for item in response:
                    yield item

            return generator()

        async def sdk_stream():
            stream = request_streamed()
            async for item in stream:
                yield item

        stream = sdk_stream()
        self.assertEqual(await stream.__anext__(), 0)

        await close_async_generator_chain(stream)

        self.assertEqual(released, ["connection"])

    async def test_google_stream_releases_connection_when_consumer_stops_early(self):
        body = TrackedStreamBody([gemini_sse_chunk(f"part-{i}") for i in range(5)])
        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=body,
                )
            )
        )
        with patch.object(
            GoogleClient,
            "_http_options",
            return_value=genai_types.HttpOptions(httpx_async_client=http_client),
        ):
            client = AsyncGoogleClient(config=GoogleClientConfig(api_key="key"))
        self.assertIsInstance(client._provider_client, genai.Client)

        stream = client.agenerate(
            model="gemini-test",
            messages=[UserMessage(content="Hello")],
            stream=True,
        )
        async for chunk in stream:
            if isinstance(chunk, ResponseStreamContentChunk):
                break
        await stream.aclose()

        self.assertTrue(body.closed)
        await client.aclose()
        await http_client.aclose()


def models_handler(status_code=200, *, json_body=None, text=None, content_type=None):
    def handler(request):
        assert request.url.path.endswith("/models"), request.url
        if json_body is not None:
            return httpx.Response(status_code, json=json_body)
        return httpx.Response(
            status_code,
            content=text.encode(),
            headers={"content-type": content_type},
        )

    return handler


VALID_MODEL_LIST_CASES = [
    (
        "openai",
        {"object": "list", "data": [{"id": "gpt-a", "object": "model"}]},
        ["gpt-a"],
    ),
    ("data-strings", {"data": ["model-a", "model-b"]}, ["model-a", "model-b"]),
    ("top-level-list", [{"id": "model-a"}, "model-b"], ["model-a", "model-b"]),
    (
        "ollama-models",
        {"models": [{"name": "llama3:latest", "model": "llama3:latest"}]},
        ["llama3:latest"],
    ),
]

INVALID_MODEL_LIST_CASES = [
    ("html", dict(text="<html>Bad Gateway</html>", content_type="text/html")),
    ("json-content-type", dict(text="not json", content_type="application/json")),
    ("unknown-shape", dict(json_body={"result": []})),
]


class OpenAICompatibleModelListingTests(unittest.TestCase):
    def _sync_client(self, handler):
        with patch(
            "llmai.openai.client.OpenAI",
            side_effect=mock_openai_factory(openai.OpenAI, handler),
        ):
            return LMStudioClient(
                config=LMStudioClientConfig(base_url="http://localhost:1234/v1")
            )

    def test_payload_parser_accepts_models_key(self):
        self.assertEqual(
            openai_compatible_model_ids({"models": [{"name": "a"}, "b"]}),
            ["a", "b"],
        )
        self.assertIsNone(openai_compatible_model_ids({"result": []}))
        self.assertIsNone(openai_compatible_model_ids("models"))

    def test_sync_listing_accepts_compatible_shapes(self):
        for name, payload, expected in VALID_MODEL_LIST_CASES:
            with self.subTest(name):
                client = self._sync_client(models_handler(json_body=payload))
                self.assertEqual(client.list_available_models(), expected)

    def test_sync_listing_maps_invalid_bodies_to_502(self):
        for name, kwargs in INVALID_MODEL_LIST_CASES:
            with self.subTest(name):
                client = self._sync_client(models_handler(**kwargs))
                with self.assertRaises(LLMError) as raised:
                    client.list_available_models()
                self.assertEqual(raised.exception.status_code, 502)
                self.assertEqual(
                    raised.exception.message,
                    "LM Studio returned an invalid model-list response.",
                )

    def test_sync_listing_keeps_provider_http_errors(self):
        client = self._sync_client(
            models_handler(401, json_body={"error": {"message": "Bad key."}})
        )
        with self.assertRaises(LLMAuthenticationError) as raised:
            client.list_available_models()
        self.assertEqual(raised.exception.message, "Bad key.")


class AsyncOpenAICompatibleModelListingTests(unittest.IsolatedAsyncioTestCase):
    async def _list(self, handler, *, client_class=AsyncLMStudioClient):
        module = (
            "llmai.lmstudio.async_client.AsyncOpenAI"
            if client_class is AsyncLMStudioClient
            else "llmai.openai.async_client.AsyncOpenAI"
        )
        config = (
            LMStudioClientConfig(base_url="http://localhost:1234/v1")
            if client_class is AsyncLMStudioClient
            else OpenAIClientConfig(api_key="key")
        )
        with patch(
            module,
            side_effect=mock_openai_factory(openai.AsyncOpenAI, handler),
        ):
            client = client_class(config=config)
        try:
            return await client.alist_available_models()
        finally:
            await client.aclose()

    async def test_async_listing_accepts_compatible_shapes(self):
        for name, payload, expected in VALID_MODEL_LIST_CASES:
            with self.subTest(name):
                self.assertEqual(
                    await self._list(models_handler(json_body=payload)),
                    expected,
                )

    async def test_async_official_openai_listing_is_unchanged(self):
        payload = {
            "object": "list",
            "data": [
                {"id": "gpt-a", "object": "model", "owned_by": "openai"},
                {"id": "gpt-b", "object": "model", "owned_by": "openai"},
            ],
        }
        self.assertEqual(
            await self._list(
                models_handler(json_body=payload), client_class=AsyncOpenAIClient
            ),
            ["gpt-a", "gpt-b"],
        )

    async def test_async_listing_maps_invalid_bodies_to_502(self):
        for name, kwargs in INVALID_MODEL_LIST_CASES:
            with self.subTest(name):
                with self.assertRaises(LLMError) as raised:
                    await self._list(models_handler(**kwargs))
                self.assertEqual(raised.exception.status_code, 502)


class FakeAsyncAnthropicStream:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class AnthropicTemperatureTests(unittest.TestCase):
    def _client(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hi")],
            usage=None,
        )
        messages = SimpleNamespace(
            create=Mock(return_value=response),
            stream=Mock(),
        )
        client = AnthropicClient(config=AnthropicClientConfig(api_key="key"))
        client._client = SimpleNamespace(messages=messages)
        return client, messages

    def test_unset_temperature_is_not_sent(self):
        client, messages = self._client()

        client.generate(model="claude-test", messages=[UserMessage(content="Hi")])

        self.assertNotIn("temperature", messages.create.call_args.kwargs)

    def test_zero_temperature_is_sent(self):
        client, messages = self._client()

        client.generate(
            model="claude-test",
            messages=[UserMessage(content="Hi")],
            temperature=0.0,
        )

        self.assertEqual(messages.create.call_args.kwargs["temperature"], 0.0)


class AsyncAnthropicTemperatureTests(unittest.IsolatedAsyncioTestCase):
    async def _client(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hi")],
            usage=None,
        )
        stream_calls = []

        @asynccontextmanager
        async def stream(**kwargs):
            stream_calls.append(kwargs)
            yield FakeAsyncAnthropicStream()

        provider_client = SimpleNamespace(
            messages=SimpleNamespace(
                create=AsyncMock(return_value=response),
                stream=stream,
            ),
            close=AsyncMock(),
        )
        with (
            patch("llmai.anthropic.client.Anthropic"),
            patch(
                "llmai.anthropic.async_client.AsyncAnthropic",
                return_value=provider_client,
            ),
        ):
            client = AsyncAnthropicClient(config=AnthropicClientConfig(api_key="key"))
        return client, provider_client.messages.create, stream_calls

    async def test_unset_temperature_is_not_sent(self):
        client, create, stream_calls = await self._client()

        await client.agenerate(model="claude-test", messages=[UserMessage(content="Hi")])
        async for _ in client.agenerate(
            model="claude-test",
            messages=[UserMessage(content="Hi")],
            stream=True,
        ):
            pass
        await client.aclose()

        self.assertNotIn("temperature", create.await_args.kwargs)
        self.assertNotIn("temperature", stream_calls[0])

    async def test_zero_temperature_is_sent(self):
        client, create, stream_calls = await self._client()

        await client.agenerate(
            model="claude-test",
            messages=[UserMessage(content="Hi")],
            temperature=0.0,
        )
        async for _ in client.agenerate(
            model="claude-test",
            messages=[UserMessage(content="Hi")],
            temperature=0.0,
            stream=True,
        ):
            pass
        await client.aclose()

        self.assertEqual(create.await_args.kwargs["temperature"], 0.0)
        self.assertEqual(stream_calls[0]["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
