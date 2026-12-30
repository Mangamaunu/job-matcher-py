"""A stand-in for the Anthropic API: the real SDK client runs, only its HTTP connection is replaced."""

import json
from typing import Any

import httpx2
from anthropic import AsyncAnthropic
from anthropic.types import ContentBlock, Message, StopReason, TextBlock, ThinkingBlock, Usage


def model_message(*texts: str, stop_reason: StopReason = "end_turn") -> Message:
    content: list[ContentBlock] = [ThinkingBlock(type="thinking", thinking="", signature="test")]
    content += [TextBlock(type="text", text=text) for text in texts]
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="test",
        content=content,
        stop_reason=stop_reason,
        usage=Usage(input_tokens=1, output_tokens=1),
    )


class FakeApi:
    """Returns the queued answers in order and keeps the request bodies."""

    def __init__(self, *answers: Message) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if not self.answers:
            raise AssertionError(f"Call {len(self.requests)} to the model has no queued answer")
        return httpx2.Response(200, json=self.answers.pop(0).model_dump(mode="json"))

    def client(self) -> AsyncAnthropic:
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(self))
        return AsyncAnthropic(api_key="test", http_client=http_client, max_retries=0)
