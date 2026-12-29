import asyncio
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx2
import pytest
from anthropic import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncAnthropic
from anthropic.types import Message, TextBlock, Usage
from pydantic import ValidationError

from job_matcher.api import app, get_parser, get_settings
from job_matcher.errors import NoModelAnswerError, VacancyParsingError
from job_matcher.parser import VacancyParser
from job_matcher.settings import Settings
from job_matcher.vacancy import Grade, Salary, Vacancy, WorkFormat

URL = "/api/vacancies/parse"


class FakeParser:
    """Returns `vacancy` for every text, or raises `error` if it is set, and keeps the texts."""

    def __init__(self) -> None:
        self.vacancy = Vacancy(
            title="AI Engineer",
            company="Acme",
            work_format=WorkFormat.REMOTE,
            required_skills=["Python"],
            nice_to_have_skills=[],
            languages=[],
        )
        self.error: Exception | None = None
        self.texts: list[str] = []

    async def parse(self, vacancy_text: str) -> Vacancy:
        self.texts.append(vacancy_text)
        if self.error is not None:
            raise self.error
        return self.vacancy


@pytest.fixture
def parser() -> Iterator[FakeParser]:
    fake = FakeParser()
    app.dependency_overrides[get_parser] = lambda: fake
    app.dependency_overrides[get_settings] = Settings
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture
async def client(parser: FakeParser) -> AsyncIterator[httpx2.AsyncClient]:
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def test_response_is_camel_case_with_nulls_and_empty_lists(client: httpx2.AsyncClient) -> None:
    response = await client.post(URL, json={"text": "vacancy"})

    assert response.status_code == 200
    assert response.json() == {
        "title": "AI Engineer",
        "company": "Acme",
        "location": None,
        "workFormat": "REMOTE",
        "grade": None,
        "salary": None,
        "requiredSkills": ["Python"],
        "niceToHaveSkills": [],
        "languages": [],
        "relocation": None,
    }


async def test_salary_amounts_are_json_numbers(client: httpx2.AsyncClient, parser: FakeParser) -> None:
    salary = Salary.model_validate({"min": 70000, "max": 80000.5, "currency": "EUR", "period": "YEAR"})
    parser.vacancy = parser.vacancy.model_copy(update={"grade": Grade.SENIOR, "salary": salary})

    response = await client.post(URL, json={"text": "vacancy"})

    assert response.json()["grade"] == "SENIOR"
    assert response.json()["salary"] == {"min": 70000, "max": 80000.5, "currency": "EUR", "period": "YEAR"}


@pytest.mark.parametrize("text", ["  Line one\nLine two \n", "a" * 50_000], ids=["whitespace", "longest"])
async def test_text_reaches_the_parser_unchanged(client: httpx2.AsyncClient, parser: FakeParser, text: str) -> None:
    response = await client.post(URL, json={"text": text})

    assert response.status_code == 200
    assert parser.texts == [text]


def problem(status: int, title: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"type": "about:blank", "title": title, "status": status, "detail": detail, **extra}


def assert_problem(response: httpx2.Response, expected: dict[str, Any]) -> None:
    assert response.status_code == expected["status"]
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json() == expected


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ('{"text": ""}', "text: must not be blank"),
        ('{"text": " \\n"}', "text: must not be blank"),
        (f'{{"text": "{"a" * 50_001}"}}', "text: String should have at most 50000 characters"),
        ('{"text": null}', "text: Input should be a valid string"),
        ("{}", "text: Field required"),
        ("{broken", "(request): JSON decode error"),
        ("", "(request): Field required"),
    ],
    ids=["empty", "blank", "too long", "null", "missing", "broken json", "no body"],
)
async def test_invalid_request_is_400_and_never_reaches_the_parser(
    client: httpx2.AsyncClient, parser: FakeParser, body: str, error: str
) -> None:
    response = await client.post(URL, content=body, headers={"Content-Type": "application/json"})

    assert_problem(response, problem(400, "Bad Request", "Invalid request content.", errors=[error]))
    assert parser.texts == []


async def test_invalid_answer_is_422_with_its_errors(client: httpx2.AsyncClient, parser: FakeParser) -> None:
    errors = ["requiredSkills[2]: must not be blank", "title: must not be blank"]
    parser.error = VacancyParsingError(errors)

    response = await client.post(URL, json={"text": "vacancy"})

    detail = "The model's answer was still invalid after one correction attempt."
    assert_problem(response, problem(422, "Vacancy could not be parsed", detail, errors=errors))


MODEL_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    ("error", "extra"),
    [
        (
            APIStatusError("slow down", response=httpx2.Response(429, request=MODEL_REQUEST), body=None),
            {"providerStatus": 429},
        ),
        (APIConnectionError(request=MODEL_REQUEST), {}),
        (APITimeoutError(request=MODEL_REQUEST), {}),
    ],
    ids=["status", "connection", "timeout"],
)
async def test_provider_error_is_502_and_logged(
    client: httpx2.AsyncClient,
    parser: FakeParser,
    caplog: pytest.LogCaptureFixture,
    error: APIError,
    extra: dict[str, Any],
) -> None:
    parser.error = error

    response = await client.post(URL, json={"text": "vacancy"})

    detail = "The language model provider failed to answer."
    assert_problem(response, problem(502, "Language model provider error", detail, **extra))
    [record] = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert record.exc_info
    assert record.exc_info[1] is error


async def test_missing_answer_is_502_and_logged(
    client: httpx2.AsyncClient, parser: FakeParser, caplog: pytest.LogCaptureFixture
) -> None:
    parser.error = NoModelAnswerError("stop_reason: refusal")

    response = await client.post(URL, json={"text": "vacancy"})

    detail = "The language model returned no usable answer."
    assert_problem(response, problem(502, "Language model provider error", detail))
    assert "stop_reason: refusal" in caplog.text


async def test_deadline_is_504_and_cancels_the_model_call(client: httpx2.AsyncClient) -> None:
    outcomes: list[str] = []

    async def never_answer(_: httpx2.Request) -> httpx2.Response:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            outcomes.append("cancelled")
            raise
        raise AssertionError("unreachable")

    settings = Settings(request_timeout=0.05)
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(never_answer))
    model_client = AsyncAnthropic(api_key="test", http_client=http_client)
    app.dependency_overrides[get_parser] = lambda: VacancyParser(model_client, settings)
    app.dependency_overrides[get_settings] = lambda: settings

    async with asyncio.timeout(5):
        response = await client.post(URL, json={"text": "vacancy"})

    assert_problem(response, problem(504, "Language model timeout", "The language model didn't answer in time."))
    assert outcomes == ["cancelled"]


async def test_health_does_not_use_the_parser(client: httpx2.AsyncClient, parser: FakeParser) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "UP"}
    assert parser.texts == []


async def test_documentation_lists_the_error_statuses(client: httpx2.AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()

    assert set(schema["paths"][URL]["post"]["responses"]) == {"200", "400", "422", "502", "504"}
    assert "HTTPValidationError" not in schema["components"]["schemas"]


async def test_startup_creates_the_parser_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    monkeypatch.setenv("ANTHROPIC_TIMEOUT", "5")

    async with app.router.lifespan_context(app):
        assert app.state.settings == Settings.from_env()
        parser = app.state.parser
        assert parser._settings.model == "test-model"
        assert parser._client.timeout == 5
        assert not parser._client.is_closed()

    assert parser._client.is_closed()


async def test_request_goes_through_the_whole_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the HTTP connection to Anthropic is replaced."""
    vacancy = FakeParser().vacancy
    answer = Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="test",
        content=[TextBlock(type="text", text=vacancy.model_dump_json(by_alias=True))],
        stop_reason="end_turn",
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=answer.model_dump(mode="json")))

    def create_client(timeout: float) -> AsyncAnthropic:
        return AsyncAnthropic(api_key="test", timeout=timeout, http_client=httpx2.AsyncClient(transport=transport))

    monkeypatch.setattr("job_matcher.api.AsyncAnthropic", create_client)

    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.post(URL, json={"text": "vacancy"})

    assert response.status_code == 200
    assert response.json() == vacancy.model_dump(mode="json", by_alias=True)


async def test_invalid_setting_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "abc")

    with pytest.raises(ValidationError, match="ANTHROPIC_MAX_TOKENS"):
        async with app.router.lifespan_context(app):
            pass
