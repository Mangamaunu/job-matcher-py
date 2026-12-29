from collections.abc import AsyncIterator, Iterator

import httpx2
import pytest
from pydantic import ValidationError

from job_matcher.api import app, get_parser
from job_matcher.vacancy import Grade, Salary, Vacancy, WorkFormat

URL = "/api/vacancies/parse"


class FakeParser:
    """Returns `vacancy` for every text and keeps the texts."""

    def __init__(self) -> None:
        self.vacancy = Vacancy(
            title="AI Engineer",
            company="Acme",
            work_format=WorkFormat.REMOTE,
            required_skills=["Python"],
            nice_to_have_skills=[],
            languages=[],
        )
        self.texts: list[str] = []

    async def parse(self, vacancy_text: str) -> Vacancy:
        self.texts.append(vacancy_text)
        return self.vacancy


@pytest.fixture
def parser() -> Iterator[FakeParser]:
    fake = FakeParser()
    app.dependency_overrides[get_parser] = lambda: fake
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


@pytest.mark.parametrize(
    "body",
    ['{"text": ""}', '{"text": " \\n"}', f'{{"text": "{"a" * 50_001}"}}', '{"text": null}', "{}", "{broken", ""],
    ids=["empty", "blank", "too long", "null", "missing", "broken json", "no body"],
)
async def test_invalid_request_never_reaches_the_parser(
    client: httpx2.AsyncClient, parser: FakeParser, body: str
) -> None:
    response = await client.post(URL, content=body, headers={"Content-Type": "application/json"})

    assert response.is_client_error
    assert parser.texts == []


async def test_startup_creates_the_parser_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    monkeypatch.setenv("ANTHROPIC_TIMEOUT", "5")

    async with app.router.lifespan_context(app):
        parser = app.state.parser
        assert parser._settings.model == "test-model"
        assert parser._client.timeout == 5
        assert not parser._client.is_closed()

    assert parser._client.is_closed()


async def test_invalid_setting_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "abc")

    with pytest.raises(ValidationError, match="ANTHROPIC_MAX_TOKENS"):
        async with app.router.lifespan_context(app):
            pass
