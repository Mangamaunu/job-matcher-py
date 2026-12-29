import json
import logging
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic, transform_schema
from anthropic.types import ContentBlock, Message, StopReason, TextBlock, ThinkingBlock, Usage

from job_matcher import prompts
from job_matcher.errors import NoModelAnswerError, VacancyParsingError
from job_matcher.parser import Attempt, AttemptResult, ParseReport, VacancyParser, _read_answer, _vacancy_message
from job_matcher.settings import Settings
from job_matcher.vacancy import Vacancy

VALID_FIELDS: dict[str, Any] = {
    "title": "AI Engineer",
    "company": "Acme",
    "workFormat": "REMOTE",
    "requiredSkills": ["Python"],
    "niceToHaveSkills": [],
    "languages": [],
}
VALID_TEXT = json.dumps(VALID_FIELDS)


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

    def __init__(self) -> None:
        self.answers: list[Message] = []
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(200, json=self.answers.pop(0).model_dump(mode="json"))


@pytest.fixture
def api() -> FakeApi:
    return FakeApi()


@pytest.fixture
def parser(api: FakeApi) -> VacancyParser:
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(api))
    client = AsyncAnthropic(api_key="test", http_client=http_client, max_retries=0)
    return VacancyParser(client, Settings(model="test-model", max_tokens=123))


def test_vacancy_message_is_the_rendered_user_prompt() -> None:
    assert _vacancy_message("AI Engineer") == {"role": "user", "content": prompts.vacancy_parse_user("AI Engineer")}


def test_valid_answer() -> None:
    answer = _read_answer(model_message(VALID_TEXT))

    assert answer.result is AttemptResult.VALID
    assert answer.vacancy == Vacancy.model_validate(VALID_FIELDS)
    assert answer.text == VALID_TEXT
    assert answer.errors == []


def test_last_text_block_is_the_answer() -> None:
    answer = _read_answer(model_message("Let me look.", VALID_TEXT))

    assert answer.result is AttemptResult.VALID
    assert answer.text == VALID_TEXT


@pytest.mark.parametrize("text", ["not json", VALID_TEXT[:20], f"```json\n{VALID_TEXT}\n```"])
def test_broken_json_is_unreadable(text: str) -> None:
    answer = _read_answer(model_message(text))

    assert answer.result is AttemptResult.UNREADABLE
    assert answer.vacancy is None
    assert answer.text == text
    assert len(answer.errors) == 1
    assert answer.errors[0].startswith("(response): Invalid JSON: ")


@pytest.mark.parametrize("text", [VALID_TEXT[:20], VALID_TEXT])
def test_cut_off_answer_is_unreadable_even_if_its_json_is_valid(text: str) -> None:
    answer = _read_answer(model_message(text, stop_reason="max_tokens"))

    assert answer.result is AttemptResult.UNREADABLE
    assert answer.vacancy is None
    assert answer.text == text
    assert answer.errors == ["(response): was cut off at the output token limit"]


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"title": " "}, "title"),
        ({"workFormat": "MOON"}, "workFormat"),
        ({"requiredSkills": ["Python", "SQL", ""]}, "requiredSkills[2]"),
        ({"languages": [{"language": ""}]}, "languages[0].language"),
        ({"salary": {"currency": "eur"}}, "salary.currency"),
        ({"unknown": 1}, "unknown"),
    ],
)
def test_invalid_field_is_reported_with_its_path(changes: dict[str, Any], path: str) -> None:
    text = json.dumps(VALID_FIELDS | changes)

    answer = _read_answer(model_message(text))

    assert answer.result is AttemptResult.INVALID
    assert answer.vacancy is None
    assert answer.text == text
    assert [error.split(": ")[0] for error in answer.errors] == [path]


def test_validator_message_has_no_pydantic_prefix() -> None:
    answer = _read_answer(model_message(json.dumps(VALID_FIELDS | {"salary": {"min": 5, "max": 1}})))

    assert answer.result is AttemptResult.INVALID
    assert answer.errors == ["salary: min must not be greater than max"]


def test_all_errors_are_reported_in_sorted_order() -> None:
    answer = _read_answer(model_message("{}"))

    assert answer.result is AttemptResult.INVALID
    assert answer.errors == [
        "company: Field required",
        "languages: Field required",
        "niceToHaveSkills: Field required",
        "requiredSkills: Field required",
        "title: Field required",
        "workFormat: Field required",
    ]


def test_json_that_is_not_an_object_is_invalid() -> None:
    answer = _read_answer(model_message("[]"))

    assert answer.result is AttemptResult.INVALID
    assert answer.errors == ["(response): Input should be an object"]


@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens"])
@pytest.mark.parametrize("texts", [[], [""], [" \n"]])
def test_answer_without_text_raises(texts: list[str], stop_reason: StopReason) -> None:
    with pytest.raises(NoModelAnswerError, match=stop_reason):
        _read_answer(model_message(*texts, stop_reason=stop_reason))


@pytest.mark.parametrize("stop_reason", ["refusal", "schema_enforcement_failed", "model_context_window_exceeded"])
def test_unusable_stop_reason_raises_even_with_a_valid_answer(stop_reason: StopReason) -> None:
    with pytest.raises(NoModelAnswerError, match=stop_reason):
        _read_answer(model_message(VALID_TEXT, stop_reason=stop_reason))


VACANCY = Vacancy.model_validate(VALID_FIELDS)
BAD_RANGE_TEXT = json.dumps(VALID_FIELDS | {"salary": {"min": 5, "max": 1}})
BAD_RANGE_ERRORS = ["salary: min must not be greater than max"]
BAD_TITLE_TEXT = json.dumps(VALID_FIELDS | {"title": ""})
BAD_TITLE_ERRORS = ["title: String should have at least 1 character"]


async def test_valid_first_answer_takes_one_call(api: FakeApi, parser: VacancyParser) -> None:
    api.answers = [model_message(VALID_TEXT)]

    assert await parser.parse("vacancy") == VACANCY
    assert api.requests == [
        {
            "model": "test-model",
            "max_tokens": 123,
            "system": prompts.vacancy_parse_system(),
            "messages": [{"role": "user", "content": prompts.vacancy_parse_user("vacancy")}],
            "output_config": {"format": {"type": "json_schema", "schema": transform_schema(Vacancy)}},
        }
    ]


async def test_retry_sends_the_first_answer_and_its_errors(api: FakeApi, parser: VacancyParser) -> None:
    api.answers = [model_message(BAD_RANGE_TEXT), model_message(VALID_TEXT)]

    assert await parser.parse("vacancy") == VACANCY
    first, second = api.requests
    assert second == first | {
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": BAD_RANGE_TEXT},
            {"role": "user", "content": prompts.validation_fix(BAD_RANGE_ERRORS)},
        ]
    }


@pytest.mark.parametrize(
    ("first", "error"),
    [
        (model_message("not json"), "(response): Invalid JSON: "),
        (model_message(VALID_TEXT[:20], stop_reason="max_tokens"), "(response): was cut off"),
    ],
)
async def test_unreadable_answer_is_retried(api: FakeApi, parser: VacancyParser, first: Message, error: str) -> None:
    api.answers = [first, model_message(VALID_TEXT)]

    assert await parser.parse("vacancy") == VACANCY
    assert len(api.requests) == 2
    assert error in api.requests[1]["messages"][-1]["content"]


async def test_second_bad_answer_raises_with_its_own_errors(api: FakeApi, parser: VacancyParser) -> None:
    api.answers = [model_message(BAD_RANGE_TEXT), model_message(BAD_TITLE_TEXT)]

    with pytest.raises(VacancyParsingError, match="after one retry: title: ") as raised:
        await parser.parse("vacancy")

    assert raised.value.errors == BAD_TITLE_ERRORS
    assert len(api.requests) == 2


@pytest.mark.parametrize("earlier", [[], [model_message(BAD_RANGE_TEXT)]])
async def test_refusal_is_not_retried(api: FakeApi, parser: VacancyParser, earlier: list[Message]) -> None:
    api.answers = [*earlier, model_message(stop_reason="refusal"), model_message(VALID_TEXT)]

    with pytest.raises(NoModelAnswerError, match="refusal"):
        await parser.parse("vacancy")

    assert len(api.requests) == len(earlier) + 1


@pytest.mark.parametrize(
    ("texts", "report"),
    [
        ([VALID_TEXT], ParseReport(VACANCY, [Attempt(1, AttemptResult.VALID, [])])),
        (
            [BAD_RANGE_TEXT, VALID_TEXT],
            ParseReport(
                VACANCY,
                [Attempt(1, AttemptResult.INVALID, BAD_RANGE_ERRORS), Attempt(2, AttemptResult.VALID, [])],
            ),
        ),
        (
            [BAD_RANGE_TEXT, BAD_TITLE_TEXT],
            ParseReport(
                None,
                [
                    Attempt(1, AttemptResult.INVALID, BAD_RANGE_ERRORS),
                    Attempt(2, AttemptResult.INVALID, BAD_TITLE_ERRORS),
                ],
            ),
        ),
    ],
    ids=["valid", "corrected", "failed"],
)
async def test_report_lists_every_attempt(
    api: FakeApi, parser: VacancyParser, texts: list[str], report: ParseReport
) -> None:
    api.answers = [model_message(text) for text in texts]

    assert await parser.parse_with_report("vacancy") == report


@pytest.mark.parametrize(
    ("texts", "levels"),
    [
        ([VALID_TEXT], ["DEBUG"]),
        ([BAD_RANGE_TEXT, VALID_TEXT], ["DEBUG", "WARNING", "DEBUG", "INFO"]),
        ([BAD_RANGE_TEXT, BAD_TITLE_TEXT], ["DEBUG", "WARNING", "DEBUG", "WARNING"]),
    ],
    ids=["valid", "corrected", "failed"],
)
async def test_log_levels(
    api: FakeApi, parser: VacancyParser, caplog: pytest.LogCaptureFixture, texts: list[str], levels: list[str]
) -> None:
    caplog.set_level(logging.DEBUG, logger="job_matcher.parser")
    api.answers = [model_message(text) for text in texts]

    await parser.parse_with_report("vacancy")

    records = [record for record in caplog.records if record.name == "job_matcher.parser"]
    assert [record.levelname for record in records] == levels
    answers = [record.getMessage().split("answer: ")[1] for record in records if record.levelno == logging.DEBUG]
    assert answers == texts


async def test_warning_contains_the_errors(
    api: FakeApi, parser: VacancyParser, caplog: pytest.LogCaptureFixture
) -> None:
    api.answers = [model_message(BAD_RANGE_TEXT), model_message(VALID_TEXT)]

    await parser.parse("vacancy")

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == [f"Vacancy attempt 1 is INVALID: {BAD_RANGE_ERRORS}"]
