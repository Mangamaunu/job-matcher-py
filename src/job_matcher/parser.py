"""Vacancy parsing with Claude and native structured output."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from anthropic import AsyncAnthropic, transform_schema
from anthropic.types import Message, MessageParam, OutputConfigParam
from pydantic import ValidationError

from job_matcher import prompts
from job_matcher.errors import NoModelAnswerError, VacancyParsingError
from job_matcher.settings import Settings
from job_matcher.vacancy import Vacancy

_log = logging.getLogger(__name__)


_OUTPUT_CONFIG: OutputConfigParam = {"format": {"type": "json_schema", "schema": transform_schema(Vacancy)}}


class AttemptResult(StrEnum):
    VALID = "VALID"
    """A `Vacancy` that passes validation."""

    UNREADABLE = "UNREADABLE"
    """Not a complete JSON document."""

    INVALID = "INVALID"
    """A JSON document that is not a valid `Vacancy`."""


@dataclass(frozen=True)
class Attempt:
    """One model call: `number` is 1 for the first answer and 2 for the corrected one."""

    number: int
    result: AttemptResult
    errors: list[str]


@dataclass(frozen=True)
class ParseReport:
    """`vacancy` is `None` if the corrected answer is still invalid; `attempts` has one entry per model call."""

    vacancy: Vacancy | None
    attempts: list[Attempt]


@dataclass(frozen=True)
class _Answer:
    """`vacancy` is `None` unless the result is `VALID`; `errors` holds `path: message` lines."""

    text: str
    vacancy: Vacancy | None
    result: AttemptResult
    errors: list[str]


def _vacancy_message(vacancy_text: str) -> MessageParam:
    return {"role": "user", "content": prompts.vacancy_parse_user(vacancy_text)}


def _format_path(location: tuple[int | str, ...]) -> str:
    """Write the path as `requiredSkills[2]` or `salary.currency`; the whole answer is `(response)`."""
    path = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in location)
    return path.removeprefix(".") or "(response)"


def _format_errors(error: ValidationError) -> list[str]:
    """Return sorted `path: message` lines without the prefix Pydantic puts before a validator's own message."""
    return sorted(
        f"{_format_path(details['loc'])}: {details['msg'].removeprefix('Value error, ')}" for details in error.errors()
    )


def _read_answer(message: Message) -> _Answer:
    """Validate the last text block of the model's message.

    An answer cut off at `max_tokens` is unreadable, even if its text happens to be valid JSON.

    Raises:
        NoModelAnswerError: if there is no text, or the model stopped for a reason that makes it unusable.
    """
    text = next((block.text for block in reversed(message.content) if block.type == "text"), "")
    if message.stop_reason not in ("end_turn", "max_tokens") or not text.strip():
        raise NoModelAnswerError(f"The model returned no usable answer (stop_reason: {message.stop_reason})")
    if message.stop_reason == "max_tokens":
        return _Answer(text, None, AttemptResult.UNREADABLE, ["(response): was cut off at the output token limit"])
    try:
        return _Answer(text, Vacancy.model_validate_json(text), AttemptResult.VALID, [])
    except ValidationError as error:
        unreadable = any(details["type"] == "json_invalid" for details in error.errors())
        result = AttemptResult.UNREADABLE if unreadable else AttemptResult.INVALID
        return _Answer(text, None, result, _format_errors(error))


class VacancyParser:
    """Extracts a `Vacancy` from vacancy text.

    Calls `messages.create()` rather than `messages.parse()`: `parse()` raises on an invalid answer and loses its
    text, which the request to fix the answer has to quote.
    """

    def __init__(self, client: AsyncAnthropic, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def parse(self, vacancy_text: str) -> Vacancy:
        """Parse the text, giving the model one chance to correct an invalid answer.

        Raises:
            VacancyParsingError: if the corrected answer is still invalid.
            NoModelAnswerError: if the model gives no usable answer.
        """
        report = await self.parse_with_report(vacancy_text)
        if report.vacancy is None:
            raise VacancyParsingError(report.attempts[-1].errors)
        return report.vacancy

    async def parse_with_report(self, vacancy_text: str) -> ParseReport:
        """Parse like `parse()`, but report every attempt and don't raise if the corrected answer is still invalid.

        Raises:
            NoModelAnswerError: if the model gives no usable answer.
        """
        question = _vacancy_message(vacancy_text)
        first = await self._attempt(1, [question])
        attempts = [Attempt(1, first.result, first.errors)]
        if first.vacancy is not None:
            return ParseReport(first.vacancy, attempts)

        second = await self._attempt(
            2,
            [
                question,
                {"role": "assistant", "content": first.text},
                {"role": "user", "content": prompts.validation_fix(first.errors)},
            ],
        )
        attempts.append(Attempt(2, second.result, second.errors))
        if second.vacancy is not None:
            _log.info("Vacancy parsed on attempt 2 after correcting: %s", first.errors)
        return ParseReport(second.vacancy, attempts)

    async def _attempt(self, number: int, messages: Iterable[MessageParam]) -> _Answer:
        answer = _read_answer(await self._ask(messages))
        _log.debug("Vacancy attempt %d answer: %s", number, answer.text)
        if answer.errors:
            _log.warning("Vacancy attempt %d is %s: %s", number, answer.result, answer.errors)
        return answer

    async def _ask(self, messages: Iterable[MessageParam]) -> Message:
        """Send the conversation, leaving `thinking` and `effort` at the model's defaults, as the Java version does."""
        return await self._client.messages.create(
            model=self._settings.model,
            max_tokens=self._settings.max_tokens,
            system=prompts.vacancy_parse_system(),
            messages=messages,
            output_config=_OUTPUT_CONFIG,
        )
