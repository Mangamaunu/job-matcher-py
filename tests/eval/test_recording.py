from pathlib import Path

import pytest

from eval.recording import ModelCall, Recording, RecordingParser, calls_to_markdown, load_recording
from fake_anthropic import FakeApi, model_message
from job_matcher.errors import NoModelAnswerError
from job_matcher.settings import Settings
from job_matcher.vacancy import Vacancy, WorkFormat

VACANCY = Vacancy(
    title="Ingeniería de IA",
    company="Acme",
    work_format=WorkFormat.REMOTE,
    required_skills=["Python"],
    nice_to_have_skills=[],
    languages=[],
)
VALID_TEXT = VACANCY.model_dump_json(by_alias=True)


async def test_parser_keeps_every_answer() -> None:
    parser = RecordingParser(FakeApi(model_message("{}"), model_message(VALID_TEXT)).client(), Settings())

    assert await parser.parse("vacancy") == VACANCY
    assert [call.text for call in parser.calls] == ["{}", VALID_TEXT]
    assert all(call.seconds > 0 for call in parser.calls)


async def test_parser_keeps_an_answer_without_text() -> None:
    parser = RecordingParser(FakeApi(model_message(stop_reason="refusal")).client(), Settings())

    with pytest.raises(NoModelAnswerError):
        await parser.parse("vacancy")

    assert [call.text for call in parser.calls] == [""]


def test_saved_recording_can_be_loaded(tmp_path: Path) -> None:
    calls = [ModelCall(model_message("not json"), 1), ModelCall(model_message("ignored", VALID_TEXT), 1)]

    Recording.of(calls, "2026-12-30").save("01-acme", tmp_path)

    assert load_recording("01-acme", tmp_path) == Recording(
        model="test", recorded_on="2026-12-30", answers=["not json", VALID_TEXT]
    )
    file_text = (tmp_path / "01-acme.json").read_text(encoding="utf-8")
    assert file_text.startswith('{\n  "model": "test",\n  "recordedOn": "2026-12-30",\n  "answers": [\n')
    assert "Ingeniería" in file_text


def test_calls_are_summarised() -> None:
    call = ModelCall(model_message(VALID_TEXT), 1.5)

    assert calls_to_markdown({"01-first-try": [call], "02-retried": [call, call]}) == (
        "## Model calls\n\n| | |\n|---|---:|\n"
        "| Model | test |\n"
        "| Calls | 3 |\n"
        "| Vacancies that needed a retry | 1 |\n"
        "| Input tokens | 3 |\n"
        "| Output tokens | 3 |\n"
        "| Mean time per vacancy | 2.2 s |\n"
    )
