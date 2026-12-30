"""Recorded model answers, one file per vacancy: the live eval writes them and the offline eval replays them."""

import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from anthropic import AsyncAnthropic
from anthropic.types import Message, MessageParam
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from eval.dataset import EVAL_DIR
from job_matcher.parser import VacancyParser
from job_matcher.settings import Settings

RECORDED_DIR = EVAL_DIR / "recorded"


@dataclass(frozen=True)
class ModelCall:
    """`seconds` includes the SDK's own retries."""

    message: Message
    seconds: float

    @property
    def text(self) -> str:
        """The last text block, which is the one the parser reads; empty if there is none."""
        return next((block.text for block in reversed(self.message.content) if block.type == "text"), "")


class RecordingParser(VacancyParser):
    """The real parser, which also keeps every answer of the model."""

    def __init__(self, client: AsyncAnthropic, settings: Settings) -> None:
        super().__init__(client, settings)
        self.calls: list[ModelCall] = []

    async def _ask(self, messages: Iterable[MessageParam]) -> Message:
        start = time.perf_counter()
        message = await super()._ask(messages)
        self.calls.append(ModelCall(message, time.perf_counter() - start))
        return message


class Recording(BaseModel):
    """`answers` holds the text of each answer in call order: two if the parser asked for a correction."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    model: str
    recorded_on: str
    answers: list[str]

    @classmethod
    def of(cls, calls: list[ModelCall], recorded_on: str) -> Self:
        return cls(model=calls[-1].message.model, recorded_on=recorded_on, answers=[call.text for call in calls])

    def save(self, vacancy: str, folder: Path = RECORDED_DIR) -> None:
        """Write the recording, replacing an earlier one."""
        (folder / f"{vacancy}.json").write_text(self.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8")


def load_recording(vacancy: str, folder: Path = RECORDED_DIR) -> Recording:
    return Recording.model_validate_json((folder / f"{vacancy}.json").read_text(encoding="utf-8"))


def calls_to_markdown(calls_by_vacancy: dict[str, list[ModelCall]]) -> str:
    """Summarise the retries, tokens and time of a live run."""
    calls = [call for vacancy_calls in calls_by_vacancy.values() for call in vacancy_calls]
    vacancies = len(calls_by_vacancy)
    rows = {
        "Model": ", ".join(sorted({call.message.model for call in calls})),
        "Calls": len(calls),
        "Vacancies that needed a retry": sum(len(vacancy_calls) > 1 for vacancy_calls in calls_by_vacancy.values()),
        "Input tokens": sum(call.message.usage.input_tokens for call in calls),
        "Output tokens": sum(call.message.usage.output_tokens for call in calls),
        "Mean time per vacancy": f"{sum(call.seconds for call in calls) / vacancies:.1f} s" if vacancies else "",
    }
    return "\n".join(["## Model calls", "", "| | |", "|---|---:|", *(f"| {k} | {v} |" for k, v in rows.items())]) + "\n"
