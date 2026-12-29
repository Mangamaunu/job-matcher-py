"""HTTP API of the vacancy parser."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from anthropic import AsyncAnthropic
from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field, field_validator

from job_matcher.parser import VacancyParser
from job_matcher.settings import Settings
from job_matcher.vacancy import Vacancy


class ParseRequest(BaseModel):
    text: str = Field(max_length=50_000, description="Vacancy text")

    @field_validator("text")
    @classmethod
    def _check_not_blank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("must not be blank")
        return text


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create the parser at startup and close its HTTP connections at shutdown."""
    settings = Settings.from_env()
    async with AsyncAnthropic(timeout=settings.call_timeout) as client:
        app.state.parser = VacancyParser(client, settings)
        yield


app = FastAPI(title="Job matcher", lifespan=_lifespan)


def get_parser(request: Request) -> VacancyParser:
    parser: VacancyParser = request.app.state.parser
    return parser


@app.post("/api/vacancies/parse")
async def parse_vacancy(body: ParseRequest, parser: Annotated[VacancyParser, Depends(get_parser)]) -> Vacancy:
    """Extract the structured fields of a vacancy from its text."""
    return await parser.parse(body.text)
