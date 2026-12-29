"""HTTP API of the vacancy parser."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Annotated, Any

from anthropic import APIError, APIStatusError, AsyncAnthropic
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from job_matcher.errors import NoModelAnswerError, VacancyParsingError, format_error
from job_matcher.parser import VacancyParser
from job_matcher.settings import Settings
from job_matcher.vacancy import Vacancy

_log = logging.getLogger(__name__)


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
        app.state.settings = settings
        app.state.parser = VacancyParser(client, settings)
        yield


app = FastAPI(title="Job matcher", lifespan=_lifespan)


def get_parser(request: Request) -> VacancyParser:
    parser: VacancyParser = request.app.state.parser
    return parser


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the server is running; doesn't call the model."""
    return {"status": "UP"}


@app.post(
    "/api/vacancies/parse",
    responses={
        400: {"description": "Invalid request"},
        422: {"description": "The model's answer is still invalid after one correction"},
        502: {"description": "The model provider failed or gave no usable answer"},
        504: {"description": "The model didn't answer in time"},
    },
)
async def parse_vacancy(
    body: ParseRequest,
    parser: Annotated[VacancyParser, Depends(get_parser)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Vacancy:
    """Extract the structured fields of a vacancy from its text."""
    async with asyncio.timeout(settings.request_timeout):
        return await parser.parse(body.text)


def _problem(status: HTTPStatus, title: str, detail: str, **extra: Any) -> JSONResponse:
    """Build an RFC 9457 error response; `extra` adds fields to the standard ones."""
    return JSONResponse(
        {"type": "about:blank", "title": title, "status": status, "detail": detail, **extra},
        status_code=status,
        media_type="application/problem+json",
    )


def _format_request_error(details: dict[str, Any]) -> str:
    """Drop the leading `body`, and for broken JSON also the character position that follows it."""
    location = () if details["type"] == "json_invalid" else details["loc"][1:]
    return format_error(location, details["msg"], root="(request)")


@app.exception_handler(RequestValidationError)
async def _handle_invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    errors = sorted(_format_request_error(details) for details in error.errors())
    return _problem(HTTPStatus.BAD_REQUEST, "Bad Request", "Invalid request content.", errors=errors)


@app.exception_handler(VacancyParsingError)
async def _handle_invalid_answer(_: Request, error: VacancyParsingError) -> JSONResponse:
    return _problem(
        HTTPStatus.UNPROCESSABLE_CONTENT,
        "Vacancy could not be parsed",
        "The model's answer was still invalid after one correction attempt.",
        errors=error.errors,
    )


@app.exception_handler(APIError)
async def _handle_provider_error(_: Request, error: APIError) -> JSONResponse:
    """Report a failed model call, with the provider's HTTP status if it sent one."""
    _log.error("Language model provider call failed", exc_info=error)
    extra = {"providerStatus": error.status_code} if isinstance(error, APIStatusError) else {}
    return _problem(
        HTTPStatus.BAD_GATEWAY,
        "Language model provider error",
        "The language model provider failed to answer.",
        **extra,
    )


@app.exception_handler(NoModelAnswerError)
async def _handle_no_answer(_: Request, error: NoModelAnswerError) -> JSONResponse:
    _log.error("%s", error)
    return _problem(
        HTTPStatus.BAD_GATEWAY, "Language model provider error", "The language model returned no usable answer."
    )


@app.exception_handler(TimeoutError)
async def _handle_timeout(_: Request, error: TimeoutError) -> JSONResponse:
    _log.error("Request to the language model timed out")
    return _problem(HTTPStatus.GATEWAY_TIMEOUT, "Language model timeout", "The language model didn't answer in time.")
