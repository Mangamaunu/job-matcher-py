"""Structured vacancy data extracted from a job posting.

Pydantic copies class docstrings into the JSON schema sent to the model, so the classes here have none:
only descriptions meant for the model belong in the schema.
"""

from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    WithJsonSchema,
    model_validator,
)
from pydantic.alias_generators import to_camel


class WorkFormat(StrEnum):
    OFFICE = "OFFICE"
    """On site every working day."""

    HYBRID = "HYBRID"
    """Part of the week on site, part remote."""

    REMOTE = "REMOTE"
    """Fully remote, possibly limited to some countries or time zones."""


class Grade(StrEnum):
    INTERN = "INTERN"
    JUNIOR = "JUNIOR"
    MIDDLE = "MIDDLE"
    SENIOR = "SENIOR"

    LEAD = "LEAD"
    """Lead or staff engineer, including team leads."""

    PRINCIPAL = "PRINCIPAL"
    """Principal engineer or above."""


class SalaryPeriod(StrEnum):
    HOUR = "HOUR"
    DAY = "DAY"
    MONTH = "MONTH"
    YEAR = "YEAR"


def _omit_defaults(schema: dict[str, Any]) -> None:
    """Drop `default` keys, which the SDK would otherwise append to the field descriptions."""
    for field in schema["properties"].values():
        field.pop("default", None)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_omit_defaults)


NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class LanguageRequirement(_StrictModel):
    language: NonBlankStr = Field(description="Language name in English, e.g. Spanish")
    level: str | None = Field(
        default=None, description="Required level as stated, e.g. B2 or fluent; null if not stated"
    )


CurrencyCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]


def _to_json_number(amount: Decimal) -> int | float:
    return int(amount) if amount == amount.to_integral_value() else float(amount)


Amount = Annotated[
    Decimal,
    Field(ge=0),
    PlainSerializer(_to_json_number, when_used="json"),
    WithJsonSchema({"type": "number"}),
]


class Salary(_StrictModel):
    min: Amount | None = Field(default=None, description="Lower bound, or the single amount when only one is given")
    max: Amount | None = Field(default=None, description="Upper bound")
    currency: CurrencyCode | None = Field(default=None, description="ISO 4217 currency code, e.g. EUR")
    period: SalaryPeriod | None = Field(default=None, description="Time unit the amounts are quoted for")

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min must not be greater than max")
        return self


class Vacancy(_StrictModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    title: NonBlankStr = Field(description="Job title as written in the vacancy")
    company: NonBlankStr = Field(description="Hiring company")
    location: str | None = Field(
        default=None, description="City and/or country, or the region allowed for remote work; null if not stated"
    )
    work_format: WorkFormat = Field(description="Office, hybrid or remote")
    grade: Grade | None = Field(default=None, description="Seniority level; null if not stated")
    salary: Salary | None = Field(default=None, description="Salary details; null if no salary is mentioned")
    required_skills: list[NonBlankStr] = Field(description="Skills listed as mandatory")
    nice_to_have_skills: list[NonBlankStr] = Field(description="Skills listed as a plus")
    languages: list[LanguageRequirement] = Field(description="Human languages required")
    relocation: bool | None = Field(
        default=None,
        description="True if relocation support is offered, false if explicitly not, null if not mentioned",
    )
