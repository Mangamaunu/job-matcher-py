from decimal import Decimal
from enum import StrEnum
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from job_matcher.vacancy import Grade, LanguageRequirement, Salary, SalaryPeriod, Vacancy, WorkFormat

ENUM_VALUES = [
    (WorkFormat, ["OFFICE", "HYBRID", "REMOTE"]),
    (Grade, ["INTERN", "JUNIOR", "MIDDLE", "SENIOR", "LEAD", "PRINCIPAL"]),
    (SalaryPeriod, ["HOUR", "DAY", "MONTH", "YEAR"]),
]


@pytest.mark.parametrize(("enum_type", "values"), ENUM_VALUES)
def test_enum_schema_has_only_the_java_values(enum_type: type[StrEnum], values: list[str]) -> None:
    schema = TypeAdapter(enum_type).json_schema()

    assert schema["enum"] == values
    assert "description" not in schema


@pytest.mark.parametrize(("enum_type", "values"), ENUM_VALUES)
def test_enum_round_trips_through_json(enum_type: type[StrEnum], values: list[str]) -> None:
    adapter = TypeAdapter(enum_type)

    for value in values:
        assert adapter.dump_json(adapter.validate_json(f'"{value}"')) == f'"{value}"'.encode()


def test_enum_rejects_lower_case() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(WorkFormat).validate_json('"remote"')


@pytest.mark.parametrize("level", ["B2", None])
def test_language_requirement_accepts_stated_and_missing_level(level: str | None) -> None:
    requirement = LanguageRequirement.model_validate({"language": "Spanish", "level": level})

    assert requirement.language == "Spanish"
    assert requirement.level == level


def test_language_requirement_reads_omitted_level_as_none() -> None:
    assert LanguageRequirement.model_validate_json('{"language": "Italian"}').level is None


def test_language_requirement_trims_language() -> None:
    assert LanguageRequirement(language=" Spanish ", level=None).language == "Spanish"


@pytest.mark.parametrize(
    ("data", "field", "error_type"),
    [
        ({"language": "", "level": None}, "language", "string_too_short"),
        ({"language": "  ", "level": None}, "language", "string_too_short"),
        ({"language": None, "level": None}, "language", "string_type"),
        ({"level": "B2"}, "language", "missing"),
    ],
)
def test_language_requirement_rejects_invalid_data(data: dict[str, str | None], field: str, error_type: str) -> None:
    with pytest.raises(ValidationError) as caught:
        LanguageRequirement.model_validate(data)

    assert [(error["loc"], error["type"]) for error in caught.value.errors()] == [((field,), error_type)]


def test_language_requirement_schema_requires_only_language() -> None:
    schema = LanguageRequirement.model_json_schema()

    assert schema["required"] == ["language"]
    assert "description" not in schema
    assert {name: field["description"] for name, field in schema["properties"].items()} == {
        "language": "Language name in English, e.g. Spanish",
        "level": "Required level as stated, e.g. B2 or fluent; null if not stated",
    }


def test_salary_reads_every_field() -> None:
    salary = Salary.model_validate_json('{"min": 65000.50, "max": 90000, "currency": "EUR", "period": "YEAR"}')

    assert salary.min == Decimal("65000.50")
    assert salary.max == Decimal(90000)
    assert salary.currency == "EUR"
    assert salary.period is SalaryPeriod.YEAR


@pytest.mark.parametrize("data", [{}, {"min": None, "max": None, "currency": None, "period": None}])
def test_salary_reads_omitted_and_null_fields_as_none(data: dict[str, None]) -> None:
    salary = Salary.model_validate(data)

    assert (salary.min, salary.max, salary.currency, salary.period) == (None, None, None, None)


@pytest.mark.parametrize(
    "data",
    [{"min": 1, "max": 2}, {"min": 2, "max": 2}, {"min": 0, "max": 0}, {"min": 5}, {"max": 5}],
)
def test_salary_accepts_valid_range(data: dict[str, int]) -> None:
    Salary.model_validate(data)


@pytest.mark.parametrize(
    ("data", "field", "error_type"),
    [
        ({"min": -1}, "min", "greater_than_equal"),
        ({"max": -1}, "max", "greater_than_equal"),
        ({"currency": "eur"}, "currency", "string_pattern_mismatch"),
        ({"currency": "EURO"}, "currency", "string_pattern_mismatch"),
        ({"currency": "EUR\n"}, "currency", "string_pattern_mismatch"),
        ({"period": "WEEK"}, "period", "enum"),
    ],
)
def test_salary_rejects_invalid_field(data: dict[str, Any], field: str, error_type: str) -> None:
    with pytest.raises(ValidationError) as caught:
        Salary.model_validate(data)

    assert [(error["loc"], error["type"]) for error in caught.value.errors()] == [((field,), error_type)]


def test_salary_rejects_min_above_max() -> None:
    with pytest.raises(ValidationError) as caught:
        Salary.model_validate({"min": 3, "max": 2})

    [error] = caught.value.errors()
    assert error["loc"] == ()
    assert str(error["ctx"]["error"]) == "min must not be greater than max"


def test_salary_schema_describes_optional_fields() -> None:
    schema = Salary.model_json_schema()

    assert "required" not in schema
    assert "description" not in schema
    assert {name: field["description"] for name, field in schema["properties"].items()} == {
        "min": "Lower bound, or the single amount when only one is given",
        "max": "Upper bound",
        "currency": "ISO 4217 currency code, e.g. EUR",
        "period": "Time unit the amounts are quoted for",
    }


def vacancy_json(**overrides: Any) -> dict[str, Any]:
    return {
        "title": "AI Engineer",
        "company": "Acme",
        "workFormat": "REMOTE",
        "requiredSkills": ["Python"],
        "niceToHaveSkills": [],
        "languages": [],
        **overrides,
    }


def test_vacancy_round_trips_through_camel_case_json() -> None:
    data = vacancy_json(
        location="Barcelona, Spain",
        grade="SENIOR",
        salary={"min": 65000, "max": 90000.5, "currency": "EUR", "period": "YEAR"},
        niceToHaveSkills=["Docker"],
        languages=[{"language": "English", "level": "C1"}],
        relocation=False,
    )

    vacancy = Vacancy.model_validate(data)

    assert vacancy.work_format is WorkFormat.REMOTE
    assert vacancy.grade is Grade.SENIOR
    assert vacancy.required_skills == ["Python"]
    assert vacancy.nice_to_have_skills == ["Docker"]
    assert vacancy.model_dump(mode="json", by_alias=True) == data


def test_vacancy_can_be_built_with_python_names() -> None:
    vacancy = Vacancy(
        title="AI Engineer",
        company="Acme",
        work_format=WorkFormat.REMOTE,
        required_skills=["Python"],
        nice_to_have_skills=[],
        languages=[],
    )

    assert vacancy == Vacancy.model_validate(vacancy_json())


def test_vacancy_reads_omitted_nullable_fields_as_none() -> None:
    vacancy = Vacancy.model_validate(vacancy_json())

    assert (vacancy.location, vacancy.grade, vacancy.salary, vacancy.relocation) == (None, None, None, None)


@pytest.mark.parametrize("field", ["title", "company", "workFormat", "requiredSkills", "niceToHaveSkills", "languages"])
@pytest.mark.parametrize("omitted", [True, False], ids=["omitted", "null"])
def test_vacancy_rejects_absent_required_field(field: str, omitted: bool) -> None:
    data = vacancy_json(**{field: None})
    if omitted:
        del data[field]

    with pytest.raises(ValidationError) as caught:
        Vacancy.model_validate(data)

    assert [error["loc"] for error in caught.value.errors()] == [(field,)]


@pytest.mark.parametrize(
    ("overrides", "location"),
    [
        ({"title": " "}, ("title",)),
        ({"company": ""}, ("company",)),
        ({"requiredSkills": ["Python", " "]}, ("requiredSkills", 1)),
        ({"niceToHaveSkills": [""]}, ("niceToHaveSkills", 0)),
        ({"languages": [{"language": ""}]}, ("languages", 0, "language")),
        ({"salary": {"currency": "eur"}}, ("salary", "currency")),
        ({"salary": {"min": 3, "max": 2}}, ("salary",)),
        ({"grade": "senior"}, ("grade",)),
    ],
)
def test_vacancy_reports_where_invalid_value_is(overrides: dict[str, Any], location: tuple[str | int, ...]) -> None:
    with pytest.raises(ValidationError) as caught:
        Vacancy.model_validate(vacancy_json(**overrides))

    assert [error["loc"] for error in caught.value.errors()] == [location]


def test_vacancy_schema_describes_fields_and_requires_non_nullable_ones() -> None:
    schema = Vacancy.model_json_schema()

    assert schema["required"] == ["title", "company", "workFormat", "requiredSkills", "niceToHaveSkills", "languages"]
    assert "description" not in schema
    assert {name: field["description"] for name, field in schema["properties"].items()} == {
        "title": "Job title as written in the vacancy",
        "company": "Hiring company",
        "location": "City and/or country, or the region allowed for remote work; null if not stated",
        "workFormat": "Office, hybrid or remote",
        "grade": "Seniority level; null if not stated",
        "salary": "Salary details; null if no salary is mentioned",
        "requiredSkills": "Skills listed as mandatory",
        "niceToHaveSkills": "Skills listed as a plus",
        "languages": "Human languages required",
        "relocation": "True if relocation support is offered, false if explicitly not, null if not mentioned",
    }


@pytest.mark.parametrize(
    ("overrides", "location"),
    [
        ({"remote": True}, ("remote",)),
        ({"salary": {"bonus": 1}}, ("salary", "bonus")),
        ({"languages": [{"language": "English", "native": True}]}, ("languages", 0, "native")),
    ],
)
def test_vacancy_rejects_unknown_field(overrides: dict[str, Any], location: tuple[str | int, ...]) -> None:
    with pytest.raises(ValidationError) as caught:
        Vacancy.model_validate(vacancy_json(**overrides))

    assert [(error["loc"], error["type"]) for error in caught.value.errors()] == [(location, "extra_forbidden")]


def test_vacancy_schema_closes_every_object() -> None:
    schema = Vacancy.model_json_schema()
    objects = [schema, schema["$defs"]["Salary"], schema["$defs"]["LanguageRequirement"]]

    assert [item["additionalProperties"] for item in objects] == [False, False, False]
