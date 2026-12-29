from collections.abc import Iterator
from typing import Any

import pytest
from anthropic import transform_schema

from job_matcher.vacancy import Vacancy

ALLOWED_KEYWORDS = {
    "$defs",
    "$ref",
    "additionalProperties",
    "anyOf",
    "description",
    "enum",
    "items",
    "properties",
    "required",
    "title",
    "type",
}


@pytest.fixture
def schema() -> dict[str, Any]:
    return transform_schema(Vacancy)


def subschemas(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    children = [*node.get("$defs", {}).values(), *node.get("properties", {}).values(), *node.get("anyOf", [])]
    if "items" in node:
        children.append(node["items"])
    for child in children:
        yield from subschemas(child)


def test_uses_only_supported_keywords(schema: dict[str, Any]) -> None:
    assert {keyword for node in subschemas(schema) for keyword in node} <= ALLOWED_KEYWORDS


def test_closes_every_object(schema: dict[str, Any]) -> None:
    objects = [node for node in subschemas(schema) if node.get("type") == "object"]

    assert len(objects) == 3
    assert all(node["additionalProperties"] is False for node in objects)


def test_requires_only_non_nullable_fields(schema: dict[str, Any]) -> None:
    assert schema["required"] == ["title", "company", "workFormat", "requiredSkills", "niceToHaveSkills", "languages"]
    assert schema["$defs"]["LanguageRequirement"]["required"] == ["language"]
    assert "required" not in schema["$defs"]["Salary"]


def test_lists_enum_values(schema: dict[str, Any]) -> None:
    definitions = schema["$defs"]

    assert definitions["WorkFormat"]["enum"] == ["OFFICE", "HYBRID", "REMOTE"]
    assert definitions["Grade"]["enum"] == ["INTERN", "JUNIOR", "MIDDLE", "SENIOR", "LEAD", "PRINCIPAL"]
    assert definitions["SalaryPeriod"]["enum"] == ["HOUR", "DAY", "MONTH", "YEAR"]


@pytest.mark.parametrize("field", ["min", "max"])
def test_salary_amount_is_number_or_null(schema: dict[str, Any], field: str) -> None:
    assert schema["$defs"]["Salary"]["properties"][field]["anyOf"] == [{"type": "number"}, {"type": "null"}]


def test_descriptions_do_not_mention_defaults(schema: dict[str, Any]) -> None:
    assert not [node for node in subschemas(schema) if "default" in node.get("description", "")]
