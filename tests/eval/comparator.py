"""Field-by-field comparison of a parsed vacancy with its label.

Each field gets a score from 0 to 1:

- enums, `relocation` and the salary parts: 1 for an exact match, otherwise 0; `None` matches only `None`, and a
  missing salary counts as a salary whose parts are all `None`;
- `title` and `company`: 1 if the strings are equal after `normalize_text`;
- `location`: as `title`, and also 1 if the part before the first comma, usually the city, is equal;
- skills and languages: the F1 score of the two sets of names after `normalize_name`. Languages are compared by name
  only, not by level.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from statistics import fmean

from job_matcher.vacancy import Salary, Vacancy

_NOT_ALPHANUMERIC = re.compile(r"[\W_]+")
_NOT_PART_OF_NAME = re.compile(r"(?:[^\w+#]|_)+")


class Field(StrEnum):
    TITLE = "title"
    COMPANY = "company"
    LOCATION = "location"
    WORK_FORMAT = "workFormat"
    GRADE = "grade"
    SALARY_MIN = "salaryMin"
    SALARY_MAX = "salaryMax"
    SALARY_CURRENCY = "salaryCurrency"
    SALARY_PERIOD = "salaryPeriod"
    REQUIRED_SKILLS = "requiredSkills"
    NICE_TO_HAVE_SKILLS = "niceToHaveSkills"
    LANGUAGES = "languages"
    RELOCATION = "relocation"


@dataclass(frozen=True)
class SetScore:
    """How a parsed list compares with its label.

    An empty parsed list has precision 1, and an empty label has recall 1, so two empty lists score 1.
    `missing` holds the labelled names that weren't parsed, `extra` the parsed names that aren't in the label.
    """

    precision: float
    recall: float
    f1: float
    missing: list[str]
    extra: list[str]


@dataclass(frozen=True)
class FieldScore:
    """`expected` and `actual` are for display; `names` is set only for lists, whose `score` is its F1."""

    field: Field
    score: float
    expected: str
    actual: str
    names: SetScore | None = None

    @property
    def correct(self) -> bool:
        return self.score == 1


@dataclass(frozen=True)
class VacancyComparison:
    """One score per `Field`, in the order of the enum."""

    scores: list[FieldScore]

    def score(self, field: Field) -> FieldScore:
        return next(score for score in self.scores if score.field is field)

    @property
    def overall(self) -> float:
        """Mean of all field scores."""
        return fmean(score.score for score in self.scores)


def compare(expected: Vacancy, actual: Vacancy) -> VacancyComparison:
    expected_salary = expected.salary or Salary()
    actual_salary = actual.salary or Salary()
    return VacancyComparison(
        [
            _text(Field.TITLE, expected.title, actual.title),
            _text(Field.COMPANY, expected.company, actual.company),
            _location(expected.location, actual.location),
            _exact(Field.WORK_FORMAT, expected.work_format, actual.work_format),
            _exact(Field.GRADE, expected.grade, actual.grade),
            _exact(Field.SALARY_MIN, expected_salary.min, actual_salary.min),
            _exact(Field.SALARY_MAX, expected_salary.max, actual_salary.max),
            _exact(Field.SALARY_CURRENCY, expected_salary.currency, actual_salary.currency),
            _exact(Field.SALARY_PERIOD, expected_salary.period, actual_salary.period),
            _names(Field.REQUIRED_SKILLS, expected.required_skills, actual.required_skills),
            _names(Field.NICE_TO_HAVE_SKILLS, expected.nice_to_have_skills, actual.nice_to_have_skills),
            _names(
                Field.LANGUAGES,
                [language.language for language in expected.languages],
                [language.language for language in actual.languages],
            ),
            _exact(Field.RELOCATION, expected.relocation, actual.relocation),
        ]
    )


def normalize_text(value: str) -> str:
    """Make "Senior AI Engineer (B2B)" and "senior ai engineer - b2b" equal."""
    return _NOT_ALPHANUMERIC.sub(" ", _fold(value)).strip()


def normalize_name(value: str) -> str:
    """Make "Node.js", "NodeJS" and "node js" equal, but keep "C++" and "C#" apart from "C"."""
    return _NOT_PART_OF_NAME.sub("", _fold(value))


def score_names(expected: Iterable[str], actual: Iterable[str]) -> SetScore:
    """Compare two lists of names as sets, after normalising them."""
    expected_names = _normalized_names(expected)
    actual_names = _normalized_names(actual)
    missing = [name for name in expected_names if name not in actual_names]
    extra = [name for name in actual_names if name not in expected_names]
    matched = len(expected_names) - len(missing)
    precision = matched / len(actual_names) if actual_names else 1.0
    recall = matched / len(expected_names) if expected_names else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return SetScore(precision, recall, f1, missing, extra)


def _fold(value: str) -> str:
    return unicodedata.normalize("NFKC", value).lower()


def _normalized_names(names: Iterable[str]) -> list[str]:
    """Return the distinct names in their original order, without those that have no letters or digits left."""
    return list(dict.fromkeys(normalized for name in names if (normalized := normalize_name(name))))


def _exact(field: Field, expected: object, actual: object) -> FieldScore:
    return _all_or_nothing(field, expected == actual, expected, actual)


def _text(field: Field, expected: str, actual: str) -> FieldScore:
    return _all_or_nothing(field, normalize_text(expected) == normalize_text(actual), expected, actual)


def _location(expected: str | None, actual: str | None) -> FieldScore:
    if expected is None or actual is None:
        return _exact(Field.LOCATION, expected, actual)
    equal = normalize_text(expected) == normalize_text(actual) or _city(expected) == _city(actual)
    return _all_or_nothing(Field.LOCATION, equal, expected, actual)


def _city(location: str) -> str:
    return normalize_text(location.partition(",")[0])


def _names(field: Field, expected: list[str], actual: list[str]) -> FieldScore:
    names = score_names(expected, actual)
    return FieldScore(field, names.f1, ", ".join(expected), ", ".join(actual), names)


def _all_or_nothing(field: Field, equal: bool, expected: object, actual: object) -> FieldScore:
    return FieldScore(field, 1.0 if equal else 0.0, _display(expected), _display(actual))


def _display(value: object) -> str:
    """Write a single value as it looks in JSON, without quotes."""
    match value:
        case None:
            return "null"
        case bool():
            return str(value).lower()
        case Decimal():
            return f"{value:f}"
        case _:
            return str(value)
