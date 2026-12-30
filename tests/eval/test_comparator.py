from decimal import Decimal
from typing import Any

import pytest

from eval.comparator import Field, FieldScore, compare, normalize_name, normalize_text, score_names
from job_matcher.vacancy import Grade, LanguageRequirement, Salary, SalaryPeriod, Vacancy, WorkFormat


def salary(
    minimum: str | None, maximum: str | None, currency: str | None = "EUR", period: SalaryPeriod | None = None
) -> Salary:
    return Salary(
        min=None if minimum is None else Decimal(minimum),
        max=None if maximum is None else Decimal(maximum),
        currency=currency,
        period=period,
    )


LABEL = Vacancy(
    title="Senior AI Engineer (B2B)",
    company="Space Inch",
    location="Barcelona, Spain",
    work_format=WorkFormat.HYBRID,
    grade=Grade.SENIOR,
    salary=salary("70000", "100000", "EUR", SalaryPeriod.YEAR),
    required_skills=["Python", "Node.js", "RAG", "Kubernetes"],
    nice_to_have_skills=["C++", "LoRA"],
    languages=[LanguageRequirement(language="English", level="fluent")],
    relocation=True,
)

SALARY_FIELDS = [Field.SALARY_MIN, Field.SALARY_MAX, Field.SALARY_CURRENCY, Field.SALARY_PERIOD]


def changed(**fields: Any) -> Vacancy:
    return LABEL.model_copy(update=fields)


def score(field: Field, parsed: Vacancy, label: Vacancy = LABEL) -> FieldScore:
    return compare(label, parsed).score(field)


def test_identical_vacancy_scores_one_on_every_field() -> None:
    comparison = compare(LABEL, LABEL)

    assert [field_score.field for field_score in comparison.scores] == list(Field)
    assert all(field_score.correct for field_score in comparison.scores)
    assert comparison.overall == 1


@pytest.mark.parametrize(
    ("title", "correct"),
    [
        ("Senior AI Engineer (B2B)", True),
        ("senior ai engineer - b2b", True),
        ("  Senior   AI Engineer B2B", True),
        ("Senior_AI_Engineer_B2B", True),
        ("Senior AI Engineer", False),
        ("Senior AI Engineers (B2B)", False),
    ],
)
def test_title_ignores_case_spacing_and_punctuation(title: str, correct: bool) -> None:
    assert score(Field.TITLE, changed(title=title)).correct is correct


@pytest.mark.parametrize(("company", "correct"), [("space-inch", True), ("SpaceInch", False)])
def test_company_is_compared_like_the_title(company: str, correct: bool) -> None:
    assert score(Field.COMPANY, changed(company=company)).correct is correct


@pytest.mark.parametrize(
    ("location", "correct"),
    [
        ("Barcelona, Spain", True),
        ("barcelona,spain", True),
        ("Barcelona Spain", True),
        ("Barcelona", True),
        ("Barcelona, Catalonia, Spain", True),
        ("Madrid, Spain", False),
        ("Spain", False),
        (None, False),
    ],
)
def test_location_matches_as_a_whole_or_by_city(location: str | None, correct: bool) -> None:
    assert score(Field.LOCATION, changed(location=location)).correct is correct


def test_not_stated_matches_only_not_stated() -> None:
    label = changed(location=None, grade=None, relocation=None, salary=None)
    parsed = label.model_copy(update={"location": "Barcelona", "grade": Grade.MIDDLE, "relocation": False})

    assert compare(label, label).overall == 1
    for field in (Field.LOCATION, Field.GRADE, Field.RELOCATION):
        assert score(field, parsed, label).score == 0


def test_enums_are_compared_exactly() -> None:
    parsed = changed(work_format=WorkFormat.REMOTE, grade=Grade.LEAD)

    assert score(Field.WORK_FORMAT, parsed) == FieldScore(Field.WORK_FORMAT, 0, "HYBRID", "REMOTE")
    assert score(Field.GRADE, parsed) == FieldScore(Field.GRADE, 0, "SENIOR", "LEAD")


def test_salary_amounts_are_compared_by_value() -> None:
    parsed = changed(salary=salary("70000.00", "1.0E5"))

    assert score(Field.SALARY_MIN, parsed).correct
    assert score(Field.SALARY_MAX, parsed).correct


def test_each_salary_part_is_scored_separately() -> None:
    parsed = changed(salary=salary("70000", None, None, SalaryPeriod.MONTH))

    assert [score(field, parsed).score for field in SALARY_FIELDS] == [1, 0, 0, 0]


def test_missing_salary_counts_as_all_parts_not_stated() -> None:
    no_salary = changed(salary=None)

    assert compare(no_salary, changed(salary=salary(None, None, None))).overall == 1
    assert [score(field, no_salary).score for field in SALARY_FIELDS] == [0, 0, 0, 0]


def test_skills_are_scored_with_precision_recall_and_f1() -> None:
    field_score = score(Field.REQUIRED_SKILLS, changed(required_skills=["Python", "RAG", "Docker"]))
    names = field_score.names

    assert names is not None
    assert names.precision == pytest.approx(2 / 3)
    assert names.recall == pytest.approx(2 / 4)
    assert names.f1 == pytest.approx(4 / 7)
    assert names.missing == ["nodejs", "kubernetes"]
    assert names.extra == ["docker"]
    assert field_score.score == names.f1
    assert not field_score.correct


def test_skills_that_normalize_to_the_same_name_count_once() -> None:
    assert score(Field.NICE_TO_HAVE_SKILLS, changed(nice_to_have_skills=["c++", "C++", "LoRA", "lora"])).correct


@pytest.mark.parametrize(
    ("expected", "actual", "precision", "recall", "f1"),
    [
        ([], [], 1, 1, 1),
        ([], ["Python"], 0, 1, 0),
        (["Python"], [], 1, 0, 0),
        (["Python"], ["Java"], 0, 0, 0),
        (["Python"], ["Python", "--"], 1, 1, 1),
    ],
    ids=["both empty", "extra only", "nothing parsed", "nothing in common", "name without letters"],
)
def test_score_names_edge_cases(
    expected: list[str], actual: list[str], precision: float, recall: float, f1: float
) -> None:
    names = score_names(expected, actual)

    assert (names.precision, names.recall, names.f1) == (precision, recall, f1)


def test_languages_are_compared_by_name_only() -> None:
    other_level = changed(languages=[LanguageRequirement(language="english", level="C1")])
    extra_language = changed(languages=[*LABEL.languages, LanguageRequirement(language="Spanish")])

    assert score(Field.LANGUAGES, other_level).correct
    names = score(Field.LANGUAGES, extra_language).names
    assert names is not None
    assert (names.precision, names.recall, names.extra) == (0.5, 1, ["spanish"])


@pytest.mark.parametrize(
    ("values", "normalized"),
    [
        (["Node.js", "NodeJS", " node js ", "node_js"], "nodejs"),
        (["CI/CD", "ci-cd"], "cicd"),
        (["C"], "c"),
        (["C++"], "c++"),
        (["C#"], "c#"),
        (["Español"], "español"),
        (["\uff30\uff39\uff34\uff28\uff2f\uff2e", "Python"], "python"),
    ],
)
def test_normalize_name(values: list[str], normalized: str) -> None:
    assert {normalize_name(value) for value in values} == {normalized}


def test_normalize_text_keeps_words_apart() -> None:
    assert normalize_text(" R&D: C++ / Node.js_Dev ") == "r d c node js dev"


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        (Field.SALARY_MIN, "70000"),
        (Field.SALARY_MAX, "100000"),
        (Field.RELOCATION, "true"),
        (Field.REQUIRED_SKILLS, "Python, Node.js, RAG, Kubernetes"),
        (Field.LANGUAGES, "English"),
    ],
)
def test_values_are_displayed_as_in_json(field: Field, expected: str) -> None:
    parsed = changed(salary=salary("7E4", None), relocation=None)

    assert score(field, parsed).expected == expected
    assert score(Field.SALARY_MIN, parsed).actual == "70000"
    assert score(Field.SALARY_MAX, parsed).actual == "null"
    assert score(Field.RELOCATION, parsed).actual == "null"


def test_overall_is_the_mean_of_all_field_scores() -> None:
    parsed = changed(grade=Grade.LEAD, required_skills=["Python", "RAG"])

    assert compare(LABEL, parsed).overall == pytest.approx((11 + 0 + 2 / 3) / len(Field))
