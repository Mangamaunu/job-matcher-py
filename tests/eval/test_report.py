from pathlib import Path

import pytest

from eval.comparator import Field, compare
from eval.dataset import EvalCase
from eval.report import AccuracyReport
from eval.runner import run_eval
from job_matcher.errors import NoModelAnswerError, VacancyParsingError
from job_matcher.vacancy import Vacancy, WorkFormat

LABEL = Vacancy(
    title="AI Engineer",
    company="Acme",
    work_format=WorkFormat.REMOTE,
    required_skills=["Python", "RAG"],
    nice_to_have_skills=[],
    languages=[],
)
PARSED = LABEL.model_copy(update={"location": "Spain", "required_skills": ["Python", "Go"]})

MARKDOWN = """\
# Field-level accuracy

Vacancies: 3 (1 failed to parse, scored 0)\x20\x20
Overall accuracy: **62.8%**

## By field

Lists score their F1. Precision and recall are means over the vacancies that parsed.

| Field | Accuracy | Correct | Precision | Recall |
|---|---:|---:|---:|---:|
| title | 66.7% | 2/3 |  |  |
| company | 66.7% | 2/3 |  |  |
| location | 33.3% | 1/3 |  |  |
| workFormat | 66.7% | 2/3 |  |  |
| grade | 66.7% | 2/3 |  |  |
| salaryMin | 66.7% | 2/3 |  |  |
| salaryMax | 66.7% | 2/3 |  |  |
| salaryCurrency | 66.7% | 2/3 |  |  |
| salaryPeriod | 66.7% | 2/3 |  |  |
| requiredSkills | 50.0% | 1/3 | 75.0% | 75.0% |
| niceToHaveSkills | 66.7% | 2/3 | 100.0% | 100.0% |
| languages | 66.7% | 2/3 | 100.0% | 100.0% |
| relocation | 66.7% | 2/3 |  |  |

## By vacancy

| Vacancy | Accuracy | Fields not fully correct |
|---|---:|---|
| 01-same | 100.0% |  |
| 02-different | 88.5% | location, requiredSkills |
| 03-failed | 0.0% | parse failed: a \\| b c |

## Differences

### 02-different

- location: expected `null`, got `Spain`
- requiredSkills (F1 50.0%): missing [rag], extra [go]
"""


@pytest.fixture
def report() -> AccuracyReport:
    report = AccuracyReport()
    report.comparisons["01-same"] = compare(LABEL, LABEL)
    report.comparisons["02-different"] = compare(LABEL, PARSED)
    report.failures["03-failed"] = "a | b\nc"
    return report


def test_failed_vacancy_scores_zero_on_every_field(report: AccuracyReport) -> None:
    assert report.vacancies == 3
    assert report.accuracy(Field.TITLE) == pytest.approx(2 / 3)
    assert report.accuracy(Field.REQUIRED_SKILLS) == pytest.approx(1.5 / 3)
    assert report.overall == pytest.approx((11 * 2 / 3 + 1 / 3 + 1.5 / 3) / 13)


def test_markdown(report: AccuracyReport) -> None:
    assert report.to_markdown() == MARKDOWN


def test_markdown_without_differences() -> None:
    report = AccuracyReport()
    report.comparisons["01-same"] = compare(LABEL, LABEL)

    assert "Vacancies: 1  \nOverall accuracy: **100.0%**\n" in report.to_markdown()
    assert report.to_markdown().endswith("## Differences\n\nNone.\n")


def test_empty_report_has_no_accuracy() -> None:
    assert AccuracyReport().overall == 0


def test_write_creates_the_folder(report: AccuracyReport, tmp_path: Path) -> None:
    file = tmp_path / "reports" / "report.md"

    report.write(file)

    assert file.read_text(encoding="utf-8") == MARKDOWN


CASES = [EvalCase(name, name, LABEL) for name in ("01-valid", "02-invalid", "03-refused", "04-valid")]


async def test_run_eval_reports_unusable_answers_and_goes_on() -> None:
    errors = {"02-invalid": VacancyParsingError(["title: Field required"]), "03-refused": NoModelAnswerError("refusal")}

    async def parse(case: EvalCase) -> Vacancy:
        if case.name in errors:
            raise errors[case.name]
        return PARSED

    report = await run_eval(CASES, parse)

    assert list(report.comparisons) == ["01-valid", "04-valid"]
    assert report.comparisons["01-valid"] == compare(LABEL, PARSED)
    assert report.failures == {name: str(error) for name, error in errors.items()}


async def test_run_eval_stops_on_any_other_error() -> None:
    async def parse(case: EvalCase) -> Vacancy:
        raise ConnectionError(case.name)

    with pytest.raises(ConnectionError, match="01-valid"):
        await run_eval(CASES, parse)
