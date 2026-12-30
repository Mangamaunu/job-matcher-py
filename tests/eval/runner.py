"""Runs a parser over the eval dataset."""

from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path

from eval.comparator import compare
from eval.dataset import EvalCase
from eval.report import AccuracyReport
from job_matcher.errors import NoModelAnswerError, VacancyParsingError
from job_matcher.vacancy import Vacancy

REPORT_DIR = Path(__file__).parents[2] / "reports"

MIN_OVERALL_ACCURACY = 0.85
"""The same limit as in the Java version, a few points below its first live run (89.0%)."""


async def run_eval(cases: Iterable[EvalCase], parse: Callable[[EvalCase], Awaitable[Vacancy]]) -> AccuracyReport:
    """Parse each case and compare the result with its label.

    A case without a usable answer is a failure in the report. Any other exception stops the eval, since it points to
    a broken setup rather than a wrong answer.
    """
    report = AccuracyReport()
    for case in cases:
        try:
            report.comparisons[case.name] = compare(case.expected, await parse(case))
        except (VacancyParsingError, NoModelAnswerError) as error:
            report.failures[case.name] = str(error)
    return report
