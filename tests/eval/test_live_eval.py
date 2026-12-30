import os
from datetime import date

import pytest
from anthropic import AsyncAnthropic

from eval.dataset import EvalCase, load_cases
from eval.recording import ModelCall, Recording, RecordingParser, calls_to_markdown
from eval.runner import MIN_OVERALL_ACCURACY, REPORT_DIR, run_eval
from job_matcher.settings import Settings
from job_matcher.vacancy import Vacancy

REPORT_FILE = REPORT_DIR / "eval-report.md"


@pytest.mark.live
async def test_live_answers_are_accurate_enough() -> None:
    """Parse the whole dataset with the real model (billed); `EVAL_RECORD=1` also saves the answers for replay."""
    record = os.environ.get("EVAL_RECORD") == "1"
    today = date.today().isoformat()
    settings = Settings.from_env()
    cases = load_cases()
    calls: dict[str, list[ModelCall]] = {}

    async with AsyncAnthropic(timeout=settings.call_timeout) as client:

        async def parse(case: EvalCase) -> Vacancy:
            parser = RecordingParser(client, settings)
            try:
                return await parser.parse(case.text)
            finally:
                calls[case.name] = parser.calls
                if record and parser.calls:
                    Recording.of(parser.calls, today).save(case.name)

        report = await run_eval(cases, parse)

    report.write(REPORT_FILE)
    with REPORT_FILE.open("a", encoding="utf-8") as file:
        file.write("\n" + calls_to_markdown(calls))

    assert report.vacancies == len(cases)
    assert report.overall >= MIN_OVERALL_ACCURACY, f"see {REPORT_FILE}"
