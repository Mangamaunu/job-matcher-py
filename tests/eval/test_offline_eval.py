from eval.dataset import EvalCase, load_cases
from eval.recording import load_recording
from eval.runner import MIN_OVERALL_ACCURACY, REPORT_DIR, run_eval
from fake_anthropic import FakeApi, model_message
from job_matcher.parser import VacancyParser
from job_matcher.settings import Settings
from job_matcher.vacancy import Vacancy

REPORT_FILE = REPORT_DIR / "offline-eval-report.md"


async def test_recorded_answers_are_accurate_enough() -> None:
    """Replay the recorded answers through the real parser, including validation and the retry."""
    cases = load_cases()
    unused: dict[str, int] = {}

    async def replay(case: EvalCase) -> Vacancy:
        api = FakeApi(*(model_message(answer) for answer in load_recording(case.name).answers))
        async with api.client() as client:
            try:
                return await VacancyParser(client, Settings()).parse(case.text)
            finally:
                if api.answers:
                    unused[case.name] = len(api.answers)

    report = await run_eval(cases, replay)
    report.write(REPORT_FILE)

    assert report.vacancies == len(cases)
    assert unused == {}, "the parser didn't use every recorded answer; record the eval again"
    assert report.overall >= MIN_OVERALL_ACCURACY, f"see {REPORT_FILE}"
