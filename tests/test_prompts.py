import pytest

from job_matcher import prompts

SPECIAL_CHARACTERS = "Pay: $100k, $errors, ${bonus}, {braces}, 100%"


def test_system_prompt_keeps_literal_dollar_sign() -> None:
    prompt = prompts.vacancy_parse_system()

    assert prompt.startswith("You extract structured data from job vacancy texts.")
    assert 'USD for "$" unless' in prompt


@pytest.mark.parametrize("text", ["AI Engineer at Acme", "Line one\nLine two", SPECIAL_CHARACTERS])
def test_user_prompt_wraps_vacancy_text_unchanged(text: str) -> None:
    assert prompts.vacancy_parse_user(text) == (
        f"Extract the fields from this vacancy:\n\n<vacancy>\n{text}\n</vacancy>\n"
    )


def test_validation_fix_lists_one_error_per_line() -> None:
    errors = ["salary.currency: must be upper case", f"title: {SPECIAL_CHARACTERS}"]

    prompt = prompts.validation_fix(errors)

    assert prompt.startswith("Your previous answer failed validation.")
    assert f"\n\n{errors[0]}\n{errors[1]}\n\nReturn the corrected object." in prompt
