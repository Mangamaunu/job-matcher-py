"""Prompt texts, rendered from the files in `prompts/`.

Every file is read on import, so a missing one stops the application at startup.
"""

from importlib.resources import files
from string import Template


def _read(name: str) -> str:
    return files("job_matcher").joinpath("prompts", name).read_text(encoding="utf-8")


_VACANCY_PARSE_SYSTEM = _read("vacancy_parse_system.md")
_VACANCY_PARSE_USER = Template(_read("vacancy_parse_user.md"))
_VALIDATION_FIX = Template(_read("validation_fix.md"))


def vacancy_parse_system() -> str:
    """Return the text as is: it contains a literal `$`, which `Template` would reject."""
    return _VACANCY_PARSE_SYSTEM


def vacancy_parse_user(vacancy_text: str) -> str:
    return _VACANCY_PARSE_USER.substitute(vacancy_text=vacancy_text)


def validation_fix(errors: list[str]) -> str:
    """Render the request to fix an invalid answer; each error is written as `path: message`."""
    return _VALIDATION_FIX.substitute(errors="\n".join(errors))
