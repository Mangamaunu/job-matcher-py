"""The eval dataset in `tests/resources/eval`: each posting's text with its label. See the README there."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from job_matcher.vacancy import Vacancy

EVAL_DIR = Path(__file__).parents[1] / "resources" / "eval"


@dataclass(frozen=True)
class EvalCase:
    """`name` is the file name without extension, `text` is what the parser gets, `expected` is the label."""

    name: str
    text: str
    expected: Vacancy


def load_cases() -> list[EvalCase]:
    """Return all cases, ordered by name."""
    return [_load_case(path) for path in sorted((EVAL_DIR / "vacancies").glob("*.txt"))]


def posting_text(file_text: str) -> str:
    """Drop the first line, which names the source, and the blank lines after it."""
    source, _, text = file_text.partition("\n")
    if not source.startswith("# source:"):
        raise ValueError("A vacancy file must start with its '# source:' line")
    return text.strip()


def _load_case(vacancy_file: Path) -> EvalCase:
    name = vacancy_file.stem
    label = (EVAL_DIR / "expected" / f"{name}.yaml").read_text(encoding="utf-8")
    return EvalCase(
        name=name,
        text=posting_text(vacancy_file.read_text(encoding="utf-8")),
        expected=Vacancy.model_validate(yaml.safe_load(label)),
    )
