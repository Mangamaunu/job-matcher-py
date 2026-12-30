import re

import pytest

from eval.dataset import EVAL_DIR, EvalCase, load_cases, posting_text

CASES = load_cases()

SOURCE_LINE = re.compile(r"# source: https://\S+ \| retrieved: \d{4}-\d{2}-\d{2}")


def names(folder: str, extension: str) -> list[str]:
    return sorted(path.stem for path in (EVAL_DIR / folder).glob(f"*{extension}"))


def test_loads_fifteen_cases_in_order() -> None:
    assert len(CASES) == 15
    assert [case.name for case in CASES] == names("vacancies", ".txt")


@pytest.mark.parametrize(("folder", "extension"), [("expected", ".yaml"), ("recorded", ".json")])
def test_every_vacancy_has_a_label_and_a_recording(folder: str, extension: str) -> None:
    assert names(folder, extension) == [case.name for case in CASES]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_vacancy_file_is_a_source_line_and_the_posting(case: EvalCase) -> None:
    source, _, posting = (EVAL_DIR / "vacancies" / f"{case.name}.txt").read_text(encoding="utf-8").partition("\n")

    assert SOURCE_LINE.fullmatch(source)
    assert case.text == posting.strip()
    assert case.text.startswith("title: ")
    assert sum(1 for line in case.text.splitlines() if line.strip()) > 10


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_label_lists_every_skill_once(case: EvalCase) -> None:
    skills = [skill.lower() for skill in case.expected.required_skills + case.expected.nice_to_have_skills]

    assert sorted(skills) == sorted(set(skills))


def test_label_is_read_with_all_its_fields() -> None:
    [case] = [case for case in CASES if case.name == "14-lexroom"]

    assert case.expected.model_dump(mode="json", by_alias=True) == {
        "title": "Senior AI Engineer",
        "company": "Lexroom",
        "location": "Barcelona, Spain",
        "workFormat": "HYBRID",
        "grade": "SENIOR",
        "salary": {"min": 70000, "max": 100000, "currency": "EUR", "period": "YEAR"},
        "requiredSkills": [
            "ML pipelines",
            "Python",
            "LLM",
            "Deep learning",
            "Full-text search",
            "Vector databases",
            "Retrieval systems",
        ],
        "niceToHaveSkills": ["MLOps", "Model deployment", "LLM pre-training"],
        "languages": [{"language": "English", "level": "fluent"}],
        "relocation": None,
    }


@pytest.mark.parametrize(
    ("file_text", "expected"),
    [
        ("# source: link\n\n\ntitle: A\n\nText\n", "title: A\n\nText"),
        ("# source: link\n", ""),
        ("# source: link", ""),
    ],
    ids=["posting", "no posting", "no line break"],
)
def test_posting_text_drops_the_source_line(file_text: str, expected: str) -> None:
    assert posting_text(file_text) == expected


@pytest.mark.parametrize("file_text", ["", "title: A\nText", "\n# source: link\nText"])
def test_posting_text_requires_the_source_line(file_text: str) -> None:
    with pytest.raises(ValueError, match="'# source:' line"):
        posting_text(file_text)
