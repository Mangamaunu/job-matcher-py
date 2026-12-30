"""Field-level accuracy over the eval dataset, rendered as the same Markdown report as in the Java version."""

from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import fmean

from eval.comparator import Field, FieldScore, SetScore, VacancyComparison


class AccuracyReport:
    """Collects one comparison or failure per vacancy. A vacancy whose parse failed scores 0 on every field."""

    def __init__(self) -> None:
        self.comparisons: dict[str, VacancyComparison] = {}
        self.failures: dict[str, str] = {}

    @property
    def vacancies(self) -> int:
        return len(self.comparisons) + len(self.failures)

    @property
    def overall(self) -> float:
        """Mean of the field accuracies, so every field weighs the same."""
        return fmean(self.accuracy(field) for field in Field)

    def accuracy(self, field: Field) -> float:
        """Mean score of the field across all vacancies, failed ones included."""
        if not self.vacancies:
            return 0.0
        return sum(score.score for score in self._scores(field)) / self.vacancies

    def to_markdown(self) -> str:
        failed = f" ({len(self.failures)} failed to parse, scored 0)" if self.failures else ""
        lines = [
            "# Field-level accuracy",
            "",
            f"Vacancies: {self.vacancies}{failed}  ",
            f"Overall accuracy: **{self.overall:.1%}**",
            "",
            *self._field_table(),
            "",
            *self._vacancy_table(),
            "",
            *self._differences(),
        ]
        return "\n".join(lines) + "\n"

    def write(self, file: Path) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(self.to_markdown(), encoding="utf-8")

    def _scores(self, field: Field) -> list[FieldScore]:
        return [comparison.score(field) for comparison in self.comparisons.values()]

    def _field_table(self) -> list[str]:
        lines = [
            "## By field",
            "",
            "Lists score their F1. Precision and recall are means over the vacancies that parsed.",
            "",
            "| Field | Accuracy | Correct | Precision | Recall |",
            "|---|---:|---:|---:|---:|",
        ]
        for field in Field:
            scores = self._scores(field)
            correct = sum(score.correct for score in scores)
            names = [score.names for score in scores if score.names is not None]
            precision = _mean_percent(names, lambda score: score.precision)
            recall = _mean_percent(names, lambda score: score.recall)
            lines.append(
                f"| {field} | {self.accuracy(field):.1%} | {correct}/{self.vacancies} | {precision} | {recall} |"
            )
        return lines

    def _vacancy_table(self) -> list[str]:
        lines = ["## By vacancy", "", "| Vacancy | Accuracy | Fields not fully correct |", "|---|---:|---|"]
        for vacancy, comparison in self.comparisons.items():
            fields = ", ".join(score.field for score in comparison.scores if not score.correct)
            lines.append(f"| {vacancy} | {comparison.overall:.1%} | {fields} |")
        for vacancy, reason in self.failures.items():
            lines.append(f"| {vacancy} | 0.0% | parse failed: {_table_cell(reason)} |")
        return lines

    def _differences(self) -> list[str]:
        sections = []
        for vacancy, comparison in self.comparisons.items():
            differences = [_difference(score) for score in comparison.scores if not score.correct]
            if differences:
                sections.append("\n".join([f"### {vacancy}", "", *differences]))
        return ["## Differences", "", "\n\n".join(sections) or "None."]


def _difference(score: FieldScore) -> str:
    if score.names is None:
        return f"- {score.field}: expected `{score.expected}`, got `{score.actual}`"
    missing = ", ".join(score.names.missing)
    extra = ", ".join(score.names.extra)
    return f"- {score.field} (F1 {score.score:.1%}): missing [{missing}], extra [{extra}]"


def _mean_percent(names: Iterable[SetScore], value: Callable[[SetScore], float]) -> str:
    """Return an empty string for a field that isn't a list."""
    values = [value(score) for score in names]
    return f"{fmean(values):.1%}" if values else ""


def _table_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
