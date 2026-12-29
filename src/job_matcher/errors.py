"""Errors raised when the model gives no usable vacancy, and the format of validation errors."""


def format_error(location: tuple[int | str, ...], message: str, root: str) -> str:
    """Return a line such as `requiredSkills[2]: message`; `root` stands for an empty location."""
    path = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in location)
    return f"{path.removeprefix('.') or root}: {message.removeprefix('Value error, ')}"


class NoModelAnswerError(Exception):
    """The model returned no usable text, for example because it refused to answer."""


class VacancyParsingError(Exception):
    """The model's answer is still invalid after the one retry; `errors` holds its `path: message` lines."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__(f"Vacancy still invalid after one retry: {'; '.join(errors)}")
        self.errors = errors
