"""Errors raised when the model gives no usable vacancy."""


class NoModelAnswerError(Exception):
    """The model returned no usable text, for example because it refused to answer."""


class VacancyParsingError(Exception):
    """The model's answer is still invalid after the one retry; `errors` holds its `path: message` lines."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__(f"Vacancy still invalid after one retry: {'; '.join(errors)}")
        self.errors = errors
