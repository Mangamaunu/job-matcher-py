import pytest
from pydantic import ValidationError

from job_matcher.settings import Settings

VARIABLES = ("ANTHROPIC_MODEL", "ANTHROPIC_MAX_TOKENS", "ANTHROPIC_TIMEOUT", "REQUEST_TIMEOUT")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_defaults_match_the_java_version() -> None:
    settings = Settings.from_env()

    assert settings.model == "claude-sonnet-5-5"
    assert settings.max_tokens == 4096
    assert settings.call_timeout == 60
    assert settings.request_timeout == 60


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in zip(VARIABLES, ("claude-opus-5-6", "100", "2.5", "7"), strict=True):
        monkeypatch.setenv(name, value)

    assert Settings.from_env() == Settings(model="claude-opus-5-6", max_tokens=100, call_timeout=2.5, request_timeout=7)


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_variable_counts_as_unset(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    for name in VARIABLES:
        monkeypatch.setenv(name, blank)

    assert Settings.from_env() == Settings()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ANTHROPIC_MAX_TOKENS", "abc"),
        ("ANTHROPIC_MAX_TOKENS", "0"),
        ("ANTHROPIC_TIMEOUT", "-1"),
        ("REQUEST_TIMEOUT", "0"),
        ("REQUEST_TIMEOUT", "nan"),
        ("REQUEST_TIMEOUT", "inf"),
    ],
)
def test_invalid_value_is_rejected_with_the_variable_name(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name):
        Settings.from_env()
