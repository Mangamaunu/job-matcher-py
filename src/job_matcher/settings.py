"""Application settings, read from environment variables."""

import os
from typing import Self

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Every setting has a default, and its alias is the environment variable that overrides it.

    `call_timeout` limits one HTTP call to the model; `request_timeout` limits a whole parse request,
    including the second attempt. Both are in seconds.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    model: str = Field(default="claude-sonnet-5-5", alias="ANTHROPIC_MODEL")
    max_tokens: int = Field(default=4096, gt=0, alias="ANTHROPIC_MAX_TOKENS")
    call_timeout: float = Field(default=60.0, gt=0, allow_inf_nan=False, alias="ANTHROPIC_TIMEOUT")
    request_timeout: float = Field(default=60.0, gt=0, allow_inf_nan=False, alias="REQUEST_TIMEOUT")

    @classmethod
    def from_env(cls) -> Self:
        """Read the environment; a blank variable counts as unset."""
        return cls.model_validate({name: value for name, value in os.environ.items() if value.strip()})
