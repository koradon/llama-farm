from typing import Any

from pydantic import BaseModel, Field, field_validator

GENERATION_FIELDS = (
    "temperature",
    "thinking_budget_tokens",
    "top_p",
    "top_k",
    "max_tokens",
    "chat_template_kwargs",
    "response_format",
    "reasoning_effort",
)


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    session_id: str | None = None
    task_type: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    thinking_budget_tokens: int | None = Field(default=None, ge=-1, le=2**31 - 1)
    top_p: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=-(2**31), le=2**31 - 1)
    max_tokens: int | None = Field(default=None, gt=0)
    chat_template_kwargs: dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = Field(default=None, min_length=1)

    @field_validator("thinking_budget_tokens", "top_p", "top_k", mode="before")
    @classmethod
    def reject_boolean_generation_controls(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("generation control must be numeric")
        return value

    def unset_generation_fields(self) -> set[str]:
        """Names of the optional generation parameters the client did not set.

        Backends exclude these from the payload they build so an unset parameter is omitted
        rather than sent as `null`, leaving the backend's own default in force.
        """
        return {name for name in GENERATION_FIELDS if getattr(self, name) is None}
