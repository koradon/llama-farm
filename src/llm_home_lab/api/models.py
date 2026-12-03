from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Discriminator,
    Field,
    StrictBool,
    Tag,
    field_validator,
    model_validator,
)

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


NonBlankString = Annotated[str, Field(pattern=r"\S")]


class FunctionName(BaseModel):
    name: NonBlankString


class FunctionDefinition(FunctionName):
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: StrictBool | None = None


class FunctionTool(BaseModel):
    type: Literal["function"]
    function: FunctionDefinition


class NamedToolChoice(BaseModel):
    type: Literal["function"]
    function: FunctionName


class FunctionCall(FunctionName):
    arguments: str


class ToolCall(BaseModel):
    id: NonBlankString
    type: Literal["function"]
    function: FunctionCall


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


TextContent = str | Annotated[list[TextPart], Field(min_length=1)]


class AssistantToolMessage(BaseModel):
    role: Literal["assistant"]
    content: TextContent | None = None
    tool_calls: list[ToolCall] | None = None
    name: str | None = None

    @model_validator(mode="after")
    def require_content_or_calls(self) -> "AssistantToolMessage":
        if self.content is None and not self.tool_calls:
            raise ValueError("assistant message requires content or tool calls")
        return self


class ToolResultMessage(BaseModel):
    role: Literal["tool"]
    content: TextContent
    tool_call_id: NonBlankString
    name: str | None = None


def _message_kind(message: Any) -> str | None:
    if isinstance(message, dict):
        if "tool_calls" in message:
            return None if "tool_call_id" in message else "assistant_tool"
        if message.get("role") == "tool" or "tool_call_id" in message:
            return "tool_result"
    if isinstance(message, AssistantToolMessage):
        return "assistant_tool"
    if isinstance(message, ToolResultMessage):
        return "tool_result"
    return "text"


ChatMessage = Annotated[
    Annotated[Message, Tag("text")]
    | Annotated[AssistantToolMessage, Tag("assistant_tool")]
    | Annotated[ToolResultMessage, Tag("tool_result")],
    Discriminator(_message_kind),
]


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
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
    tools: list[FunctionTool] | None = None
    tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None = None
    parallel_tool_calls: StrictBool | None = None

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

    def backend_payload(self, exclude: set[str]) -> dict[str, object]:
        fields = self.model_dump(
            exclude=exclude | self.unset_generation_fields(), exclude_unset=True
        )
        # Preserve the original field order and the two historically nullable defaults.
        return {
            "model": self.model,
            "messages": fields["messages"],
            "session_id": self.session_id,
            "task_type": self.task_type,
        } | fields
