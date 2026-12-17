from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapModelRequestHandler
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, ToolDefinition
from pydantic_core import to_json

from ._properties import SHORT_KEY_INSTRUCTIONS, KeyGenerator, MinifiedProperties, letter_keys, minify_properties
from ._raw_output import parse_object

__all__ = ('MinifyToolArgs',)


@dataclass
class MinifyToolArgs(AbstractCapability[AgentDepsT]):
    """The model writes the arguments of function tool calls in short keys.

    - Property names are restored in the model response, so tools, message history, events and approvals use them.
    - Earlier tool calls and their retry feedback are sent to the model in short keys.
    - While a response streams, its parts and deltas show the short keys.

    ```python
    from pydantic_ai import Agent

    from pydantic_ai_minify import MinifyToolArgs

    agent = Agent('openai:gpt-6-luna', tools=[search_flights, book_flight], capabilities=[MinifyToolArgs()])
    ```
    """

    key_generator: KeyGenerator = field(default=letter_keys, repr=False)
    """Returns the short key for an index (0, 1, ...). Each index needs a different key."""

    short_key_instructions: str | None = SHORT_KEY_INSTRUCTIONS
    """Added to the agent's instructions. `None` leaves them out."""

    def get_instructions(self) -> str | None:
        return self.short_key_instructions

    async def prepare_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # Runs after history processors, and its changes are not saved to message history.
        params = request_context.model_request_parameters
        minified = self._minify(params.function_tools)
        tools = [
            replace(tool, parameters_json_schema=minified[tool.name].minified_schema) for tool in params.function_tools
        ]
        return replace(
            request_context,
            messages=_minify_messages(request_context.messages, minified),
            model_request_parameters=replace(params, function_tools=tools),
        )

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        # Before the handler, which leaves the minified tools in `request_context`.
        minified = self._minify(request_context.model_request_parameters.function_tools)
        # If this raises, as for a `ModelRetry` or a cut-off stream, message history keeps the short keys.
        response = await handler(request_context)
        parts = [_rename_args(part, minified, MinifiedProperties.restore) for part in response.parts]
        return replace(response, parts=parts)

    def _minify(self, tools: Sequence[ToolDefinition]) -> MinifiedByTool:
        return {
            tool.name: minify_properties(tool.parameters_json_schema, key_generator=self.key_generator)
            for tool in tools
        }


MinifiedByTool = Mapping[str, MinifiedProperties]


def _minify_messages(messages: Sequence[ModelMessage], minified: MinifiedByTool) -> list[ModelMessage]:
    """Minify tool call arguments and their retry feedback. `messages` is not mutated."""
    minified_messages: list[ModelMessage] = []
    calls: dict[str, ToolCallPart] = {}
    for message in messages:
        parts: list[Any] = []
        for part in message.parts:
            if isinstance(part, ToolCallPart):
                calls[part.tool_call_id] = part
                part = _rename_args(part, minified, MinifiedProperties.minify)
            elif (
                isinstance(part, ToolReturnPart)
                and part.outcome == 'retried'
                and (call := calls.get(part.tool_call_id)) is not None
            ):
                part = _minify_retry_feedback(part, call, minified)
            parts.append(part)
        unchanged = all(new is old for new, old in zip(parts, message.parts, strict=True))
        minified_messages.append(message if unchanged else replace(message, parts=parts))
    return minified_messages


def _rename_args(part: Any, minified: MinifiedByTool, rename: Callable[[MinifiedProperties, Any], Any]) -> Any:
    """Minify or restore the arguments of a function tool call. Other parts are returned unchanged."""
    if not isinstance(part, ToolCallPart) or part.tool_name not in minified:
        return part
    if (args := parse_object(part.args)) is None:
        return part  # no arguments, or not JSON: validation reports it
    args = rename(minified[part.tool_name], args)
    return replace(part, args=to_json(args).decode() if isinstance(part.args, str) else args)


def _minify_retry_feedback(part: ToolReturnPart, call: ToolCallPart, minified: MinifiedByTool) -> ToolReturnPart:
    """Minify the `loc` and `input` of the validation errors for `call`."""
    args = parse_object(call.args)
    if not isinstance(part.content, list) or call.tool_name not in minified or args is None:
        return part
    errors: list[Any] = []
    for error in part.content:
        loc, input_value = minified[call.tool_name].minify_error(error, args)
        # pydantic-ai leaves `input` out when it repeats a value.
        errors.append({**error, 'loc': list(loc), **({'input': input_value} if 'input' in error else {})})
    return replace(part, content=errors)
