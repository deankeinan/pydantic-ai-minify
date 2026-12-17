from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from pydantic import ValidationError
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, RawOutput
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.output import OutputContext
from pydantic_ai.tools import AgentDepsT
from pydantic_core import InitErrorDetails, PydanticCustomError, to_json

from ._properties import SHORT_KEY_INSTRUCTIONS, KeyGenerator, MinifiedProperties, letter_keys, minify_properties
from ._raw_output import parse_object

__all__ = ('MinifyOutputType',)


@dataclass
class MinifyOutputType(AbstractCapability[AgentDepsT]):
    """The model writes structured output in short keys.

    - Covers tool, native and prompted output.
    - Property names are restored before validation, so `result.output` is your `output_type`.
    - Retry feedback uses the short keys.
    - Message history keeps the raw output, in short keys.

    ```python
    from pydantic_ai import Agent

    from pydantic_ai_minify import MinifyOutputType

    agent = Agent('openai:gpt-6-luna', output_type=Invoice, capabilities=[MinifyOutputType()])
    ```
    """

    key_generator: KeyGenerator = field(default=letter_keys, repr=False)
    """Returns the short key for an index (0, 1, ...). Each index needs a different key."""

    short_key_instructions: str | None = SHORT_KEY_INSTRUCTIONS
    """Added to the description of the output. `None` leaves them out."""

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        params = request_context.model_request_parameters
        output_object = params.output_object
        params = replace(
            params,
            output_tools=[
                replace(
                    tool,
                    parameters_json_schema=self._minify(tool.parameters_json_schema).minified_schema,
                    description=self._with_instructions(tool.description),
                )
                for tool in params.output_tools
            ],
            output_object=output_object
            and replace(
                output_object,
                json_schema=self._minify(output_object.json_schema).minified_schema,
                description=self._with_instructions(output_object.description),
            ),
        )
        return replace(request_context, model_request_parameters=params)

    async def before_output_validate(
        self, ctx: RunContext[AgentDepsT], *, output_context: OutputContext, output: RawOutput
    ) -> RawOutput:
        minified = self._minified_for(output_context)
        if minified is None:
            return output
        data = parse_object(output, partial=ctx.partial_output)
        if data is None:
            return output  # not JSON: validation reports it
        restored = minified.restore(data)
        # Text stays text: strict mode accepts a date string from JSON text, but not from a dict.
        return to_json(restored).decode() if isinstance(output, str) else restored

    async def on_output_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        error: ValidationError | ModelRetry,
    ) -> Any:
        minified = self._minified_for(output_context)
        if minified is None or not isinstance(error, ValidationError):
            raise error
        data = parse_object(output)
        errors: list[InitErrorDetails] = []
        for details in error.errors():
            loc, input_value = minified.minify_error(details, output if data is None else data)
            # A custom error can carry the type and message of any other error.
            context = {**details.get('ctx', {}), '_message': details['msg']}
            custom_error = PydanticCustomError(details['type'], '{_message}', context)  # pyright: ignore[reportArgumentType]
            errors.append({'type': custom_error, 'loc': loc, 'input': input_value})
        raise ValidationError.from_exception_data(error.title, errors) from error

    def _minified_for(self, output_context: OutputContext) -> MinifiedProperties | None:
        """`None` for output without a schema, such as text or an image."""
        if output_context.tool_def is not None:
            return self._minify(output_context.tool_def.parameters_json_schema)
        if output_context.object_def is not None:
            return self._minify(output_context.object_def.json_schema)
        return None

    def _minify(self, schema: dict[str, Any]) -> MinifiedProperties:
        return minify_properties(schema, key_generator=self.key_generator)

    def _with_instructions(self, description: str | None) -> str | None:
        return ' '.join(filter(None, [description, self.short_key_instructions])) or None
