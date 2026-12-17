from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import date
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_ai import Agent, NativeOutput, PromptedOutput
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel

from pydantic_ai_minify import SHORT_KEY_INSTRUCTIONS, MinifyOutputType

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return 'asyncio'


class Address(BaseModel):
    street_name: str = Field(description='Street and number')
    postal_code: str


class Person(BaseModel):
    """A person."""

    full_name: str = Field(description='First and last name')
    age: int
    home: Address
    tags: dict[str, int] = {}


PERSON = Person(full_name='Ada Lovelace', age=36, home=Address(street_name='12 St James Sq', postal_code='SW1'))
# The same person in short keys.
PERSON_SHORT = {'a': 'Ada Lovelace', 'b': 36, 'c': {'e': '12 St James Sq', 'f': 'SW1'}, 'd': {}}


def output_tool_responder(args: Any):
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [tool] = info.output_tools
        assert list(tool.parameters_json_schema['properties']) == ['a', 'b', 'c', 'd']
        return ModelResponse(parts=[ToolCallPart(tool.name, args)])

    return respond


@pytest.mark.parametrize('args', [PERSON_SHORT, json.dumps(PERSON_SHORT)], ids=['dict-args', 'json-args'])
async def test_tool_output(args: Any):
    agent = Agent(FunctionModel(output_tool_responder(args)), output_type=Person, capabilities=[MinifyOutputType()])
    result = await agent.run('who?')
    assert result.output == PERSON


async def test_tool_output_schema_sent_to_model():
    seen: dict[str, Any] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen['schema'] = info.output_tools[0].parameters_json_schema
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, PERSON_SHORT)])

    agent = Agent(FunctionModel(respond), output_type=Person, capabilities=[MinifyOutputType()])
    await agent.run('who?')
    assert seen['schema']['properties']['a'] == {'description': 'full_name: First and last name', 'type': 'string'}
    assert seen['schema']['properties']['c'] == {'description': 'home', '$ref': '#/$defs/Address'}
    assert seen['schema']['required'] == ['a', 'b', 'c']


@pytest.mark.parametrize('fenced', [False, True])
async def test_native_output(fenced: bool):
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output_object = info.model_request_parameters.output_object
        assert output_object is not None
        assert list(output_object.json_schema['properties']) == ['a', 'b', 'c', 'd']
        text = json.dumps(PERSON_SHORT)
        return ModelResponse(parts=[TextPart(f'```json\n{text}\n```' if fenced else text)])

    agent = Agent(FunctionModel(respond), output_type=NativeOutput(Person), capabilities=[MinifyOutputType()])
    result = await agent.run('who?')
    assert result.output == PERSON


async def test_prompted_output():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.instructions is not None
        assert '"a": {"description": "full_name: First and last name"' in info.instructions
        assert '"full_name":' not in info.instructions
        return ModelResponse(parts=[TextPart(json.dumps(PERSON_SHORT))])

    agent = Agent(FunctionModel(respond), output_type=PromptedOutput(Person), capabilities=[MinifyOutputType()])
    result = await agent.run('who?')
    assert result.output == PERSON


class Cat(BaseModel):
    kind: Literal['cat'] = 'cat'
    meow_volume: int


class Dog(BaseModel):
    kind: Literal['dog'] = 'dog'
    bark_volume: int


async def test_tool_output_union():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        dog_tool = next(t for t in info.output_tools if t.name.endswith('Dog'))
        return ModelResponse(parts=[ToolCallPart(dog_tool.name, {'a': 'dog', 'b': 7})])

    agent = Agent(FunctionModel(respond), output_type=[Cat, Dog], capabilities=[MinifyOutputType()])
    result = await agent.run('pet?')
    assert result.output == Dog(bark_volume=7)


def keys_in(schema: Any) -> dict[str, str]:
    """Short key by property name, read from the descriptions."""
    found: dict[str, str] = {}
    if isinstance(schema, dict):
        for key, sub in schema.get('properties', {}).items():
            found[sub['description'].split(':')[0]] = key
        schema = list(schema.values())
    for value in schema if isinstance(schema, list) else []:
        found.update(keys_in(value))
    return found


async def test_native_output_union():
    # pydantic-ai wraps a native union as {"result": {"kind": ..., "data": ...}}. Those keys are minified too.
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        k = keys_in(info.model_request_parameters.output_object.json_schema)  # type: ignore[union-attr]
        assert {'result', 'kind', 'data', 'meow_volume', 'bark_volume'} == set(k)
        raw_output = json.dumps({k['result']: {k['kind']: 'Dog', k['data']: {k['kind']: 'dog', k['bark_volume']: 9}}})
        assert 'bark_volume' not in raw_output
        return ModelResponse(parts=[TextPart(raw_output)])

    agent = Agent(FunctionModel(respond), output_type=NativeOutput([Cat, Dog]), capabilities=[MinifyOutputType()])
    result = await agent.run('pet?')
    assert result.output == Dog(bark_volume=9)


async def test_scalar_output_wrapper():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [tool] = info.output_tools
        assert list(tool.parameters_json_schema['properties']) == ['a']
        return ModelResponse(parts=[ToolCallPart(tool.name, {'a': [1, 2, 3]})])

    agent = Agent(FunctionModel(respond), output_type=list[int], capabilities=[MinifyOutputType()])
    result = await agent.run('numbers?')
    assert result.output == [1, 2, 3]


async def test_output_function():
    def make_person(full_name: str, age: int) -> str:
        return f'{full_name} ({age})'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'a': 'Ada', 'b': 36})])

    agent = Agent(FunctionModel(respond), output_type=make_person, capabilities=[MinifyOutputType()])
    result = await agent.run('who?')
    assert result.output == 'Ada (36)'


def retry_feedback_sent(messages: list[ModelMessage]) -> str:
    """The retry feedback that ends a model request: a tool result for tool output, a user prompt otherwise."""
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    [part] = [p for p in request.parts if isinstance(p, (ToolReturnPart, UserPromptPart))]
    return part.model_response_str() if isinstance(part, ToolReturnPart) else str(part.content)


def errors_in(text: str) -> dict[tuple[str | int, ...], dict[str, Any]]:
    """The validation errors in retry feedback, by `loc`."""
    errors = json.loads(text[text.index('[') : text.rindex(']') + 1])
    return {tuple(error['loc']): error for error in errors}


def is_retry_feedback(part: Any) -> bool:
    return isinstance(part, RetryFeedbackPart) or (isinstance(part, ToolReturnPart) and part.outcome == 'retried')


@pytest.mark.parametrize('mode', ['tool-dict-args', 'tool-json-args', 'native', 'prompted'])
async def test_retry_feedback_uses_short_keys(mode: str):
    calls: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(messages)
        answer = {'a': 'Ada', 'b': 'old', 'c': {'e': 'x'}} if len(calls) == 1 else PERSON_SHORT
        if mode == 'tool-dict-args':
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])
        if mode == 'tool-json-args':
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps(answer))])
        return ModelResponse(parts=[TextPart(json.dumps(answer))])

    output_type = {'native': NativeOutput(Person), 'prompted': PromptedOutput(Person)}.get(mode, Person)
    agent = Agent(FunctionModel(respond), output_type=output_type, capabilities=[MinifyOutputType()])
    result = await agent.run('who?')
    assert result.output == PERSON

    sent = retry_feedback_sent(calls[1])
    errors = errors_in(sent)
    assert set(errors) == {('b',), ('c', 'f')}
    assert errors[('b',)]['msg'].startswith('Input should be a valid integer')
    assert errors[('c', 'f')]['msg'] == 'Field required'
    assert errors[('c', 'f')]['input'] == {'e': 'x'}
    assert '"age"' not in sent and '"postal_code"' not in sent
    [in_history] = [part for message in result.all_messages() for part in message.parts if is_retry_feedback(part)]
    assert {tuple(error['loc']) for error in in_history.content} == {('b',), ('c', 'f')}


async def test_with_test_model():
    model = TestModel()  # generates args from the minified schema
    agent = Agent(model, output_type=Person, capabilities=[MinifyOutputType()])
    result = await agent.run('who?')
    assert isinstance(result.output, Person)
    [tool] = model.last_model_request_parameters.output_tools  # type: ignore[union-attr]
    assert list(tool.parameters_json_schema['properties']) == ['a', 'b', 'c', 'd']


class Profile(BaseModel):
    full_name: str = ''
    interests: list[str] = []


@pytest.mark.parametrize('native', [False, True], ids=['tool', 'native'])
async def test_partial_output(native: bool):
    chunks = ['{"a": "Ada Lov', 'elace", "b": ["mathem', 'atics", "poetry"]}']  # each ends inside a string

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for i, chunk in enumerate(chunks):
            if native:
                yield chunk
            else:
                yield {0: DeltaToolCall(name=info.output_tools[0].name if i == 0 else None, json_args=chunk)}

    output_type: Any = NativeOutput(Profile) if native else Profile
    agent = Agent(FunctionModel(stream_function=stream), output_type=output_type, capabilities=[MinifyOutputType()])
    async with agent.run_stream('who?') as result:
        partials = [p async for p in result.stream_output(debounce_by=None)]
    assert Profile(full_name='Ada Lov') in partials
    assert Profile(full_name='Ada Lovelace', interests=['mathem']) in partials
    assert partials[-1] == Profile(full_name='Ada Lovelace', interests=['mathematics', 'poetry'])


async def test_message_history_keeps_the_raw_output():
    agent = Agent(
        FunctionModel(output_tool_responder(PERSON_SHORT)), output_type=Person, capabilities=[MinifyOutputType()]
    )
    result = await agent.run('who?')
    response = next(m for m in result.all_messages() if isinstance(m, ModelResponse))
    [call] = [p for p in response.parts if isinstance(p, ToolCallPart)]
    assert call.args_as_dict() == PERSON_SHORT


async def test_instructions_are_added_to_the_output_tool_description():
    seen: dict[str, Any] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen['tool'] = info.output_tools[0].description
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, PERSON_SHORT)])

    await Agent(FunctionModel(respond), output_type=Person, capabilities=[MinifyOutputType()]).run('who?')
    assert seen['tool'].startswith('A person.')
    assert seen['tool'].endswith(SHORT_KEY_INSTRUCTIONS)

    minify = MinifyOutputType(short_key_instructions=None)
    await Agent(FunctionModel(respond), output_type=Person, capabilities=[minify]).run('who?')
    assert seen['tool'] == 'A person.'


async def test_instructions_are_added_to_the_native_output_description():
    seen: dict[str, Any] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen['object'] = info.model_request_parameters.output_object
        return ModelResponse(parts=[TextPart(json.dumps(PERSON_SHORT))])

    await Agent(FunctionModel(respond), output_type=NativeOutput(Person), capabilities=[MinifyOutputType()]).run('who?')
    assert seen['object'].description == f'A person. {SHORT_KEY_INSTRUCTIONS}'


async def test_retry_feedback_for_a_custom_validator():
    class Even(BaseModel):
        how_many: int

        @field_validator('how_many')
        @classmethod
        def must_be_even(cls, value: int) -> int:
            if value % 2:
                raise ValueError('must be even')
            return value

    requests: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'a': 3 if len(requests) == 1 else 4})])

    result = await Agent(FunctionModel(respond), output_type=Even, capabilities=[MinifyOutputType()]).run('n?')
    assert result.output == Even(how_many=4)
    [retry] = [p for p in requests[1][-1].parts if isinstance(p, ToolReturnPart)]
    [error] = retry.content
    assert (error['type'], tuple(error['loc']), error['msg'], error['input']) == (
        'value_error',
        ('a',),
        'Value error, must be even',
        3,
    )
    assert '"how_many"' not in retry.model_response_str()


async def test_output_that_is_not_json_is_retried():
    replies = iter(['Sure! Here you go.', json.dumps(PERSON_SHORT)])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(next(replies))])

    agent = Agent(FunctionModel(respond), output_type=NativeOutput(Person), capabilities=[MinifyOutputType()])
    assert (await agent.run('who?')).output == PERSON


class StrictPayment(BaseModel):
    model_config = ConfigDict(strict=True)

    paid_on: date
    amount_usd: float


@pytest.mark.parametrize('native', [False, True], ids=['tool', 'native'])
@pytest.mark.parametrize('minify', [False, True], ids=['without', 'with'])
async def test_json_text_is_validated_as_json_text(native: bool, minify: bool):
    # Strict mode accepts a date string from JSON text, but not from a dict.
    answer = {'a': '2026-05-01', 'b': 19.5} if minify else {'paid_on': '2026-05-01', 'amount_usd': 19.5}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if native:
            return ModelResponse(parts=[TextPart(json.dumps(answer))])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps(answer))])

    agent = Agent(
        FunctionModel(respond),
        output_type=NativeOutput(StrictPayment) if native else StrictPayment,
        capabilities=[MinifyOutputType()] if minify else [],
    )
    assert (await agent.run('paid?')).output == StrictPayment(paid_on=date(2026, 5, 1), amount_usd=19.5)
