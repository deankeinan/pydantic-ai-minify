from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import date
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ModelRetry, capture_run_messages
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    PartEndEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from pydantic_ai_minify import SHORT_KEY_INSTRUCTIONS, MinifyOutputType, MinifyToolArgs

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return 'asyncio'


class Passenger(BaseModel):
    full_name: str
    seat_preference: Literal['aisle', 'window'] = 'aisle'


BOOKING = {'origin_airport': 'SFO', 'departure_date': '2026-05-01', 'passengers': [{'full_name': 'Ada Lovelace'}]}
# The same arguments in short keys.
BOOKING_SHORT = {'a': 'SFO', 'b': '2026-05-01', 'c': [{'d': 'Ada Lovelace'}]}
# Without the airport and the date, which are required.
BOOKING_PASSENGERS = {'passengers': [{'full_name': 'Ada Lovelace'}]}


class Script:
    """A model that makes the given tool calls, one list for each model request, then answers "done"."""

    def __init__(self, *turns: list[tuple[str, Any]]):
        self.turns = list(turns)
        self.requests: list[tuple[list[ModelMessage], AgentInfo]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append((messages, info))
        if len(self.requests) > len(self.turns):
            return ModelResponse(parts=[TextPart('done')])
        calls = self.turns[len(self.requests) - 1]
        return ModelResponse(
            parts=[ToolCallPart(name, args, tool_call_id=f'call-{i}') for i, (name, args) in enumerate(calls)]
        )

    def sent(self, request: int) -> list[Any]:
        """The message parts in the nth model request, counting from 0."""
        return [part for message in self.requests[request][0] for part in message.parts]


def booking_agent(script: Script, **kwargs: Any) -> tuple[Agent[None, Any], list[dict[str, Any]]]:
    agent = Agent(FunctionModel(script), capabilities=[MinifyToolArgs()], **kwargs)
    booked: list[dict[str, Any]] = []

    @agent.tool_plain
    def book_flight(origin_airport: str, departure_date: date, passengers: list[Passenger]) -> str:
        """Book a flight."""
        booked.append({'origin_airport': origin_airport, 'departure_date': departure_date, 'passengers': passengers})
        return 'booked'

    return agent, booked


def calls_in(messages: list[ModelMessage]) -> list[Any]:
    return [part.args for message in messages for part in message.parts if isinstance(part, ToolCallPart)]


def retries_in(parts: list[Any]) -> list[ToolReturnPart]:
    return [part for part in parts if isinstance(part, ToolReturnPart) and part.outcome == 'retried']


async def test_the_model_is_sent_short_keys_and_the_tool_gets_property_names():
    script = Script([('book_flight', BOOKING_SHORT)])
    agent, booked = booking_agent(script)
    result = await agent.run('book it')

    assert result.output == 'done'
    assert booked == [
        {
            'origin_airport': 'SFO',
            'departure_date': date(2026, 5, 1),
            'passengers': [Passenger(full_name='Ada Lovelace')],
        }
    ]
    [tool] = script.requests[0][1].function_tools
    assert tool.name == 'book_flight' and tool.description == 'Book a flight.'
    assert tool.parameters_json_schema['properties'] == {
        'a': {'description': 'origin_airport', 'type': 'string'},
        'b': {'description': 'departure_date (date)', 'format': 'date', 'type': 'string'},
        'c': {'description': 'passengers', 'items': {'$ref': '#/$defs/Passenger'}, 'type': 'array'},
    }
    assert tool.parameters_json_schema['required'] == ['a', 'b', 'c']
    assert list(tool.parameters_json_schema['$defs']['Passenger']['properties']) == ['d', 'e']


async def test_short_key_instructions_are_given_once():
    script = Script()
    agent, _ = booking_agent(script, instructions='Be brief.')

    @agent.tool_plain
    def cancel_flight(booking_reference: str) -> str:
        return 'cancelled'

    await agent.run('hello')
    info = script.requests[0][1]
    assert info.instructions == f'Be brief.\n\n{SHORT_KEY_INSTRUCTIONS}'
    assert all(SHORT_KEY_INSTRUCTIONS not in (tool.description or '') for tool in info.function_tools)

    script = Script()
    minify = MinifyToolArgs(short_key_instructions=None)
    await Agent(FunctionModel(script), capabilities=[minify], instructions='Be brief.').run('hello')
    assert script.requests[0][1].instructions == 'Be brief.'


@pytest.mark.parametrize('as_text', [False, True], ids=['parsed-args', 'text-args'])
async def test_message_history_has_property_names_and_is_sent_in_short_keys(as_text: bool):
    raw_args: Any = json.dumps(BOOKING_SHORT, separators=(',', ':')) if as_text else BOOKING_SHORT
    script = Script([('book_flight', raw_args)])
    agent, _ = booking_agent(script)
    result = await agent.run('book it')

    [in_history] = calls_in(result.all_messages())
    assert in_history == (json.dumps(BOOKING, separators=(',', ':')) if as_text else BOOKING)
    [sent] = [part.args for part in script.sent(1) if isinstance(part, ToolCallPart)]
    assert sent == raw_args
    # The same after storing and loading message history.
    stored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(result.all_messages()))
    await agent.run('and again', message_history=stored)
    assert [part.args for part in script.sent(2) if isinstance(part, ToolCallPart)] == [raw_args]


async def test_message_history_from_a_run_without_the_capability():
    earlier = [
        ModelRequest.user_text_prompt('book it'),
        ModelResponse(parts=[ToolCallPart('book_flight', BOOKING, tool_call_id='old')]),
    ]
    script = Script()
    agent, _ = booking_agent(script)
    tool_result = ToolReturnPart('book_flight', 'booked', tool_call_id='old')
    await agent.run(message_history=[*earlier, ModelRequest(parts=[tool_result])])
    assert [part.args for part in script.sent(0) if isinstance(part, ToolCallPart)] == [BOOKING_SHORT]
    assert calls_in(earlier) == [BOOKING]  # not mutated


@pytest.mark.parametrize('as_text', [False, True], ids=['parsed-args', 'text-args'])
async def test_each_model_request_starts_with_the_previous_one(as_text: bool):
    # Prompt caching needs this.
    requests: list[tuple[list[Any], str, str | None]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent = [
            (type(part).__name__, getattr(part, 'args', None), getattr(part, 'content', None))
            for message in messages
            for part in message.parts
        ]
        tools = json.dumps([tool.parameters_json_schema for tool in info.function_tools])
        requests.append((sent, tools, info.instructions))
        turn = len(requests)
        if turn > 4:
            return ModelResponse(parts=[TextPart('done')])
        args: dict[str, Any] = {'a': 'SFO', 'b': f'2026-05-0{turn}', 'c': [{'d': 'Ada Lovelace'}]}
        if turn == 2:
            args['b'] = 'soon'  # not a date, so there is retry feedback
        raw_args = json.dumps(args, indent=2) if as_text else args  # sent back as compact JSON
        return ModelResponse(parts=[ToolCallPart('book_flight', raw_args, tool_call_id=f'call-{turn}')])

    agent = Agent(FunctionModel(respond), capabilities=[MinifyToolArgs()])

    @agent.tool_plain
    def book_flight(origin_airport: str, departure_date: date, passengers: list[Passenger]) -> str:
        """Book a flight."""
        return 'booked'

    await agent.run('book them')

    assert len(requests) == 5
    for (sent, *around), (sent_next, *around_next) in zip(requests, requests[1:], strict=False):
        assert sent_next[: len(sent)] == sent
        assert around_next == around  # tools and instructions


async def test_retry_feedback_is_sent_in_short_keys_and_kept_in_property_names():
    wrong = {'a': 'SFO', 'b': 'tomorrow', 'c': [{'e': 'middle'}]}
    script = Script([('book_flight', wrong)], [('book_flight', BOOKING_SHORT)])
    agent, booked = booking_agent(script)
    result = await agent.run('book it')
    assert len(booked) == 1

    [in_history] = retries_in([p for m in result.all_messages() for p in m.parts])
    assert {tuple(e['loc']): e['input'] for e in in_history.content} == {
        ('departure_date',): 'tomorrow',
        ('passengers', 0, 'full_name'): {'seat_preference': 'middle'},
        ('passengers', 0, 'seat_preference'): 'middle',
    }
    [sent] = retries_in(script.sent(1))
    assert {tuple(e['loc']): e['input'] for e in sent.content} == {
        ('b',): 'tomorrow',
        ('c', 0, 'd'): {'e': 'middle'},
        ('c', 0, 'e'): 'middle',
    }
    text = sent.model_response_str()
    assert 'departure_date' not in text and 'seat_preference' not in text and 'Field required' in text


async def test_a_repeated_input_in_retry_feedback_is_sent_once():
    # Both errors have the same `input`, and pydantic-ai leaves it off the second.
    script = Script([('book_flight', {'c': [{'d': 'Ada Lovelace'}]})], [('book_flight', BOOKING_SHORT)])
    agent, _ = booking_agent(script)
    result = await agent.run('book it')

    [in_history] = retries_in([p for m in result.all_messages() for p in m.parts])
    assert in_history.content == [
        {'type': 'missing', 'loc': ['origin_airport'], 'msg': 'Field required', 'input': BOOKING_PASSENGERS},
        {'type': 'missing', 'loc': ['departure_date'], 'msg': 'Field required'},
    ]
    [sent] = retries_in(script.sent(1))
    assert sent.content == [
        {'type': 'missing', 'loc': ['a'], 'msg': 'Field required', 'input': {'c': [{'d': 'Ada Lovelace'}]}},
        {'type': 'missing', 'loc': ['b'], 'msg': 'Field required'},
    ]


async def test_stored_retry_prompt_parts_are_sent_in_short_keys():
    # pydantic-ai before 2.60 stored a `retry-prompt` part. It loads as a retried `ToolReturnPart`.
    call = {'part_kind': 'tool-call', 'tool_name': 'book_flight', 'args': BOOKING_PASSENGERS, 'tool_call_id': 'old'}
    error = {'type': 'missing', 'loc': ['origin_airport'], 'msg': 'Field required', 'input': BOOKING_PASSENGERS}
    retry = {'part_kind': 'retry-prompt', 'tool_name': 'book_flight', 'tool_call_id': 'old', 'content': [error]}
    stored = [
        {'kind': 'request', 'parts': [{'part_kind': 'user-prompt', 'content': 'book it'}]},
        {'kind': 'response', 'parts': [call]},
        {'kind': 'request', 'parts': [retry]},
    ]
    script = Script()
    agent, _ = booking_agent(script)
    await agent.run(message_history=ModelMessagesTypeAdapter.validate_json(json.dumps(stored)))
    [sent] = retries_in(script.sent(0))
    assert [(e['loc'], e['input']) for e in sent.content] == [(['a'], {'c': [{'d': 'Ada Lovelace'}]})]


@pytest.mark.parametrize('processor_first', [True, False], ids=['processor-first', 'processor-last'])
async def test_a_history_processor_gets_property_names(processor_first: bool):
    # What it returns is saved as message history.
    processed: list[list[Any]] = []

    def keep(messages: list[ModelMessage]) -> list[ModelMessage]:
        processed.append(calls_in(messages))
        return messages

    processor, minify = ProcessHistory(keep), MinifyToolArgs()
    script = Script([('book_flight', BOOKING_SHORT)])
    agent = Agent(FunctionModel(script), capabilities=[processor, minify] if processor_first else [minify, processor])

    @agent.tool_plain
    def book_flight(origin_airport: str, departure_date: date, passengers: list[Passenger]) -> str:
        return 'booked'

    result = await agent.run('book it')
    assert [part.args for part in script.sent(1) if isinstance(part, ToolCallPart)] == [BOOKING_SHORT]
    assert processed == [[], [BOOKING]]
    assert calls_in(result.all_messages()) == [BOOKING]


async def test_tool_results_are_not_minified():
    script = Script([('search_flights', {'a': 'SFO'})])
    agent = Agent(FunctionModel(script), capabilities=[MinifyToolArgs()])

    @agent.tool_plain
    def search_flights(origin_airport: str) -> list[dict[str, str]]:
        return [{'flight_number': 'BA286', 'origin_airport': origin_airport}]

    await agent.run('find a flight')
    [returned] = [p for p in script.sent(1) if isinstance(p, ToolReturnPart)]
    assert returned.content == [{'flight_number': 'BA286', 'origin_airport': 'SFO'}]


async def test_a_model_retry_message_is_sent_unchanged():
    script = Script([('check_in', {'a': 'ZZ1'})], [('check_in', {'a': 'AB12'})])
    agent = Agent(FunctionModel(script), capabilities=[MinifyToolArgs()])

    @agent.tool_plain
    def check_in(booking_reference: str) -> str:
        if len(booking_reference) < 4:
            raise ModelRetry('booking_reference has four characters')
        return 'checked in'

    await agent.run('check me in')
    [retry] = retries_in(script.sent(1))
    assert retry.content == 'booking_reference has four characters'


async def test_each_tool_has_its_own_short_keys():
    script = Script(
        [('search_flights', {'a': 'SFO', 'b': 'LHR'}), ('seat_map', {'a': 'BA286', 'b': 'SFO'}), ('list_airports', {})]
    )
    agent = Agent(FunctionModel(script), capabilities=[MinifyToolArgs()])
    seen: list[Any] = []

    @agent.tool_plain
    def search_flights(origin_airport: str, destination_airport: str) -> str:
        seen.append(('search_flights', origin_airport, destination_airport))
        return 'BA286'

    @agent.tool_plain
    def seat_map(flight_number: str, origin_airport: str) -> str:
        seen.append(('seat_map', flight_number, origin_airport))
        return '12A'

    @agent.tool_plain
    def list_airports() -> str:
        seen.append(('list_airports',))
        return 'SFO, LHR'

    result = await agent.run('find me a seat')

    assert sorted(seen) == [('list_airports',), ('search_flights', 'SFO', 'LHR'), ('seat_map', 'BA286', 'SFO')]
    schemas = {tool.name: tool.parameters_json_schema['properties'] for tool in script.requests[0][1].function_tools}
    assert {name: list(properties) for name, properties in schemas.items()} == {
        'search_flights': ['a', 'b'],
        'seat_map': ['a', 'b'],
        'list_airports': [],
    }
    assert calls_in(result.all_messages()) == [
        {'origin_airport': 'SFO', 'destination_airport': 'LHR'},
        {'flight_number': 'BA286', 'origin_airport': 'SFO'},
        {},
    ]


class Card(BaseModel):
    kind: Literal['card']
    card_number: str


class Voucher(BaseModel):
    kind: Literal['voucher']
    voucher_code: str


async def test_unions_and_additional_properties():
    script = Script(
        [
            (
                'pay',
                {'a': {'d': 'voucher', 'f': 'SPRING'}, 'b': [{'d': 'card', 'e': '4242'}], 'c': {'a': 1, 'gate': 2}},
            )
        ]
    )
    agent = Agent(FunctionModel(script), capabilities=[MinifyToolArgs()])
    paid: list[Any] = []

    @agent.tool_plain
    def pay(
        method: Annotated[Card | Voucher, Field(discriminator='kind')],
        fallbacks: list[Card | Voucher],
        notes: dict[str, int],
    ) -> str:
        paid.append((method, fallbacks, notes))
        return 'paid'

    await agent.run('pay')
    # `notes` keeps its keys, even `a`.
    assert paid == [
        (Voucher(kind='voucher', voucher_code='SPRING'), [Card(kind='card', card_number='4242')], {'a': 1, 'gate': 2})
    ]


async def test_arguments_that_are_not_json_are_retried():
    script = Script([('book_flight', '{"a": "SFO", ')], [('book_flight', BOOKING_SHORT)])
    agent, booked = booking_agent(script)
    result = await agent.run('book it')
    assert len(booked) == 1
    assert calls_in(result.all_messages())[0] == '{"a": "SFO", '


async def test_a_call_in_property_names_still_works():
    script = Script([('book_flight', BOOKING)])
    agent, booked = booking_agent(script)
    await agent.run('book it')
    assert booked[0]['origin_airport'] == 'SFO'


async def test_streamed_parts_show_short_keys_and_later_events_show_property_names():
    raw_args = json.dumps(BOOKING_SHORT)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolCallPart) for message in messages for part in message.parts):
            yield 'done'
        else:
            yield {0: DeltaToolCall(name='book_flight', json_args=raw_args[:20])}
            yield {0: DeltaToolCall(json_args=raw_args[20:])}

    agent = Agent(FunctionModel(stream_function=stream), capabilities=[MinifyToolArgs()])
    booked: list[Any] = []

    @agent.tool_plain
    def book_flight(origin_airport: str, departure_date: date, passengers: list[Passenger]) -> str:
        booked.append(origin_airport)
        return 'booked'

    async with agent.run_stream_events('book it') as stream:
        events = [event async for event in stream]
    async with agent.run_stream('book it') as streamed:
        assert await streamed.get_output() == 'done'
        history = streamed.all_messages()

    [streamed_call] = [e.part for e in events if isinstance(e, PartEndEvent) and isinstance(e.part, ToolCallPart)]
    assert json.loads(streamed_call.args) == BOOKING_SHORT  # type: ignore[arg-type]
    [call] = [event for event in events if isinstance(event, FunctionToolCallEvent)]
    assert json.loads(call.part.args) == BOOKING  # type: ignore[arg-type]
    assert [json.loads(args) for args in calls_in(history)] == [BOOKING]
    assert booked == ['SFO', 'SFO']


async def test_approval_requests_show_property_names():
    script = Script([('refund', {'a': 'AB12', 'b': 250})])
    agent = Agent(FunctionModel(script), capabilities=[MinifyToolArgs()], output_type=[str, DeferredToolRequests])
    refunded: list[Any] = []

    @agent.tool_plain(requires_approval=True)
    def refund(booking_reference: str, amount_usd: int) -> str:
        refunded.append((booking_reference, amount_usd))
        return 'refunded'

    waiting = await agent.run('refund it')
    assert isinstance(waiting.output, DeferredToolRequests)
    [request] = waiting.output.approvals
    assert request.args == {'booking_reference': 'AB12', 'amount_usd': 250}

    approved = DeferredToolResults(approvals={request.tool_call_id: True})
    done = await agent.run(message_history=waiting.all_messages(), deferred_tool_results=approved)
    assert done.output == 'done' and refunded == [('AB12', 250)]
    assert [part.args for part in script.sent(1) if isinstance(part, ToolCallPart)] == [{'a': 'AB12', 'b': 250}]


class Itinerary(BaseModel):
    booking_reference: str
    total_usd: int


async def test_with_minify_output_type_on_the_same_agent():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [output_tool] = info.output_tools
        assert list(output_tool.parameters_json_schema['properties']) == ['a', 'b']
        assert list(info.function_tools[0].parameters_json_schema['properties']) == ['a', 'b', 'c']
        if not any(isinstance(part, ToolCallPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('book_flight', BOOKING_SHORT)])
        return ModelResponse(parts=[ToolCallPart(output_tool.name, {'a': 'AB12', 'b': 420})])

    agent = Agent(FunctionModel(respond), output_type=Itinerary, capabilities=[MinifyToolArgs(), MinifyOutputType()])
    booked: list[Any] = []

    @agent.tool_plain
    def book_flight(origin_airport: str, departure_date: date, passengers: list[Passenger]) -> str:
        booked.append(origin_airport)
        return 'AB12'

    result = await agent.run('book it')
    assert result.output == Itinerary(booking_reference='AB12', total_usd=420) and booked == ['SFO']
    function_call, output_call = calls_in(result.all_messages())
    assert function_call == BOOKING
    assert output_call == {'a': 'AB12', 'b': 420}  # message history keeps the raw output


async def test_custom_key_generator():
    script = Script([('book_flight', {'k1': 'SFO', 'k2': '2026-05-01', 'k3': [{'k4': 'Ada Lovelace'}]})])
    agent = Agent(FunctionModel(script), capabilities=[MinifyToolArgs(key_generator=lambda index: f'k{index + 1}')])
    booked: list[Any] = []

    @agent.tool_plain
    def book_flight(origin_airport: str, departure_date: date, passengers: list[Passenger]) -> str:
        booked.append(origin_airport)
        return 'booked'

    await agent.run('book it')
    assert booked == ['SFO']


async def test_a_response_another_capability_rejects_keeps_short_keys_in_history():
    hooks = Hooks()
    rejected: list[bool] = []

    @hooks.on.after_model_request
    async def reject_the_first(ctx: Any, *, request_context: Any, response: ModelResponse) -> ModelResponse:
        if not rejected:
            rejected.append(True)
            raise ModelRetry('Try that again.')
        return response

    script = Script([('book_flight', BOOKING_SHORT)], [('book_flight', BOOKING_SHORT)])
    agent, booked = booking_agent(script)
    result = await agent.run('book it', capabilities=[hooks])

    assert len(booked) == 1
    assert calls_in(result.all_messages()) == [BOOKING_SHORT, BOOKING]
    assert [part.args for part in script.sent(1) if isinstance(part, ToolCallPart)] == [BOOKING_SHORT]


async def test_a_response_cut_off_while_streaming_keeps_short_keys_in_history():
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='check_in', json_args='{"a": "AB12"}')}
        raise RuntimeError('connection dropped')

    agent = Agent(FunctionModel(stream_function=stream), capabilities=[MinifyToolArgs()])

    @agent.tool_plain
    def check_in(booking_reference: str) -> str:
        return 'checked in'

    with capture_run_messages() as messages, pytest.raises(RuntimeError, match='connection dropped'):
        async with agent.run_stream('check me in') as streamed:
            await streamed.get_output()
    assert calls_in(messages) == ['{"a": "AB12"}']
