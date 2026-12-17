"""Run a travel desk's tool calls without and with `MinifyToolArgs`.

OPENAI_API_KEY=... uv run --group bench python -m benchmarks.tool_args.run --models openai:gpt-6-luna --seeds 10

Eight requests, each one call to one of four tools. Accuracy is scored on the arguments the tools receive.
"""

from __future__ import annotations

import argparse
import asyncio
import random
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_core import to_jsonable_python

from pydantic_ai_minify import MinifyToolArgs

from .. import report, runner
from ..tasks import _same, leaves

HERE = Path(__file__).parent

INSTRUCTIONS = (
    'You work a travel desk. Carry out every request by calling the right tool, once per request. '
    'When all of them are done, reply with the single word: done.'
)


class Passenger(BaseModel):
    full_name: str
    date_of_birth: date
    seat_preference: Literal['aisle', 'window', 'middle']


class RoomPreferences(BaseModel):
    bed_type: Literal['king', 'queen', 'twin']
    smoking_allowed: bool
    special_requests: list[str]


class LineItem(BaseModel):
    item_description: str
    quantity: int
    unit_price_usd: float


Calls = list[tuple[str, dict[str, Any]]]


def tools(received: Calls) -> list[Any]:
    """The four tools. Each adds its name and arguments to `received`."""

    def book_flight(
        origin_airport: str,
        destination_airport: str,
        departure_date: date,
        cabin_class: Literal['economy', 'premium_economy', 'business'],
        passengers: list[Passenger],
    ) -> str:
        """Book a flight for one or more passengers."""
        received.append(('book_flight', to_jsonable_python(locals())))
        return 'booked'

    def reserve_hotel(
        hotel_name: str, city: str, check_in_date: date, check_out_date: date, room_preferences: RoomPreferences
    ) -> str:
        """Reserve one hotel room."""
        received.append(('reserve_hotel', to_jsonable_python(locals())))
        return 'reserved'

    def rent_car(
        pickup_location: str,
        pickup_date: date,
        rental_days: int,
        vehicle_category: Literal['compact', 'sedan', 'suv', 'van'],
        additional_drivers: list[str],
    ) -> str:
        """Rent a car."""
        received.append(('rent_car', to_jsonable_python(locals())))
        return 'rented'

    def log_expense(
        merchant_name: str,
        expense_date: date,
        expense_category: Literal['meals', 'transport', 'lodging', 'supplies'],
        line_items: list[LineItem],
    ) -> str:
        """Record an expense with its line items."""
        received.append(('log_expense', to_jsonable_python(locals())))
        return 'logged'

    return [book_flight, reserve_hotel, rent_car, log_expense]


# The argument that identifies a call: no two requests for a tool share it.
IDENTITY = {
    'book_flight': 'destination_airport',
    'reserve_hotel': 'hotel_name',
    'rent_car': 'pickup_location',
    'log_expense': 'merchant_name',
}

_PEOPLE = ['Avery Nguyen', 'Blake Patel', 'Casey Garcia', 'Devon Kim', 'Emerson Okafor', 'Finley Rossi', 'Harper Silva']
_AIRPORTS = ['LHR', 'NRT', 'CDG', 'GRU', 'SYD', 'YYZ', 'DXB', 'FRA']
_HOTELS = ['The Larkspur', 'Hotel Meridian', 'Canal House', 'The Alder Inn', 'Seabright Lodge', 'Hotel Tamarind']
_CITIES = ['Lisbon', 'Osaka', 'Montreal', 'Cape Town', 'Vienna', 'Auckland']
_PICKUPS = ['Denver Airport', 'Austin Downtown', 'Portland Union Station', 'Miami Beach', 'Reno Midtown', 'Boise Depot']
_MERCHANTS = ['Blue Bottle', 'City Cab Co', 'Staples', 'Corner Bistro', 'Harbor Ferry', 'Paper & Ink']
_REQUESTS = ['late checkout', 'high floor', 'extra pillows', 'quiet room', 'crib']
_ITEMS = ['coffee', 'sandwich', 'notebook', 'toner', 'day pass', 'bottled water', 'adapter']


def build(rng: random.Random) -> tuple[Calls, str]:
    """The expected tool calls, and the eight requests as text."""
    start = date(2026, 3, 1)
    styles = ['%m/%d/%Y', '%B %d, %Y']

    def day() -> tuple[str, str]:
        chosen = start + timedelta(days=rng.randint(0, 250))
        return chosen.isoformat(), chosen.strftime(rng.choice(styles))

    expected: Calls = []
    requests: list[str] = []
    for destination in rng.sample(_AIRPORTS, 2):
        departs, departs_text = day()
        cabin = rng.choice(['economy', 'premium_economy', 'business'])
        passengers = [
            {
                'full_name': name,
                'date_of_birth': date(rng.randint(1960, 2004), rng.randint(1, 12), rng.randint(1, 28)).isoformat(),
                'seat_preference': rng.choice(['aisle', 'window', 'middle']),
            }
            for name in rng.sample(_PEOPLE, rng.randint(1, 3))
        ]
        expected.append(
            (
                'book_flight',
                {
                    'origin_airport': 'SFO',
                    'destination_airport': destination,
                    'departure_date': departs,
                    'cabin_class': cabin,
                    'passengers': passengers,
                },
            )
        )
        people = '; '.join(
            f'{p["full_name"]} (born {datetime.fromisoformat(p["date_of_birth"]):%m/%d/%Y}, {p["seat_preference"]} seat)'
            for p in passengers
        )
        requests.append(
            f'Book a flight from SFO to {destination} leaving {departs_text}, in {cabin.replace("_", " ")}, for: {people}.'
        )
    for hotel, city in zip(rng.sample(_HOTELS, 2), rng.sample(_CITIES, 2), strict=True):
        arrive = start + timedelta(days=rng.randint(0, 250))
        leave = arrive + timedelta(days=rng.randint(1, 6))
        preferences = {
            'bed_type': rng.choice(['king', 'queen', 'twin']),
            'smoking_allowed': rng.random() < 0.2,
            'special_requests': rng.sample(_REQUESTS, rng.randint(0, 2)),
        }
        expected.append(
            (
                'reserve_hotel',
                {
                    'hotel_name': hotel,
                    'city': city,
                    'check_in_date': arrive.isoformat(),
                    'check_out_date': leave.isoformat(),
                    'room_preferences': preferences,
                },
            )
        )
        asks = ', '.join(preferences['special_requests']) or 'none'
        requests.append(
            f'Reserve a room at {hotel} in {city} from {arrive:%m/%d/%Y} to {leave:%B %d, %Y}: {preferences["bed_type"]} bed, '
            f'{"smoking" if preferences["smoking_allowed"] else "non-smoking"}, special requests: {asks}.'
        )
    for pickup in rng.sample(_PICKUPS, 2):
        picked, picked_text = day()
        drivers = rng.sample(_PEOPLE, rng.randint(0, 2))
        car = {
            'pickup_location': pickup,
            'pickup_date': picked,
            'rental_days': rng.randint(1, 14),
            'vehicle_category': rng.choice(['compact', 'sedan', 'suv', 'van']),
            'additional_drivers': drivers,
        }
        expected.append(('rent_car', car))
        requests.append(
            f'Rent a {car["vehicle_category"]} at {pickup} on {picked_text} for {car["rental_days"]} days. '
            f'Additional drivers: {", ".join(drivers) or "none"}.'
        )
    for merchant in rng.sample(_MERCHANTS, 2):
        spent, spent_text = day()
        items = [
            {'item_description': item, 'quantity': rng.randint(1, 6), 'unit_price_usd': round(rng.uniform(2, 60), 2)}
            for item in rng.sample(_ITEMS, rng.randint(2, 4))
        ]
        category = rng.choice(['meals', 'transport', 'lodging', 'supplies'])
        expected.append(
            (
                'log_expense',
                {
                    'merchant_name': merchant,
                    'expense_date': spent,
                    'expense_category': category,
                    'line_items': items,
                },
            )
        )
        lines = ', '.join(f'{i["quantity"]} x {i["item_description"]} at ${i["unit_price_usd"]:.2f}' for i in items)
        requests.append(f'Log a {category} expense at {merchant} on {spent_text}: {lines}.')

    order = list(range(len(requests)))
    rng.shuffle(order)
    return [expected[i] for i in order], '\n'.join(f'{n}. {requests[i]}' for n, i in enumerate(order, 1))


def accuracy(expected: Calls, received: Calls) -> float:
    """The share of expected argument values that the tools received exactly."""
    made = {(name, args.get(IDENTITY[name])): args for name, args in received}
    right = total = 0
    for name, args in expected:
        want = leaves(args)
        got = leaves(made.get((name, args[IDENTITY[name]]), {}))
        total += len(want)
        right += sum(_same(value, got.get(path)) for path, value in want.items())
    return right / total


class RecordRawCalls(AbstractCapability[Any]):
    """Records each tool call before `MinifyToolArgs` restores the property names."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def after_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        self.calls += [(p.tool_name, p.args_as_json_str()) for p in response.parts if isinstance(p, ToolCallPart)]
        return response


@dataclass
class Row:
    model: str
    variant: str
    seed: int
    latency_s: float
    input_tokens: int
    output_tokens: int
    requests: int
    accuracy: float
    cost_usd: float | None
    wire: list[tuple[str, str]]
    """The raw tool calls: tool name and arguments."""
    error: str | None = None


async def run_one(model: str, variant: str, capabilities: list[Any], seed: int) -> Row:
    expected, requests = build(random.Random(seed))
    received: Calls = []
    recorder = RecordRawCalls()
    agent = Agent(
        model,
        name='bench_travel_desk',
        instructions=INSTRUCTIONS,
        tools=tools(received),
        model_settings=runner.MODEL_SETTINGS.get(model, {}),  # type: ignore[arg-type]
        capabilities=[*capabilities, recorder],
        retries=2,
    )
    result, latency, error = await runner.run_agent(agent, requests)
    if result is None:
        return Row(model, variant, seed, latency, 0, 0, 0, 0.0, None, recorder.calls, error)
    return Row(
        model=model,
        variant=variant,
        seed=seed,
        latency_s=latency,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        requests=result.usage.requests,
        accuracy=round(accuracy(expected, received), 4),
        cost_usd=runner.cost_of(result.usage),
        wire=recorder.calls,
    )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['openai:gpt-6-luna'])
    parser.add_argument('--seeds', type=int, default=8, help='sets of eight requests per model')
    parser.add_argument('--concurrency', type=int, default=6)
    args = parser.parse_args()

    jobs = [
        partial(run_one, model, variant, capabilities, seed)
        for model in args.models
        for seed in range(1, args.seeds + 1)
        for variant, capabilities in (('baseline', []), ('toolargs', [MinifyToolArgs()]))
    ]
    rows = [asdict(row) for row in await runner.run_all(jobs, args.concurrency)]
    runner.save(HERE, args.models, rows)
    print(report.tables(report.pairs(rows)))


if __name__ == '__main__':
    asyncio.run(main())
