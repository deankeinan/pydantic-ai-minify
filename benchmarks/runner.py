"""What the experiments share: model settings, one measured agent run, and the results file."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

from .tasks import Task, accuracy

# Thinking is off where a model has it, so output tokens are the JSON alone.
MODEL_SETTINGS: dict[str, dict[str, Any]] = {
    'openai:gpt-6-luna': {'thinking': False},
    'google:gemini-3.8-flash': {'thinking': False},
    # Anthropic requires `max_tokens`. The largest outputs here are about 4,000.
    'anthropic:claude-haiku-5-5': {'thinking': False, 'max_tokens': 16000},
}

T = TypeVar('T')


async def run_agent(agent: Agent[Any, Any], prompt: str) -> tuple[Any, float, str | None]:
    """The result or `None`, the latency in seconds, and the error if the run failed. Tries again on 429 and 5xx."""
    for attempt in range(4):
        start = time.perf_counter()
        try:
            result = await agent.run(prompt)
        except Exception as e:  # noqa: BLE001 - stored in the results file
            busy = isinstance(e, ModelHTTPError) and (e.status_code == 429 or e.status_code >= 500)
            if busy and attempt < 3:
                await asyncio.sleep(5 * 2**attempt)
                continue
            return None, round(time.perf_counter() - start, 3), repr(e)[:500]
        return result, round(time.perf_counter() - start, 3), None
    raise AssertionError('unreachable')


def cost_of(usage: Any) -> float | None:
    """In USD, or `None` for a model pydantic-ai can't price."""
    return None if usage.cost is None else float(usage.cost)


@dataclass
class Row:
    model: str
    task: str
    mode: str
    variant: str
    seed: int
    latency_s: float
    input_tokens: int
    output_tokens: int
    requests: int
    accuracy: float
    cost_usd: float | None
    wire: str
    """The raw output."""
    error: str | None = None


async def extract(model: str, task: Task, mode: str, variant: str, capabilities: list[Any], seed: int) -> Row:
    """Run one extraction task on the document built from `seed`, and score it against the ground truth."""
    expected, document = task.build(random.Random(seed))
    agent = Agent(
        model,
        name=f'bench_{task.name}',
        output_type=NativeOutput(task.output_type) if mode == 'native' else task.output_type,
        instructions=task.instructions,
        model_settings=MODEL_SETTINGS.get(model, {}),  # type: ignore[arg-type]
        capabilities=capabilities,
        retries=2,
    )
    result, latency, error = await run_agent(agent, document)
    if result is None:
        return Row(model, task.name, mode, variant, seed, latency, 0, 0, 0, 0.0, None, '', error)
    return Row(
        model=model,
        task=task.name,
        mode=mode,
        variant=variant,
        seed=seed,
        latency_s=latency,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        requests=result.usage.requests,
        accuracy=round(accuracy(task, expected, result.output), 4),
        cost_usd=cost_of(result.usage),
        wire=raw_output(result.all_messages()),
    )


def raw_output(messages: list[Any]) -> str:
    """The last model response's tool call arguments, or its text."""
    response = [m for m in messages if isinstance(m, ModelResponse)][-1]
    for part in response.parts:
        if isinstance(part, ToolCallPart):
            return part.args_as_json_str()
        if isinstance(part, TextPart):
            return part.content
    return ''


async def run_all(jobs: Sequence[Callable[[], Awaitable[T]]], concurrency: int) -> list[T]:
    """Run `jobs` in shuffled order, so that API load affects all settings alike. Results are in the order of `jobs`."""
    order = list(range(len(jobs)))
    random.Random(42).shuffle(order)
    semaphore = asyncio.Semaphore(concurrency)
    outcomes: dict[int, T] = {}

    async def one(index: int) -> None:
        async with semaphore:
            outcomes[index] = await jobs[index]()
        print(f'{len(outcomes)}/{len(jobs)} runs done', end='\r', flush=True)

    await asyncio.gather(*(one(index) for index in order))
    print()
    return [outcomes[index] for index in range(len(jobs))]


def save(folder: Path, models: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a results file, named for the time and the models."""
    names = [model.split(':', 1)[-1] for model in models]
    path = folder / 'results' / f'{"-".join([f"{datetime.now():%Y-%m-%d-%H%M}", *names])}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    version = importlib.metadata.version('pydantic-ai-slim')
    path.write_text(json.dumps({'pydantic_ai_slim': version, 'rows': rows}, indent=1))
    print(f'saved {path.name}, ${sum(row["cost_usd"] or 0 for row in rows):.2f} spent')
    if failed := sorted({f'{row["model"]}: {row["error"]}' for row in rows if row['error']}):
        print('runs that failed:', *failed, sep='\n  ')
