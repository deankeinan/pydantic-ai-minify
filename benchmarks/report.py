"""The tables in benchmarks/README.md, from every stored results file.

uv run --group bench python -m benchmarks.report
"""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .tasks import TASKS

TITLES = {**{task.name: task.title for task in TASKS}, 'tool_calls': 'Travel desk · 8 tool calls'}
SIDES = {'baseline': 'without', 'shortkeys': 'with', 'toolargs': 'with'}  # labels stored in results files

Pair = tuple[dict[str, Any], dict[str, Any]]
"""The same source document, without and with short keys."""


def pairs(rows: list[dict[str, Any]]) -> list[Pair]:
    by_document: dict[Any, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row['variant'] in SIDES and not row['error']:
            row = {'task': 'tool_calls', 'mode': 'tool', **row}
            by_document[row['model'], row['task'], row['mode'], row['seed']][SIDES[row['variant']]] = row
    return [(runs['without'], runs['with']) for runs in by_document.values() if len(runs) == 2]


def tokens_change(runs: list[Pair]) -> float:
    """The median, so that one incomplete output doesn't count as a saving."""
    return statistics.median(100 * (b['output_tokens'] / a['output_tokens'] - 1) for a, b in runs)


def accuracies(runs: list[Pair]) -> str:
    without, with_ = (100 * statistics.fmean(pair[side]['accuracy'] for pair in runs) for side in (0, 1))
    return f'{without:.1f}% → {with_:.1f}%'


def accuracy_change(runs: list[Pair]) -> tuple[float, float, float]:
    """The mean, and its 95% interval. Resamples documents, because a document's runs are not independent."""
    documents: dict[Any, list[float]] = defaultdict(list)
    for a, b in runs:
        documents[a['task'], a['seed']].append(100 * (b['accuracy'] - a['accuracy']))
    groups = list(documents.values())
    mean = lambda sample: statistics.fmean(change for group in sample for change in group)  # noqa: E731
    rng = random.Random(0)
    means = sorted(mean(rng.choices(groups, k=len(groups))) for _ in range(10_000))
    return mean(groups), means[250], means[9749]


def signed(value: float, digits: int) -> str:
    return f'{value:+.{digits}f}'.replace('-', '−')


def tables(runs: list[Pair]) -> str:
    by_model: dict[str, list[Pair]] = defaultdict(list)
    for pair in runs:
        by_model[pair[0]['model'].split(':', 1)[1]].append(pair)

    overall = [
        '| | pairs | output tokens | input tokens | accuracy | change in accuracy [95% CI] |',
        '|---|--:|--:|--:|--:|--:|',
    ]
    for model, model_runs in by_model.items():
        without, with_ = (sum(pair[side]['input_tokens'] for pair in model_runs) for side in (0, 1))
        mean, low, high = (signed(value, 2) for value in accuracy_change(model_runs))
        overall.append(
            f'| {model} | {len(model_runs)} | **{signed(tokens_change(model_runs), 0)}%** '
            f'| {signed(100 * (with_ / without - 1), 0)}% | {accuracies(model_runs)} | {mean} [{low}, {high}] |'
        )

    scenarios = [f'| | {" | ".join(by_model)} |', '|---|' + '---|' * len(by_model)]
    for task, title in TITLES.items():
        cells = [[pair for pair in model_runs if pair[0]['task'] == task] for model_runs in by_model.values()]
        if any(cells):
            results = [f'**{signed(tokens_change(cell), 0)}%**, {accuracies(cell)}' if cell else '' for cell in cells]
            scenarios.append(f'| {title} | {" | ".join(results)} |')
    return '\n'.join([*overall, '', *scenarios])


if __name__ == '__main__':
    files = sorted(Path(__file__).parent.glob('*/results/*.json'))
    print(tables([pair for file in files for pair in pairs(json.loads(file.read_text())['rows'])]))
