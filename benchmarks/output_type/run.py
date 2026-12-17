"""Run the extraction tasks without and with `MinifyOutputType`.

OPENAI_API_KEY=... uv run --group bench python -m benchmarks.output_type.run --models openai:gpt-6-luna --reps 10
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from functools import partial
from pathlib import Path

from pydantic_ai_minify import MinifyOutputType

from .. import report, runner
from ..tasks import TASKS

HERE = Path(__file__).parent


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['openai:gpt-6-luna'])
    parser.add_argument('--reps', type=int, default=3, help='documents per model, task and output mode')
    parser.add_argument('--concurrency', type=int, default=8)
    args = parser.parse_args()

    jobs = [
        partial(runner.extract, model, task, mode, variant, capabilities, seed)
        for model in args.models
        for task in TASKS
        for mode in ('tool', 'native')
        for seed in range(1, args.reps + 1)
        for variant, capabilities in (('baseline', []), ('shortkeys', [MinifyOutputType()]))
    ]
    rows = [asdict(row) for row in await runner.run_all(jobs, args.concurrency)]
    runner.save(HERE, args.models, rows)
    print(report.tables(report.pairs(rows)))


if __name__ == '__main__':
    asyncio.run(main())
