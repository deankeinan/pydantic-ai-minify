# AGENTS.md

People read and copy this code, so keep it small.

```sh
uv run pytest
uv run ruff check && uv run ruff format --check && uv run pyright
FUZZ_EXAMPLES=20000 uv run pytest tests/test_fuzz.py
uv run --group bench python -m benchmarks.report              # the tables in benchmarks/README.md
uv run --group bench python -m benchmarks.readme_example      # the pictures in README.md
```

- Published figures come from `report` and `readme_example`, never by hand. Never edit a results file.
- When behaviour changes, add a test.
- Never mutate a schema from pydantic-ai: the output tool and `object_def` share one dict.
- No state on a capability: one instance serves many runs.
- Use pydantic-ai's terms. "Short key" is the only term added here.
