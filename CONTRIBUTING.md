# Contributing

Bug reports and small pull requests are welcome. For a larger change, open an issue first.

## Setup

Needs Python 3.11+, Node 22+ and [uv](https://docs.astral.sh/uv/).

```
uv sync --extra raw
cd frontend && npm ci && npm run build && cd ..
uv run lightsift serve
```

## Checks

```
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
cd frontend && npm run lint && npm test && npm run test:e2e
```

The browser tests use an installed Chrome. No test needs the model or any photo files.

## Rules

- Never write to, move or delete a user's photo.
- A fix comes with a test that fails without it.
- A change to a measure or threshold comes with new output from `benchmarks/`. Choose thresholds on the tuning half only.
- Do not attach private photos to an issue. Remove GPS data first.
