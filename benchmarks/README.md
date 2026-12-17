# Results

## Overall

| | pairs | output tokens | input tokens | accuracy | change in accuracy [95% CI] |
|---|--:|--:|--:|--:|--:|
| gpt-6-luna | 130 | **−19%** | +9% | 97.8% → 98.3% | +0.51 [+0.20, +0.90] |
| claude-haiku-5-5 | 120 | **−25%** | +2% | 98.6% → 98.6% | +0.02 [−0.24, +0.35] |
| gemini-3.8-flash | 102 | **−22%** | +4% | 100.0% → 99.8% | −0.16 [−0.43, +0.06] |

## By experiment

Change in output tokens, then accuracy without → with short keys.

| | gpt-6-luna | claude-haiku-5-5 | gemini-3.8-flash |
|---|---|---|---|
| Invoice · 18 line items | **−18%**, 99.2% → 100.0% | **−28%**, 99.5% → 99.4% | **−20%**, 100.0% → 100.0% |
| Medical chronology · 12 encounters | **−21%**, 89.6% → 91.6% | **−24%**, 100.0% → 99.8% | **−22%**, 100.0% → 98.7% |
| Org chart · recursive, 23 departments | **−21%**, 100.0% → 100.0% | **−22%**, 100.0% → 100.0% | **−25%**, 100.0% → 100.0% |
| Catalog · union of 3 product types × 24 | **−17%**, 96.8% → 97.2% | **−25%**, 92.2% → 92.6% | **−22%**, 99.7% → 100.0% |
| Bank statement · 38 transactions | **−23%**, 100.0% → 100.0% | **−35%**, 100.0% → 100.0% | **−25%**, 100.0% → 100.0% |
| Word problems · 10 multi-step, reasoning | **−13%**, 100.0% → 100.0% | **−19%**, 100.0% → 100.0% | **−15%**, 100.0% → 100.0% |
| Travel desk · 8 tool calls | **−16%**, 100.0% → 100.0% | **−15%**, 99.9% → 100.0% | **−20%**, 100.0% → 100.0% |

## Method

- Each pair is the same source document, without and with short keys. 10 documents per experiment, in tool and native output
- Output tokens: median change over pairs. Accuracy: share of expected values matched exactly
- Run in October 2026 on pydantic-ai-slim 2.54.0, with thinking off
- Anthropic rejects recursive schemas in native output, so claude-haiku-5-5 has no org chart there
- 28 of 240 gemini-3.8-flash requests returned 503, so those pairs are missing

## Rerun

```sh
OPENAI_API_KEY=... uv run --group bench python -m benchmarks.output_type.run --models openai:gpt-6-luna --reps 10
OPENAI_API_KEY=... uv run --group bench python -m benchmarks.tool_args.run --models openai:gpt-6-luna --seeds 10

# These tables
uv run --group bench python -m benchmarks.report
```
