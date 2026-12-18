# pydantic-ai-minify

Naively: if you're requesting N>1 cardinality of the same structured output from your inference provider, you stand to save a couple beans (-20% output tokens) by minifying your output schema.

<table align="left"><tr><td>

Rather than requesting

![The Transaction schema, with the properties posting_date, merchant_name, amount_usd, spending_category and is_recurring_charge.](https://raw.githubusercontent.com/deankeinan/pydantic-ai-minify/main/benchmarks/readme_schema_without.svg)

</td></tr></table>
<table align="left"><tr><td>

You can ask for

![The same schema with the properties a to e. The types are the same, and each property name is in the description.](https://raw.githubusercontent.com/deankeinan/pydantic-ai-minify/main/benchmarks/readme_schema_with.svg)

</td></tr></table>
<br clear="all">

`pydantic-ai-minify` does this transformation for you :) 

<table align="left"><tr><td>

Without: 38 tokens

![One transaction as JSON, with property names: 38 tokens.](https://raw.githubusercontent.com/deankeinan/pydantic-ai-minify/main/benchmarks/readme_json_without.svg)

</td></tr></table>
<table align="left"><tr><td>

With short keys: 29 tokens

![The same transaction with short keys: 29 tokens.](https://raw.githubusercontent.com/deankeinan/pydantic-ai-minify/main/benchmarks/readme_json_with.svg)

</td></tr></table>
<br clear="all">

## Evaluation
- 7 experiments were designed to measure output token reduction and evaluate impact on accuracy.
- At 350+ pairs of runs (with + without minification), no significant loss of accuracy was measured. 
- Scenarios and full results can be found in [`benchmarks/`](https://github.com/deankeinan/pydantic-ai-minify/tree/main/benchmarks). 

| | Output tokens | Accuracy |
|---|--:|--:|
| gpt-6-luna | **−19%** | +0.5% ± 0.3% |
| claude-haiku-5-5 | **−25%** | 0.0% ± 0.3% |
| gemini-3.8-flash | **−22%** | −0.2% ± 0.2% |


## Usage

```sh
uv add pydantic-ai-minify

# or feel free to fork / reimplement!
```

```python
from pydantic_ai import Agent
from pydantic_ai_minify import MinifyOutputType, MinifyToolArgs

agent = Agent(
    'openai:gpt-6-luna',
    output_type=Itinerary,
    tools=[search_flights, book_flight],
    capabilities=[
        MinifyOutputType(),  # structured output
        MinifyToolArgs(),  # tool call arguments
    ],
)
```

## How it works

A [Pydantic AI](https://ai.pydantic.dev) Capability  transforms the schema before each model request, transposing property names into descriptions, and translates short keys back during output validation.

A short key is issued for each property in your declared output schema. 

## License
This is a reference implementation in a few hundred lines of code. 

Please feel free to fork + reimplement etc. 

MIT license