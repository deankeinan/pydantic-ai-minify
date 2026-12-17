"""Draw the README's pictures of one bank transaction: its schema and its JSON, without and with short keys.

uv run --group bench python -m benchmarks.readme_example
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import tiktoken

from pydantic_ai_minify import minify_properties

from .tasks import Transaction

HERE = Path(__file__).parent
ENCODING = tiktoken.get_encoding('o200k_base')
MINIFIED = minify_properties(Transaction.model_json_schema())
ANNOTATIONS = {
    'posting_date': 'date',
    'merchant_name': 'str',
    'amount_usd': 'float',
    'spending_category': 'Literal[...]',
    'is_recurring_charge': 'bool',
}

# GitHub's page colors, light and dark.
STYLE = """
text { font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; white-space: pre; fill: #1f2328 }
.background { fill: #ffffff } .highlight { fill: #b6e3ff }
@media (prefers-color-scheme: dark) {
  text { fill: #f0f6fc } .background { fill: #0d1117 } .highlight { fill: #0c4a8f }
}
"""
CHAR_WIDTH, LINE_HEIGHT = 7.2, 20

Line = tuple[str, list[str]]
"""A line of text, and the adjacent parts of it to highlight."""


def draw(file_name: str, lines: list[Line]) -> None:
    body: list[str] = []
    for i, (line, highlights) in enumerate(lines):
        y = 15 + i * LINE_HEIGHT
        x = line.index(''.join(highlights)) * CHAR_WIDTH
        for part in highlights:
            width = len(part) * CHAR_WIDTH
            rect = f'x="{x + 0.5:.1f}" y="{y - 12}" width="{width - 1:.1f}" height="16" rx="3"'
            body.append(f'<rect class="highlight" {rect}/>')
            x += width
        body.append(f'<text y="{y}" textLength="{len(line) * CHAR_WIDTH:.1f}">{escape(line)}</text>')
    width, height = round(max(len(line) for line, _ in lines) * CHAR_WIDTH) + 2, len(lines) * LINE_HEIGHT
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<style>{STYLE}</style>',
        '<rect class="background" width="100%" height="100%"/>',
        *body,
        '</svg>\n',
    ]
    (HERE / file_name).write_text('\n'.join(svg))


def schema_lines(*, short_keys: bool) -> list[Line]:
    """The `Transaction` class, with its property names highlighted."""
    schema = MINIFIED.minified_schema if short_keys else MINIFIED.original_schema
    lines: list[Line] = [('class Transaction(BaseModel):', [])]
    for name, annotation in ANNOTATIONS.items():
        key = MINIFIED.short_keys[name] if short_keys else name
        declaration = f'    {key}: {annotation}'
        if description := schema['properties'][key].get('description'):
            declaration += f" = Field(description='{description}')"
        if len(declaration) > 60:
            declaration = declaration.replace('Field(', 'Field(\n        ').removesuffix(')') + '\n    )'
        lines += [(line, [name] if name in line else []) for line in declaration.split('\n')]
    return lines


def json_lines(data: Any) -> list[Line]:
    """One property per line, with each token of its key highlighted."""
    output = json.dumps(data, separators=(',', ':'))
    print(f'{len(ENCODING.encode(output))} tokens: {output}')
    lines: list[Line] = []
    for line in output.replace(',"', ',\n "').split('\n'):
        [key] = re.findall(r'"(\w+)":', line)
        lines.append((line, [ENCODING.decode([token]) for token in ENCODING.encode(key)]))
    return lines


def main() -> None:
    transaction = Transaction(
        posting_date=date(2026, 5, 2),
        merchant_name='Spotify',
        amount_usd=-57.02,
        spending_category='subscriptions',
        is_recurring_charge=True,
    ).model_dump(mode='json')
    draw('readme_schema_without.svg', schema_lines(short_keys=False))
    draw('readme_schema_with.svg', schema_lines(short_keys=True))
    draw('readme_json_without.svg', json_lines(transaction))
    draw('readme_json_with.svg', json_lines(MINIFIED.minify(transaction)))


if __name__ == '__main__':
    main()
