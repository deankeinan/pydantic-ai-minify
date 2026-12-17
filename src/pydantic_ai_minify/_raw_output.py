from __future__ import annotations

import re
from typing import Any

from pydantic_core import from_json

# The pattern pydantic-ai uses for JSON in a Markdown code fence.
_FENCED_JSON = re.compile(r'```(?:\w+)?\r?\n(\{.*?\})\s*(?:\r?\n?```|\Z)', re.DOTALL)


def parse_object(raw: Any, *, partial: bool = False) -> dict[str, Any] | None:
    """The JSON object in raw output or tool call arguments, given as text or already parsed, or `None`."""
    if isinstance(raw, str):
        fenced = None if raw.startswith('{') else _FENCED_JSON.search(raw)
        try:
            raw = from_json(fenced.group(1) if fenced else raw, allow_partial='trailing-strings' if partial else 'off')
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None
