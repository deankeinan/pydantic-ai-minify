"""Capabilities for pydantic-ai that make model output smaller."""

from ._output_type import MinifyOutputType
from ._properties import SHORT_KEY_INSTRUCTIONS, MinifiedProperties, letter_keys, minify_properties
from ._tool_args import MinifyToolArgs

__all__ = (
    'SHORT_KEY_INSTRUCTIONS',
    'MinifiedProperties',
    'MinifyOutputType',
    'MinifyToolArgs',
    'letter_keys',
    'minify_properties',
)
