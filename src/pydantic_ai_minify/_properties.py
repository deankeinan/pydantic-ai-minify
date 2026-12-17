"""Rename the properties of a JSON schema to short keys, and rename the keys of data to match.

- One short key per property name, the same across the whole schema.
- A short key is never also a property name.
- Only declared properties are renamed: additional properties, as in `dict[str, int]`, are data.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from pydantic_ai import JsonSchemaTransformer

__all__ = ('SHORT_KEY_INSTRUCTIONS', 'MinifiedProperties', 'letter_keys', 'minify_properties')

JsonSchema = dict[str, Any]
KeyGenerator = Callable[[int], str]
Loc = tuple[str | int, ...]

SHORT_KEY_INSTRUCTIONS = (
    "Property keys are short codes: write them exactly as given. Each property's description names its field."
)
"""Without these, a model that isn't held to the schema may write property names, which saves nothing."""


def letter_keys(index: int) -> str:
    """The default key generator: `a`, `b`, ... `z`, `aa`, `ab`, ..."""
    # Letters, because digits look like list numbers and some models stop the list early.
    key = ''
    index += 1
    while index:
        index, letter = divmod(index - 1, 26)
        key = chr(ord('a') + letter) + key
    return key


@dataclass(frozen=True)
class MinifiedProperties:
    """A schema before and after `minify_properties`, and the names that connect the two."""

    original_schema: JsonSchema
    minified_schema: JsonSchema
    """The schema to send to the model: short keys, with the property names in the descriptions."""
    short_keys: Mapping[str, str]
    """Short key by property name."""
    property_names: Mapping[str, str]
    """Property name by short key."""

    def minify(self, data: Any) -> Any:
        """Rename property names in `data` to short keys."""
        return _rename_keys(data, [self.minified_schema], self.minified_schema, self.short_keys)

    def restore(self, data: Any) -> Any:
        """Rename short keys in `data` to property names. Property names already there are kept."""
        return _rename_keys(data, [self.original_schema], self.original_schema, self.property_names)

    def minify_error(self, error: Mapping[str, Any], data: Any) -> tuple[Loc, Any]:
        """The `loc` and `input` of a validation error in short keys. `data` is the whole value that failed."""
        loc: Loc = tuple(error['loc'])
        short_loc: list[str | int] = []
        subschemas = [self.minified_schema]
        in_member = False  # the previous item was a discriminator value, so this one is a key
        for depth, item in enumerate(loc):
            subschemas = _resolve(subschemas, self.minified_schema)
            discriminators = [s['discriminator'].get('propertyName') for s in subschemas if 'discriminator' in s]
            values = [data.get(self.property_names.get(k, k)) for k in discriminators] if isinstance(data, dict) else []
            is_discriminator_value = not in_member and item in values
            if error['type'] == 'missing' and depth == len(loc) - 1:
                # A missing property isn't in `data`, and `input` is the object without it.
                short_loc.append(self.short_keys.get(item, item) if isinstance(item, str) else item)
            elif is_discriminator_value or not _contains(data, item):
                # A union member, such as `'Address'`. One that is also a key in `data` is taken for the key.
                short_loc.append(item)
                in_member = in_member or is_discriminator_value
            else:
                key, below = _property_or_item(subschemas, item, self.short_keys)
                short_loc.append(key)
                data, subschemas, in_member = data[item], below, False
        return tuple(short_loc), _rename_keys(data, subschemas, self.minified_schema, self.short_keys)


def minify_properties(schema: JsonSchema, *, key_generator: KeyGenerator = letter_keys) -> MinifiedProperties:
    """Rename every property in `schema` to a short key, and put its name in its description.

    - `schema` is not mutated. Results are cached.
    - Not supported: `if`/`then`/`else`, `not` and `dependentRequired`, which pydantic doesn't generate.
    """
    return _minify(json.dumps(schema), key_generator)


class _VisitSubschemas(JsonSchemaTransformer):
    """Calls `visit` on every subschema."""

    def __init__(self, schema: JsonSchema, visit: Callable[[JsonSchema], None]):
        super().__init__(schema)
        self.visit = visit

    def transform(self, schema: JsonSchema) -> JsonSchema:
        self.visit(schema)
        return schema


@lru_cache(maxsize=256)
def _minify(schema_json: str, key_generator: KeyGenerator) -> MinifiedProperties:
    original: JsonSchema = json.loads(schema_json)

    names: dict[str, None] = {}
    _VisitSubschemas(original, lambda schema: names.update(dict.fromkeys(schema.get('properties', ())))).walk()
    # At most `len(names)` generated keys are also property names, so twice as many is enough.
    candidates = (key for key in map(key_generator, range(2 * len(names))) if key not in names)
    short_keys = dict(zip(names, candidates, strict=False))
    if len(set(short_keys.values())) < len(names):
        raise ValueError('`key_generator` must return a different key for every index')

    def rename_properties(schema: JsonSchema) -> None:
        if 'properties' in schema:
            schema['properties'] = {
                short_keys[name]: _with_name_in_description(subschema, name)
                for name, subschema in schema['properties'].items()
            }
        if 'required' in schema:
            schema['required'] = [short_keys.get(name, name) for name in schema['required']]
        if name := schema.get('discriminator', {}).get('propertyName'):
            schema['discriminator'] = {**schema['discriminator'], 'propertyName': short_keys.get(name, name)}

    renamed = _VisitSubschemas(original, rename_properties).walk()

    def rename_default_and_examples(schema: JsonSchema) -> None:
        if 'default' in schema:
            schema['default'] = _rename_keys(schema['default'], [schema], renamed, short_keys)
        if isinstance(examples := schema.get('examples'), list):
            schema['examples'] = [_rename_keys(example, [schema], renamed, short_keys) for example in examples]

    minified = _VisitSubschemas(renamed, rename_default_and_examples).walk()
    return MinifiedProperties(original, minified, short_keys, {key: name for name, key in short_keys.items()})


def _with_name_in_description(subschema: Any, name: str) -> Any:
    if subschema is False:
        return subschema
    rest = dict(subschema) if isinstance(subschema, dict) else {}
    description = rest.pop('description', None)
    # Without the format, some models write malformed dates.
    if formats := _formats(rest):
        name = f'{name} ({", ".join(formats)})'
    return {'description': f'{name}: {description}' if description else name, **rest}


def _formats(schema: Any) -> list[str]:
    """The `format` of a property, of its `anyOf` members and of its items."""
    if not isinstance(schema, dict):
        return []
    inner = [*schema.get('anyOf', ()), schema.get('items')]
    found = [schema['format']] if isinstance(schema.get('format'), str) else []
    return list(dict.fromkeys([*found, *(fmt for subschema in inner for fmt in _formats(subschema))]))


def _rename_keys(data: Any, subschemas: list[JsonSchema], root: JsonSchema, renames: Mapping[str, str]) -> Any:
    """Rename the keys of `data` that `subschemas` declare. `subschemas` already use the new names."""
    if not isinstance(data, (dict, list)):
        return data
    subschemas = _resolve(subschemas, root)
    if isinstance(data, list):
        return [
            _rename_keys(value, _property_or_item(subschemas, index, renames)[1], root, renames)
            for index, value in enumerate(data)
        ]
    renamed: dict[str | int, Any] = {}
    for key, value in data.items():
        new_key, below = _property_or_item(subschemas, key, renames)
        renamed[new_key] = _rename_keys(value, below, root, renames)
    return renamed


def _property_or_item(
    subschemas: list[JsonSchema], key: str | int, renames: Mapping[str, str]
) -> tuple[str | int, list[JsonSchema]]:
    """The new name of a key or list index, and the subschemas of its value."""
    if isinstance(key, int):
        return key, [item for schema in subschemas if isinstance(item := _item(schema, key), dict)]
    name = renames.get(key, key)
    # In `Model | dict[str, X]`, a key that could be either is the property.
    if declared := [schema['properties'][name] for schema in subschemas if name in schema.get('properties', {})]:
        return name, declared
    additional = [
        subschema
        for schema in subschemas
        for subschema in (schema.get('additionalProperties'), *schema.get('patternProperties', {}).values())
    ]
    return key, [subschema for subschema in additional if isinstance(subschema, dict)]


def _contains(data: Any, item: str | int) -> bool:
    if isinstance(data, dict):
        return item in data
    return isinstance(data, list) and isinstance(item, int) and item < len(data)


def _item(schema: JsonSchema, index: int) -> Any:
    items = schema.get('items')
    positional = schema.get('prefixItems') or (items if isinstance(items, list) else [])
    return positional[index] if index < len(positional) else items


def _resolve(subschemas: Iterable[Any], root: JsonSchema) -> list[JsonSchema]:
    """`subschemas`, and every subschema they reach through `$ref`, `anyOf`, `oneOf` and `allOf`."""
    found: dict[int, JsonSchema] = {}
    pending = list(subschemas)
    while pending:
        schema = pending.pop()
        if isinstance(schema, dict) and id(schema) not in found:
            found[id(schema)] = schema
            if isinstance(ref := schema.get('$ref'), str):
                pending.append(root if ref == '#' else root.get('$defs', {}).get(ref.removeprefix('#/$defs/')))
            pending.extend(member for keyword in ('anyOf', 'oneOf', 'allOf') for member in schema.get(keyword, ()))
    return list(found.values())
