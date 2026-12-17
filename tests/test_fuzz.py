"""Property-based tests on random types with random valid values.

- Every example is a pair `(type, value)`. `jsonschema` decides what is valid, independently of `src/`.
- Not generated: unions such as `Model | dict[str, int]`, where a key could be a property or an additional one.
"""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import json
import keyword
import os
import re
import string
from typing import Annotated, Any, Generic, Literal, NotRequired, TypeVar, Union

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, create_model
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import GenerateToolJsonSchema
from typing_extensions import TypedDict

from pydantic_ai_minify import MinifyOutputType, MinifyToolArgs, minify_properties

T = TypeVar('T')
counter = itertools.count()


@dataclasses.dataclass(frozen=True)
class Spec:
    tp: Any
    values: st.SearchStrategy[Any]
    """Valid values, as JSON data."""
    declared: bool = False
    """A value can be an object with declared properties."""
    additional: bool = False
    """A value can be an object with additional properties."""
    below: tuple[tuple[str, Spec], ...] = ()
    """The types inside: `.name` for a property, `[]` for an item, `{}` for an additional property."""
    members: tuple[Spec, ...] = ()
    """The members, for a union."""


def ambiguous(a: Spec, b: Spec, seen: frozenset[tuple[int, int]] = frozenset()) -> bool:
    """Whether `a | b` has a declared and an additional property in the same place, at any depth."""
    if (id(a), id(b)) in seen:
        return False
    seen = seen | {(id(a), id(b))}
    if a.members or b.members:
        return any(ambiguous(x, y, seen) for x in a.members or (a,) for y in b.members or (b,))
    if (a.declared and b.additional) or (a.additional and b.declared):
        return True
    return any(ambiguous(x, y, seen) for where, x in a.below for there, y in b.below if where == there)


# JSON Schema keywords, short keys and names that need escaping. Without `$ref` and `$defs`: pydantic 2.13
# can't generate a schema when a property with one of those names is in a default value.
AWKWARD_NAMES = st.sampled_from(
    ['properties', 'required', 'items', 'type', 'description', 'default', 'anyOf', 'oneOf', 'enum', 'title', 'const']
    + ['additionalProperties', 'discriminator', 'examples', 'a', 'b', '1', 'id', 'kind', 'data', 'result', 'response']
    + ['a b', 'naïve', 'x.y', 'a/b', 'a~b']
)
# The names of union members in the `loc` of a validation error.
MEMBER_NAMES = st.sampled_from(['int', 'str', 'bool', 'float', 'Tree', 'Folder', 'variant-0', 'variant-1'])
PROPERTY_NAMES = AWKWARD_NAMES | MEMBER_NAMES | st.text(string.ascii_lowercase + '_', min_size=3, max_size=6)
# Never a property name, often the same as a short key.
ADDITIONAL_KEYS = st.sampled_from(['c', 'd', 'e', 'f', 'aa', 'ab', '7', '']) | st.text(
    string.ascii_uppercase, max_size=3
)


class Tree(BaseModel):
    label: str
    children: list[Tree] = []


class File(BaseModel):
    file_name: str
    size_bytes: int


class Folder(BaseModel):
    folder_name: str
    entries: list[Folder | File] = []


class Box(BaseModel, Generic[T]):
    content: T
    label: str = 'box'


class Page(BaseModel, Generic[T]):
    items: list[T]
    next_page: Page[T] | None = None


def recursive_values(leaf: dict[str, st.SearchStrategy[Any]], children_key: str) -> st.SearchStrategy[Any]:
    return st.recursive(
        st.fixed_dictionaries(leaf),
        lambda inner: st.fixed_dictionaries({**leaf, children_key: st.lists(inner, max_size=2)}),
        max_leaves=4,
    )


short_text = st.text(max_size=6)
file_values = st.fixed_dictionaries({'file_name': short_text, 'size_bytes': st.integers(0, 999)})
LEAVES = [
    Spec(int, st.integers(-999, 999)),
    Spec(str, short_text),
    Spec(bool, st.booleans()),
    Spec(float, st.floats(-999, 999, allow_nan=False).map(lambda f: round(f, 2))),
    Spec(type(None), st.none()),
    Spec(datetime.date, st.dates().map(str)),
    Spec(datetime.datetime, st.datetimes().map(lambda moment: moment.isoformat())),
    Spec(Literal['red', 'green', 7], st.sampled_from(['red', 'green', 7])),
    Spec(Tree, recursive_values({'label': short_text}, 'children'), declared=True),
    Spec(
        Folder,
        st.recursive(
            st.fixed_dictionaries({'folder_name': short_text}),
            lambda inner: st.fixed_dictionaries(
                {'folder_name': short_text, 'entries': st.lists(inner | file_values, max_size=2)}
            ),
            max_leaves=4,
        ),
        declared=True,
    ),
]


def constantly(value: Any) -> Any:
    return lambda: value


@st.composite
def objects(draw: st.DrawFn, children: st.SearchStrategy[Spec]) -> Spec:
    """A model, TypedDict or dataclass with random properties, some optional."""
    kind = draw(st.sampled_from(['model', 'typeddict', 'dataclass']))
    names = PROPERTY_NAMES
    if kind == 'dataclass':  # no aliases, so names must be identifiers
        names = names.filter(lambda n: n.isidentifier() and not keyword.iskeyword(n))
    properties = draw(
        st.lists(st.tuples(names, children, st.booleans()), min_size=1, max_size=4, unique_by=lambda p: p[0])
    )
    type_name = f'{kind.title()}{next(counter)}'
    if kind == 'model':
        tp: Any = create_model(  # pyright: ignore[reportCallIssue]
            type_name,
            **{
                f'f{i}': (spec.tp, Field(alias=name) if required else Field(default=draw(spec.values), alias=name))
                for i, (name, spec, required) in enumerate(properties)
            },
        )
    elif kind == 'typeddict':
        annotations = {name: spec.tp if required else NotRequired[spec.tp] for name, spec, required in properties}
        tp = TypedDict(type_name, annotations)  # type: ignore[misc]
    else:
        fields: list[Any] = [(name, spec.tp) for name, spec, required in properties if required]
        for name, spec, required in properties:  # defaults go last in a dataclass
            if not required:
                fields.append((name, spec.tp, dataclasses.field(default_factory=constantly(draw(spec.values)))))
        tp = dataclasses.make_dataclass(type_name, fields)
    return Spec(
        tp,
        st.fixed_dictionaries(
            {name: spec.values for name, spec, required in properties if required},
            optional={name: spec.values for name, spec, required in properties if not required},
        ),
        declared=True,
        below=tuple((f'.{name}', spec) for name, spec, _ in properties),
    )


@st.composite
def discriminated_unions(draw: st.DrawFn, children: st.SearchStrategy[Spec]) -> Spec:
    discriminator = draw(PROPERTY_NAMES)
    members: list[Spec] = []
    for i in range(draw(st.integers(2, 3))):
        value = f'variant-{i}'
        # Often a member has a property named like its discriminator value, as in `{"type": "text", "text": ...}`.
        names = st.just(value) | PROPERTY_NAMES if discriminator != value else PROPERTY_NAMES
        names = names.filter(lambda n: n != discriminator)
        properties = draw(st.lists(st.tuples(names, children), max_size=2, unique_by=lambda p: p[0]))
        # Pydantic looks up the field name as well as its alias, so the field name is never in PROPERTY_NAMES.
        model = create_model(  # pyright: ignore[reportCallIssue]
            f'Variant{next(counter)}',
            discriminator_field=(Literal[value], Field(alias=discriminator)),  # type: ignore[valid-type]
            **{f'f{j}': (spec.tp, Field(alias=name)) for j, (name, spec) in enumerate(properties)},
        )
        values = st.fixed_dictionaries({discriminator: st.just(value), **{name: s.values for name, s in properties}})
        member = Spec(model, values, declared=True, below=tuple((f'.{name}', spec) for name, spec in properties))
        assume(not any(ambiguous(member, other) for other in members))
        members.append(member)
    return Spec(
        Annotated[Union[tuple(m.tp for m in members)], Field(discriminator='discriminator_field')],  # noqa: UP007
        st.one_of([m.values for m in members]),
        declared=True,
        members=tuple(members),
    )


def unions(pair: tuple[Spec, Spec]) -> Spec | None:
    a, b = pair
    if ambiguous(a, b):
        return None
    return Spec(Union[a.tp, b.tp], a.values | b.values, members=(a, b))  # noqa: UP007


def listed(spec: Spec, max_size: int = 3) -> Spec:
    return Spec(list[spec.tp], st.lists(spec.values, max_size=max_size), below=(('[]', spec),))


def extend(children: st.SearchStrategy[Spec]) -> st.SearchStrategy[Spec]:
    return st.one_of(
        objects(children),
        discriminated_unions(children),
        discriminated_unions(discriminated_unions(children)),
        children.map(listed),
        children.map(
            lambda s: Spec(
                dict[str, s.tp],
                st.dictionaries(ADDITIONAL_KEYS, s.values, max_size=3),
                additional=True,
                below=(('{}', s),),
            )
        ),
        st.tuples(children, children).map(
            lambda p: Spec(
                tuple[p[0].tp, p[1].tp],
                st.tuples(p[0].values, p[1].values).map(list),
                below=(('[]', p[0]), ('[]', p[1])),
            )
        ),
        st.tuples(children, children).map(unions).filter(lambda s: s is not None),
        children.map(
            lambda s: Spec(
                Box[s.tp],
                st.fixed_dictionaries({'content': s.values}, optional={'label': short_text}),
                declared=True,
                below=(('.content', s),),
            )
        ),
        children.map(
            lambda s: Spec(
                Page[s.tp],
                st.fixed_dictionaries({'items': st.lists(s.values, max_size=2)}, optional={'next_page': st.none()}),
                declared=True,
                below=(('.items', listed(s, max_size=2)),),
            )
        ),
    )


specs = st.recursive(st.sampled_from(LEAVES), extend, max_leaves=8)


@st.composite
def cases(draw: st.DrawFn) -> tuple[Any, Any]:
    spec = draw(specs)
    return spec.tp, draw(spec.values)


def keys_of(data: Any) -> set[str]:
    if isinstance(data, dict):
        return set(data) | {k for v in data.values() for k in keys_of(v)}
    if isinstance(data, list):
        return {k for v in data for k in keys_of(v)}
    return set()


def subschemas_of(schema: Any) -> Any:
    """Every subschema pydantic can generate, found without the code in `src/`."""
    if not isinstance(schema, dict):
        return
    yield schema
    for keyword_ in ('properties', '$defs'):
        for subschema in schema.get(keyword_, {}).values():
            yield from subschemas_of(subschema)
    for keyword_ in ('anyOf', 'oneOf', 'prefixItems'):
        for subschema in schema.get(keyword_, []):
            yield from subschemas_of(subschema)
    for keyword_ in ('items', 'additionalProperties'):
        yield from subschemas_of(schema.get(keyword_))


def entries(data: Any, path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """The path of every dict entry and list item in `data`."""
    out: list[tuple[Any, ...]] = []
    children = data.items() if isinstance(data, dict) else enumerate(data) if isinstance(data, list) else ()
    for key, value in children:
        out.append((*path, key))
        out.extend(entries(value, (*path, key)))
    return out


WRONG = {'\x00': None}  # valid for no type, and its key is no property name


def invalid_at(data: Any, path: tuple[Any, ...], *, delete: bool) -> Any:
    """`data` with the entry at `path` deleted, or replaced with `WRONG`."""
    data = json.loads(json.dumps(data))
    parent = data
    for key in path[:-1]:
        parent = parent[key]
    if delete:
        del parent[path[-1]]
    else:
        parent[path[-1]] = WRONG
    return data


def expected_error(error: Any, restored: Any, minified: Any, short_keys: Any) -> tuple[Any, Any]:
    """The `loc` and `input` in short keys, worked out from the data alone.

    `restored` and `minified` are the same data, so their entries are in the same order.
    """
    loc = error['loc']
    short_loc: list[Any] = []
    in_member = False
    for depth, item in enumerate(loc):
        is_dict = isinstance(restored, dict)
        if not in_member and is_dict and str(item).startswith('variant-') and item in restored.values():
            short_loc.append(item)  # a discriminator value
            in_member = True
        elif is_dict and item in restored:
            key = list(minified)[list(restored).index(item)]
            short_loc.append(key)
            restored, minified, in_member = restored[item], minified[key], False
        elif isinstance(restored, list) and isinstance(item, int) and item < len(restored):
            short_loc.append(item)
            restored, minified, in_member = restored[item], minified[item], False
        elif error['type'] == 'missing' and depth == len(loc) - 1:
            short_loc.append(short_keys.get(item, item))
        else:
            short_loc.append(item)  # a union member
    return tuple(short_loc), minified


EXAMPLES = int(os.environ.get('FUZZ_EXAMPLES', 400))
fuzz = settings(max_examples=EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck))


@fuzz
@given(cases(), st.data())
def test_minify_properties(case: tuple[Any, Any], data: st.DataObject):
    tp, value = case
    adapter = TypeAdapter(tp)
    schema = adapter.json_schema(schema_generator=GenerateToolJsonSchema)
    assert Draft202012Validator(schema).is_valid(value), 'the strategy should only generate valid values'

    minified = minify_properties(schema)
    minified_schema, minified_value = minified.minified_schema, minified.minify(value)
    Draft202012Validator.check_schema(minified_schema)
    names, keys = set(minified.short_keys), set(minified.short_keys.values())

    assert len(keys) == len(names) and keys.isdisjoint(names)
    assert Draft202012Validator(minified_schema).is_valid(minified_value)
    assert keys_of(minified_value).isdisjoint(names)
    restored = minified.restore(minified_value)
    assert restored == value
    assert adapter.validate_python(restored) == adapter.validate_python(value)
    assert minified.restore(value) == value  # property names are kept

    for subschema in subschemas_of(minified_schema):
        for key, sub in subschema.get('properties', {}).items():
            name = minified.property_names[key]
            assert re.match(rf'{re.escape(name)}( \([a-z, -]+\))?(: |$)', sub['description'])
            if 'format' in sub:
                assert sub['description'].startswith(f'{name} ({sub["format"]}')
        if 'discriminator' in subschema:
            assert subschema['discriminator']['propertyName'] in keys
        if 'default' in subschema:
            with_definitions = {**subschema, '$defs': minified_schema.get('$defs', {})}
            assert Draft202012Validator(with_definitions).is_valid(subschema['default'])

    if not (paths := entries(minified_value)):
        return
    invalid = invalid_at(minified_value, data.draw(st.sampled_from(paths)), delete=data.draw(st.booleans()))
    restored = minified.restore(invalid)

    # The minified schema is neither stricter nor looser than the original schema.
    assert Draft202012Validator(minified_schema).is_valid(invalid) == Draft202012Validator(schema).is_valid(restored)

    try:
        adapter.validate_python(restored)
    except ValidationError as e:
        for error in e.errors():
            expected = expected_error(error, restored, invalid, minified.short_keys)
            assert minified.minify_error(error, restored) == expected


@settings(max_examples=max(EXAMPLES // 8, 50), deadline=None, suppress_health_check=list(HealthCheck))
@given(cases(), st.booleans())
async def test_output_is_the_same_with_minify_output_type(case: tuple[Any, Any], as_text: bool):
    tp, value = case
    raw = lambda args: json.dumps(args) if as_text else args  # noqa: E731
    output_type = create_model('Output', value=(tp, ...))
    seen: dict[str, Any] = {}

    def without(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [tool] = info.output_tools
        seen['schema'] = tool.parameters_json_schema
        return ModelResponse(parts=[ToolCallPart(tool.name, raw({'value': value}))])

    def with_capability(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [tool] = info.output_tools
        args = minify_properties(seen['schema']).minify({'value': value})
        assert Draft202012Validator(tool.parameters_json_schema).is_valid(args)
        return ModelResponse(parts=[ToolCallPart(tool.name, raw(args))])

    expected = await Agent(FunctionModel(without), output_type=output_type).run('go')
    agent = Agent(FunctionModel(with_capability), output_type=output_type, capabilities=[MinifyOutputType()])
    assert (await agent.run('go')).output == expected.output


@settings(max_examples=max(EXAMPLES // 8, 50), deadline=None, suppress_health_check=list(HealthCheck))
@given(cases())
async def test_tool_args_are_the_same_with_minify_tool_args(case: tuple[Any, Any]):
    tp, value = case
    received: list[Any] = []

    def record(value: Any, note: str = '') -> str:
        received.append(value)
        return 'ok'

    record.__annotations__['value'] = tp
    seen: dict[str, Any] = {}

    def model(*, short_keys: bool) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            [tool] = info.function_tools
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart('done')])
            args = {'value': value}
            if short_keys:
                args = minify_properties(seen['schema']).minify(args)
                assert Draft202012Validator(tool.parameters_json_schema).is_valid(args)
            else:
                seen['schema'] = tool.parameters_json_schema
            return ModelResponse(parts=[ToolCallPart(tool.name, args)])

        return FunctionModel(respond)

    await Agent(model(short_keys=False), tools=[record]).run('go')
    result = await Agent(model(short_keys=True), tools=[record], capabilities=[MinifyToolArgs()]).run('go')

    without, with_capability = received
    assert with_capability == without
    [args] = [
        part.args for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)
    ]
    assert args == {'value': value}


@pytest.mark.parametrize(
    'tp, value',
    [
        (Box[Tree], {'content': {'label': 'a', 'children': [{'label': 'b'}]}}),
        (Page[Box[int]], {'items': [{'content': 1}], 'next_page': {'items': [], 'next_page': None}}),
        (Folder, {'folder_name': 'root', 'entries': [{'file_name': 'a', 'size_bytes': 1}, {'folder_name': 'sub'}]}),
        (dict[str, Box[int]], {'a': {'content': 1}, 'b': {'content': 2, 'label': 'x'}}),
    ],
    ids=['generic-of-recursive', 'recursive-generic', 'mutual-recursion', 'additional-properties-like-short-keys'],
)
def test_generic_and_recursive_types(tp: Any, value: Any):
    minified = minify_properties(TypeAdapter(tp).json_schema(schema_generator=GenerateToolJsonSchema))
    minified_value = minified.minify(value)
    assert Draft202012Validator(minified.minified_schema).is_valid(minified_value)
    assert keys_of(minified_value).isdisjoint(minified.short_keys)
    assert minified.restore(minified_value) == value
