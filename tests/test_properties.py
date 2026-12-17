from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from pydantic_ai_minify import letter_keys, minify_properties


class Address(BaseModel):
    street_name: str = Field(description='Street and number')
    postal_code: str


class Person(BaseModel):
    full_name: str = Field(description='First and last name')
    age: int
    home: Address
    tags: dict[str, int]
    previous_homes: list[Address] = []
    extra: Any = None


def schema_of(tp: Any) -> dict[str, Any]:
    return TypeAdapter(tp).json_schema()


def test_minified_schema():
    minified = minify_properties(schema_of(Person))

    assert minified.short_keys == {
        'full_name': 'a',
        'age': 'b',
        'home': 'c',
        'tags': 'd',
        'previous_homes': 'e',
        'extra': 'f',
        'street_name': 'g',
        'postal_code': 'h',
    }
    properties = minified.minified_schema['properties']
    assert list(properties) == ['a', 'b', 'c', 'd', 'e', 'f']
    assert properties['a']['description'] == 'full_name: First and last name'
    assert properties['b']['description'] == 'age'
    assert properties['c'] == {'description': 'home', '$ref': '#/$defs/Address'}
    assert minified.minified_schema['required'] == ['a', 'b', 'c', 'd']
    address = minified.minified_schema['$defs']['Address']
    assert list(address['properties']) == ['g', 'h']
    assert address['required'] == ['g', 'h']


def test_descriptions_name_the_format():
    class Visit(BaseModel):
        seen_on: date
        booked_at: datetime | None = Field(default=None, description='When the booking was made')
        follow_ups: list[date]
        notes: str

    properties = minify_properties(schema_of(Visit)).minified_schema['properties']
    assert [subschema['description'] for subschema in properties.values()] == [
        'seen_on (date)',
        'booked_at (date-time): When the booking was made',
        'follow_ups (date)',
        'notes',
    ]


def test_schema_is_not_mutated():
    schema = schema_of(Person)
    before = repr(schema)
    minify_properties(schema)
    assert repr(schema) == before


def test_additional_properties_keep_their_keys():
    minified = minify_properties(schema_of(Person))
    data = {
        'full_name': 'Ada Lovelace',
        'age': 36,
        'home': {'street_name': '12 St James Sq', 'postal_code': 'SW1'},
        'tags': {'a': 5, 'age': 3},  # one looks like a short key, one like a property name
        'previous_homes': [{'street_name': 'a', 'postal_code': 'b'}],
        'extra': {'full_name': 'not a property here'},
    }
    short = minified.minify(data)
    assert short == {
        'a': 'Ada Lovelace',
        'b': 36,
        'c': {'g': '12 St James Sq', 'h': 'SW1'},
        'd': {'a': 5, 'age': 3},
        'e': [{'g': 'a', 'h': 'b'}],
        'f': {'full_name': 'not a property here'},
    }
    assert minified.restore(short) == data


def test_restore_keeps_property_names():
    minified = minify_properties(schema_of(Person))
    mixed = {'a': 'Ada', 'age': 36, 'home': {'g': 'x', 'postal_code': 'y'}}
    restored = minified.restore(mixed)
    assert restored == {'full_name': 'Ada', 'age': 36, 'home': {'street_name': 'x', 'postal_code': 'y'}}
    assert minified.restore(restored) == restored


def test_a_short_key_is_never_also_a_property_name():
    class Weird(BaseModel):
        name: str
        one: int = Field(alias='a')
        two: int = Field(alias='b')

    minified = minify_properties(schema_of(Weird))
    assert set(minified.short_keys.values()).isdisjoint({'a', 'b'})
    assert minified.restore(minified.minify({'name': 'x', 'a': 1, 'b': 2})) == {'name': 'x', 'a': 1, 'b': 2}


class Cat(BaseModel):
    kind: Literal['cat'] = 'cat'
    meow_volume: int


class Dog(BaseModel):
    kind: Literal['dog'] = 'dog'
    bark_volume: int


class Pets(BaseModel):
    pets: list[Cat | Dog]
    favorite: Cat | Dog = Field(discriminator='kind')


def test_unions_and_discriminators():
    minified = minify_properties(schema_of(Pets))
    favorite = minified.minified_schema['properties'][minified.short_keys['favorite']]
    assert favorite['discriminator']['propertyName'] == minified.short_keys['kind']

    data = {
        'pets': [{'kind': 'cat', 'meow_volume': 3}, {'kind': 'dog', 'bark_volume': 9}],
        'favorite': {'kind': 'dog', 'bark_volume': 11},
    }
    restored = minified.restore(minified.minify(data))
    assert restored == data
    TypeAdapter(Pets).validate_python(restored)


class Tree(BaseModel):
    label: str
    children: list[Tree] = []


def test_recursive_models():
    minified = minify_properties(schema_of(Tree))
    data = {'label': 'root', 'children': [{'label': 'a', 'children': [{'label': 'b', 'children': []}]}]}
    assert minified.restore(minified.minify(data)) == data


def test_default_and_examples_use_short_keys():
    class WithDefault(BaseModel):
        home: Address = Field(
            default=Address(street_name='x', postal_code='y'),
            examples=[Address(street_name='e', postal_code='f')],
        )

    minified = minify_properties(schema_of(WithDefault))
    home = minified.minified_schema['properties']['a']
    assert home['default'] == {'b': 'x', 'c': 'y'}
    assert home['examples'] == [{'b': 'e', 'c': 'f'}]


def test_properties_named_like_json_schema_keywords():
    class Meta(BaseModel):
        properties: dict[str, str]
        required: bool
        items: list[int]

    minified = minify_properties(schema_of(Meta))
    assert minified.short_keys == {'properties': 'a', 'required': 'b', 'items': 'c'}
    data = {'properties': {'a': 'b'}, 'required': True, 'items': [1]}
    assert minified.restore(minified.minify(data)) == data


def minified_errors(tp: Any, data: Any) -> dict[tuple[Any, ...], Any]:
    """The validation errors for `data`, as `{loc: input}` in short keys."""
    minified = minify_properties(schema_of(tp))
    with pytest.raises(ValidationError) as exc_info:
        TypeAdapter(tp).validate_python(data)
    return dict(minified.minify_error(error, data) for error in exc_info.value.errors())


def test_minify_error():
    data = {
        'full_name': 'Ada',
        'home': {'street_name': 'x'},
        'tags': {'age': 'old'},
        'previous_homes': [{'street_name': 'a', 'postal_code': 12}],
    }
    assert minified_errors(Person, data) == {
        # `input` of a missing property is the object without it.
        ('b',): {'a': 'Ada', 'c': {'g': 'x'}, 'd': {'age': 'old'}, 'e': [{'g': 'a', 'h': 12}]},
        ('c', 'h'): {'g': 'x'},
        # An additional property keeps its key, even one that is also a property name.
        ('d', 'age'): 'old',
        ('e', 0, 'h'): 12,
    }


class Text(BaseModel):
    type: Literal['text']
    text: str


class ImageUrl(BaseModel):
    type: Literal['image_url']
    image_url: dict[str, str]


class Message(BaseModel):
    content: list[Annotated[Text | ImageUrl, Field(discriminator='type')]]
    fallback: Text | int | None = None


def test_minify_error_keeps_union_member_names():
    k = minify_properties(schema_of(Message)).short_keys
    data = {'content': [{'type': 'text', 'text': 5}, {'type': 'image_url'}], 'fallback': {'type': 'text'}}
    assert minified_errors(Message, data) == {
        # The discriminator value `text`, then the property `text`.
        (k['content'], 0, 'text', k['text']): 5,
        (k['content'], 1, 'image_url', k['image_url']): {k['type']: 'image_url'},
        # Without a discriminator, pydantic names the member by its type.
        (k['fallback'], 'Text', k['text']): {k['type']: 'text'},
        (k['fallback'], 'int'): {k['type']: 'text'},
    }


class UserTurn(BaseModel):
    role: Literal['user']
    content: list[Annotated[Text | ImageUrl, Field(discriminator='type')]]


class SystemTurn(BaseModel):
    role: Literal['system']
    system: str


class Chat(BaseModel):
    turns: list[Annotated[UserTurn | SystemTurn, Field(discriminator='role')]]


def test_minify_error_in_nested_discriminated_unions():
    k = minify_properties(schema_of(Chat)).short_keys
    data = {'turns': [{'role': 'user', 'content': [{'type': 'text', 'text': 5}]}, {'role': 'system', 'system': 7}]}
    assert minified_errors(Chat, data) == {
        (k['turns'], 0, 'user', k['content'], 0, 'text', k['text']): 5,
        (k['turns'], 1, 'system', k['system']): 7,
    }


class Caption(BaseModel):
    text: str


def test_minify_error_for_a_property_named_like_a_discriminator_value():
    # Found by test_fuzz.py: `text` is a property of `Caption`, and a discriminator value of the other member.
    tp = dict[str, Caption | Annotated[Text | ImageUrl, Field(discriminator='type')]]
    k = minify_properties(schema_of(tp)).short_keys
    assert minified_errors(tp, {'x': {'unexpected': 1}})[('x', 'Caption', k['text'])] == {'unexpected': 1}
    assert minified_errors(tp, {'x': {'text': 5}})[('x', 'Caption', k['text'])] == 5


def test_minify_error_for_a_union_member_beside_additional_properties():
    # Found by test_fuzz.py: `int` is a union member here, though the other member allows any key.
    k = minify_properties(schema_of(int | dict[str, Address])).short_keys
    assert minified_errors(int | dict[str, Address], {'home': {'street_name': 'x'}}) == {
        ('int',): {'home': {k['street_name']: 'x'}},
        ('dict[str,Address]', 'home', k['postal_code']): {k['street_name']: 'x'},
    }


@pytest.mark.parametrize('key_generator', [lambda i: 'k', lambda i: 'postal_code'], ids=['repeats', 'property-name'])
def test_key_generator_must_return_different_keys(key_generator: Any):
    with pytest.raises(ValueError, match='different key'):
        minify_properties(schema_of(Address), key_generator=key_generator)


def test_custom_key_generator():
    minified = minify_properties(schema_of(Address), key_generator=lambda i: str(i + 1))
    assert minified.short_keys == {'street_name': '1', 'postal_code': '2'}


def test_letter_keys():
    assert [letter_keys(i) for i in (0, 1, 25, 26, 27, 701, 702)] == ['a', 'b', 'z', 'aa', 'ab', 'zz', 'aaa']
