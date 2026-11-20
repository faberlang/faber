//! The runner prints `bivalens`, the null value and a tuple head through the
//! display-token table of the printing function (need, unit U3).
#![allow(clippy::default_trait_access)]

use super::*;
use crate::value::{FieldOrder, MapKey};
use radix_lexer::Interner;
use std::{cell::RefCell, rc::Rc};

fn english() -> DisplayTokens {
    DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    }
}

fn show(value: &Value, order: FieldOrder<'_>) -> String {
    show_with(value, &Interner::new(), order)
}

fn show_with(value: &Value, interner: &Interner, order: FieldOrder<'_>) -> String {
    value
        .display(interner, order, Span::default())
        .expect("display")
}

fn empty_order<'a>(
    structs: &'a value::StructFieldOrder,
    variants: &'a value::StructFieldOrder,
) -> FieldOrder<'a> {
    FieldOrder::new(structs, variants)
}

#[test]
fn english_tokens_print_map_with_unit_key() {
    let (structs, variants) = Default::default();
    let tokens = english();
    let order = empty_order(&structs, &variants).with_tokens(&tokens);
    let mut entries = handroll::FxHashMap::default();
    entries.insert(MapKey::Unit, Value::Bool(false));
    let map = Value::Map(Rc::new(RefCell::new(entries)));
    assert_eq!(show(&map, order), "{none: false}");
}

fn bool_key_map() -> Value {
    let mut entries = handroll::FxHashMap::default();
    entries.insert(MapKey::Bool(true), Value::Int(1));
    Value::Map(Rc::new(RefCell::new(entries)))
}

#[test]
fn english_tokens_print_bool_map_key_as_true_false() {
    let (structs, variants) = Default::default();
    let tokens = english();
    let order = empty_order(&structs, &variants).with_tokens(&tokens);
    assert_eq!(show(&bool_key_map(), order), "{true: 1}");
    let mut entries = handroll::FxHashMap::default();
    entries.insert(MapKey::Bool(false), Value::Int(2));
    let map = Value::Map(Rc::new(RefCell::new(entries)));
    assert_eq!(show(&map, order), "{false: 2}");
}

#[test]
fn latin_tokens_print_bool_map_key_as_verum_falsum() {
    let (structs, variants) = Default::default();
    let latin = DisplayTokens::latin();
    let order = empty_order(&structs, &variants).with_tokens(&latin);
    assert_eq!(show(&bool_key_map(), order), "{verum: 1}");
    let mut entries = handroll::FxHashMap::default();
    entries.insert(MapKey::Bool(false), Value::Int(2));
    let map = Value::Map(Rc::new(RefCell::new(entries)));
    assert_eq!(show(&map, order), "{falsum: 2}");
    // A composite key's bool part prints through the tokens too.
    let mut entries = handroll::FxHashMap::default();
    entries.insert(
        MapKey::Tuple(vec![MapKey::Bool(true), MapKey::UInt(3)]),
        Value::Int(1),
    );
    let map = Value::Map(Rc::new(RefCell::new(entries)));
    assert_eq!(show(&map, order), "{verum,3: 1}");
}

#[test]
fn bool_key_inside_a_list_of_maps_uses_the_function_tokens() {
    let (structs, variants) = Default::default();
    let list = Value::Array(Rc::new(RefCell::new(vec![bool_key_map()])));
    let tokens = english();
    let order = empty_order(&structs, &variants).with_tokens(&tokens);
    assert_eq!(show(&list, order), "[{true: 1}]");
    let latin = DisplayTokens::latin();
    let order = empty_order(&structs, &variants).with_tokens(&latin);
    assert_eq!(show(&list, order), "[{verum: 1}]");
}

fn set_of(items: Vec<MapKey>) -> Value {
    Value::Set(Rc::new(RefCell::new(items.into_iter().collect())))
}

#[test]
fn english_tokens_print_bool_set_elements_as_true_false() {
    let (structs, variants) = Default::default();
    let tokens = english();
    let order = empty_order(&structs, &variants).with_tokens(&tokens);
    assert_eq!(show(&set_of(vec![MapKey::Bool(true)]), order), "[true]");
    assert_eq!(show(&set_of(vec![MapKey::Bool(false)]), order), "[false]");
}

#[test]
fn latin_tokens_print_bool_set_elements_as_verum_falsum() {
    let (structs, variants) = Default::default();
    let latin = DisplayTokens::latin();
    let order = empty_order(&structs, &variants).with_tokens(&latin);
    assert_eq!(show(&set_of(vec![MapKey::Bool(true)]), order), "[verum]");
    assert_eq!(show(&set_of(vec![MapKey::Bool(false)]), order), "[falsum]");
}

#[test]
fn one_element_sets_print_in_list_shape() {
    let (structs, variants) = Default::default();
    let tokens = english();
    let order = empty_order(&structs, &variants).with_tokens(&tokens);
    assert_eq!(show(&set_of(vec![MapKey::UInt(3)]), order), "[3]");
    assert_eq!(
        show(&set_of(vec![MapKey::Str("x".to_owned())]), order),
        "[\"x\"]"
    );
    assert_eq!(show(&set_of(vec![]), order), "[]");
}

#[test]
fn three_element_set_prints_list_shape_with_the_same_multiset_under_two_seeds() {
    let (structs, variants) = Default::default();
    let tokens = english();
    let order = empty_order(&structs, &variants).with_tokens(&tokens);
    let items: FxHashSet<MapKey> = [3_u64, 7, 11].into_iter().map(MapKey::UInt).collect();
    let multiset = |seed: u64| {
        let mut keys: Vec<&MapKey> = items.iter().collect();
        crate::shuffle::permute(&mut keys, seed);
        let text = value::display_set_keys(&keys, &Interner::new(), order, Span::default(), None)
            .expect("display");
        assert!(text.starts_with('[') && text.ends_with(']'), "{text}");
        let mut parts: Vec<String> = text[1..text.len() - 1]
            .split(", ")
            .map(str::to_owned)
            .collect();
        parts.sort();
        parts
    };
    assert_eq!(multiset(1), multiset(2));
    assert_eq!(multiset(1), ["11", "3", "7"]);
    let printed = show(
        &set_of(vec![MapKey::UInt(3), MapKey::UInt(7), MapKey::UInt(11)]),
        order,
    );
    assert!(
        printed.starts_with('[') && printed.ends_with(']'),
        "{printed}"
    );
}
