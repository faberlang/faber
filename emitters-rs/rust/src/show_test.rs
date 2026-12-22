//! Tests for type-directed composite member display (D2.8, pr3).

use radix_types::{NumericWidth, Primitive, Type, TypeTable};

use radix_codegen_shared::names::DisplayTokens;

use super::{composite_needs_show, member_format, show_member};

fn slot(types: &TypeTable, ty: radix_types::TypeId) -> &'static str {
    member_format(ty, false, "self.f", false, types, &DisplayTokens::latin()).slot
}

#[test]
fn debug_native_members_keep_debug() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let list_of_text = types.intern(Type::Array(text));
    for ty in [text, int, list_of_text] {
        assert!(!composite_needs_show(ty, &types));
        let member = member_format(ty, false, "self.f", false, &types, &DisplayTokens::latin());
        assert_eq!((member.slot, member.arg.as_str()), ("{:?}", "self.f"));
    }
}

#[test]
fn every_ascii_width_shows_as_double_quoted_text() {
    // pr4 / D10.5: `ascii<1>` is a string of length 1, so it quotes like every
    // other ascii; only a `char` is single-quoted.
    let mut types = TypeTable::new();
    let unbounded = types.primitive(Primitive::Ascii);
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let three = types.intern_index(radix_types::IndexExpr::Literal(3));
    let ascii1 = types.bounded_ascii(one);
    let ascii3 = types.bounded_ascii(three);
    for ty in [unbounded, ascii1, ascii3] {
        assert_eq!(
            show_member(ty, "x", &types, &DisplayTokens::latin()),
            "format!(\"{:?}\", x.to_string())"
        );
    }
    let list = types.intern(Type::Array(ascii1));
    assert!(
        show_member(list, "x", &types, &DisplayTokens::latin())
            .contains("format!(\"{:?}\", __e0.to_string())")
    );
}

#[test]
fn bool_prints_verum_and_falsum() {
    let types = TypeTable::new();
    let flag = types.primitive(Primitive::Bool);
    let member = member_format(
        flag,
        false,
        "self.ok",
        false,
        &types,
        &DisplayTokens::latin(),
    );
    assert_eq!(member.slot, "{}");
    assert_eq!(member.arg, "faber::display::bivalens(*&self.ok).to_owned()");
    // A binding that is already a reference is used as is.
    let member = member_format(flag, false, "__f0", true, &types, &DisplayTokens::latin());
    assert_eq!(member.arg, "faber::display::bivalens(*__f0).to_owned()");
}

#[test]
fn option_prints_none_or_the_bare_value() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let optional = types.intern(Type::Option(text));
    let member = member_format(
        optional,
        false,
        "self.opt",
        false,
        &types,
        &DisplayTokens::latin(),
    );
    assert_eq!(member.slot, "{}");
    // Present value is shown as a member (quoted text), never as `Some(..)`.
    assert_eq!(
        member.arg,
        "match &self.opt { Some(__v0) => format!(\"{:?}\", __v0), None => \"nihil\".to_owned() }"
    );
    assert!(!member.arg.contains("Some(\""));
}

#[test]
fn sponte_field_shows_as_an_option() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let member = member_format(int, true, "self.n", false, &types, &DisplayTokens::latin());
    assert_eq!(member.slot, "{}");
    assert!(member.arg.ends_with("None => \"nihil\".to_owned() }"));
}

#[test]
fn list_members_show_each_element_by_type() {
    let mut types = TypeTable::new();
    let flag = types.primitive(Primitive::Bool);
    let flags = types.intern(Type::Array(flag));
    assert!(composite_needs_show(flags, &types));
    assert_eq!(
        show_member(flags, "&xs", &types, &DisplayTokens::latin()),
        "format!(\"[{}]\", &xs.iter().map(|__e0| faber::display::bivalens(*__e0).to_owned()).collect::<Vec<String>>().join(\", \"))"
    );
    let int = types.primitive(Primitive::Int);
    let optional = types.intern(Type::Option(int));
    let options = types.intern(Type::Array(optional));
    let shown = show_member(options, "&xs", &types, &DisplayTokens::latin());
    assert!(shown.contains("None => \"nihil\".to_owned()"), "{shown}");
}

#[test]
fn vector_and_matrix_lanes_show_like_a_list() {
    // A fixed `vector`/`matrix` is a Rust array, so its own `Debug` prints
    // Rust's `true`/`false`; the runner prints the locale word per lane.
    let mut types = TypeTable::new();
    let flag = types.primitive(Primitive::Bool);
    let length = types.intern_index(radix_types::IndexExpr::Literal(2));
    let flags = types.intern(Type::Vector(flag, length));
    assert!(composite_needs_show(flags, &types));
    assert_eq!(
        show_member(flags, "&xs", &types, &DisplayTokens::latin()),
        "format!(\"[{}]\", &xs.iter().map(|__e0| faber::display::bivalens(*__e0).to_owned()).collect::<Vec<String>>().join(\", \"))"
    );
    let row = types.intern_index(radix_types::IndexExpr::Literal(1));
    let column = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![row, column]));
    let matrix = types.intern(Type::Matrix(flag, shape));
    let shown = show_member(matrix, "&xs", &types, &DisplayTokens::latin());
    assert!(
        shown.contains(
            "&xs.iter().map(|__r0| format!(\"[{}]\", __r0.iter().map(|__e1| faber::display::bivalens(*__e1).to_owned())"
        ) && shown.ends_with(".collect::<Vec<String>>().join(\", \"))"),
        "{shown}"
    );
    // A lane Rust's `Debug` already prints correctly keeps `Debug`.
    let int = types.primitive(Primitive::Int);
    let ints = types.intern(Type::Vector(int, length));
    assert!(!composite_needs_show(ints, &types));
    assert_eq!(
        show_member(ints, "&xs", &types, &DisplayTokens::latin()),
        "format!(\"{:?}\", &xs)"
    );
}

#[test]
fn floats_and_decimals_use_their_faber_forms() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    assert_eq!(
        member_format(
            float,
            false,
            "self.r",
            false,
            &types,
            &DisplayTokens::latin()
        )
        .arg,
        "faber::display::fractus(*&self.r)"
    );
    let d64 = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    assert_eq!(slot(&types, d64), "{}");
    assert_eq!(
        member_format(
            d64,
            false,
            "self.price",
            false,
            &types,
            &DisplayTokens::latin()
        )
        .arg,
        "faber::dec::fmt(faber::dec::of(*&self.price))"
    );
}

#[test]
fn bounded_list_prints_as_its_elements_not_as_the_carrier_struct() {
    // `ListaN`'s runtime `Debug` dumps `ListaN { n, len, items }`; a printed
    // `lista<T, magnitudo N>` is the list literal of its initialized elements.
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let flag = types.primitive(Primitive::Bool);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(3));
    let ints = types.intern(Type::BoundedArray {
        element: int,
        capacity,
    });
    let flags = types.intern(Type::BoundedArray {
        element: flag,
        capacity,
    });
    assert!(composite_needs_show(ints, &types));
    assert_eq!(
        show_member(ints, "&xs", &types, &DisplayTokens::latin()),
        "format!(\"{:?}\", &(&xs)[..])"
    );
    let shown = show_member(flags, "&xs", &types, &DisplayTokens::latin());
    assert!(
        shown.contains("&xs.iter().map(|__e0| faber::display::bivalens"),
        "{shown}"
    );
}

#[test]
fn nullable_union_is_a_value_slot_and_keeps_debug() {
    // A `T ∪ nihil` built as a raw union (the compiler-owned `scrinium`
    // fields) renders as the `faber::Valor` carrier, not `Option<T>`: matching
    // `Some`/`None` on it does not compile. It keeps `{:?}`, sponte or not, and
    // is not wrapped a second time.
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let none = types.primitive(Primitive::None);
    let nullable = types.intern(Type::Union(vec![text, none]));
    for sponte in [false, true] {
        let member = member_format(
            nullable,
            sponte,
            "self.parent_id",
            false,
            &types,
            &DisplayTokens::latin(),
        );
        assert_eq!(
            (member.slot, member.arg.as_str()),
            ("{:?}", "self.parent_id")
        );
    }
    assert!(!composite_needs_show(nullable, &types));
    let list = types.intern(Type::Array(nullable));
    assert!(!composite_needs_show(list, &types));
}

#[test]
fn map_shows_key_and_value_through_the_core() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let d64 = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let plain = types.intern(Type::Map(text, int));
    assert!(!composite_needs_show(plain, &types));
    let priced = types.intern(Type::Map(text, d64));
    assert!(composite_needs_show(priced, &types));
    let shown = show_member(priced, "x", &types, &DisplayTokens::latin());
    assert!(
        shown.contains("(x).iter().map(|(__k0, __e0)|")
            && shown.contains("format!(\"{:?}\", __k0)")
            && shown.contains("faber::dec::fmt(faber::dec::of(*__e0))"),
        "{shown}"
    );
    // A map nested in a list and a decimal key both route through the same arm.
    let list = types.intern(Type::Array(priced));
    assert!(composite_needs_show(list, &types));
    let keyed = types.intern(Type::Map(d64, int));
    assert!(
        show_member(keyed, "x", &types, &DisplayTokens::latin())
            .contains("faber::dec::fmt(faber::dec::of(*__k0))")
    );
}

#[test]
fn tuple_shows_each_element_under_the_iuncta_head() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let d64 = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    // Every tuple needs the show path: the `iuncta` head differs from Debug
    // even when every element is plain.
    let plain = types.intern(Type::Tuple(vec![int, int]));
    assert!(composite_needs_show(plain, &types));
    let pair = types.intern(Type::Tuple(vec![d64, int]));
    assert!(composite_needs_show(pair, &types));
    let shown = show_member(pair, "x", &types, &DisplayTokens::latin());
    assert!(
        shown.contains("iuncta [{}, {}]")
            && shown.contains("faber::dec::fmt(faber::dec::of(*__t0x0))")
            && shown.contains("format!(\"{:?}\", __t0x1)"),
        "{shown}"
    );
    // A tuple in a list routes through the same arm at the next depth.
    let list = types.intern(Type::Array(pair));
    assert!(composite_needs_show(list, &types));
    assert!(
        show_member(list, "x", &types, &DisplayTokens::latin())
            .contains("faber::dec::fmt(faber::dec::of(*__t1x0))")
    );
}

fn english() -> DisplayTokens {
    DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    }
}

#[test]
fn english_tokens_print_true_false_none_and_tuple_inline() {
    let mut types = TypeTable::new();
    let flag = types.primitive(Primitive::Bool);
    let int = types.primitive(Primitive::Int);
    let optional = types.intern(Type::Option(flag));
    let pair = types.intern(Type::Tuple(vec![flag, int]));

    let shown = show_member(flag, "x", &types, &english());
    assert_eq!(shown, "(if *x { \"true\" } else { \"false\" }).to_owned()");

    let shown = show_member(optional, "x", &types, &english());
    assert!(shown.contains("None => \"none\".to_owned()"), "{shown}");
    assert!(
        shown.contains("\"true\"") && !shown.contains("nihil"),
        "{shown}"
    );

    let shown = show_member(pair, "x", &types, &english());
    assert!(shown.contains("format!(\"tuple [{}, {}]\""), "{shown}");
    assert!(
        !shown.contains("iuncta") && !shown.contains("verum"),
        "{shown}"
    );
}

#[test]
fn latin_tokens_keep_the_runtime_helper_text() {
    let mut types = TypeTable::new();
    let flag = types.primitive(Primitive::Bool);
    let optional = types.intern(Type::Option(flag));
    assert_eq!(
        show_member(flag, "x", &types, &DisplayTokens::latin()),
        "faber::display::bivalens(*x).to_owned()"
    );
    assert!(
        show_member(optional, "x", &types, &DisplayTokens::latin())
            .contains("None => \"nihil\".to_owned()")
    );
}

#[test]
fn tensor_flat_display_selects_packed_carrier_and_keeps_dense_accessor() {
    let mut types = TypeTable::new();
    let shape = types.rank0_shape();
    for (width, accessor) in [
        (NumericWidth::UnsignedBits(6), ".planata::<u8>()"),
        (NumericWidth::SignedBits(12), ".planata::<i16>()"),
        (NumericWidth::U8, ".planata()"),
    ] {
        let elem = types.sized_numeric(Primitive::Int, width);
        let tensor = types.tensor_with_shape(elem, shape);
        let shown = super::tensor_flat_template(tensor, "value", &types, &DisplayTokens::latin());
        assert!(shown.contains(&format!("value{accessor}")), "{shown}");
    }
}
