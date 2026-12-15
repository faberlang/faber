//! The width-changing list decode gate: a list conversion with
//! an endian hint and a different element bit width is refused by name; the
//! same-width list conversion is not matched.

use super::*;
use radix_types::{BitsWidth, NumericWidth, Primitive};

fn list_of(types: &mut TypeTable, element: TypeId) -> TypeId {
    types.array(element)
}

#[test]
fn raw_bits_are_admitted_on_the_c_target() {
    let mut types = TypeTable::new();
    let _b8 = types.bits(BitsWidth::B8);

    assert!(reject_bits_type(&types, Target::HirC).is_ok());
    // Metal admits authored bits to its emitter, which validates supported
    // conversion pairs and refuses unsupported shapes by name.
    assert!(reject_bits_type(&types, Target::MirMetal).is_ok());

    let error =
        reject_bits_type(&types, Target::HirFhir).expect_err("FHIR has no raw-bits carrier");
    assert!(error.args.iter().any(|arg| {
        arg.name == "issue" && arg.value == "bits_type_unsupported_on_target_not_yet"
    }));
}

#[test]
fn width_changing_list_decode_is_refused_by_name() {
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let (source, target) = (list_of(&mut types, b8), list_of(&mut types, u16_ty));
    let error = reject_list_width_decode(&types, Some(source), target, true, "rust")
        .expect_err("a width-changing list decode is refused");
    let args = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        args,
        [
            ("issue", "bits_conversion_unsupported_on_target_not_yet"),
            ("from", "list<b8>"),
            ("to", "list<u16>"),
            ("target", "rust"),
        ],
        "{error:?}"
    );
}

#[test]
fn same_width_list_conversion_is_not_matched() {
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let (source, target) = (list_of(&mut types, b8), list_of(&mut types, u8_ty));
    assert!(list_width_change(&types, source, target).is_none());
    assert!(reject_list_width_decode(&types, Some(source), target, false, "rust").is_ok());
}

#[test]
fn list_text_conversion_matches_both_directions_of_bits_and_text() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let b8 = types.bits(BitsWidth::B8);
    let b32 = types.bits(BitsWidth::B32);
    let (bytes, words) = (list_of(&mut types, b8), list_of(&mut types, b32));
    assert_eq!(
        list_text_conversion(&types, bytes, text),
        Some(("list<b8>".to_owned(), "string".to_owned()))
    );
    assert_eq!(
        list_text_conversion(&types, text, words),
        Some(("string".to_owned(), "list<b32>".to_owned()))
    );
    let error = reject_list_text_conversion(&types, Some(bytes), text, "go")
        .expect_err("the text decode is refused");
    let args = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        args,
        [
            ("issue", "bits_conversion_unsupported_on_target_not_yet"),
            ("from", "list<b8>"),
            ("to", "string"),
            ("target", "go"),
        ],
        "{error:?}"
    );
}

#[test]
fn list_text_conversion_leaves_other_pairs_alone() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let b8 = types.bits(BitsWidth::B8);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let (bits, bytes) = (list_of(&mut types, b8), list_of(&mut types, u8_ty));
    assert!(list_text_conversion(&types, bytes, text).is_none());
    assert!(list_text_conversion(&types, text, bytes).is_none());
    assert!(list_text_conversion(&types, bits, bytes).is_none());
    assert!(list_text_conversion(&types, text, text).is_none());
    assert!(reject_list_text_conversion(&types, Some(bytes), text, "go").is_ok());
    assert!(reject_list_text_conversion(&types, None, text, "go").is_ok());
}

#[test]
fn byte_text_conversion_is_the_eight_bit_pair_in_both_directions() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let (b8, b16) = (types.bits(BitsWidth::B8), types.bits(BitsWidth::B16));
    let (bytes, units) = (list_of(&mut types, b8), list_of(&mut types, b16));
    assert!(is_byte_text_conversion(&types, bytes, text));
    assert!(is_byte_text_conversion(&types, text, bytes));
    assert!(!is_byte_text_conversion(&types, units, text));
    assert!(!is_byte_text_conversion(&types, text, units));
    assert!(!is_byte_text_conversion(&types, bytes, bytes));
}

#[test]
fn non_byte_bits_are_admitted_on_native_and_ir_targets_and_refused_elsewhere() {
    let mut types = TypeTable::new();
    let _b4 = types.bits(BitsWidth::Width(4));

    for admitted in [
        Target::HirFaber,
        Target::MirStepper,
        Target::MirClif,
        Target::MirMetal,
    ] {
        assert!(
            reject_bits_type(&types, admitted).is_ok(),
            "expected {admitted:?} to admit bits[4]"
        );
    }

    for refused in [
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirC,
        Target::HirSwift,
        Target::HirPython,
        Target::MirWasm,
    ] {
        let err = reject_bits_type(&types, refused)
            .expect_err(&format!("expected {refused:?} to refuse bits[4]"));
        assert!(
            err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "non_byte_bits_target_unsupported_not_yet"
            }),
            "expected non_byte_bits_target_unsupported_not_yet for {refused:?}, got {err:?}"
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == "bits[4]"),
            "expected type=bits[4] for {refused:?}, got {err:?}"
        );
    }
}

#[test]
fn wide_bits_admitted_on_host_and_128_on_rust_but_refused_on_metal_and_secondary_targets() {
    let mut b128_types = TypeTable::new();
    let _b128 = b128_types.bits(BitsWidth::Width(128));
    for admitted in [
        Target::HirFaber,
        Target::HirRust,
        Target::MirStepper,
        Target::MirClif,
    ] {
        assert!(
            reject_bits_type(&b128_types, admitted).is_ok(),
            "expected {admitted:?} to admit b128"
        );
    }
    for refused in [
        Target::MirMetal,
        Target::HirC,
        Target::HirGo,
        Target::HirTypeScript,
        Target::MirWasm,
    ] {
        let err = reject_bits_type(&b128_types, refused)
            .expect_err(&format!("expected {refused:?} to refuse b128"));
        assert!(
            err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "wide_bits_target_unsupported_not_yet"
            }),
            "expected wide_bits_target_unsupported_not_yet for {refused:?}, got {err:?}"
        );
    }

    let mut b256_types = TypeTable::new();
    let _b256 = b256_types.bits(BitsWidth::Width(256));
    assert!(reject_bits_type(&b256_types, Target::MirClif).is_ok());
    assert!(reject_bits_type(&b256_types, Target::MirStepper).is_ok());
    assert!(reject_bits_type(&b256_types, Target::HirRust).is_err());
    assert!(reject_bits_type(&b256_types, Target::MirMetal).is_err());
}

#[test]
fn page_carrier_exception_does_not_hide_other_wide_bits_on_rust() {
    let mut only_w32 = TypeTable::new();
    let _w32 = only_w32.bits(BitsWidth::Width(1024));
    let err = reject_bits_type(&only_w32, Target::HirRust)
        .expect_err("w32 without pages must stay refused on HirRust");
    assert!(
        err.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "wide_bits_target_unsupported_not_yet"
        })
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "bits[1024]")
    );

    let mut pages_and_w32 = TypeTable::new();
    let one = pages_and_w32.intern_index(radix_types::IndexExpr::Literal(1));
    let _p1 = pages_and_w32.pages(one);
    let _w32 = pages_and_w32.page_block_carrier();
    assert!(
        reject_bits_type(&pages_and_w32, Target::HirRust).is_ok(),
        "pages + w32 page-block carrier is admitted on HirRust"
    );

    let _authored = pages_and_w32.bits(BitsWidth::Width(1024));
    assert!(reject_bits_type(&pages_and_w32, Target::HirRust).is_err());

    // Interning `bits[1024]` before another wide width (`b256` or `bits[2048]`)
    // must still refuse the unsupported width on `HirRust`.
    for (extra, expected_marker) in [
        (BitsWidth::Width(256), "b256"),
        (BitsWidth::Width(2048), "bits[2048]"),
    ] {
        let mut mixed = TypeTable::new();
        let count = mixed.intern_index(radix_types::IndexExpr::Literal(1));
        let _p1 = mixed.pages(count);
        let _w32 = mixed.page_block_carrier();
        let _other = mixed.bits(extra);
        let err = reject_bits_type(&mixed, Target::HirRust).expect_err(&format!(
            "expected HirRust to refuse {expected_marker} after w32"
        ));
        assert!(
            err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "wide_bits_target_unsupported_not_yet"
            }),
            "expected wide_bits_target_unsupported_not_yet for {expected_marker}, got {err:?}"
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == expected_marker),
            "expected type={expected_marker}, got {err:?}"
        );
    }
}

#[test]
fn page_carrier_exception_does_not_hide_authored_page_width_on_ts_and_python() {
    for target in [Target::HirTypeScript, Target::HirPython] {
        let mut pages_and_carrier = TypeTable::new();
        let one = pages_and_carrier.intern_index(radix_types::IndexExpr::Literal(1));
        let _p1 = pages_and_carrier.pages(one);
        let _w32 = pages_and_carrier.page_block_carrier();
        assert!(
            reject_bits_type(&pages_and_carrier, target).is_ok(),
            "{target} admits pages plus the unmarked w32 page-block carrier"
        );

        let _authored = pages_and_carrier.bits(BitsWidth::Width(1024));
        let err = reject_bits_type(&pages_and_carrier, target)
            .expect_err("authored bits[1024] must stay refused even beside pages");
        assert!(
            err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "wide_bits_target_unsupported_not_yet"
            }),
            "expected wide_bits_target_unsupported_not_yet on {target}, got {err:?}"
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == "bits[1024]"),
            "expected type=bits[1024] on {target}, got {err:?}"
        );
    }
}
