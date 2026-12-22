#![cfg(feature = "private-tests")]
//! Explicit conversions: the call chosen and where recovery goes.

use crate::test_support::emitted;

#[test]
fn a_bounded_bits_list_keeps_its_float_view_instead_of_the_widening_copy() {
    let code = emitted(
        "main {\n    let list<b32, size 1> single_bits ← [0x3f800000]\n    let list<f32> singles ← single_bits ↦ list<f32>\n    print singles\n}",
    );
    assert!(
        code.contains("faber_f32_of_bits"),
        "an element-class change keeps the representation-view route:\n{code}"
    );
    assert!(
        !code.contains("faber_list_f32_copy"),
        "the view must not collapse into a same-class widening copy:\n{code}"
    );
}

#[test]
fn bounded_list_recovery_effects_sequence_sibling_conversions() {
    let code = emitted(
        "fn recover_left() → list<int, size 2> {\n    print \"left recovery\"\n    return [7, 8]\n}\nfn recover_right() → list<int, size 2> {\n    print \"right recovery\"\n    return [6, 5]\n}\nfn combine(list<int, size 2> left, list<int, size 2> right) → int {\n    return left.length() + right.length()\n}\nmain {\n    let list<int> left ← [1]\n    let list<int> right ← [2]\n    print combine(left ↦ list<int, size 2> ⊥ recover_left(), right ↦ list<int, size 2> ⊥ recover_right())\n}",
    );
    let left = code
        .find("f_recover_left(faber_a)")
        .unwrap_or_else(|| panic!("left recovery missing:\n{code}"));
    let right = code
        .find("f_recover_right(faber_a)")
        .unwrap_or_else(|| panic!("right recovery missing:\n{code}"));
    let combine = code
        .find("f_combine(faber_t2, faber_t3);")
        .unwrap_or_else(|| panic!("ordered call missing:\n{code}"));
    assert!(left < right && right < combine, "{code}");
    assert!(
        code.contains("faber_list_i64 *faber_t2 = (__extension__")
            && code.contains("faber_list_i64 *faber_t3 = (__extension__"),
        "both conversions are bound before the call:\n{code}"
    );
}

#[test]
fn conversion_recovery_effect_is_sequenced_with_its_sibling() {
    let code = emitted(
        "fn recover() → int {\n    print \"recovery\"\n    return 7\n}\nfn sibling() → int {\n    print \"sibling\"\n    return 8\n}\nfn combine(int left, int right) → int {\n    return left\n}\nmain {\n    print combine(\"x\" ↦ int ⊥ recover(), sibling())\n}",
    );
    let conversion = code
        .find("int64_t faber_t1 = (__extension__")
        .unwrap_or_else(|| panic!("{code}"));
    let sibling = code
        .find("int64_t faber_t2 = f_sibling();")
        .unwrap_or_else(|| panic!("{code}"));
    let combine = code
        .find("f_combine(faber_t1, faber_t2);")
        .unwrap_or_else(|| panic!("{code}"));
    assert!(conversion < sibling && sibling < combine, "{code}");
    assert!(
        code.contains("f_recover()"),
        "the fallback remains lazy:\n{code}"
    );
}

#[test]
fn decimal_store_recovery_effect_is_sequenced_with_its_sibling() {
    let code = emitted(
        "fn backup() → d64 {\n    print \"recovery\"\n    return -1.0\n}\nfn combine(d64 left, d64 right) → d64 {\n    return left + right\n}\nmain {\n    let d64 top ← 1.0\n    let d64 other ← 2.0\n    combine((top + 1.0) ↦ d64 ⊥ (backup()), other)\n}",
    );
    assert!(
        code.contains("f_backup()"),
        "the fallback remains in the store:\n{code}"
    );
    assert!(
        code.contains("faber_dec faber_t1 = (__extension__"),
        "the effectful conversion is bound before the sibling argument:\n{code}"
    );
    assert!(
        code.contains("faber_dec faber_t2 = l_other; f_combine(faber_t1, faber_t2);"),
        "the call consumes the ordered temporaries:\n{code}"
    );
}

#[test]
fn lower_case_radix_hints_pack_and_parse_like_title_case() {
    let code = emitted(
        "main {\n    let ascii<size 2> text ← 255 ↦ ascii<size 2> via hex\n    print text\n    let i32 parsed ← \"ff\" ↦ i32 via hex\n    print parsed\n    let i32 bits ← \"101\" ↦ i32 via bin\n    print bits\n    let i32 octal ← \"777\" ↦ i32 via oct\n    print octal\n}",
    );
    assert!(
        code.contains("faber_try_ascii_pack(faber_a, INT64_C(255), 16, 2,"),
        "the lower-case hex hint packs at radix 16:\n{code}"
    );
    assert!(
        code.contains("faber_try_text_int(\"ff\", 16,")
            && code.contains("faber_try_text_int(\"101\", 2,")
            && code.contains("faber_try_text_int(\"777\", 8,"),
        "the lower-case radix hints reach the parser:\n{code}"
    );
}

#[test]
fn lower_case_rounding_hint_rounds_like_title_case() {
    let code = emitted("main {\n    let float f ← 2.5\n    print f ↦ int via floor\n}");
    assert!(
        code.contains("faber_try_float_int(l_f, 0,"),
        "the lower-case floor hint selects mode 0:\n{code}"
    );
}

#[test]
fn endian_conversion_routes_through_handler_and_channel() {
    let code = emitted(
        "fn decode(list<b8> raw) → u16 ⇥ string {\n    return raw ↦ u16 via le\n}\nmain {\n    let list<b8> short ← [52]\n    print short ↦ u16 via le ⊥ 7\n    do {\n        print decode(short)\n    }\n    catch err {\n        print \"caught\"\n    }\n    do {\n        print short ↦ u16 via le\n    }\n    catch err {\n        print \"caught-inline\"\n    }\n}",
    );
    assert!(
        code.contains("*faber_e = (faber_chan){true,"),
        "throwing function routes width mismatch through faber_e:\n{code}"
    );
    assert!(
        code.contains("goto faber_fail;"),
        "throwing function jumps to faber_fail:\n{code}"
    );
    assert!(
        code.contains("_handler;"),
        "inline do/catch routes width mismatch to handler:\n{code}"
    );
    assert!(
        !code.contains("faber_trap_class(\"list<b8> endian width mismatch\""),
        "handled endian conversions must not emit a direct trap:\n{code}"
    );
}

#[test]
fn decimal_conversion_range_traps_match_runner_on_c() {
    for (name, source, trapped) in [
        (
            "integer",
            include_str!(
                "../../../corpus/behavior/inf/integer-decimal-conversion-range-trap/main.fab"
            ),
            true,
        ),
        (
            "inf",
            include_str!("../../../corpus/behavior/inf/decimal-conversion-range-trap/main.fab"),
            true,
        ),
        (
            "decimal",
            include_str!(
                "../../../corpus/behavior/inf/decimal-store-conversion-range-trap/main.fab"
            ),
            true,
        ),
        (
            "channel",
            include_str!("../../../corpus/behavior/inf/decimal-conversion-error-channel/main.fab"),
            false,
        ),
    ] {
        let code = crate::test_support::program(name, source);
        let run = crate::test_support::run_c_output(&code);
        if trapped {
            assert_eq!(run.status.code(), Some(65), "{name}: {run:?}");
            assert_eq!(
                String::from_utf8_lossy(&run.stderr),
                "error: text to integer conversion out of range\n",
                "{name}"
            );
        } else {
            assert!(run.status.success(), "{name}: {run:?}");
            assert_eq!(
                String::from_utf8_lossy(&run.stdout),
                "text to integer conversion out of range\ntext to integer conversion out of range\n1.5\n7\n"
            );
        }
    }
}
