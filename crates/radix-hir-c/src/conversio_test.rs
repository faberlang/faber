//! Explicit conversions: the call chosen and where recovery goes.

use crate::test_support::{emitted, inline, program, run_c, run_c_code};

#[test]
fn ascii_byte_conversion_distinguishes_ascii_from_valid_utf8() {
    let source = "main {\n    let list<b8> utf8 ← |c3 a9|\n    let string decoded ← utf8 ↦ string\n    let ascii narrowed ← utf8 ↦ ascii ⊥ 'n/a'\n    print decoded\n    print narrowed\n}";
    let code = emitted(source);
    assert!(code.contains("faber_try_bytes_text(faber_a,"), "{code}");
    assert!(code.contains("faber_try_bytes_ascii(faber_a,"), "{code}");
    assert_eq!(run_c(source), "é\nn/a\n");
}

#[test]
fn bounded_bytes_scalar_encoding_and_decoding_keep_the_endian_hint() {
    let source = "main {\n    let u16 number ← 258\n    let list<b8, size 2> encoded ← number ↦ list<b8, size 2> via Be\n    let list<b8> raw ← encoded ↦ list<b8>\n    print encoded ↦ u16 via Be\n    print raw ↦ u16 via Be\n}";
    let code = emitted(source);
    assert!(
        code.contains("faber_bits_from_bytes(faber_a, &faber_scalar_bytes"),
        "{code}"
    );
    assert!(code.contains("faber_bytes_bits"), "{code}");
    assert_eq!(run_c(source), "258\n258\n");
}

#[test]
fn widening_bounded_bytes_copies_back_to_growable_storage() {
    let source = "main {\n    let u16 number ← 258\n    let list<b8, size 2> bounded ← number ↦ list<b8, size 2> via Be\n    mut list<b8> raw ← bounded ↦ list<b8>\n    raw.append(3)\n    print raw.length()\n}";
    let code = emitted(source);
    assert!(code.contains("faber_list_b8_copy(faber_a"), "{code}");
    assert_eq!(run_c(source), "3\n");
}

#[test]
fn bounded_byte_conversion_keeps_the_unbounded_source_growable() {
    let source = "main {\n    mut list<b8> raw ← |61 62|\n    let list<b8, size 8> bounded ← raw ↦ list<b8, size 8>\n    raw.append(99)\n    mut list<b8> widened ← bounded ↦ list<b8>\n    widened.append(100)\n    print raw.length()\n    print bounded.length()\n    print widened.length()\n}";
    assert_eq!(run_c(source), "3\n2\n3\n");
}

#[test]
fn bounded_bytes_all_scalar_widths_round_trip_in_both_orders() {
    let source = "main {\n    let i16 signed16 ← -2\n    let list<b8, size 2> s16_le ← signed16 ↦ list<b8, size 2> via Le\n    let list<b8, size 2> s16_be ← signed16 ↦ list<b8, size 2> via Be\n    print s16_le ↦ i16 via Le\n    print s16_be ↦ i16 via Be\n    let u16 unsigned16 ← 65535\n    let list<b8, size 2> u16_le ← unsigned16 ↦ list<b8, size 2> via Le\n    let list<b8, size 2> u16_be ← unsigned16 ↦ list<b8, size 2> via Be\n    print u16_le ↦ u16 via Le\n    print u16_be ↦ u16 via Be\n    let i32 signed32 ← -123456\n    let list<b8, size 4> s32_le ← signed32 ↦ list<b8, size 4> via Le\n    let list<b8, size 4> s32_be ← signed32 ↦ list<b8, size 4> via Be\n    print s32_le ↦ i32 via Le\n    print s32_be ↦ i32 via Be\n    let u32 unsigned32 ← 4000000000\n    let list<b8, size 4> u32_le ← unsigned32 ↦ list<b8, size 4> via Le\n    let list<b8, size 4> u32_be ← unsigned32 ↦ list<b8, size 4> via Be\n    print u32_le ↦ u32 via Le\n    print u32_be ↦ u32 via Be\n    let i64 signed64 ← -9000000000000000000\n    let list<b8, size 8> s64_le ← signed64 ↦ list<b8, size 8> via Le\n    let list<b8, size 8> s64_be ← signed64 ↦ list<b8, size 8> via Be\n    print s64_le ↦ i64 via Le\n    print s64_be ↦ i64 via Be\n    let u64 unsigned64 ← 18000000000000000000\n    let list<b8, size 8> u64_le ← unsigned64 ↦ list<b8, size 8> via Le\n    let list<b8, size 8> u64_be ← unsigned64 ↦ list<b8, size 8> via Be\n    print u64_le ↦ u64 via Le\n    print u64_be ↦ u64 via Be\n    let f32 single ← 1.5\n    let list<b8, size 4> f32_le ← single ↦ list<b8, size 4> via Le\n    let list<b8, size 4> f32_be ← single ↦ list<b8, size 4> via Be\n    print f32_le ↦ f32 via Le\n    print f32_be ↦ f32 via Be\n    let f64 double ← -0.25\n    let list<b8, size 8> f64_le ← double ↦ list<b8, size 8> via Le\n    let list<b8, size 8> f64_be ← double ↦ list<b8, size 8> via Be\n    print f64_le ↦ f64 via Le\n    print f64_be ↦ f64 via Be\n}";
    assert_eq!(
        run_c(source),
        "-2\n-2\n65535\n65535\n-123456\n-123456\n4000000000\n4000000000\n-9000000000000000000\n-9000000000000000000\n18000000000000000000\n18000000000000000000\n1.5\n1.5\n-0.25\n-0.25\n"
    );
}

#[test]
fn bounded_bytes_append_checks_its_type_capacity() {
    let code = emitted(
        "main {\n    let list<b8> raw ← ||\n    mut list<b8, size 2> bytes ← raw ↦ list<b8, size 2>\n    bytes.append(1)\n    bytes.append(2)\n    print bytes.length()\n}",
    );
    assert!(code.contains("->len >= 2"), "{code}");
    assert!(
        code.contains("bounded collection push at capacity"),
        "{code}"
    );
    assert_eq!(
        run_c(
            "main {\n    let list<b8> raw ← ||\n    mut list<b8, size 2> bytes ← raw ↦ list<b8, size 2>\n    bytes.append(1)\n    bytes.append(2)\n    print bytes.length()\n}",
        ),
        "2\n"
    );
}

#[test]
fn bounded_byte_conversion_assignment_checks_before_storing() {
    let source = "main {\n    mut list<b8, size 2> bounded ← |78| ↦ list<b8, size 2>\n    let list<b8> raw ← |61 62 63|\n    bounded ↤ raw ⊥ (|7a| ↦ list<b8, size 2>)\n    print bounded.length()\n}";
    let code = emitted(source);
    assert!(code.contains("->len <= 2"), "{code}");
    assert!(
        code.contains("list<b8> to bounded list<b8> conversion failed"),
        "{code}"
    );
    assert_eq!(run_c(source), "1\n");
}

#[test]
fn bounded_bytes_overflow_conversion_uses_the_carrier_failure_text() {
    let code = emitted(
        "main {\n    let list<b8> raw ← |61 62 63|\n    let list<b8, size 2> bounded ← raw ↦ list<b8, size 2>\n    print bounded.length()\n}",
    );
    assert!(
        code.contains("list<b8> to bounded list<b8> conversion failed"),
        "{code}"
    );
}

#[test]
fn bounded_bytes_overflow_recovery_returns_the_fallback_bytes() {
    let source = "main {\n    let list<b8> raw ← |61 62 63|\n    let list<b8, size 2> bounded ← raw ↦ list<b8, size 2> ⊥ (|7a| ↦ list<b8, size 2>)\n    print bounded.length()\n}";
    assert_eq!(run_c(source), "1\n");
}

#[test]
fn an_infallible_conversion_is_one_expression() {
    let code = emitted(
        "main {\n    let int n ← 7\n    print n ↦ float\n    print n ↦ string\n    print n ↦ bool\n}",
    );
    assert!(code.contains("((double)l_n)"), "{code}");
    assert!(code.contains("faber_int_text(faber_a, l_n)"), "{code}");
    assert!(code.contains("((l_n) != 0)"), "{code}");
}

#[test]
fn parsing_text_without_recovery_fails_with_the_runners_text() {
    let code = emitted("main {\n    print \"42\" ↦ int\n}");
    assert!(code.contains("faber_try_text_int(\"42\""), "{code}");
    assert!(
        code.contains("faber_conv_fail(FABER_CONV_TEXT_INT, "),
        "{code}"
    );
}

#[test]
fn recovery_takes_the_place_of_a_failed_conversion() {
    let code = emitted("main {\n    print \"x\" ↦ int ⊥ -1\n}");
    assert!(code.contains("== 0 ? ((int64_t)faber_v"), "{code}");
    assert!(!code.contains("faber_conv_fail"), "{code}");
}

#[test]
fn a_float_to_integer_conversion_needs_its_rounding_hint() {
    let code = emitted("main {\n    let float f ← 2.5\n    print f ↦ int via HalfEven\n}");
    assert!(code.contains("faber_try_float_int(l_f, 3,"), "{code}");
}

#[test]
fn a_list_converts_to_a_fixed_bounded_copy() {
    let code =
        emitted("main {\n    let list<int> d ← [1, 2, 3]\n    print d ↦ list<int, size 2>\n}");
    assert!(
        code.contains("faber_list_i64_bounded(faber_a, l_d, 2,"),
        "{code}"
    );
}

#[test]
fn inf_narrowing_falls_back_and_policy_conversions_keep_the_big_value() {
    let source = "main {\n    let inf big ← 18446744073709551616\n    let u8 checked ← big ↦ u8 ⊥ 7\n    let wrapping<u8> wrapped ← big ↦ wrapping<u8>\n    let saturating<u8> clamped ← big ↦ saturating<u8>\n    print checked, wrapped, clamped\n}";
    let code = emitted(source);
    assert!(code.contains("faber_magnus_try_int("), "{code}");
    assert!(code.contains("faber_magnus_mod("), "{code}");
    assert!(code.contains("faber_magnus_clamp("), "{code}");
    assert_eq!(run_c(source), "7 0 255\n");
}

#[test]
fn inf_conversions_widen_parse_and_round_without_a_fixed_width_intermediate() {
    let source = "main {\n    let inf widened ← 18446744073709551615 ↦ inf\n    let inf parsed ← \"123456789012345678901234567890\" ↦ inf ⊥ 0\n    let inf hex ← \"ff\" ↦ inf via Hex ⊥ 0\n    let inf floored ← -2.5 ↦ inf via Floor ⊥ 99\n    let d64 decimal ← -2.5\n    let inf truncated ← decimal ↦ inf via Trunc ⊥ 99\n    let inf invalid ← ∞ ↦ inf via Trunc ⊥ 7\n    let f64 back ← widened ↦ f64\n    print widened + 1, parsed, hex, floored, truncated, invalid, back\n}";
    let code = emitted(source);
    assert!(code.contains("faber_magnus_parse(faber_a"), "{code}");
    assert!(code.contains("faber_magnus_from_double(faber_a"), "{code}");
    assert!(code.contains("faber_magnus_f64(faber_a"), "{code}");
    assert_eq!(
        run_c(source),
        "18446744073709551616 123456789012345678901234567890 255 -3 -2 7 18446744073709551616.0\n"
    );
}

#[test]
fn inf_to_decimal_checks_the_bounded_decimal_slot_and_recovers() {
    let source = "main {\n    let inf fits ← 42\n    let inf too_large ← 92233720369\n    let d64 okay ← fits ↦ d64 ⊥ 0.5\n    let d64 fallback ← too_large ↦ d64 ⊥ 1.25\n    print okay, fallback\n}";
    assert_eq!(run_c(source), "42 1.25\n");
}

#[test]
fn inf_values_store_into_bounded_cells_through_the_full_magnitude_check() {
    let source = "main {\n    let inf value ← 255\n    let u8 small ← value\n    print small\n}";
    let code = emitted(source);
    assert!(code.contains("faber_magnus_store(faber_a"), "{code}");
    assert_eq!(run_c(source), "255\n");
}

#[test]
fn inf_converts_to_and_from_endian_bytes_and_dynamic_values() {
    let source = "main {\n    let inf positive ← 128\n    let list<b8> bytes ← positive ↦ list<b8> via Be\n    let u8 first ← bytes[0] ↦ u8\n    let u8 second ← bytes[1] ↦ u8\n    let inf decoded ← bytes ↦ inf via Be\n    let inf negative ← -129\n    let list<b8> negative_bytes ← negative ↦ list<b8> via Be\n    let inf decoded_negative ← negative_bytes ↦ inf via Be\n    let list<b8> little_bytes ← negative ↦ list<b8> via Le\n    let u8 little_low ← little_bytes[0] ↦ u8\n    let u8 little_high ← little_bytes[1] ↦ u8\n    let inf decoded_little ← little_bytes ↦ inf via Le\n    let value boxed ← positive ↦ value\n    let inf from_box ← boxed ↦ inf\n    let value small_box ← 7 ↦ value\n    let inf from_small_box ← small_box ↦ inf\n    let value float_box ← 1.5 ↦ value\n    let inf fallback ← float_box ↦ inf ⊥ 9\n    print bytes.length(), first, second, decoded, negative_bytes.length(), decoded_negative, little_low, little_high, decoded_little, from_box, from_small_box, fallback\n    print boxed\n}";
    let code = emitted(source);
    assert!(code.contains("faber_magnus_to_bytes("), "{code}");
    assert!(code.contains("faber_magnus_from_bytes("), "{code}");
    assert!(code.contains("faber_valor_magnus(faber_a"), "{code}");
    assert!(code.contains("faber_valor_inf(faber_a"), "{code}");
    assert_eq!(
        run_c(source),
        "2 0 128 128 2 -129 127 255 -129 128 7 9\n128\n"
    );
}

#[test]
fn inf_to_text_returns_a_counted_text_value() {
    let source = "main {\n    let inf number ← 18446744073709551616\n    let string text ← number ↦ string\n    print text.length(), text\n}";
    assert_eq!(run_c(source), "20 18446744073709551616\n");
}

#[test]
fn inf_text_conversion_recovery_remains_lazy_and_class_correct() {
    let source = "main {\n    let inf parsed ← \"not-a-number\" ↦ inf ⊥ 18446744073709551616\n    print parsed\n}";
    assert_eq!(run_c(source), "18446744073709551616\n");
}

#[test]
fn a_bounded_list_conversion_with_recovery_takes_the_fallback() {
    let code = emitted(
        "main {\n    let list<int> d ← [1, 2, 3]\n    print d ↦ list<int, size 2> ⊥ [7, 8]\n}",
    );
    assert!(
        code.contains("faber_list_i64_bounded(faber_a, l_d, 2,"),
        "{code}"
    );
    assert!(code.contains("faber_list_i64_of"), "{code}");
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
        .find("f_combine(faber_a, faber_t2, faber_t3);")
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
fn a_char_to_integer_parses_a_digit_instead_of_reading_its_code_point() {
    let code = emitted(
        "fn parse(char value) → int {\n    return value ↦ int ⊥ (-1)\n}\nmain {\n    print parse('7')\n    print parse('x')\n}",
    );
    assert!(code.contains(" < UINT32_C(48)"), "{code}");
    assert!(code.contains(" > UINT32_C(57)"), "{code}");
    assert!(code.contains("? ((int64_t)"), "{code}");
}

#[test]
fn a_char_digit_failure_uses_the_character_conversion_reason() {
    let code = emitted(
        "fn parse(char value) → int ⇥ string {\n    return value ↦ int\n}\nmain {\n    do {\n        print parse('x')\n    } catch err {\n        print err\n    }\n}",
    );
    assert!(
        code.contains("faber_conv_reason(FABER_CONV_CHAR_INT,"),
        "{code}"
    );
}

#[test]
fn a_char_code_hint_keeps_the_unicode_scalar_value() {
    let code = emitted(
        "fn code(char glyph) → u32 {\n    return glyph ↦ u32 via Code\n}\nmain {\n    print code('A')\n}",
    );
    assert!(code.contains("p_glyph"), "{code}");
    assert!(code.contains("return p_glyph;"), "{code}");
    assert!(!code.contains("faber_try_int(p_glyph"), "{code}");
}

#[test]
fn a_radix_hint_reads_digits_of_that_radix() {
    let code = emitted("main {\n    print \"ff\" ↦ i32 via Hex\n}");
    assert!(code.contains("faber_try_text_int(\"ff\", 16,"), "{code}");
}

#[test]
fn text_and_float_to_bool_and_bool_to_float() {
    let code = emitted(
        "main {\n    let float f ← 2.5\n    print \"true\" ↦ bool\n    print f ↦ bool\n    print true ↦ float\n}",
    );
    // `text ↦ bool` parses the locale's `true` / `false` words only, and any
    // other text fails with the runner's text; `fractus ↦ bool` is non-zero.
    assert!(code.contains("strcmp("), "{code}");
    assert!(code.contains("FABER_CONV_TEXT_BOOL"), "{code}");
    assert!(code.contains("((l_f) != 0.0)"), "{code}");
    assert!(code.contains("? 1.0 : 0.0)"), "{code}");
}

#[test]
fn a_bounded_text_conversion_checks_its_capacity() {
    let code = emitted(
        "main {\n    let string raw ← \"ab\"\n    let string<size 8> t ← raw ↦ string<size 8>\n    print t\n}",
    );
    assert!(code.contains("faber_bounded_text(l_raw, 8)"), "{code}");
}

#[test]
fn bounded_text_overflow_takes_the_authored_recovery() {
    let source = r#"main {
    let string raw ← "abcdef"
    let string<size 4> a ← raw ↦ string<size 4> ⊥ ("fall" ↦ string<size 4>)
    print a ↦ string
}"#;
    let code = program("bounded-textus.fab", &inline(source));
    assert!(code.contains("faber_text_length(faber_v"), "{code}");
    assert!(code.contains("? faber_v"), "{code}");
    assert_eq!(run_c_code(&code), "fall\n");
}

#[test]
fn a_bounded_ascii_resize_checks_the_new_capacity() {
    let code = emitted(
        "main {\n    let ascii<size 8> b ← 'abcd'\n    let ascii<size 4> shrunk ← b ↦ ascii<size 4>\n    print shrunk\n}",
    );
    assert!(code.contains("faber_text_length("), "{code}");
    assert!(
        code.contains("ascii to bounded ascii conversion failed"),
        "{code}"
    );
}

#[test]
fn an_ascii_pack_is_the_fixed_width_radix() {
    let code = emitted(
        "main {\n    let ascii<size 8> padded ← 37 ↦ ascii<size 8> via Hex\n    print padded\n}",
    );
    assert!(code.contains("faber_try_ascii_pack(faber_a,"), "{code}");
    assert!(code.contains(", 16, 8,"), "{code}");
}

/// `↦ d64` is the store (decimal-widths D11.7): inside a failure frame the
/// out-of-range store leaves through the function's channel, never a
/// silently unstored carrier (the runner's ruling for the pinned
/// short-circuit exemplum).
#[test]
fn a_decimal_store_in_a_failable_function_takes_the_channel() {
    let code = emitted(
        "fn checked(d64 top) → bool ⇥ string {\n    return ((top + 1.0) ↦ d64) ≻ top\n}\nmain {\n    print \"ready\"\n}",
    );
    assert!(
        code.contains("faber_dec_try_store(faber_dec_add("),
        "the store range-checks the exact sum:\n{code}"
    );
    assert!(
        code.contains(
            "*faber_e = (faber_chan){true, (const void *)(\"textus to numerus conversion out of range\")}; goto faber_fail;"
        ),
        "{code}"
    );
}

/// Inside a `cape` frame the failure forwards to the frame's own channel,
/// so the handler runs. (The frame carries a failable call so the catch
/// binding resolves; a bare conversion alone leaves it `ignotum`, which the
/// C target refuses by name.)
#[test]
fn a_decimal_store_in_a_handler_forwards_to_the_local_channel() {
    let code = emitted(
        "fn widen(int n) → d64 ⇥ string {\n    return n ↦ d64\n}\nmain {\n    do {\n        print widen(5)\n        let d64 top ← 92233720368.54775807\n        let bool seen ← ((top + 1.0) ↦ d64) ≻ top\n        print seen\n    }\n    catch err {\n        print \"caught\"\n    }\n}",
    );
    assert!(
        code.contains(
            "= (faber_chan){true, (const void *)(\"textus to numerus conversion out of range\")}; goto faber_c"
        ),
        "{code}"
    );
    assert!(code.contains("_handler:;"), "{code}");
}

/// Without a channel the store traps with the runner's text.
#[test]
fn a_decimal_store_without_a_frame_traps() {
    let code = emitted(
        "main {\n    let d64 top ← 92233720368.54775807\n    let bool seen ← ((top + 1.0) ↦ d64) ≻ top\n    print seen\n}",
    );
    assert!(
        code.contains("faber_trap_class(\"textus to numerus conversion out of range\", 65)"),
        "{code}"
    );
}

/// A `⊥` arm recovers the failed store inline.
#[test]
fn a_decimal_store_recovery_takes_the_failed_store() {
    let code = emitted(
        "main {\n    let d64 top ← 92233720368.54775807\n    let d64 x ← (top + 1.0) ↦ d64 ⊥ (-1.0)\n    print x\n}",
    );
    assert!(
        code.contains("faber_dec_try_store(faber_dec_add("),
        "{code}"
    );
    assert!(code.contains(" ? faber_dec_of(faber_v"), "{code}");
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
fn a_failable_integer_narrowing_uses_the_error_channel() {
    let code = emitted(
        "fn narrow(int n) → u8 ⇥ string {\n    return n ↦ u8\n}\nmain {\n    do {\n        let u8 value ← narrow(300)\n        print value\n    }\n    catch err {\n        print \"caught\"\n    }\n}",
    );
    assert!(
        code.contains(
            "*faber_e = (faber_chan){true, (const void *)(faber_conv_reason(FABER_CONV_INT_INT,"
        ),
        "the conversion failure leaves through the function's declared error channel:\n{code}"
    );
    assert!(
        code.contains("faber_conv_reason(FABER_CONV_INT_INT,"),
        "the local catch also receives the conversion payload:\n{code}"
    );
}

#[test]
fn a_float_to_decimal_recovery_checks_the_decimal_store() {
    let code =
        emitted("main {\n    let d64 recovered ← 1e19 ↦ d64 ⊥ (-1.0)\n    print recovered\n}");
    assert!(
        code.contains("faber_dec_try_store(faber_dec_parse("),
        "the parsed value must be range-checked before selection:\n{code}"
    );
    assert!(code.contains("? faber_dec_of(faber_v"), "{code}");
}

/// An integer `↦ d64` stores too: the scaled carrier is range-checked,
/// never a silent scale-0 value (the runner's widen row, pinned end to end
/// by the decimal channel exemplum).
#[test]
fn an_integer_wide_store_is_range_checked() {
    let code = emitted("main {\n    let d64 x ← 92233720369 ↦ d64 ⊥ (-1.0)\n    print x\n}");
    assert!(
        code.contains("faber_dec_try_store(faber_dec_int((faber_i128)INT64_C(92233720369))"),
        "{code}"
    );
}
