//! Integer reply conversion through the native conversation ABI.

use super::*;

#[test]
fn channel_integer_converts_replies_and_keeps_faults_distinct() {
    let arena = crate::test_arena_ptr();
    let route = b"runtime:echo";
    let handle = unsafe { __faber_clif_v1_sermo_open(arena, route.as_ptr(), route.len() as i64) };
    let cases = [
        (
            crate::TAG_FLOAT,
            128.5_f64.to_bits() as i64,
            -128,
            127,
            42,
            7,
        ),
        (
            crate::TAG_FLOAT,
            128.0_f64.to_bits() as i64,
            -128,
            127,
            42,
            7,
        ),
        (
            crate::TAG_FLOAT,
            (-128.5_f64).to_bits() as i64,
            -128,
            127,
            -128,
            0,
        ),
        (
            crate::TAG_FLOAT,
            f64::NAN.to_bits() as i64,
            -128,
            127,
            42,
            7,
        ),
        (crate::TAG_INT, 128, -128, 127, 42, 6),
        (crate::TAG_INT, 300, i64::MIN, i64::MAX, 300, 0),
        (crate::TAG_INT, -1, 0, 255, 42, 6),
    ];
    for (tag, bits, low, high, expected, status) in cases {
        __faber_clif_v1_sermo_set_handler_reply(arena, handle, tag, bits);
        assert_eq!(
            __faber_clif_v1_sermo_materialize_integer(arena, handle, 42, low, high),
            expected
        );
        assert_eq!(__faber_clif_v1_sermo_integer_status(arena, handle), status);
        assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
    }
    for (text, expected, status) in [
        ("255", 255, 0),
        ("256", 42, 2),
        ("12\n", 42, 1),
        ("+", 42, 1),
        ("999999999999999999999999", 42, 2),
    ] {
        let text = crate::text_new(arena, text.as_bytes());
        __faber_clif_v1_sermo_set_handler_reply(arena, handle, crate::TAG_TEXT, text as i64);
        assert_eq!(
            __faber_clif_v1_sermo_materialize_integer(arena, handle, 42, 0, 255),
            expected
        );
        assert_eq!(__faber_clif_v1_sermo_integer_status(arena, handle), status);
        assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
    }
    __faber_clif_v1_sermo_set_handler_reply(arena, handle, crate::TAG_BOOL, 1);
    assert_eq!(
        __faber_clif_v1_sermo_materialize_integer(arena, handle, 42, 0, 255),
        42
    );
    assert_eq!(__faber_clif_v1_sermo_integer_status(arena, handle), 0);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 1);
}
