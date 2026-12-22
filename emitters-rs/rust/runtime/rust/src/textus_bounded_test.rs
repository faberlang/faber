use super::{TextusN, TextusNOverflow};
use crate::AsciiN;

fn assert_clone<T: Clone>() {}

/// Layout probe: `textus<N>` is `N` inline `char` slots, `N` inline 4-byte
/// UTF-8 mirror slots and the two lengths — all inline, with no heap
/// `String`, sidecar pointer or max-length sticker.
struct InlineMirror<const N: usize> {
    _scalars: [char; N],
    _len: usize,
    _bytes: [[u8; 4]; N],
    _byte_len: usize,
}

#[test]
fn storage_is_all_inline_scalars_plus_utf8_mirror() {
    assert_eq!(
        std::mem::size_of::<TextusN<4>>(),
        std::mem::size_of::<InlineMirror<4>>()
    );
    assert_eq!(
        std::mem::size_of::<TextusN<32>>(),
        std::mem::size_of::<InlineMirror<32>>()
    );
    assert_eq!(
        std::mem::size_of::<TextusN<32>>(),
        32 * 4 + 32 * 4 + 2 * std::mem::size_of::<usize>()
    );
}

/// The mirror decodes back to exactly the scalar prefix and equals the
/// bytes of the widened text.
fn assert_mirror_matches_scalars<const N: usize>(t: &TextusN<N>) {
    let view = t.as_bytes();
    let decoded = std::str::from_utf8(view).expect("mirror is UTF-8");
    assert_eq!(decoded.chars().collect::<Vec<char>>(), t.as_scalars());
    assert_eq!(view, t.to_textus().as_bytes());
}

#[test]
fn two_scalars_in_textus4_have_longitudo_2() {
    let t = TextusN::<4>::new("πΩ").expect("2 scalars fit textus<4>");
    assert_eq!(t.len(), 2);
    assert_eq!(t.longitudo(), 2);
    assert_eq!(t.as_scalars(), &['π', 'Ω']);
    assert!(!t.vacua());
    assert_eq!(t.to_textus(), "πΩ");
}

#[test]
fn index_is_direct_scalar_slot_not_utf8_walk() {
    let t = TextusN::<4>::new("a🔥b").expect("3 scalars fit textus<4>");
    assert_eq!(t.longitudo(), 3);
    assert_eq!(t.as_scalars()[0], 'a');
    assert_eq!(t.as_scalars()[1], '🔥');
    assert_eq!(t.as_scalars()[2], 'b');
    assert_eq!(t.get(0).and_then(|c| c.to_byte()), Some(b'a'));
    assert_eq!(t.get(2).and_then(|c| c.to_byte()), Some(b'b'));
    assert_eq!(t.get(3), None);
}

#[test]
fn append_past_n_fails_closed() {
    let mut t = TextusN::<2>::new("ab").expect("length 2 fits");
    let err = t
        .appende('c')
        .expect_err("3rd scalar must fail against declared N=2");
    assert_eq!(
        err,
        TextusNOverflow {
            capacity: 2,
            attempted: 3,
        }
    );
    assert_eq!(t.to_textus(), "ab");
    assert_eq!(t.len(), 2);
}

#[test]
fn byte_prefix_is_empty_for_empty_values() {
    assert_eq!(TextusN::<4>::empty().as_bytes(), b"");
    assert_eq!(TextusN::<0>::empty().as_bytes(), b"");
    assert_eq!(TextusN::<0>::new("").unwrap().as_bytes(), b"");
    assert_eq!(TextusN::<8>::new("").unwrap().as_bytes(), b"");
}

#[test]
fn byte_prefix_is_the_utf8_of_ascii_and_multibyte_values() {
    let ascii = TextusN::<8>::new("hello").unwrap();
    assert_eq!(ascii.as_bytes(), b"hello");
    assert_eq!(ascii.byte_len, 5);
    let two_byte = TextusN::<4>::new("πΩ").unwrap();
    assert_eq!(two_byte.as_bytes(), &[0xCF, 0x80, 0xCE, 0xA9]);
    let three_byte = TextusN::<4>::new("漢字").unwrap();
    assert_eq!(three_byte.as_bytes(), "漢字".as_bytes());
    assert_eq!(three_byte.byte_len, 6);
    let mixed = TextusN::<4>::new("a🔥b").unwrap();
    assert_eq!(mixed.as_bytes(), &[0x61, 0xF0, 0x9F, 0x94, 0xA5, 0x62]);
    let nul = TextusN::<4>::new("\0a").unwrap();
    assert_eq!(nul.as_bytes(), &[0x00, 0x61]);
    for value in ["", "a", "é", "漢", "🔥", "aé漢🔥\0z"] {
        let t = TextusN::<8>::new(value).unwrap();
        assert_eq!(t.as_bytes(), value.as_bytes());
        assert_eq!(t.byte_len, value.len());
        assert_mirror_matches_scalars(&t);
    }
}

#[test]
fn byte_mirror_is_packed_across_slot_boundaries() {
    // `a` takes byte 0; the 4-byte scalar starts at byte 1 and straddles
    // slots 0 and 1; `b` lands at byte 5 — one packed prefix, never one
    // padded encoding per scalar.
    let t = TextusN::<4>::new("a🔥b").unwrap();
    assert_eq!(t.byte_len, 6);
    assert_eq!(
        t.bytes,
        [
            [0x61, 0xF0, 0x9F, 0x94],
            [0xA5, 0x62, 0x00, 0x00],
            [0x00; 4],
            [0x00; 4],
        ]
    );
    assert_eq!(t.as_bytes(), "a🔥b".as_bytes());
}

#[test]
fn spare_mirror_bytes_stay_zero() {
    let t = TextusN::<8>::new("ab").unwrap();
    assert_eq!(t.bytes[0], [0x61, 0x62, 0x00, 0x00]);
    assert!(t.bytes[1..].iter().all(|slot| *slot == [0x00; 4]));
    let mut empty = TextusN::<8>::empty();
    empty.appende('x').unwrap();
    assert_eq!(empty.bytes[0], [0x78, 0x00, 0x00, 0x00]);
    assert!(empty.bytes[1..].iter().all(|slot| *slot == [0x00; 4]));
}

#[test]
fn byte_prefix_fills_the_whole_4n_byte_budget() {
    let t = TextusN::<2>::new("🔥🔥").unwrap();
    assert_eq!(t.len(), 2);
    assert_eq!(t.byte_len, 8);
    assert_eq!(t.as_bytes(), "🔥🔥".as_bytes());
    assert_eq!(t.as_bytes().len(), 4 * 2);
    assert_mirror_matches_scalars(&t);
}

#[test]
fn appends_extend_the_byte_prefix() {
    let mut t = TextusN::<8>::empty();
    assert_eq!(t.as_bytes(), b"");
    t.appende('a').unwrap();
    assert_eq!(t.as_bytes(), b"a");
    t.appende('é').unwrap();
    assert_eq!(t.as_bytes(), b"a\xC3\xA9");
    t.appende('🔥').unwrap();
    assert_eq!(t.as_bytes(), b"a\xC3\xA9\xF0\x9F\x94\xA5");
    t.appende('z').unwrap();
    assert_eq!(t.as_bytes(), b"a\xC3\xA9\xF0\x9F\x94\xA5z");
    assert_eq!(t.byte_len, 8);
    assert_eq!(t.len(), 4);
    assert_eq!(t.as_scalars(), &['a', 'é', '🔥', 'z']);
    assert_eq!(t.get(3).and_then(|c| c.to_byte()), Some(b'z'));
    assert_mirror_matches_scalars(&t);
    // The append-built mirror equals the construction-built one byte for byte.
    let built = TextusN::<8>::new("aé🔥z").unwrap();
    assert_eq!(t, built);
    assert_eq!(t.bytes, built.bytes);
    assert_eq!(t.byte_len, built.byte_len);
    assert_eq!(t.as_bytes(), built.as_bytes());
}

#[test]
fn concatenation_mirrors_through_append() {
    let sum = TextusN::<8>::new("ab").unwrap() + TextusN::<8>::new("π").unwrap();
    assert_eq!(sum.as_bytes(), b"ab\xCF\x80");
    assert_eq!(sum.byte_len, 4);
    assert_eq!(sum.as_scalars(), &['a', 'b', 'π']);
    assert_mirror_matches_scalars(&sum);
}

#[test]
fn refused_append_preserves_scalar_and_byte_prefixes() {
    let mut t = TextusN::<2>::new("aé").unwrap();
    let scalars_before = t.scalars;
    let bytes_before = t.bytes;
    let err = t
        .appende('x')
        .expect_err("3rd scalar must fail against declared N=2");
    assert_eq!(
        err,
        TextusNOverflow {
            capacity: 2,
            attempted: 3,
        }
    );
    assert_eq!(t.len(), 2);
    assert_eq!(t.byte_len, 3);
    assert_eq!(t.as_scalars(), &['a', 'é']);
    assert_eq!(t.as_bytes(), b"a\xC3\xA9");
    assert_eq!(t.scalars, scalars_before);
    assert_eq!(t.bytes, bytes_before);
    assert_mirror_matches_scalars(&t);
    let mut full = TextusN::<1>::new("🔥").unwrap();
    assert!(full.appende('x').is_err());
    assert_eq!(full.byte_len, 4);
    assert_eq!(full.as_bytes(), "🔥".as_bytes());
}

#[test]
fn as_bytes_borrows_the_inline_mirror_without_copy_or_allocation() {
    let t = TextusN::<8>::new("a🔥b").unwrap();
    let view = t.as_bytes();
    assert_eq!(view, "a🔥b".as_bytes());
    assert_eq!(view.len(), t.byte_len);
    // All-inline layout: the value holds no pointer that could own a heap
    // buffer ...
    assert_eq!(
        std::mem::size_of::<TextusN<8>>(),
        std::mem::size_of::<InlineMirror<8>>()
    );
    // ... and the view's first byte is the value's own first mirror byte, so
    // the slice is a borrow of the inline storage, not a copied buffer.
    assert!(std::ptr::eq(view.as_ptr(), t.bytes.as_ptr().cast::<u8>()));
    let empty = TextusN::<8>::empty();
    assert_eq!(empty.as_bytes(), b"");
    let zero = TextusN::<0>::new("").unwrap();
    assert_eq!(zero.as_bytes(), b"");
}

#[test]
fn is_empty_matches_vacua() {
    let empty = TextusN::<4>::empty();
    assert_eq!(empty.is_empty(), empty.vacua());
    assert!(empty.is_empty());
    let filled = TextusN::<4>::new("πΩ").unwrap();
    assert_eq!(filled.is_empty(), filled.vacua());
    assert!(!filled.is_empty());
}

#[test]
fn n0_is_empty_only() {
    let t = TextusN::<0>::new("").expect("empty fits textus<0>");
    assert!(t.vacua());
    assert_eq!(t.len(), 0);
    assert_eq!(t.as_scalars(), &[] as &[char]);
    let err = TextusN::<0>::new("x").expect_err("any scalar overflows N=0");
    assert_eq!(
        err,
        TextusNOverflow {
            capacity: 0,
            attempted: 1,
        }
    );
    let mut empty = TextusN::<0>::empty();
    assert!(empty.appende('x').is_err());
    assert!(empty.vacua());
}

#[test]
fn empty_value() {
    let t = TextusN::<4>::empty();
    assert!(t.vacua());
    assert_eq!(t.longitudo(), 0);
    assert_eq!(t.get(0), None);
    assert_eq!(t.to_textus(), "");
}

#[test]
fn spare_slots_are_unreadable() {
    let t = TextusN::<8>::new("ab").unwrap();
    assert_eq!(t.len(), 2);
    assert_eq!(t.as_scalars(), &['a', 'b']);
    assert_eq!(t.scalars, ['a', 'b', '\0', '\0', '\0', '\0', '\0', '\0']);
    assert_eq!(t.get(0).map(|c| c.to_byte()), Some(Some(b'a')));
    assert_eq!(t.get(1).map(|c| c.to_byte()), Some(Some(b'b')));
    assert_eq!(t.get(2), None);
    assert_eq!(t.get(7), None);
    assert_eq!(format!("{t:?}"), r#"TextusN { n: 8, payload: "ab" }"#);
}

#[test]
fn equality_ignores_spare_slots() {
    let a = TextusN::<4>::new("xy").unwrap();
    let mut b = TextusN::<4>::empty();
    b.appende('x').unwrap();
    b.appende('y').unwrap();
    assert_eq!(a, b);
    assert_ne!(a, TextusN::<4>::new("x").unwrap());
}

#[test]
fn nul_in_prefix_is_a_scalar_not_a_terminator() {
    let t = TextusN::<4>::new("\0a").unwrap();
    assert_eq!(t.len(), 2);
    assert_eq!(t.as_scalars(), &['\0', 'a']);
    assert_eq!(t.get(0).and_then(|c| c.to_byte()), Some(0));
    assert_eq!(t.get(2), None);
}

#[test]
fn new_rejects_payload_longer_than_n_scalars() {
    let err = TextusN::<2>::new("🔥🔥🔥").expect_err("3 scalars vs N=2");
    assert_eq!(err.capacity, 2);
    assert_eq!(err.attempted, 3);
}

#[test]
fn conversions_to_from_bare_textus() {
    let bounded = TextusN::<8>::new("hello").unwrap();
    let unbounded: String = bounded.to_textus();
    assert_eq!(unbounded, "hello");
    let round = TextusN::<8>::try_from_textus(&unbounded).unwrap();
    assert_eq!(round, bounded);
    let too_long = "abcdefghijk".to_string();
    assert!(TextusN::<8>::try_from_textus(&too_long).is_err());
    let from_ref = String::from(&bounded);
    assert_eq!(from_ref, unbounded);
    let via_try = TextusN::<8>::try_from(&unbounded).unwrap();
    assert_eq!(via_try.to_textus(), "hello");
}

#[test]
fn get_returns_ascii1_for_ascii_scalar() {
    assert_clone::<TextusN<8>>();
    let t = TextusN::<4>::new("Hi").unwrap();
    let ch: AsciiN<1> = t.get(1).expect("index 1 in len 2");
    assert_eq!(ch.to_byte(), Some(b'i'));
    assert_eq!(ch.as_str(), "i");
}

#[test]
fn get_traps_on_non_ascii_scalar() {
    let t = TextusN::<4>::new("aπ").unwrap();
    let result = std::panic::catch_unwind(|| t.get(1));
    assert!(result.is_err());
    assert_eq!(t.get(0).and_then(|c| c.to_byte()), Some(b'a'));
}

#[test]
fn textus8_is_clone() {
    let a = TextusN::<8>::new("hi").unwrap();
    let b = a.clone();
    assert_eq!(a, b);
}
