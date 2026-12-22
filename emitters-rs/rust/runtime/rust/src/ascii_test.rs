use super::{Ascii, Repr};

fn assert_clone<T: Clone>() {}

// Test-only probe of the private representation; a child module reads the parent's
// private field, so the production impl carries no `#[cfg(test)]` method.
impl Ascii {
    fn is_inline(&self) -> bool {
        matches!(self.repr, Repr::Inline { .. })
    }
}

#[test]
fn new_single_char_roundtrips() {
    let a = Ascii::new("x");
    assert_eq!(&*a, "x");
    assert_eq!(a.to_textus(), "x");
    assert_eq!(a.as_ref(), "x");
}

#[test]
fn new_multi_char_still_works() {
    let a = Ascii::new("hi");
    assert_eq!(&*a, "hi");
    assert_eq!(a.len(), 2);
    assert_eq!(a.to_textus(), "hi");
}

#[test]
fn from_byte_yields_char_value_without_allocation() {
    let a = Ascii::from_byte(0x61);
    assert_eq!(a.to_byte(), Some(0x61));
    assert_eq!(&*a, "a");
    assert_eq!(a, Ascii::new("a"));
    assert!(
        a.is_inline(),
        "from_byte must stay on the zero-alloc inline path"
    );
}

#[test]
fn from_byte_accepts_top_of_ascii_range() {
    // 0x7f (DEL) is the highest byte the ASCII invariant admits; it must
    // construct and round-trip, and its payload must stay valid UTF-8.
    let a = Ascii::from_byte(0x7f);
    assert_eq!(a.to_byte(), Some(0x7f));
    assert_eq!(&*a, "\x7f");
    assert_eq!(a.to_textus(), "\x7f");
    assert!(a.is_inline());
}

#[test]
#[should_panic(expected = "ascii byte must be in 0x00..=0x7f")]
fn from_byte_rejects_0x80() {
    let _ = Ascii::from_byte(0x80);
}

#[test]
#[should_panic(expected = "ascii byte must be in 0x00..=0x7f")]
fn from_byte_rejects_0xff() {
    // CTO ASCII-1 repro: `Ascii::from_byte(0xff).to_textus()` used to
    // construct an invalid value that panicked inside `as_str`; it now
    // traps before construction and never reaches `to_textus`.
    let _ = Ascii::from_byte(0xff).to_textus();
}

#[test]
#[should_panic(expected = "ascii payload must be ASCII")]
fn new_rejects_non_ascii() {
    // π (U+03C0) is valid UTF-8 but not ASCII; `Ascii::new` must reject it
    // in debug AND release builds (the assert is unconditional).
    let _ = Ascii::new("π");
}

#[test]
fn to_byte_is_none_for_empty_and_multi_char() {
    assert_eq!(Ascii::new("").to_byte(), None);
    assert_eq!(Ascii::new("hi").to_byte(), None);
}

#[test]
fn try_from_textus_and_bytes() {
    assert_eq!(Ascii::try_from_textus("ok"), Some(Ascii::new("ok")));
    assert_eq!(Ascii::try_from_textus("π"), None);
    assert_eq!(Ascii::try_from_bytes(&[0x68, 0x69]), Some(Ascii::new("hi")));
    assert_eq!(Ascii::try_from_bytes(&[0xff]), None);
}

#[test]
fn display_roundtrips() {
    assert_eq!(Ascii::new("a").to_string(), "a");
    assert_eq!(format!("{}", Ascii::new("hi")), "hi");
    // Debug is the quoted text, as inside a composite (pr4).
    assert_eq!(format!("{:?}", Ascii::new("hi")), r#""hi""#);
    assert_eq!(format!("{:?}", vec![Ascii::new("q")]), r#"["q"]"#);
}

#[test]
fn is_clone_not_copy() {
    assert_clone::<Ascii>();
    let a = Ascii::new("clone");
    let b = a.clone();
    assert_eq!(a, b);
    assert_eq!(b, Ascii::new("clone"));
}

#[test]
fn clone_two_uses_in_one_function() {
    fn two_uses(a: Ascii) -> (Ascii, Ascii) {
        (a.clone(), a)
    }
    let (left, right) = two_uses(Ascii::new("multi"));
    assert_eq!(&*left, "multi");
    assert_eq!(&*right, "multi");
    assert_eq!(left, right);
}

#[test]
fn loop_carried_values_compile_after_copy_drops() {
    fn loop_carried(mut acc: Ascii, n: usize) -> Ascii {
        for _ in 0..n {
            let next = acc.clone();
            acc = next;
        }
        acc
    }
    let out = loop_carried(Ascii::new("carry"), 4);
    assert_eq!(&*out, "carry");
}

#[test]
fn sixty_five_byte_ascii_payload_constructs() {
    let big = "x".repeat(65);
    let a = Ascii::new(&big);
    let b = Ascii::try_from_textus(&big).expect("65-byte ASCII is a legal unbounded payload");
    let c =
        Ascii::try_from_bytes(big.as_bytes()).expect("65-byte ASCII is a legal unbounded payload");
    assert_eq!(&*a, big.as_str());
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert!(
        !a.is_inline(),
        "payloads past the SSO bucket own a heap buffer"
    );
}

#[test]
fn try_paths_still_reject_non_ascii_when_long() {
    let mut big = "x".repeat(65);
    big.push('π');
    assert_eq!(Ascii::try_from_textus(&big), None);
    assert_eq!(Ascii::try_from_bytes(big.as_bytes()), None);
}
