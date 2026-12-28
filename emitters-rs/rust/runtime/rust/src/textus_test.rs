use crate::textus::{char_window, single_scalar, unicode_scalar_value};
use crate::{Ascii, AsciiN, TextusN};

#[test]
fn single_scalar_supports_char_bounded_and_unbounded_carriers() {
    assert_eq!(single_scalar(&'A'), Some('A'));
    let ch_ref = &'Ω';
    assert_eq!(single_scalar(&ch_ref), Some('Ω'));

    let text1 = TextusN::<1>::new("🔥").expect("single scalar fits in TextusN<1>");
    assert_eq!(single_scalar(&text1), Some('🔥'));
    let text1_ref = &text1;
    assert_eq!(single_scalar(&text1_ref), Some('🔥'));
    assert_eq!(single_scalar(&TextusN::<1>::empty()), None);

    let ascii = Ascii::new("z");
    assert_eq!(single_scalar(&ascii), Some('z'));
    assert_eq!(single_scalar(&Ascii::new("")), None);

    let ascii1 = AsciiN::<1>::new("9").expect("single ascii byte fits in AsciiN<1>");
    assert_eq!(single_scalar(&ascii1), Some('9'));
    assert_eq!(single_scalar(&AsciiN::<1>::empty()), None);

    assert_eq!(single_scalar("hello"), Some('h'));
    assert_eq!(single_scalar(&String::from("λx")), Some('λ'));
    assert_eq!(single_scalar(""), None);
}

#[test]
fn unicode_scalar_value_reads_ascii_scalar() {
    assert_eq!(unicode_scalar_value("a"), 'a' as u32);
}

#[test]
fn unicode_scalar_value_reads_non_ascii_scalar() {
    assert_eq!(unicode_scalar_value("Ω"), 'Ω' as u32);
}

#[test]
fn unicode_scalar_value_of_multi_byte_char() {
    assert_eq!(unicode_scalar_value("🔥"), '🔥' as u32);
}

#[test]
fn text_index_window_counts_characters() {
    assert_eq!(char_window("héllo", 1, 3, 1), "él");
    assert_eq!(char_window("héllo", 0, 5, 2), "hlo");
    assert_eq!(char_window("a🔥éz", 1, 4, 2), "🔥z");
    assert_eq!(char_window("a🔥éz", 4, 4, 1), "");
    assert_eq!(char_window("", 0, 0, 1), "");
}

#[test]
fn text_index_window_empty_at_the_end_is_empty() {
    assert_eq!(char_window("abc", 3, 3, 1), "");
}

#[test]
#[should_panic(expected = "text range 2‥99 outside 0‥5")]
fn text_index_window_past_the_end_dies() {
    let _ = char_window("héllo", 2, 99, 1);
}

#[test]
#[should_panic(expected = "text range 4‥2 outside 0‥6")]
fn text_index_window_reversed_dies() {
    let _ = char_window("abcdef", 4, 2, 1);
}

#[test]
fn range_step_takes_a_positive_step() {
    assert_eq!(crate::textus::range_step(1), 1);
    assert_eq!(crate::textus::range_step(3), 3);
}

#[test]
#[should_panic(expected = "interval step must be positive")]
fn range_step_zero_dies() {
    let _ = crate::textus::range_step(0);
}

#[test]
#[should_panic(expected = "interval step must be positive")]
fn range_step_negative_dies() {
    let _ = crate::textus::range_step(-1);
}

#[test]
#[should_panic(expected = "text range 0‥18446744073709551616 outside 0‥5")]
fn text_index_window_reports_the_exact_successor_of_an_inclusive_u64_maximum() {
    let _ = char_window("héllo", 0, 1_u128 << 64, 1);
}
