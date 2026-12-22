use crate::textus::{char_window, unicode_scalar_value};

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
