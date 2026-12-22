use crate::lista_window::window;

#[test]
fn list_window_copies_the_window() {
    assert_eq!(window(&[10, 20, 30], 0, 2, 1), vec![10, 20]);
    assert_eq!(window(&[10, 20, 30], 1, 3, 1), vec![20, 30]);
}

#[test]
fn list_window_keeps_every_step_th_element() {
    assert_eq!(window(&[10, 20, 30, 40], 0, 4, 2), vec![10, 30]);
}

#[test]
fn list_window_empty_at_the_end_is_empty() {
    assert_eq!(window(&[10, 20, 30], 3, 3, 1), Vec::<i32>::new());
}

#[test]
#[should_panic(expected = "list range 0‥9 outside 0‥3")]
fn list_window_past_the_end_dies() {
    let _ = window(&[10, 20, 30], 0, 9, 1);
}

#[test]
#[should_panic(expected = "list range 4‥2 outside 0‥6")]
fn list_window_reversed_dies() {
    let _ = window(&[10, 20, 30, 40, 50, 60], 4, 2, 1);
}

#[test]
#[should_panic(expected = "list range 0‥18446744073709551616 outside 0‥3")]
fn list_window_reports_the_exact_successor_of_an_inclusive_u64_maximum() {
    // The inclusive end `u64::MAX` was advanced by one at the call site; the
    // widened bound prints that successor instead of a saturated `usize::MAX`.
    let _ = window(&[10, 20, 30], 0, 1_u128 << 64, 1);
}

#[test]
#[should_panic(expected = "list range 18446744073709551616‥18446744073709551617 outside 0‥3")]
fn list_window_keeps_a_widened_start_in_the_trap_text() {
    let _ = window(&[10, 20, 30], 1_u128 << 64, (1_u128 << 64) + 1, 1);
}
