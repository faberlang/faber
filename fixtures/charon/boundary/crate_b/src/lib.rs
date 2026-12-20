use crate_a::{clamp_i32, mismatch_target, scale_add, unmapped_secret};

pub fn compute_score(base: i32, bonus: i32, factor: i32) -> i32 {
    let raw = scale_add(base, bonus, factor);
    clamp_i32(raw, 0, 100)
}

pub fn call_unmapped(x: i32) -> i32 {
    unmapped_secret(x)
}

pub fn call_mismatch(x: i32, y: i32) -> i32 {
    mismatch_target(x, y)
}
