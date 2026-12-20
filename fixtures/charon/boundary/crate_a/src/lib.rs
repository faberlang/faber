#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Direction {
    North,
    South,
    East,
    West,
}

pub fn scale_add(a: i32, b: i32, factor: i32) -> i32 {
    a.wrapping_add(b.wrapping_mul(factor))
}

pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

pub fn unmapped_secret(x: i32) -> i32 {
    x.wrapping_mul(7).wrapping_add(3)
}

pub fn mismatch_target(x: i32, y: i32) -> i32 {
    x.wrapping_sub(y)
}
