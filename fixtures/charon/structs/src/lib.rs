//! Concrete struct, nested aggregate, field projection, and negative-control
//! fixture for Charon LLBC struct lowering (Issue #659).

use core::cell::Cell;

/// Named struct with a field (`from`) that is a reserved keyword in Faber.
pub struct Point {
    pub x: i32,
    pub y: i32,
    pub from: i32,
}

/// Tuple struct representing a 2D extent.
pub struct Size(pub u32, pub u32);

/// Nested struct combining a named struct and a tuple struct.
pub struct Rect {
    pub origin: Point,
    pub size: Size,
}

/// Unit struct carrying no fields.
pub struct Marker;

/// Constructs a nested `Rect` from scalar parameters.
pub fn make_rect(x: i32, y: i32, from: i32, w: u32, h: u32) -> Rect {
    let origin = Point { x, y, from };
    let size = Size(w, h);
    Rect { origin, size }
}

/// Reads nested named and tuple-struct fields and returns a scalar summary.
pub fn rect_summary(r: Rect) -> i32 {
    let ox = r.origin.x;
    let oy = r.origin.y;
    let ofrom = r.origin.from;
    let w = r.size.0 as i32;
    let h = r.size.1 as i32;
    ox + oy + ofrom + w + h
}

/// Performs in-place nested field updates and returns the updated struct.
pub fn translate_and_resize(mut r: Rect, dx: i32, new_h: u32) -> Rect {
    r.origin.x = r.origin.x + dx;
    r.size.1 = new_h;
    r
}

/// Swaps two fields inside a named struct while preserving the reserved-keyword field.
pub fn swap_point_xy(mut p: Point) -> Point {
    let tmp = p.x;
    p.x = p.y;
    p.y = tmp;
    p
}

/// Round-trips a unit struct value.
pub fn id_marker(_m: Marker) -> Marker {
    Marker
}

/// Negative control: Rust `union` type (must fail closed).
pub union RawBits {
    pub i: i32,
    pub f: u32,
}

/// Negative control: struct containing a raw pointer field (must fail closed).
pub struct WithRawPtr {
    pub ptr: *const u32,
}

/// Negative control: struct containing interior mutability (must fail closed).
pub struct WithCell {
    pub cell: Cell<u32>,
}

/// Negative control: DST struct with an unsized slice tail (must fail closed).
pub struct UnsizedTail {
    pub tag: u32,
    pub tail: [u8],
}

pub fn neg_union(u: RawBits) -> RawBits {
    u
}

pub fn neg_raw_ptr(p: WithRawPtr) -> WithRawPtr {
    p
}

pub fn neg_cell(c: WithCell) -> WithCell {
    c
}

pub fn neg_unsized(s: &UnsizedTail) -> u32 {
    s.tag
}
