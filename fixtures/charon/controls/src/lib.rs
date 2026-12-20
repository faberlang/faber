//! Minimal Rust control fixture for Charon overflow, shift, index, mutation,
//! interior-mutability aliasing, and observable-drop refusal verification.

use core::cell::Cell;

/// Checked 32-bit unsigned addition governed by `-C overflow-checks=yes`.
pub fn checked_add_u32(a: u32, b: u32) -> u32 {
    a + b
}

/// Explicitly wrapping 32-bit unsigned addition.
pub fn wrapping_add_u32(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

/// Left shift whose count may meet or exceed the 32-bit operand width.
pub fn shift_left_u32(x: u32, s: u32) -> u32 {
    x << s
}

/// Fixed-size array indexing whose index may be out of bounds.
pub fn index_array(xs: [u32; 4], i: usize) -> u32 {
    xs[i]
}

/// Observable mutation through `&mut u32` performed before a checked overflow.
pub fn mutate_before_panic(slot: &mut u32) -> u32 {
    *slot = 99;
    *slot + u32::MAX
}

/// Two shared handles aliasing one interior-mutable fixed-size collection (`Cell`).
pub fn aliased_collection(first: &Cell<[u32; 2]>, second: &Cell<[u32; 2]>) -> u32 {
    first.set([10, 20]);
    let snap = second.get();
    snap[0]
}

/// Guard whose `Drop` implementation performs an observable mutation.
pub struct Guard<'a> {
    log: &'a mut u32,
}

impl<'a> Drop for Guard<'a> {
    fn drop(&mut self) {
        *self.log = self.log.wrapping_add(1);
    }
}

/// Returns a scalar after constructing a value with an observable `Drop`.
pub fn observable_drop(log: &mut u32) -> u32 {
    let _guard = Guard { log };
    7
}
