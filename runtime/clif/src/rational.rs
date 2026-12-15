//! Immutable rational handles. Components are independent pooled inf handles.

use crate::{Arena, rational_core::Rational};
use radix_runtime_contract::trap::{Trap, TrapKind};

/// Construct a reduced rational from two live inf handles, without consuming them.
///
/// # Safety
/// Both components must be live inf handles belonging to this arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_rational_new(
    arena: *const Arena,
    numerator: *const u8,
    denominator: *const u8,
) -> *const u8 {
    let n = unsafe { crate::inf::magnus(numerator) }.clone();
    let d = unsafe { crate::inf::magnus(denominator) }.clone();
    let value = Rational::new(n, d).unwrap_or_else(|_| {
        crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
    });
    let arena = crate::arena::arena_ref(arena);
    let slot = match arena.rational_free.borrow_mut().pop() {
        Some(slot) => {
            // SAFETY: idle slots contain None and are owned by the arena.
            unsafe { slot.write(Some(value)) };
            slot
        }
        None => arena.put_drop(Some(value)),
    };
    arena.rational_refs.borrow_mut().insert(slot as usize, 1);
    slot.cast()
}

/// Retain a live rational handle.
///
/// # Safety
/// The handle must belong to this arena and remain live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_rational_retain(arena: *const Arena, handle: *const u8) {
    if let Some(count) = crate::arena::arena_ref(arena)
        .rational_refs
        .borrow_mut()
        .get_mut(&(handle as usize))
    {
        *count += 1;
    }
}

/// Release one reference to a rational handle.
///
/// # Safety
/// The handle must belong to this arena; no use may follow its last release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_rational_release(arena: *const Arena, handle: *const u8) {
    let arena = crate::arena::arena_ref(arena);
    let remaining = arena
        .rational_refs
        .borrow_mut()
        .get_mut(&(handle as usize))
        .map(|count| {
            *count -= 1;
            *count
        });
    if remaining == Some(0) {
        arena.rational_refs.borrow_mut().remove(&(handle as usize));
        let slot = handle.cast_mut().cast::<Option<Rational>>();
        // SAFETY: the last reference was released; leave None for the arena destructor.
        unsafe { *slot = None };
        arena.rational_free.borrow_mut().push(slot);
    }
}

/// Project the numerator as an independently owned pooled inf.
///
/// # Safety
/// The rational handle must be live and belong to this arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_rational_numerator(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    // SAFETY: the caller guarantees a live rational handle.
    let value = unsafe {
        (&*handle.cast::<Option<Rational>>())
            .as_ref()
            .unwrap_unchecked()
    };
    crate::inf::make_pooled(arena, value.numerator().clone())
}

/// Project the denominator as an independently owned pooled inf.
///
/// # Safety
/// The rational handle must be live and belong to this arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_rational_denominator(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    // SAFETY: the caller guarantees a live rational handle.
    let value = unsafe {
        (&*handle.cast::<Option<Rational>>())
            .as_ref()
            .unwrap_unchecked()
    };
    crate::inf::make_pooled(arena, value.denominator().clone())
}

#[cfg(test)]
#[path = "rational_test.rs"]
mod tests;
