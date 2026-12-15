//! The archive's exact tensor store: packed operands in logical order, the destination check
//! once at the store, fresh backing only on success.

use super::{
    __faber_clif_v1_packed_tensor_from_flat, __faber_clif_v1_packed_tensor_index,
    __faber_clif_v1_tensor_get, __faber_clif_v1_tensor_lift, __faber_clif_v1_tensor_store,
    LIFT_ADD, TAG_INT, TAG_TENSOR,
};
use crate::{list_new_from, test_arena_ptr};

const U8: i64 = 4;
const S4: i64 = 18 + 2 * 4 + 1;

fn packed(
    arena: *const crate::Arena,
    extents: &[i64],
    cells: &[(i32, i64)],
    width: i64,
    signed: i32,
) -> i64 {
    let flat = list_new_from(arena, cells);
    let shape = list_new_from(
        arena,
        &extents
            .iter()
            .map(|&extent| (TAG_INT, extent))
            .collect::<Vec<_>>(),
    );
    // SAFETY: live arena; both lists are live handles for the call.
    unsafe { __faber_clif_v1_packed_tensor_from_flat(arena, flat, shape, width, signed) }
}

/// A packed operand stores exactly into a native and into a packed destination, keeps its own
/// backing and width, and a second store of the source is unaffected (fresh backing).
#[test]
fn packed_operand_stores_exactly_into_fresh_backing() {
    let arena = test_arena_ptr();
    // u8 source: 0, 31, 255.
    let source = packed(
        arena,
        &[3],
        &[(TAG_INT, 0), (TAG_INT, 31), (TAG_INT, 255)],
        8,
        0,
    );
    let suffix = b" at main.fab:3 (integer overflow)";
    // SAFETY: live arena; the source is registered and the suffix is a static slice.
    let stored = unsafe {
        __faber_clif_v1_tensor_store(arena, source, U8, suffix.as_ptr(), suffix.len() as i64)
    };
    assert_ne!(stored, 0);
    // SAFETY: live arena; linear reads of live handles.
    unsafe {
        let index = |index: i64| list_new_from(arena, &[(TAG_INT, index)]);
        assert_eq!(__faber_clif_v1_tensor_get(arena, stored, index(0)), 0);
        assert_eq!(__faber_clif_v1_tensor_get(arena, stored, index(1)), 31);
        assert_eq!(__faber_clif_v1_tensor_get(arena, stored, index(2)), 255);
        // The source keeps its own backing and width.
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, source, 2), 255);
    }

    // A signed 5-bit source storing into a signed 4-bit destination stays packed.
    let signed = packed(arena, &[2], &[(TAG_INT, -8), (TAG_INT, 7)], 5, 1);
    // SAFETY: live arena; the source is registered and the suffix is a static slice.
    let narrowed = unsafe {
        __faber_clif_v1_tensor_store(arena, signed, S4, suffix.as_ptr(), suffix.len() as i64)
    };
    assert_ne!(narrowed, 0);
    // SAFETY: live arena; linear reads of live handles.
    unsafe {
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, narrowed, 0), -8);
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, narrowed, 1), 7);
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, signed, 0), -8);
    }

    // Zero extents: an empty packed tensor stores to an empty destination.
    let empty = packed(arena, &[0], &[], 6, 0);
    // SAFETY: live arena; the source is registered and the suffix is a static slice.
    let stored_empty = unsafe {
        __faber_clif_v1_tensor_store(arena, empty, U8, suffix.as_ptr(), suffix.len() as i64)
    };
    assert_ne!(stored_empty, 0);
}

/// An out-of-range cell ends the run at the store with the value, the store-site suffix and the
/// unsigned-slot note, in a child process (the trap exits).
#[test]
fn packed_operand_store_out_of_range_traps_at_the_store() {
    const CHILD: &str = "FABER_TEST_TENSOR_STORE_TRAP";
    if let Ok(case) = std::env::var(CHILD) {
        let arena = test_arena_ptr();
        let suffix = b" at main.fab:3 (integer overflow)";
        let (code, cells, width, signed) = match case.as_str() {
            "unsigned-overflow" => (U8, vec![(TAG_INT, 0), (TAG_INT, 256)], 9, 0),
            "signed-overflow" => (S4, vec![(TAG_INT, -8), (TAG_INT, 8)], 5, 1),
            "negative-unsigned" => (U8, vec![(TAG_INT, -1)], 4, 1),
            _ => panic!("unknown case {case}"),
        };
        let source = packed(arena, &[cells.len() as i64], &cells, width, signed);
        // SAFETY: live arena; the source is registered and the suffix is a static slice.
        unsafe {
            __faber_clif_v1_tensor_store(arena, source, code, suffix.as_ptr(), suffix.len() as i64)
        };
        panic!("store of {case} returned");
    }
    for (case, expected) in [
        (
            "unsigned-overflow",
            "error: 256 at main.fab:3 (integer overflow)\n",
        ),
        (
            "signed-overflow",
            "error: 8 at main.fab:3 (integer overflow)\n",
        ),
        (
            "negative-unsigned",
            "error: -1 at main.fab:3 (a negative value cannot be stored in an unsigned slot) (integer overflow)\n",
        ),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::store_test::packed_operand_store_out_of_range_traps_at_the_store",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "store trap {case}");
        assert_eq!(String::from_utf8_lossy(&output.stderr), expected, "{case}");
    }
}

#[test]
fn dense_negative_i32_store_reads_back_negative() {
    let arena = test_arena_ptr();
    let suffix = b" at main.fab:1 (integer overflow)";
    let base = packed(
        arena,
        &[3],
        &[(TAG_INT, -1), (TAG_INT, -5), (TAG_INT, 4)],
        4,
        1,
    );
    let i32_tensor =
        unsafe { __faber_clif_v1_tensor_lift(arena, LIFT_ADD, TAG_TENSOR, base, TAG_INT, 0, 10) };
    let stored = unsafe {
        __faber_clif_v1_tensor_store(arena, i32_tensor, 10, suffix.as_ptr(), suffix.len() as i64)
    };
    let mut out = [0i64; 3];
    for (i, slot) in out.iter_mut().enumerate() {
        let idx = list_new_from(arena, &[(TAG_INT, i as i64)]);
        *slot = unsafe { __faber_clif_v1_tensor_get(arena, stored, idx) };
    }
    assert_eq!(out, [-1, -5, 4]);
}

#[test]
fn packed_operand_lift_to_store_succeeds() {
    let arena = test_arena_ptr();
    let suffix = b" at main.fab:1 (integer overflow)";
    let left = packed(arena, &[2], &[(TAG_INT, 3), (TAG_INT, -4)], 4, 1);
    let lifted =
        unsafe { __faber_clif_v1_tensor_lift(arena, LIFT_ADD, TAG_TENSOR, left, TAG_INT, 2, 1) };
    let stored = unsafe {
        __faber_clif_v1_tensor_store(arena, lifted, S4, suffix.as_ptr(), suffix.len() as i64)
    };
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, stored, 0) },
        5
    );
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, stored, 1) },
        -2
    );
}
