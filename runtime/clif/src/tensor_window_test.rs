//! The slice-view window copy-into bounds its source by the window's own
//! capacity (`leading extent` rows × the row stride), not by the room left
//! in the base.

use super::*;
use crate::{list_new_from, test_arena_ptr};
use radix_runtime_contract::trap::{exit_status, trap_line};

/// Copying a row-sized source into a middle row writes exactly that row and
/// leaves every other row of the base untouched.
#[test]
fn window_copy_into_writes_exactly_the_window_rows() {
    let arena = test_arena_ptr();
    let base_shape = list_new_from(arena, &[(TAG_INT, 4), (TAG_INT, 2)]);
    let source_shape = list_new_from(arena, &[(TAG_INT, 2)]);
    // SAFETY: the test arena and both shape lists are live for these calls.
    let base = unsafe {
        let base = __faber_clif_v1_tensor_create(
            arena,
            TAG_FLOAT,
            0.0_f64.to_bits() as i64,
            base_shape,
            // `abi::device::DENSE_KIND_F64`.
            1,
        );
        let source = __faber_clif_v1_tensor_create(
            arena,
            TAG_FLOAT,
            1.0_f64.to_bits() as i64,
            source_shape,
            1,
        );
        __faber_clif_v1_tensor_slice_view_copy_into(arena, base, 1, 1, source);
        base
    };
    assert_window_rows(arena, base, 2, &[false, true, false, false]);
}

/// A two-row window of a rank-3 base spans `extent × stride` = 12 cells; a
/// window-sized source fills the window and nothing past it.
#[test]
fn multi_row_window_copy_into_spans_extent_times_stride() {
    let arena = test_arena_ptr();
    let base_shape = list_new_from(arena, &[(TAG_INT, 4), (TAG_INT, 2), (TAG_INT, 3)]);
    let source_shape = list_new_from(arena, &[(TAG_INT, 2), (TAG_INT, 2), (TAG_INT, 3)]);
    // SAFETY: the test arena and both shape lists are live for these calls.
    let base = unsafe {
        let base = __faber_clif_v1_tensor_create(
            arena,
            TAG_FLOAT,
            0.0_f64.to_bits() as i64,
            base_shape,
            1,
        );
        let source = __faber_clif_v1_tensor_create(
            arena,
            TAG_FLOAT,
            1.0_f64.to_bits() as i64,
            source_shape,
            1,
        );
        __faber_clif_v1_tensor_slice_view_copy_into(arena, base, 1, 2, source);
        base
    };
    assert_window_rows(arena, base, 6, &[false, true, true, false]);
}

/// A source longer than the window's `extent × stride` capacity traps with
/// the window-bounds code even though it still fits the remaining base:
/// here a one-row window of two cells in a four-row base, a four-cell
/// source, and six cells of base room behind the window.
#[test]
fn oversized_window_source_traps_window_bounds_not_remaining_base() {
    const PROBE: &str = "FABER_TENSOR_WINDOW_OVERSIZED_SOURCE_PROBE";
    const TEST_PATH: &str = "tensor::window::tensor_window_test::oversized_window_source_traps_window_bounds_not_remaining_base";
    if std::env::var_os(PROBE).is_some() {
        let arena = test_arena_ptr();
        let base_shape = list_new_from(arena, &[(TAG_INT, 4), (TAG_INT, 2)]);
        let source_shape = list_new_from(arena, &[(TAG_INT, 4)]);
        // SAFETY: the test arena and both shape lists are live for this call.
        unsafe {
            let base = __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, base_shape, 1);
            let source = __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, source_shape, 1);
            __faber_clif_v1_tensor_slice_view_copy_into(arena, base, 1, 1, source);
        }
        panic!("oversized window source returned instead of trapping");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", TEST_PATH, "--nocapture"])
        .env(PROBE, "1")
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(exit_status(TrapKind::ProgramLogic)),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        format!("{}\n", trap_line(ERR_SECTIO_WINDOW_BOUNDS))
    );
}

/// The flat cell bits of a contiguous four-row f64 base: `written` marks the
/// base rows the window write covered; every cell of an unwritten row stays
/// at the zero fill.
fn assert_window_rows(arena: *const Arena, base: i64, row_stride: usize, written: &[bool; 4]) {
    let one = 1.0_f64.to_bits() as i64;
    let zero = 0.0_f64.to_bits() as i64;
    let expected: Vec<i64> = written
        .iter()
        .flat_map(|&row_written| vec![if row_written { one } else { zero }; row_stride])
        .collect();
    // SAFETY: the base names a live registry tensor for these reads.
    let cells: Vec<i64> = unsafe {
        (0..expected.len())
            .map(|index| __faber_clif_v1_tensor_index(arena, base, index as i64))
            .collect()
    };
    assert_eq!(cells, expected);
}
