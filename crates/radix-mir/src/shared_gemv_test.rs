//! Structural safety of the shared GEMV row-tile and binding contract.

use crate::shared_gemv::{SharedGemvProduct, SharedInputGemvPlan};

fn plan() -> SharedInputGemvPlan {
    SharedInputGemvPlan {
        input: 2,
        width: 7,
        products: vec![
            SharedGemvProduct {
                weight: 1,
                output: 0,
                rows: 9,
            },
            SharedGemvProduct {
                weight: 4,
                output: 3,
                rows: 3,
            },
        ],
    }
}

#[test]
fn shared_gemv_tiles_never_cross_a_weight_or_output_boundary() {
    let p = plan();
    assert!(p.is_valid());
    assert_eq!(p.tiles(), Some(3));
    // Tile two is the second matrix, not the missing rows of the first tile.
    assert_ne!(p.tiles(), Some((9_u64 + 3).div_ceil(8)));
}

#[test]
fn shared_gemv_rejects_zero_overflow_and_written_operand_aliases() {
    let p = plan();
    let mut bad = p.clone();
    bad.width = 0;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[0].rows = 0;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.width = u64::MAX;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[1].output = bad.products[0].output;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[0].output = p.input;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[0].weight = p.products[1].output;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products.truncate(1);
    assert!(!bad.is_valid());
}

#[test]
fn shared_gemv_target_row_tiles_are_checked_and_keep_buffer_boundaries() {
    let p = plan();
    assert_eq!(p.tiles_for_rows(4), Some(4));
    assert_eq!(p.tiles_for_rows(2), Some(7));
    assert_eq!(p.tiles_for_rows(0), None);
}
