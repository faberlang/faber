//! C emission and execution proofs for the supported scalar range-reduction slice.

use crate::test_support::{emitted, run_c};

#[test]
fn range_sum_stays_exact_until_the_wrapping_store() {
    let source = "main {\n    let int max ← 9223372036854775807\n    let wrapping<u8> wrapped ← (reduce via sum from 0 ‥ 2 let i {\n        return max\n    }) ↦ wrapping<u8>\n    print wrapped\n}";
    let code = emitted(source);
    assert!(code.contains("faber_add("), "{code}");
    assert!(code.contains("faber_store_wrapping_u8"), "{code}");
    assert_eq!(run_c(source), "254\n");
}
