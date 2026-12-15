use super::*;

/// All `ERR_*` constants have the correct text (pins against runtime copy).
#[test]
fn err_constants_have_correct_text() {
    assert_eq!(
        ERR_NEGATIVE_DIM,
        "sparse shape dimension must be non-negative"
    );
    assert_eq!(ERR_NEGATIVE_INDEX, "sparse index must be non-negative");
    assert_eq!(ERR_INDEX_OUT_OF_BOUNDS, "sparse index out of bounds");
    assert_eq!(
        ERR_RANK_MISMATCH,
        "sparse index rank does not match shape rank"
    );
    assert_eq!(ERR_NONNIHIL_COUNT_OVERFLOW, "sparse stored count overflow");
    assert_eq!(ERR_ELEMENT_COUNT_OVERFLOW, "sparse element count overflow");
    assert_eq!(
        ERR_CONVERSIO_RANK_MISMATCH,
        "sparse conversion index rank does not match shape rank"
    );
    assert_eq!(ERR_ACCIPE_INVALID_INDEX, "sparse get invalid index");
    assert_eq!(ERR_PONDE_INVALID_INDEX, "sparse set invalid index");
}
