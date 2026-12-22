//! Byte-buffer literals (`|de ad be ef|`, the `octeti` surface) in the C
//! leaf: the bytes are stored faithfully as one fresh arena `faber_list_b8`,
//! the carrier every `list<b8>` value uses, and a constant that builds one
//! initializes inside `main`, where the arena lives.

use crate::test_support::emitted;

/// A byte-buffer class constant takes the same two paths: the folded
/// scalar stays a file-scope initializer, the byte list is assigned in
/// `main`.
#[test]
fn a_byte_buffer_class_constant_initializes_in_main() {
    let code = emitted(
        "class Tab {\n    const int LIMIT = 3\n    const list<b8> DATA = |de ad|\n}\nmain {\n    print Tab.DATA.length()\n    print Tab.LIMIT\n}",
    );
    assert!(
        code.contains("static const int64_t k_Tab_LIMIT __attribute__((unused)) = INT64_C(3);"),
        "{code}"
    );
    assert!(
        code.contains("static faber_list_b8 *k_Tab_DATA __attribute__((unused));"),
        "{code}"
    );
    assert!(
        code.contains("    k_Tab_DATA = faber_list_b8_of(faber_a, 2, (uint8_t[]){0xde, 0xad});"),
        "{code}"
    );
}
