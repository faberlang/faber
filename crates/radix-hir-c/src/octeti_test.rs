//! Byte-buffer literals (`|de ad be ef|`, the `octeti` surface) in the C
//! leaf: the bytes are stored faithfully as one fresh arena `faber_list_b8`,
//! the carrier every `list<b8>` value uses, and a constant that builds one
//! initializes inside `main`, where the arena lives.

use crate::test_support::emitted;

/// A byte-buffer literal is the byte list of its decoded hex pairs, built by
/// the list family's bulk constructor.
#[test]
fn a_byte_buffer_literal_emits_its_bytes() {
    let code = emitted("main {\n    let list<b8> sig ← |de ad be ef|\n    print sig.length()\n}");
    assert!(
        code.contains("faber_list_b8_of(faber_a, 4, (uint8_t[]){0xde, 0xad, 0xbe, 0xef})"),
        "{code}"
    );
}

/// `||` is the empty byte buffer: a list with no storage yet, the same value
/// `empty` builds, not a bulk constructor over no items.
#[test]
fn an_empty_byte_buffer_literal_is_an_empty_list() {
    let code = emitted("main {\n    let list<b8> empty ← ||\n    print empty.length()\n}");
    assert!(code.contains("faber_list_b8_new(faber_a, 0)"), "{code}");
    assert!(!code.contains("faber_list_b8_of"), "{code}");
}

/// A byte-buffer module constant allocates from the arena, so its static is
/// declared at file scope and assigned first in `main`, never initialized by
/// a call that names `faber_a` at file scope.
#[test]
fn a_byte_buffer_module_constant_initializes_in_main() {
    let code = emitted("const list<b8> SIGNUM = |89 50|\nmain {\n    print SIGNUM.length()\n}");
    assert!(code.contains("static faber_list_b8 *k_SIGNUM;"), "{code}");
    assert!(
        code.contains("    k_SIGNUM = faber_list_b8_of(faber_a, 2, (uint8_t[]){0x89, 0x50});"),
        "{code}"
    );
    assert!(
        !code.contains("k_SIGNUM __attribute__((unused)) = faber_list_b8_of"),
        "{code}"
    );
}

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
