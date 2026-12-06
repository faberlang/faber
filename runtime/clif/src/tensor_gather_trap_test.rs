//! The native host's malformed gather IDs reach the shared trap text.

use super::{__faber_clif_v1_tensor_create, __faber_clif_v1_tensor_rows, TAG_FLOAT, TAG_INT};
use crate::{list_new_from, test_arena_ptr};

#[test]
#[ignore = "toolchain test: spawns the test executable; run with scripta/toolchain-tests"]
fn gather_non_integer_id_traps_with_english_text() {
    const CHILD: &str = "FABER_TEST_GATHER_NON_INTEGER_ID";
    if std::env::var_os(CHILD).is_some() {
        let arena = test_arena_ptr();
        let table_shape = list_new_from(arena, &[(TAG_INT, 2), (TAG_INT, 1)]);
        let ids_shape = list_new_from(arena, &[(TAG_INT, 1)]);
        // SAFETY: the test arena and both shape handles are live for these calls.
        unsafe {
            let table = __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, table_shape, 1);
            let ids = __faber_clif_v1_tensor_create(
                arena,
                TAG_FLOAT,
                1.5_f64.to_bits() as i64,
                ids_shape,
                1,
            );
            __faber_clif_v1_tensor_rows(arena, table, 6, 0, 0.0, ids, 0);
        }
        panic!("non-integer gather ID returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tensor::gather_trap_test::gather_non_integer_id_traps_with_english_text",
            "--ignored",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "error: tensor gather id is not an integer: Float(1.5)\n"
    );
}
