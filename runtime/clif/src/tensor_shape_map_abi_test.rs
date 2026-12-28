//! The shape bridge skips absent optional tensors but validates present ones.

use super::__faber_clif_v1_tensor_shape_check;
use crate::{
    __faber_clif_v1_opt_some, __faber_clif_v1_tensor_create, TAG_FLOAT, TAG_INT, TAG_OPT,
    TAG_TENSOR, list_new_from, test_arena_ptr,
};

#[test]
fn optional_tensor_shape_absent_matching_and_mismatched() {
    let arena = test_arena_ptr();
    let shape4 = list_new_from(arena, &[(TAG_INT, 4)]);
    let shape5 = list_new_from(arena, &[(TAG_INT, 5)]);
    // SAFETY: the arena and both shape lists are live for these calls.
    let (tensor4, tensor5) = unsafe {
        (
            __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, shape4, 0),
            __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, shape5, 0),
        )
    };
    let matching = __faber_clif_v1_opt_some(arena, TAG_TENSOR, tensor4) as i64;
    let mismatched = __faber_clif_v1_opt_some(arena, TAG_TENSOR, tensor5) as i64;

    // One relation: tensor argument 0, axis 0 == literal 4; no bindings.
    let mut descriptor = Vec::new();
    descriptor.extend_from_slice(&1_u32.to_le_bytes());
    descriptor.extend_from_slice(&0_u32.to_le_bytes());
    descriptor.push(2);
    descriptor.extend_from_slice(&0_u32.to_le_bytes());
    descriptor.extend_from_slice(&0_u32.to_le_bytes());
    descriptor.push(0);
    descriptor.extend_from_slice(&4_u64.to_le_bytes());
    let check = |optional| {
        let args = list_new_from(arena, &[(TAG_OPT, optional)]);
        // SAFETY: the descriptor, arena and argument list remain live for the call.
        unsafe {
            __faber_clif_v1_tensor_shape_check(
                arena,
                descriptor.as_ptr(),
                descriptor.len() as i64,
                args,
            )
        }
    };
    assert_eq!(check(0), 0, "absent values impose no shape relation");
    assert_eq!(check(matching), 0, "matching present values are accepted");
    assert_ne!(
        check(mismatched),
        0,
        "mismatched present values are rejected"
    );
}
