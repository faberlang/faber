use super::*;
use radix_mir::shared_gemv::{SharedGemvProduct, SharedInputGemvPlan};

#[test]
fn empty_shared_gemv_checks_encodings_without_submitting() {
    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "shared", &mut types);
    let read = kernel.resources[0].clone();
    let write = kernel.resources[2].clone();
    kernel.resources = (0..5)
        .map(|index| {
            let mut resource = if index == 2 || index == 4 {
                write.clone()
            } else {
                read.clone()
            };
            resource.binding.binding = index;
            resource.buffer.id = BufferId(index);
            resource.buffer.name = format!("b{index}");
            resource.version.shape = Some(match index {
                0 => vec![4],
                1 | 3 => vec![0, 4],
                _ => vec![0],
            });
            resource.version.element_count = if index == 0 { 4 } else { 0 };
            resource
        })
        .collect();
    kernel.plan = CollectionKernelPlan::SharedInputGemv(SharedInputGemvPlan {
        input: 0,
        width: 4,
        products: vec![
            SharedGemvProduct {
                weight: 1,
                output: 2,
                rows: 0,
            },
            SharedGemvProduct {
                weight: 3,
                output: 4,
                rows: 0,
            },
        ],
    });
    let bf16_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::BF16));
    let mut bf16_kernel = kernel.clone();
    bf16_kernel.resources[1].version.element_ty = bf16_ty;
    bf16_kernel.resources[3].version.element_ty = bf16_ty;
    let bad_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let mut bad_kernel = kernel.clone();
    bad_kernel.resources[4].version.element_ty = bad_ty;
    for (unit, valid) in [(kernel, true), (bf16_kernel, true), (bad_kernel, false)] {
        let dispatcher = SessionKernelDispatcher::new(
            session(),
            b"kernel void shared() {}".to_vec(),
            vec![unit],
            &types,
        )
        .expect("dispatcher");
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [
            zero_vector(4),
            zero_matrix(0, 4),
            zero_vector(0),
            zero_matrix(0, 4),
            zero_vector(0),
        ];
        let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
        if valid {
            assert!(result.is_ok());
        } else {
            assert_eq!(result.unwrap_err().issue, E_INVALID_ARGS);
        }
        assert!(dispatcher.borrow().launch_log().is_empty());
        assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
    }
}
