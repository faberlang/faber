use super::*;
use radix_kir_lower::kernel_plan::SsmScanPlan;
use radix_mir::abi::PackedStorageLayout;

#[test]
fn empty_ssm_cannot_bypass_amdgcn_f64_refusal() {
    let mut types = TypeTable::new();
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    for (ty, rejected) in [(f32_ty, false), (f64_ty, true)] {
        let mut kernel = unit(
            K,
            "k",
            ty,
            0,
            &[0, 4],
            &[
                MirKernelResourceAccess::Read,
                MirKernelResourceAccess::Write,
            ],
        );
        kernel.plan = CollectionKernelPlan::SsmScan(SsmScanPlan {
            length: 0,
            state_dim: 4,
            layout: PackedStorageLayout::F32,
        });
        let refusal = radix_kir_lower::recipes::recipe_of(&kernel)
            .unwrap_err()
            .to_string();
        let dispatcher =
            SessionKernelDispatcher::new(session(), code_object(), vec![kernel], &types)
                .expect("dispatcher");
        let mut kir = crate::package::device::KirRowUnits::default();
        kir.not_yet
            .push(("k".to_owned(), refusal, DeviceRefusalClass::NotYet));
        dispatcher.borrow_mut().set_kir_units(kir);
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [
            Value::Tensor(Rc::new(RefCell::new(
                TensorValue::try_contiguous(Vec::new(), vec![0, 4]).unwrap(),
            ))),
            Value::Tensor(Rc::new(RefCell::new(
                TensorValue::try_contiguous(Vec::new(), vec![0, 4]).unwrap(),
            ))),
        ];
        let result = hook.borrow_mut().dispatch(K, &mut args, Span::default());
        if rejected {
            assert_eq!(result.unwrap_err().issue, E_DEVICE_UNSUPPORTED);
        } else {
            result.expect("f32 empty call");
        }
        assert!(dispatcher.borrow().launch_log().is_empty());
    }
}
