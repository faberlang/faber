use super::*;
use radix_kir_lower::kernel_plan::GroupedMatMulPlan;
use radix_mir::abi::PackedStorageLayout;

#[test]
fn empty_grouped_contraction_clears_bound_output() {
    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "grouped", &mut types);
    for (resource, shape) in
        kernel
            .resources
            .iter_mut()
            .zip([vec![2, 0], vec![3, 0, 4], vec![3, 2, 4]])
    {
        resource.version.element_count = shape.iter().product();
        resource.version.shape = Some(shape);
    }
    kernel.plan = CollectionKernelPlan::GroupedMatMul(GroupedMatMulPlan {
        m: 2,
        k: 0,
        n: 4,
        groups: 3,
        layout: PackedStorageLayout::F32,
        tile: 1,
        workgroup_x: 1,
        workgroup_y: 1,
    });
    let mut bad_kernel = kernel.clone();
    bad_kernel.resources[2].version.element_ty =
        MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let mut bad_layout = kernel.clone();
    if let CollectionKernelPlan::GroupedMatMul(plan) = &mut bad_layout.plan {
        plan.layout = PackedStorageLayout::F16;
    }
    let refusal = radix_kir_lower::recipes::recipe_of(&kernel)
        .unwrap_err()
        .to_string();
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void grouped() {}".to_vec(),
        vec![kernel.clone()],
        &types,
    )
    .expect("dispatcher");
    let mut kir = crate::device::KirRowUnits::default();
    kir.not_yet
        .push(("grouped".to_owned(), refusal, DeviceRefusalClass::NotYet));
    dispatcher.borrow_mut().set_kir_units(kir);
    assert!(!dispatcher.borrow().refused.contains_key(&KA));
    let rejected = SessionKernelDispatcher::new(
        session(),
        b"kernel void grouped() {}".to_vec(),
        vec![kernel.clone()],
        &types,
    )
    .expect("dispatcher");
    let mut unrelated = crate::device::KirRowUnits::default();
    unrelated.not_yet.push((
        "grouped".to_owned(),
        "device capability unavailable".to_owned(),
        DeviceRefusalClass::NotYet,
    ));
    rejected.borrow_mut().set_kir_units(unrelated);
    assert!(rejected.borrow().refused.contains_key(&KA));
    let mixed = SessionKernelDispatcher::new(
        session(),
        b"kernel void grouped() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let mut refusals = crate::device::KirRowUnits::default();
    refusals.not_yet.push((
        "grouped".to_owned(),
        radix_kir_lower::LowerError::NotYet {
            recipe: "grouped matmul",
        }
        .to_string(),
        DeviceRefusalClass::NotYet,
    ));
    refusals.not_yet.push((
        "grouped".to_owned(),
        "device capability unavailable".to_owned(),
        DeviceRefusalClass::NotYet,
    ));
    mixed.borrow_mut().set_kir_units(refusals);
    assert!(mixed.borrow().refused.contains_key(&KA));
    let hook: ResidencyHook = dispatcher.clone();
    let output = Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(vec![Value::Float(7.0); 24], vec![3, 2, 4]).unwrap(),
    )));
    let mut args = [
        zero_tensor(&[2, 0]),
        zero_tensor(&[3, 0, 4]),
        output.clone(),
    ];
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("empty contraction");
    let Value::Tensor(output) = output else {
        panic!("tensor")
    };
    for group in 0..3 {
        for row in 0..2 {
            for col in 0..4 {
                assert!(
                    matches!(output.borrow().value_at_coordinates(&[group, row, col]), Some(Value::Float(v)) if v == 0.0)
                );
            }
        }
    }
    assert!(dispatcher.borrow().launch_log().is_empty());

    let mismatched = SessionKernelDispatcher::new(
        session(),
        b"kernel void grouped() {}".to_vec(),
        vec![bad_layout],
        &types,
    )
    .expect("dispatcher");
    let mismatch_hook: ResidencyHook = mismatched.clone();
    let mut mismatch_args = [
        zero_tensor(&[2, 0]),
        zero_tensor(&[3, 0, 4]),
        Value::Tensor(Rc::new(RefCell::new(
            TensorValue::try_contiguous(vec![Value::Float(7.0); 24], vec![3, 2, 4]).unwrap(),
        ))),
    ];
    assert_eq!(
        mismatch_hook
            .borrow_mut()
            .dispatch(KA, &mut mismatch_args, Span::default())
            .unwrap_err()
            .issue,
        E_INVALID_ARGS
    );
    assert!(mismatched.borrow().launch_log().is_empty());
    let Value::Tensor(output) = &mismatch_args[2] else {
        panic!("tensor")
    };
    assert!(matches!(
        output.borrow().value_at_coordinates(&[0, 0, 0]),
        Some(Value::Float(7.0))
    ));

    let bad = SessionKernelDispatcher::new(
        session(),
        b"kernel void grouped() {}".to_vec(),
        vec![bad_kernel],
        &types,
    )
    .expect("dispatcher");
    let bad_hook: ResidencyHook = bad.clone();
    let untouched = Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(vec![Value::Float(7.0); 24], vec![3, 2, 4]).unwrap(),
    )));
    let mut bad_args = [
        zero_tensor(&[2, 0]),
        zero_tensor(&[3, 0, 4]),
        untouched.clone(),
    ];
    assert_eq!(
        bad_hook
            .borrow_mut()
            .dispatch(KA, &mut bad_args, Span::default())
            .unwrap_err()
            .issue,
        E_INVALID_ARGS
    );
    let Value::Tensor(untouched) = untouched else {
        panic!("tensor")
    };
    assert!(matches!(
        untouched.borrow().value_at_coordinates(&[0, 0, 0]),
        Some(Value::Float(7.0))
    ));
    assert!(bad.borrow().launch_log().is_empty());
}
