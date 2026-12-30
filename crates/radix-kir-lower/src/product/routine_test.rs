use super::*;

fn spec() -> ProductSpec {
    ProductSpec {
        name: "product".into(),
        left: ("a".into(), ScalarType::F32),
        right: ("b".into(), ScalarType::F32),
        output: ("y".into(), ScalarType::F32),
        m: Size::lit(17),
        k: Size::lit(33),
        n: Size::lit(65),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism: Determinism::Bounded,
        gemm_extents: Some(gemm_extents()),
        scaled: None,
        bias: None,
    }
}

/// The operand axes the routine ABI binds: the left's last two, the right's
/// last, on the batched layout this file's specs model.
fn gemm_extents() -> ((String, u8), (String, u8), (String, u8)) {
    (("a".into(), 1), ("a".into(), 2), ("b".into(), 2))
}

#[test]
fn routine_uses_operand_axes_and_requires_them() {
    let target = Target {
        routines: radix_kir::target::accelerate_routines(),
        ..Target::cranelift()
    };
    let mut candidate = spec();
    candidate.gemm_extents = Some((("a".into(), 0), ("a".into(), 1), ("b".into(), 1)));
    let classes = build_classes(&candidate, &target, KernelTier::Default).unwrap();
    let radix_kir::StageWork::Routine(call) = &classes[0].stages[0].work else {
        panic!("expected routine")
    };
    assert_eq!(call.params[3], Param::extent("a", 0));
    assert_eq!(call.params[4], Param::extent("a", 1));
    assert_eq!(call.params[5], Param::extent("b", 1));
    candidate.gemm_extents = None;
    let classes = build_classes(&candidate, &target, KernelTier::Default).unwrap();
    assert!(
        classes
            .iter()
            .all(|class| !class.name.ends_with(".routine_gemm"))
    );
}

#[test]
fn routine_class_has_the_full_dispatch_predicate_and_single_lane() {
    let spec = spec();
    let program = build_cpu_routine(
        &spec,
        &Target::cranelift(),
        KernelTier::Default,
        123,
        gemm_extents(),
    );
    let compare = |lhs, op, rhs| ClassPredicate::Compare { lhs, op, rhs };
    assert_eq!(
        program.selection,
        Some(ClassPredicate::All(vec![
            compare(spec.batch.clone(), CompareOp::Eq, Size::lit(1)),
            compare(spec.right_batch.clone(), CompareOp::Eq, Size::lit(1)),
            compare(spec.m.clone(), CompareOp::Le, Size::lit(i32::MAX as u64)),
            compare(spec.k.clone(), CompareOp::Le, Size::lit(i32::MAX as u64)),
            compare(spec.n.clone(), CompareOp::Le, Size::lit(i32::MAX as u64)),
            compare(spec.m.clone(), CompareOp::Gt, Size::lit(0)),
            compare(spec.k.clone(), CompareOp::Gt, Size::lit(0)),
            compare(
                spec.n.clone(),
                CompareOp::Ge,
                Size::DivCeil(
                    Box::new(Size::DivCeil(
                        Box::new(Size::lit(123)),
                        Box::new(spec.m.clone())
                    )),
                    Box::new(spec.k.clone()),
                ),
            ),
        ]))
    );
    assert_eq!(program.name, "product.routine_gemm");
    assert_eq!(program.stages.len(), 1);
    assert_eq!(
        program.stages[0].launch,
        Launch::linear(Size::lit(1), Size::lit(1))
    );
    assert_eq!(
        program.stages[0].span,
        StageSpan::First {
            reason: SpanReason::Recipe
        }
    );
}

#[test]
fn routine_literal_guards_cover_threshold_batches_and_bridge_limits() {
    let base = spec();
    let work = 17 * 33 * 65;
    assert!(!routine_predicate_is_literally_false(&base, work));
    assert!(routine_predicate_is_literally_false(&base, work + 1));
    for axis in 0..5 {
        let mut candidate = base.clone();
        match axis {
            0 => candidate.m = Size::lit(i32::MAX as u64 + 1),
            1 => candidate.k = Size::lit(i32::MAX as u64 + 1),
            2 => candidate.n = Size::lit(i32::MAX as u64 + 1),
            3 => candidate.batch = Size::lit(2),
            _ => candidate.right_batch = Size::lit(2),
        }
        assert!(
            routine_predicate_is_literally_false(&candidate, 0),
            "axis {axis}"
        );
    }
    let mut dynamic = base;
    dynamic.m = Size::extent("a", 1);
    assert!(!routine_predicate_is_literally_false(&dynamic, u64::MAX));
}

#[test]
fn routine_dispatch_guards_with_real_fallback() {
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    target.routines[0].min_work = 1;
    let base = spec();
    let fallback = build_cpu_element(&base, &target, KernelTier::Default).unwrap();
    let select = |candidate: &ProductSpec, target: &Target| {
        let mut classes = vec![fallback.clone()];
        prepend_cpu_routine(candidate, target, KernelTier::Default, &mut classes);
        classes
    };
    let classes = select(&base, &target);
    assert_eq!(classes.len(), 2);
    assert_eq!(classes[0].name, "product.routine_gemm");
    assert_eq!(classes[1], fallback);
    assert!(classes[0].selection.is_some());
    assert!(classes[1].selection.is_none());

    let mut excluded = Vec::new();
    let mut candidate = base.clone();
    candidate.determinism = Determinism::Deterministic;
    excluded.push(candidate);
    let mut candidate = base.clone();
    candidate.layout = RightLayout::OutIn;
    excluded.push(candidate);
    for operand in 0..3 {
        let mut candidate = base.clone();
        match operand {
            0 => candidate.left.1 = ScalarType::Bf16,
            1 => candidate.right.1 = ScalarType::Bf16,
            _ => candidate.output.1 = ScalarType::Bf16,
        }
        excluded.push(candidate);
    }
    for axis in 0..2 {
        let mut candidate = base.clone();
        if axis == 0 {
            candidate.batch = Size::lit(2);
        } else {
            candidate.right_batch = Size::lit(2);
        }
        excluded.push(candidate);
    }
    for candidate in excluded {
        assert_eq!(select(&candidate, &target).len(), 1, "{candidate:?}");
    }
    assert_eq!(select(&base, &Target::cranelift()).len(), 1);
    target.routines[0].min_work = 17 * 33 * 65 + 1;
    assert_eq!(select(&base, &target).len(), 1);

    target.routines[0].min_work = 1;
    let actual = cpu_classes(&base, &target, KernelTier::Default).unwrap();
    assert_eq!(actual.len(), 2);
    assert_eq!(actual[0].name, "product.routine_gemm");
    assert!(!actual[1].stages[0].kernel().unwrap().faults());
    let mut faulting = fallback.clone();
    let kernel = match &mut faulting.stages[0].work {
        radix_kir::StageWork::Kernel(kernel) => kernel,
        _ => unreachable!(),
    };
    let store = kernel
        .body
        .iter_mut()
        .find_map(|stmt| match stmt {
            radix_kir::ir::Stmt::Store { policy, .. } => Some(policy),
            _ => None,
        })
        .expect("output store");
    *store = StorePolicy::Trapping;
    assert!(kernel.faults());
    let mut mixed = vec![fallback.clone(), faulting];
    prepend_cpu_routine(&base, &target, KernelTier::Default, &mut mixed);
    assert_eq!(mixed.len(), 2, "a faulting fallback prevents insertion");
    let mut non_kernel = vec![build_cpu_routine(
        &base,
        &target,
        KernelTier::Default,
        1,
        gemm_extents(),
    )];
    prepend_cpu_routine(&base, &target, KernelTier::Default, &mut non_kernel);
    assert_eq!(
        non_kernel.len(),
        1,
        "a routine fallback is not a safe kernel"
    );
}

#[test]
fn real_cpu_fallback_is_preserved_with_provider_rows() {
    let plain = Target::cranelift();
    let mut provided = plain.clone();
    provided.routines = radix_kir::target::accelerate_routines();
    let base = spec();
    let mut deterministic = base.clone();
    deterministic.determinism = Determinism::Deterministic;
    let mut transposed = base.clone();
    transposed.layout = RightLayout::OutIn;
    let mut batched = base.clone();
    batched.batch = Size::lit(2);
    let mut single_row = base.clone();
    single_row.m = Size::lit(1);
    for (candidate, routine_expected) in [
        (base, true),
        (deterministic, false),
        (transposed, false),
        (batched, false),
        (single_row, true),
    ] {
        let expected = build_classes(&candidate, &plain, KernelTier::Default).unwrap();
        let actual = build_classes(&candidate, &provided, KernelTier::Default).unwrap();
        let prefix = usize::from(routine_expected);
        assert_eq!(actual.len(), expected.len() + prefix, "{candidate:?}");
        assert_eq!(&actual[prefix..], expected.as_slice(), "{candidate:?}");
        if routine_expected {
            assert_eq!(actual[0].name, "product.routine_gemm");
        }
    }
}

#[test]
fn routine_work_predicate_handles_overflow_zero_and_thresholds() {
    let target = Target::cranelift();
    let extents = radix_kir::size::NamedExtents::default();
    for &(m, k, n, threshold) in &[
        (i32::MAX as u64, i32::MAX as u64, i32::MAX as u64, u64::MAX),
        (2, 3, 4, 24),
        (2, 3, 4, 25),
        (0, 3, 4, 1),
        (2, 0, 4, 1),
        (2, 3, 0, 1),
        (0, 0, 0, 0),
        (i32::MAX as u64 + 1, 1, 1, 1),
    ] {
        let mut candidate = spec();
        candidate.m = Size::lit(m);
        candidate.k = Size::lit(k);
        candidate.n = Size::lit(n);
        let routine = build_cpu_routine(
            &candidate,
            &target,
            KernelTier::Default,
            threshold,
            gemm_extents(),
        );
        let selected = routine.selection.unwrap().eval(&extents).unwrap();
        let expected = m <= i32::MAX as u64
            && k <= i32::MAX as u64
            && n <= i32::MAX as u64
            && (m as u128) * (k as u128) * (n as u128) >= threshold as u128;
        assert_eq!(selected, expected, "{m} {k} {n} {threshold}");
    }
}

#[test]
fn dynamic_cpu_fallbacks_have_no_fault_sites() {
    let target = Target::cranelift();
    let mut dynamic = spec();
    dynamic.m = Size::extent("a", 1);
    dynamic.k = Size::extent("a", 2);
    dynamic.batch = Size::extent("a", 0);
    dynamic.right_batch = Size::extent("b", 0);
    for n in [Size::lit(65), Size::extent("b", 2)] {
        dynamic.n = n;
        for class in cpu_classes(&dynamic, &target, KernelTier::Default).unwrap() {
            for stage in &class.stages {
                let kernel = stage.kernel().unwrap();
                assert!(kernel.signed_word_sites(&[]).is_empty(), "{}", class.name);
                assert!(!kernel.faults() && !kernel.reports_site(), "{}", class.name);
            }
        }
    }
}
