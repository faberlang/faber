use super::*;
use crate::test_support::analyze_source_for_target_la;
use radix_target::Target;

#[test]
fn field_substitution_updates_domain_and_element() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let t = interner.intern("T");
    let n = interner.intern("N");
    let element = types.intern(Type::Param(t));
    let size = types.intern_index(IndexExpr::Param(n));
    let concrete = types.primitive(crate::Primitive::Float);
    let four = types.intern_index(IndexExpr::Literal(4));
    let domain = radix_types::SpaceRef::Specialize {
        base: Box::new(radix_types::SpaceRef::Named(DefId(500))),
        args: vec![radix_types::AppliedArg::Size(size)],
    };
    let field = types.intern(Type::Field {
        domain,
        element,
        layout: radix_syntax::FieldLayout::Masked,
    });
    let result = substitute_type(
        field,
        &FxHashMap::from_iter([(t, concrete)]),
        &FxHashMap::from_iter([(n, four)]),
        &[],
        &mut types,
        &mut interner,
    );
    assert!(
        matches!(types.get(result), Type::Field { domain: radix_types::SpaceRef::Specialize { args, .. }, element, layout: radix_syntax::FieldLayout::Masked } if *element == concrete && args == &vec![radix_types::AppliedArg::Size(four)])
    );
}

#[test]
fn concrete_tuple_accepts_reused_literal_dimension_handles() {
    let mut types = TypeTable::default();
    let dimension = types.intern_index(IndexExpr::Literal(8));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dimension, dimension]));

    assert!(concrete_index(shape, &types, &mut FxHashSet::default()));
}

#[test]
fn concrete_shape_call_gets_a_pre_air_instance() {
    let fixture = analyze_source_for_target_la(
        r#"
@ radix lane "air"
functio generic_sum<magnitudo N>(tensor<f32, [N]> x) → f32 {
    itera ex x sit value { }
    redde 0.0
}

incipit {
    sit tensor<f32, [4]> x ← vacua
    sit f32 y ← generic_sum(x)
}
"#,
        Target::MirWasm,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let functions = fixture
        .hir
        .as_ref()
        .expect("typed HIR")
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some((item, function)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(functions.len(), 2, "template plus one concrete instance");
    assert_eq!(
        functions
            .iter()
            .filter(|(_, function)| function.type_params.is_empty())
            .count(),
        1,
        "the concrete instance is the only executable AIR function"
    );
    let (_, instance) = functions
        .iter()
        .find(|(_, function)| function.type_params.is_empty())
        .expect("concrete instance");
    assert!(
        instance
            .body
            .as_ref()
            .is_some_and(|body| !contains_iteration(body)),
        "instance was unrolled"
    );
}

#[test]
fn equal_air_instance_keys_are_deduplicated_and_distinct_sizes_survive() {
    let fixture = analyze_source_for_target_la(
        r#"
@ radix lane "air"
functio generic_sum<magnitudo N>(tensor<f32, [N]> x) → f32 {
    itera ex x sit value { }
    redde 0.0
}

incipit {
    sit tensor<f32, [8]> x8 ← vacua
    sit tensor<f32, [64]> x64 ← vacua
    sit f32 first ← generic_sum(x8)
    sit f32 again ← generic_sum(x8)
    sit f32 other ← generic_sum(x64)
}
"#,
        Target::MirWasm,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let functions = fixture
        .hir
        .as_ref()
        .expect("typed HIR")
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(functions.len(), 3, "one template plus two size instances");
    assert_eq!(
        functions
            .iter()
            .filter(|function| function.type_params.is_empty())
            .count(),
        2,
        "the repeated [8] call shares one concrete instance"
    );
}

#[test]
fn nested_inferred_air_call_uses_the_enclosing_concrete_binding() {
    let fixture = analyze_source_for_target_la(
        r#"
@ radix lane "air"
functio inner<magnitudo N>(tensor<f32, [N]> x) → f32 {
    itera ex x sit value { }
    redde 0.0
}

@ radix lane "air"
functio outer<magnitudo N>(tensor<f32, [N]> x) → f32 {
    redde inner(x)
}

incipit {
    sit tensor<f32, [8]> x ← vacua
    sit f32 y ← outer(x)
    sit tensor<f32, [16]> z ← vacua
    sit f32 other ← outer(z)
}
"#,
        Target::MirWasm,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let functions = fixture
        .hir
        .as_ref()
        .expect("typed HIR")
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        functions.len(),
        6,
        "two templates plus instances for both sizes"
    );
    assert_eq!(
        functions
            .iter()
            .filter(|function| function.type_params.is_empty())
            .count(),
        4,
        "outer and its inferred inner call each get an instance per size"
    );
    assert_eq!(
        functions
            .iter()
            .filter(|function| {
                function
                    .body
                    .as_ref()
                    .is_some_and(|body| contains_iteration(body))
            })
            .count(),
        1,
        "only the symbolic inner template retains the loop"
    );
}

#[test]
fn generic_rope_method_argument_is_specialized_with_the_instance() {
    struct FindRope {
        dim: Option<TypeId>,
    }
    impl HirVisitor for FindRope {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(_, _, generic_args, _, _) = &expr.kind
                && self.dim.is_none()
                && generic_args.len() == 1
            {
                self.dim = Some(generic_args[0]);
            }
            walk_expr(self, expr);
        }
    }
    let fixture = analyze_source_for_target_la(
        r#"
@ radix lane "air"
functio generic_rope<magnitudo D>(tf32[2, D] x, tf32[2, 4, 3] table) → tf32[2, D] {
    redde x.rope<magnitudo D>(0, table)
}

incipit {
    sit tf32[2, 8] x ← vacua
    sit tf32[2, 4, 3] table ← vacua
    sit tf32[2, 8] y ← generic_rope(x, table)
}
"#,
        Target::MirWasm,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let concrete = fixture
        .hir
        .as_ref()
        .expect("typed HIR")
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) if function.type_params.is_empty() => Some(function),
            _ => None,
        })
        .next()
        .expect("one concrete generic-rope instance");
    let mut find = FindRope { dim: None };
    find.visit_function(concrete);
    assert!(
        find.dim.is_some(),
        "concrete instance retains the rope generic slot"
    );
    assert!(
        matches!(find.dim, Some(dim) if matches!(fixture.types.get(dim), Type::Param(_))),
        "the specialized generic argument remains a concrete numeric type witness: {:?}",
        find.dim
    );
}

fn contains_iteration(block: &radix_hir::HirBlock) -> bool {
    struct Find(bool);
    impl HirVisitor for Find {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::For { .. }) {
                self.0 = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut find = Find(false);
    find.visit_block(block);
    find.0
}

#[test]
fn policy_generic_specializes_distinct_policies_forwards_and_swaps_simultaneously() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio pair<via A, via B>(signatus x) → signatus {
    redde x
}

functio swap<via A, via B>(signatus x) → signatus {
    redde pair<via B, via A>(x)
}

functio outer<via V>(signatus x) → signatus {
    redde swap<via V, via maxima>(x)
}

incipit {
    sit signatus a ← outer<via summa>(1)
    sit signatus b ← outer<via summa>(2)
    sit signatus c ← outer<via minima>(3)
}
"#,
        Target::MirClif,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();
    let _report = specialize_numeric_hosts(&mut hir, &mut lanes, &mut types, &mut interner);

    let specialized_names: Vec<String> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) if function.type_params.is_empty() => {
                Some(interner.resolve(function.name).to_owned())
            }
            _ => None,
        })
        .collect();
    // outer<summa>  -> swap<summa, maxima>  -> pair<maxima, summa> (swapped simultaneously!)
    // outer<minima> -> swap<minima, maxima> -> pair<maxima, minima>
    // Deduplication ensures only two concrete instances of each template exist.
    assert!(
        specialized_names.iter().any(|name| name == "outer__sum"),
        "expected outer__sum in {specialized_names:?}"
    );
    assert!(
        specialized_names.iter().any(|name| name == "outer__min"),
        "expected outer__min in {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "swap__sum__max"),
        "expected swap__sum__max in {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "pair__max__sum"),
        "expected simultaneous swap pair__max__sum in {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "pair__max__min"),
        "expected simultaneous swap pair__max__min in {specialized_names:?}"
    );
    assert_eq!(
        specialized_names
            .iter()
            .filter(|name| name.starts_with("outer__"))
            .count(),
        2,
        "equal policy witnesses are deduplicated: {specialized_names:?}"
    );
}

#[test]
fn conversio_params_rewrite_in_both_forms() {
    use radix_hir::HirConversionTarget;
    use radix_types::GenericPolicyArg::{Param, Policy};

    let mut interner = Interner::new();
    let v = interner.intern("V");
    let w = interner.intern("W");
    let hex = interner.intern("hex");
    let marked_v = interner.intern("via V");
    let marked_w = interner.intern("via W");
    let missing = interner.intern("via missing");
    let bindings = [(v, Policy(hex)), (w, Param(v))];
    let mut types = TypeTable::default();
    let target_ty = types.primitive(radix_types::Primitive::Int);
    let conversion_template_id = HirId(101);
    let assign_template_id = HirId(102);
    let expected_mask = radix_syntax::ConversionPolicy::Hex.bit();
    types
        .conversion_policy_verdicts
        .insert(conversion_template_id.0, expected_mask);
    types
        .conversion_policy_verdicts
        .insert(assign_template_id.0, expected_mask);
    let literal = || HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: None,
        span: Span::default(),
    };
    let mut conversion = HirExpression {
        id: conversion_template_id,
        kind: HirExpressionKind::Conversion {
            source: Box::new(literal()),
            target: HirConversionTarget::Type(target_ty),
            params: vec![marked_v, hex, missing],
            recovery: None,
            route: None,
            implicit: None,
        },
        ..literal()
    };
    let mut assignment = HirExpression {
        id: assign_template_id,
        kind: HirExpressionKind::ConversionAssign {
            target: Box::new(literal()),
            source: Box::new(literal()),
            params: vec![marked_w],
            recovery: None,
        },
        ..literal()
    };
    let mut next_hir = 0;
    let mut operator_policy_exprs = Vec::new();
    let mut conversion_policy_exprs = Vec::new();
    let mut unmatched_policy_dispatches = Vec::new();
    let mut rewriter = InstanceRewriter {
        source_expr_ids: &mut FxHashMap::default(),
        type_map: &FxHashMap::default(),
        index_map: &FxHashMap::default(),
        policy_bindings: &bindings,
        size_values: &FxHashMap::default(),
        width_values: &FxHashMap::default(),
        integer_envelopes: &FxHashMap::default(),
        allow_inf_envelope: true,
        expr_ranges: FxHashMap::default(),
        types: &mut types,
        interner: &mut interner,
        next_hir: &mut next_hir,
        conversion_policy_exprs: &mut conversion_policy_exprs,
        operator_policy_exprs: &mut operator_policy_exprs,
        unmatched_policy_dispatches: &mut unmatched_policy_dispatches,
    };
    rewriter.visit_expr_mut(&mut conversion);
    rewriter.visit_expr_mut(&mut assignment);
    let mut concrete = HirExpression {
        kind: HirExpressionKind::Conversion {
            source: Box::new(literal()),
            target: HirConversionTarget::Type(target_ty),
            params: vec![hex],
            recovery: None,
            route: None,
            implicit: None,
        },
        ..literal()
    };
    rewriter.visit_expr_mut(&mut concrete);
    let HirExpressionKind::Conversion { params, .. } = conversion.kind else {
        panic!()
    };
    assert_eq!(params, vec![hex, hex, missing]);
    let HirExpressionKind::ConversionAssign { params, .. } = assignment.kind else {
        panic!()
    };
    assert_eq!(params, vec![marked_v]); // substitutions are simultaneous, not recursive

    // A later specialization resolves the forwarded parameter, rather than
    // recursively applying both bindings in the first instance.
    let mut forwarded = HirExpression {
        id: assignment.id,
        kind: HirExpressionKind::ConversionAssign {
            target: Box::new(literal()),
            source: Box::new(literal()),
            params,
            recovery: None,
        },
        ..literal()
    };
    rewriter.visit_expr_mut(&mut forwarded);
    let HirExpressionKind::ConversionAssign { params, .. } = forwarded.kind else {
        panic!()
    };
    assert_eq!(params, vec![hex]);
    assert_eq!(
        conversion_policy_exprs,
        vec![conversion.id, assignment.id, forwarded.id]
    );
    assert_eq!(
        types.conversion_policy_verdicts.get(&conversion.id.0),
        Some(&expected_mask)
    );
    assert_eq!(
        types.conversion_policy_verdicts.get(&assignment.id.0),
        Some(&expected_mask)
    );
    assert_eq!(
        types.conversion_policy_verdicts.get(&forwarded.id.0),
        Some(&expected_mask)
    );
}

#[test]
fn via_slots_forward_symbolic_policy_bindings_without_claiming_concrete_words() {
    use radix_hir::{HirBlock, HirReductionOp, HirScanTotal, HirSortDirection, HirSortSource};
    use radix_types::GenericPolicyArg::{Param, Policy};

    let mut interner = Interner::new();
    let v = interner.intern("V");
    let w = interner.intern("W");
    let sum = interner.intern("sum");
    let bindings = [(v, Param(w)), (w, Policy(sum))];
    let literal = || HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: None,
        span: Span::default(),
    };
    let mut reduction = HirExpression {
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Param(v),
            source: Box::new(literal()),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: vec![],
            raw_binding: None,
        },
        ..literal()
    };
    let mut scan = HirExpression {
        kind: HirExpressionKind::Scan {
            op: HirReductionOp::Param(v),
            total: HirScanTotal::Inclusive,
            source: Box::new(literal()),
            coordinates: vec![],
            group: None,
            directive: radix_hir::HirFilumDirective::Lane,
            group_domain: None,
            order: HirSortDirection::Ascending,
            binding: (DefId(0), v),
            body: HirBlock {
                discipline: Default::default(),
                statements: vec![],
                expr: None,
                span: Span::default(),
                breakable: None,
                end: None,
            },
        },
        ..literal()
    };
    let mut sort = HirExpression {
        kind: HirExpressionKind::Sort {
            direction: HirSortDirection::Param(v),
            source_mode: HirSortSource::Values,
            source: Box::new(literal()),
            binding: None,
            body: None,
            mutable: false,
        },
        ..literal()
    };
    let mut types = TypeTable::default();
    let mut next_hir = 0;
    let mut operator_policy_exprs = vec![];
    let mut conversion_policy_exprs = vec![];
    let mut unmatched_policy_dispatches = vec![];
    let mut rewriter = InstanceRewriter {
        source_expr_ids: &mut FxHashMap::default(),
        type_map: &FxHashMap::default(),
        index_map: &FxHashMap::default(),
        policy_bindings: &bindings,
        size_values: &FxHashMap::default(),
        width_values: &FxHashMap::default(),
        integer_envelopes: &FxHashMap::default(),
        allow_inf_envelope: true,
        expr_ranges: FxHashMap::default(),
        types: &mut types,
        interner: &mut interner,
        next_hir: &mut next_hir,
        conversion_policy_exprs: &mut conversion_policy_exprs,
        operator_policy_exprs: &mut operator_policy_exprs,
        unmatched_policy_dispatches: &mut unmatched_policy_dispatches,
    };
    let mut concrete = reduction.clone();
    if let HirExpressionKind::Reduction { op, .. } = &mut concrete.kind {
        *op = HirReductionOp::Sum;
    }
    rewriter.visit_expr_mut(&mut reduction);
    rewriter.visit_expr_mut(&mut scan);
    rewriter.visit_expr_mut(&mut sort);
    rewriter.visit_expr_mut(&mut concrete);
    let mut concrete_binding = sort.clone();
    rewriter.visit_expr_mut(&mut concrete_binding);
    assert!(
        matches!(reduction.kind, HirExpressionKind::Reduction { op: HirReductionOp::Param(name), .. } if name == w)
    );
    assert!(
        matches!(scan.kind, HirExpressionKind::Scan { op: HirReductionOp::Param(name), order: HirSortDirection::Ascending, .. } if name == w)
    );
    assert!(
        matches!(sort.kind, HirExpressionKind::Sort { direction: HirSortDirection::Param(name), .. } if name == w)
    );
    assert_eq!(
        operator_policy_exprs,
        vec![
            (reduction.id, Param(w)),
            (scan.id, Param(w)),
            (sort.id, Param(w)),
            (concrete_binding.id, Policy(sum)),
        ]
    );
    assert_eq!(forwarded_policy_param(w, &bindings), w);
    assert_eq!(forwarded_policy_param(sum, &bindings), sum);
}

#[test]
fn numeric_width_members_specialize_only_matching_parameters() {
    let mut interner = Interner::new();
    let max = interner.intern("MAX");
    let min = interner.intern("MIN");
    let unknown = interner.intern("OTHER");
    let mut types = TypeTable::default();
    let ty = types.primitive(radix_types::Primitive::Int);
    let field = |def, member| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(def),
                ty: Some(ty),
                span: Span::default(),
            }),
            member,
        ),
        ty: Some(ty),
        span: Span::default(),
    };
    let mut widths = FxHashMap::default();
    widths.insert(DefId(10), radix_types::NumericWidth::SignedBits(7));
    widths.insert(DefId(11), radix_types::NumericWidth::UnsignedBits(5));
    let mut next_hir = 2;
    let mut operator_policy_exprs = vec![];
    let mut conversions = vec![];
    let mut unmatched_policy_dispatches = vec![];
    let mut rewriter = InstanceRewriter {
        source_expr_ids: &mut FxHashMap::default(),
        type_map: &FxHashMap::default(),
        index_map: &FxHashMap::default(),
        policy_bindings: &[],
        size_values: &FxHashMap::default(),
        width_values: &widths,
        integer_envelopes: &FxHashMap::default(),
        allow_inf_envelope: true,
        expr_ranges: FxHashMap::default(),
        types: &mut types,
        interner: &mut interner,
        next_hir: &mut next_hir,
        conversion_policy_exprs: &mut conversions,
        operator_policy_exprs: &mut operator_policy_exprs,
        unmatched_policy_dispatches: &mut unmatched_policy_dispatches,
    };
    let mut signed = field(DefId(10), max);
    let mut negative = field(DefId(10), min);
    let mut unsigned = field(DefId(11), max);
    let mut other = field(DefId(12), max);
    let mut invalid = field(DefId(10), unknown);
    for expr in [
        &mut signed,
        &mut negative,
        &mut unsigned,
        &mut other,
        &mut invalid,
    ] {
        rewriter.visit_expr_mut(expr);
    }
    assert!(matches!(
        signed.kind,
        HirExpressionKind::Literal(HirLiteral::Int(63))
    ));
    assert!(
        matches!(negative.kind, HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, ref inner) if matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Int(64))))
    );
    assert!(matches!(
        unsigned.kind,
        HirExpressionKind::Literal(HirLiteral::Int(31))
    ));
    assert!(matches!(other.kind, HirExpressionKind::Field(..)));
    assert!(matches!(invalid.kind, HirExpressionKind::Field(..)));
}

#[test]
fn generic_policy_dispatch_and_predicates_fold_in_specialized_clones() {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_function};

    struct PolicyNodeCounter {
        dispatches: usize,
        tests: usize,
        ifs: usize,
        ints: Vec<u64>,
    }

    impl HirVisitor for PolicyNodeCounter {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::PolicyDispatch { .. } => self.dispatches += 1,
                HirExpressionKind::PolicyTest { .. } => self.tests += 1,
                HirExpressionKind::If { .. } => self.ifs += 1,
                HirExpressionKind::Literal(HirLiteral::Int(v)) => self.ints.push(*v),
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let source = r"
ordo Layout {
    interleaved,
    half
}

functio compute<via L ∈ Layout = interleaved>(signatus x) → signatus {
    sit signatus p ← L ≡ half ✓ (x + 100) ✗ (x + 200)
    sit bivalens flag ← L ≢ half
    varia signatus bonus ← 0
    si L ≡ half {
        bonus ← 300
    } secus {
        bonus ← 400
    }
    discerne L {
        casu half {
            redde p + bonus + 500
        }
        casu interleaved {
            si flag {
                redde p + bonus + 600
            }
            redde 700
        }
    }
}

incipit {
    sit signatus a ← compute(1)
    sit signatus b ← compute<via half>(2)
    nota a
    nota b
}
";
    let mut fixture = crate::test_support::analyze_source_la(source);
    assert!(
        fixture.result.is_ok(),
        "analysis diagnostics: {:?}",
        fixture.result.diagnostics
    );
    let mut hir = fixture.result.hir.take().expect("hir");
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types;
    let mut interner = fixture.interner;

    // Keep the template so we can verify both the untouched template and the folded clones.
    let report = specialize_requested_with_selector(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut interner,
        &[],
        SpecializationSelector::NumericHost,
        false,
    );
    assert_eq!(
        report.instance_defs.len(),
        2,
        "expected two clones (interleaved default + half), got {}",
        report.instance_defs.len()
    );

    // Template must remain untouched with its PolicyDispatch and PolicyTest nodes intact.
    let template = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func)
                if interner.resolve(func.name) == "compute" && !func.type_params.is_empty() =>
            {
                Some(func)
            }
            _ => None,
        })
        .expect("template function must remain intact");
    let mut template_counts = PolicyNodeCounter {
        dispatches: 0,
        tests: 0,
        ifs: 0,
        ints: Vec::new(),
    };
    walk_function(&mut template_counts, template);
    assert_eq!(template_counts.dispatches, 1);
    assert_eq!(template_counts.tests, 3);

    // Every specialized clone must contain zero PolicyDispatch and zero PolicyTest nodes,
    // and only the literals from its chosen arms (dead arms dropped).
    for (_, def_id) in &report.instance_defs {
        let clone = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(func) if item.def_id == *def_id => Some(func),
                _ => None,
            })
            .expect("specialized clone item");
        let name = interner.resolve(clone.name);
        let mut counts = PolicyNodeCounter {
            dispatches: 0,
            tests: 0,
            ifs: 0,
            ints: Vec::new(),
        };
        walk_function(&mut counts, clone);
        assert_eq!(
            counts.dispatches, 0,
            "clone {name} must contain zero PolicyDispatch nodes"
        );
        assert_eq!(
            counts.tests, 0,
            "clone {name} must contain zero PolicyTest nodes"
        );
        if name.ends_with("__half") {
            assert!(counts.ints.contains(&100), "{name}: {:?}", counts.ints);
            assert!(counts.ints.contains(&300), "{name}: {:?}", counts.ints);
            assert!(counts.ints.contains(&500), "{name}: {:?}", counts.ints);
            assert!(!counts.ints.contains(&200), "dead arm leaked in {name}");
            assert!(!counts.ints.contains(&400), "dead arm leaked in {name}");
            assert!(!counts.ints.contains(&600), "dead arm leaked in {name}");
            assert_eq!(counts.ifs, 0, "all policy ifs must fold away in {name}");
        } else if name.ends_with("__interleaved") {
            assert!(counts.ints.contains(&200), "{name}: {:?}", counts.ints);
            assert!(counts.ints.contains(&400), "{name}: {:?}", counts.ints);
            assert!(counts.ints.contains(&600), "{name}: {:?}", counts.ints);
            assert!(!counts.ints.contains(&100), "dead arm leaked in {name}");
            assert!(!counts.ints.contains(&300), "dead arm leaked in {name}");
            assert!(!counts.ints.contains(&500), "dead arm leaked in {name}");
        } else {
            panic!("unexpected clone name: {name}");
        }
    }
}

#[test]
fn unmatched_policy_dispatch_fails_closed_without_synthesizing_empty_block() {
    use radix_hir::{HirPolicyDispatchArm, HirPolicyPattern};
    use radix_types::GenericPolicyArg::Policy;

    let mut interner = Interner::new();
    let param = interner.intern("P");
    let arm_member = interner.intern("half");
    let foreign_witness = interner.intern("interleaved");
    let mut types = TypeTable::default();
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let dispatch_span = Span::new(10, 42);
    let mut dispatch = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::PolicyDispatch {
            param,
            param_span: Span::new(19, 20),
            arms: vec![HirPolicyDispatchArm {
                pattern: HirPolicyPattern::Member(arm_member),
                body: HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(100)),
                    ty: Some(int_ty),
                    span: Span::new(32, 35),
                },
                is_default: false,
                span: Span::new(22, 36),
            }],
            exhaustive: false,
        },
        ty: Some(int_ty),
        span: dispatch_span,
    };
    let bindings = [(param, Policy(foreign_witness))];
    let mut next_hir = 10;
    let mut conversion_policy_exprs = Vec::new();
    let mut operator_policy_exprs = Vec::new();
    let mut unmatched_policy_dispatches = Vec::new();
    let mut rewriter = InstanceRewriter {
        source_expr_ids: &mut FxHashMap::default(),
        type_map: &FxHashMap::default(),
        index_map: &FxHashMap::default(),
        policy_bindings: &bindings,
        size_values: &FxHashMap::default(),
        width_values: &FxHashMap::default(),
        integer_envelopes: &FxHashMap::default(),
        allow_inf_envelope: true,
        expr_ranges: FxHashMap::default(),
        types: &mut types,
        interner: &mut interner,
        next_hir: &mut next_hir,
        conversion_policy_exprs: &mut conversion_policy_exprs,
        operator_policy_exprs: &mut operator_policy_exprs,
        unmatched_policy_dispatches: &mut unmatched_policy_dispatches,
    };
    rewriter.visit_expr_mut(&mut dispatch);

    assert_eq!(unmatched_policy_dispatches, vec![dispatch_span]);
    assert!(
        matches!(dispatch.kind, HirExpressionKind::PolicyDispatch { .. }),
        "unmatched dispatch must stay a PolicyDispatch rather than folding to an empty block, got {:?}",
        dispatch.kind
    );
    let report = AirSpecializationReport {
        unmatched_policy_dispatches,
        ..AirSpecializationReport::default()
    };
    let errors = report.unmatched_policy_dispatch_errors();
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain)
    );
    assert_eq!(errors[0].span, dispatch_span);
}

#[test]
fn localized_direction_policy_predicates_and_dispatches_fold_to_member_values() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use radix_hir::visit::{HirVisitor, walk_expr, walk_function};

    struct FoldedFacts {
        ints: Vec<u64>,
        policy_nodes: usize,
    }

    impl HirVisitor for FoldedFacts {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Literal(HirLiteral::Int(value)) => self.ints.push(*value),
                HirExpressionKind::PolicyDispatch { .. } | HirExpressionKind::PolicyTest { .. } => {
                    self.policy_nodes += 1;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    fn facts(interner: &Interner, function: &HirFunction) -> FoldedFacts {
        let mut facts = FoldedFacts {
            ints: Vec::new(),
            policy_nodes: 0,
        };
        walk_function(&mut facts, function);
        assert_eq!(
            facts.policy_nodes,
            0,
            "{} must fold every policy node",
            interner.resolve(function.name)
        );
        facts
    }

    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load en pack");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let mut fixture = crate::test_support::analyze_source_with_config(
        r#"
fn adjust<via Dir ∈ [asc, desc] = asc>(signed x) → signed {
    let signed sign ← Dir ≡ asc ✓ 1 ✗ -1
    mut signed bonus ← 0

    if Dir ≢ asc {
        bonus ← 10
    }

    return x * sign + bonus
}

fn forward_asc<via Sub ∈ [asc]>(signed x) → signed {
    return adjust<via Sub>(x)
}

fn route<via Dir ∈ [asc, desc] = desc>(signed x) → signed {
    match Dir {
        case asc {
            return x + 1
        }
        case desc {
            return x + 2
        }
    }
}

main {
    print adjust(4)
    print adjust<via desc>(4)
    print forward_asc<via asc>(9)
    print route(0)
    print route<via asc>(0)
}
"#,
        config,
    );
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
    let mut hir = fixture.result.hir.take().expect("hir");
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types;
    let mut interner = fixture.interner;
    specialize_numeric_hosts(&mut hir, &mut lanes, &mut types, &mut interner);

    let clone = |name: &str| {
        hir.items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(function) if interner.resolve(function.name) == name => {
                    Some(function)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing specialized clone {name}"))
    };

    let ascending = facts(&interner, clone("adjust__asc"));
    assert_eq!(ascending.ints, vec![1, 0], "ascending adjust literals");
    let descending = facts(&interner, clone("adjust__desc"));
    assert_eq!(
        descending.ints,
        vec![1, 0, 10],
        "descending adjust keeps the penalty arm"
    );
    let route_ascending = facts(&interner, clone("route__asc"));
    assert_eq!(route_ascending.ints, vec![1], "ascending dispatch arm");
    let route_descending = facts(&interner, clone("route__desc"));
    assert_eq!(route_descending.ints, vec![2], "descending dispatch arm");
}

#[test]
fn operator_policy_specialization_rewrites_reduce_scan_and_sort_heads_and_rejects_mismatches() {
    use radix_hir::{HirReductionOp, HirSortDirection};

    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load en pack");
    let mut en_config = crate::PassConfig::for_target(Target::MirClif);
    en_config.locale_pack = Some(pack.clone());
    let pack = Some(pack);

    let mut fixture = crate::test_support::analyze_source_with_config(
        r#"
class Item {
    let signed score
}

fn reduce_rows<size R, size C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    return reduce via Op from x at [r, c] per r let v { return v }
}

fn sort_by_score<via Dir>(list<Item> items) → list<Item> {
    return sort via Dir from items let x { return x.score }
}

@ public
kernel scan_vals<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    return scan via Op from xs at [i] order asc thread lane let v { return v }
}

main {
    let tensor<f32, [2, 3]> m ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    let list<Item> items ← [Item { score ← 2 }, Item { score ← 1 }]
    print reduce_rows<via sum>(m)
    print sort_by_score<via desc>(items)
    print scan_vals<via sum>(xs)
}
"#,
        en_config,
    );
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
    let mut hir = fixture.result.hir.take().expect("hir");
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types;
    let mut interner = fixture.interner;
    let report = specialize_numeric_hosts(&mut hir, &mut lanes, &mut types, &mut interner);
    let errors = crate::passes::numeric_specialize::validate_specialized_operator_policies(
        &mut hir,
        &report,
        &mut types,
        &interner,
        pack.as_ref(),
    );
    assert!(
        errors.is_empty(),
        "unexpected validation errors: {errors:?}"
    );

    struct ConcreteHeadChecker {
        reduce_ops: Vec<HirReductionOp>,
        scan_ops: Vec<HirReductionOp>,
        sort_dirs: Vec<HirSortDirection>,
    }
    impl radix_hir::visit::HirVisitor for ConcreteHeadChecker {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Reduction { op, .. } => self.reduce_ops.push(*op),
                HirExpressionKind::Scan { op, .. } => self.scan_ops.push(*op),
                HirExpressionKind::Sort { direction, .. } => self.sort_dirs.push(*direction),
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let instance_defs: FxHashSet<DefId> = report.instance_defs.iter().map(|(_, id)| *id).collect();
    let mut checker = ConcreteHeadChecker {
        reduce_ops: Vec::new(),
        scan_ops: Vec::new(),
        sort_dirs: Vec::new(),
    };
    for item in &hir.items {
        if instance_defs.contains(&item.def_id)
            && let HirItemKind::Function(function) = &item.kind
        {
            radix_hir::visit::HirVisitor::visit_function(&mut checker, function);
        }
    }
    assert_eq!(checker.reduce_ops, vec![HirReductionOp::Sum]);
    assert_eq!(checker.scan_ops, vec![HirReductionOp::Sum]);
    assert_eq!(checker.sort_dirs, vec![HirSortDirection::Descending]);
}

#[test]
fn retarget_uses_call_identity_when_spans_coincide() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio value(i32 x) → i32 { redde x }
incipit {
    sit i32 a ← value(1)
    sit i32 b ← value(2)
}
"#,
        Target::MirWasm,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.hir.as_mut().expect("typed HIR");
    let calls = collect_calls(hir);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].callee, calls[1].callee);
    assert_ne!(calls[0].call_id, calls[1].call_id);

    struct CollapseSpans;
    impl HirVisitorMut for CollapseSpans {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            expr.span = Span::new(0, 0);
            walk_expr_mut(self, expr);
        }
    }
    CollapseSpans.visit_program_mut(hir);
    let replacement = DefId(u32::MAX);
    retarget_call(hir, replacement, replacement, calls[0].call_id, None);
    retarget_call(
        hir,
        calls[0].callee,
        replacement,
        calls[0].call_id,
        Some(replacement),
    );
    assert_eq!(collect_calls(hir)[0].callee, calls[0].callee);
    retarget_call(hir, calls[0].callee, replacement, calls[0].call_id, None);
    let after = collect_calls(hir);
    assert_eq!(after[0].callee, replacement);
    assert_eq!(after[1].callee, calls[1].callee);
}

#[test]
fn specialization_uses_ids_for_colliding_nested_call_spans() {
    let mut fixture = analyze_source_for_target_la(
        r#"
@ radix lane "air"
functio inner<magnitudo N>(tensor<f32, [N]> x) → f32 { redde 0.0 }
@ radix lane "air"
functio outer<magnitudo N>(tensor<f32, [N]> x) → f32 {
    sit tensor<f32, [4]> fixed ← vacua
    sit f32 ignored ← inner(fixed)
    redde inner(x)
}
incipit {
    sit tensor<f32, [8]> a ← vacua
    sit tensor<f32, [64]> b ← vacua
    sit f32 x ← outer(a)
    sit f32 y ← outer(b)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let result = &mut fixture.result;
    let hir = result.hir.as_mut().expect("typed HIR");
    struct CollapseSpans;
    impl HirVisitorMut for CollapseSpans {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            expr.span = Span::new(0, 0);
            walk_expr_mut(self, expr);
        }
    }
    CollapseSpans.visit_program_mut(hir);
    for row in &mut result.types.resolved_generic_calls {
        row.call_span = Span::new(0, 0);
    }
    let report = specialize(
        hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
    );
    assert_eq!(
        report.instance_defs.len(),
        7,
        "two outer instances and five inner instances"
    );
    let inner = hir
        .items
        .iter()
        .find(|item| match &item.kind {
            HirItemKind::Function(f) => {
                fixture.interner.resolve(f.name) == "inner" && !f.type_params.is_empty()
            }
            _ => false,
        })
        .unwrap()
        .def_id;
    let outer = hir
        .items
        .iter()
        .find(|item| match &item.kind {
            HirItemKind::Function(f) => {
                fixture.interner.resolve(f.name) == "outer" && !f.type_params.is_empty()
            }
            _ => false,
        })
        .unwrap()
        .def_id;
    let mut outer_instances = Vec::new();
    for (key, outer_id) in report
        .instance_defs
        .iter()
        .filter(|(key, _)| key.template == outer)
    {
        let inner_id = report
            .instance_defs
            .iter()
            .find(|(inner_key, _)| {
                inner_key.template == inner && inner_key.witnesses == key.witnesses
            })
            .expect("matching inner instance")
            .1;
        let function = hir
            .items
            .iter()
            .find_map(|item| {
                if item.def_id != *outer_id {
                    return None;
                }
                match &item.kind {
                    HirItemKind::Function(f) => Some(f),
                    _ => None,
                }
            })
            .unwrap();
        let mut collector = CallCollector::default();
        collector.visit_block(function.body.as_ref().unwrap());
        assert_eq!(collector.calls.len(), 2);
        assert_eq!(collector.calls[1].callee, inner_id);
        assert_ne!(collector.calls[0].callee, inner_id);
        outer_instances.push(*outer_id);
    }
    assert_eq!(outer_instances.len(), 2);
    let mut entry_calls = CallCollector::default();
    entry_calls.visit_block(hir.entry.as_ref().unwrap());
    assert_eq!(entry_calls.calls.len(), 2);
    assert_ne!(entry_calls.calls[0].callee, entry_calls.calls[1].callee);
    assert!(
        entry_calls
            .calls
            .iter()
            .all(|site| outer_instances.contains(&site.callee))
    );
}

#[test]
fn specialization_absorbs_bottom_in_union_results() {
    let mut fixture = crate::test_support::analyze_source_la(
        r#"@ radix lane "air"
functio value<T>(signatus x) → T ∪ signatus { redde x }
incipit { sit _ x ← value<numquam>(1) nota x }"#,
    );
    assert!(fixture.result.is_ok(), "{:?}", fixture.result.diagnostics);
    let mut hir = fixture.result.hir.take().unwrap();
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types;
    let mut interner = fixture.interner;
    let report = specialize_requested_with_selector(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut interner,
        &[],
        SpecializationSelector::AirLane,
        false,
    );
    assert_eq!(report.instance_defs.len(), 1);
    let instance = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if item.def_id == report.instance_defs[0].1 => Some(f),
            _ => None,
        })
        .unwrap();
    assert!(types.equals(
        instance.ret_ty.unwrap(),
        types.primitive(crate::Primitive::Int)
    ));
}

#[test]
fn specialization_canonicalizes_empty_promise_error() {
    let mut fixture = crate::test_support::analyze_source_la(
        r#"@ radix lane "air"
functio identity<E>(fiet<signatus ⇥ E> p) → fiet<signatus ⇥ E> { redde p }
functio caller(fiet<signatus> p) → fiet<signatus> { redde identity<numquam>(p) }"#,
    );
    assert!(fixture.result.is_ok(), "{:?}", fixture.result.diagnostics);
    let mut hir = fixture.result.hir.take().unwrap();
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types;
    let mut interner = fixture.interner;
    let report = specialize_requested_with_selector(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut interner,
        &[],
        SpecializationSelector::AirLane,
        false,
    );
    assert_eq!(report.instance_defs.len(), 1);
    let instance = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if item.def_id == report.instance_defs[0].1 => Some(f),
            _ => None,
        })
        .unwrap();
    let ret = instance.ret_ty.unwrap();
    assert!(
        matches!(types.get(ret), Type::Promise(_)),
        "{:?}",
        types.get(ret)
    );
}

#[test]
fn specialized_saved_primal_preserves_forward_saved_request() {
    let source = r#"
@ radix { lane = "air", backward = "scale_backward", forward_saved = "scale_forward_saved", saves_type = "ScaleSaves" }
functio scale<magnitudo N>(tensor<f32, [N]> x) → f32 {
    redde x.summa()
}
functio main(tensor<f32, [4]> x) → f32 {
    redde scale(x)
}
"#;
    let unit = analyze_source_for_target_la(source, Target::MirWasm);
    assert!(unit.success(), "diagnostics: {:?}", unit.diagnostics);
    let specialized_saved = unit
        .radix_lanes
        .iter_backward()
        .filter_map(|(_, b)| b.forward_saved.as_ref())
        .collect::<Vec<_>>();
    assert!(
        specialized_saved.len() >= 2,
        "expected template and specialized instance to both carry forward_saved, got {}",
        specialized_saved.len()
    );
    let first = specialized_saved[0];
    let second = specialized_saved[1];
    assert_ne!(
        first.companion_def_id, second.companion_def_id,
        "specialized instance must allocate a fresh forward_saved DefId"
    );
    assert_ne!(
        first.saves_def_id, second.saves_def_id,
        "specialized instance must allocate a fresh saves_def_id"
    );
}
