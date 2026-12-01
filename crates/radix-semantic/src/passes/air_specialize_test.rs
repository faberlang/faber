use super::*;
use crate::test_support::analyze_source_for_target_la;
use radix_target::Target;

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
        4,
        "two templates plus two concrete instances"
    );
    assert_eq!(
        functions
            .iter()
            .filter(|function| function.type_params.is_empty())
            .count(),
        2,
        "outer and its inferred inner call each get a concrete instance"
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
functio pair<via A, via B>(numerus x) → numerus {
    redde x
}

functio swap<via A, via B>(numerus x) → numerus {
    redde pair<via B, via A>(x)
}

functio outer<via V>(numerus x) → numerus {
    redde swap<via V, via maxima>(x)
}

incipit {
    sit numerus a ← outer<via summa>(1)
    sit numerus b ← outer<via summa>(2)
    sit numerus c ← outer<via minima>(3)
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
        specialized_names.iter().any(|name| name == "outer__summa"),
        "expected outer__summa in {specialized_names:?}"
    );
    assert!(
        specialized_names.iter().any(|name| name == "outer__minima"),
        "expected outer__minima in {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "swap__summa__maxima"),
        "expected swap__summa__maxima in {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "pair__maxima__summa"),
        "expected simultaneous swap pair__maxima__summa in {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "pair__maxima__minima"),
        "expected simultaneous swap pair__maxima__minima in {specialized_names:?}"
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
    let literal = || HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: None,
        span: Span::default(),
    };
    let mut conversion = HirExpression {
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
    let mut rewriter = InstanceRewriter {
        type_map: &FxHashMap::default(),
        index_map: &FxHashMap::default(),
        policy_bindings: &bindings,
        size_values: &FxHashMap::default(),
        width_values: &FxHashMap::default(),
        integer_envelopes: &FxHashMap::default(),
        types: &mut types,
        interner: &mut interner,
        next_hir: &mut next_hir,
        conversion_policy_exprs: &mut conversion_policy_exprs,
        operator_policy_exprs: &mut operator_policy_exprs,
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
            filum: false,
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
            group_domain: None,
            order: HirSortDirection::Ascending,
            binding: (DefId(0), v),
            body: HirBlock {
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
    let mut rewriter = InstanceRewriter {
        type_map: &FxHashMap::default(),
        index_map: &FxHashMap::default(),
        policy_bindings: &bindings,
        size_values: &FxHashMap::default(),
        width_values: &FxHashMap::default(),
        integer_envelopes: &FxHashMap::default(),
        types: &mut types,
        interner: &mut interner,
        next_hir: &mut next_hir,
        conversion_policy_exprs: &mut conversion_policy_exprs,
        operator_policy_exprs: &mut operator_policy_exprs,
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
    let mut rewriter = InstanceRewriter {
        type_map: &FxHashMap::default(),
        index_map: &FxHashMap::default(),
        policy_bindings: &[],
        size_values: &FxHashMap::default(),
        width_values: &widths,
        integer_envelopes: &FxHashMap::default(),
        types: &mut types,
        interner: &mut interner,
        next_hir: &mut next_hir,
        conversion_policy_exprs: &mut conversions,
        operator_policy_exprs: &mut operator_policy_exprs,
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
