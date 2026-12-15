use super::*;

#[test]
fn indexed_record_root_alias_is_refused() {
    let root = AirValueId(1);
    let alias = AirValueId(2);
    let result = AirValueId(3);
    let span = Span::default();
    let ty = TypeId(0);
    let bindings = vec![
        AirBinding {
            value: alias,
            expr: AirExpr::Copy(root),
            ty,
            span,
            role: AirOriginRole::Primal,
        },
        AirBinding {
            value: result,
            expr: AirExpr::Index {
                object: AirValueId(4),
                index: alias,
            },
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    ];
    let errors = record_field_origins(&bindings, result, root).unwrap_err();
    assert!(matches!(
        errors.as_slice(),
        [ReverseAdError::ExpressionUnsupported {
            issue: "reverse_ad_record_root_use_unsupported",
            ..
        }]
    ));
}

#[test]
fn index_checks_both_operands_for_record_root() {
    let root = AirValueId(1);
    let other = AirValueId(2);
    let targets = FxHashSet::from_iter([root]);
    assert!(expr_uses_any_value(
        &AirExpr::Index {
            object: other,
            index: root
        },
        &targets,
    ));
    assert!(expr_uses_any_value(
        &AirExpr::Index {
            object: root,
            index: other
        },
        &targets,
    ));
    assert!(!expr_uses_any_value(
        &AirExpr::Index {
            object: other,
            index: other
        },
        &targets,
    ));
}

#[test]
fn nested_control_flow_cannot_hide_record_root_use() {
    let root = AirValueId(1);
    let alias = AirValueId(2);
    let span = Span::default();
    let ty = TypeId(0);
    let block = |result| Box::new(AirBlock::new(vec![], Some(result), span));
    let expressions = [
        AirExpr::Block(block(alias)),
        AirExpr::If {
            cond: AirValueId(8),
            then_block: block(AirValueId(9)),
            else_block: Some(block(alias)),
        },
        AirExpr::Match {
            scrutinees: vec![AirValueId(8)],
            arms: vec![crate::AirMatchArm {
                patterns: vec![],
                body: *block(alias),
                span,
            }],
        },
    ];
    for expr in expressions {
        let bindings = vec![
            AirBinding {
                value: alias,
                expr: AirExpr::Copy(root),
                ty,
                span,
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(3),
                expr,
                ty,
                span,
                role: AirOriginRole::Primal,
            },
        ];
        let errors = record_field_origins(&bindings, AirValueId(3), root).unwrap_err();
        assert!(matches!(
            errors.as_slice(),
            [ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_record_root_use_unsupported",
                ..
            }]
        ));
    }
    let nested_use = AirBlock::new(
        vec![AirBinding {
            value: AirValueId(7),
            expr: AirExpr::Tuple(vec![alias]),
            ty,
            span,
            role: AirOriginRole::Primal,
        }],
        Some(AirValueId(9)),
        span,
    );
    assert!(expr_uses_any_value(
        &AirExpr::Block(Box::new(nested_use)),
        &FxHashSet::from_iter([alias]),
    ));
    assert!(!expr_uses_any_value(
        &AirExpr::Block(block(AirValueId(9))),
        &FxHashSet::from_iter([root, alias]),
    ));
}

#[test]
fn build_record_gradient_peels_aliases_on_gradient_ty_and_nested_fields() {
    let mut interner = radix_lexer::Interner::new();
    let enc = interner.intern("enc");
    let w = interner.intern("w");
    let step = interner.intern("step");
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let int_ty = types.primitive(Primitive::Int);

    // Both source and gradient carry nested `Type::Alias` wrappers.
    let weights_body = types.record([(w, tensor_ty)]);
    let weights_alias = types.intern(Type::Alias(DefId(1), weights_body));
    let model_body = types.record([(enc, weights_alias), (step, int_ty)]);
    let model_alias = types.intern(Type::Alias(DefId(2), model_body));

    let plan = GradientPlan {
        selected: vec![vec![enc, w]],
        frozen: Vec::new(),
        forwarded: vec![vec![step]],
    };
    let mut cotangents = FxHashMap::default();
    let grad_w = AirValueId(99);
    cotangents.insert(vec![enc, w], grad_w);

    let mut body = Vec::new();
    let mut names = crate::AirNameAllocator::new();
    let root_value = names.value();
    let scaffold_role = AirOriginRole::Vjp {
        primal_fn: AirFunctionId(17),
        primal_bind: AirValueId(42),
    };
    let built = build_record_gradient(
        model_alias,
        root_value,
        model_alias,
        &plan,
        &cotangents,
        &mut body,
        &mut names,
        &types,
        Span::default(),
        scaffold_role,
        &mut Vec::new(),
    )
    .expect("aliased source and gradient record types must expand recursively");

    assert!(
        body.iter().any(|binding| binding.value == built
            && matches!(binding.expr, AirExpr::Record { ref fields } if fields.len() == 2)),
        "expected outer record construction binding for {built:?}"
    );
    assert!(
        body.iter().all(|binding| binding.role == scaffold_role),
        "every synthetic gradient-assembly binding must carry the VJP scaffold role"
    );
}

#[test]
fn build_record_gradient_stamps_vjp_scaffold_role_on_disconnected_and_nested_nodes() {
    let mut interner = radix_lexer::Interner::new();
    let inner = interner.intern("inner");
    let live = interner.intern("live");
    let disconnected = interner.intern("disconnected");
    let frozen = interner.intern("frozen");
    let step = interner.intern("step");
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let int_ty = types.primitive(Primitive::Int);
    let none_ty = types.primitive(Primitive::None);

    let inner_source_ty = types.record([
        (live, tensor_ty),
        (disconnected, tensor_ty),
        (frozen, tensor_ty),
    ]);
    let inner_grad_ty = types.record([
        (live, tensor_ty),
        (disconnected, tensor_ty),
        (frozen, none_ty),
    ]);
    let outer_source_ty = types.record([(inner, inner_source_ty), (step, int_ty)]);
    let outer_grad_ty = types.record([(inner, inner_grad_ty), (step, int_ty)]);

    let plan = GradientPlan {
        selected: vec![vec![inner, live], vec![inner, disconnected]],
        frozen: vec![vec![inner, frozen]],
        forwarded: vec![vec![step]],
    };
    let mut cotangents = FxHashMap::default();
    let grad_live = AirValueId(500);
    cotangents.insert(vec![inner, live], grad_live);

    let mut body = Vec::new();
    let mut names = crate::AirNameAllocator::new();
    let root_value = names.value();
    let scaffold_role = AirOriginRole::Vjp {
        primal_fn: AirFunctionId(23),
        primal_bind: AirValueId(108),
    };
    let outer_val = build_record_gradient(
        outer_source_ty,
        root_value,
        outer_grad_ty,
        &plan,
        &cotangents,
        &mut body,
        &mut names,
        &types,
        Span::default(),
        scaffold_role,
        &mut Vec::new(),
    )
    .expect("nested record gradient assembly should succeed");

    assert!(!body.is_empty());
    assert!(
        body.iter().all(|binding| binding.role == scaffold_role),
        "all record assembly bindings (Field, zero, Fill, Nil, nested/outer Record) must carry Vjp scaffold role"
    );

    let zero_binding = body
        .iter()
        .find(|b| matches!(b.expr, AirExpr::Literal(AirLiteral::Float(v)) if v == 0.0))
        .expect("disconnected leaf must emit zero literal");
    assert_eq!(zero_binding.role, scaffold_role);

    let fill_binding = body
        .iter()
        .find(|b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Fill, args } if args.get(1) == Some(&zero_binding.value)))
        .expect("disconnected leaf must emit Fill using zero literal");
    assert_eq!(fill_binding.role, scaffold_role);

    let outer_record = body
        .iter()
        .find(|b| b.value == outer_val)
        .expect("outer record binding missing");
    assert_eq!(outer_record.role, scaffold_role);
    let AirExpr::Record {
        fields: outer_fields,
    } = &outer_record.expr
    else {
        panic!("expected outer Record, got {:?}", outer_record.expr);
    };
    let inner_field = outer_fields.iter().find(|f| f.name == inner).unwrap();
    let inner_record = body
        .iter()
        .find(|b| b.value == inner_field.value)
        .expect("nested record binding missing");
    assert_eq!(inner_record.role, scaffold_role);
    let AirExpr::Record {
        fields: inner_fields,
    } = &inner_record.expr
    else {
        panic!("expected inner Record, got {:?}", inner_record.expr);
    };
    assert_eq!(
        inner_fields.iter().find(|f| f.name == live).unwrap().value,
        grad_live
    );
    assert_eq!(
        inner_fields
            .iter()
            .find(|f| f.name == disconnected)
            .unwrap()
            .value,
        fill_binding.value
    );
}

#[test]
fn accumulate_record_field_cotangents_uses_inverse_replay_map_or_scaffold_fallback() {
    let mut interner = radix_lexer::Interner::new();
    let w = interner.intern("w");
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let record_ty = types.record([(w, tensor_ty)]);

    let schema = radix_types::record_projection::RecordLeafSchema::extract(
        DefId(70),
        record_ty,
        &types,
        &interner,
    )
    .expect("schema extractable");
    let projection = schema.select(&[vec![w]], &types).expect("w selectable");

    let replayed = vec![
        AirBinding {
            value: AirValueId(10),
            expr: AirExpr::Field {
                object: AirValueId(0),
                field: AirFieldKey::Name(w),
            },
            ty: tensor_ty,
            span: Span::default(),
            role: AirOriginRole::Primal,
        },
        AirBinding {
            value: AirValueId(11),
            expr: AirExpr::Field {
                object: AirValueId(0),
                field: AirFieldKey::Name(w),
            },
            ty: tensor_ty,
            span: Span::default(),
            role: AirOriginRole::Primal,
        },
        AirBinding {
            value: AirValueId(12),
            expr: AirExpr::Field {
                object: AirValueId(0),
                field: AirFieldKey::Name(w),
            },
            ty: tensor_ty,
            span: Span::default(),
            role: AirOriginRole::Primal,
        },
    ];
    let origins = FxHashMap::from_iter([
        (AirValueId(10), vec![w]),
        (AirValueId(11), vec![w]),
        (AirValueId(12), vec![w]),
    ]);
    let cotangents = FxHashMap::from_iter([
        (AirValueId(10), AirValueId(20)),
        (AirValueId(11), AirValueId(21)),
        (AirValueId(12), AirValueId(22)),
    ]);
    // 10 and 11 map to primal bindings 101 and 102; 12 is replay-only (no remap entry).
    let replay_to_primal = FxHashMap::from_iter([
        (AirValueId(10), AirValueId(101)),
        (AirValueId(11), AirValueId(102)),
    ]);
    let primal_fn = AirFunctionId(31);
    let scaffold_role = AirOriginRole::Vjp {
        primal_fn,
        primal_bind: AirValueId(199),
    };
    let mut body = Vec::new();
    let mut names = crate::AirNameAllocator::new();
    let by_path = accumulate_record_field_cotangents(
        &projection,
        &origins,
        &replayed,
        &cotangents,
        &replay_to_primal,
        primal_fn,
        scaffold_role,
        &mut body,
        &mut names,
    );

    assert_eq!(body.len(), 2);
    assert_eq!(
        body[0].role,
        AirOriginRole::Vjp {
            primal_fn,
            primal_bind: AirValueId(102),
        },
        "mapped repeated field contribution must stamp the mapped primal binding, not the replay handle"
    );
    assert_eq!(
        body[1].role, scaffold_role,
        "unmapped replay-only contribution must fall back to the scaffold role, never a replay handle"
    );
    assert_eq!(by_path.get(&vec![w]).copied(), Some(body[1].value));
}
