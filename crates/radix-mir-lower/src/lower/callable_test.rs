use super::*;
use radix_hir::HirId;

const SIZE_BINDING: DefId = DefId(11);
const VALUE_BINDING: DefId = DefId(12);
const SIZE_NAME: Symbol = Symbol(1);
const VALUE_NAME: Symbol = Symbol(2);

#[test]
fn point_typed_closures_cannot_lower_as_ordinary_closures_or_callbacks() {
    use radix_types::SpaceRef;

    let mut types = TypeTable::new();
    let named = types.point(SpaceRef::Named(DefId(90)));
    let inline = types.point(SpaceRef::Mapping {
        domain: Box::new(SpaceRef::Named(DefId(91))),
        codomain: Box::new(SpaceRef::Named(DefId(92))),
    });
    let alias = types.intern(Type::Alias(DefId(93), inline));
    let ret = types.primitive(Primitive::Int);
    let applied = types.intern(Type::Applied(alias, vec![AppliedArg::Type(ret)]));
    for ty in [named, inline, alias, applied] {
        let body = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(ret), span: Span::default() };
        let closure = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body.clone())),
            ty: Some(ty),
            span: Span::default(),
        };
        let mut ordinary = FunctionBuilder::new(&types);
        assert!(
            ordinary
                .lower_clausura_expr(&[], None, None, &body, &closure)
                .is_none()
        );
        assert!(!ordinary.errors.is_empty(), "malformed point closure must be diagnosed");
        let mut callback = FunctionBuilder::new(&types);
        assert!(
            callback
                .lower_closure_function(&closure, MirType::semantic(ret))
                .is_none()
        );
        assert_eq!(
            callback.errors[0].issue,
            "unsupported_mir_lowering_closure_backed_mapping_points_not_yet"
        );
    }
    let parameter = types.intern(Type::Param(Symbol(3)));
    let generic_alias = types.intern(Type::Alias(DefId(94), parameter));
    let unresolved = types.intern(Type::Applied(generic_alias, vec![AppliedArg::Type(inline)]));
    let body = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(ret), span: Span::default() };
    let closure = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body.clone())),
        ty: Some(unresolved),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    assert!(
        builder
            .lower_clausura_expr(&[], None, None, &body, &closure)
            .is_none()
    );
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_unresolved_applied_closure_type_not_yet"
    );
}

#[test]
fn mapping_closure_is_refused_for_device_lowering() {
    use radix_types::SpaceRef;

    let mut types = TypeTable::new();
    let space = SpaceRef::Mapping {
        domain: Box::new(SpaceRef::Named(DefId(91))),
        codomain: Box::new(SpaceRef::Named(DefId(92))),
    };
    let point = types.point(space);
    let body = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(point), span: Span::default() };
    let closure = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body.clone())),
        ty: Some(point),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Device;
    builder.device.role = Some(MirDeviceRole::Kernel);
    assert!(
        builder
            .lower_clausura_expr(&[], None, None, &body, &closure)
            .is_none()
    );
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_device_closure_backed_mapping_not_yet"
    );
}

#[test]
fn mapping_closure_rechecks_effectful_body_before_lowering() {
    use radix_types::SpaceRef;

    let mut types = TypeTable::new();
    let domain = SpaceRef::Named(DefId(91));
    let point = types.point(domain.clone());
    let mapping = types.point(SpaceRef::Mapping { domain: Box::new(domain.clone()), codomain: Box::new(domain) });
    let param = radix_hir::HirParam {
        def_id: DefId(92),
        name: Symbol(1),
        ty: point,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: Span::default(),
    };
    let callee =
        HirExpression { id: HirId(2), kind: HirExpressionKind::Path(DefId(93)), ty: None, span: Span::default() };
    let body = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::new(), None),
        ty: Some(point),
        span: Span::default(),
    };
    let closure = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Closure(vec![param.clone()], None, None, Box::new(body.clone())),
        ty: Some(mapping),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    assert!(
        builder
            .lower_clausura_expr(&[param], None, None, &body, &closure)
            .is_none()
    );
    assert!(builder.errors[0].message.contains("admission proof failed"));
}

#[test]
fn closure_environment_captures_runtime_size_carried_by_generic_value() {
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Int);
    let structure = types.intern(Type::Struct(DefId(90)));
    let runtime_size = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(SIZE_BINDING)));
    let value_ty = types.intern(Type::Applied(structure, vec![AppliedArg::Size(runtime_size)]));

    let mut parent = FunctionBuilder::new(&types);
    parent.storage.locals.push(MirLocalDecl {
        id: MirLocalId(0),
        name: Some(SIZE_NAME),
        ty: MirType::semantic(scalar),
        mutable: false,
        span: Span::default(),
    });
    parent.storage.locals.push(MirLocalDecl {
        id: MirLocalId(1),
        name: Some(VALUE_NAME),
        ty: MirType::semantic(value_ty),
        mutable: false,
        span: Span::default(),
    });
    parent.bindings.insert(
        SIZE_BINDING,
        LocalBinding { local: MirLocalId(0), ty: MirType::semantic(scalar) },
    );
    parent.bindings.insert(
        VALUE_BINDING,
        LocalBinding { local: MirLocalId(1), ty: MirType::semantic(value_ty) },
    );

    let body = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(VALUE_BINDING),
        ty: Some(value_ty),
        span: Span::default(),
    };
    let captures = parent.collect_closure_captures(&[], &body);
    assert_eq!(
        captures
            .iter()
            .map(|capture| capture.source)
            .collect::<Vec<_>>(),
        [VALUE_BINDING, SIZE_BINDING]
    );
    assert_eq!(captures[1].source_place, MirPlace::local(MirLocalId(0)));

    // Run the normal closure-body setup so the companion size becomes a field of the same
    // environment that carries the generic value, with a corresponding captured-binding entry.
    let function = parent
        .lower_closure_from_parts(
            &[],
            None,
            None,
            &body,
            MirType::semantic(value_ty),
            None,
            &captures,
            Span::default(),
        )
        .expect("closure body with a captured size should lower");
    let environment = parent
        .closures
        .environments
        .iter()
        .find(|environment| environment.function == function)
        .expect("closure environment should be emitted");
    assert_eq!(
        environment
            .captures
            .iter()
            .map(|capture| capture.source)
            .collect::<Vec<_>>(),
        [VALUE_BINDING, SIZE_BINDING,]
    );
}

#[test]
fn runtime_scalar_size_in_tensor_shape_is_found_for_closure_capture() {
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(SIZE_BINDING)));
    let tensor = types.intern(Type::Tensor(scalar, shape));
    let bindings = runtime_scalar_bindings_in_type(&types, tensor);
    assert_eq!(bindings, [SIZE_BINDING]);

    // The traversal recognizes shape sources nested under wrappers and avoids repeated index DAGs.
    let wrapped = types.array(tensor);
    assert_eq!(runtime_scalar_bindings_in_type(&types, wrapped), [SIZE_BINDING]);
}
