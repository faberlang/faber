use super::*;
use radix_hir::HirId;

const SIZE_BINDING: DefId = DefId(11);
const VALUE_BINDING: DefId = DefId(12);
const SIZE_NAME: Symbol = Symbol(1);
const VALUE_NAME: Symbol = Symbol(2);

#[test]
fn closure_environment_captures_runtime_size_carried_by_generic_value() {
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Numerus);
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
    let scalar = types.primitive(Primitive::Fractus);
    let shape = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(SIZE_BINDING)));
    let tensor = types.intern(Type::Tensor(scalar, shape));
    let bindings = runtime_scalar_bindings_in_type(&types, tensor);
    assert_eq!(bindings, [SIZE_BINDING]);

    // The traversal recognizes shape sources nested under wrappers and avoids repeated index DAGs.
    let wrapped = types.array(tensor);
    assert_eq!(runtime_scalar_bindings_in_type(&types, wrapped), [SIZE_BINDING]);
}
