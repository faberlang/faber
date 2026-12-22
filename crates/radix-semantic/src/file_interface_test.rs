#![cfg(feature = "private-tests")]
//! S0-R1: interface snapshots serialize kinded applied size arguments.

use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, FileInterfaceError, InterfaceAppliedArg,
    InterfaceBuiltinNominal, InterfaceCallable, InterfaceCallableParam, InterfaceIndexSnapshot,
    InterfaceNominalKind, InterfaceNominalType, InterfaceStructExport, InterfaceStructField,
    InterfaceTypeParamConstraint, InterfaceTypeSnapshot, import_interface_callable_with_resolver,
    import_interface_type, snapshot_interface_callable_with_resolver, snapshot_interface_type,
    snapshot_interface_type_with_resolver,
};
use crate::{
    FuncSig, GenericParamDescriptor, GenericParamSort, IndexExpr, InferVar, NumericWidth,
    ParamType, Primitive, Resolver, Type, TypeTable,
};
use radix_lexer::Interner;
use radix_syntax::GenericParamKind;
use radix_types::AppliedArg;

/// One unconstrained, default-free `magnitudo` descriptor for call fixtures.
fn size_param(symbol: radix_lexer::Symbol) -> GenericParamDescriptor {
    GenericParamDescriptor {
        domain: None,
        name: symbol,
        sort: GenericParamSort::Size,
        constraint: crate::TypeParamConstraint::Any,
        default: None,
    }
}

#[test]
fn file_interface_preserves_generic_size_literal_round_trip() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let width = types.intern_index(IndexExpr::Literal(3));
    let base = types.vector_with_width(elem, width);
    let applied = types.intern(Type::Applied(base, vec![AppliedArg::Size(width)]));

    let snapshot =
        snapshot_interface_type(applied, &types, &interner).expect("snapshot applied size");

    let InterfaceTypeSnapshot::Applied(_, args) = &snapshot else {
        panic!("expected applied snapshot, got {snapshot:?}");
    };
    assert_eq!(
        args,
        &vec![InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Literal(
            3
        ))]
    );

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
        .expect("import applied size");

    let Type::Applied(_, args) = target_types.get(imported) else {
        panic!("expected imported applied type");
    };
    assert_eq!(args.len(), 1);
    match &args[0] {
        AppliedArg::Size(index) => {
            assert!(matches!(
                target_types.get_index(*index),
                IndexExpr::Literal(3)
            ));
        }
        other @ (AppliedArg::Type(_) | AppliedArg::Policy(_)) => {
            panic!("expected size argument, got {other:?}")
        }
    }
}

#[test]
fn file_interface_preserves_generic_size_param_round_trip() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let m = interner.intern("M");
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let width = types.intern_index(IndexExpr::Param(m));
    let base = types.vector_with_width(elem, width);
    let applied = types.intern(Type::Applied(base, vec![AppliedArg::Size(width)]));

    let snapshot =
        snapshot_interface_type(applied, &types, &interner).expect("snapshot applied size param");

    let InterfaceTypeSnapshot::Applied(_, args) = &snapshot else {
        panic!("expected applied snapshot, got {snapshot:?}");
    };
    assert_eq!(
        args,
        &vec![InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Param(
            "M".to_owned()
        ))]
    );

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
        .expect("import applied size param");

    let Type::Applied(_, args) = target_types.get(imported) else {
        panic!("expected imported applied type");
    };
    match &args[0] {
        AppliedArg::Size(index) => {
            assert!(
                matches!(target_types.get_index(*index), IndexExpr::Param(sym) if target_interner.resolve(*sym) == "M")
            );
        }
        other @ (AppliedArg::Type(_) | AppliedArg::Policy(_)) => {
            panic!("expected size argument, got {other:?}")
        }
    }
}

#[test]
fn file_interface_preserves_generic_kinded_args_in_order() {
    // A mixed application `[Type(textus), Size(4)]` keeps argument kind and
    // order across the snapshot boundary; sizes never become fake types.
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let text = types.primitive(Primitive::String);
    let width = types.intern_index(IndexExpr::Literal(4));
    let base = types.array(text);
    let applied = types.intern(Type::Applied(
        base,
        vec![AppliedArg::Type(text), AppliedArg::Size(width)],
    ));

    let snapshot =
        snapshot_interface_type(applied, &types, &interner).expect("snapshot mixed args");

    let InterfaceTypeSnapshot::Applied(_, args) = &snapshot else {
        panic!("expected applied snapshot, got {snapshot:?}");
    };
    assert_eq!(
        args,
        &vec![
            InterfaceAppliedArg::Type(InterfaceTypeSnapshot::Primitive(Primitive::String)),
            InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Literal(4)),
        ]
    );
}

#[test]
fn file_interface_preserves_generic_policy_param_and_applied_arg_round_trip() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sum = interner.intern("sum");
    let v = interner.intern("V");
    let text = types.primitive(Primitive::String);
    let base = types.array(text);
    let applied = types.intern(Type::Applied(
        base,
        vec![
            AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(sum)),
            AppliedArg::Policy(radix_types::GenericPolicyArg::Param(v)),
        ],
    ));

    let snapshot =
        snapshot_interface_type(applied, &types, &interner).expect("snapshot applied policy args");
    let InterfaceTypeSnapshot::Applied(_, args) = &snapshot else {
        panic!("expected applied snapshot, got {snapshot:?}");
    };
    assert_eq!(
        args,
        &vec![
            InterfaceAppliedArg::Via(crate::file_interface::InterfacePolicyArg::Policy(
                "sum".to_owned(),
            )),
            InterfaceAppliedArg::Via(crate::file_interface::InterfacePolicyArg::Param(
                "V".to_owned(),
            )),
        ]
    );

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
        .expect("import applied policy args");
    let Type::Applied(_, imported_args) = target_types.get(imported) else {
        panic!("expected imported applied type");
    };
    assert_eq!(imported_args.len(), 2);
    assert!(matches!(
        imported_args[0],
        AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(sym))
            if target_interner.resolve(sym) == "sum"
    ));
    assert!(matches!(
        imported_args[1],
        AppliedArg::Policy(radix_types::GenericPolicyArg::Param(sym))
            if target_interner.resolve(sym) == "V"
    ));
}

// ── PKG-REP: typed kernel-twin signature representability ──

/// Build the typed-twin `FuncSig` shape used by the gradus kernel twins
/// (`fn linear<size M, size K, size N>(tensor<f32, [M, K]> x, …)`): ordered
/// size parameters with symbolic tensor-shape witnesses.
fn twin_sig(types: &mut TypeTable, interner: &mut Interner) -> FuncSig {
    let m = interner.intern("M");
    let k = interner.intern("K");
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_m = types.intern_index(IndexExpr::Param(m));
    let dim_k = types.intern_index(IndexExpr::Param(k));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim_m, dim_k]));
    let tensor = types.tensor_with_shape(elem, shape);
    FuncSig {
        type_params: vec![size_param(m), size_param(k)],
        params: vec![ParamType {
            ty: tensor,
            mode: crate::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: tensor,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

#[test]
fn callable_static_qualifier_survives_snapshot_and_import() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let resolver = Resolver::new();
    let mut sig = twin_sig(&mut types, &mut interner);
    for is_static in [false, true] {
        sig.is_static = is_static;
        let callable =
            snapshot_interface_callable_with_resolver(&sig, &types, &interner, &resolver)
                .expect("signature snapshot");
        assert_eq!(callable.is_static, is_static);
        let imported = import_interface_callable_with_resolver(
            &callable,
            &mut types,
            &mut interner,
            &resolver,
        )
        .expect("signature import");
        assert_eq!(imported.is_static, is_static);
    }
}

/// The twin signature snapshots as an `InterfaceCallable` whose ordered size
/// parameters and `InterfaceIndexSnapshot::Param` shape witnesses survive
/// verbatim, with the device contract left unpopulated (KPC-WIRE owns that
/// parity; PKG-REP's exclusion clause).
#[test]
fn twin_callable_snapshot_preserves_size_params_and_shape_witnesses() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sig = twin_sig(&mut types, &mut interner);
    let resolver = Resolver::new();

    let callable = snapshot_interface_callable_with_resolver(&sig, &types, &interner, &resolver)
        .expect("twin signature must be representable");

    let names: Vec<&str> = callable
        .type_params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, vec!["M", "K"]);
    assert!(
        callable
            .type_params
            .iter()
            .all(|param| param.kind == GenericParamKind::Size)
    );
    assert_eq!(
        callable.params[0].ty,
        InterfaceTypeSnapshot::Tensor(
            Box::new(InterfaceTypeSnapshot::SizedNumeric(
                Primitive::Float,
                NumericWidth::F32
            )),
            InterfaceIndexSnapshot::Tuple(vec![
                InterfaceIndexSnapshot::Param("M".to_owned()),
                InterfaceIndexSnapshot::Param("K".to_owned()),
            ])
        )
    );
    assert_eq!(*callable.ret, callable.params[0].ty);
    assert!(callable.device.is_none());
}

/// The snapshotted twin round trips back into a consumer `FuncSig`: the size
/// parameters re-intern by name and the shape witnesses reconstruct as
/// `IndexExpr::Param` terms, so producer identity is preserved through the
/// portable interface rather than guessed.
#[test]
fn twin_callable_round_trips_param_witnesses_to_consumer_tables() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sig = twin_sig(&mut types, &mut interner);
    let resolver = Resolver::new();
    let callable = snapshot_interface_callable_with_resolver(&sig, &types, &interner, &resolver)
        .expect("twin signature must be representable");

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_callable_with_resolver(
        &callable,
        &mut target_types,
        &mut target_interner,
        &resolver,
    )
    .expect("twin callable must import");

    let imported_params: Vec<String> = imported
        .type_params
        .iter()
        .map(|param| target_interner.resolve(param.name).to_owned())
        .collect();
    assert_eq!(imported_params, vec!["M".to_owned(), "K".to_owned()]);
    let Type::Tensor(elem, shape) = target_types.get(imported.ret) else {
        panic!(
            "expected imported tensor return, got {:?}",
            target_types.get(imported.ret)
        );
    };
    assert_eq!(
        target_types.get(*elem),
        &Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    );
    match target_types.get_index(*shape) {
        IndexExpr::Tuple(dims) => {
            assert_eq!(dims.len(), 2);
            for (dim, name) in dims.iter().zip(["M", "K"]) {
                match target_types.get_index(*dim) {
                    IndexExpr::Param(symbol) => {
                        assert_eq!(target_interner.resolve(*symbol), name);
                    }
                    other => panic!("expected Param witness for {name}, got {other:?}"),
                }
            }
        }
        other => panic!("expected tuple shape, got {other:?}"),
    }
}

/// A portable callable stores the raw declared return; importing re-applies
/// the wrapper the async/generator flags declare, so the consumer's `FuncSig`
/// matches the exporter's.
#[test]
fn async_callable_import_wraps_return_in_promise_failable() {
    let callable = InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
        err: Some(Box::new(InterfaceTypeSnapshot::Primitive(
            Primitive::String,
        ))),
        is_async: true,
        is_generator: false,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut types = TypeTable::new();
    let mut interner = Interner::new();

    let imported = import_interface_type(
        &InterfaceTypeSnapshot::Func(callable),
        &mut types,
        &mut interner,
    )
    .expect("import async failable callable");

    let Type::Func(sig) = types.get(imported) else {
        panic!("expected imported callable");
    };
    let Type::PromiseFailable(success, alternate) = types.get(sig.ret) else {
        panic!(
            "expected promissum failable return, got {:?}",
            types.get(sig.ret)
        );
    };
    assert_eq!(*success, types.primitive(Primitive::Int));
    assert_eq!(*alternate, types.primitive(Primitive::String));
    assert_eq!(sig.err, None);
}

#[test]
fn async_generator_callable_import_wraps_return_in_async_cursor() {
    let callable = InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
        err: Some(Box::new(InterfaceTypeSnapshot::Primitive(
            Primitive::String,
        ))),
        is_async: true,
        is_generator: true,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut types = TypeTable::new();
    let mut interner = Interner::new();

    let imported = import_interface_type(
        &InterfaceTypeSnapshot::Func(callable),
        &mut types,
        &mut interner,
    )
    .expect("import async generator callable");

    let Type::Func(sig) = types.get(imported) else {
        panic!("expected imported callable");
    };
    let Type::AsyncCursor(item, alternate) = types.get(sig.ret) else {
        panic!("expected async cursor return, got {:?}", types.get(sig.ret));
    };
    assert_eq!(*item, types.primitive(Primitive::Int));
    assert_eq!(*alternate, types.primitive(Primitive::String));
    assert_eq!(sig.err, None);
    assert!(sig.is_async);
    assert!(sig.is_generator);
}

#[test]
fn generator_callable_import_wraps_return_in_array() {
    let callable = InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
        err: None,
        is_async: false,
        is_generator: true,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut types = TypeTable::new();
    let mut interner = Interner::new();

    let imported = import_interface_type(
        &InterfaceTypeSnapshot::Func(callable),
        &mut types,
        &mut interner,
    )
    .expect("import generator callable");

    let Type::Func(sig) = types.get(imported) else {
        panic!("expected imported callable");
    };
    let Type::Array(item) = types.get(sig.ret) else {
        panic!("expected array return, got {:?}", types.get(sig.ret));
    };
    assert_eq!(*item, types.primitive(Primitive::Int));
}

/// Fail-closed pins (PKG-REP `done_when` (d)): inference holes, error types,
/// and still-inferring tensor indexes stay unrepresentable at the seam even
/// though symbolic `Param` witnesses are accepted.
#[test]
fn unrepresentable_type_and_index_shapes_fail_closed() {
    let mut types = TypeTable::new();
    let interner = Interner::new();

    let infer = types.intern(Type::Infer(InferVar(0)));
    assert_eq!(
        snapshot_interface_type(infer, &types, &interner),
        Err(FileInterfaceError::InferenceTypeUnsupported)
    );

    let error = types.intern(Type::Error);
    assert_eq!(
        snapshot_interface_type(error, &types, &interner),
        Err(FileInterfaceError::ErrorTypeUnsupported)
    );

    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let hole = types.intern_index(IndexExpr::Infer(crate::IndexVar(1)));
    let tensor = types.tensor_with_shape(elem, hole);
    assert_eq!(
        snapshot_interface_type(tensor, &types, &interner),
        Err(FileInterfaceError::IndexInferenceUnsupported)
    );

    let local_runtime = types.intern_index(IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarBinding(radix_hir::DefId(77)),
    ));
    let local_tensor = types.tensor_with_shape(elem, local_runtime);
    assert_eq!(
        snapshot_interface_type(local_tensor, &types, &interner),
        Err(FileInterfaceError::IndexInferenceUnsupported)
    );

    // A nominal without a resolver stays unsupported rather than guessed.
    let nominal = types.intern(Type::Struct(radix_hir::DefId(1)));
    assert_eq!(
        snapshot_interface_type(nominal, &types, &interner),
        Err(FileInterfaceError::NominalTypeUnsupported {
            kind: crate::file_interface::InterfaceNominalKind::Struct
        })
    );
}

#[test]
fn file_interface_round_trips_portable_runtime_and_affine_indices() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let runtime = types.intern_index(IndexExpr::Runtime(
        radix_types::RuntimeExtentId::FunctionParameterAxis {
            parameter: 0,
            axis: 1,
        },
    ));
    let minus_one = radix_types::add_index_constant(&mut types, runtime, -1)
        .expect("symbolic offset remains a term");
    let divided = radix_types::divide_index_exact(&mut types, minus_one, 2)
        .expect("symbolic exactness remains an obligation");
    let tensor = types.tensor_with_shape(elem, divided);

    let snapshot = snapshot_interface_type(tensor, &types, &interner)
        .expect("portable runtime index snapshot");
    let InterfaceTypeSnapshot::Tensor(_, shape) = &snapshot else {
        panic!("expected tensor snapshot, got {snapshot:?}");
    };
    assert_eq!(
        shape,
        &InterfaceIndexSnapshot::Divide {
            numerator: Box::new(InterfaceIndexSnapshot::Affine {
                base: Box::new(InterfaceIndexSnapshot::RuntimeTensorParameterAxis {
                    parameter: 0,
                    axis: 1,
                }),
                offset: -1,
            }),
            divisor: 2,
        }
    );

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
        .expect("import runtime index");
    let Type::Tensor(_, imported_shape) = target_types.get(imported) else {
        panic!("expected imported tensor");
    };
    assert!(matches!(
        target_types.get_index(*imported_shape),
        IndexExpr::Divide { divisor: 2, .. }
    ));
}

#[test]
fn file_interface_rejects_known_non_integral_index_arithmetic() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let five = types.intern_index(IndexExpr::Literal(5));
    let invalid = types.intern_index(IndexExpr::Divide {
        numerator: five,
        divisor: 2,
    });
    let tensor = types.tensor_with_shape(elem, invalid);

    assert_eq!(
        snapshot_interface_type(tensor, &types, &interner),
        Err(FileInterfaceError::InvalidIndexArithmetic(
            radix_types::IndexArithmeticError::NonIntegral
        ))
    );
}

/// N7E-1: the policy-float cell snapshots and imports back to the same
/// structural type, for both policies and a float width of each family.
#[test]
fn policy_float_file_interface_round_trip() {
    use radix_types::FloatPolicy;

    let interner = Interner::new();
    let mut types = TypeTable::new();
    let cases = [
        (FloatPolicy::Trapping, NumericWidth::F32),
        (FloatPolicy::Trapping, NumericWidth::F64),
        (FloatPolicy::Saturating, NumericWidth::F16),
        (FloatPolicy::Saturating, NumericWidth::BF16),
    ];
    for (policy, width) in cases {
        let cell = types.intern(Type::PolicyFloat(policy, width));
        let snapshot = snapshot_interface_type(cell, &types, &interner).expect("snapshot cell");
        assert_eq!(snapshot, InterfaceTypeSnapshot::PolicyFloat(policy, width));

        let mut target_types = TypeTable::new();
        let mut target_interner = Interner::new();
        let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
            .expect("import cell");
        assert_eq!(
            target_types.get(imported),
            &Type::PolicyFloat(policy, width)
        );
    }
}

#[test]
fn file_interface_default_remaps_embedded_targets_and_text_slots() {
    use crate::file_interface::InterfaceFieldDefault;
    use radix_hir::{DefId, HirArrayElement, HirExpression, HirExpressionKind, HirId, HirLiteral};
    use radix_lexer::Span;
    let mut source_types = TypeTable::new();
    let mut source_interner = Interner::new();
    let text = source_interner.intern("producer text");
    let string = source_types.primitive(Primitive::String);
    let array = source_types.array(string);
    let literal = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::String(text)),
        ty: Some(string),
        span: Span::default(),
    };
    let expression = HirExpression {
        id: HirId(1),
        ty: Some(array),
        span: Span::default(),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(2),
                ty: Some(array),
                span: Span::default(),
                kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(literal)]),
            }),
            target: array,
            entries: None,
        },
    };
    let snapshot = InterfaceFieldDefault::snapshot(
        &expression,
        &source_types,
        &source_interner,
        &Resolver::new(),
        None,
    )
    .expect("snapshot default");
    let mut target_types = TypeTable::new();
    let collision = target_types.intern(Type::Enum(DefId(20)));
    assert_eq!(
        array, collision,
        "the producer array slot is a consumer enum slot"
    );
    let mut target_interner = Interner::new();
    target_interner.intern("unrelated consumer text");
    let imported = snapshot
        .import(&mut target_types, &mut target_interner, &Resolver::new())
        .expect("import default");
    let HirExpressionKind::Ascribe { source, target, .. } = imported.kind else {
        panic!("expected aggregate ascription");
    };
    assert_ne!(target, collision);
    assert_eq!(imported.ty, Some(target));
    assert_eq!(target_types.get(target), &Type::Array(string));
    assert_eq!(source.ty, Some(target));
    let HirExpressionKind::Array(items) = source.kind else {
        panic!("expected array");
    };
    let HirArrayElement::Expr(element) = &items[0] else {
        panic!("expected element");
    };
    let HirExpressionKind::Literal(HirLiteral::String(value)) = element.kind else {
        panic!("expected text literal");
    };
    assert_eq!(target_interner.resolve(value), "producer text");
}

#[test]
fn file_interface_default_rejects_unmapped_definition_references() {
    use crate::file_interface::InterfaceFieldDefault;
    use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId};
    let expression = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(DefId(42)),
        ty: None,
        span: radix_lexer::Span::default(),
    };
    assert_eq!(
        InterfaceFieldDefault::snapshot(
            &expression,
            &TypeTable::new(),
            &Interner::new(),
            &Resolver::new(),
            None
        ),
        Err(FileInterfaceError::FieldDefaultUnsupported),
    );
}

#[test]
fn file_interface_round_trips_intersection_without_becoming_union() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let intersection = types.intern(Type::Intersection(vec![number, text]));

    let snapshot =
        snapshot_interface_type(intersection, &types, &interner).expect("snapshot intersection");

    assert!(
        !matches!(snapshot, InterfaceTypeSnapshot::Union(_)),
        "an exported intersection must not snapshot as a union, got {snapshot:?}"
    );

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
        .expect("import intersection");

    let Type::Intersection(members) = target_types.get(imported) else {
        panic!(
            "expected imported intersection, got {:?}",
            target_types.get(imported)
        );
    };
    assert_eq!(members.len(), 2);
    let kinds: Vec<_> = members
        .iter()
        .map(|member| target_types.get(*member).clone())
        .collect();
    assert!(kinds.contains(&Type::Primitive(Primitive::Int)));
    assert!(kinds.contains(&Type::Primitive(Primitive::String)));
}

/// Resolver holding one local `genus Foo` plus its semantic struct type, the
/// shape `@ radix type T mut Foo string` constrains a type parameter to.
fn resolver_with_struct_foo(
    types: &mut TypeTable,
    interner: &mut Interner,
) -> (Resolver, radix_hir::DefId, crate::TypeId) {
    let mut resolver = Resolver::new();
    let name = interner.intern("Foo");
    let def_id = resolver.fresh_def_id();
    let ty = types.intern(Type::Struct(def_id));
    resolver
        .define(crate::Symbol {
            def_id,
            name,
            kind: crate::SymbolKind::Struct,
            ty: Some(ty),
            mutable: false,
            span: radix_lexer::Span::default(),
        })
        .expect("Foo defines once");
    (resolver, def_id, ty)
}

/// A nominal in a type-param constraint snapshots through the same resolver the
/// parameter and return types use; the resolver-less path fails closed with
/// `NominalTypeUnsupported`, which skipped the whole export.
#[test]
fn callable_snapshot_keeps_nominal_type_param_constraint() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (resolver, _, foo) = resolver_with_struct_foo(&mut types, &mut interner);
    let text = types.primitive(Primitive::String);
    let t = interner.intern("T");
    let sig = FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: t,
            sort: GenericParamSort::Type,
            constraint: crate::TypeParamConstraint::OneOf(vec![foo, text]),
            default: None,
        }],
        params: Vec::new(),
        ret: text,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let callable = snapshot_interface_callable_with_resolver(&sig, &types, &interner, &resolver)
        .expect("a nominal constraint option must be representable");

    let InterfaceTypeParamConstraint::OneOf(options) = &callable.type_params[0].constraint else {
        panic!("expected a OneOf constraint");
    };
    assert_eq!(options.len(), 2);
    assert!(matches!(
        &options[0],
        InterfaceTypeSnapshot::Nominal(nominal)
            if nominal.name == "Foo" && nominal.kind == InterfaceNominalKind::Struct
    ));
    assert_eq!(
        options[1],
        InterfaceTypeSnapshot::Primitive(Primitive::String)
    );
}

/// The import leg resolves a nominal constraint option through the consumer's
/// resolver instead of failing closed.
#[test]
fn callable_import_resolves_nominal_type_param_constraint() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (resolver, _, foo) = resolver_with_struct_foo(&mut types, &mut interner);
    let callable = InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: vec![InterfaceCallableParam {
            domain: None,
            domain_named: false,
            name: "T".to_owned(),
            kind: GenericParamKind::Type,
            constraint: InterfaceTypeParamConstraint::OneOf(vec![InterfaceTypeSnapshot::Nominal(
                InterfaceNominalType {
                    kind: InterfaceNominalKind::Struct,
                    name: "Foo".to_owned(),
                    identity: None,
                    kind_guessed: false,
                },
            )]),
            default: None,
        }],
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::String)),
        err: None,
        is_async: false,
        is_generator: false,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let imported =
        import_interface_callable_with_resolver(&callable, &mut types, &mut interner, &resolver)
            .expect("a nominal constraint option must import");

    assert_eq!(
        imported.type_params[0].constraint,
        crate::TypeParamConstraint::OneOf(vec![foo])
    );
}

/// A float constraint carries no type references, but it must still survive
/// snapshot and import; a lost constraint would export an unbounded parameter.
#[test]
fn callable_float_type_param_constraint_round_trips() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let resolver = Resolver::new();
    let text = types.primitive(Primitive::String);
    let t = interner.intern("F");
    let sig = FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: t,
            sort: GenericParamSort::Type,
            constraint: crate::TypeParamConstraint::Float,
            default: None,
        }],
        params: Vec::new(),
        ret: text,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let callable = snapshot_interface_callable_with_resolver(&sig, &types, &interner, &resolver)
        .expect("a float constraint must be representable");
    assert_eq!(
        callable.type_params[0].constraint,
        InterfaceTypeParamConstraint::Float
    );

    let imported =
        import_interface_callable_with_resolver(&callable, &mut types, &mut interner, &resolver)
            .expect("a float constraint must import");

    assert_eq!(
        imported.type_params[0].constraint,
        crate::TypeParamConstraint::Float
    );
}

#[test]
fn file_interface_extracts_and_reimports_class_with_channel_field() {
    use std::collections::BTreeMap;

    let mut producer_types = TypeTable::new();
    let mut producer_interner = Interner::new();
    let mut producer_resolver = Resolver::new();
    crate::builtins::frame_types::register(
        &mut producer_resolver,
        &mut producer_types,
        &mut producer_interner,
    );
    let producer_sermo = producer_resolver
        .builtin_sermo_def_id()
        .expect("producer frame registration provides sermo");
    let producer_channel = producer_types.intern(Type::Struct(producer_sermo));
    let channel_snapshot = snapshot_interface_type_with_resolver(
        producer_channel,
        &producer_types,
        &producer_interner,
        &producer_resolver,
    )
    .expect("channel field is portable");
    assert_eq!(
        channel_snapshot,
        InterfaceTypeSnapshot::BuiltinNominal(InterfaceBuiltinNominal::Sermo)
    );

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "ClassWithChannel".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "ClassWithChannel".to_owned(),
            params: Vec::new(),
            fields: vec![InterfaceStructField {
                name: "channel".to_owned(),
                ty: channel_snapshot,
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Private,
            }],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    let mut consumer_types = TypeTable::new();
    let mut consumer_interner = Interner::new();
    let mut consumer_resolver = Resolver::new();
    crate::builtins::frame_types::register(
        &mut consumer_resolver,
        &mut consumer_types,
        &mut consumer_interner,
    );
    let skipped = consumer_resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("provider".to_owned(), interface)]),
            &mut consumer_interner,
            &mut consumer_types,
        )
        .expect("class interface imports");
    assert!(
        skipped.is_empty(),
        "channel field must not be skipped: {skipped:?}"
    );
    let consumer_sermo = consumer_resolver
        .builtin_sermo_def_id()
        .expect("import remap registers consumer sermo");

    let namespace = consumer_interner.intern("provider");
    let (_, fields, _, _) = consumer_resolver
        .imported_file_structs_for_namespace(namespace)
        .into_iter()
        .next()
        .expect("imported ClassWithChannel");
    assert_eq!(fields.len(), 1);
    assert_eq!(fields[0].name, consumer_interner.intern("channel"));
    assert_eq!(
        fields[0].visibility,
        radix_syntax::MemberVisibility::Private
    );
    assert!(matches!(
        consumer_types.get(fields[0].ty),
        Type::Struct(def_id) if *def_id == consumer_sermo
    ));
}

#[test]
fn sized_list_round_trips_through_the_snapshot() {
    // prior work: `list<i8, size 32>` keeps its capacity across the module boundary.
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let elem = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let capacity = types.intern_index(IndexExpr::Literal(32));
    let sized = types.bounded_array(elem, capacity);

    let snapshot = snapshot_interface_type(sized, &types, &interner).expect("snapshot sized list");
    assert_eq!(
        snapshot,
        InterfaceTypeSnapshot::BoundedArray(
            Box::new(InterfaceTypeSnapshot::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8
            )),
            InterfaceIndexSnapshot::Literal(32)
        )
    );

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
        .expect("import sized list");
    let Type::BoundedArray { element, capacity } = target_types.get(imported) else {
        panic!(
            "expected imported bounded array, got {:?}",
            target_types.get(imported)
        );
    };
    assert!(matches!(
        target_types.get(*element),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8)
    ));
    assert!(matches!(
        target_types.get_index(*capacity),
        IndexExpr::Literal(32)
    ));
}

#[test]
fn ranged_list_round_trips_through_the_snapshot() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let elem = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    for (min, max) in [(2_u64, Some(5_u64)), (1, None)] {
        let ranged = types.ranged_array(elem, min, max);
        assert!(matches!(types.get(ranged), Type::RangedArray { .. }));

        let snapshot =
            snapshot_interface_type(ranged, &types, &interner).expect("snapshot ranged list");
        assert!(matches!(
            &snapshot,
            InterfaceTypeSnapshot::RangedArray { min: m, max: x, .. } if *m == min && *x == max
        ));

        let mut target_types = TypeTable::new();
        let mut target_interner = Interner::new();
        let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
            .expect("import ranged list");
        assert!(matches!(
            target_types.get(imported),
            Type::RangedArray { min: m, max: x, .. } if *m == min && *x == max
        ));
    }
}

#[test]
fn bounded_byte_list_round_trips_as_bounded_bytes() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let capacity = types.intern_index(IndexExpr::Literal(16));
    let bytes = types.bounded_octeti(capacity);

    let snapshot = snapshot_interface_type(bytes, &types, &interner).expect("snapshot octeti");
    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_type(&snapshot, &mut target_types, &mut target_interner)
        .expect("import octeti");
    assert!(matches!(
        target_types.get(imported),
        Type::BoundedBytes { .. }
    ));
}

#[test]
fn ordinary_eligibility_contract_rejects_missing_body_and_wrong_signature() {
    use crate::file_interface::{
        InterfaceBodyChannel, InterfaceEligibilityContract, InterfaceEligibilityProof,
    };
    let mut callable = InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::SizedNumeric(
            Primitive::Float,
            crate::NumericWidth::F32,
        )),
        err: None,
        is_async: false,
        is_generator: false,
        device: None,
        eligibility: Some(InterfaceEligibilityContract {
            proof: InterfaceEligibilityProof::ScalarF32V1,
            body: InterfaceBodyChannel::Source,
        }),
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let resolver = Resolver::new();
    import_interface_callable_with_resolver(&callable, &mut types, &mut interner, &resolver)
        .expect("concrete source proof");
    callable.eligibility.as_mut().expect("proof").body = InterfaceBodyChannel::Missing;
    assert_eq!(
        import_interface_callable_with_resolver(&callable, &mut types, &mut interner, &resolver),
        Err(FileInterfaceError::EligibilityContractInvalid)
    );
    callable.eligibility.as_mut().expect("proof").body = InterfaceBodyChannel::Source;
    callable.ret = Box::new(InterfaceTypeSnapshot::Primitive(Primitive::String));
    assert_eq!(
        import_interface_callable_with_resolver(&callable, &mut types, &mut interner, &resolver),
        Err(FileInterfaceError::EligibilityContractInvalid)
    );
}

#[test]
fn pure_static_eligibility_contract_fails_closed() {
    use crate::file_interface::{
        InterfaceBodyChannel, InterfaceEligibilityContract, InterfaceEligibilityProof,
        InterfaceParam,
    };
    let leaf = InterfaceTypeSnapshot::SizedNumeric(Primitive::Int, crate::NumericWidth::I32);
    let mut callable = InterfaceCallable {
        mutates_receiver: None,
        type_params: vec![],
        tensor_edge_policy_requirements: vec![],
        params: vec![InterfaceParam {
            ty: leaf.clone(),
            mode: radix_types::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
            axis: false,
            has_default: false,
        }],
        ret: Box::new(leaf),
        err: None,
        is_async: false,
        is_generator: false,
        device: None,
        eligibility: Some(InterfaceEligibilityContract {
            proof: InterfaceEligibilityProof::PureStaticV1,
            body: InterfaceBodyChannel::Source,
        }),
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: true,
    };
    assert!(callable.eligibility_contract_valid());
    callable.is_static = false;
    assert!(!callable.eligibility_contract_valid());
    callable.is_static = true;
    callable.params[0].axis = true;
    assert!(!callable.eligibility_contract_valid());
    callable.params[0].axis = false;
    callable.ret = Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int));
    assert!(!callable.eligibility_contract_valid());
    callable.ret = Box::new(InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
        kind: InterfaceNominalKind::Interface,
        name: "Host".into(),
        identity: None,
        kind_guessed: false,
    }));
    assert!(!callable.eligibility_contract_valid());
    callable.ret = Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void));
    assert!(callable.eligibility_contract_valid());
    callable.eligibility.as_mut().unwrap().body = InterfaceBodyChannel::Missing;
    assert!(!callable.eligibility_contract_valid());
}

#[test]
fn via_policy_domain_round_trips_through_the_interface() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let v = interner.intern("V");
    let par = interner.intern("par");
    let impar = interner.intern("impar");
    let sig = FuncSig {
        type_params: vec![GenericParamDescriptor {
            name: v,
            sort: GenericParamSort::Policy,
            constraint: crate::TypeParamConstraint::Any,
            default: Some(crate::SemanticGenericParamDefault::PolicyName(par)),
            domain: Some(radix_types::PolicyDomain {
                members: vec![par, impar],
                kind: radix_types::PolicyDomainKind::Named,
            }),
        }],
        params: Vec::new(),
        ret: types.primitive(Primitive::Void),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let resolver = Resolver::new();
    let callable = snapshot_interface_callable_with_resolver(&sig, &types, &interner, &resolver)
        .expect("policy domain snapshots");
    assert_eq!(
        callable.type_params[0].domain.as_deref(),
        Some(&["par".to_owned(), "impar".to_owned()][..])
    );

    let mut target_types = TypeTable::new();
    let mut target_interner = Interner::new();
    let imported = import_interface_callable_with_resolver(
        &callable,
        &mut target_types,
        &mut target_interner,
        &resolver,
    )
    .expect("policy domain imports");
    let domain = imported.type_params[0]
        .domain
        .as_ref()
        .expect("imported domain");
    assert_eq!(
        domain
            .members
            .iter()
            .map(|member| target_interner.resolve(*member).to_owned())
            .collect::<Vec<_>>(),
        vec!["par".to_owned(), "impar".to_owned()]
    );
}

#[test]
fn callable_import_preserves_existing_async_wrapper_and_error() {
    let callable = InterfaceCallable {
        mutates_receiver: None,
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Promissum(Box::new(
            InterfaceTypeSnapshot::Primitive(Primitive::Int),
        ))),
        err: Some(Box::new(InterfaceTypeSnapshot::Primitive(
            Primitive::String,
        ))),
        is_async: true,
        is_generator: false,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let imported = import_interface_type(
        &InterfaceTypeSnapshot::Func(callable),
        &mut types,
        &mut interner,
    )
    .unwrap();
    let Type::Func(sig) = types.get(imported) else {
        panic!("expected callable")
    };
    let Type::Promise(inner) = types.get(sig.ret) else {
        panic!("expected existing promise")
    };
    assert_eq!(*inner, types.primitive(Primitive::Int));
    assert_eq!(sig.err, Some(types.primitive(Primitive::String)));
}

#[test]
fn library_identity_display_key_preserves_optional_and_empty_components() {
    use crate::file_interface::InterfaceLibraryIdentity;

    let mut identity = InterfaceLibraryIdentity {
        provider: "provider".into(),
        package: None,
        module_path: vec![],
    };
    assert_eq!(identity.display_key(), "provider");
    identity.module_path = vec!["one".into(), "two".into()];
    assert_eq!(identity.display_key(), "provider::one::two");
    identity.package = Some(String::new());
    assert_eq!(identity.display_key(), "provider::::one::two");
    identity.package = Some("pkg".into());
    assert_eq!(identity.display_key(), "provider::pkg::one::two");
}

#[test]
fn empty_error_channel_imports_as_infallible_callable_and_promise() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let promise = InterfaceTypeSnapshot::PromissumFailable(
        Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Never)),
        Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Never)),
    );
    let imported = import_interface_type(&promise, &mut types, &mut interner).unwrap();
    assert!(
        matches!(types.get(imported), Type::Promise(inner) if *inner == types.primitive(Primitive::Never))
    );
    for is_async in [false, true] {
        let callable = InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            err: Some(Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Never))),
            is_async,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let imported = import_interface_type(
            &InterfaceTypeSnapshot::Func(callable),
            &mut types,
            &mut interner,
        )
        .unwrap();
        let Type::Func(sig) = types.get(imported) else {
            panic!("not callable")
        };
        assert_eq!(sig.err, None);
        if is_async {
            assert!(
                matches!(types.get(sig.ret), Type::Promise(inner) if *inner == types.primitive(Primitive::Int))
            );
        } else {
            assert_eq!(sig.ret, types.primitive(Primitive::Int));
        }
    }
}

#[test]
fn heap_file_interface_preserves_analyzed_types() {
    let source = include_str!("../../../corpus/behavior/heap/direction-reemit/main.fab")
        .split_once("+++ faber\n")
        .unwrap()
        .1;
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = crate::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let radix_hir::HirItemKind::Function(function) = &analysis.hir.as_ref().unwrap().items[0].kind
    else {
        panic!("function")
    };
    let german =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("de"))
            .unwrap();
    let formatted = crate::format_type::format_faber_type_for_locale(
        function.params[2].ty,
        &analysis.types,
        &parsed.interner,
        Some(&german),
        &|_| "unused".into(),
    );
    assert_eq!(formatted, "heap<ganzzahl, über absteigend>");
    for (param, direction, capacity) in function
        .params
        .iter()
        .zip([
            (radix_types::HeapDirection::Ascending, None),
            (radix_types::HeapDirection::Ascending, None),
            (radix_types::HeapDirection::Descending, None),
            (radix_types::HeapDirection::Descending, Some(8)),
        ])
        .map(|(p, (d, c))| (p, d, c))
    {
        let snapshot =
            snapshot_interface_type(param.ty, &analysis.types, &parsed.interner).unwrap();
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "Priority".to_owned(),
            kind: FileExportKind::TypeAlias(crate::file_interface::InterfaceAliasExport {
                name: "Priority".to_owned(),
                params: vec![],
                body: snapshot.clone(),
            }),
        });
        let consumer_source =
            "import from \"./producer\" let producer\nfn useheap(producer.Priority h) → void {}";
        let mut consumer = radix_parser::parse(radix_lexer::lex_with_locale_pack(
            consumer_source,
            config.locale_pack.as_ref().unwrap(),
        ));
        assert!(consumer.success(), "{:?}", consumer.errors);
        let mut consumer_config = crate::PassConfig::base();
        consumer_config.locale_pack = config.locale_pack.clone();
        consumer_config
            .file_interfaces
            .insert("producer".into(), interface);
        let consumer_analysis = crate::analyze(
            consumer.program.as_ref().unwrap(),
            &consumer_config,
            &mut consumer.interner,
        );
        assert!(
            consumer_analysis.success(),
            "{:?}",
            consumer_analysis.diagnostics
        );
        let radix_hir::HirItemKind::Function(consumer_function) =
            &consumer_analysis.hir.as_ref().unwrap().items[1].kind
        else {
            panic!("consumer function")
        };
        let consumer_snapshot = snapshot_interface_type(
            consumer_function.params[0].ty,
            &consumer_analysis.types,
            &consumer.interner,
        )
        .unwrap();
        assert_eq!(consumer_snapshot, snapshot);
        let mut target_types = TypeTable::new();
        let mut target_interner = Interner::new();
        let imported =
            import_interface_type(&snapshot, &mut target_types, &mut target_interner).unwrap();
        let Type::Heap {
            element,
            capacity: actual,
            direction: actual_direction,
        } = target_types.get(imported)
        else {
            panic!("heap")
        };
        assert!(matches!(
            target_types.get(*element),
            Type::Primitive(Primitive::Int)
        ));
        assert_eq!(*actual_direction, direction);
        assert_eq!(
            actual.map(|i| match target_types.get_index(i) {
                IndexExpr::Literal(n) => *n,
                other => panic!("{other:?}"),
            }),
            capacity
        );
    }
}

#[test]
fn heap_file_interface_preserves_generic_capacity() {
    let source = "fn f<size N>(heap<signed, size N, via desc> h) → void {}";
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = crate::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let radix_hir::HirItemKind::Function(function) = &analysis.hir.as_ref().unwrap().items[0].kind
    else {
        panic!("function")
    };
    let snapshot =
        snapshot_interface_type(function.params[0].ty, &analysis.types, &parsed.interner).unwrap();
    assert!(
        matches!(&snapshot, InterfaceTypeSnapshot::Heap(_, Some(InterfaceIndexSnapshot::Param(name)), radix_types::HeapDirection::Descending) if name == "N")
    );
    let mut consumer_types = TypeTable::new();
    let mut consumer_interner = Interner::new();
    consumer_interner.intern("different symbol");
    let imported =
        import_interface_type(&snapshot, &mut consumer_types, &mut consumer_interner).unwrap();
    let Type::Heap {
        capacity: Some(capacity),
        direction,
        ..
    } = consumer_types.get(imported)
    else {
        panic!("bounded heap")
    };
    assert_eq!(*direction, radix_types::HeapDirection::Descending);
    assert!(
        matches!(consumer_types.get_index(*capacity), IndexExpr::Param(name) if consumer_interner.resolve(*name) == "N")
    );
}

#[test]
fn heap_file_interface_applies_exported_alias_parameters() {
    use crate::file_interface::{InterfaceAliasExport, InterfaceGenericParam};

    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let source = "type Priority<T, size N> = heap<T, size N, via desc>";
    let mut producer = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(producer.success(), "{:?}", producer.errors);
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(pack.clone());
    let analysis = crate::analyze(
        producer.program.as_ref().unwrap(),
        &config,
        &mut producer.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let radix_hir::HirItemKind::TypeAlias(alias) = &analysis.hir.as_ref().unwrap().items[0].kind
    else {
        panic!("alias")
    };
    let body = snapshot_interface_type(alias.ty, &analysis.types, &producer.interner).unwrap();
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Priority".to_owned(),
        kind: FileExportKind::TypeAlias(InterfaceAliasExport {
            name: "Priority".to_owned(),
            params: vec![
                InterfaceGenericParam::new("T", GenericParamKind::Type),
                InterfaceGenericParam::new("N", GenericParamKind::Size),
            ],
            body,
        }),
    });
    config
        .file_interfaces
        .insert("producer".into(), interface.clone());
    config
        .file_interfaces
        .insert("./producer".into(), interface);
    let source = r#"import from "./producer" let producer
import from "./producer" let { Priority }
type Local = producer.Priority<signed, size 3>
fn useheap(mut Priority<signed, size 3> h) → signed ∪ none ⇥ string {
    h.push(2)
    h ⇇ 1
    return h.pop()
}
fn keep(Local h) → heap<signed, size 3, via desc> { return h }
"#;
    let mut consumer = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(consumer.success(), "{:?}", consumer.errors);
    let analysis = crate::analyze(
        consumer.program.as_ref().unwrap(),
        &config,
        &mut consumer.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
}
