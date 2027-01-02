use super::*;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirField, HirId, HirItem, HirItemKind, HirLocal,
    HirModule, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{DefId, TypeTable};

/// A leaked empty [`TypeTable`] for tests that install no extra types
/// before construction (ARCH-U5: the table rides the codegen context).
fn leak_table() -> &'static TypeTable {
    Box::leak(Box::new(TypeTable::new()))
}

/// Build a codegen from a HIR program that contains one struct with the
/// given name and a single field, so that `is_struct_def` returns true
/// for the struct's [`DefId`]. The caller-owned table lets tests intern
/// receiver types before the codegen is constructed.
fn codegen_with_struct(
    struct_name: &str,
    field_name: &str,
    types: &'static TypeTable,
) -> (SwiftCodegen<'static>, Symbol, Symbol) {
    let mut interner = Interner::new();
    let struct_sym = interner.intern(struct_name);
    let field_sym = interner.intern(field_name);

    let strukt = HirStruct {
        name: struct_sym,
        type_params: vec![],
        implements: vec![],
        fields: vec![HirField {
            def_id: DefId(100),
            name: field_sym,
            ty: types.primitive(radix_types::Primitive::String),
            modifier: None,
            sponte: false,
            init: None,
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        methods: vec![],
    };

    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(0),
            kind: HirItemKind::Struct(strukt),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    (codegen, struct_sym, field_sym)
}

fn float_expr(v: f64, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(v)),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn approx_arg(v: f64, ty: radix_types::TypeId) -> radix_hir::HirCallArg {
    radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: float_expr(v, ty),
        span: Span::new(0, 0),
    }
}

/// The abs-compare carrier is float-gated: a same-named call on a user genus
/// keeps the plain dot-notation fall-through, while a builtin non-float
/// receiver refuses by intrinsic name.
#[test]
fn approximata_on_non_fractus_receiver_keeps_dot_notation() {
    let mut types = TypeTable::new();
    let number = types.primitive(radix_types::Primitive::Int);
    let person = types.intern(Type::Struct(DefId(1)));
    let (codegen, _, method_sym) =
        codegen_with_struct("Person", "approximata", Box::leak(Box::new(types)));
    let receiver = float_expr(1.5, person);
    let args = vec![approx_arg(1.0, number), approx_arg(0.1, number)];
    let mut writer = CodeWriter::new();

    generate_method_call_expr(&codegen, &receiver, method_sym, &args, &mut writer).unwrap();
    assert_eq!(writer.finish(), "1.5.approximata(1.0, 0.1)");
}

/// Build a codegen with one nullable local binding, so that
/// `binding_type(local_def)` is `Option(T)` — the storage shape a
/// null-check-narrowed use unwraps from.
fn codegen_with_nullable_local() -> (SwiftCodegen<'static>, DefId, Symbol, &'static TypeTable) {
    let mut interner = Interner::new();
    let name = interner.intern("maybe");
    let member = interner.intern("nomen");
    let mut types = TypeTable::new();
    let text = types.primitive(radix_types::Primitive::String);
    let option_textus = types.option(text);
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(50),
            name,
            ty: Some(option_textus),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, Span::new(0, 0))),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let types: &'static TypeTable = Box::leak(Box::new(types));
    (
        SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner),
        DefId(50),
        member,
        types,
    )
}

/// A null-check-narrowed binding used as a field object must be
/// force-unwrapped before the member access — the refinement narrowed the
/// HIR type, not the Swift `T?` storage. `p.nomen` on a `Persona?` is
/// invalid Swift; `p!.nomen` is not.
#[test]
fn narrowed_field_object_emits_force_unwrap() {
    let (codegen, local_def, field, types) = codegen_with_nullable_local();
    let text = types.primitive(radix_types::Primitive::String);
    let object = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(local_def),
        // Narrowed use-site type: the non-null core.
        ty: Some(text),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_field_expr(&codegen, &object, field, &mut writer).expect("field access emits");
    assert_eq!(writer.finish(), "l_maybe!.nomen");
}

/// A narrowed binding used as a method-call receiver is force-unwrapped
/// before the dispatch.
#[test]
fn narrowed_method_receiver_emits_force_unwrap() {
    let (codegen, local_def, method, types) = codegen_with_nullable_local();
    let text = types.primitive(radix_types::Primitive::String);
    let receiver = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(local_def),
        ty: Some(text),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &receiver, method, &[], &mut writer)
        .expect("method call emits");
    assert_eq!(writer.finish(), "l_maybe!.nomen()");
}

#[test]
fn tensor_maximus_with_scalar_argument_emits_a_tensor_lift() {
    let mut owned_types = TypeTable::new();
    let float = owned_types.primitive(radix_types::Primitive::Float);
    let dim = owned_types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = owned_types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let tensor = owned_types.tensor_with_shape(float, shape);
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));
    let mut interner = Interner::new();
    let binding_name = interner.intern("a");
    let method = interner.intern("maximus");
    let min_method = interner.intern("minimus");
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(88)),
        ty: Some(tensor),
        span: Span::new(0, 0),
    };
    let arg = approx_arg(2.5, float);
    let method_expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            method,
            Vec::new(),
            vec![arg.clone()],
            None,
        ),
        ty: Some(tensor),
        span: Span::new(0, 0),
    };
    let min_expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            min_method,
            Vec::new(),
            vec![arg.clone()],
            None,
        ),
        ty: Some(tensor),
        span: Span::new(0, 0),
    };
    let local = HirStatement {
        id: HirId(3),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(88),
            name: binding_name,
            ty: Some(tensor),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 0),
    };
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, Span::new(0, 0))),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    let mut writer = CodeWriter::new();

    super::super::generate_expr(&codegen, &method_expr, &mut writer)
        .expect("tensor method call emits through expression dispatch");
    let swift = writer.finish();
    assert!(swift.contains("FaberTensor<Double>"), "{swift}");
    assert!(swift.contains("= l_a;"), "{swift}");
    assert!(swift.contains(".mapCells"), "{swift}");
    assert!(swift.contains("a.isNaN || b.isNaN"), "{swift}");
    assert!(!swift.contains("Swift.max("), "{swift}");

    let mut min_writer = CodeWriter::new();
    super::super::generate_expr(&codegen, &min_expr, &mut min_writer)
        .expect("tensor minimus call emits through expression dispatch");
    let swift = min_writer.finish();
    assert!(swift.contains("a < b"), "{swift}");
    assert!(swift.contains("a.sign == .minus"), "{swift}");
}

#[test]
fn tensor_maximus_with_mismatched_scalar_kind_uses_the_shared_refusal() {
    let mut owned_types = TypeTable::new();
    let float = owned_types.primitive(radix_types::Primitive::Float);
    let integer = owned_types.primitive(radix_types::Primitive::Int);
    let dim = owned_types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = owned_types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let tensor = owned_types.tensor_with_shape(float, shape);
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(88)),
        ty: Some(tensor),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(2)),
            ty: Some(integer),
            span: Span::new(0, 0),
        },
        span: Span::new(0, 0),
    };
    let mut interner = Interner::new();
    let method = interner.intern("maximus");
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            method,
            Vec::new(),
            vec![arg],
            None,
        ),
        ty: Some(tensor),
        span: Span::new(0, 0),
    };
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    let mut writer = CodeWriter::new();

    let error = super::super::generate_expr(&codegen, &expr, &mut writer)
        .expect_err("a tensor extremum with mismatched element kinds is unsupported");
    assert!(error.args.iter().any(|arg| {
        arg.name == "issue" && arg.value == "tensor_lift_unsupported_on_target_not_yet"
    }));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "swift")
    );
}

#[test]
fn tensor_maximus_compares_mixed_integer_widths_through_int128() {
    let mut owned_types = TypeTable::new();
    let u8_ty = owned_types.intern(radix_types::Type::SizedNumeric(
        radix_types::Primitive::Int,
        radix_types::NumericWidth::U8,
    ));
    let u16_ty = owned_types.intern(radix_types::Type::SizedNumeric(
        radix_types::Primitive::Int,
        radix_types::NumericWidth::U16,
    ));
    let dim = owned_types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = owned_types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let lhs_tensor = owned_types.tensor_with_shape(u8_ty, shape);
    let rhs_tensor = owned_types.tensor_with_shape(u16_ty, shape);
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
        ty: Some(lhs_tensor),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(2)),
            ty: Some(rhs_tensor),
            span: Span::new(0, 0),
        },
        span: Span::new(0, 0),
    };
    let mut interner = Interner::new();
    let method = interner.intern("maximus");
    let method_expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            method,
            Vec::new(),
            vec![arg.clone()],
            None,
        ),
        ty: Some(rhs_tensor),
        span: Span::new(0, 0),
    };
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    let mut writer = CodeWriter::new();

    super::super::generate_expr(&codegen, &method_expr, &mut writer)
        .expect("mixed-width integer extremum emits");
    let swift = writer.finish();
    assert!(swift.contains("zipCells"), "{swift}");
    assert!(swift.contains("Int128(l) > Int128(r)"), "{swift}");
    assert!(swift.contains("UInt16(Int128(l))"), "{swift}");
    assert!(swift.contains("UInt16(Int128(r))"), "{swift}");
}

#[test]
fn scalar_maximus_stays_on_the_scalar_extremum_path() {
    let owned_types = TypeTable::new();
    let float = owned_types.primitive(radix_types::Primitive::Float);
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));
    let receiver = float_expr(1.5, float);
    let arg = approx_arg(2.5, float);
    let mut interner = Interner::new();
    let method = interner.intern("maximus");
    let method_expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            method,
            Vec::new(),
            vec![arg.clone()],
            None,
        ),
        ty: Some(float),
        span: Span::new(0, 0),
    };
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    let mut writer = CodeWriter::new();

    super::super::generate_expr(&codegen, &method_expr, &mut writer)
        .expect("scalar extremum emits through expression dispatch");
    let swift = writer.finish();
    assert!(swift.contains("a.isNaN || b.isNaN"), "{swift}");
    assert!(!swift.contains("mapCells"), "{swift}");
}

#[test]
fn applied_generic_struct_method_call_preserves_parameter_label() {
    let mut owned_types = TypeTable::new();
    let int_ty = owned_types.primitive(radix_types::Primitive::Int);
    let void_ty = owned_types.primitive(radix_types::Primitive::Void);
    let box_struct_ty = owned_types.intern(radix_types::Type::Struct(DefId(10)));
    let box_int_ty = owned_types.intern(radix_types::Type::Applied(
        box_struct_ty,
        vec![radix_types::AppliedArg::Type(int_ty)],
    ));
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));

    let mut interner = Interner::new();
    let box_sym = interner.intern("Box");
    let t_sym = interner.intern("T");
    let set_sym = interner.intern("set");
    let n_sym = interner.intern("n");
    let b_sym = interner.intern("b");
    let span = Span::new(0, 0);

    let method = radix_hir::HirMethod {
        def_id: DefId(11),
        func: radix_hir::HirFunction {
            name: set_sym,
            type_params: vec![],
            params: vec![radix_hir::HirParam {
                def_id: DefId(12),
                name: n_sym,
                ty: int_ty,
                mode: radix_hir::HirParamMode::Mut,
                optional: false,
                sponte: false,
                default: None,
                span,
            }],
            cli_args: None,
            ret_ty: Some(void_ty),
            err_ty: None,
            body: Some(HirBlock::simple(vec![], None, span)),
            is_generator: false,
            is_kernel: false,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        },
        receiver: radix_hir::HirReceiver::Ref,
        annotations: vec![],
        span,
    };
    let strukt = HirStruct {
        name: box_sym,
        type_params: vec![radix_hir::HirTypeParam {
            domain: None,
            def_id: DefId(13),
            kind: radix_syntax::GenericParamKind::Type,
            name: t_sym,
            span,
            constraint: radix_hir::HirTypeParamConstraint::Any,
            default: None,
        }],
        implements: vec![],
        fields: vec![],
        methods: vec![method],
    };
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(20),
            name: b_sym,
            ty: Some(box_int_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(2),
            def_id: DefId(10),
            kind: HirItemKind::Struct(strukt),
            annotations: vec![],
            span,
        }],
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );
    let receiver = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(DefId(20)),
        ty: Some(box_int_ty),
        span,
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        marker: None,
        spread: false,
        expr: HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(4)),
            ty: Some(int_ty),
            span,
        },
        span,
    };
    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &receiver, set_sym, &[arg], &mut writer)
        .expect("applied generic method call emits");
    assert_eq!(writer.finish(), "l_b.set(n: 4)");
}

#[test]
fn optional_applied_interface_method_call_preserves_parameter_label() {
    let mut owned_types = TypeTable::new();
    let int_ty = owned_types.primitive(radix_types::Primitive::Int);
    let void_ty = owned_types.primitive(radix_types::Primitive::Void);
    let iface_ty = owned_types.intern(radix_types::Type::Interface(DefId(30)));
    let applied_iface_ty = owned_types.intern(radix_types::Type::Applied(
        iface_ty,
        vec![radix_types::AppliedArg::Type(int_ty)],
    ));
    let opt_iface_ty = owned_types.intern(radix_types::Type::Option(applied_iface_ty));
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));

    let mut interner = Interner::new();
    let iface_sym = interner.intern("Sink");
    let t_sym = interner.intern("T");
    let put_sym = interner.intern("put");
    let item_sym = interner.intern("item");
    let s_sym = interner.intern("s");
    let span = Span::new(0, 0);

    let iface = radix_hir::HirInterface {
        sizes: Vec::new(),
        name: iface_sym,
        type_params: vec![radix_hir::HirTypeParam {
            domain: None,
            def_id: DefId(33),
            kind: radix_syntax::GenericParamKind::Type,
            name: t_sym,
            span,
            constraint: radix_hir::HirTypeParamConstraint::Any,
            default: None,
        }],
        methods: vec![radix_hir::HirInterfaceMethod {
            def_id: DefId(31),
            availability: vec![],
            name: put_sym,
            params: vec![radix_hir::HirParam {
                def_id: DefId(32),
                name: item_sym,
                ty: int_ty,
                mode: radix_hir::HirParamMode::Mut,
                optional: false,
                sponte: false,
                default: None,
                span,
            }],
            ret_ty: Some(void_ty),
            err_ty: None,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            span,
        }],
    };
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(40),
            name: s_sym,
            ty: Some(opt_iface_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(2),
            def_id: DefId(30),
            kind: HirItemKind::Interface(iface),
            annotations: vec![],
            span,
        }],
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );
    let receiver = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(DefId(40)),
        ty: Some(opt_iface_ty),
        span,
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        marker: None,
        spread: false,
        expr: HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(9)),
            ty: Some(int_ty),
            span,
        },
        span,
    };
    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &receiver, put_sym, &[arg], &mut writer)
        .expect("optional applied interface method call emits");
    assert_eq!(writer.finish(), "l_s.put(item: 9)");
}

#[test]
fn sponte_param_narrowed_use_emits_force_unwrap_and_null_check_keeps_storage() {
    let mut interner = Interner::new();
    let fn_sym = interner.intern("saluta");
    let param_sym = interner.intern("titulus");
    let types = TypeTable::new();
    let text = types.primitive(radix_types::Primitive::String);
    let nihil = types.primitive(radix_types::Primitive::None);
    let span = Span::new(0, 0);

    let func = radix_hir::HirFunction {
        name: fn_sym,
        type_params: vec![],
        params: vec![radix_hir::HirParam {
            def_id: DefId(60),
            name: param_sym,
            ty: text,
            mode: radix_hir::HirParamMode::Mut,
            sponte: true,
            optional: true,
            default: None,
            span,
        }],
        cli_args: None,
        ret_ty: Some(text),
        err_ty: None,
        body: None,
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(59),
            kind: HirItemKind::Function(Box::new(func)),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );

    let param_use = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(60)),
        ty: Some(text),
        span,
    };
    let mut check_writer = CodeWriter::new();
    let null_check = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(param_use.clone()),
            ty: nihil,
        },
        ty: Some(types.primitive(radix_types::Primitive::Bool)),
        span,
    };
    super::generate_expr(&codegen, &null_check, &mut check_writer).unwrap();
    assert_eq!(check_writer.finish(), "(p_titulus == nil)");

    let mut use_writer = CodeWriter::new();
    super::generate_expr(&codegen, &param_use, &mut use_writer).unwrap();
    assert_eq!(use_writer.finish(), "p_titulus!");
}

#[test]
fn optional_chain_on_nihil_receiver_short_circuits_to_nil() {
    let mut interner = Interner::new();
    let void_sym = interner.intern("void");
    let absens_sym = interner.intern("absens");
    let mut types = TypeTable::new();
    let nihil = types.primitive(radix_types::Primitive::None);
    let opt_nihil = types.option(nihil);
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let opt_int = types.option(int_ty);
    let span = Span::new(0, 0);

    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(70),
            name: void_sym,
            ty: Some(nihil),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );

    let chain_with_ty = |ty: Option<radix_types::TypeId>| HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::OptionalChain(
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(DefId(70)),
                ty: Some(nihil),
                span,
            }),
            radix_hir::HirOptionalChainKind::Member(absens_sym),
        ),
        ty,
        span,
    };

    let mut void_writer = CodeWriter::new();
    super::generate_expr(&codegen, &chain_with_ty(Some(opt_nihil)), &mut void_writer).unwrap();
    assert_eq!(
        void_writer.finish(),
        "({ _ = l_void; return (nil as Void?) }())"
    );

    let mut int_writer = CodeWriter::new();
    super::generate_expr(&codegen, &chain_with_ty(Some(opt_int)), &mut int_writer).unwrap();
    assert_eq!(
        int_writer.finish(),
        "({ _ = l_void; return (nil as Int?) }())"
    );
}

#[test]
fn scribe_non_optional_chain_wraps_in_optional_some() {
    let mut interner = Interner::new();
    let forsitan_sym = interner.intern("Forsitan");
    let adest_sym = interner.intern("Adest");
    let adest_field = interner.intern("adest");
    let valor_field = interner.intern("valor");
    let local_sym = interner.intern("forsitan");
    let mut types = TypeTable::new();
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let opt_int = types.option(int_ty);
    let adest_ty = types.intern(radix_types::Type::Struct(DefId(81)));
    let opt_adest = types.option(adest_ty);
    let forsitan_ty = types.intern(radix_types::Type::Struct(DefId(80)));
    let span = Span::new(0, 0);

    let forsitan_struct = HirStruct {
        name: forsitan_sym,
        type_params: vec![],
        implements: vec![],
        fields: vec![HirField {
            def_id: DefId(82),
            name: adest_field,
            ty: adest_ty,
            modifier: None,
            sponte: false,
            init: None,
            annotations: vec![],
            span,
        }],
        methods: vec![],
    };
    let adest_struct = HirStruct {
        name: adest_sym,
        type_params: vec![],
        implements: vec![],
        fields: vec![HirField {
            def_id: DefId(83),
            name: valor_field,
            ty: int_ty,
            modifier: None,
            sponte: false,
            init: None,
            annotations: vec![],
            span,
        }],
        methods: vec![],
    };
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(84),
            name: local_sym,
            ty: Some(forsitan_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(2),
                def_id: DefId(80),
                kind: HirItemKind::Struct(forsitan_struct),
                annotations: vec![],
                span,
            },
            HirItem {
                id: HirId(3),
                def_id: DefId(81),
                kind: HirItemKind::Struct(adest_struct),
                annotations: vec![],
                span,
            },
        ],
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );

    let chain = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::OptionalChain(
            Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::OptionalChain(
                    Box::new(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Path(DefId(84)),
                        ty: Some(forsitan_ty),
                        span,
                    }),
                    radix_hir::HirOptionalChainKind::Member(adest_field),
                ),
                ty: Some(opt_adest),
                span,
            }),
            radix_hir::HirOptionalChainKind::Member(valor_field),
        ),
        ty: Some(opt_int),
        span,
    };
    let mut writer = CodeWriter::new();
    super::super::write_scribe_arg_value(&codegen, &chain, &mut writer, false).unwrap();
    assert_eq!(
        writer.finish(),
        "((Optional.some(l_forsitan.adest.valor)).map { String(describing: $0) } ?? \"nihil\")"
    );
}

#[test]
fn scribe_optional_chain_call_with_non_optional_return_wraps_in_optional_some() {
    let mut interner = Interner::new();
    let box_sym = interner.intern("Capsa");
    let method_sym = interner.intern("valor");
    let local_sym = interner.intern("capsa");
    let mut types = TypeTable::new();
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let opt_int = types.option(int_ty);
    let box_ty = types.intern(radix_types::Type::Struct(DefId(90)));
    let fn_ty = types.intern(radix_types::Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let opt_fn_ty = types.option(fn_ty);
    let span = Span::new(0, 0);

    let capsa_struct = HirStruct {
        name: box_sym,
        type_params: vec![],
        implements: vec![],
        fields: vec![],
        methods: vec![],
    };
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(91),
            name: local_sym,
            ty: Some(box_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(2),
            def_id: DefId(90),
            kind: HirItemKind::Struct(capsa_struct),
            annotations: vec![],
            span,
        }],
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );

    let callee = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::OptionalChain(
            Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Path(DefId(91)),
                ty: Some(box_ty),
                span,
            }),
            radix_hir::HirOptionalChainKind::Member(method_sym),
        ),
        ty: Some(opt_fn_ty),
        span,
    };
    let call = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Call(Box::new(callee), vec![], vec![], None),
        ty: Some(opt_int),
        span,
    };
    let mut writer = CodeWriter::new();
    super::super::write_scribe_arg_value(&codegen, &call, &mut writer, false).unwrap();
    assert_eq!(
        writer.finish(),
        "((Optional.some(l_capsa.valor())).map { String(describing: $0) } ?? \"nihil\")"
    );
}

#[test]
fn scribe_optional_chain_call_with_optional_return_omits_optional_some() {
    let mut interner = Interner::new();
    let box_sym = interner.intern("Capsa");
    let method_sym = interner.intern("fortasse");
    let local_sym = interner.intern("capsa");
    let mut types = TypeTable::new();
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let opt_int = types.option(int_ty);
    let box_ty = types.intern(radix_types::Type::Struct(DefId(92)));
    let fn_ty = types.intern(radix_types::Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![],
        ret: opt_int,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let opt_fn_ty = types.option(fn_ty);
    let span = Span::new(0, 0);

    let capsa_struct = HirStruct {
        name: box_sym,
        type_params: vec![],
        implements: vec![],
        fields: vec![],
        methods: vec![],
    };
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(93),
            name: local_sym,
            ty: Some(box_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(2),
            def_id: DefId(92),
            kind: HirItemKind::Struct(capsa_struct),
            annotations: vec![],
            span,
        }],
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );

    let callee = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::OptionalChain(
            Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Path(DefId(93)),
                ty: Some(box_ty),
                span,
            }),
            radix_hir::HirOptionalChainKind::Member(method_sym),
        ),
        ty: Some(opt_fn_ty),
        span,
    };
    let call = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Call(Box::new(callee), vec![], vec![], None),
        ty: Some(opt_int),
        span,
    };
    let mut writer = CodeWriter::new();
    super::super::write_scribe_arg_value(&codegen, &call, &mut writer, false).unwrap();
    assert_eq!(
        writer.finish(),
        "((l_capsa.fortasse()).map { String(describing: $0) } ?? \"nihil\")"
    );
}

#[test]
fn sponte_valor_param_type_checks_do_not_force_unwrap() {
    let mut interner = Interner::new();
    let fn_sym = interner.intern("proba");
    let param_sym = interner.intern("v");
    let types = TypeTable::new();
    let valor = types.primitive(radix_types::Primitive::Value);
    let nihil = types.primitive(radix_types::Primitive::None);
    let text = types.primitive(radix_types::Primitive::String);
    let bivalens = types.primitive(radix_types::Primitive::Bool);
    let span = Span::new(0, 0);

    let func = radix_hir::HirFunction {
        name: fn_sym,
        type_params: vec![],
        params: vec![radix_hir::HirParam {
            def_id: DefId(95),
            name: param_sym,
            ty: valor,
            mode: radix_hir::HirParamMode::Mut,
            sponte: true,
            optional: true,
            default: None,
            span,
        }],
        cli_args: None,
        ret_ty: Some(bivalens),
        err_ty: None,
        body: None,
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(94),
            kind: HirItemKind::Function(Box::new(func)),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );
    let param_use = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(95)),
        ty: Some(valor),
        span,
    };

    let check = |positive: bool, target_ty: radix_types::TypeId| {
        let mut writer = CodeWriter::new();
        let expr = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::TypeCheck {
                positive,
                expr: Box::new(param_use.clone()),
                ty: target_ty,
            },
            ty: Some(bivalens),
            span,
        };
        super::generate_expr(&codegen, &expr, &mut writer).unwrap();
        writer.finish()
    };

    assert_eq!(check(true, nihil), "(p_v.map(faberValorIsNihil) ?? true)");
    assert_eq!(
        check(false, nihil),
        "(p_v.map { !faberValorIsNihil($0) } ?? false)"
    );
    assert_eq!(check(true, text), "(p_v.map(faberValorIsS) ?? false)");
    assert_eq!(check(false, text), "!(p_v.map(faberValorIsS) ?? false)");
}

#[test]
fn error_message_field_on_text_and_unknown_lowers_to_identity() {
    let mut interner = Interner::new();
    let err_sym = interner.intern("err");
    let nuntius_sym = interner.intern("nuntius");
    let types = TypeTable::new();
    let textus = types.primitive(radix_types::Primitive::String);
    let ignotum = types.primitive(radix_types::Primitive::Unknown);
    let span = Span::new(0, 0);

    let local_err = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(101),
            name: err_sym,
            ty: Some(textus),
            mutable: false,
            init: None,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(vec![local_err], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    );

    for receiver_ty in [textus, ignotum] {
        let field_expr = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Field(
                Box::new(HirExpression {
                    id: HirId(3),
                    kind: HirExpressionKind::Path(DefId(101)),
                    ty: Some(receiver_ty),
                    span,
                }),
                nuntius_sym,
            ),
            ty: Some(textus),
            span,
        };
        let mut writer = CodeWriter::new();
        super::generate_expr(&codegen, &field_expr, &mut writer).unwrap();
        assert_eq!(writer.finish(), "l_err");
    }
}

#[test]
fn package_named_hir_calls_emit_positionally() {
    let (mut codegen, label, method) = codegen_with_struct("context", "room", leak_table());
    codegen.set_output_mode(crate::OutputMode::PackageMember, Some("Position"));
    codegen.names.register_def(DefId(42), method);
    let mut arg = approx_arg(1.0, codegen.types.primitive(radix_types::Primitive::Float));
    arg.name = Some(label);
    let mut writer = CodeWriter::new();
    let callee = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(42)),
        ty: None,
        span: Span::new(0, 0),
    };
    super::super::call::generate_call_expr(
        &codegen,
        HirId(11),
        &callee,
        &[arg.clone()],
        None,
        &mut writer,
    )
    .unwrap();
    assert_eq!(writer.finish(), "room(1.0)");

    codegen.set_alias_namespaces(&std::collections::HashMap::from([(
        DefId(42),
        "Position".to_owned(),
    )]));
    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &callee, method, &[arg], &mut writer).unwrap();
    assert_eq!(writer.finish(), "Position.room(1.0)");
}

#[test]
fn narrowed_optional_struct_field_emits_force_unwrap() {
    let mut owned_types = TypeTable::new();
    let float_ty = owned_types.primitive(radix_types::Primitive::Float);
    let opt_float = owned_types.intern(radix_types::Type::Option(float_ty));
    let events_def = DefId(10);
    let events_ty = owned_types.intern(radix_types::Type::Struct(events_def));
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));

    let mut interner = Interner::new();
    let events_sym = interner.intern("Events");
    let field_sym = interner.intern("warn_crossed");
    let param_sym = interner.intern("events");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let hir = HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: events_def,
            kind: radix_hir::HirItemKind::Struct(radix_hir::HirStruct {
                name: events_sym,
                type_params: vec![],
                fields: vec![radix_hir::HirField {
                    def_id: DefId(11),
                    name: field_sym,
                    ty: opt_float,
                    modifier: Some(radix_syntax::FieldModifier::Let),
                    sponte: false,
                    init: None,
                    annotations: vec![],
                    span: Span::new(0, 0),
                }],
                methods: vec![],
                implements: vec![],
            }),
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    let local_def = DefId(12);
    codegen.names.register_def(local_def, param_sym);

    let narrowed_field = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Path(local_def),
                ty: Some(events_ty),
                span: Span::new(0, 0),
            }),
            field_sym,
        ),
        ty: Some(float_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    super::super::generate_expr(&codegen, &narrowed_field, &mut writer).unwrap();
    assert_eq!(writer.finish(), "events.warn_crossed!");

    let unnarrowed_field = HirExpression {
        ty: Some(opt_float),
        ..narrowed_field
    };
    let mut writer = CodeWriter::new();
    super::super::generate_expr(&codegen, &unnarrowed_field, &mut writer).unwrap();
    assert_eq!(writer.finish(), "events.warn_crossed");
}

#[test]
fn char_classification_and_list_string_join_intrinsics_lower() {
    let mut owned_types = TypeTable::new();
    let one = owned_types.intern_index(radix_types::IndexExpr::Literal(1));
    let char_ty = owned_types.bounded_textus(one);
    let string_ty = owned_types.primitive(radix_types::Primitive::String);
    let list_string_ty = owned_types.intern(radix_types::Type::Array(string_ty));
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));

    let mut interner = Interner::new();
    let ch_sym = interner.intern("ch");
    let parts_sym = interner.intern("parts");
    let sep_sym = interner.intern("+");
    let letter = interner.intern("letter");
    let digit = interner.intern("digit");
    let join = interner.intern("conglutina");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    codegen.names.register_def(DefId(1), ch_sym);
    codegen.names.register_def(DefId(2), parts_sym);

    let ch_recv = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(char_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &ch_recv, letter, &[], &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "(FaberBoundedString.read(ch)).unicodeScalars.first!.properties.isAlphabetic"
    );

    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &ch_recv, digit, &[], &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "(FaberBoundedString.read(ch)).unicodeScalars.first!.properties.generalCategory == .decimalNumber"
    );

    let list_recv = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(2)),
        ty: Some(list_string_ty),
        span: Span::new(0, 0),
    };
    let sep_arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::String(sep_sym)),
            ty: Some(string_ty),
            span: Span::new(0, 0),
        },
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &list_recv, join, &[sep_arg], &mut writer).unwrap();
    assert_eq!(writer.finish(), "parts.joined(separator: \"+\")");
}

#[test]
fn decimal_superscript_power_traps_fatally_inside_failable_frame() {
    let mut owned_types = TypeTable::new();
    let d64_ty = owned_types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::D64,
    ));
    let inf_ty = owned_types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::Inf,
    ));
    let signed_ty = owned_types.primitive(Primitive::Signed);
    let types: &'static TypeTable = Box::leak(Box::new(owned_types));

    let mut interner = Interner::new();
    let d_sym = interner.intern("d");
    let glyph_pow = interner.intern("__faber_glyph_power:direct");
    let method_pow = interner.intern("power");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    codegen.names.register_def(DefId(10), d_sym);
    codegen.replace_in_failable_fn(true);

    let recv = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(10)),
        ty: Some(d64_ty),
        span: Span::new(0, 0),
    };
    let exp_arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(11),
            kind: HirExpressionKind::Unary(
                radix_hir::HirUnOp::Neg,
                Box::new(HirExpression {
                    id: HirId(12),
                    kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                    ty: Some(signed_ty),
                    span: Span::new(0, 0),
                }),
            ),
            ty: Some(signed_ty),
            span: Span::new(0, 0),
        },
        span: Span::new(0, 0),
    };

    let mut glyph_writer = CodeWriter::new();
    generate_method_call_expr(
        &codegen,
        &recv,
        glyph_pow,
        &[exp_arg.clone()],
        &mut glyph_writer,
    )
    .unwrap();
    let glyph_out = glyph_writer.finish();
    assert!(
        glyph_out.contains("faberDecStore(")
            && glyph_out.contains("faberFail(\"integer power failed: negative exponent\", 70)"),
        "direct decimal superscript power must trap fatally:\n{glyph_out}"
    );
    assert!(
        !glyph_out.contains("FaberRuntimeError") && !glyph_out.contains("try "),
        "direct decimal superscript power must not emit recoverable throws/try:\n{glyph_out}"
    );

    let mut method_writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &recv, method_pow, &[exp_arg], &mut method_writer).unwrap();
    let method_out = method_writer.finish();
    assert!(
        method_out.contains("try { () throws -> FaberDec")
            && method_out.contains("throw FaberRuntimeError.error"),
        "explicit decimal .power(n) must keep throwing recovery path:\n{method_out}"
    );

    let mut inf_interner = Interner::new();
    let n_sym = inf_interner.intern("n");
    let inf_glyph_pow = inf_interner.intern("__faber_glyph_power:direct");
    let inf_method_pow = inf_interner.intern("power");
    let inf_interner: &'static Interner = Box::leak(Box::new(inf_interner));
    let inf_hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut inf_codegen = SwiftCodegen::new(Box::leak(Box::new(inf_hir)), types, inf_interner);
    inf_codegen.names.register_def(DefId(20), n_sym);
    inf_codegen.replace_in_failable_fn(true);

    let inf_recv = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Path(DefId(20)),
        ty: Some(inf_ty),
        span: Span::new(0, 0),
    };
    let inf_exp = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(21),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(2)),
            ty: Some(signed_ty),
            span: Span::new(0, 0),
        },
        span: Span::new(0, 0),
    };
    let mut inf_glyph_writer = CodeWriter::new();
    generate_method_call_expr(
        &inf_codegen,
        &inf_recv,
        inf_glyph_pow,
        &[inf_exp.clone()],
        &mut inf_glyph_writer,
    )
    .unwrap();
    let inf_glyph_out = inf_glyph_writer.finish();
    assert!(
        inf_glyph_out.starts_with("faberMPow(") && !inf_glyph_out.contains("try "),
        "direct inf superscript power must emit fatal faberMPow:\n{inf_glyph_out}"
    );
    let mut inf_method_writer = CodeWriter::new();
    generate_method_call_expr(
        &inf_codegen,
        &inf_recv,
        inf_method_pow,
        &[inf_exp],
        &mut inf_method_writer,
    )
    .unwrap();
    assert!(
        inf_method_writer.finish().starts_with("faberMPow("),
        "inf .power(n) must also emit faberMPow"
    );
}
