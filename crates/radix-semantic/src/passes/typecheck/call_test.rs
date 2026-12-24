//! Companion unit tests for `TypeChecker::check_call` dispatch and exit-path invariants.
//!
//! These tests directly exercise `TypeChecker::check_call` on constructed HIR expressions and
//! checker state so internal invariants — argument traversal on recovery vs non-traversal on
//! concrete non-callable fallback, `callee.ty` annotation on optional-chain methods, GPU builtin
//! check ordering, variant constructor witness substitution and named field validation, and
//! selective field-walk / namespace dispatch — stay locked across refactors.

use super::test_support::{args_have_no_legacy_message, semantic_error_has_id, test_span};
use super::{
    DefId, FuncSig, HirExpression, HirExpressionKind, HirId, HirLiteral, InferVar, NumericWidth,
    ParamType, Primitive, Resolver, SemanticErrorKind, SemanticParamMode, StructInfo, Type,
    TypeChecker, TypeId, TypeTable,
};
use crate::file_interface::InterfaceUnavailable;
use handroll::FxHashMap;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirCallArg, HirOptionalChainKind};
use radix_lexer::Interner;
use radix_target::Target;
use radix_types::{AppliedArg, MirKernelBuiltin};

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: test_span(),
    }
}

fn int_arg(id: u32, value: u64) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: expr(id, HirExpressionKind::Literal(HirLiteral::Int(value))),
        span: test_span(),
    }
}

fn named_arg(id: u32, name: radix_lexer::Symbol, kind: HirExpressionKind) -> HirCallArg {
    HirCallArg {
        name: Some(name),
        spread: false,
        marker: None,
        expr: expr(id, kind),
        span: test_span(),
    }
}

fn simple_sig(params: Vec<TypeId>, ret: TypeId) -> FuncSig {
    FuncSig {
        type_params: Vec::new(),
        params: params
            .into_iter()
            .map(|ty| ParamType {
                ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect(),
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

fn has_id(checker: &TypeChecker<'_>, expected: DiagnosticId) -> bool {
    checker
        .errors
        .iter()
        .any(|err| semantic_error_has_id(err, expected))
}

#[test]
fn literal_template_with_explicit_type_args_rejects_and_checks_args() {
    let mut interner = Interner::new();
    let payload = interner.intern("00");
    let literals = [
        HirLiteral::String(payload),
        HirLiteral::Ascii(payload),
        HirLiteral::Bytes(payload),
    ];

    for literal in literals {
        let mut types = TypeTable::new();
        let resolver = Resolver::new();
        let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
        let num_ty = checker.number_type();

        let mut callee = expr(0, HirExpressionKind::Literal(literal));
        let mut args = vec![int_arg(1, 7)];

        let result = checker.check_call(&mut callee, &[num_ty], &mut args, None);

        assert_eq!(result, checker.error_type);
        assert!(has_id(&checker, DiagnosticId::TemplateApplicationTypeArgs));
        assert!(
            args[0].expr.ty.is_some(),
            "rejected template application must still typecheck argument expressions"
        );
    }
}

#[test]
fn ascii_and_bytes_literals_reject_template_application_and_check_args() {
    let mut interner = Interner::new();
    let payload = interner.intern("41");

    for (literal, expected_id) in [
        (
            HirLiteral::Ascii(payload),
            DiagnosticId::AsciiLiteralTemplateApplication,
        ),
        (
            HirLiteral::Bytes(payload),
            DiagnosticId::BytesLiteralTemplateApplication,
        ),
    ] {
        let mut types = TypeTable::new();
        let resolver = Resolver::new();
        let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

        let mut callee = expr(0, HirExpressionKind::Literal(literal));
        let mut args = vec![int_arg(1, 1)];

        let result = checker.check_call(&mut callee, &[], &mut args, None);

        assert_eq!(result, checker.error_type);
        assert!(has_id(&checker, expected_id));
        assert!(args[0].expr.ty.is_some());
    }
}

#[test]
fn string_literal_without_type_args_falls_through_without_checking_args() {
    let mut interner = Interner::new();
    let payload = interner.intern("hello");
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    let mut callee = expr(0, HirExpressionKind::Literal(HirLiteral::String(payload)));
    let mut args = vec![int_arg(1, 42)];

    let result = checker.check_call(&mut callee, &[], &mut args, None);

    assert_eq!(result, checker.error_type);
    assert!(has_id(&checker, DiagnosticId::SemanticCalleeNotCallable012));
    assert!(
        args[0].expr.ty.is_none(),
        "final concrete non-callable fallback must not traverse argument expressions"
    );
}

#[test]
fn optional_chain_method_wraps_result_once_and_annotates_callee() {
    let mut interner = Interner::new();
    let plain_name = interner.intern("plain");
    let opt_name = interner.intern("opt");
    let receiver_name = interner.intern("box_val");
    let struct_def = DefId(10);
    let receiver_def = DefId(11);

    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let opt_num_ty = types.option(num_ty);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let opt_struct_ty = types.option(struct_ty);

    let mut resolver = Resolver::new();
    resolver.register_unbound_symbol(crate::Symbol {
        def_id: receiver_def,
        name: receiver_name,
        kind: crate::SymbolKind::Local,
        ty: Some(opt_struct_ty),
        mutable: false,
        span: test_span(),
    });

    let mut methods = FxHashMap::default();
    methods.insert(plain_name, simple_sig(Vec::new(), num_ty));
    methods.insert(opt_name, simple_sig(Vec::new(), opt_num_ty));

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.nominals.structs.insert(
        struct_def,
        StructInfo {
            fields: FxHashMap::default(),
            methods,
            method_visibility: FxHashMap::default(),
        },
    );

    let mut plain_callee = expr(
        0,
        HirExpressionKind::OptionalChain(
            Box::new(expr(1, HirExpressionKind::Path(receiver_def))),
            HirOptionalChainKind::Member(plain_name),
        ),
    );
    let plain_ret = checker.check_call(&mut plain_callee, &[], &mut [], None);
    assert_eq!(plain_ret, opt_num_ty);
    assert_eq!(plain_callee.ty, Some(opt_num_ty));
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);

    let mut opt_callee = expr(
        2,
        HirExpressionKind::OptionalChain(
            Box::new(expr(3, HirExpressionKind::Path(receiver_def))),
            HirOptionalChainKind::Member(opt_name),
        ),
    );
    let opt_ret = checker.check_call(&mut opt_callee, &[], &mut [], None);
    assert_eq!(opt_ret, opt_num_ty);
    assert_eq!(opt_callee.ty, Some(opt_num_ty));
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
}

#[test]
fn optional_chain_unavailable_method_rejects_and_checks_args() {
    let mut interner = Interner::new();
    let method_name = interner.intern("pending");
    let struct_name = interner.intern("Box");
    let receiver_name = interner.intern("box_val");
    let struct_def = DefId(10);
    let receiver_def = DefId(11);

    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let opt_struct_ty = types.option(struct_ty);

    let mut resolver = Resolver::new();
    resolver.register_unbound_symbol(crate::Symbol {
        def_id: struct_def,
        name: struct_name,
        kind: crate::SymbolKind::Struct,
        ty: Some(struct_ty),
        mutable: false,
        span: test_span(),
    });
    resolver.register_unbound_symbol(crate::Symbol {
        def_id: receiver_def,
        name: receiver_name,
        kind: crate::SymbolKind::Local,
        ty: Some(opt_struct_ty),
        mutable: false,
        span: test_span(),
    });

    let mut methods = FxHashMap::default();
    methods.insert(method_name, simple_sig(vec![num_ty], num_ty));

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.nominals.structs.insert(
        struct_def,
        StructInfo {
            fields: FxHashMap::default(),
            methods,
            method_visibility: FxHashMap::default(),
        },
    );
    checker.callables.unavailable_methods.insert(
        (struct_def, method_name),
        vec![InterfaceUnavailable {
            target: None,
            reason: None,
        }],
    );

    let mut callee = expr(
        0,
        HirExpressionKind::OptionalChain(
            Box::new(expr(1, HirExpressionKind::Path(receiver_def))),
            HirOptionalChainKind::Member(method_name),
        ),
    );
    let mut args = vec![int_arg(2, 9)];

    let result = checker.check_call(&mut callee, &[], &mut args, None);

    assert_eq!(result, checker.error_type);
    assert!(!checker.errors.is_empty());
    assert!(args[0].expr.ty.is_some());
}

#[test]
fn gpu_builtin_returns_declared_signature_or_u32_fallback_in_device_function() {
    let mut interner = Interner::new();
    let builtin_name = interner.intern("global_invocation_x");
    let declared_def = DefId(20);
    let fallback_def = DefId(21);

    let mut types = TypeTable::new();
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let declared_fn_ty = types.intern(Type::Func(simple_sig(Vec::new(), u64_ty)));

    let mut resolver = Resolver::new();
    resolver.register_gpu_builtin(declared_def, MirKernelBuiltin::GlobalInvocationX);
    resolver.register_unbound_symbol(crate::Symbol {
        def_id: declared_def,
        name: builtin_name,
        kind: crate::SymbolKind::Function,
        ty: Some(declared_fn_ty),
        mutable: false,
        span: test_span(),
    });
    resolver.register_gpu_builtin(fallback_def, MirKernelBuiltin::GlobalInvocationY);

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.set_device_function_for_test(true);

    let mut declared_callee = expr(0, HirExpressionKind::Path(declared_def));
    assert_eq!(
        checker.check_call(&mut declared_callee, &[], &mut [], None),
        u64_ty
    );

    let mut fallback_callee = expr(1, HirExpressionKind::Path(fallback_def));
    assert_eq!(
        checker.check_call(&mut fallback_callee, &[], &mut [], None),
        u32_ty
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
}

#[test]
fn gpu_builtin_rejects_type_args_value_args_and_host_context_in_order() {
    let builtin_def = DefId(22);
    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);

    let mut resolver = Resolver::new();
    resolver.register_gpu_builtin(builtin_def, MirKernelBuiltin::GlobalInvocationX);

    // Explicit type args + value args: both diagnostics fire and arguments are typechecked.
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut callee = expr(0, HirExpressionKind::Path(builtin_def));
    let mut args = vec![int_arg(1, 5)];
    let result = checker.check_call(&mut callee, &[num_ty], &mut args, None);
    assert_eq!(result, checker.error_type);
    assert!(has_id(&checker, DiagnosticId::GpuBuiltinTypeArgs));
    assert!(has_id(&checker, DiagnosticId::GpuBuiltinExpectsNoArguments));
    assert!(args[0].expr.ty.is_some());

    // Explicit type args + 0 args outside device function: both diagnostics fire.
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut callee = expr(2, HirExpressionKind::Path(builtin_def));
    let result = checker.check_call(&mut callee, &[num_ty], &mut [], None);
    assert_eq!(result, checker.error_type);
    assert!(has_id(&checker, DiagnosticId::GpuBuiltinTypeArgs));
    assert!(has_id(
        &checker,
        DiagnosticId::GpuBuiltinDeviceFunctionRequired
    ));
}

#[test]
fn unavailable_path_rejects_and_checks_args() {
    let fn_def = DefId(30);
    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker
        .callables
        .functions
        .insert(fn_def, simple_sig(vec![num_ty], num_ty));
    checker.callables.unavailable_functions.insert(
        fn_def,
        vec![InterfaceUnavailable {
            target: None,
            reason: None,
        }],
    );

    let mut callee = expr(0, HirExpressionKind::Path(fn_def));
    let mut args = vec![int_arg(1, 3)];
    let result = checker.check_call(&mut callee, &[], &mut args, None);

    assert_eq!(result, checker.error_type);
    assert!(!checker.errors.is_empty());
    assert!(args[0].expr.ty.is_some());
}

#[test]
fn direct_function_call_checks_with_and_without_symbol_metadata() {
    let mut interner = Interner::new();
    let named_fn = DefId(40);
    let unnamed_fn = DefId(41);
    let fn_sym = interner.intern("add_one");

    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);

    let mut resolver = Resolver::new();
    resolver.register_unbound_symbol(crate::Symbol {
        def_id: named_fn,
        name: fn_sym,
        kind: crate::SymbolKind::Function,
        ty: None,
        mutable: false,
        span: test_span(),
    });

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker
        .callables
        .functions
        .insert(named_fn, simple_sig(vec![num_ty], bool_ty));
    checker
        .callables
        .functions
        .insert(unnamed_fn, simple_sig(vec![num_ty], num_ty));

    let mut named_callee = expr(0, HirExpressionKind::Path(named_fn));
    let mut named_args = vec![int_arg(1, 1)];
    assert_eq!(
        checker.check_call(&mut named_callee, &[], &mut named_args, None),
        bool_ty
    );

    let mut unnamed_callee = expr(2, HirExpressionKind::Path(unnamed_fn));
    let mut unnamed_args = vec![int_arg(3, 2)];
    assert_eq!(
        checker.check_call(&mut unnamed_callee, &[], &mut unnamed_args, None),
        num_ty
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
}

#[test]
fn variant_constructor_generic_substitutes_witnesses_and_checks_named_args() {
    let mut interner = Interner::new();
    let enum_def = DefId(50);
    let variant_def = DefId(51);
    let t_sym = interner.intern("T");
    let field_sym = interner.intern("val");

    let mut types = TypeTable::new();
    let t_param = types.intern(Type::Param(t_sym));
    let num_ty = types.primitive(Primitive::Int);
    let enum_base = types.intern(Type::Enum(enum_def));
    let expected_applied = types.intern(Type::Applied(enum_base, vec![AppliedArg::Type(num_ty)]));

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker
        .variants
        .variant_parent
        .insert(variant_def, enum_def);
    checker
        .variants
        .variant_fields
        .insert(variant_def, vec![t_param]);
    checker
        .variants
        .variant_field_names
        .insert(variant_def, vec![field_sym]);
    checker
        .nominals
        .type_params_by_def
        .insert(enum_def, vec![t_sym]);

    // Explicit witness matches named integer field.
    let mut callee = expr(0, HirExpressionKind::Path(variant_def));
    let mut ok_args = vec![named_arg(
        1,
        field_sym,
        HirExpressionKind::Literal(HirLiteral::Int(10)),
    )];
    let result = checker.check_call(&mut callee, &[num_ty], &mut ok_args, None);
    assert_eq!(result, expected_applied);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);

    // Expected applied enum supplies witness and catches mismatched argument type.
    let mut callee = expr(2, HirExpressionKind::Path(variant_def));
    let mut bad_args = vec![HirCallArg {
        name: Some(field_sym),
        spread: false,
        marker: None,
        expr: expr(3, HirExpressionKind::Literal(HirLiteral::Bool(true))),
        span: test_span(),
    }];
    let result = checker.check_call(&mut callee, &[], &mut bad_args, Some(expected_applied));
    assert_eq!(result, expected_applied);
    assert!(has_id(&checker, DiagnosticId::SemanticArgumentTypeMismatch));
}

#[test]
fn variant_constructor_non_generic_rejects_type_args_and_wrong_arity() {
    let mut interner = Interner::new();
    let enum_def = DefId(52);
    let variant_def = DefId(53);
    let field_sym = interner.intern("x");

    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let enum_ty = types.intern(Type::Enum(enum_def));

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker
        .variants
        .variant_parent
        .insert(variant_def, enum_def);
    checker
        .variants
        .variant_fields
        .insert(variant_def, vec![num_ty]);
    checker
        .variants
        .variant_field_names
        .insert(variant_def, vec![field_sym]);

    let mut callee = expr(0, HirExpressionKind::Path(variant_def));
    let mut args = Vec::new();
    let result = checker.check_call(&mut callee, &[num_ty], &mut args, None);

    assert_eq!(result, enum_ty);
    assert!(has_id(&checker, DiagnosticId::VariantConstructorTypeArgs));
    assert!(has_id(&checker, DiagnosticId::WrongNumberOfArguments));
}

#[test]
fn variant_constructor_named_args_validates_fields_and_errors() {
    let mut interner = Interner::new();
    let enum_def = DefId(54);
    let variant_def = DefId(55);
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");
    let bogus_sym = interner.intern("bogus");

    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let enum_ty = types.intern(Type::Enum(enum_def));

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker
        .variants
        .variant_parent
        .insert(variant_def, enum_def);
    checker
        .variants
        .variant_fields
        .insert(variant_def, vec![num_ty, bool_ty]);
    checker
        .variants
        .variant_field_names
        .insert(variant_def, vec![a_sym, b_sym]);

    // Valid out-of-order named fields pass cleanly.
    let mut callee = expr(0, HirExpressionKind::Path(variant_def));
    let mut ok_args = vec![
        named_arg(1, b_sym, HirExpressionKind::Literal(HirLiteral::Bool(true))),
        named_arg(2, a_sym, HirExpressionKind::Literal(HirLiteral::Int(3))),
    ];
    assert_eq!(
        checker.check_call(&mut callee, &[], &mut ok_args, None),
        enum_ty
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);

    // Duplicate, unknown, and mistyped named args each report their issue.
    let mut callee = expr(3, HirExpressionKind::Path(variant_def));
    let mut bad_args = vec![
        named_arg(
            4,
            a_sym,
            HirExpressionKind::Literal(HirLiteral::Bool(false)),
        ),
        named_arg(5, a_sym, HirExpressionKind::Literal(HirLiteral::Int(1))),
        named_arg(6, bogus_sym, HirExpressionKind::Literal(HirLiteral::Int(2))),
    ];
    assert_eq!(
        checker.check_call(&mut callee, &[], &mut bad_args, None),
        enum_ty
    );
    assert!(has_id(&checker, DiagnosticId::WrongNumberOfArguments));
    assert!(has_id(&checker, DiagnosticId::SemanticArgumentTypeMismatch));
    assert!(has_id(&checker, DiagnosticId::DuplicateVariantField));
    assert!(has_id(&checker, DiagnosticId::UnknownVariantField));
    assert!(!has_id(&checker, DiagnosticId::MissingVariantFieldName));
    assert!(bad_args.iter().all(|arg| arg.expr.ty.is_some()));
}

#[test]
fn variant_constructor_positional_argument_is_refused() {
    let mut interner = Interner::new();
    let enum_def = DefId(56);
    let variant_def = DefId(57);
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");

    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let enum_ty = types.intern(Type::Enum(enum_def));

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker
        .variants
        .variant_parent
        .insert(variant_def, enum_def);
    checker
        .variants
        .variant_fields
        .insert(variant_def, vec![num_ty, bool_ty]);
    checker
        .variants
        .variant_field_names
        .insert(variant_def, vec![a_sym, b_sym]);

    // A positional argument is the retired `Variant(...)` construction: the
    // route refuses it by name instead of building the enum, and still types
    // every argument expression.
    for (index, args) in [
        vec![int_arg(1, 1), int_arg(2, 2)],
        vec![
            named_arg(3, a_sym, HirExpressionKind::Literal(HirLiteral::Int(1))),
            int_arg(4, 1),
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let errors_before = checker.errors.len();
        let mut callee = expr(index as u32, HirExpressionKind::Path(variant_def));
        let mut args = args;
        assert_eq!(
            checker.check_call(&mut callee, &[], &mut args, Some(enum_ty)),
            checker.error_type,
            "call {index}"
        );
        let reported = &checker.errors[errors_before..];
        assert!(
            reported
                .iter()
                .any(|err| semantic_error_has_id(err, DiagnosticId::PositionalVariantConstructor)),
            "call {index}: {reported:?}"
        );
        assert!(
            reported
                .iter()
                .all(|err| semantic_error_has_id(err, DiagnosticId::PositionalVariantConstructor)),
            "call {index}: {reported:?}"
        );
        assert!(args.iter().all(|arg| arg.expr.ty.is_some()));
    }
    assert_ne!(enum_ty, checker.error_type);
}

#[test]
fn selective_field_walk_template_unresolved_rejects_and_checks_args() {
    let mut interner = Interner::new();
    let ns_sym = interner.intern("mod_a");
    let member_sym = interner.intern("walk");
    let binding_def = DefId(60);

    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    resolver.bind_selective_field_walk_template(binding_def, ns_sym, member_sym);

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let mut callee = expr(0, HirExpressionKind::Path(binding_def));
    let mut args = vec![int_arg(1, 1)];
    let result = checker.check_call(&mut callee, &[], &mut args, None);

    assert_eq!(result, checker.error_type);
    assert!(has_id(
        &checker,
        DiagnosticId::ForLoopCampiTemplateCallUnresolved
    ));
    assert!(args[0].expr.ty.is_some());
}

#[test]
fn namespace_binding_call_rejects_and_checks_args() {
    let mut interner = Interner::new();
    let ns_sym = interner.intern("ns");
    let ns_def = DefId(70);

    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    resolver.register_unbound_symbol(crate::Symbol {
        def_id: ns_def,
        name: ns_sym,
        kind: crate::SymbolKind::Module,
        ty: None,
        mutable: false,
        span: test_span(),
    });

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let mut callee = expr(0, HirExpressionKind::Path(ns_def));
    let mut args = vec![int_arg(1, 5)];
    let result = checker.check_call(&mut callee, &[], &mut args, None);

    assert_eq!(result, checker.error_type);
    assert!(has_id(&checker, DiagnosticId::NamespaceNotCallable));
    assert!(args[0].expr.ty.is_some());
}

#[test]
fn general_callee_dispatches_function_inferred_dynamic_and_non_callable() {
    let mut interner = Interner::new();
    let fn_val_def = DefId(80);
    let infer_val_def = DefId(81);
    let dyn_val_def = DefId(82);

    let mut types = TypeTable::new();
    let num_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let ignotum_ty = types.primitive(Primitive::Unknown);
    let fn_ty = types.intern(Type::Func(simple_sig(vec![num_ty], bool_ty)));
    let infer_ty = types.intern(Type::Infer(InferVar(0)));

    let mut resolver = Resolver::new();
    for (def_id, name, ty) in [
        (fn_val_def, "f", fn_ty),
        (infer_val_def, "g", infer_ty),
        (dyn_val_def, "d", ignotum_ty),
    ] {
        resolver.register_unbound_symbol(crate::Symbol {
            def_id,
            name: interner.intern(name),
            kind: crate::SymbolKind::Local,
            ty: Some(ty),
            mutable: false,
            span: test_span(),
        });
    }

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    // Function-typed value dispatches through signature_from_type.
    let mut fn_callee = expr(0, HirExpressionKind::Path(fn_val_def));
    let mut fn_args = vec![int_arg(1, 7)];
    assert_eq!(
        checker.check_call(&mut fn_callee, &[], &mut fn_args, None),
        bool_ty
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);

    // Explicit type args on inferred callee reject with inferred_callee_type_args and check args.
    let mut infer_callee = expr(2, HirExpressionKind::Path(infer_val_def));
    let mut infer_args = vec![int_arg(3, 8)];
    assert_eq!(
        checker.check_call(&mut infer_callee, &[num_ty], &mut infer_args, None),
        checker.error_type
    );
    assert!(has_id(&checker, DiagnosticId::InferredCalleeTypeArgs));
    assert!(infer_args[0].expr.ty.is_some());

    // Ignotum callee returns ignotum without type args, and rejects explicit type args.
    let mut dyn_callee = expr(4, HirExpressionKind::Path(dyn_val_def));
    let mut dyn_args = vec![int_arg(5, 9)];
    assert_eq!(
        checker.check_call(&mut dyn_callee, &[], &mut dyn_args, None),
        ignotum_ty
    );
    assert!(dyn_args[0].expr.ty.is_some());

    let mut dyn_callee_bad = expr(6, HirExpressionKind::Path(dyn_val_def));
    let mut dyn_args_bad = vec![int_arg(7, 10)];
    assert_eq!(
        checker.check_call(&mut dyn_callee_bad, &[num_ty], &mut dyn_args_bad, None),
        checker.error_type
    );
    assert!(has_id(&checker, DiagnosticId::DynamicCalleeTypeArgs));
    assert!(dyn_args_bad[0].expr.ty.is_some());

    // Concrete non-callable callee reports callee_not_callable without traversing args.
    let mut int_callee = expr(8, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let mut skipped_args = vec![int_arg(9, 11)];
    assert_eq!(
        checker.check_call(&mut int_callee, &[], &mut skipped_args, None),
        checker.error_type
    );
    assert!(checker.errors.iter().any(|err| {
        err.kind == SemanticErrorKind::NonCallable
            && semantic_error_has_id(
                err,
                radix_diagnostics::DiagnosticId::SemanticCalleeNotCallable012,
            )
            && args_have_no_legacy_message(&err.args)
    }));
    assert!(skipped_args[0].expr.ty.is_none());
}

#[test]
fn variant_constructor_named_fields_scale_and_keep_first_declaration() {
    for count in [1, 2, 8, 64, 128] {
        let fields = (0..count)
            .map(|i| format!("signatus field{i}\n"))
            .collect::<String>();
        let args = (0..count)
            .rev()
            .map(|i| format!("field{i} = 1"))
            .collect::<Vec<_>>()
            .join(", ");
        let source = format!(
            "discretio Forma {{ Plena {{ {fields} }} }}\nfunctio construct() → Forma {{ redde finge Plena {{ {args} }} ∷ Forma }}"
        );
        let _ = crate::test_support::analyze_ok_la(&source);
        let mut interner = Interner::new();
        let names: Vec<_> = (0..count)
            .map(|i| interner.intern(&format!("field{i}")))
            .collect();
        let unknown = interner.intern("unknown");
        let enum_def = DefId(950);
        let variant_def = DefId(951);
        let mut types = TypeTable::new();
        let num = types.primitive(Primitive::Int);
        let boolean = types.primitive(Primitive::Bool);
        let enum_ty = types.intern(Type::Enum(enum_def));
        let resolver = Resolver::new();
        let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
        checker
            .variants
            .variant_parent
            .insert(variant_def, enum_def);
        checker
            .variants
            .variant_fields
            .insert(variant_def, vec![num; count]);
        checker
            .variants
            .variant_field_names
            .insert(variant_def, names.clone());
        let mut args: Vec<_> = names
            .iter()
            .rev()
            .enumerate()
            .map(|(i, &name)| {
                named_arg(
                    i as u32 + 1,
                    name,
                    HirExpressionKind::Literal(HirLiteral::Int(1)),
                )
            })
            .collect();
        let mut callee = expr(0, HirExpressionKind::Path(variant_def));
        assert_eq!(
            checker.check_call(&mut callee, &[], &mut args, None),
            enum_ty
        );
        assert!(
            checker.errors.is_empty(),
            "count={count}: {:?}",
            checker.errors
        );

        // Make the final declaration repeat the first with a different type.
        // A lookup must still select the first declaration on either path.
        if count > 1 {
            let mut duplicate_names = names.clone();
            duplicate_names[count - 1] = names[0];
            let mut field_types = vec![num; count];
            field_types[count - 1] = boolean;
            checker
                .variants
                .variant_field_names
                .insert(variant_def, duplicate_names);
            checker
                .variants
                .variant_fields
                .insert(variant_def, field_types);
            let mut first = vec![named_arg(
                500,
                names[0],
                HirExpressionKind::Literal(HirLiteral::Int(1)),
            )];
            checker.check_call(&mut callee, &[], &mut first, None);
            assert!(
                !has_id(&checker, DiagnosticId::SemanticArgumentTypeMismatch),
                "count={count}"
            );
        }
        let mut bad = vec![
            named_arg(
                501,
                names[0],
                HirExpressionKind::Literal(HirLiteral::Bool(true)),
            ),
            named_arg(
                502,
                names[0],
                HirExpressionKind::Literal(HirLiteral::Int(1)),
            ),
            named_arg(503, unknown, HirExpressionKind::Literal(HirLiteral::Int(1))),
        ];
        checker.check_call(&mut callee, &[], &mut bad, None);
        assert!(has_id(&checker, DiagnosticId::SemanticArgumentTypeMismatch));
        assert!(has_id(&checker, DiagnosticId::DuplicateVariantField));
        assert!(has_id(&checker, DiagnosticId::UnknownVariantField));
        assert!(has_id(&checker, DiagnosticId::WrongNumberOfArguments));
        assert!(bad.iter().all(|arg| arg.expr.ty.is_some()));
    }
}
