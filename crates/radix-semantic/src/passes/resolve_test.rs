//! Coverage for the resolve pass.
//!
//! These tests prove that the second AST pass resolves names and type aliases
//! in the typed resolver and digests file-interface type snapshots.

use super::{Resolver, SemanticErrorKind, TypeTable, resolve};
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceLibraryIdentity,
    InterfaceMemberKind, InterfaceMethodExport, InterfaceNominalKind, InterfaceNominalType,
    InterfaceStructExport, InterfaceStructField, InterfaceTypeSnapshot,
};
use crate::passes::collect;
use crate::test_support::args_have_no_legacy_message;
use crate::{Primitive, SemanticParamMode, Type};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{Interner, Span};
use radix_parser::parse;
use radix_syntax::{
    BlockStmt, Expr, ExprKind, FuncDecl, GenericArgExpr, IfBody, Param, Program, Stmt, StmtKind,
    TypeExpr, TypeExprKind,
};

fn ident(interner: &mut Interner, name: &str) -> radix_syntax::Ident {
    radix_syntax::Ident {
        name: interner.intern(name),
        span: Span::default(),
    }
}

fn stmt(kind: StmtKind) -> Stmt {
    Stmt {
        id: 0,
        kind,
        span: Span::default(),
        annotations: Vec::new(),
        leading_trivia: Vec::new(),
        trailing_comment: None,
    }
}

fn program(statements: Vec<Stmt>) -> Program {
    Program {
        statements,
        shaped_operator_spans: Vec::new(),
        end_trivia: Vec::new(),
        span: Span::default(),
        region: None,
    }
}

fn expect_structured_error<'a>(
    errors: &'a [crate::SemanticError],
    kind: SemanticErrorKind,
    id: DiagnosticId,
) -> &'a crate::SemanticError {
    let err = errors
        .iter()
        .find(|err| err.kind == kind && err.diagnostic_id == Some(id))
        .expect("structured resolve diagnostic");
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated resolve diagnostic should not choose prose at emit site"
    );
    err
}

fn expect_diagnostic<'a>(
    diagnostics: &'a [crate::SemanticError],
    code: &str,
    id: DiagnosticId,
) -> &'a crate::SemanticError {
    let diag = diagnostics
        .iter()
        .find(|d| crate::semantic_spec(d.kind).code == code && d.diagnostic_id == Some(id))
        .unwrap_or_else(|| panic!("diagnostic {code}.{id:?} not found"));
    assert!(
        args_have_no_legacy_message(&diag.args),
        "migrated diagnostic should not choose prose at emit site"
    );
    diag
}

fn compile_and_expect(source: &str, code: &str, id: DiagnosticId) -> Vec<crate::SemanticError> {
    let result = crate::test_support::analyze_source_la(source);
    if code.starts_with("PARSE") {
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(id)),
            "parse diagnostic {code}.{id:?} not found: {:?}",
            result.diagnostics
        );
        return result.diagnostics.clone();
    }
    expect_diagnostic(&result.diagnostics, code, id);
    result.diagnostics.clone()
}

fn compile_ok(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_ok_la(source)
}

fn named_type(name: radix_syntax::Ident, interner: &Interner) -> TypeExpr {
    let builtin_head =
        radix_types::BuiltinTypeHead::from_canonical_name(interner.resolve(name.name))
            .map(radix_types::BuiltinTypeHead::to_syntax);
    TypeExpr {
        nullable: false,
        mode: None,
        kind: TypeExprKind::Named(name, Vec::new()),
        builtin_head,
        span: Span::default(),
        form: radix_syntax::TypeFormLevel::LONG,
        iuncta_label: None,
    }
}

fn named_type_with_params(
    name: radix_syntax::Ident,
    params: Vec<TypeExpr>,
    interner: &Interner,
) -> TypeExpr {
    let builtin_head =
        radix_types::BuiltinTypeHead::from_canonical_name(interner.resolve(name.name))
            .map(radix_types::BuiltinTypeHead::to_syntax);
    TypeExpr {
        nullable: false,
        mode: None,
        kind: TypeExprKind::Named(name, params.into_iter().map(GenericArgExpr::Type).collect()),
        builtin_head,
        span: Span::default(),
        form: radix_syntax::TypeFormLevel::LONG,
        iuncta_label: None,
    }
}

fn func_with_param_type(interner: &mut Interner, ty: TypeExpr) -> Program {
    let param = Param {
        sponte: false,
        mode: radix_syntax::AstParamMode::Owned,
        is_rest: false,
        ty,
        name: ident(interner, "value"),
        alias: None,
        default: None,
        span: Span::default(),
    };
    let func = FuncDecl {
        name: ident(interner, "f"),
        type_params: Vec::new(),
        params: vec![param],
        modifiers: Vec::new(),
        posture: radix_syntax::CallablePosture::SyncFinite,
        ret: None,
        err: None,
        body: Some(BlockStmt {
            statements: Vec::new(),
            end_trivia: Vec::new(),
            opener_comment: None,
            span: Span::default(),
        }),
        annotations: Vec::new(),
        leading_trivia: Vec::new(),
        kernel_head: false,
        is_arena: false,
    };
    program(vec![stmt(StmtKind::Func(func))])
}

#[test]
fn semantic_undefined_variable_suggests_visible_name() {
    let parsed = parse(crate::test_support::lex_latin(
        r#"
incipit {
  sit _ greeting ← "salve"
  nota greting
}
"#,
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");
    let err = expect_structured_error(
        &errors,
        SemanticErrorKind::VariableUndefined,
        DiagnosticId::UnknownIdentifier,
    );

    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "spelling" && arg.value == "greting")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "suggestion" && arg.value == "greeting")
    );
}

#[test]
fn semantic_undefined_variable_does_not_suggest_distant_visible_name() {
    let parsed = parse(crate::test_support::lex_latin(
        r#"
incipit {
  sit _ greeting ← "salve"
  nota zz
}
"#,
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");
    let err = expect_structured_error(
        &errors,
        SemanticErrorKind::VariableUndefined,
        DiagnosticId::UnknownIdentifier,
    );

    assert!(
        err.args.iter().all(|arg| arg.name != "suggestion"),
        "distant name should not produce suggestion args: {err:?}"
    );
}

#[test]
fn semantic_name_suggestion_skips_edit_distance_for_impossible_lengths() {
    let parsed = parse(crate::test_support::lex_latin(
        r#"
incipit {
  sit _ greeting ← "salve"
}
"#,
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");
    let hostile = "x".repeat(1_000_000);

    assert_eq!(
        resolve::semantic_name_suggestion(&resolver, &parsed.interner, &hostile),
        None
    );
}

#[test]
fn semantic_undefined_variables_reuse_suggestion_cache() {
    let parsed = parse(crate::test_support::lex_latin(
        r#"
incipit {
  sit _ greeting ← "salve"
  sit _ farewell ← "vale"
  nota greting
  nota farewel
}
"#,
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");
    let mut suggestions: Vec<(String, String)> = errors
        .iter()
        .filter(|err| err.kind == SemanticErrorKind::VariableUndefined)
        .map(|err| {
            let spelling = err
                .args
                .iter()
                .find(|arg| arg.name == "spelling")
                .expect("undefined-variable error carries spelling arg")
                .value
                .clone();
            let suggestion = err
                .args
                .iter()
                .find(|arg| arg.name == "suggestion")
                .expect("undefined-variable error carries suggestion arg")
                .value
                .clone();
            (spelling, suggestion)
        })
        .collect();
    suggestions.sort_unstable();
    assert_eq!(
        suggestions,
        vec![
            ("farewel".to_owned(), "farewell".to_owned()),
            ("greting".to_owned(), "greeting".to_owned()),
        ]
    );
}

#[test]
fn semantic_undefined_variable_suggests_unicode_fold_parity() {
    let parsed = parse(crate::test_support::lex_latin(
        r"
incipit {
  sit _ rēs ← 1
  nota res
}
",
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");
    let err = expect_structured_error(
        &errors,
        SemanticErrorKind::VariableUndefined,
        DiagnosticId::UnknownIdentifier,
    );

    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "spelling" && arg.value == "res")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "suggestion" && arg.value == "rēs")
    );
}

#[test]
fn reports_duplicate_local_definition_with_structured_event() {
    let parsed = parse(crate::test_support::lex_latin(
        r"
incipit {
  sit signatus value ← 1
  sit signatus value ← 2
}
",
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");

    expect_structured_error(
        &errors,
        SemanticErrorKind::DefinitionDuplicate,
        DiagnosticId::DuplicateDefinition,
    );
}

#[test]
fn reports_return_outside_function() {
    let diagnostics = compile_and_expect("redde", "SEM032", DiagnosticId::ReturnOutsideFunction);
    let err = expect_diagnostic(&diagnostics, "SEM032", DiagnosticId::ReturnOutsideFunction);
    assert!(err.is_error());
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "keyword" && arg.value == "redde")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "context" && arg.value == "function")
    );
}

#[test]
fn resolves_type_alias_to_builtin() {
    let mut parsed = parse(crate::test_support::lex_latin("typus Numeri = signatus"));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(program, &mut resolver, &mut types);
    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);
    assert!(result.is_ok());

    let alias_sym = parsed.interner.intern("Numeri");
    let def_id = resolver.lookup(alias_sym).expect("alias def");
    let symbol = resolver.get_symbol(def_id).expect("alias symbol");
    assert_eq!(symbol.ty, Some(types.primitive(Primitive::Int)));
}

#[test]
fn resolves_fn_type_param_modes_from_type_position() {
    let mut parsed = parse(crate::test_support::lex_latin(
        "typus Handler = (de textus, varia lista<signatus>, own lista<signatus>, copy lista<signatus>) → vacuum",
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");
    resolve::resolve(program, &mut resolver, &parsed.interner, &mut types).expect("resolve");

    let alias_sym = parsed.interner.intern("Handler");
    let def_id = resolver.lookup(alias_sym).expect("alias def");
    let symbol = resolver.get_symbol(def_id).expect("alias symbol");
    let alias_ty = symbol.ty.expect("alias must carry a lowered type");
    let Type::Func(sig) = types.get(alias_ty) else {
        panic!("expected fn type alias, got {:?}", types.get(alias_ty));
    };
    assert_eq!(
        sig.params
            .iter()
            .map(|param| param.mode)
            .collect::<Vec<_>>(),
        vec![
            SemanticParamMode::Ref,
            SemanticParamMode::MutRef,
            SemanticParamMode::Owned,
            SemanticParamMode::Owned,
        ]
    );
}

#[test]
fn resolves_generic_type_alias_own_type_params() {
    // tela-d0: a generic alias must bind its own type parameters while the
    // body is lowered. Before the fix, `resolve_alias_types` lowered the body
    // after `resolve_stmt` had exited the alias scope, so the body's `T`
    // resolved to nothing (SEM008.unknown_type_name).
    let mut parsed = parse(crate::test_support::lex_latin("typus X<T> = T"));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(program, &mut resolver, &mut types);
    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);
    assert!(result.is_ok(), "generic alias must resolve: {result:?}");

    let alias_sym = parsed.interner.intern("X");
    let def_id = resolver.lookup(alias_sym).expect("alias def");
    let symbol = resolver.get_symbol(def_id).expect("alias symbol");
    let ty = symbol.ty.expect("alias must carry a lowered type");
    // The alias body is the own type parameter: the resolve pass interns the
    // body directly (`Type::Param(T)`), and a reference site wraps it as
    // `Type::Alias(def, body)`. Proving the body is the own `T` proves the
    // param was in scope during lowering.
    assert!(
        matches!(types.get(ty), Type::Param(_)),
        "expected body Type::Param(T), got {:?}",
        types.get(ty)
    );
}

#[test]
fn reports_alias_lowering_error_with_structured_event() {
    let diagnostics = compile_and_expect("typus Bad = lista", "SEM008", DiagnosticId::ListArity);
    let err = expect_diagnostic(&diagnostics, "SEM008", DiagnosticId::ListArity);
    assert!(err.args.iter().all(|arg| arg.name != "collection"));
}

#[test]
fn reports_unknown_type_with_structured_event() {
    let parsed = parse(crate::test_support::lex_latin(
        "functio f(Missing value) → vacuum {}",
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let program = parsed.program.as_ref().expect("program");
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");

    expect_structured_error(
        &errors,
        SemanticErrorKind::TypeUndefined,
        DiagnosticId::UnknownType,
    );
}

/// RD-3: the regex match carrier (`Primitive::Match`) has no source-level
/// type spelling, so a type position that says `match` is an unknown type.
#[test]
fn match_carrier_has_no_source_type_name() {
    let parsed = parse(crate::test_support::lex_latin(
        "functio f(match value) → vacuum {}",
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let program = parsed.program.as_ref().expect("program");
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");

    expect_structured_error(
        &errors,
        SemanticErrorKind::TypeUndefined,
        DiagnosticId::UnknownType,
    );
}

// NOTE: The AST is built by hand: the parser rejects the wrapped numeric
// spelling `numerus<W>` / `fractus<W>` whole (`numeric_wrapper_retired`, N7d)
// and recovers it to the bare word, so no source reaches the lowerer with a
// parameter. A hand-built AST that does carry one falls to the generic
// `primitive_params` arm; no numeric-wrapper lowering path remains.
#[test]
fn numeric_primitive_with_param_reports_primitive_params() {
    for primitive in ["signatus", "fractus"] {
        let mut interner = Interner::new();
        let head = ident(&mut interner, primitive);
        let width_ident = ident(&mut interner, "i32");
        let width = named_type(width_ident, &interner);
        let alias_ty = named_type_with_params(head, vec![width], &interner);
        let program = program(vec![stmt(StmtKind::TypeAlias(
            radix_syntax::TypeAliasDecl {
                name: ident(&mut interner, "W"),
                type_params: Vec::new(),
                ty: alias_ty,
                annotations: Vec::new(),
            },
        ))]);

        let mut resolver = Resolver::new();
        let mut types = TypeTable::new();
        collect::collect(&program, &mut resolver, &mut types).expect("collect");

        let errors = resolve::resolve(&program, &mut resolver, &interner, &mut types)
            .expect_err("resolve should fail");
        expect_structured_error(
            &errors,
            SemanticErrorKind::LoweringError,
            DiagnosticId::PrimitiveParams,
        );
    }
}

// NOTE: This test must build the AST manually because `tensor<numerus>` (named
// type without figura) is rejected by the parser as a parse error before the
// resolve pass would otherwise run. The test name and issue are preserved to
// document this lowerer invariant.
#[test]
fn reports_incomplete_tensor_type_with_structured_event() {
    let mut interner = Interner::new();
    let tensor = ident(&mut interner, "tensor");
    let number_ident = ident(&mut interner, "signatus");
    let number = named_type(number_ident, &interner);
    let tensor_ty = named_type_with_params(tensor, vec![number], &interner);
    let program = func_with_param_type(&mut interner, tensor_ty);

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(&program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(&program, &mut resolver, &interner, &mut types)
        .expect_err("resolve should fail");

    expect_structured_error(
        &errors,
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::SemanticTensorMissingShape010,
    );
}

#[test]
fn authored_english_builtin_inside_a_generic_argument_resolves_by_typed_head() {
    // The parser wall keeps the authored word (`value` under the English pack)
    // and records the compiler identity on the type expression, so the lenient
    // generic-argument check must read that head instead of only the canonical
    // Latin spelling. The enclosing parameter is itself named `value`, the
    // shadowing shape a `list<value>` argument sees in a library module.
    let mut interner = Interner::new();
    let list = ident(&mut interner, "list");
    let mut element = named_type(ident(&mut interner, "value"), &interner);
    element.builtin_head = Some(radix_syntax::SyntaxBuiltinTypeHead::DynamicValue);
    let mut list_ty = named_type_with_params(list, vec![element], &interner);
    list_ty.builtin_head = Some(radix_syntax::SyntaxBuiltinTypeHead::List);
    let program = func_with_param_type(&mut interner, list_ty);

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(&program, &mut resolver, &mut types).expect("collect");

    resolve::resolve(&program, &mut resolver, &interner, &mut types)
        .expect("a classified builtin head carries its identity past the parser wall");
}

#[test]
fn resolves_local_runtime_value_as_function_extent() {
    let parsed = parse(crate::test_support::lex_latin(
        "functio f(signatus value) → signatus {\n    sit signatus n ← value\n    sit tf32[n, 2] shaped ← value\n    redde n\n}",
    ));
    assert!(parsed.success(), "parse errors: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);
    assert!(
        result.is_ok(),
        "a runtime scalar binding supplies a Figura extent: {result:?}"
    );
}

#[test]
fn imports_function_export_before_struct_alphabetically() {
    // Regression: triga-style libraries export functions that name genera; BTreeMap
    // export order must not fail NominalTypeUnsupported for later-sorted structs.
    use crate::file_interface::{
        InterfaceCallable, InterfaceNominalKind, InterfaceNominalType, InterfaceParam,
        InterfaceTypeSnapshot,
    };
    use crate::{Primitive, SemanticParamMode};

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut interface = FileInterface::new();
    // "matrix4_applica" sorts before "Vector3" would if mixed — functions first is the hazard.
    interface.insert(FileExport {
        name: "applica".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                    kind: InterfaceNominalKind::Struct,
                    name: "Vector3".to_owned(),
                    identity: None,
                    kind_guessed: false,
                }),
                mode: SemanticParamMode::Ref,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                kind: InterfaceNominalKind::Struct,
                name: "Vector3".to_owned(),
                identity: None,
                kind_guessed: false,
            })),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    interface.insert(FileExport {
        name: "Vector3".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Vector3".to_owned(),
            fields: vec![crate::file_interface::InterfaceStructField {
                name: "x".to_owned(),
                ty: InterfaceTypeSnapshot::Primitive(Primitive::Float),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    resolver
        .set_file_interfaces_from_snapshots(
            &std::collections::BTreeMap::from([("triga".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("file interface import must succeed with two-phase nominal install");

    let ns = interner.intern("triga");
    let member = interner.intern("Vector3");
    assert!(resolver.namespace_file_type(ns, member).is_some());
    let applica = interner.intern("applica");
    assert!(resolver.namespace_file_function(ns, applica).is_some());
}

#[test]
fn projects_localized_library_members_by_identity_and_rejects_unmapped_canonical() {
    let identity = InterfaceLibraryIdentity {
        provider: "faber".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["math".to_owned()],
    };
    let callable = || InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut interface = FileInterface::new().with_identity(identity.clone());
    interface.insert(FileExport {
        name: "summa".to_owned(),
        kind: FileExportKind::Function(callable()),
    });
    interface.insert(FileExport {
        name: "Vector".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Vector".to_owned(),
            fields: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "length".to_owned(),
                callable: callable(),
                visibility: radix_syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "PI".to_owned(),
        kind: FileExportKind::Const(InterfaceTypeSnapshot::Primitive(Primitive::Float), None),
    });

    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
schema_version = 2
fallback = ["la"]

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
kind = "function"
canonical = "summa"
surface = "sum"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
kind = "type"
canonical = "Vector"
surface = "VectorEn"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
owner = "Vector"
kind = "method"
canonical = "length"
surface = "longitudo"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
kind = "const"
canonical = "PI"
surface = "pi"

[llm]
system_prompt_snippet = "Emit test source"
exemplars = ["test.fab"]
"#,
    )
    .expect("library-member locale pack");

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    resolver
        .set_file_interfaces_from_snapshots_with_locale(
            &std::collections::BTreeMap::from([("math".to_owned(), interface)]),
            &mut interner,
            &mut types,
            Some(&pack),
        )
        .expect("localized file interface import");

    let namespace = interner.intern("math");
    assert!(
        resolver
            .namespace_file_function(namespace, interner.intern("sum"))
            .is_some()
    );
    assert!(
        resolver
            .namespace_file_function(namespace, interner.intern("summa"))
            .is_none(),
        "unmapped canonical spelling must not resolve under a non-la pack that defines the identity"
    );
    assert!(
        resolver
            .namespace_file_type(namespace, interner.intern("VectorEn"))
            .is_some()
    );
    assert!(
        resolver
            .namespace_file_type(namespace, interner.intern("Vector"))
            .is_none()
    );
    assert!(
        resolver
            .namespace_file_type(namespace, interner.intern("pi"))
            .is_some()
    );

    let vector = resolver
        .imported_file_type_exports(namespace)
        .into_iter()
        .find(|export| export.member == interner.intern("VectorEn"))
        .expect("localized Vector export")
        .def_id;
    assert_eq!(
        resolver.imported_method_canonical_name(vector, interner.intern("longitudo")),
        Some(interner.intern("length"))
    );
    assert_eq!(
        resolver.imported_method_canonical_name(vector, interner.intern("length")),
        Some(interner.intern("length"))
    );
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Function, "summa"),
        Some("sum")
    );
}

#[test]
fn skipped_locale_members_keep_structured_provenance_and_sibling_exports() {
    let identity = InterfaceLibraryIdentity {
        provider: "faber".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["math".to_owned()],
    };
    let poison = || {
        InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
            kind: InterfaceNominalKind::Struct,
            name: "Missing".to_owned(),
            identity: Some(InterfaceLibraryIdentity {
                provider: "other".to_owned(),
                package: Some("missing".to_owned()),
                module_path: vec!["types".to_owned()],
            }),
            kind_guessed: false,
        })
    };
    let callable = || InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut interface = FileInterface::new().with_identity(identity);
    interface.insert(FileExport {
        name: "Thing".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Thing".to_owned(),
            fields: vec![InterfaceStructField {
                name: "bad_field".to_owned(),
                ty: poison(),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            methods: vec![
                InterfaceMethodExport {
                    name: "good_method".to_owned(),
                    callable: callable(),
                    visibility: radix_syntax::MemberVisibility::Public,
                    unavailable: Vec::new(),
                },
                InterfaceMethodExport {
                    name: "omitted_method".to_owned(),
                    callable: callable(),
                    visibility: radix_syntax::MemberVisibility::Public,
                    unavailable: Vec::new(),
                },
            ],
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "salve".to_owned(),
        kind: FileExportKind::Function(callable()),
    });

    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
schema_version = 2
fallback = ["la"]

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
kind = "type"
canonical = "Thing"
surface = "ThingEn"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
kind = "function"
canonical = "salve"
surface = "salve"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
owner = "Thing"
kind = "field"
canonical = "bad_field"
surface = "bad_field_en"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["math"]
owner = "Thing"
kind = "method"
canonical = "good_method"
surface = "good_method_en"

[llm]
system_prompt_snippet = "Emit test source"
exemplars = ["test.fab"]
"#,
    )
    .expect("library-member locale pack");

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let skipped = resolver
        .set_file_interfaces_from_snapshots_with_locale(
            &std::collections::BTreeMap::from([("math".to_owned(), interface)]),
            &mut interner,
            &mut types,
            Some(&pack),
        )
        .expect("localized file interface import");

    let namespace = interner.intern("math");
    assert!(
        resolver
            .namespace_file_function(namespace, interner.intern("salve"))
            .is_some()
    );
    assert!(
        resolver
            .namespace_file_type(namespace, interner.intern("ThingEn"))
            .is_some()
    );
    assert!(
        resolver
            .namespace_file_type(namespace, interner.intern("Thing"))
            .is_none()
    );

    let bad_field = skipped
        .iter()
        .find(|skip| skip.canonical_name == "bad_field")
        .expect("field record");
    assert_eq!(bad_field.provider, "faber");
    assert_eq!(bad_field.package, "demo");
    assert_eq!(bad_field.module, "math");
    assert_eq!(bad_field.owner, "Thing");
    assert_eq!(bad_field.kind, "field");
    assert_eq!(bad_field.projected_surfaces, vec!["bad_field_en"]);
    assert!(bad_field.remap_reason.contains("NominalIdentityUnknown"));

    let omitted = skipped
        .iter()
        .find(|skip| skip.canonical_name == "omitted_method")
        .expect("omitted record");
    assert_eq!(omitted.owner, "Thing");
    assert_eq!(omitted.kind, "method");
    assert_eq!(omitted.projected_surfaces, [] as [std::string::String; 0]);
    assert_eq!(omitted.remap_reason, "strict_locale_pack_member_omitted");

    let thing = resolver
        .imported_file_structs_for_namespace(namespace)
        .into_iter()
        .next()
        .expect("Thing");
    assert!(thing.1.is_empty(), "poison field must not remain installed");
    assert_eq!(thing.2.len(), 1);
    assert_eq!(thing.2[0].surface_name, interner.intern("good_method_en"));
}

#[test]
fn identity_row_library_members_resolve_under_strict_pack() {
    // A non-la pack declares the identity rows (surface == canonical) for a
    // library it defines as total. Identity rows must install exactly like
    // non-identity rows: the member resolves at its canonical spelling
    // (which the identity row accepts), never SEM004 namespace_missing_export.
    let identity = InterfaceLibraryIdentity {
        provider: "faber".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["corda".to_owned()],
    };
    let callable = || InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut interface = FileInterface::new().with_identity(identity.clone());
    interface.insert(FileExport {
        name: "pange".to_owned(),
        kind: FileExportKind::Function(callable()),
    });
    interface.insert(FileExport {
        name: "solve".to_owned(),
        kind: FileExportKind::Function(callable()),
    });
    interface.insert(FileExport {
        name: "retorta".to_owned(),
        kind: FileExportKind::Function(callable()),
    });

    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
schema_version = 2
fallback = ["la"]

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["corda"]
kind = "function"
canonical = "pange"
surface = "pange"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["corda"]
kind = "function"
canonical = "solve"
surface = "solve"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["corda"]
kind = "function"
canonical = "retorta"
surface = "reverse"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["corda"]
kind = "function"
canonical = "retorta"
surface = "retorta"

[llm]
system_prompt_snippet = "Emit test source"
exemplars = ["test.fab"]
"#,
    )
    .expect("identity-row library-member locale pack");

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    resolver
        .set_file_interfaces_from_snapshots_with_locale(
            &std::collections::BTreeMap::from([("corda".to_owned(), interface)]),
            &mut interner,
            &mut types,
            Some(&pack),
        )
        .expect("localized identity-row file interface import");

    let namespace = interner.intern("corda");
    for member in ["pange", "solve", "reverse", "retorta"] {
        assert!(
            resolver
                .namespace_file_function(namespace, interner.intern(member))
                .is_some(),
            "identity-row member `{member}` must resolve under the strict pack"
        );
        assert!(
            resolver.namespace_member_surface_valid(namespace, interner.intern(member)),
            "identity-row surface `{member}` must be accepted at the source boundary"
        );
    }
    assert_eq!(
        resolver.imported_export_canonical_name(namespace, interner.intern("reverse")),
        interner.intern("retorta"),
        "non-identity row still projects surface to canonical for HIR"
    );
    assert_eq!(
        resolver.imported_export_canonical_name(namespace, interner.intern("pange")),
        interner.intern("pange"),
        "identity row keeps the canonical spelling"
    );
    assert_eq!(
        resolver.imported_export_surface_name(namespace, interner.intern("retorta")),
        interner.intern("reverse"),
        "translated surface remains primary when an identity alias is also declared"
    );
}

#[test]
fn deprecated_library_member_surfaces_resolve_and_emit_edition_gated_fixes() {
    use radix_diagnostics::{DiagnosticId, Edition, FixApplicability, apply_edits};

    let identity = InterfaceLibraryIdentity {
        provider: "faber".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["corda".to_owned()],
    };
    let mut interface = FileInterface::new().with_identity(identity);
    interface.insert(FileExport {
        name: "retorta".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });

    let mut en_source = include_str!("../../../../locale/en/pack.toml").to_owned();
    en_source.push_str(
        r#"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["corda"]
kind = "function"
canonical = "retorta"
surface = "reverse"

[[library_members]]
provider = "faber"
package = "demo"
module_path = ["corda"]
kind = "function"
canonical = "retorta"
surface = "old_reverse"
retired = "hyginus"
"#,
    );
    let pack = crate::locale::LocalePack::from_toml_str(&en_source).expect("valid pack");
    let source = "import from \"./corda\" let corda\nfn run() → signed {\n    return corda.old_reverse()\n}\n";

    let run_edition = |edition: Edition| {
        let lexed = radix_lexer::lex_with_options(
            source,
            Some(&pack as &dyn radix_lexer::KeywordPack),
            radix_lexer::LexOptions { edition },
        );
        let parsed = radix_parser::parse_with_options(
            lexed,
            radix_parser::ParseOptions {
                allow_bodyless_functions: false,
                edition,
            },
        );
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.expect("program");
        let mut interner = parsed.interner;
        let mut config = crate::PassConfig::for_checking();
        config.edition = edition;
        config.locale_pack = Some(pack.clone());
        config
            .file_interfaces
            .insert("corda".to_owned(), interface.clone());
        crate::analyze(&program, &config, &mut interner)
    };

    // Before `retired` (`Balbus`): soft advisory (not an error) with MachineApplicable TextEdit.
    let balbus = run_edition(Edition::Balbus);
    assert!(
        balbus.success(),
        "Balbus must succeed on soft deprecated library member: {:?}",
        balbus.diagnostics
    );
    let dep = balbus
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::LocaleSpellingDeprecated))
        .expect("expected LocaleSpellingDeprecated diagnostic");
    assert!(!dep.is_error());
    assert_eq!(dep.fixes.len(), 1);
    assert_eq!(
        dep.fixes[0].applicability,
        FixApplicability::MachineApplicable
    );
    let rewritten = apply_edits(source, &dep.fixes[0].edits).expect("apply edit");
    assert!(rewritten.contains("corda.reverse()"), "got: {rewritten}");

    // At `retired` (`Hyginus`): hard error with the same MachineApplicable TextEdit.
    let hyginus = run_edition(Edition::Hyginus);
    assert!(
        !hyginus.success(),
        "Hyginus must fail on retired library member"
    );
    let err = hyginus
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::LocaleSpellingDeprecated))
        .expect("expected retired LocaleSpellingDeprecated error");
    assert!(err.is_error());
    assert_eq!(err.fixes.len(), 1);
}

#[test]
fn imports_nominal_fields_across_namespaces_before_payloads() {
    let mut scene = FileInterface::new();
    scene.insert(FileExport {
        name: "SceneNode".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "SceneNode".to_owned(),
            fields: vec![InterfaceStructField {
                name: "local_matrix".to_owned(),
                ty: InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                    kind: InterfaceNominalKind::Struct,
                    name: "Matrix4".to_owned(),
                    identity: None,
                    kind_guessed: false,
                }),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    let mut triga = FileInterface::new();
    triga.insert(FileExport {
        name: "Matrix4".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Matrix4".to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &std::collections::BTreeMap::from([
                ("scene".to_owned(), scene),
                ("triga".to_owned(), triga),
            ]),
            &mut interner,
            &mut types,
        )
        .expect("cross-namespace nominal field must import");

    let scene_structs = resolver.imported_file_structs_for_namespace(interner.intern("scene"));
    assert_eq!(scene_structs.len(), 1);
    assert_eq!(scene_structs[0].1.len(), 1);
    assert_eq!(
        scene_structs[0].1[0].ty,
        resolver
            .namespace_file_type(interner.intern("triga"), interner.intern("Matrix4"))
            .expect("Matrix4 shell")
    );
}

#[test]
fn ambiguous_nominal_fields_do_not_bind_to_last_namespace() {
    let mut scene = FileInterface::new();
    scene.insert(FileExport {
        name: "SceneNode".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "SceneNode".to_owned(),
            fields: vec![InterfaceStructField {
                name: "shape".to_owned(),
                ty: InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                    kind: InterfaceNominalKind::Struct,
                    name: "Shape".to_owned(),
                    identity: None,
                    kind_guessed: false,
                }),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    let mut first = FileInterface::new();
    first.insert(FileExport {
        name: "Shape".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Shape".to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    let mut second = FileInterface::new();
    second.insert(FileExport {
        name: "Shape".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Shape".to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &std::collections::BTreeMap::from([
                ("scene".to_owned(), scene),
                ("first".to_owned(), first),
                ("second".to_owned(), second),
            ]),
            &mut interner,
            &mut types,
        )
        .expect("ambiguous nominal names should remain a recoverable interface import");

    let shape = interner.intern("Shape");
    assert!(resolver.imported_nominal_type_is_ambiguous(InterfaceNominalKind::Struct, shape));
    let scene_structs = resolver.imported_file_structs_for_namespace(interner.intern("scene"));
    assert_eq!(scene_structs.len(), 1);
    assert!(
        scene_structs[0].1.is_empty(),
        "ambiguous field must not bind to an arbitrary namespace"
    );
}

#[test]
fn resolves_qualified_type_through_file_interface() {
    let parsed = parse(crate::test_support::lex_latin(
        r#"
importa ex "./terminus" terminus
functio f(terminus.Terminus value) → vacuum {}
"#,
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let program = parsed.program.as_ref().expect("program");
    collect::collect(program, &mut resolver, &mut types).expect("collect");
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Terminus".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Terminus".to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    let mut interface_interner = parsed.interner.clone();
    resolver
        .set_file_interfaces_from_snapshots(
            &std::collections::BTreeMap::from([("terminus".to_owned(), interface)]),
            &mut interface_interner,
            &mut types,
        )
        .expect("install file interface");

    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);

    assert!(result.is_ok(), "resolve errors: {result:?}");
}

#[test]
fn rejects_qualified_type_prefix_that_is_not_module_binding() {
    let parsed = parse(crate::test_support::lex_latin(
        r"
genus terminus {}
genus Terminus {}
functio f(terminus.Terminus value) → vacuum {}
",
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let program = parsed.program.as_ref().expect("program");
    collect::collect(program, &mut resolver, &mut types).expect("collect");

    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("resolve should fail");

    expect_structured_error(
        &errors,
        SemanticErrorKind::TypeUndefined,
        DiagnosticId::SemanticQualifiedTypePrefixNotNamespace,
    );
}

#[test]
fn type_alias_union_deduplicates_structurally_equal_compound_members() {
    let source = "typus Numerorum = lista<signatus> ∪ lista<signatus>";
    let mut parsed = parse(crate::test_support::lex_latin(source));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(program, &mut resolver, &mut types);
    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);
    assert!(result.is_ok());

    let alias_sym = parsed.interner.intern("Numerorum");
    let def_id = resolver.lookup(alias_sym).expect("alias def");
    let symbol = resolver.get_symbol(def_id).expect("alias symbol");
    let alias_ty = symbol.ty.expect("alias type");
    assert!(matches!(types.get(alias_ty), Type::Array(_)));
}

#[test]
fn type_alias_union_dedups_alias_with_peeled_target_member() {
    // `typus Id = numerus`: the alias and the type it resolves to are distinct
    // arena entries, so `Id ∪ numerus` must collapse to a single member through
    // the canonical sort key — otherwise the union carries a redundant member.
    let source = "typus Id = signatus\ntypus Numerorum = Id ∪ signatus";
    let mut parsed = parse(crate::test_support::lex_latin(source));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(program, &mut resolver, &mut types);
    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);
    assert!(result.is_ok());

    let alias_sym = parsed.interner.intern("Numerorum");
    let def_id = resolver.lookup(alias_sym).expect("alias def");
    let symbol = resolver.get_symbol(def_id).expect("alias symbol");
    let alias_ty = symbol.ty.expect("alias type");
    assert!(
        types.equals(alias_ty, types.primitive(Primitive::Int)),
        "collapsed union must resolve to its single peeled member, got {:?}",
        types.get(alias_ty)
    );
}

#[test]
fn type_alias_union_dedups_alias_even_when_not_typeid_adjacent() {
    // Same raw-id sort shape as the union repair: `dedup_by(equals)` only
    // removes *adjacent* equals-equal members. With an unrelated member (`L`)
    // sorted between the alias (`Id`) and its target (`numerus`) on raw
    // `TypeId`, both survive unless the sort key clusters equals-true members
    // first. `L`'s alias is interned before `Id`'s, so the raw ordinals are
    // `numerus < L < Id` — the exact defect class.
    let source = "typus L = textus\ntypus Id = signatus\ntypus Numerorum = L ∪ Id ∪ signatus";
    let mut parsed = parse(crate::test_support::lex_latin(source));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(program, &mut resolver, &mut types);
    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);
    assert!(result.is_ok());

    let alias_sym = parsed.interner.intern("Numerorum");
    let def_id = resolver.lookup(alias_sym).expect("alias def");
    let symbol = resolver.get_symbol(def_id).expect("alias symbol");
    let alias_ty = symbol.ty.expect("alias type");
    let Type::Union(members) = types.get(alias_ty) else {
        panic!("expected union, got {:?}", types.get(alias_ty));
    };
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    assert_eq!(
        members.len(),
        2,
        "alias member must collapse with its peeled target, got {members:?}"
    );
    assert!(members.iter().any(|member| types.equals(*member, number)));
    assert!(members.iter().any(|member| types.equals(*member, text)));
}

#[test]
fn type_alias_union_spellings_with_and_without_alias_member_are_equal() {
    // After canonical dedup, the alias spelling `numerus ∪ L ∪ Id` and the
    // direct spelling `numerus ∪ L` resolve to the identical union (the alias
    // member is redundant), so the two resolved types must be equal.
    let source = "typus L = textus\ntypus Id = signatus\ntypus Numerorum = signatus ∪ L ∪ Id\ntypus NumerorumAliter = signatus ∪ L";
    let mut parsed = parse(crate::test_support::lex_latin(source));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(program, &mut resolver, &mut types);
    let result = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types);
    assert!(result.is_ok());

    let with_alias_sym = parsed.interner.intern("Numerorum");
    let with_alias_def = resolver.lookup(with_alias_sym).expect("alias def");
    let with_alias_ty = resolver
        .get_symbol(with_alias_def)
        .expect("alias symbol")
        .ty
        .expect("alias type");

    let direct_sym = parsed.interner.intern("NumerorumAliter");
    let direct_def = resolver.lookup(direct_sym).expect("alias def");
    let direct_ty = resolver
        .get_symbol(direct_def)
        .expect("alias symbol")
        .ty
        .expect("alias type");

    assert!(
        types.equals(with_alias_ty, direct_ty),
        "alias spelling and direct spelling of the same union must resolve to equal unions: {:?} vs {:?}",
        types.get(with_alias_ty),
        types.get(direct_ty)
    );
}

#[test]
fn resolves_qualified_variant_through_parent_despite_local_shadow() {
    let result = compile_ok("ordo Color { Red }\n incipit { sit signatus Red ← 1 nota Color.Red }");

    assert!(
        result.diagnostics.iter().all(|diag| diag.diagnostic_id
            != Some(radix_diagnostics::DiagnosticId::UnknownVariant)
            && diag.diagnostic_id != Some(radix_diagnostics::DiagnosticId::NameNotVariant)),
        "qualified variant should use enum parent map, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (crate::semantic_spec(diag.kind).code, diag.diagnostic_id))
            .collect::<Vec<_>>()
    );
}

#[test]
fn allows_variant_patterns_from_collected_enum() {
    let result = compile_ok(
        "ordo Color { Red, Green }\n incipit { sit signatus subject ← 1\n discerne subject { casu Color.Red {} } }",
    );
    assert!(
        result.is_ok(),
        "enum variant pattern should resolve: {:?}",
        result.diagnostics
    );
}

#[test]
fn rejects_qualified_variant_expression_from_other_enum() {
    compile_and_expect(
        "ordo A { One }\nordo B { Two }\nincipit { nota A.Two }",
        "SEM001",
        DiagnosticId::UnknownVariant,
    );
}

#[test]
fn cross_union_same_name_variants_declare_and_resolve_qualified() {
    // uvn-u2: two unions sharing a variant name declare cleanly and `A.X` /
    // `B.X` are distinct identities; qualified values and qualified elige
    // casu patterns compile.
    let result = compile_ok(
        "discretio A { X }\ndiscretio B { X }\n\
         incipit {\n  sit _ ax ← A.X\n  sit _ bx ← B.X\n\
         \x20 elige ax { casu A.X { nota \"a\" } }\n\
         \x20 elige bx { casu B.X { nota \"b\" } }\n}",
    );
    assert!(
        result.is_ok(),
        "cross-union same-name variants should compile: {:?}",
        result.diagnostics
    );
}

#[test]
fn qualified_enum_variant_type_tests_disambiguate_same_named_cases() {
    let result = compile_ok(
        "discretio A { X, Other }\ndiscretio B { X, Other }\n\
         functio a(A value) → bivalens { redde value ⊨ A.X }\n\
         functio b(B value) → bivalens { redde value ⊨ B.X }\n\
         incipit {\n  nota a(A.X)\n  nota b(B.X)\n }",
    );
    assert!(
        result.is_ok(),
        "qualified enum variant type tests should resolve distinct cases: {:?}",
        result.diagnostics
    );
}

#[test]
fn same_union_duplicate_variant_still_sem005() {
    compile_and_expect(
        "discretio A { X, X }",
        "SEM005",
        DiagnosticId::DuplicateDefinition,
    );
}

#[test]
fn ambiguous_bare_variant_expression_reports_variant_ambiguous() {
    compile_and_expect(
        "discretio A { X }\ndiscretio B { X }\nincipit { sit _ x ← X }",
        "SEM001",
        DiagnosticId::VariantAmbiguous,
    );
}

#[test]
fn ambiguous_bare_variant_construct_reports_variant_ambiguous() {
    compile_and_expect(
        "discretio A { X { signatus v } }\ndiscretio B { X { signatus v } }\n\
         functio f() → A { redde finge X { v = 1 } }",
        "SEM001",
        DiagnosticId::VariantAmbiguous,
    );
}

#[test]
fn rejects_qualified_construction_with_unknown_prefix() {
    // CG2-R07: a leading path segment that is not a real qualifier must
    // reject — `finge missing.A.X { }` must never silently resolve as the
    // local `A.X`.
    compile_and_expect(
        "discretio A { X }\nincipit { sit _ v ← finge missing.A.X { } ∷ A }",
        "SEM001",
        DiagnosticId::UnknownVariant,
    );
}

#[test]
fn rejects_qualified_construction_with_non_namespace_prefix() {
    // CG2-R07: the leading path segment must resolve as a real qualifier —
    // a value/type binding in prefix position is not a namespace, so the
    // path must reject rather than resolve the penultimate local union.
    compile_and_expect(
        "discretio A { X }\nincipit { sit signatus missing ← 1\n sit _ v ← finge missing.A.X { } ∷ A }",
        "SEM001",
        DiagnosticId::UnknownVariant,
    );
}

#[test]
fn reports_break_outside_breakable_block() {
    let diagnostics = compile_and_expect("rumpe", "SEM030", DiagnosticId::BreakOutsideBreakable);
    let err = expect_diagnostic(&diagnostics, "SEM030", DiagnosticId::BreakOutsideBreakable);
    assert!(err.is_error());
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "keyword" && arg.value == "rumpe")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "context" && arg.value == "breakable block")
    );
}

#[test]
fn reports_continue_outside_loop() {
    let diagnostics = compile_and_expect("perge", "SEM031", DiagnosticId::ContinueOutsideLoop);
    let err = expect_diagnostic(&diagnostics, "SEM031", DiagnosticId::ContinueOutsideLoop);
    assert!(err.is_error());
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "keyword" && arg.value == "perge")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "context" && arg.value == "loop")
    );
}

// Ruling R3 (2026-09-25): `perge` targets the nearest loop in the same
// function. A plain `fac` block is not a loop, so `perge` passes through it
// (and through `cape` arms) to the enclosing loop; it never crosses a closure.

#[test]
fn reports_continue_in_closure_try_body_with_loop_outside_closure() {
    let source = r"
incipit {
    itera ab 0‥3 sit i {
        sit _ f ← functio (signatus a) { fac { perge } }
    }
}
";
    compile_and_expect(source, "SEM031", DiagnosticId::ContinueOutsideLoop);
}

#[test]
fn accepts_break_inside_try_body() {
    let source = r"
functio exemplo() → signatus {
    fac {
        rumpe
    } cape err {
        redde 0
    }
    redde 1
}
";
    let lex_result = crate::test_support::lex_latin(source);
    let parse_result = radix_parser::parse(lex_result);
    assert!(
        parse_result.success(),
        "parse failed: {:?}",
        parse_result
            .errors
            .iter()
            .map(|e| format!("{e:?}"))
            .collect::<Vec<_>>()
    );
    let program = parse_result.program.expect("parsed program");
    let interner = parse_result.interner;

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(&program, &mut resolver, &mut types);
    let result = resolve::resolve(&program, &mut resolver, &interner, &mut types);
    assert!(
        result.is_ok(),
        "rumpe inside fac should resolve: {result:?}"
    );
}

#[test]
fn accepts_continue_inside_try_body() {
    let source = r"
functio exemplo(bivalens condicio) → signatus {
    varia bivalens first ← verum
    itera ∞ dum first aut condicio {
        first ← falsum
        fac {
            perge
            redde 0
        }
    }
    redde 1
}
";
    let lex_result = crate::test_support::lex_latin(source);
    let parse_result = radix_parser::parse(lex_result);
    assert!(
        parse_result.success(),
        "parse failed: {:?}",
        parse_result
            .errors
            .iter()
            .map(|e| format!("{e:?}"))
            .collect::<Vec<_>>()
    );
    let program = parse_result.program.expect("parsed program");
    let interner = parse_result.interner;

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let _ = collect::collect(&program, &mut resolver, &mut types);
    let result = resolve::resolve(&program, &mut resolver, &interner, &mut types);
    assert!(
        result.is_ok(),
        "perge inside fac within itera should resolve: {result:?}"
    );
}

#[test]
fn reports_continue_inside_try_without_while_and_no_loop() {
    // Ruling R3: a plain `fac` is not a loop, so with no loop in the function
    // `perge` is the ordinary SEM031 error.
    let source = r"
functio exemplo() → signatus {
    fac {
        perge
    }
    redde 1
}
";
    compile_and_expect(source, "SEM031", DiagnosticId::ContinueOutsideLoop);
}

#[test]
fn resolves_empty_program() {
    let result = compile_ok("");
    assert!(
        result.is_ok(),
        "empty program must resolve: {:?}",
        result.diagnostics
    );
}

/// S1 U2 canonical nominal identity: same-name nominals from distinct module
/// identities stay distinct (both resolve canonically), while the same module
/// installed under two aliases unifies to ONE `TypeId`.
#[test]
fn canonical_nominal_identity_distinguishes_modules_and_unifies_aliases() {
    let util_identity = InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["util".to_owned()],
    };
    let other_identity = InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["other".to_owned()],
    };
    let nominal_export = |name: &str| FileExport {
        name: name.to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: name.to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    };
    let util = FileInterface::new().with_identity(util_identity.clone());
    let util = {
        let mut i = util;
        i.insert(nominal_export("Persona"));
        i
    };
    let other = FileInterface::new().with_identity(other_identity.clone());
    let other = {
        let mut i = other;
        i.insert(nominal_export("Persona"));
        i
    };

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    // The same module under two aliases (`utilModule`, `aliasModule`) plus a
    // distinct module also exporting `Persona`.
    resolver
        .set_file_interfaces_from_snapshots(
            &std::collections::BTreeMap::from([
                ("utilModule".to_owned(), util.clone()),
                ("aliasModule".to_owned(), util),
                ("otherModule".to_owned(), other),
            ]),
            &mut interner,
            &mut types,
        )
        .expect("canonical nominal identities must install without ambiguity");

    let persona = interner.intern("Persona");

    // Distinct module identities → distinct TypeIds, each canonically
    // resolvable (no name-keyed ambiguity on the canonical path).
    let util_ty = resolver
        .imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&util_identity),
            persona,
        )
        .expect("util Persona resolves canonically");
    let other_ty = resolver
        .imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&other_identity),
            persona,
        )
        .expect("other Persona resolves canonically");
    assert_ne!(
        util_ty, other_ty,
        "same-name nominals from distinct module identities must not unify"
    );

    // Same module under two aliases → the SAME TypeId (two-aliases-unify).
    let alias_ty = resolver
        .imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&util_identity),
            persona,
        )
        .expect("alias Persona resolves canonically");
    assert_eq!(
        util_ty, alias_ty,
        "same module under two aliases must unify"
    );
    assert_eq!(
        resolver.imported_nominal_def_id(
            InterfaceNominalKind::Struct,
            Some(&util_identity),
            persona
        ),
        resolver.imported_nominal_def_id(
            InterfaceNominalKind::Struct,
            Some(&util_identity),
            persona
        ),
        "canonical def id is stable"
    );
}

/// uvn-u3 oracle (ambiguity policy): bare use of a name that two rivus
/// diagnostic unions define is the documented fail-closed
/// `variant_ambiguous` error, never a silent pick.
#[test]
fn rivus_pilot_bare_colliding_name_reports_variant_ambiguous() {
    compile_and_expect(
        "discretio Severity { Error, Warning, Info }\n\
         discretio SemanticErrorKind { InvalidAnnotation, InvalidAssignmentTarget, Warning }\n\
         incipit { sit _ w ← Warning }",
        "SEM001",
        DiagnosticId::VariantAmbiguous,
    );
    compile_and_expect(
        "discretio DiagnosticPhase { Io, Lex, Parse }\n\
         discretio PhaseErrorKind { Lex, Parse, Semantic }\n\
         incipit { sit _ l ← Lex }",
        "SEM001",
        DiagnosticId::VariantAmbiguous,
    );
}

// ── KW-U2: binding-wins for builtin-claimed words ──

fn has_diagnostic(
    result: &crate::test_support::AnalyzedFixture,
    code: &str,
    id: DiagnosticId,
) -> bool {
    result
        .diagnostics
        .iter()
        .any(|d| crate::semantic_spec(d.kind).code == code && d.diagnostic_id == Some(id))
}

#[test]
fn shadowed_read_binding_is_the_value_not_the_builtin() {
    let result = compile_ok(
        r#"
incipit {
  sit textus lege ← "data"
  nota lege
}
"#,
    );
    assert!(
        result.is_ok(),
        "binding-named lege must compile: {:?}",
        result.diagnostics
    );
    assert!(
        !has_diagnostic(&result, "WARN001", DiagnosticId::WarnUnusedVariable001),
        "lege binding must be used, not treated as the builtin: {:?}",
        result.diagnostics
    );
}

#[test]
fn shadowed_read_fn_is_callable() {
    let result = compile_ok(
        r#"
functio lege(textus path) → textus {
  redde path
}
incipit {
  sit textus x ← lege("cfg")
  nota x
}
"#,
    );
    assert!(
        result.is_ok(),
        "user fn named lege must be callable: {:?}",
        result.diagnostics
    );
    assert!(
        !has_diagnostic(
            &result,
            "SEM012",
            DiagnosticId::SemanticCalleeNotCallable012
        ),
        "lege(\"cfg\") must call the user fn, not the builtin: {:?}",
        result.diagnostics
    );
}

#[test]
fn bound_empty_is_the_value_beside_a_same_named_binding() {
    // F1: the parser's Vacua claim is only a fallback. A live same-named
    // value binding wins in bare expression position, just as it does for
    // calls and other postfix expression bases.
    let result = compile_ok(
        r#"
incipit {
  sit textus vacua ← "empty"
  nota vacua
}
"#,
    );
    assert!(
        !has_diagnostic(&result, "SEM014", DiagnosticId::VacuaRequiresDeclaredType),
        "bound vacua must not use the marker: {:?}",
        result.diagnostics
    );
    assert!(
        !has_diagnostic(
            &result,
            "WARN021",
            DiagnosticId::WarnEmptyMarkerShadowing021
        ),
        "marker-named local must not warn W0037 unconditionally: {:?}",
        result.diagnostics
    );
}

#[test]
fn function_named_like_the_marker_does_not_shadow_bare_empty() {
    // em1: a FUNCTION named `vacua` does not shadow the bare marker; the
    // marker is the empty list and `vacua()` still calls the function. No
    // SEM010 type mismatch and no WARN021 on the declaration.
    let result = compile_ok(
        r"
functio vacua() → lista<signatus> {
  redde [1]
}
incipit {
  sit lista<signatus> xs ← vacua
  sit lista<signatus> ys ← vacua()
  nota xs
  nota ys
}
",
    );
    assert!(
        result.is_ok(),
        "marker beside a same-named function must check: {:?}",
        result.diagnostics
    );
    assert!(
        !has_diagnostic(
            &result,
            "WARN021",
            DiagnosticId::WarnEmptyMarkerShadowing021
        ),
        "a function declaration must not warn: {:?}",
        result.diagnostics
    );
}

#[test]
fn en_function_named_like_the_marker_does_not_shadow_bare_empty() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path)
        .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r"
fn empty() → list<signed> {
    return [1]
}
fn probe() → list<signed> {
    let list<signed> xs ← empty
    let list<signed> ys ← empty()
    return xs + ys
}
",
        config,
    );
    assert!(
        !result.diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(DiagnosticId::WarnEmptyMarkerShadowing021)
                || d.kind == SemanticErrorKind::TypeMismatch
        }),
        "fn empty must neither warn nor shadow the marker: {:?}",
        result.diagnostics
    );
}

#[test]
fn param_named_like_the_marker_resolves_without_unconditional_warning() {
    let result = compile_ok(
        r"
functio f(lista<signatus> vacua) → lista<signatus> {
  redde vacua
}
",
    );
    assert!(
        !has_diagnostic(
            &result,
            "WARN021",
            DiagnosticId::WarnEmptyMarkerShadowing021
        ),
        "marker-named param must not warn W0037 unconditionally: {:?}",
        result.diagnostics
    );
}

#[test]
fn const_named_like_the_marker_resolves_without_unconditional_warning() {
    let result = compile_ok(
        r"
fixum lista<signatus> vacua = [1]
functio g() → lista<signatus> { redde vacua }
",
    );
    assert!(
        !has_diagnostic(
            &result,
            "WARN021",
            DiagnosticId::WarnEmptyMarkerShadowing021
        ),
        "marker-named const must not warn W0037 unconditionally: {:?}",
        result.diagnostics
    );
}

fn value_literal_keyword_arg(result: &crate::test_support::AnalyzedFixture, keyword: &str) -> bool {
    result.diagnostics.iter().any(|d| {
        crate::semantic_spec(d.kind).code == "WARN021"
            && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ValueLiteralShadowing)
            && d.args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == keyword)
    })
}

#[test]
fn bound_value_literals_are_the_binding_and_warn() {
    // A user binding named like a value-literal keyword shadows it in scope:
    // the use is the binding (a `textus`, so it only typechecks as one) and the
    // declaration warns, naming the keyword.
    for (keyword, value) in [
        ("verum", "\"v\""),
        ("falsum", "\"f\""),
        ("nulla", "\"n\""),
        ("NaN", "\"x\""),
    ] {
        let result = compile_ok(&format!(
            "incipit {{\n  sit textus {keyword} ← {value}\n  sit textus y ← {keyword}\n  nota y\n}}\n"
        ));
        assert!(
            result.is_ok(),
            "bound {keyword} must be the binding: {:?}",
            result.diagnostics
        );
        assert!(
            value_literal_keyword_arg(&result, keyword),
            "{keyword}-named binding should warn WARN021 value_literal_shadowing: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn unbound_value_literals_stay_literals_without_warning() {
    let result = compile_ok(
        r"
incipit {
  sit bivalens a ← verum
  sit bivalens b ← falsum
  sit signatus ∪ nihil c ← nulla
  sit fractus d ← NaN
  nota a
  nota b
  nota c
  nota d
}
",
    );
    assert!(
        result.is_ok(),
        "unshadowed literals must stay literals: {:?}",
        result.diagnostics
    );
    assert!(
        !has_diagnostic(&result, "WARN021", DiagnosticId::ValueLiteralShadowing),
        "no binding, no warning: {:?}",
        result.diagnostics
    );
}

#[test]
fn value_literal_shadowing_is_scoped_to_the_binding() {
    // The binding lives in the inner block only; after it the keyword is the
    // literal again.
    let result = compile_ok(
        r#"
incipit {
  si verum {
    sit textus verum ← "inner"
    nota verum
  }
  sit bivalens ok ← verum
  nota ok
}
"#,
    );
    assert!(
        result.is_ok(),
        "shadowing must not leak out of its scope: {:?}",
        result.diagnostics
    );
}

#[test]
fn param_named_like_a_value_literal_shadows_and_warns() {
    let result = compile_ok(
        r"
functio f(textus falsum) → textus {
  redde falsum
}
",
    );
    assert!(
        result.is_ok(),
        "bound falsum must be the param: {:?}",
        result.diagnostics
    );
    assert!(
        value_literal_keyword_arg(&result, "falsum"),
        "marker-named param should warn: {:?}",
        result.diagnostics
    );
}

#[test]
fn function_named_like_a_value_literal_does_not_shadow_it() {
    let result = compile_ok(
        r#"
functio verum() → textus {
  redde "v"
}
incipit {
  sit bivalens a ← verum
  nota a
}
"#,
    );
    assert!(
        result.is_ok(),
        "a function must neither shadow the literal nor warn: {:?}",
        result.diagnostics
    );
    assert!(!has_diagnostic(
        &result,
        "WARN021",
        DiagnosticId::ValueLiteralShadowing
    ));
}

#[test]
fn en_bound_value_literals_are_the_binding_and_warn() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path)
        .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"
fn probe() → string {
    let string true ← "t"
    let string null ← "n"
    let float NaN ← 1.0
    let string pair ← true + null
    return pair
}
"#,
        config,
    );
    for keyword in ["true", "null", "NaN"] {
        assert!(
            value_literal_keyword_arg(&result, keyword),
            "en {keyword}-named binding should warn: {:?}",
            result.diagnostics
        );
    }
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.kind == SemanticErrorKind::TypeMismatch),
        "bound en literals must resolve to the bindings: {:?}",
        result.diagnostics
    );
}

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path)
        .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    crate::test_support::analyze_source_with_config(source, config)
}

#[test]
fn bound_self_outside_method_resolves_cleanly_in_en_and_la() {
    let en = analyze_en(
        r"
fn from_param(signed self) → signed {
    return self + 1
}
fn from_let_local() → signed {
    let signed self ← 10
    return (self * 2) + 1
}
fn from_mut_local() → signed {
    mut signed self ← 3
    if true {
        self ← self + 4
    }
    return self
}
",
    );
    assert!(
        en.is_ok(),
        "bound en `self` outside method must compile: {:?}",
        en.diagnostics
    );
    assert!(
        !has_diagnostic(&en, "WARN021", DiagnosticId::ValueLiteralShadowing),
        "non-method `self` binding must not warn W0038: {:?}",
        en.diagnostics
    );

    let la = compile_ok(
        r"
functio de_param(signatus ego) → signatus {
    redde ego + 1
}
functio de_sit_locali() → signatus {
    sit signatus ego ← 10
    redde (ego * 2) + 1
}
functio de_varia_locali() → signatus {
    varia signatus ego ← 3
    si verum {
        ego ← ego + 4
    }
    redde ego
}
",
    );
    assert!(
        la.is_ok(),
        "bound la `ego` outside method must compile: {:?}",
        la.diagnostics
    );
    assert!(
        !has_diagnostic(&la, "WARN021", DiagnosticId::ValueLiteralShadowing),
        "non-method `ego` binding must not warn W0038: {:?}",
        la.diagnostics
    );
}

#[test]
fn unbound_self_outside_method_reports_e0615_and_restores_after_scope_exit() {
    let en = analyze_en(
        r"
fn probe() → signed {
    if true {
        let signed self ← 1
        let signed y ← self + 1
        let signed ? ← y
    }
    return self
}
",
    );
    assert!(
        en.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SelfOutsideMethod)),
        "unbound en `self` after scope exit must report E0615: {:?}",
        en.diagnostics
    );

    let la = crate::test_support::analyze_source_la(
        r"
functio probe() → signatus {
    si verum {
        sit signatus ego ← 1
        sit signatus y ← ego + 1
        sit signatus ? ← y
    }
    redde ego
}
",
    );
    assert!(
        la.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SelfOutsideMethod)),
        "unbound la `ego` after scope exit must report E0615: {:?}",
        la.diagnostics
    );
}

#[test]
fn method_receiver_shadowing_wins_in_scope_and_warns_w0038() {
    let en = analyze_en(
        r"
class Boxed {
    let signed value

    fn unshadowed() → signed {
        return self.value
    }

    fn local_shadow() → signed {
        let signed before ← self.value
        mut signed acc ← before
        if true {
            let signed self ← 10
            acc ← acc + self
        }
        return acc + self.value
    }

    fn param_shadow(signed self) → signed {
        return self + 1
    }
}
",
    );
    assert!(
        en.is_ok(),
        "method receiver shadowing in en must compile: {:?}",
        en.diagnostics
    );
    let w0038_en: Vec<_> = en
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::ValueLiteralShadowing))
        .collect();
    assert_eq!(
        w0038_en.len(),
        2,
        "expected W0038 for local and param `self` in methods (not unshadowed method): {:?}",
        en.diagnostics
    );
    assert!(value_literal_keyword_arg(&en, "self"));

    let la = compile_ok(
        r"
genus Capsa {
    sit signatus valor

    functio pura() → signatus {
        redde ego.valor
    }

    functio localis() → signatus {
        sit signatus ante ← ego.valor
        varia signatus acc ← ante
        si verum {
            sit signatus ego ← 10
            acc ← acc + ego
        }
        redde acc + ego.valor
    }

    functio param(signatus ego) → signatus {
        redde ego + 1
    }
}
",
    );
    assert!(
        la.is_ok(),
        "method receiver shadowing in la must compile: {:?}",
        la.diagnostics
    );
    let w0038_la: Vec<_> = la
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::ValueLiteralShadowing))
        .collect();
    assert_eq!(
        w0038_la.len(),
        2,
        "expected W0038 for local and param `ego` in methods (not unshadowed method): {:?}",
        la.diagnostics
    );
    assert!(value_literal_keyword_arg(&la, "ego"));
}

#[test]
fn self_receiver_shadowing_preserves_locale_sealing_and_function_calls() {
    let en = analyze_en(
        r"
fn self(signed x) → signed {
    return x + 1
}
class Boxed {
    let signed value

    fn with_latin_ident() → signed {
        let signed ego ← 5
        return self.value + ego + self(1)
    }
}
",
    );
    assert!(
        en.is_ok(),
        "en method must keep `ego` as ordinary identifier and allow `self(1)` call: {:?}",
        en.diagnostics
    );
    assert!(
        !has_diagnostic(&en, "WARN021", DiagnosticId::ValueLiteralShadowing),
        "binding `ego` in en method must not warn W0038: {:?}",
        en.diagnostics
    );

    let la = compile_ok(
        r"
functio ego(signatus x) → signatus {
    redde x + 1
}
genus Capsa {
    sit signatus valor

    functio cum_anglico() → signatus {
        sit signatus self ← 5
        redde ego.valor + self + ego(1)
    }
}
",
    );
    assert!(
        la.is_ok(),
        "la method must keep `self` as ordinary identifier and allow `ego(1)` call: {:?}",
        la.diagnostics
    );
    assert!(
        !has_diagnostic(&la, "WARN021", DiagnosticId::ValueLiteralShadowing),
        "binding `self` in la method must not warn W0038: {:?}",
        la.diagnostics
    );

    let en_unbound_ego = analyze_en(
        r"
fn probe() → signed {
    return ego
}
",
    );
    assert!(
        !en_unbound_ego
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SelfOutsideMethod)),
        "unbound `ego` in en must not be E0615: {:?}",
        en_unbound_ego.diagnostics
    );
    assert!(
        en_unbound_ego
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UndefinedName)),
        "unbound `ego` in en must be UndefinedName: {:?}",
        en_unbound_ego.diagnostics
    );
}

#[test]
fn retired_nan_spellings_report_e1819_with_lexical_scoping() {
    for spelling in ["nan", "nonnumerus", "нечисло"] {
        let source = format!(
            "functio bound_use() → fractus {{\n  sit fractus {spelling} ← 1.0\n  redde {spelling}\n}}\nfunctio unbound_use() → fractus {{\n  redde {spelling}\n}}\n"
        );
        let result = crate::test_support::analyze_source_la(&source);
        let retired: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::RetiredNanValueSpelling))
            .collect();
        assert_eq!(
            retired.len(),
            1,
            "expected exactly one E1819 for unbound `{spelling}` after earlier scoped binding: {:?}",
            result.diagnostics
        );
        assert!(
            retired[0]
                .args
                .iter()
                .any(|arg| arg.name == "spelling" && arg.value == spelling),
            "expected spelling arg `{spelling}`, got: {:?}",
            retired[0].args
        );
    }
}

fn resolve_ok(source: &str) -> (Program, Resolver, Interner) {
    let parsed = parse(crate::test_support::lex_latin(source));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(&program, &mut resolver, &mut types).expect("collect");
    resolve::resolve(&program, &mut resolver, &parsed.interner, &mut types).expect("resolve");
    (program, resolver, parsed.interner)
}

fn walk_exprs<'a>(program: &'a Program, visit: &mut impl FnMut(&'a Expr)) {
    fn walk_stmt<'a>(stmt: &'a Stmt, visit: &mut impl FnMut(&'a Expr)) {
        match &stmt.kind {
            StmtKind::Var(decl) => {
                if let Some(init) = &decl.init {
                    walk_expr(init, visit);
                }
            }
            StmtKind::Output(scribe) => {
                for arg in &scribe.args {
                    walk_expr(arg, visit);
                }
            }
            StmtKind::Entry(incipit) => match &incipit.body {
                IfBody::Block(block) => {
                    for inner in &block.statements {
                        walk_stmt(inner, visit);
                    }
                }
                IfBody::Then(inner) => walk_stmt(inner, visit),
            },
            StmtKind::Block(block) => {
                for inner in &block.statements {
                    walk_stmt(inner, visit);
                }
            }
            StmtKind::Func(func) => {
                if let Some(body) = &func.body {
                    for inner in &body.statements {
                        walk_stmt(inner, visit);
                    }
                }
            }
            StmtKind::Expr(stmt) => walk_expr(&stmt.expr, visit),
            _ => {}
        }
    }
    fn walk_expr<'a>(expr: &'a Expr, visit: &mut impl FnMut(&'a Expr)) {
        visit(expr);
        match &expr.kind {
            ExprKind::Call(call) => {
                walk_expr(&call.callee, visit);
                for arg in &call.args {
                    walk_expr(&arg.value, visit);
                }
            }
            ExprKind::Member(member) => walk_expr(&member.object, visit),
            ExprKind::Index(index) => {
                walk_expr(&index.object, visit);
                walk_expr(&index.index, visit);
            }
            ExprKind::OptionalChain(chain) => {
                walk_expr(&chain.object, visit);
                match &chain.chain {
                    radix_syntax::OptionalChainKind::Member(_) => {}
                    radix_syntax::OptionalChainKind::Index(index) => walk_expr(index, visit),
                    radix_syntax::OptionalChainKind::Call(args) => {
                        for arg in args {
                            walk_expr(&arg.value, visit);
                        }
                    }
                }
            }
            ExprKind::NonNull(chain) => {
                walk_expr(&chain.object, visit);
                match &chain.chain {
                    radix_syntax::NonNullKind::Member(_) => {}
                    radix_syntax::NonNullKind::Index(index) => walk_expr(index, visit),
                    radix_syntax::NonNullKind::Call(args) => {
                        for arg in args {
                            walk_expr(&arg.value, visit);
                        }
                    }
                }
            }
            ExprKind::Paren(inner) => walk_expr(inner, visit),
            ExprKind::FormatCall(scriptum) => {
                for arg in &scriptum.args {
                    walk_expr(arg, visit);
                }
            }
            _ => {}
        }
    }
    for stmt in &program.statements {
        walk_stmt(stmt, visit);
    }
}

#[test]
fn resolve_records_shadowing_for_bound_read() {
    let (program, resolver, _) = resolve_ok(
        r#"
incipit {
  sit textus lege ← "data"
  nota lege
}
"#,
    );
    let mut lege_nodes = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if matches!(expr.kind, ExprKind::Read(_)) {
            lege_nodes.push(expr.id);
        }
    });
    assert_eq!(lege_nodes.len(), 1, "expected one claimed lege node");
    assert!(
        resolver.shadowed_builtin(lege_nodes[0]).is_some(),
        "bound lege must record shadowing"
    );
}

#[test]
fn resolve_does_not_record_shadowing_for_unbound_read() {
    let (program, resolver, _) = resolve_ok(
        r"
incipit {
  sit _ input ← lege
}
",
    );
    let mut lege_nodes = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if matches!(expr.kind, ExprKind::Read(_)) {
            lege_nodes.push(expr.id);
        }
    });
    assert_eq!(lege_nodes.len(), 1, "expected one claimed lege node");
    assert!(
        resolver.shadowed_builtin(lege_nodes[0]).is_none(),
        "unbound lege must stay the builtin"
    );
}

#[test]
fn resolve_records_shadowing_for_bound_empty() {
    let (program, resolver, _) = resolve_ok(
        r#"
incipit {
  sit textus vacua ← "empty"
  nota vacua
}
"#,
    );
    let mut vacua_nodes = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if matches!(expr.kind, ExprKind::Empty(_)) {
            vacua_nodes.push(expr.id);
        }
    });
    assert_eq!(vacua_nodes.len(), 1, "expected one claimed vacua node");
    assert!(
        resolver.shadowed_builtin(vacua_nodes[0]).is_some(),
        "bound vacua must record shadowing"
    );
}

#[test]
fn resolve_records_shadowing_for_empty_in_call_position() {
    let (program, resolver, _) = resolve_ok(
        r"
functio vacua() → signatus { redde 1 }
incipit {
  sit _ x ← vacua()
}
",
    );
    let mut vacua_callees = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if let ExprKind::Call(call) = &expr.kind
            && matches!(call.callee.kind, ExprKind::Empty(_))
        {
            vacua_callees.push(call.callee.id);
        }
    });
    assert_eq!(vacua_callees.len(), 1, "expected one Vacua call callee");
    assert!(
        resolver.shadowed_builtin(vacua_callees[0]).is_some(),
        "vacua() must record shadowing on the callee"
    );
}

#[test]
fn resolve_binding_wins_in_every_marker_expression_position() {
    let (program, resolver, _) = resolve_ok(
        r"
incipit {
  sit lista<signatus> vacua ← [1, 2, 3]
  nota vacua
  nota vacua.longitudo()
  nota vacua[0]
  nota vacua?longitudo()
}
",
    );
    let mut vacua_nodes = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if matches!(expr.kind, ExprKind::Empty(_)) {
            vacua_nodes.push(expr.id);
        }
    });
    assert_eq!(
        vacua_nodes.len(),
        4,
        "expected marker claims in all four positions"
    );
    assert!(
        vacua_nodes
            .iter()
            .all(|node| resolver.shadowed_builtin(*node).is_some()),
        "every marker expression position must resolve the live binding"
    );
}

#[test]
fn initializer_self_reference_falls_back_to_marker_without_outer_binding() {
    let (program, resolver, _) = resolve_ok(
        r"
functio probe() → lista<signatus> {
  sit lista<signatus> vacua ← vacua
  redde vacua
}
",
    );
    let mut vacua_nodes = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if matches!(expr.kind, ExprKind::Empty(_)) {
            vacua_nodes.push(expr.id);
        }
    });
    assert_eq!(
        vacua_nodes.len(),
        1,
        "expected one initializer marker claim"
    );
    assert!(
        resolver.shadowed_builtin(vacua_nodes[0]).is_none(),
        "a declaration is not live until its initializer completes"
    );
}

#[test]
fn initializer_self_reference_uses_live_outer_binding() {
    let (program, resolver, _) = resolve_ok(
        r"
functio probe() → lista<signatus> {
  sit lista<signatus> vacua ← [1, 2, 3]
  {
    sit lista<signatus> vacua ← vacua
    redde vacua
  }
}
",
    );
    let mut vacua_nodes = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if matches!(expr.kind, ExprKind::Empty(_)) {
            vacua_nodes.push(expr.id);
        }
    });
    assert_eq!(
        vacua_nodes.len(),
        1,
        "expected one outer-binding initializer claim"
    );
    assert!(
        resolver.shadowed_builtin(vacua_nodes[0]).is_some(),
        "an outer same-named binding must win in the initializer"
    );
}

#[test]
fn marker_resolution_reverts_after_scope_exit() {
    let (program, resolver, _) = resolve_ok(
        r"
incipit {
  {
    sit lista<signatus> vacua ← [1, 2, 3]
    nota vacua
  }
  nota vacua
}
",
    );
    let mut vacua_nodes = Vec::new();
    walk_exprs(&program, &mut |expr| {
        if matches!(expr.kind, ExprKind::Empty(_)) {
            vacua_nodes.push(expr.id);
        }
    });
    assert_eq!(
        vacua_nodes.len(),
        2,
        "expected inner binding and post-scope marker claims"
    );
    assert!(
        resolver.shadowed_builtin(vacua_nodes[0]).is_some(),
        "the inner reference must use the inner binding"
    );
    assert!(
        resolver.shadowed_builtin(vacua_nodes[1]).is_none(),
        "scope exit must restore the unbound marker fallback"
    );
}

#[test]
fn en_read_binding_wins_over_read_builtin() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path)
        .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"
main {
  let string read ← "data"
  print read
}
"#,
        config,
    );
    assert!(
        result.is_ok(),
        "en read binding must compile: {:?}",
        result.diagnostics
    );
    assert!(
        !has_diagnostic(&result, "WARN001", DiagnosticId::WarnUnusedVariable001),
        "en read binding must be used: {:?}",
        result.diagnostics
    );
}

#[test]
fn en_read_fn_is_callable() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path)
        .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"
fn read(string file) → string {
  return file
}
main {
  let string x ← read("cfg")
  print x
}
"#,
        config,
    );
    assert!(
        result.is_ok(),
        "en read fn must be callable: {:?}",
        result.diagnostics
    );
    assert!(
        !has_diagnostic(
            &result,
            "SEM012",
            DiagnosticId::SemanticCalleeNotCallable012
        ),
        "read(\"cfg\") must call the user fn: {:?}",
        result.diagnostics
    );
}

// WIDTH ISSUE IDENTITY PIN
//
// `WidthLowerIssue` is the one authority for width issue names. A production
// file in this crate that quotes one of those names re-declares the identity
// and can drift from the mapping; it must name the associated const instead.

/// Every `pub const X: &str = "name";` issue name declared in `impl WidthLowerIssue`.
fn width_issue_names(numeric_width_src: &str) -> Vec<String> {
    let impl_start = numeric_width_src
        .find("impl WidthLowerIssue {")
        .expect("numeric_width.rs must declare impl WidthLowerIssue");
    numeric_width_src[impl_start..]
        .lines()
        .filter_map(|line| {
            let rest = line.trim().strip_prefix("pub const ")?;
            let (_, value) = rest.split_once(": &str = \"")?;
            Some(value.strip_suffix("\";")?.to_owned())
        })
        .collect()
}

/// Paths (from the `(path, text)` inputs) that contain a quoted literal of any issue name.
fn width_issue_literal_offenders(names: &[String], files: &[(String, String)]) -> Vec<String> {
    files
        .iter()
        .filter(|(_, text)| {
            names
                .iter()
                .any(|name| text.contains(&format!("\"{name}\"")))
        })
        .map(|(path, _)| path.clone())
        .collect()
}

fn production_sources(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
    for entry in std::fs::read_dir(dir)
        .expect("read radix-semantic src dir")
        .flatten()
    {
        let path = entry.path();
        if path.is_dir() {
            production_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs")
            && !path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().ends_with("_test.rs"))
        {
            let text = std::fs::read_to_string(&path).expect("read production source");
            out.push((path.display().to_string(), text));
        }
    }
}

#[test]
fn width_issue_pin_reports_synthetic_duplicate() {
    let names = vec!["float_width_on_numerus".to_owned()];
    let files = vec![
        (
            "clean.rs".to_owned(),
            "let a = WidthLowerIssue::X;".to_owned(),
        ),
        (
            "dup.rs".to_owned(),
            "let a = \"float_width_on_numerus\";".to_owned(),
        ),
    ];
    assert_eq!(
        width_issue_literal_offenders(&names, &files),
        vec!["dup.rs".to_owned()]
    );
}

#[test]
fn width_issue_names_are_read_from_the_enum_mapping() {
    let src = include_str!("../../../radix-types/src/numeric_width.rs");
    let names = width_issue_names(src);
    assert!(
        names.len() >= 17,
        "expected the full issue name set: {names:?}"
    );
    assert!(names.contains(&"width_marker_params".to_owned()));
    assert!(names.contains(&"unsupported_trapping_word_width".to_owned()));
}

#[test]
fn width_issue_literals_are_not_duplicated_in_semantic_production_sources() {
    let numeric_width = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-types/src/numeric_width.rs");
    let names = width_issue_names(
        &std::fs::read_to_string(&numeric_width).expect("read radix-types numeric_width.rs"),
    );
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for rel in [
        "src",
        "../radix-semantic-borrow/src",
        "../radix-semantic-core/src",
        "../radix-semantic-kernel/src",
        "../radix-semantic-lower/src",
        "../radix-semantic-typecheck/src",
        "../radix-semantic-passes/src",
    ] {
        production_sources(&manifest.join(rel), &mut files);
    }
    assert!(
        files.len() > 50,
        "expected the radix-semantic production tree"
    );
    let offenders = width_issue_literal_offenders(&names, &files);
    assert!(
        offenders.is_empty(),
        "width issue names must be consumed from WidthLowerIssue consts, not quoted: {offenders:?}"
    );
}

// ── discerne arms name members of the closed set ───────────
//
// An arm name is a member of the scrutinee's set or an error: `_` and
// `ceterum` are the only catch-alls, and a bare name that is not a member must
// never become a silent binding.

const ARM_NOT_MEMBER: &str = "discerne_arm_not_member";

fn arm_not_member_args(source: &str) -> Vec<(String, String)> {
    let result = crate::test_support::analyze_source_la(source);
    let diag = result
        .diagnostics
        .iter()
        .find(|diag| diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MatchArmNotMember))
        .unwrap_or_else(|| {
            panic!(
                "diagnostic {ARM_NOT_MEMBER} not found: {:?}",
                result.diagnostics
            )
        });
    assert_eq!(crate::semantic_spec(diag.kind).code, "SEM010");
    assert!(
        args_have_no_legacy_message(&diag.args),
        "migrated diagnostic should not choose prose at emit site"
    );
    diag.args
        .iter()
        .map(|arg| (arg.name.to_owned(), arg.value.clone()))
        .collect()
}

fn arm_arg<'a>(args: &'a [(String, String)], name: &str) -> Option<&'a str> {
    args.iter()
        .find(|(arg_name, _)| arg_name == name)
        .map(|(_, value)| value.as_str())
}

const ARM_COLOR: &str = "ordo Color { Rubrum, Viridis }";
const ARM_FORMA: &str = "discretio Forma {\n    Circulus { signatus r },\n    Quadratum { signatus s },\n    Punctum\n}";

#[test]
fn arm_not_member_union_of_types_lists_members() {
    // Repro 1: an undeclared name in a union-of-types match used to be a
    // silent catch-all that swallowed every remaining member. The set comes
    // from the subject's annotation, so every member is named even when no
    // arm spells one correctly.
    let source = r"genus Punctum { varia signatus x }
genus Linea { varia signatus y }
functio f(Punctum ∪ Linea u) → vacuum {
    discerne u {
        casu Punctum { nota 1 }
        casu Nusquam { nota 2 }
    }
}";
    let args = arm_not_member_args(source);
    assert_eq!(arm_arg(&args, "name"), Some("Nusquam"));
    assert_eq!(arm_arg(&args, "members"), Some("Punctum, Linea"));
    assert_eq!(arm_arg(&args, "suggestion"), None);

    let near_miss = r"genus Punctum { varia signatus x }
genus Linea { varia signatus y }
functio f(Punctum ∪ Linea u) → vacuum {
    discerne u {
        casu Punctum { nota 1 }
        casu Punctm { nota 2 }
    }
}";
    let args = arm_not_member_args(near_miss);
    assert_eq!(arm_arg(&args, "members"), Some("Punctum, Linea"));
    assert_eq!(arm_arg(&args, "suggestion"), Some("Punctum"));
}

#[test]
fn arm_not_member_unrelated_local_constant_lists_members() {
    // Repro 2: a value name that exists in scope is still not a member.
    let source = r"genus Punctum { varia signatus x }
genus Linea { varia signatus y }
functio f(Punctum ∪ Linea u) → vacuum {
    sit signatus Septem ← 7
    nota Septem
    discerne u {
        casu Punctum { nota 1 }
        casu Septem { nota 2 }
    }
}";
    let args = arm_not_member_args(source);
    assert_eq!(arm_arg(&args, "name"), Some("Septem"));
    assert_eq!(arm_arg(&args, "members"), Some("Punctum, Linea"));
}

#[test]
fn arm_not_member_misspelled_enum_member_lists_members_and_suggests() {
    // Repro 4: a misspelled enum member used to pass `check` and die late in
    // MIR lowering.
    let source = format!(
        "{ARM_COLOR}\nfunctio f(Color c) → vacuum {{\n    discerne c {{\n        casu Rubrum {{ nota 1 }}\n        casu Viridiss {{ nota 2 }}\n    }}\n}}"
    );
    let args = arm_not_member_args(&source);
    assert_eq!(arm_arg(&args, "name"), Some("Viridiss"));
    assert_eq!(arm_arg(&args, "members"), Some("Rubrum, Viridis"));
    assert_eq!(arm_arg(&args, "suggestion"), Some("Viridis"));
}

#[test]
fn arm_not_member_misspelled_discretio_variant_lists_members_and_suggests() {
    let source = format!(
        "{ARM_FORMA}\nfunctio f(Forma x) → vacuum {{\n    discerne x {{\n        casu Circulus sit r {{ nota r }}\n        casu Quadratum sit s {{ nota s }}\n        casu Punctm {{ nota 0 }}\n    }}\n}}"
    );
    let args = arm_not_member_args(&source);
    assert_eq!(arm_arg(&args, "name"), Some("Punctm"));
    assert_eq!(
        arm_arg(&args, "members"),
        Some("Circulus, Quadratum, Punctum")
    );
    assert_eq!(arm_arg(&args, "suggestion"), Some("Punctum"));
}

#[test]
fn arm_not_member_is_checked_in_each_multi_subject_position() {
    let first = format!(
        "{ARM_FORMA}\nfunctio f(Forma a, Forma b) → vacuum {{\n    discerne a cum b {{\n        casu Punctm cum Punctum {{ nota 1 }}\n        ceterum {{ nota 2 }}\n    }}\n}}"
    );
    let args = arm_not_member_args(&first);
    assert_eq!(arm_arg(&args, "name"), Some("Punctm"));
    assert_eq!(
        arm_arg(&args, "members"),
        Some("Circulus, Quadratum, Punctum")
    );
    assert_eq!(arm_arg(&args, "suggestion"), Some("Punctum"));

    let second = format!(
        "{ARM_FORMA}\nfunctio f(Forma a, Forma b) → vacuum {{\n    discerne a cum b {{\n        casu Punctum cum Punctum {{ nota 1 }}\n        casu Punctum cum Punctm {{ nota 2 }}\n        ceterum {{ nota 3 }}\n    }}\n}}"
    );
    let args = arm_not_member_args(&second);
    assert_eq!(arm_arg(&args, "name"), Some("Punctm"));
    assert_eq!(
        arm_arg(&args, "members"),
        Some("Circulus, Quadratum, Punctum")
    );
    assert_eq!(arm_arg(&args, "suggestion"), Some("Punctum"));
}

#[test]
fn arm_not_member_is_checked_under_all() {
    let source = format!(
        "{ARM_FORMA}\nfunctio f(Forma x) → vacuum {{\n    discerne omnia x {{\n        casu Circulus sit r {{ nota r }}\n        casu Quadratum sit s {{ nota s }}\n        casu Punctm {{ nota 0 }}\n    }}\n}}"
    );
    let args = arm_not_member_args(&source);
    assert_eq!(arm_arg(&args, "name"), Some("Punctm"));
    assert_eq!(
        arm_arg(&args, "members"),
        Some("Circulus, Quadratum, Punctum")
    );
}

#[test]
fn arm_not_member_is_checked_in_each_or_alternative() {
    let first = format!(
        "{ARM_COLOR}\nfunctio f(Color c) → vacuum {{\n    discerne c {{\n        casu Rubrum aut Viridiss {{ nota 1 }}\n        ceterum {{ nota 2 }}\n    }}\n}}"
    );
    let args = arm_not_member_args(&first);
    assert_eq!(arm_arg(&args, "name"), Some("Viridiss"));
    assert_eq!(arm_arg(&args, "members"), Some("Rubrum, Viridis"));
    assert_eq!(arm_arg(&args, "suggestion"), Some("Viridis"));

    let leading = format!(
        "{ARM_COLOR}\nfunctio f(Color c) → vacuum {{\n    discerne c {{\n        casu Rubum aut Viridis {{ nota 1 }}\n        ceterum {{ nota 2 }}\n    }}\n}}"
    );
    let args = arm_not_member_args(&leading);
    assert_eq!(arm_arg(&args, "name"), Some("Rubum"));
    assert_eq!(arm_arg(&args, "members"), Some("Rubrum, Viridis"));
    assert_eq!(arm_arg(&args, "suggestion"), Some("Rubrum"));
}

#[test]
fn elige_candidate_calls_are_all_resolved() {
    resolve_ok(
        "functio first() → signatus { redde 1 }\nfunctio second() → signatus { redde 2 }\nfunctio f(signatus n) → vacuum { elige n { casu first(), second() { tacet } } }",
    );
    let parsed = parse(crate::test_support::lex_latin(
        "functio first() → signatus { redde 1 }\nfunctio f(signatus n) → vacuum { elige n { casu first(), missing() { tacet } } }",
    ));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(&program, &mut resolver, &mut types).expect("collect");
    let errors = resolve::resolve(&program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("the second candidate must be resolved");
    expect_structured_error(
        &errors,
        SemanticErrorKind::VariableUndefined,
        DiagnosticId::UnknownIdentifier,
    );
}

#[test]
fn elige_candidate_nested_expressions_resolve_in_each_arm() {
    let parsed = parse(crate::test_support::lex_latin(
        "functio first(signatus n) → signatus { redde n }\nfunctio f(signatus n) → vacuum { elige n { casu 1, first(n + missing()) { tacet } casu first(other()) { tacet } } }",
    ));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(&program, &mut resolver, &mut types).expect("collect");
    let errors = resolve::resolve(&program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("both nested candidate calls must be resolved");
    let unknowns = errors
        .iter()
        .filter(|err| {
            err.kind == SemanticErrorKind::VariableUndefined
                && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownIdentifier)
        })
        .count();
    assert_eq!(unknowns, 2, "{errors:?}");
}

#[test]
fn arm_not_member_match_case_naming_nothing_is_an_error() {
    // `elige` tests values, so an unknown case name is an undefined name
    // rather than a member miss; it must stay a check error.
    compile_and_expect(
        "functio f(signatus n) → vacuum {\n    elige n {\n        casu Nusquam { nota 1 }\n        ceterum { nota 2 }\n    }\n}",
        "SEM001",
        DiagnosticId::UnknownIdentifier,
    );
}

#[test]
fn arm_not_member_match_misspelled_enum_case_lists_members_and_suggests() {
    // Over a closed-set subject an unresolved bare `elige` case name is a
    // misspelled member: the diagnostic names the set and the nearest
    // spelling instead of the generic unknown identifier.
    let source = format!(
        "{ARM_COLOR}\nfunctio f(Color c) → vacuum {{\n    elige c {{\n        casu Rubrum {{ nota 1 }}\n        casu Viridiss {{ nota 2 }}\n        ceterum {{ nota 3 }}\n    }}\n}}"
    );
    let result = crate::test_support::analyze_source_la(&source);
    let diag = result
        .diagnostics
        .iter()
        .find(|diag| diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownVariant))
        .unwrap_or_else(|| panic!("unknown_variant not found: {:?}", result.diagnostics));
    assert_eq!(crate::semantic_spec(diag.kind).code, "SEM001");
    let args: Vec<(String, String)> = diag
        .args
        .iter()
        .map(|arg| (arg.name.to_owned(), arg.value.clone()))
        .collect();
    assert_eq!(arm_arg(&args, "members"), Some("Rubrum, Viridis"));
    assert_eq!(arm_arg(&args, "suggestion"), Some("Viridis"));
}

#[test]
fn arm_not_member_match_misspelled_union_member_lists_members_and_suggests() {
    // An `elige` over a union-of-types subject: the annotation names the set,
    // so a misspelled case name carries the members and nearest spelling.
    let source = r"genus Punctum { varia signatus x }
genus Linea { varia signatus y }
functio f(Punctum ∪ Linea u) → vacuum {
    elige u {
        casu Punctum { nota 1 }
        casu Lineam { nota 2 }
        ceterum { nota 3 }
    }
}";
    let result = crate::test_support::analyze_source_la(source);
    let diag = result
        .diagnostics
        .iter()
        .find(|diag| diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownVariant))
        .unwrap_or_else(|| panic!("unknown_variant not found: {:?}", result.diagnostics));
    assert_eq!(crate::semantic_spec(diag.kind).code, "SEM001");
    let args: Vec<(String, String)> = diag
        .args
        .iter()
        .map(|arg| (arg.name.to_owned(), arg.value.clone()))
        .collect();
    assert_eq!(arm_arg(&args, "members"), Some("Punctum, Linea"));
    assert_eq!(arm_arg(&args, "suggestion"), Some("Linea"));
}

fn math_word_arg(err: &crate::SemanticError, name: &str) -> String {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .unwrap_or_else(|| panic!("math_word_shadowed arg {name} missing"))
        .value
        .clone()
}

#[test]
fn math_word_shadowed_by_binding_refuses_prefix_forms() {
    // Prefix form: the word spans only the word, and the error carries the
    // binding's identity and span.
    let errors = compile_and_expect(
        "incipit {\n    sit fractus cos ← 3.0\n    sit fractus x ← 1.0\n    nota cos x\n}\n",
        "SEM001",
        DiagnosticId::MathWordShadowed,
    );
    let err = expect_structured_error(
        &errors,
        SemanticErrorKind::VariableUndefined,
        DiagnosticId::MathWordShadowed,
    );
    assert_eq!(math_word_arg(err, "word"), "cos");
    assert_eq!(math_word_arg(err, "binding"), "cos");
    assert_eq!(math_word_arg(err, "binding_kind"), "variable");
    let start: u32 = math_word_arg(err, "binding_start").parse().unwrap();
    let end: u32 = math_word_arg(err, "binding_end").parse().unwrap();
    assert!(end > start);

    // Parameter form.
    let errors = compile_and_expect(
        "functio twice(fractus sin) → f64 {\n    redde sin 1.0\n}\n",
        "SEM001",
        DiagnosticId::MathWordShadowed,
    );
    let err = expect_structured_error(
        &errors,
        SemanticErrorKind::VariableUndefined,
        DiagnosticId::MathWordShadowed,
    );
    assert_eq!(math_word_arg(err, "binding_kind"), "parameter");

    // Function form: the prefix operator is refused when its word is bound to a function.
    let errors = compile_and_expect(
        "functio cos(fractus v) → f64 {\n    redde v * 2.0\n}\nincipit {\n    nota cos 1.0\n}\n",
        "SEM001",
        DiagnosticId::MathWordShadowed,
    );
    let err = expect_structured_error(
        &errors,
        SemanticErrorKind::VariableUndefined,
        DiagnosticId::MathWordShadowed,
    );
    assert_eq!(math_word_arg(err, "binding_kind"), "function");

    compile_and_expect(
        "importa ex \"norma:math\" fixum dic ut cos\nincipit {\n    sit fractus x ← 1.0\n    nota cos x\n}\n",
        "SEM001",
        DiagnosticId::MathWordShadowed,
    );

    // Every key of the closed set is covered, under its reader spelling, and
    // spacing before `(` never changes the refusal.
    for key in radix_lexer::MATH_PREFIX_KEYS {
        for operand in [" x", "(x)", " (x)", "(x + 1.0)"] {
            compile_and_expect(
                &format!(
                    "incipit {{\n    sit signatus {key} ← 3.0\n    sit fractus x ← 1.0\n    nota {key}{operand}\n}}\n"
                ),
                "SEM001",
                DiagnosticId::MathWordShadowed,
            );
        }
    }
}

#[test]
fn en_converted_value_argument_list_resolves_through_the_parser() {
    let pack =
        crate::locale::LocalePack::from_toml_path(&crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let source = r#"
import from "norma:value"
fn read_range(string path, signed offset, signed length) → signed {
    let list<value> args ← [path ↦ value, offset ↦ value, length ↦ value]
    return offset
}
fn wrap(string path) → map<string, value> {
    let map<string, value> fields ← {}
    fields.put("path", path ↦ value)
    return fields
}
"#;
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.hard_error),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn en_math_word_prefix_refusal_covers_binding_kinds() {
    let pack =
        crate::locale::LocalePack::from_toml_path(&crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack");
    for source in [
        "main { let f64 cos ← 3.0 let f64 x ← 1.0 print cos x }",
        "fn twice(f64 sin) → f64 { return sin 1.0 }",
        "fn cos(f64 value) → f64 { return value }\nmain { print cos 1.0 }",
        "import from \"norma:math\" let { cos }\nmain { print cos 1.0 }",
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(pack.clone());
        let result = crate::test_support::analyze_source_with_config(source, config);
        expect_diagnostic(
            &result.diagnostics,
            "SEM001",
            DiagnosticId::MathWordShadowed,
        );
    }
}

#[test]
fn bare_capacity_hole_reports_sem008_capacity_hole_requires_size() {
    let pack =
        crate::locale::LocalePack::from_toml_path(&crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack");
    for source in [
        "fn f(ascii<_> xs) → signed { return 0 }",
        "fn f(list<signed, _> xs) → signed { return 0 }",
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(pack.clone());
        let result = crate::test_support::analyze_source_with_config(source, config);
        expect_diagnostic(
            &result.diagnostics,
            "SEM008",
            DiagnosticId::CapacityHoleRequiresSize,
        );
    }
}

#[test]
fn retired_count_names_are_ordinary_type_identifiers() {
    for name in ["w4", "p2", "w0", "p33"] {
        let source = format!("typus Bad = {name}");
        let fixture = crate::test_support::analyze_source_la(&source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownType)),
            "{name}: {:?}",
            fixture.diagnostics
        );
    }
    let fixture = crate::test_support::analyze_source_la(
        "typus w4 = i32\ntypus p2 = i64\ntypus A = w4\ntypus B = p2",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
}

#[test]
fn count_types_in_radix_domains_keep_the_bounded_parameter_refusal() {
    for source in [
        r#"
@ radix typus W in verba[4] verba[8]
functio bad<verbum W>(W a) → W {
    redde a
}
"#,
        r#"
@ radix typus P in paginae[1] paginae[4]
functio bad<pagina P>(de P x) → verba[32] {
    redde x[0]
}
"#,
    ] {
        let result = crate::test_support::analyze_source_la(source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::RadixTypeBoundedParam)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn named_words_pages_declarations_and_ranges() {
    use crate::test_support::analyze_source_with_config;
    let config = || {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config
    };
    let source = r#"
const size COUNT = 4
type A = words[1]
type B = words[COUNT]
type BigWords = words[64]
type NextWords = words[33]
type Sized<size COUNT> = words[COUNT]
type StaticPage = pages[COUNT]
type C = pages[32]
type D = pages[2]
type BigPages = pages[64]
type NextPages = pages[33]
type Alias<word W = words[8]> = W
class Box<word W = words[4]> { let W value }
interface Contract<word W = words[4]> { fn get() → W }
union Choice<page P = pages[1]> { First { P value } }
schema S { column words[4] id
 column pages[2] block }
"#;
    let mut fixture = analyze_source_with_config(source, config());
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for (name, expected_bits) in [
        ("A", 32u32),
        ("B", 128),
        ("BigWords", 2048),
        ("NextWords", 1056),
    ] {
        let symbol = fixture.interner.intern(name);
        let def = fixture.result.resolver.lookup(symbol).unwrap();
        let ty = fixture.result.resolver.get_symbol(def).unwrap().ty.unwrap();
        let Type::Bits(width) = fixture.result.types.get(ty) else {
            panic!(
                "wrong lowered words type for {name}: {:?}",
                fixture.result.types.get(ty)
            );
        };
        assert_eq!(width.bits(), expected_bits);
    }
    for (name, expected) in [
        ("C", 32u64),
        ("D", 2),
        ("StaticPage", 4),
        ("BigPages", 64),
        ("NextPages", 33),
    ] {
        let symbol = fixture.interner.intern(name);
        let def = fixture.result.resolver.lookup(symbol).unwrap();
        let ty = fixture.result.resolver.get_symbol(def).unwrap().ty.unwrap();
        let Type::Pages { count } = fixture.result.types.get(ty) else {
            panic!(
                "wrong lowered pages type for {name}: {:?}",
                fixture.result.types.get(ty)
            );
        };
        assert_eq!(
            fixture.result.types.get_index(*count),
            &radix_types::IndexExpr::Literal(expected)
        );
    }
    let name = fixture.interner.intern("Sized");
    let param = fixture.interner.intern("COUNT");
    let def = fixture.result.resolver.lookup(name).unwrap();
    let ty = fixture.result.resolver.get_symbol(def).unwrap().ty.unwrap();
    let Type::SymbolicBits { width } = fixture.result.types.get(ty) else {
        panic!("not symbolic bits: {:?}", fixture.result.types.get(ty))
    };
    let radix_types::IndexExpr::Scale { base, factor: 32 } = fixture.result.types.get_index(*width)
    else {
        panic!(
            "not 32x scaled width: {:?}",
            fixture.result.types.get_index(*width)
        )
    };
    assert_eq!(
        fixture.result.types.get_index(*base),
        &radix_types::IndexExpr::Param(param)
    );
    for (source, id) in [
        ("type Bad = words[0]", DiagnosticId::WordsCountOutOfRange),
        ("type Bad = words[2049]", DiagnosticId::WordsCountOutOfRange),
        ("type Bad = pages[0]", DiagnosticId::PagesCountOutOfRange),
        (
            "type Bad = pages[65536]",
            DiagnosticId::PagesCountOutOfRange,
        ),
        (
            "const size COUNT = 2048\ntype Bad = words[COUNT]",
            DiagnosticId::WordsCountOutOfRange,
        ),
        ("type Bad = words[2048]", DiagnosticId::WordsCountOutOfRange),
        (
            "class Bad<page P = pages[65536]> {}",
            DiagnosticId::PagesCountOutOfRange,
        ),
        (
            "schema Bad { column pages[0] x }",
            DiagnosticId::PagesCountOutOfRange,
        ),
    ] {
        let fixture = analyze_source_with_config(source, config());
        let diagnostic = fixture
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{source}: {:?}", fixture.diagnostics));
        assert_eq!(crate::semantic_spec(diagnostic.kind).code, "SEM011");
        assert!(diagnostic.args.iter().any(|arg| arg.name == "count"));
    }
}

#[test]
fn named_words_pages_latin_declarations() {
    let fixture = crate::test_support::analyze_source_la(
        r#"
typus A = verba[32]
typus B = verba[4]
typus BigW = verba[64]
typus C = paginae[1]
typus D = paginae[2]
typus BigP = paginae[64]
typus Alias<verbum W = verba[8]> = W
genus Box<verbum W = verba[4]> { varia W value }
implendum Contract<verbum W = verba[4]> { functio get() → W }
discretio Choice<pagina P = paginae[1]> { First { P value } }
schema S { columna verba[4] id
 columna paginae[2] block }
"#,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
}

#[test]
fn named_words_pages_latin_range_errors() {
    for (source, id) in [
        ("typus Bad = verba[0]", DiagnosticId::WordsCountOutOfRange),
        (
            "typus Bad = paginae[65536]",
            DiagnosticId::PagesCountOutOfRange,
        ),
        (
            "schema S { columna verba[2048] x }",
            DiagnosticId::WordsCountOutOfRange,
        ),
        (
            "genus Bad<pagina P = paginae[65536]> {}",
            DiagnosticId::PagesCountOutOfRange,
        ),
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        let error = expect_diagnostic(&fixture.diagnostics, "SEM011", id);
        assert!(error.args.iter().any(|arg| arg.name == "count"));
    }
}

#[test]
fn alias_imported_generic_module_static_size() {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Box".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: ["N", "M"]
                .into_iter()
                .map(|name| {
                    crate::file_interface::InterfaceGenericParam::new(
                        name,
                        radix_syntax::GenericParamKind::Size,
                    )
                })
                .collect(),
            name: "Box".to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    config.file_interfaces.insert("dt".to_owned(), interface);
    config.namespace_exports.insert(
        "dt".to_owned(),
        [(
            "Box".to_owned(),
            crate::passes::visibility_annotation::VisibilityTier::Public,
        )]
        .into_iter()
        .collect(),
    );
    let mut fixture = crate::test_support::analyze_source_with_config(
        "import from \"./box\" dt\nconst size D = 4\ntype A = dt.Box<size D, size 2>\n",
        config,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let name = fixture.interner.intern("A");
    let def = fixture.result.resolver.lookup(name).unwrap();
    let ty = fixture.result.resolver.get_symbol(def).unwrap().ty.unwrap();
    let Type::Applied(_, args) = fixture.result.types.get(ty) else {
        panic!("not applied: {:?}", fixture.result.types.get(ty))
    };
    let [
        radix_types::AppliedArg::Size(first),
        radix_types::AppliedArg::Size(second),
    ] = args.as_slice()
    else {
        panic!("wrong arguments: {args:?}")
    };
    assert_eq!(
        fixture.result.types.get_index(*first),
        &radix_types::IndexExpr::Literal(4)
    );
    assert_eq!(
        fixture.result.types.get_index(*second),
        &radix_types::IndexExpr::Literal(2)
    );
}

#[test]
fn user_declared_type_shadows_english_builtin_head_by_authored_name() {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let mut fixture = crate::test_support::analyze_source_with_config(
        "class frame {\n    let signed code\n}\n\nfn read_code(frame f) → signed {\n    return f.code\n}\n",
        config,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let frame_sym = fixture.interner.intern("frame");
    let def_id = fixture
        .result
        .resolver
        .lookup_type(frame_sym)
        .expect("user class frame");
    assert!(
        !def_id.is_builtin(),
        "user class `frame` must take precedence over built-in `frame` (`scrinium`) head"
    );
}

#[test]
fn output_word_shadowed_refuses_statement_forms() {
    let pack =
        crate::locale::LocalePack::from_toml_path(&crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack");
    for (source, kind) in [
        (
            "fn print(string value) → void { write value } main { print \"a\" }",
            "function",
        ),
        ("main { let string print ← \"a\" print print }", "variable"),
        (
            "fn f(string print) → void { print \"a\" } main {}",
            "parameter",
        ),
        (
            "import from \"norma:console\" let { print } main { print \"a\" }",
            "variable",
        ),
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(pack.clone());
        let result = crate::test_support::analyze_source_with_config(source, config);
        let diag = expect_diagnostic(
            &result.diagnostics,
            "SEM001",
            DiagnosticId::OutputWordShadowed,
        );
        assert_eq!(
            diag.args.iter().find(|a| a.name == "word").unwrap().value,
            "print"
        );
        assert_eq!(
            diag.args
                .iter()
                .find(|a| a.name == "binding_kind")
                .unwrap()
                .value,
            kind
        );
        for name in ["binding", "binding_start", "binding_end"] {
            assert!(diag.args.iter().any(|a| a.name == name));
        }
    }
    compile_and_expect(
        "functio nota(textus valor) → vacuum { scribe valor } incipit { nota \"a\" }",
        "SEM001",
        DiagnosticId::OutputWordShadowed,
    );
}

#[test]
fn output_word_reject_fixtures_report_shadowing() {
    for (fixture, latin) in [
        (
            include_str!("../../../../corpus/reference/reject/output-word/fn-prefix.fab"),
            false,
        ),
        (
            include_str!("../../../../corpus/reference/reject/output-word/variable-prefix.fab"),
            false,
        ),
        (
            include_str!("../../../../corpus/reference/reject/output-word/import-prefix.fab"),
            false,
        ),
        (
            include_str!("../../../../corpus/reference/reject/output-word/variable-prefix-la.fab"),
            true,
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let result = if latin {
            crate::test_support::analyze_source_la(source)
        } else {
            analyze_english(source)
        };
        expect_diagnostic(
            &result.diagnostics,
            "SEM001",
            DiagnosticId::OutputWordShadowed,
        );
    }
}

/// Analyze an English-surface fixture through the real semantic pipeline.
fn analyze_english(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    crate::test_support::analyze_source_with_config(source, config)
}

#[test]
fn unshadowed_output_statement_forms_resolve_unchanged() {
    // The refusal guards only the shadowed prefix form: with no same-named
    // binding in scope, the bare statement resolves its argument and emits
    // neither the refusal nor the declaration warning.
    for source in [
        "main { print \"a\" }",
        "main { let string greeting ← \"a\" print greeting }",
    ] {
        let result = analyze_english(source);
        assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id.is_some_and(|id| {
                    matches!(
                        id,
                        DiagnosticId::OutputWordShadowed | DiagnosticId::BuiltinWordShadowed
                    )
                })),
            "unshadowed output statement must stay silent: {:?}",
            result.diagnostics
        );
    }
    let la =
        crate::test_support::analyze_source_la("incipit { sit textus salve ← \"a\" nota salve }");
    assert!(la.is_ok(), "diagnostics: {:?}", la.diagnostics);
    assert!(
        !la.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id.is_some_and(|id| {
                matches!(
                    id,
                    DiagnosticId::OutputWordShadowed | DiagnosticId::BuiltinWordShadowed
                )
            })),
        "unshadowed nota statement must stay silent: {:?}",
        la.diagnostics
    );
}

#[test]
fn english_frame_and_directional_view_type_heads_resolve_in_annotations() {
    // The English pack spells the conversation family `channel`, `frame`,
    // `send`, and `receive`. The parser wall keeps those authored words and
    // records the compiler identity on the type expression; the frame
    // registration table itself carries only the canonical Latin keys, so name
    // resolution must accept the classified head rather than look the authored
    // word up as a declaration.
    let fixture = analyze_english(
        "fn open(channel c) → void { return }\n\
         fn send_on(send<string> outgoing) → void { return }\n\
         fn receive_from(receive<string> incoming) → void { return }\n\
         fn unwrap(frame<string> envelope) → void { return }\n",
    );
    assert!(
        fixture.is_ok(),
        "localized frame heads should resolve: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn english_bare_directional_heads_in_generic_arguments_resolve() {
    for head in ["send", "receive"] {
        let source = format!("fn inspect(list<{head}> views) → void {{ return }}");
        let fixture = analyze_english(&source);
        assert!(fixture.is_ok(), "{head}: {:?}", fixture.diagnostics);
    }
}

#[test]
fn english_conversation_family_analysis_accepts_channel_frames_and_views() {
    let fixture = analyze_english(
        r#"
fn count_items(channel s) → signed {
    mut signed n ← 0
    for from s.receive<string>().iterator() let item {
        print item.data
        n ← n + 1
    }
    return n
}

main {
    let channel s ← call 'runtime:echo' ("salve")
    let send<value> outbound ← s.send<value>()
    outbound.sink("ping")
    outbound.finish()
    print count_items(s)
    let channel second ← call 'runtime:echo' ("vale")
    let frame<string> ∪ none first ← second.receive<string>().get()
    print first?data
}
"#,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
}

#[test]
fn user_declared_send_type_shadows_the_directional_view_head() {
    let mut fixture = analyze_english(
        "class send {\n    let signed code\n}\n\nfn read_code(send s) → signed {\n    return s.code\n}\n",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let send_sym = fixture.interner.intern("send");
    let def_id = fixture
        .result
        .resolver
        .lookup_type(send_sym)
        .expect("user class send");
    assert!(
        !def_id.is_builtin(),
        "user class `send` must take precedence over built-in `send` (`meus`) head"
    );
}

/// Read one corpus case's Faber body, without its TOML header or oracle sections.
fn corpus_case_source(relative: &str) -> String {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let mut body = String::new();
    let mut in_faber = false;
    for line in raw.lines() {
        if let Some(tag) = line.strip_prefix("+++ ") {
            in_faber = tag.trim() == "faber";
            continue;
        }
        if in_faber {
            body.push_str(line);
            body.push('\n');
        }
    }
    assert!(!body.is_empty(), "{} has no faber section", path.display());
    body
}

#[test]
fn english_conversation_reference_cases_analyze_clean() {
    // Regression: after the localized built-in type-head work landed, the
    // English spellings of the conversation family (`send<T>`, `receive<T>`,
    // `frame<T>`, and `value` as a generic argument) were looked up as
    // declarations and both English reference exemplars failed analysis with
    // SEM002:unknown_type. Analyze the committed programs themselves, so the
    // exact cases the corpus runs are pinned at the analysis layer.
    for case in [
        "../../corpus/reference/method/meus/sermo-live-directional.fab",
        "../../corpus/reference/type/sermo/sermo-channel.fab",
    ] {
        let fixture = analyze_english(&corpus_case_source(case));
        assert!(fixture.is_ok(), "{case}: {:?}", fixture.diagnostics);
    }
}

#[test]
fn latin_norma_console_sink_identity_rows() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../native/norma/locale/la/pack.toml");
    let pack = crate::locale::LocalePack::from_library_members_path(path)
        .expect("Latin Norma member fragment");
    for (provider, package) in [("norma", None), ("package", Some("norma"))] {
        let identity = InterfaceLibraryIdentity {
            provider: provider.to_owned(),
            package: package.map(str::to_owned),
            module_path: vec!["console".to_owned()],
        };
        for name in ["out", "err"] {
            assert_eq!(
                pack.library_member_surface(&identity, None, InterfaceMemberKind::Const, name),
                Some(name),
                "{provider} console.{name}"
            );
            assert_eq!(
                pack.library_member_surface(&identity, None, InterfaceMemberKind::Function, name),
                None,
                "sink must remain a const"
            );
        }
        assert_eq!(
            pack.library_member_surface(&identity, None, InterfaceMemberKind::Const, "other"),
            None
        );
    }
}
