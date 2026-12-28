use super::*;
use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, Codegen};
use radix_hir::{
    HirBlock, HirFunction, HirInterface, HirItem, HirItemKind, HirModule, HirParam, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, Primitive, SemanticMutability, TypeTable};

/// Swift text of `func grow(xs: <param_ty>)` in a module that declares the
/// function, so the name catalog classifies `xs` as a parameter binding.
/// [`parameter_function_text`] pins its parameter to `number`; an
/// access-marked collection parameter needs its own table, so it comes here.
fn collection_parameter_function_text(param_ty: radix_types::TypeId, types: &TypeTable) -> String {
    let mut interner = Interner::new();
    let span = Span::default();
    let func = HirFunction {
        name: interner.intern("grow"),
        type_params: vec![],
        params: vec![HirParam {
            def_id: DefId(1),
            name: interner.intern("xs"),
            ty: param_ty,
            mode: if types.is_mut_view(param_ty) {
                radix_hir::HirParamMode::Mut
            } else {
                radix_hir::HirParamMode::Owned
            },
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock {
            discipline: Default::default(),
            statements: vec![],
            expr: None,
            span,
            breakable: None,
            end: None,
        }),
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
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func.clone())),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, types, &interner);
    let mut writer = CodeWriter::new();
    generate_function(&codegen, DefId(1), &func, &mut writer).expect("parameter function emits");
    writer.finish()
}

/// A `ref` (immutable) collection parameter must not gain a writable carrier:
/// the read-only binding is the point of the marker.
#[test]
fn immutable_collection_parameter_has_no_writable_carrier() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let param_ty = types.reference(SemanticMutability::Immutable, list);
    let output = collection_parameter_function_text(param_ty, &types);
    assert!(
        !output.contains("var p_xs = p_xs"),
        "a ref collection parameter must stay read-only, got: {output:?}"
    );
}

/// An unmarked collection parameter stays read-only too.
#[test]
fn unmarked_collection_parameter_has_no_writable_carrier() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let output = collection_parameter_function_text(list, &types);
    assert!(
        !output.contains("var p_xs = p_xs"),
        "an unmarked collection parameter must stay read-only, got: {output:?}"
    );
}

/// A genus `Tab` (`DefId(1)`) with a static `LIMIT = 3` and an instance `w`.
fn static_field_genus(
    interner: &mut Interner,
    types: &TypeTable,
    generic: bool,
) -> (HirModule, radix_lexer::Symbol) {
    let tab = interner.intern("Tab");
    let limit = interner.intern("LIMIT");
    let w = interner.intern("w");
    let number = types.primitive(Primitive::Int);
    let field = |def: u32, name, modifier| radix_hir::HirField {
        def_id: DefId(def),
        name,
        ty: number,
        modifier: Some(modifier),
        sponte: false,
        annotations: Vec::new(),
        init: Some(radix_hir::HirExpression {
            id: radix_hir::HirId(0),
            kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(3)),
            ty: Some(number),
            span: Span::default(),
        }),
        span: Span::default(),
    };
    let strukt = HirStruct {
        name: tab,
        type_params: if generic {
            vec![radix_hir::HirTypeParam {
                domain: None,
                def_id: DefId(9),
                kind: radix_syntax::GenericParamKind::Type,
                name: interner.intern("T"),
                span: Span::default(),
                constraint: radix_hir::HirTypeParamConstraint::Any,
                default: None,
            }]
        } else {
            Vec::new()
        },
        fields: vec![
            field(10, limit, radix_syntax::FieldModifier::Const),
            field(11, w, radix_syntax::FieldModifier::Mut),
        ],
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(strukt),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    (hir, tab)
}

#[test]
fn static_field_read_generic_type_fails_closed() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let (hir, _) = static_field_genus(&mut interner, &types, true);
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let HirItemKind::Struct(strukt) = &hir.items[0].kind else {
        unreachable!()
    };
    let mut writer = CodeWriter::new();
    let err = generate_struct(&codegen, DefId(1), strukt, &mut writer)
        .expect_err("generic static must fail closed");
    let args: Vec<(&str, &str)> = err
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect();
    assert_eq!(
        args,
        [
            ("issue", "swift_static_field_generic_type"),
            ("type", "Tab")
        ]
    );
}

/// Swift text of `fn <name><T[ implements Weighable<T>]>(<params>) -> <ret>`,
/// in a module that also declares the `Weighable<T>` interface (`DefId(1)`).
fn generic_function_text(bounded: bool, param_ty_is_t: bool) -> String {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let weighable = interner.intern("Weighable");
    let larger = interner.intern("larger");
    let t = interner.intern("T");
    let a = interner.intern("a");
    let t_ty = types.intern(radix_types::Type::Param(t));
    let text = types.primitive(Primitive::String);
    let constraint = if bounded {
        radix_hir::HirTypeParamConstraint::Implements(vec![radix_types::ContractRef {
            contract: DefId(1),
            args: vec![t_ty],
        }])
    } else {
        radix_hir::HirTypeParamConstraint::Any
    };
    let params = if param_ty_is_t {
        vec![HirParam {
            def_id: DefId(3),
            name: a,
            ty: t_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::default(),
        }]
    } else {
        Vec::new()
    };
    let func = HirFunction {
        name: larger,
        type_params: vec![radix_hir::HirTypeParam {
            domain: None,
            def_id: DefId(4),
            kind: radix_syntax::GenericParamKind::Type,
            name: t,
            span: Span::default(),
            constraint,
            default: None,
        }],
        params,
        cli_args: None,
        ret_ty: Some(if param_ty_is_t { t_ty } else { text }),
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
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: radix_hir::HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Interface(HirInterface {
                    sizes: Vec::new(),
                    name: weighable,
                    type_params: Vec::new(),
                    methods: Vec::new(),
                }),
                span: Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: radix_hir::HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Function(Box::new(func.clone())),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    generate_function(&codegen, DefId(2), &func, &mut writer).expect("generic function emits");
    writer.finish()
}

#[test]
fn generic_parameter_missing_from_the_signature_is_not_declared() {
    let out = generic_function_text(false, false);
    assert!(out.starts_with("func larger() -> String"), "{out}");
}

#[test]
fn async_generator_is_refused_instead_of_using_async_stream() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let name = interner.intern("numbers");
    let func = HirFunction {
        name,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(number),
        err_ty: None,
        body: None,
        is_generator: true,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::AsyncStream,
        is_async: true,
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
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func.clone())),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();

    let error = generate_function(&codegen, DefId(1), &func, &mut writer)
        .expect_err("async generator is not synchronous IteratorProtocol");
    assert!(
        error.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "swift_async_generator_unsupported_not_yet"
        }),
        "async generator rejection needs its structured issue: {error:?}"
    );
    assert!(writer.as_str().is_empty(), "refusal must precede output");
}

// ── Type alias emission ─────────────────────────────────────────────

/// Build `HirModule` + alias for a `typus A` whose body is `ty`, generic
/// when `type_params` is non-empty.
fn alias_module(
    interner: &mut Interner,
    types: &TypeTable,
    generic: bool,
) -> (HirModule, radix_hir::HirTypeAlias) {
    let name = interner.intern("A");
    let number = types.primitive(Primitive::Int);
    let type_params = if generic {
        vec![radix_hir::HirTypeParam {
            domain: None,
            def_id: DefId(2),
            kind: radix_syntax::GenericParamKind::Type,
            name: interner.intern("T"),
            span: Span::default(),
            constraint: radix_hir::HirTypeParamConstraint::Any,
            default: None,
        }]
    } else {
        Vec::new()
    };
    let alias = radix_hir::HirTypeAlias {
        name,
        type_params,
        ty: number,
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::TypeAlias(alias.clone()),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    (hir, alias)
}

/// A non-generic alias emits the Swift `typealias` declaration spelling its
/// body through `type_to_swift`.
#[test]
fn type_alias_emits_swift_typealias() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let (hir, alias) = alias_module(&mut interner, &types, false);
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    generate_type_alias(&codegen, DefId(1), &alias, &mut writer)
        .expect("a non-generic alias emits a declaration");
    let output = writer.finish();
    assert!(output.contains("typealias A = Int"), "{output:?}");
}

/// A generic alias emits no declaration at all: every applied use site
/// renders its substituted body, so the name is never spelled.
#[test]
fn generic_alias_emits_no_declaration() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let (hir, alias) = alias_module(&mut interner, &types, true);
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    assert!(codegen.is_generic_alias(DefId(1)), "the alias is generic");
    let mut writer = CodeWriter::new();
    generate_type_alias(&codegen, DefId(1), &alias, &mut writer)
        .expect("emitting a generic alias succeeds by writing nothing");
    let output = writer.finish();
    assert!(output.is_empty(), "generic alias emitted: {output:?}");
}

// ── Failable generators ─────────────────────────────────────────────

/// The `cede 0` statement every generator body in these tests carries.
fn cede_zero(number: radix_types::TypeId, span: Span) -> radix_hir::HirStatement {
    let value = HirExpression {
        id: radix_hir::HirId(11),
        kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
        ty: Some(number),
        span,
    };
    radix_hir::HirStatement {
        id: radix_hir::HirId(10),
        kind: radix_hir::HirStatementKind::Expr(HirExpression {
            id: radix_hir::HirId(12),
            kind: radix_hir::HirExpressionKind::Yield(Box::new(value)),
            ty: Some(number),
            span,
        }),
        span,
    }
}

/// A failable synchronous generator declares the throwing carrier and its
/// consumer pulls it with `try`; an uncaught mid-stream `iace` fails the run
/// instead of being dropped when the producer stops.
#[test]
fn failable_generator_uses_the_throwing_carrier_end_to_end() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let cursor = types.cursor(number);
    let mut interner = Interner::new();
    let name = interner.intern("stream");
    let binding_name = interner.intern("n");
    let span = Span::default();
    let func = HirFunction {
        name,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(number),
        err_ty: Some(text),
        body: Some(HirBlock::simple(vec![cede_zero(number, span)], None, span)),
        is_generator: true,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncStream,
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
    let iter = HirExpression {
        id: radix_hir::HirId(20),
        kind: radix_hir::HirExpressionKind::Call(
            Box::new(HirExpression {
                id: radix_hir::HirId(21),
                kind: radix_hir::HirExpressionKind::Path(DefId(1)),
                ty: None,
                span,
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(cursor),
        span,
    };
    let walk = HirExpression {
        id: radix_hir::HirId(22),
        kind: radix_hir::HirExpressionKind::For {
            mode: radix_hir::HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(2),
            binding_name,
            binding_ty: Some(number),
            iter: Box::new(iter),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![], None, span),
            mutable: false,
        },
        ty: None,
        span,
    };
    let entry = HirBlock::simple(
        vec![radix_hir::HirStatement {
            id: radix_hir::HirId(23),
            kind: radix_hir::HirStatementKind::Expr(walk),
            span,
        }],
        None,
        span,
    );
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func)),
            span,
        }],
        entry: Some(entry),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("a failable generator emits on the Swift route");
    let code = output.code;
    assert!(
        code.contains("func stream() throws -> FaberSyncThrowingGenerator<Int>"),
        "the declaration needs the throwing carrier: {code}"
    );
    assert!(
        code.contains("try produce { state.send($0) }"),
        "the producer closure must throw through the carrier: {code}"
    );
    assert!(
        code.contains("= try __faber_iter_") && code.contains(".next() {"),
        "the consumer must pull with `try`: {code}"
    );
    assert!(
        code.contains("faberFail(FaberRuntimeError.message(from: error), 70)"),
        "an uncaught mid-stream error must fail the run: {code}"
    );
}

/**
 * A failable generator consumed anywhere but the source of `itera ex` is
 * refused by name. `FaberSyncThrowingGenerator` carries a throwing pull, not
 * `Sequence`, so a binding, an argument or a materialized list would reach
 * swiftc as a type error instead of a diagnostic.
 */
#[test]
fn failable_generator_consumer_other_than_itera_ex_is_refused() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let cursor = types.cursor(number);
    let mut interner = Interner::new();
    let name = interner.intern("stream");
    let binding_name = interner.intern("s");
    let span = Span::default();
    let func = HirFunction {
        name,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(number),
        err_ty: Some(text),
        body: Some(HirBlock::simple(vec![cede_zero(number, span)], None, span)),
        is_generator: true,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncStream,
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
    let call = HirExpression {
        id: radix_hir::HirId(20),
        kind: radix_hir::HirExpressionKind::Call(
            Box::new(HirExpression {
                id: radix_hir::HirId(21),
                kind: radix_hir::HirExpressionKind::Path(DefId(1)),
                ty: None,
                span,
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(cursor),
        span,
    };
    let binding = radix_hir::HirStatement {
        id: radix_hir::HirId(22),
        kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(2),
            name: binding_name,
            ty: Some(cursor),
            init: Some(call),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let entry = HirBlock::simple(vec![binding], None, span);
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func)),
            span,
        }],
        entry: Some(entry),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let error = codegen
        .generate(&hir, &types, &interner)
        .expect_err("a bound failable generator is not consumable");
    assert!(
        error.args.iter().any(|arg| {
            arg.name == "issue"
                && arg.value == "swift_failable_generator_consumer_unsupported_not_yet"
        }),
        "the refusal needs its structured issue: {error:?}"
    );
}

/// A failable generator declared as a genus method takes the throwing
/// carrier too; the method route is a separate declaration emitter.
#[test]
fn failable_generator_method_uses_the_throwing_carrier() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let span = Span::default();
    let func = HirFunction {
        name: interner.intern("emit"),
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(number),
        err_ty: Some(text),
        body: Some(HirBlock::simple(vec![cede_zero(number, span)], None, span)),
        is_generator: true,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncStream,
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
    let strukt = HirStruct {
        name: interner.intern("Stream"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: vec![radix_hir::HirMethod {
            def_id: DefId(2),
            func: func.clone(),
            annotations: Vec::new(),
            receiver: radix_hir::HirReceiver::Ref,
            span,
        }],
        implements: Vec::new(),
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(strukt),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    write_class_method(&codegen, DefId(2), &func, &mut writer)
        .expect("a failable generator method emits");
    let output = writer.finish();
    assert!(
        output.contains("func emit() throws -> FaberSyncThrowingGenerator<Int>"),
        "{output}"
    );
    assert!(
        output.contains("{ return FaberSyncThrowingGenerator<Int> { __faberYield in"),
        "{output}"
    );
}

/// A printed generator shows its materialized yields in list shape, and a
/// `cursor ↦ lista` conversion materializes the same way; the cursor value
/// itself is not a Swift `Sequence` printed by its carrier name.
#[test]
fn generator_cursor_materializes_for_print_and_lista_conversion() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let cursor = types.cursor(number);
    let list = types.array(number);
    let mut interner = Interner::new();
    let name = interner.intern("stream");
    let span = Span::default();
    let func = HirFunction {
        name,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(number),
        err_ty: None,
        body: Some(HirBlock::simple(vec![], None, span)),
        is_generator: true,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncStream,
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
    let call = HirExpression {
        id: radix_hir::HirId(20),
        kind: radix_hir::HirExpressionKind::Call(
            Box::new(HirExpression {
                id: radix_hir::HirId(21),
                kind: radix_hir::HirExpressionKind::Path(DefId(1)),
                ty: None,
                span,
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(cursor),
        span,
    };
    let conversion = HirExpression {
        id: radix_hir::HirId(23),
        kind: radix_hir::HirExpressionKind::Conversion {
            source: Box::new(call.clone()),
            target: radix_hir::HirConversionTarget::Type(list),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(list),
        span,
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func)),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    crate::expr::write_scribe_arg_value(&codegen, &call, &mut writer, false)
        .expect("a printed generator materializes");
    let out = writer.finish();
    assert!(
        out.contains("Array(stream())") && out.contains("joined(separator: \", \")"),
        "a printed cursor must render in list shape: {out}"
    );
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &conversion, &mut writer)
        .expect("a cursor to list conversion materializes");
    assert_eq!(writer.finish(), "Array(stream())");
}

/// A failable generator method call is consumed by the same throwing pull
/// loop as a free generator: the receiver route reaches the throwing carrier
/// and the loop spells `try … .next()` so a mid-stream `iace` can propagate.
#[test]
fn failable_generator_method_call_is_consumed_by_a_try_pull_loop() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let struct_ty = types.intern(radix_types::Type::Struct(DefId(1)));
    let cursor = types.cursor(number);
    let mut interner = Interner::new();
    let span = Span::default();
    let method = interner.intern("emit");
    let func = HirFunction {
        name: method,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(number),
        err_ty: Some(text),
        body: Some(HirBlock::simple(vec![cede_zero(number, span)], None, span)),
        is_generator: true,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncStream,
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
    let strukt = HirStruct {
        name: interner.intern("Stream"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: vec![radix_hir::HirMethod {
            def_id: DefId(2),
            func: func.clone(),
            annotations: Vec::new(),
            receiver: radix_hir::HirReceiver::Ref,
            span,
        }],
        implements: Vec::new(),
    };
    let receiver = HirExpression {
        id: radix_hir::HirId(30),
        kind: radix_hir::HirExpressionKind::Path(DefId(3)),
        ty: Some(struct_ty),
        span,
    };
    let call = HirExpression {
        id: radix_hir::HirId(31),
        kind: radix_hir::HirExpressionKind::MethodCall(
            Box::new(receiver),
            method,
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(cursor),
        span,
    };
    let binding_name = interner.intern("n");
    let walk = HirExpression {
        id: radix_hir::HirId(32),
        kind: radix_hir::HirExpressionKind::For {
            mode: radix_hir::HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(4),
            binding_name,
            binding_ty: Some(number),
            iter: Box::new(call),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![], None, span),
            mutable: false,
        },
        ty: None,
        span,
    };
    let local = radix_hir::HirStatement {
        id: radix_hir::HirId(34),
        kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(3),
            name: interner.intern("s"),
            ty: Some(struct_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let entry = HirBlock::simple(
        vec![
            local,
            radix_hir::HirStatement {
                id: radix_hir::HirId(33),
                kind: radix_hir::HirStatementKind::Expr(walk),
                span,
            },
        ],
        None,
        span,
    );
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(strukt),
            span,
        }],
        entry: Some(entry),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("a failable generator method consumer emits");
    let code = output.code;
    assert!(
        code.contains(".emit()") && code.contains("while let ") && code.contains(".next() {"),
        "the method call must be pulled through a throwing loop: {code}"
    );
    assert!(
        code.contains("= try __faber_iter_"),
        "the method producer call carries the throwing pull: {code}"
    );
}

/// A method whose `magnitudo` parameter only the return shape mentions has no
/// protocol-signature slot for the trailing Swift argument, so the declaration
/// refuses instead of emitting a body over an unbound size witness.
#[test]
fn method_with_return_only_size_parameter_refuses() {
    let mut interner = Interner::new();
    let mut types = radix_types::TypeTable::new();
    let float = types.primitive(radix_types::Primitive::Float);
    let list = types.array(float);
    let n = types.intern_index(radix_types::IndexExpr::Param(interner.intern("N")));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![n]));
    let tensor = types.tensor_with_shape(float, shape);
    let func = HirFunction {
        name: interner.intern("columna"),
        type_params: vec![radix_hir::HirTypeParam {
            def_id: DefId(20),
            kind: radix_syntax::GenericParamKind::Size,
            name: interner.intern("N"),
            span: Span::default(),
            constraint: radix_hir::HirTypeParamConstraint::Any,
            default: None,
            domain: None,
        }],
        params: vec![HirParam {
            def_id: DefId(21),
            name: interner.intern("plana"),
            ty: list,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::default(),
        }],
        cli_args: None,
        ret_ty: Some(tensor),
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
    let strukt = HirStruct {
        name: interner.intern("Tab"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: vec![radix_hir::HirMethod {
            def_id: DefId(5),
            func,
            annotations: Vec::new(),
            receiver: radix_hir::HirReceiver::Ref,
            span: Span::default(),
        }],
        implements: Vec::new(),
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(strukt.clone()),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    let error = write_class_method(&codegen, DefId(5), &strukt.methods[0].func, &mut writer)
        .expect_err("a method has no trailing size slot");
    let issue = error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .expect("refusal carries an issue");
    assert_eq!(issue, "swift_return_only_size_method_unsupported_not_yet");
}

/// A method of a genus whose forwarded associated-size supply makes typecheck
/// append the unshadowed owner descriptors after the method-local ones
/// (`shape_type_params` in typecheck). A witnessed owner size — owner
/// descriptor ordinal 2 here — must resolve through the appended descriptors
/// and emit its entry binding instead of refusing for lack of a descriptor.
#[test]
fn method_emits_appended_owner_witness_size_bindings() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = Span::default();
    let owner_params = vec![
        witness_type_param(
            &mut interner,
            DefId(10),
            "T",
            radix_syntax::GenericParamKind::Type,
            span,
        ),
        witness_type_param(
            &mut interner,
            DefId(11),
            "D",
            radix_syntax::GenericParamKind::Size,
            span,
        ),
    ];
    let method_params = vec![witness_type_param(
        &mut interner,
        DefId(30),
        "E",
        radix_syntax::GenericParamKind::Size,
        span,
    )];
    let (strukt, func) =
        owner_witness_harness(&mut interner, &mut types, owner_params, method_params);
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(strukt.clone()),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    // Producer ordinals over the appended descriptor list [E, T, D]: E binds
    // from the method-local carrier (parameter 1), D from the owner-shaped
    // carrier (parameter 0).
    let bindings = vec![
        crate::shape_boundary::RuntimeSizeBinding {
            parameter: 0,
            witness: parameter_axis_witness(&mut types, 1),
            span,
        },
        crate::shape_boundary::RuntimeSizeBinding {
            parameter: 2,
            witness: parameter_axis_witness(&mut types, 0),
            span,
        },
    ];
    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_shape_obligations(crate::shape_boundary::SwiftShapeObligations {
        function_size_bindings: std::iter::once((DefId(5), bindings)).collect(),
        ..crate::shape_boundary::SwiftShapeObligations::default()
    });
    let mut writer = CodeWriter::new();
    write_class_method(&codegen, DefId(5), &func, &mut writer)
        .expect("a witnessed owner size resolves through the appended descriptors");
    let code = writer.finish();
    assert!(
        code.contains("let E = "),
        "the method-local ordinal still binds its own descriptor: {code}"
    );
    assert!(
        code.contains("let D = "),
        "the appended owner ordinal binds the owner descriptor: {code}"
    );
    assert!(
        code.contains("guard D >= 0") && code.contains("guard E >= 0"),
        "each binding keeps its negativity guard: {code}"
    );
}

/// The appended descriptor list skips owner parameters shadowed by a
/// method-local name, so ordinals after the method-local descriptors resolve
/// to the next unshadowed owner descriptor, never to the shadowed name.
#[test]
fn method_appended_owner_ordinal_skips_shadowed_owner_name() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = Span::default();
    let owner_params = vec![
        witness_type_param(
            &mut interner,
            DefId(10),
            "N",
            radix_syntax::GenericParamKind::Size,
            span,
        ),
        witness_type_param(
            &mut interner,
            DefId(11),
            "D",
            radix_syntax::GenericParamKind::Size,
            span,
        ),
    ];
    let method_params = vec![witness_type_param(
        &mut interner,
        DefId(30),
        "N",
        radix_syntax::GenericParamKind::Size,
        span,
    )];
    let (strukt, func) =
        owner_witness_harness(&mut interner, &mut types, owner_params, method_params);
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(strukt.clone()),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    // Producer ordinals over the appended descriptor list [N(local), D]:
    // ordinal 0 is the shadowing method-local descriptor, ordinal 1 is the
    // first unshadowed owner descriptor, D.
    let bindings = vec![
        crate::shape_boundary::RuntimeSizeBinding {
            parameter: 0,
            witness: parameter_axis_witness(&mut types, 1),
            span,
        },
        crate::shape_boundary::RuntimeSizeBinding {
            parameter: 1,
            witness: parameter_axis_witness(&mut types, 0),
            span,
        },
    ];
    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_shape_obligations(crate::shape_boundary::SwiftShapeObligations {
        function_size_bindings: std::iter::once((DefId(5), bindings)).collect(),
        ..crate::shape_boundary::SwiftShapeObligations::default()
    });
    let mut writer = CodeWriter::new();
    write_class_method(&codegen, DefId(5), &func, &mut writer)
        .expect("shadowed owner names stay out of the appended descriptor list");
    let code = writer.finish();
    assert!(
        code.contains("let N = "),
        "the method-local N descriptor binds ordinal 0: {code}"
    );
    assert!(
        code.contains("let D = "),
        "ordinal 1 binds D, not the shadowed owner N: {code}"
    );
}

/// One generic descriptor row for the witness harness.
fn witness_type_param(
    interner: &mut Interner,
    def_id: DefId,
    name: &str,
    kind: radix_syntax::GenericParamKind,
    span: Span,
) -> radix_hir::HirTypeParam {
    radix_hir::HirTypeParam {
        def_id,
        kind,
        name: interner.intern(name),
        span,
        constraint: radix_hir::HirTypeParamConstraint::Any,
        default: None,
        domain: None,
    }
}

/// One runtime witness: the first shape axis of a harness tensor parameter.
fn parameter_axis_witness(types: &mut TypeTable, carrier: u32) -> radix_types::IndexId {
    types.intern_index(radix_types::IndexExpr::Runtime(
        radix_types::RuntimeExtentId::FunctionParameterAxis {
            parameter: carrier,
            axis: 0,
        },
    ))
}

/// Method `read` of genus `Box` whose first tensor parameter is shaped `[D]`
/// and second `[N]`, with the given owner and method-local descriptors.
///
/// Mirrors the typecheck producer's forwarded-supply shape: `Box<T, size D>`
/// (or `Box<size N, size D>`) declaring `fn read<size E|size N>(
/// owner_shape: tensor<f32,[D]>, method_shape: tensor<f32,[N]>)`, whose
/// function-entry size bindings name both descriptors.
fn owner_witness_harness(
    interner: &mut Interner,
    types: &mut TypeTable,
    owner_params: Vec<radix_hir::HirTypeParam>,
    method_params: Vec<radix_hir::HirTypeParam>,
) -> (HirStruct, HirFunction) {
    let span = Span::default();
    let float = types.primitive(radix_types::Primitive::Float);
    let owner_tensor = {
        let axis = types.intern_index(radix_types::IndexExpr::Param(interner.intern("D")));
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis]));
        types.tensor_with_shape(float, shape)
    };
    let method_tensor = {
        let axis = types.intern_index(radix_types::IndexExpr::Param(interner.intern("N")));
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis]));
        types.tensor_with_shape(float, shape)
    };
    let func = HirFunction {
        name: interner.intern("read"),
        type_params: method_params,
        params: vec![
            HirParam {
                def_id: DefId(31),
                name: interner.intern("owner_shape"),
                ty: owner_tensor,
                mode: radix_hir::HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span,
            },
            HirParam {
                def_id: DefId(32),
                name: interner.intern("method_shape"),
                ty: method_tensor,
                mode: radix_hir::HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span,
            },
        ],
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock {
            discipline: Default::default(),
            statements: vec![],
            expr: None,
            span,
            breakable: None,
            end: None,
        }),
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
    let method_def = DefId(5);
    let strukt = HirStruct {
        name: interner.intern("Box"),
        type_params: owner_params,
        fields: Vec::new(),
        methods: vec![radix_hir::HirMethod {
            def_id: method_def,
            func: func.clone(),
            annotations: Vec::new(),
            receiver: radix_hir::HirReceiver::Ref,
            span,
        }],
        implements: Vec::new(),
    };
    (strukt, func)
}

/// The appended-descriptor lookup keeps decl.rs's guards: an owner descriptor
/// of a non-size kind still refuses as a type parameter, and an ordinal past
/// every descriptor still refuses as missing.
#[test]
fn method_appended_owner_ordinal_keeps_descriptor_refusals() {
    let refused = |parameter: u32| {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let span = Span::default();
        let owner_params = vec![
            witness_type_param(
                &mut interner,
                DefId(10),
                "T",
                radix_syntax::GenericParamKind::Type,
                span,
            ),
            witness_type_param(
                &mut interner,
                DefId(11),
                "D",
                radix_syntax::GenericParamKind::Size,
                span,
            ),
        ];
        let method_params = vec![witness_type_param(
            &mut interner,
            DefId(30),
            "E",
            radix_syntax::GenericParamKind::Size,
            span,
        )];
        let (strukt, func) =
            owner_witness_harness(&mut interner, &mut types, owner_params, method_params);
        let hir = HirModule {
            items: vec![HirItem {
                annotations: Vec::new(),
                id: radix_hir::HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Struct(strukt),
                span,
            }],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let binding = crate::shape_boundary::RuntimeSizeBinding {
            parameter,
            witness: parameter_axis_witness(&mut types, 0),
            span,
        };
        let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
        codegen.set_shape_obligations(crate::shape_boundary::SwiftShapeObligations {
            function_size_bindings: std::iter::once((DefId(5), vec![binding])).collect(),
            ..crate::shape_boundary::SwiftShapeObligations::default()
        });
        let mut writer = CodeWriter::new();
        write_class_method(&codegen, DefId(5), &func, &mut writer)
            .expect_err("an unresolvable descriptor keeps its refusal")
            .message
    };
    // Appended ordinal 1 names the owner's typus descriptor T.
    assert_eq!(
        refused(1),
        "Swift function size witness refers to a type parameter"
    );
    // No descriptor list, local or appended, reaches ordinal 9.
    assert_eq!(
        refused(9),
        "Swift function size witness has no generic descriptor"
    );
}

#[test]
fn optional_tensor_shape_witness_uses_optional_chaining() {
    let mut types = TypeTable::new();
    let float_ty = types.primitive(Primitive::Float);
    let mut interner = Interner::new();
    let n_sym = interner.intern("N");
    let n_idx = types.intern_index(radix_types::IndexExpr::Param(n_sym));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![n_idx]));
    let tensor_ty = types.tensor_with_shape(float_ty, shape);
    let opt_tensor_ty = types.intern(Type::Option(tensor_ty));
    assert_eq!(
        crate::shape_boundary::axis_expr_for_type_optional("p_first", 0, opt_tensor_ty, &types),
        ("p_first?.shape[0]".to_owned(), true)
    );
    assert_eq!(
        crate::shape_boundary::axis_expr_for_type_optional("p_first", 0, tensor_ty, &types),
        ("p_first.shape[0]".to_owned(), false)
    );
}

#[test]
fn unrebound_mutable_boxed_collection_local_emits_let() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.intern(Type::Array(int_ty));
    let void_ty = types.primitive(Primitive::Void);
    let mut interner = Interner::new();
    let demo_sym = interner.intern("demo");
    let items_sym = interner.intern("items");
    let alias_sym = interner.intern("alias");
    let span = Span::new(0, 0);

    let body = HirBlock::simple(
        vec![
            radix_hir::HirStatement {
                id: HirId(2),
                kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: DefId(2),
                    name: items_sym,
                    ty: Some(list_ty),
                    init: Some(HirExpression {
                        id: HirId(3),
                        kind: HirExpressionKind::Array(vec![]),
                        ty: Some(list_ty),
                        span,
                    }),
                    mutable: true,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span,
            },
            radix_hir::HirStatement {
                id: HirId(4),
                kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: DefId(3),
                    name: alias_sym,
                    ty: Some(list_ty),
                    init: Some(HirExpression {
                        id: HirId(5),
                        kind: HirExpressionKind::Path(DefId(2)),
                        ty: Some(list_ty),
                        span,
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span,
            },
        ],
        None,
        span,
    );
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: demo_sym,
                type_params: vec![],
                params: vec![],
                ret_ty: Some(void_ty),
                err_ty: None,
                body: Some(body),
                is_async: false,
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
                is_capturing: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                cli_args: None,
            })),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen.generate(&hir, &types, &interner).unwrap();
    assert!(
        output.code.contains("let _fabbox_l_items: FaberRef<[Int]>"),
        "unrebound boxed collection local should emit `let`, got:\n{}",
        output.code
    );
}

#[test]
fn conversion_assign_rebinds_aliased_collection() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.intern(Type::Array(int_ty));
    let void_ty = types.primitive(Primitive::Void);
    let mut interner = Interner::new();
    let demo_sym = interner.intern("demo");
    let items_sym = interner.intern("items");
    let alias_sym = interner.intern("alias");
    let span = Span::new(0, 0);

    let body = HirBlock::simple(
        vec![
            radix_hir::HirStatement {
                id: HirId(2),
                kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: DefId(2),
                    name: items_sym,
                    ty: Some(list_ty),
                    init: Some(HirExpression {
                        id: HirId(3),
                        kind: HirExpressionKind::Array(vec![]),
                        ty: Some(list_ty),
                        span,
                    }),
                    mutable: true,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span,
            },
            radix_hir::HirStatement {
                id: HirId(4),
                kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: DefId(3),
                    name: alias_sym,
                    ty: Some(list_ty),
                    init: Some(HirExpression {
                        id: HirId(5),
                        kind: HirExpressionKind::Path(DefId(2)),
                        ty: Some(list_ty),
                        span,
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span,
            },
            radix_hir::HirStatement {
                id: HirId(6),
                kind: radix_hir::HirStatementKind::Expr(HirExpression {
                    id: HirId(7),
                    kind: HirExpressionKind::ConversionAssign {
                        target: Box::new(HirExpression {
                            id: HirId(8),
                            kind: HirExpressionKind::Path(DefId(2)),
                            ty: Some(list_ty),
                            span,
                        }),
                        source: Box::new(HirExpression {
                            id: HirId(9),
                            kind: HirExpressionKind::Array(vec![]),
                            ty: Some(list_ty),
                            span,
                        }),
                        recovery: None,
                        params: vec![],
                    },
                    ty: Some(list_ty),
                    span,
                }),
                span,
            },
        ],
        None,
        span,
    );
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: demo_sym,
                type_params: vec![],
                params: vec![],
                ret_ty: Some(void_ty),
                err_ty: None,
                body: Some(body),
                is_async: false,
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
                is_capturing: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                cli_args: None,
            })),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen.generate(&hir, &types, &interner).unwrap();
    assert!(
        output.code.contains("_fabbox_l_items = FaberRef("),
        "{}",
        output.code
    );
    assert!(output.code.contains("_ = ({ "), "{}", output.code);
}
