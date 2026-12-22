//! Emit tests for failable plumbing across modules and error boundaries
//! (need 9a10a444): an imported `⇥` function is a failable call, a leaf fault
//! crosses into the channel as an error value, and a declared `@ conversion`
//! row converts an error at the propagation boundary.

use crate::GoCodegen;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, FailableFacts, HirAnnotation, HirBlock, HirConversionTarget, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirModule, HirParam, HirParamMode,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeId, TypeTable};

const SERMO: DefId = DefId(61);
const FAULT: DefId = DefId(62);
const ROW: DefId = DefId(63);
const CALLER: DefId = DefId(64);
const CALLEE: DefId = DefId(65);
const SOURCE_PARAM: DefId = DefId(66);
const ROW_PARAM: DefId = DefId(67);

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn redde(id: u32, value: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Return(Some(value)),
        span: span(),
    }
}

fn param(def_id: DefId, name: &str, ty: TypeId, interner: &mut Interner) -> HirParam {
    HirParam {
        def_id,
        name: interner.intern(name),
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }
}

fn function(
    interner: &mut Interner,
    def_id: DefId,
    name: &str,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    err_ty: Option<TypeId>,
    annotations: Vec<HirAnnotation>,
    body: Vec<HirStatement>,
) -> HirItem {
    HirItem {
        annotations,
        id: HirId(1),
        def_id,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: interner.intern(name),
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty,
            body: Some(HirBlock::simple(body, None, span())),
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })),
        span: span(),
    }
}

fn module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn conversion_marker(interner: &mut Interner) -> Vec<HirAnnotation> {
    vec![HirAnnotation::with_fields(
        interner.intern("conversio"),
        Vec::new(),
        span(),
    )]
}

fn issue_of(err: &CodegenError) -> &str {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map_or("", |arg| arg.value.as_str())
}

/// A conversion on a call emitted as a bare value has no propagation boundary:
/// it is refused by name rather than dropped.
#[test]
fn declared_error_conversion_outside_a_propagating_position_is_named() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let call = expr(
        10,
        HirExpressionKind::Call(
            Box::new(expr(11, HirExpressionKind::Path(CALLEE), text)),
            Vec::new(),
            Vec::new(),
            Some(ROW),
        ),
        text,
    );
    let hir = module(vec![
        function(
            &mut interner,
            CALLEE,
            "inner",
            Vec::new(),
            text,
            None,
            Vec::new(),
            vec![],
        ),
        function(
            &mut interner,
            CALLER,
            "outer",
            Vec::new(),
            text,
            None,
            Vec::new(),
            vec![redde(12, call)],
        ),
    ]);
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let err = codegen
        .generate(&hir, &types, &interner)
        .expect_err("a bare converted call");
    assert_eq!(issue_of(&err), "go_error_conversion_unsupported_not_yet");
}

/// The materialization of `sermo ↦ string` in a failable function whose channel
/// has a registered `value ↦ E` row returns the leaf fault as an error value
/// built through that row, instead of trapping.
fn leaf_fault_emit(with_row: bool) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let value = types.primitive(Primitive::Value);
    let sermo = types.intern(Type::Struct(SERMO));
    let fault = types.intern(Type::Enum(FAULT));
    let source = expr(11, HirExpressionKind::Path(SOURCE_PARAM), sermo);
    let read = expr(
        10,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(text),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        text,
    );
    let markers = conversion_marker(&mut interner);
    let row_param = param(ROW_PARAM, "raw", value, &mut interner);
    let source_param = param(SOURCE_PARAM, "conversation", sermo, &mut interner);
    let mut items = Vec::new();
    if with_row {
        items.push(function(
            &mut interner,
            ROW,
            "from_record",
            vec![row_param],
            fault,
            None,
            markers,
            vec![],
        ));
    }
    items.push(function(
        &mut interner,
        CALLER,
        "read",
        vec![source_param],
        text,
        Some(if with_row { fault } else { text }),
        Vec::new(),
        vec![redde(12, read)],
    ));
    let hir = module(items);
    let sermo_name = interner.intern("sermo");
    let fault_name = interner.intern("Fault");
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.register_external_def(SERMO, sermo_name);
    codegen.register_external_def(FAULT, fault_name);
    let mut facts = FailableFacts::default();
    facts.failable.insert(CALLER);
    facts
        .err_tys
        .insert(CALLER, if with_row { fault } else { text });
    codegen.set_failable_facts(&facts);
    codegen
        .generate(&hir, &types, &interner)
        .expect("Go emission")
        .code
}

#[test]
fn leaf_fault_reaches_the_channel_through_the_registered_row() {
    let code = leaf_fault_emit(true);
    assert!(
        code.contains("rt.SermoReadTextResult(&p_conversation)"),
        "non-trapping read:\n{code}"
    );
    assert!(
        code.contains("any(from_record(rt.SermoFaultRecord(err))).(error)"),
        "the record must pass through the row:\n{code}"
    );
    assert!(
        code.contains("if r0 != nil {"),
        "the fault must propagate:\n{code}"
    );
    assert!(
        !code.contains("rt.SermoReadText(&"),
        "no trapping read:\n{code}"
    );
}

#[test]
fn leaf_fault_keeps_the_trap_when_the_channel_takes_no_record() {
    let code = leaf_fault_emit(false);
    assert!(
        code.contains("rt.SermoReadText(&p_conversation)"),
        "trapping read stays:\n{code}"
    );
    assert!(
        !code.contains("SermoReadTextResult"),
        "no result reader:\n{code}"
    );
}
