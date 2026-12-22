//! `meus`/`tuus` directional-view method dispatch.
//!
//! Catalog-backed view methods dispatch on their intrinsic identity
//! (`Finish`, `Get`, `Iterator`, `Drain`), while `flush` and `sink` remain
//! view-only spellings. These tests pin the emission and the refusals that
//! each arm owns.

use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirItem, HirItemKind, HirModule, HirStruct};
use radix_lexer::{Interner, Span};
use radix_types::AppliedArg;

const TUUS_DEF: DefId = DefId(9001);
const MEUS_DEF: DefId = DefId(9002);

fn view_program(interner: &mut Interner, name: &str, def_id: DefId) -> HirModule {
    HirModule {
        items: vec![HirItem {
            id: HirId(def_id.0),
            def_id,
            annotations: Vec::new(),
            kind: HirItemKind::Struct(HirStruct {
                name: interner.intern(name),
                type_params: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn argument() -> HirExpression {
    HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: None,
        span: Span::new(0, 1),
    }
}

/// Emit `view.method(..)` for a `view<int>` receiver and return the dispatch
/// verdict with the accumulated Rust text.
fn emit_view_call(
    view: &str,
    def_id: DefId,
    method: &str,
    args: Vec<HirExpression>,
) -> (Result<bool, CodegenError>, String) {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = view_program(&mut interner, view, def_id);
    let payload = types.primitive(Primitive::Int);
    let base = types.intern(Type::Struct(def_id));
    let receiver_ty = types.intern(Type::Applied(base, vec![AppliedArg::Type(payload)]));
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
        ty: Some(receiver_ty),
        span: Span::new(0, 1),
    };
    let method = interner.intern(method);
    let args: Vec<HirCallArg> = args
        .into_iter()
        .map(|expr| HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr,
            span: Span::new(0, 1),
        })
        .collect();
    let codegen = RustCodegen::new(&hir, &interner);
    let mut writer = CodeWriter::new();
    let result = {
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        try_generate_directional_view_method_call(&mut emitter, &receiver, method, &[], &args)
    };
    (result, writer.finish())
}

#[test]
fn receive_view_fetch_dispatches_through_get_identity() {
    let (result, code) = emit_view_call("tuus", TUUS_DEF, "accipe", Vec::new());
    assert!(
        matches!(result, Ok(true)),
        "accipe must dispatch: {result:?}"
    );
    assert!(
        code.contains("faber::frame::tuus_accipe("),
        "accipe must lower to the receive-fetch runtime call: {code}"
    );
    assert!(
        code.contains("Some(runtime_frame) => Some("),
        "accipe must wrap the runtime frame in an optional scrinium: {code}"
    );
}

#[test]
fn receive_view_fetch_rejects_arguments() {
    let (result, code) = emit_view_call("tuus", TUUS_DEF, "accipe", vec![argument()]);
    assert!(result.is_err(), "accipe takes no arguments: {result:?}");
    assert!(
        code.is_empty(),
        "the arity refusal must precede emission: {code}"
    );
}

#[test]
fn receive_view_cursor_refuses_outside_a_local_initializer() {
    let (result, code) = emit_view_call("tuus", TUUS_DEF, "cursor", Vec::new());
    let CodegenError { message, .. } = result.expect_err("cursor is a local-initializer-only form");
    assert_eq!(
        message,
        "tuus.cursor() is only supported as a direct local initializer"
    );
    assert!(
        code.is_empty(),
        "the context refusal must precede emission: {code}"
    );
}

#[test]
fn receive_view_cursor_rejects_arguments_before_the_context_refusal() {
    let (result, code) = emit_view_call("tuus", TUUS_DEF, "cursor", vec![argument()]);
    let CodegenError { message, .. } = result.expect_err("cursor takes no arguments");
    assert_eq!(message, "tuus.cursor accepts no arguments");
    assert!(
        code.is_empty(),
        "the arity refusal must precede emission: {code}"
    );
}

#[test]
fn receive_view_drain_and_finish_dispatch_through_their_identities() {
    let (drain, drain_code) = emit_view_call("tuus", TUUS_DEF, "exhauri", Vec::new());
    assert!(
        matches!(drain, Ok(true)),
        "exhauri must dispatch: {drain:?}"
    );
    assert!(
        drain_code.contains("faber::frame::tuus_as_sermo("),
        "exhauri must lower through the conversation materializer: {drain_code}"
    );

    let (finish, finish_code) = emit_view_call("tuus", TUUS_DEF, "fini", Vec::new());
    assert!(matches!(finish, Ok(true)), "fini must dispatch: {finish:?}");
    assert!(
        finish_code.contains("faber::frame::tuus_fini("),
        "fini must lower through the receive-view completion call: {finish_code}"
    );
}

#[test]
fn view_kind_and_unknown_names_still_fall_through() {
    let (wrong_view, _) = emit_view_call("meus", MEUS_DEF, "accipe", Vec::new());
    assert!(
        matches!(wrong_view, Ok(false)),
        "accipe belongs to the receive view only: {wrong_view:?}"
    );

    let (unknown, _) = emit_view_call("tuus", TUUS_DEF, "ignota", Vec::new());
    assert!(
        matches!(unknown, Ok(false)),
        "an unknown method must fall back to ordinary emission: {unknown:?}"
    );
}
