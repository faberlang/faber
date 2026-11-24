//! The C target refuses both await IR forms and an awaited local by name.
//!
//! `HirExpressionKind::Await` (discard) and `ReturnAwait` (value) must be named
//! at the emitter rather than emitted or dropped, and a local whose awaited
//! value has a store site (`await_store`) is refused by its own name.

use crate::CCodegen;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirModule, HirStatement, HirStatementKind, HirStoreKind, HirStoreSite,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

fn span() -> Span {
    Span::default()
}

fn issue_of(error: &CodegenError) -> String {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .expect("refusal carries an issue")
}

fn generate(
    mut statement: impl FnMut(&TypeTable, &mut Interner) -> HirStatement,
) -> Result<(), CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let statement = statement(&types, &mut interner);
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    CCodegen::new(&hir, &interner)
        .generate(&hir, &types, &interner)
        .map(|_| ())
}

fn inner(numerus: radix_types::TypeId) -> Box<HirExpression> {
    Box::new(HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(9)),
        ty: Some(numerus),
        span: span(),
    })
}

fn expr(kind: HirExpressionKind, numerus: radix_types::TypeId) -> HirStatement {
    HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(3),
            kind,
            ty: Some(numerus),
            span: span(),
        }),
        span: span(),
    }
}

#[test]
fn await_discard_expression_is_named() {
    let error = generate(|types, _| {
        let numerus = types.primitive(Primitive::Numerus);
        expr(HirExpressionKind::Await(inner(numerus)), numerus)
    })
    .expect_err("an await-discard expression has no C lowering");
    assert_eq!(issue_of(&error), "c_target_unsupported_not_yet");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "await"),
        "{:?}",
        error.args
    );
}

#[test]
fn return_await_expression_is_named() {
    let error = generate(|types, _| {
        let numerus = types.primitive(Primitive::Numerus);
        expr(HirExpressionKind::ReturnAwait(inner(numerus)), numerus)
    })
    .expect_err("a return-await expression has no C lowering");
    assert_eq!(issue_of(&error), "c_target_unsupported_not_yet");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "await"),
        "{:?}",
        error.args
    );
}

#[test]
fn awaited_local_with_a_store_site_is_named() {
    let error = generate(|types, interner| {
        let numerus = types.primitive(Primitive::Numerus);
        let name = interner.intern("immotum");
        HirStatement {
            id: HirId(4),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(4),
                name,
                ty: Some(numerus),
                init: Some(*inner(numerus)),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: Some(HirStoreSite {
                    kind: HirStoreKind::AwaitBinding,
                    slot: Some(name),
                    inferred_from: None,
                    inferred_text: None,
                }),
                size: HirLocalSize::None,
            }),
            span: span(),
        }
    })
    .expect_err("an awaited store site has no C lowering");
    assert_eq!(issue_of(&error), "c_target_unsupported_not_yet");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "await or runtime-provided binding"),
        "{:?}",
        error.args
    );
}
