//! Source-emitter boundary for folded counts and live mapping values.
use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, SpaceRef, Type, TypeTable};

#[test]
fn function_space_folded_count_emits_and_live_lookup_refuses() {
    let mut types = TypeTable::new();
    let mapping = DefId(42);
    types.register_space_mapping(
        mapping,
        radix_types::space::SpaceMappingSpec {
            type_param_names: vec![],
            domain: SpaceRef::Named(DefId(40)),
            codomain: SpaceRef::Named(DefId(41)),
            alias: None,
        },
    );
    let int = types.primitive(Primitive::Int);
    let space = types.intern(Type::Space(mapping));
    let point = types.intern(Type::Point(SpaceRef::Named(mapping)));
    let span = Span::new(0, 1);
    let folded = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
        ty: Some(int),
        span,
    };
    let mut hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Expr(folded.clone()),
                span,
            }],
            None,
            span,
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("folded count emits")
        .code;
    assert!(output.contains("fn main() {\n    4;\n}"), "{output}");
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(mapping),
        ty: Some(space),
        span,
    };
    hir.entry.as_mut().unwrap().statements[0].kind = HirStatementKind::Expr(HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Index(Box::new(source), Box::new(folded)),
        ty: Some(point),
        span,
    });
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let error = codegen
        .generate(&hir, &types, &interner)
        .expect_err("live mapping lookup must decline");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "function_space_target_unsupported_not_yet")
    );
}
