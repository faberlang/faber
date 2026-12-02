use super::*;
use crate::state::{DefWitnessFlags, ExprWitnessFlags};
use crate::surface::TypeBindingKind;
use handroll::FxHashMap;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirBlock, HirExpression, HirId, HirLiteral, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span, TokenKind};
use radix_types::{TypeId, TypeTable};

struct ProofSurface;

impl KeywordSurface for ProofSurface {
    fn keyword(&self, _kind: TokenKind) -> &'static str {
        "kw"
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "ty"
    }
}

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn legacy_cede_module() -> HirModule {
    let span = Span { start: 0, end: 4 };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::LegacySuspend(Box::new(HirExpression {
                        id: HirId(3),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                        ty: None,
                        span,
                    })),
                    ty: None,
                    span,
                }),
                span,
            }],
            None,
            span,
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn generate_lifecycle_retains_config_and_replaces_presentation_atomically() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut imported_types = FxHashMap::default();
    imported_types.insert(TypeId(7), "base.Vec".to_owned());
    let mut imported_defs = FxHashMap::default();
    imported_defs.insert(DefId(8), "base.Vec".to_owned());
    let mut imported_patterns = FxHashMap::default();
    imported_patterns.insert(DefId(9), "base.Kind.A".to_owned());

    let mut normalizers = std::collections::BTreeSet::new();
    normalizers.insert(radix_diagnostics::MIGRATION_NORMALIZE_KERNEL_HEADS);
    let mut codegen = FaberCodegen::new(&types, &interner)
        .with_imported_spellings(&imported_types, &imported_defs, &imported_patterns)
        .with_normalizers(normalizers);

    let mut pres1 = empty_presentation();
    pres1
        .exprs
        .mark(HirId(42), radix_hir::HirExprMarkKind::GuardIf);
    pres1
        .decls
        .mark(DefId(43), radix_hir::HirDefMarkKind::KernelHead);

    codegen
        .generate(&empty_module(), &pres1, &ProofSurface)
        .expect("empty module should generate cleanly");

    // Installed presentation witnesses are live; config persists; imported pattern keys mark variants.
    assert!(
        codegen
            .presentation
            .expr_surface
            .has_flag(HirId(42), ExprWitnessFlags::GUARD_SI)
    );
    assert!(
        codegen
            .presentation
            .decls
            .has_flag(DefId(43), DefWitnessFlags::KERNEL_HEAD)
    );
    assert!(codegen.module_defs.is_variant(DefId(9)));
    assert_eq!(
        codegen.imported.types.get(&TypeId(7)).map(String::as_str),
        Some("base.Vec")
    );
    assert!(codegen.normalizers.normalizes_kernel_heads());

    // Preflight rejection (legacy Cede) must leave the previous presentation installed.
    let mut pres_rejected = empty_presentation();
    pres_rejected
        .exprs
        .mark(HirId(99), radix_hir::HirExprMarkKind::Glyph);
    assert!(
        codegen
            .generate(&legacy_cede_module(), &pres_rejected, &ProofSurface)
            .is_err()
    );
    assert!(
        codegen
            .presentation
            .expr_surface
            .has_flag(HirId(42), ExprWitnessFlags::GUARD_SI),
        "preflight rejection must preserve prior presentation index"
    );
    assert!(
        !codegen
            .presentation
            .expr_surface
            .has_flag(HirId(99), ExprWitnessFlags::GLYPH)
    );

    // A later valid generate replaces presentation wholesale while retaining caller config.
    let mut pres2 = empty_presentation();
    pres2
        .exprs
        .mark(HirId(100), radix_hir::HirExprMarkKind::Glyph);
    codegen
        .generate(&empty_module(), &pres2, &ProofSurface)
        .expect("second valid generate should succeed");
    assert!(
        !codegen
            .presentation
            .expr_surface
            .has_flag(HirId(42), ExprWitnessFlags::GUARD_SI),
        "stale witnesses from earlier generate must be cleared"
    );
    assert!(
        codegen
            .presentation
            .expr_surface
            .has_flag(HirId(100), ExprWitnessFlags::GLYPH)
    );
    assert_eq!(
        codegen.imported.defs.get(&DefId(8)).map(String::as_str),
        Some("base.Vec")
    );
    assert!(codegen.normalizers.normalizes_kernel_heads());
}

#[test]
fn deferred_error_latch_keeps_first_error_and_clears_on_next_generate() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut codegen = FaberCodegen::new(&types, &interner);

    let first = codegen.record_type_emission_error(CodegenError {
        message: "first".to_owned(),
        args: vec![DiagnosticArg::new("issue", "first_issue")],
    });
    let second = codegen.record_type_emission_error(CodegenError {
        message: "second".to_owned(),
        args: vec![DiagnosticArg::new("issue", "second_issue")],
    });
    assert_eq!(first, "<error>");
    assert_eq!(second, "<error>");
    assert_eq!(
        codegen.render_state.borrow().peek_error().and_then(|err| {
            err.args
                .iter()
                .find(|arg| arg.name == "issue")
                .map(|arg| arg.value.as_str())
        }),
        Some("first_issue")
    );

    // Installing presentation inside `generate` clears any stale latched error.
    codegen
        .generate(&empty_module(), &empty_presentation(), &ProofSurface)
        .expect("fresh generate must clear any previously latched error");
    assert!(codegen.render_state.borrow().peek_error().is_none());
}
