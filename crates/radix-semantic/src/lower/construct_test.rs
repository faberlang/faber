#![cfg(feature = "private-tests")]
use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirExpression, HirExpressionKind, HirReductionLockstep, visit::HirVisitor};
use radix_target::Target;

fn config() -> PassConfig {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    config
}

fn diagnostic_ids(source: &str) -> Vec<DiagnosticId> {
    let result = analyze_source_with_config(source, config());
    result
        .diagnostics
        .iter()
        .filter_map(|diag| diag.diagnostic_id)
        .collect()
}

#[test]
fn array_hole_next_to_value_keeps_its_shape_refusal() {
    let case = include_str!(
        "../../../../corpus/behavior/tensor-index/expression-shape-hole-is-rejected-outside-shape-argument-slots-1/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(DiagnosticId::TensorShapeHoleRequiresShapeArgument)),
        "expected E1286, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn construct_named_form_checks_and_synthesizes_create() {
    let result = analyze_source_with_config(
        "fn main() {\n    let size N ← 2\n    let tf32[2, N] a ← tf32[2, N] {}\n}\n",
        config(),
    );
    assert!(
        result.is_ok(),
        "expected green, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn construct_inline_spelled_lift_checks() {
    let result = analyze_source_with_config(
        "fn main() {\n    mut signed n ← 3\n    let tf32[_, _] b ← tf32[2, size n] {}\n}\n",
        config(),
    );
    assert!(
        result.is_ok(),
        "expected green, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn construct_literal_mismatch_stays_red() {
    let found = diagnostic_ids("fn main() {\n    let tf32[3, 2] a ← tf32[2, 3] {}\n}\n");
    assert!(
        found.contains(&DiagnosticId::InitializerAnnotationMismatch),
        "expected initializer mismatch, got: {found:?}"
    );
}

#[test]
fn construct_negative_spelled_lift_rejects() {
    let found =
        diagnostic_ids("fn main() {\n    let tf32[2, size -1] b ← tf32[2, size -1] {}\n}\n");
    assert!(
        found.iter().any(|id| matches!(
            id,
            DiagnosticId::SizeLiftNegative | DiagnosticId::LowerSizeLiftNegative
        )),
        "expected size lift negative diagnostic, got: {found:?}"
    );
}

#[test]
fn lockstep_reduction_lowers_extra_binder_for_its_body() {
    let source = "functio t(tensor<signatus, [4]> a, tensor<signatus, [4]> b) → signatus { redde reducta via summa ex a cum b sit x cum y { redde x * y } }";
    let pack = crate::locale::latin_locale_pack();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "parse errors: {:?}", parsed.errors);
    let program = parsed.program.take().expect("parsed program");
    let mut resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    crate::passes::collect::collect(&program, &mut resolver, &mut types).expect("collect");
    crate::passes::resolve::resolve(&program, &mut resolver, &parsed.interner, &mut types)
        .expect("resolve");
    let (lowered, errors) = crate::lower::lower(crate::lower::LowerRequest {
        program: &program,
        resolver: &mut resolver,
        types: &mut types,
        interner: &mut parsed.interner,
        cli_program: None,
        locale_pack: Some(&pack),
        annotation_contracts: None,
    });
    assert!(errors.is_empty(), "lowering errors: {errors:?}");
    let radix_hir::HirItemKind::Function(function) = &lowered.hir.items[0].kind else {
        panic!("source function must lower to a function item");
    };
    let body = function.body.as_ref().expect("function body");

    #[derive(Default)]
    struct Reductions(Vec<(Vec<HirReductionLockstep>, radix_hir::HirBlock)>);
    impl HirVisitor for Reductions {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction {
                lockstep,
                body: Some(body),
                ..
            } = &expr.kind
            {
                self.0.push((lockstep.clone(), body.clone()));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut reductions = Reductions::default();
    reductions.visit_block(body);
    assert_eq!(reductions.0.len(), 1);
    let (lockstep, reduction_body) = &reductions.0[0];
    assert_eq!(lockstep.len(), 1);
    let (binder, name) = lockstep[0].binding;
    assert_eq!(parsed.interner.resolve(name), "y");

    #[derive(Default)]
    struct Paths(Vec<radix_types::DefId>);
    impl HirVisitor for Paths {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind {
                self.0.push(*def_id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut paths = Paths::default();
    paths.visit_block(reduction_body);
    assert!(
        paths.0.contains(&binder),
        "`y` must resolve to its lockstep binder"
    );
}

#[test]
fn construct_extent_hole_is_refused() {
    let found = diagnostic_ids("fn main() {\n    let tf32[2, 3] a ← tf32[2, _] {}\n}\n");
    assert!(
        found.contains(&DiagnosticId::ConstructorExtentRequiresTerm),
        "expected ConstructorExtentRequiresTerm, got: {found:?}"
    );
}

#[test]
fn construct_non_extent_type_is_refused_by_name() {
    // The parser claim never fires for scalar type keywords (no `[`), so
    // `int x ← int` keeps its existing named refusal (`NameNotValue`); a
    // bare width marker without a shape is not a constructor.
    let found = diagnostic_ids("fn main() {\n    let signed x ← signed\n}\n");
    assert!(
        found.contains(&DiagnosticId::NameNotValue),
        "expected NameNotValue for scalar type in value position, got: {found:?}"
    );
}

#[test]
fn lockstep_reduction_sources_resolve_before_shadowing_binders() {
    let source =
        "functio t(tensor<signatus, [4]> a, tensor<signatus, [4]> b) → tensor<signatus, [4]> {
    sit _ v ← reducta via summa ex a cum b sit a cum b { redde a * b }
    redde a
}";
    let pack = crate::locale::latin_locale_pack();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "parse errors: {:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    crate::passes::collect::collect(&program, &mut resolver, &mut types).unwrap();
    crate::passes::resolve::resolve(&program, &mut resolver, &parsed.interner, &mut types).unwrap();
    let (lowered, errors) = crate::lower::lower(crate::lower::LowerRequest {
        program: &program,
        resolver: &mut resolver,
        types: &mut types,
        interner: &mut parsed.interner,
        cli_program: None,
        locale_pack: Some(&pack),
        annotation_contracts: None,
    });
    assert!(errors.is_empty(), "lowering errors: {errors:?}");
    let radix_hir::HirItemKind::Function(function) = &lowered.hir.items[0].kind else {
        panic!("function")
    };
    #[derive(Default)]
    struct Reductions(Vec<HirExpression>);
    impl HirVisitor for Reductions {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Reduction { .. }) {
                self.0.push(expr.clone());
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut reductions = Reductions::default();
    reductions.visit_block(function.body.as_ref().unwrap());
    assert_eq!(reductions.0.len(), 1);
    let HirExpressionKind::Reduction {
        source,
        lockstep,
        binding: Some(binding),
        body: Some(body),
        ..
    } = &reductions.0[0].kind
    else {
        panic!("reduction")
    };
    assert_eq!(lockstep.len(), 1);
    assert!(matches!(source.kind, HirExpressionKind::Path(id) if id == function.params[0].def_id));
    assert!(
        matches!(lockstep[0].source.kind, HirExpressionKind::Path(id) if id == function.params[1].def_id)
    );
    assert_ne!(binding.0, function.params[0].def_id);
    assert_ne!(lockstep[0].binding.0, function.params[1].def_id);
    #[derive(Default)]
    struct Paths(Vec<radix_types::DefId>);
    impl HirVisitor for Paths {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(id) = expr.kind {
                self.0.push(id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut paths = Paths::default();
    paths.visit_block(body);
    assert!(paths.0.contains(&binding.0));
    assert!(paths.0.contains(&lockstep[0].binding.0));
    let radix_hir::HirStatementKind::Return(Some(after)) =
        &function.body.as_ref().unwrap().statements[1].kind
    else {
        panic!("return after reduction")
    };
    assert!(matches!(after.kind, HirExpressionKind::Path(id) if id == function.params[0].def_id));
}

#[test]
fn fac_discipline_survives_scope_lowering() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    for source in ["do { pass }", "do device { pass }"] {
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.as_mut().unwrap();
        let radix_syntax::StmtKind::Do(stmt) = &mut program.statements[0].kind else {
            panic!("expected fac")
        };
        stmt.discipline = radix_syntax::DoDiscipline {
            pure: true,
            readonly: true,
            r#static: true,
        };
        let mut resolver = crate::Resolver::new();
        let mut types = crate::TypeTable::new();
        let mut lowerer = super::Lowerer::new_with_contracts(
            &mut resolver,
            &mut types,
            &mut parsed.interner,
            None,
            Some(&pack),
            None,
        );
        let expr = lowerer.lower_fac_expr(stmt);
        let block = match expr.kind {
            HirExpressionKind::Block(block) => block,
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(block.discipline, stmt.discipline, "{source}");
    }
}

#[test]
fn atomic_record_construction_is_diagnosed_at_constructor() {
    let case = include_str!("../../../../corpus/behavior/atomic-record-construction/main.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    let result = analyze_source_with_config(source, config());
    assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
    let diagnostic = &result.diagnostics[0];
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::AtomicConstructionUnsupported)
    );
    assert_eq!(
        &source[diagnostic.span.start as usize..diagnostic.span.end as usize],
        "atomic<i32>"
    );
    for constructor in [
        "atomic<i32> {}",
        "atomic<u32> { value = 1 }",
        "atomic<i32> { \"value\": 1 }",
        "atomic {}",
    ] {
        let source = format!("fn main() {{\n    let _ cell ← {constructor}\n}}\n");
        let result = analyze_source_with_config(&source, config());
        assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
        let diagnostic = &result.diagnostics[0];
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(DiagnosticId::AtomicConstructionUnsupported)
        );
        assert_eq!(
            &source[diagnostic.span.start as usize..diagnostic.span.end as usize],
            constructor.split(" {").next().unwrap()
        );
    }
}

#[test]
fn atomic_parameter_and_record_construction_remain_valid() {
    for source in [
        "fn atomic_ops(mut atomic<i32> cell) → i32 { return cell.load() }",
        "class Point { mut i32 x }\nfn main() { let Point p ← Point { x = 1 } }",
        "class Box<T> { mut T value }\ntype Wrapped<T> = Box<T>\nfn main() { let _ x ← Wrapped<i32> { value = 1 } }",
    ] {
        let result = analyze_source_with_config(source, config());
        assert!(result.is_ok(), "{:?}", result.diagnostics);
    }
}

#[test]
fn atomic_alias_record_construction_is_diagnosed() {
    let source = "type Cell = atomic<i32>\nfn main() { let _ x ← Cell {} }";
    let result = analyze_source_with_config(source, config());
    assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
    let diagnostic = &result.diagnostics[0];
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::AtomicConstructionUnsupported)
    );
    assert_eq!(
        &source[diagnostic.span.start as usize..diagnostic.span.end as usize],
        "Cell"
    );
}

#[test]
fn atomic_kernel_parameter_keeps_existing_legality_diagnostic() {
    let case = include_str!(
        "../../../../corpus/behavior/kernel-legality/user-visible-atomics-in-a-kernel-are-rejected/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    // This fixture imports console, so test its kernel declaration alone.
    let start = source.find("@ public").unwrap();
    let end = source.find("\n\nmain").unwrap();
    let result = analyze_source_with_config(&source[start..end], config());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelWorkgroup)),
        "{:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|d| matches!(
            d.diagnostic_id,
            Some(
                DiagnosticId::AtomicConstructionUnsupported
                    | DiagnosticId::MissingResolvedTypeAlias
            )
        )),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn localized_atomic_record_constructor_is_diagnosed() {
    let mut config = config();
    config.locale_pack =
        Some(LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("fr")).unwrap());
    let source = "fonction test() { soit _ cell ← atomique<i32> {} }";
    let result = analyze_source_with_config(source, config);
    assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        result.diagnostics[0].diagnostic_id,
        Some(DiagnosticId::AtomicConstructionUnsupported)
    );
    let span = result.diagnostics[0].span;
    assert_eq!(
        &source[span.start as usize..span.end as usize],
        "atomique<i32>"
    );
}
