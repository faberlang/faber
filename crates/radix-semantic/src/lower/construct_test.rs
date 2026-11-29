use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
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

fn issues(source: &str) -> Vec<String> {
    let result = analyze_source_with_config(source, config());
    result
        .diagnostics
        .iter()
        .filter_map(|diag| {
            diag.args
                .iter()
                .find(|arg| arg.name == "issue")
                .map(|arg| arg.value.clone())
        })
        .collect()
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
        "fn main() {\n    mut int n ← 3\n    let tf32[_, _] b ← tf32[2, size n] {}\n}\n",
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
    let found = issues("fn main() {\n    let tf32[3, 2] a ← tf32[2, 3] {}\n}\n");
    assert!(
        found
            .iter()
            .any(|issue| issue == "initializer_annotation_mismatch"),
        "expected initializer mismatch, got: {found:?}"
    );
}

#[test]
fn construct_negative_spelled_lift_rejects() {
    let found = issues("fn main() {\n    let tf32[2, size -1] b ← tf32[2, size -1] {}\n}\n");
    assert!(
        found.iter().any(|issue| issue == "size_lift_negative"),
        "expected size_lift_negative, got: {found:?}"
    );
}

#[test]
fn lockstep_reduction_lowers_extra_binder_for_its_body() {
    let source = "functio t(tensor<numerus, [4]> a, tensor<numerus, [4]> b) → numerus { redde reducta via summa ex a cum b sit x cum y { redde x * y } }";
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
    let found = issues("fn main() {\n    let tf32[2, 3] a ← tf32[2, _] {}\n}\n");
    assert!(
        found
            .iter()
            .any(|issue| issue == "constructor_extent_requires_term"),
        "expected constructor_extent_requires_term, got: {found:?}"
    );
}

#[test]
fn construct_non_extent_type_is_refused_by_name() {
    // The parser claim never fires for scalar type keywords (no `[`), so
    // `int x ← int` keeps its existing named refusal (`name_not_value`); a
    // bare width marker without a shape is not a constructor.
    let found = issues("fn main() {\n    let int x ← int\n}\n");
    assert!(
        found.iter().any(|issue| issue == "name_not_value"),
        "expected name_not_value for scalar type in value position, got: {found:?}"
    );
}

#[test]
fn lockstep_reduction_sources_resolve_before_shadowing_binders() {
    let source =
        "functio t(tensor<numerus, [4]> a, tensor<numerus, [4]> b) → tensor<numerus, [4]> {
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
    let radix_hir::HirStatementKind::Redde(Some(after)) =
        &function.body.as_ref().unwrap().statements[1].kind
    else {
        panic!("return after reduction")
    };
    assert!(matches!(after.kind, HirExpressionKind::Path(id) if id == function.params[0].def_id));
}
