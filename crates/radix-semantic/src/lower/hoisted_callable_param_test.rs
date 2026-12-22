use crate::{SemanticParamMode, Type};
use radix_hir::{HirExpression, HirExpressionKind, HirParamMode, visit::HirVisitor};

#[test]
fn callable_parameter_modes_follow_hoisted_union_markers() {
    let source = r#"
fn test((mut list<signed> ∪ none, ref list<signed> ∪ none, list<signed> ∪ none, mut list<signed>) → void callback) → void {
    let _ closure ← fn (mut list<signed> ∪ none a, ref list<signed> ∪ none b, list<signed> ∪ none c, mut list<signed> d) → void {}
}
"#;
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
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
    let Type::Func(sig) = types.get(function.params[0].ty) else {
        panic!("function type")
    };
    assert_eq!(
        sig.params.iter().map(|p| p.mode).collect::<Vec<_>>(),
        vec![
            SemanticParamMode::MutRef,
            SemanticParamMode::Ref,
            SemanticParamMode::Owned,
            SemanticParamMode::MutRef
        ]
    );
    #[derive(Default)]
    struct Closures(Vec<Vec<HirParamMode>>);
    impl HirVisitor for Closures {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Closure(params, _, _, _) = &expr.kind {
                self.0.push(params.iter().map(|p| p.mode).collect());
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut closures = Closures::default();
    closures.visit_block(function.body.as_ref().unwrap());
    assert_eq!(
        closures.0,
        vec![vec![
            HirParamMode::Mut,
            HirParamMode::Ref,
            HirParamMode::Owned,
            HirParamMode::Mut
        ]]
    );
}

#[test]
fn callable_hoisted_probe_typechecks() {
    let case = include_str!(
        "../../../../corpus/behavior/optional/callable-hoisted-parameter-modes/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}
