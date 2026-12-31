//! Semantic tests for `liber` (`free`) capture-freedom and `purus` (`pure`)
//! effect-freedom, subtyping, and diagnostic issues.

use crate::SemanticError;
use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;

fn assert_ok_la(source: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

fn assert_diagnostic_la(source: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .any(|d| has_diagnostic(d, expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        result.diagnostics
    );
}

fn assert_only_diagnostic_la(source: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "expected diagnostic {expected:?}");
    assert!(
        errors.iter().all(|d| has_diagnostic(d, expected)),
        "unexpected errors: {errors:?}"
    );
}

fn has_diagnostic(diag: &SemanticError, expected: DiagnosticId) -> bool {
    diag.diagnostic_id == Some(expected)
}

#[test]
fn pure_allows_local_mut_explicit_mut_param_traps_and_error_channel() {
    assert_ok_la(
        r"
functio auxilium(signatus x) purus → signatus {
    redde x + 1
}

functio accumula(varia signatus acc, lista<signatus> xs) purus → signatus ⇥ textus {
    varia signatus summa ← 0
    summa ← summa + auxilium(xs[0])
    acc ← acc + summa
    redde acc
}

incipit {
    varia signatus a ← 1
    sit signatus ? ← accumula(varia a, [10])
}
",
    );
}

#[test]
fn pure_rejects_host_io_and_ambient_effects() {
    assert_diagnostic_la(
        r#"
functio clamosa(signatus x) purus → signatus {
    scribe x
    redde x
}
"#,
        DiagnosticId::PureHostEffectForbidden,
    );
}

#[test]
fn pure_rejects_async_and_generator_posture() {
    assert_diagnostic_la(
        r#"
functio asynchrona_pura() purus fiet → signatus {
    redde 1
}
"#,
        DiagnosticId::PureAsyncForbidden,
    );

    assert_diagnostic_la(
        r#"
functio fluens_pura() purus fiunt → signatus {
    cede 1
}
"#,
        DiagnosticId::PureAsyncForbidden,
    );
}

#[test]
fn pure_rejects_calling_impure_function_or_closure() {
    assert_diagnostic_la(
        r#"
functio impura(signatus x) → signatus {
    scribe x
    redde x
}

functio vocatrix(signatus x) purus → signatus {
    redde impura(x)
}
"#,
        DiagnosticId::PureImpureCallForbidden,
    );

    assert_diagnostic_la(
        r#"
functio voca_clausuram(signatus x, (signatus) → signatus f) purus → signatus {
    redde f(x)
}
"#,
        DiagnosticId::PureImpureCallForbidden,
    );
}

#[test]
fn default_closure_accepts_params_and_module_fns_and_rejects_captures() {
    assert_ok_la(
        r"
functio adde_unum(signatus x) purus → signatus {
    redde x + 1
}

incipit {
    sit (signatus) purus → signatus f ← functio (signatus x) purus → signatus ∴ adde_unum(x)
    sit signatus ? ← f(5)
}
",
    );

    // Unmarked closure capturing an outer local is rejected by default.
    assert_only_diagnostic_la(
        r"
incipit {
    sit signatus externus ← 10
    sit (signatus) → signatus f ← functio (signatus x) → signatus ∴ x + externus
    sit signatus ? ← f(5)
}
",
        DiagnosticId::ClosureCaptureForbidden,
    );

    // Opting in with `captura` permits capturing outer bindings.
    assert_ok_la(
        r"
incipit {
    sit signatus externus ← 10
    sit (signatus) captura → signatus f ← functio (signatus x) captura → signatus ∴ x + externus
    sit signatus ? ← f(5)
}
",
    );
}

#[test]
fn subtyping_allows_capture_free_pure_to_capturing_and_rejects_reverse() {
    assert_ok_la(
        r"
functio adde_unum(signatus x) purus → signatus {
    redde x + 1
}

incipit {
    sit (signatus) purus → signatus fp ← functio (signatus x) purus → signatus ∴ x + 1
    sit (signatus) captura → signatus cap ← fp
    sit (signatus) → signatus nuda ← fp
    sit (signatus) captura purus → signatus cp ← fp
    sit (signatus) captura → signatus ex_fn ← adde_unum
    sit signatus ? ← cap(1) + nuda(1) + cp(1) + ex_fn(1)
}
",
    );

    let result_pure = analyze_source_la(
        r"
incipit {
    sit (signatus) → signatus nuda ← functio (signatus x) → signatus ∴ x + 1
    sit (signatus) purus → signatus p ← nuda
    sit signatus ? ← p(1)
}
",
    );
    assert!(
        result_pure.diagnostics.iter().any(|d| d.is_error()),
        "assigning impure function type to pure function type must fail"
    );

    let result_capture = analyze_source_la(
        r"
incipit {
    sit (signatus) captura → signatus cap ← functio (signatus x) captura → signatus ∴ x + 1
    sit (signatus) → signatus f ← cap
    sit signatus ? ← f(1)
}
",
    );
    assert!(
        result_capture.diagnostics.iter().any(|d| d.is_error()),
        "assigning capturing function type to capture-free function type must fail"
    );
}

#[test]
fn type_alias_preserves_capture_and_pure_qualifiers() {
    assert_ok_la(
        r"
typus PurusOp = (signatus) purus → signatus
typus CapturaOp = (signatus) captura purus → signatus

functio applica_purum(PurusOp f, signatus x) purus → signatus {
    redde f(x)
}

functio applica_capturam(CapturaOp f, signatus x) purus → signatus {
    redde f(x)
}

incipit {
    sit signatus k ← 3
    sit PurusOp f ← functio (signatus x) purus → signatus ∴ x + 1
    sit CapturaOp g ← functio (signatus x) captura purus → signatus ∴ x + k
    sit signatus ? ← applica_purum(f, 2) + applica_capturam(f, 2) + applica_capturam(g, 2)
}
",
    );

    let result_impure_to_alias = analyze_source_la(
        r"
typus PurusOp = (signatus) purus → signatus

incipit {
    sit (signatus) → signatus nuda ← functio (signatus x) → signatus ∴ x + 1
    sit PurusOp p ← nuda
    sit signatus ? ← p(1)
}
",
    );
    assert!(
        result_impure_to_alias
            .diagnostics
            .iter()
            .any(|d| d.is_error()),
        "assigning impure function type to pure type alias must fail"
    );
}

#[test]
fn default_closure_rejects_ego_even_through_nested_closure() {
    assert_only_diagnostic_la(
        r"
genus Capsa {
    sit signatus valor
    functio fac() → () → signatus {
        redde functio () → signatus ∴ ego.valor
    }
}
",
        DiagnosticId::ClosureCaptureForbidden,
    );
    assert_only_diagnostic_la(
        r"
genus Capsa {
    sit signatus valor
    functio fac() → () → () captura → signatus {
        redde functio () → () captura → signatus ∴ functio () captura → signatus ∴ ego.valor
    }
}
",
        DiagnosticId::ClosureCaptureForbidden,
    );
    assert_ok_la(
        r"
genus Capsa {
    sit signatus valor
    functio fac() → () captura → signatus {
        redde functio () captura → signatus ∴ ego.valor
    }
}
",
    );
}

#[test]
fn pure_rejects_impure_callable_field() {
    assert_only_diagnostic_la(
        r"
genus Capsa { sit (signatus) → signatus cb }
functio voca(Capsa c) purus → signatus {
    redde c.cb(1)
}
",
        DiagnosticId::PureImpureCallForbidden,
    );
    assert_ok_la(
        r"
genus Capsa { sit (signatus) purus → signatus cb }
functio voca(Capsa c) purus → signatus {
    redde c.cb(1)
}
",
    );
}

#[test]
fn pure_checks_imported_method_contracts() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
        InterfaceNominalExport, InterfaceStructExport, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use crate::test_support::analyze_source_with_config;
    use crate::{PassConfig, Primitive};
    use std::collections::BTreeMap;

    for is_pure in [false, true] {
        let method = InterfaceMethodExport {
            name: "read".into(),
            callable: InterfaceCallable {
                mutates_receiver: Some(false),
                type_params: vec![],
                tensor_edge_policy_requirements: vec![],
                params: vec![],
                ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                err: None,
                is_async: false,
                is_generator: false,
                eligibility: None,
                device: None,
                is_capturing: false,
                is_pure,
                is_readonly: false,
                is_static: false,
            },
            visibility: radix_syntax::MemberVisibility::Public,
            unavailable: vec![],
        };
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "Widget".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                name: "Widget".into(),
                is_json: false,
                implements: vec![],
                params: vec![],
                fields: vec![],
                methods: vec![method.clone()],
                annotation_contract: None,
            }),
        });
        interface.insert(FileExport {
            name: "Contract".into(),
            kind: FileExportKind::Interface(InterfaceNominalExport {
                name: "Contract".into(),
                params: vec![],
                methods: vec![method],
                variants: vec![],
                shared_fields: vec![],
                radix_contract: None,
            }),
        });
        let mut config = PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config.namespace_exports = BTreeMap::from([(
            "lib".into(),
            BTreeMap::from([
                ("Widget".into(), VisibilityTier::Public),
                ("Contract".into(), VisibilityTier::Public),
            ]),
        )]);
        let mut readonly_config = PassConfig::for_target(radix_target::Target::HirRust);
        readonly_config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        readonly_config.namespace_exports = config.namespace_exports.clone();
        readonly_config.file_interfaces = BTreeMap::from([("lib".into(), interface.clone())]);
        let readonly_result = analyze_source_with_config(
            r#"import from "./lib" lib
fn first(lib.Widget w) readonly → signed { return w.read() }
fn second(lib.Contract w) readonly → signed { return w.read() }
main {}"#,
            readonly_config,
        );
        assert_eq!(
            readonly_result
                .diagnostics
                .iter()
                .filter(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden))
                .count(),
            2,
            "{:?}",
            readonly_result.diagnostics
        );
        config.file_interfaces = BTreeMap::from([("lib".into(), interface)]);
        if is_pure {
            let mut artifact_config = PassConfig::for_target(radix_target::Target::HirRust);
            artifact_config.locale_pack = config.locale_pack.clone();
            artifact_config.namespace_exports = config.namespace_exports.clone();
            artifact_config.file_interfaces = config.file_interfaces.clone();
            let fixture = analyze_source_with_config(
                r#"import from "./lib" lib
fn test(lib.Widget w) → signed {
    let () capture pure → signed f ← fn () capture pure → signed ∴ w.read()
    return f()
}
main {}"#,
                artifact_config,
            );
            assert!(fixture.success(), "{:?}", fixture.diagnostics);
            let mut restored = radix::module::hir::resolver_snapshot::resolver_from_snapshot(
                radix::module::hir::resolver_snapshot::resolver_to_snapshot(&fixture.resolver),
            );
            // Closure qualifiers are a separate nonserialized side table; retain them
            // to isolate the imported method summary in this pass-level test.
            struct RestoreQualifiers<'a> {
                source: &'a crate::Resolver,
                target: &'a mut crate::Resolver,
            }
            impl radix_hir::visit::HirVisitor for RestoreQualifiers<'_> {
                fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                    if matches!(expr.kind, radix_hir::HirExpressionKind::Closure(..)) {
                        self.target.record_clausura_qualifiers(
                            expr.id,
                            self.source.clausura_qualifiers(expr.id),
                        );
                    }
                    radix_hir::visit::walk_expr(self, expr);
                }
            }
            radix_hir::visit::HirVisitor::visit_program(
                &mut RestoreQualifiers {
                    source: &fixture.resolver,
                    target: &mut restored,
                },
                fixture.hir.as_ref().unwrap(),
            );
            let report = super::callable_discipline::infer(
                fixture.hir.as_ref().unwrap(),
                &restored,
                &fixture.types,
                &fixture.interner,
            );
            let diagnostics = super::callable_purity::check(
                fixture.hir.as_ref().unwrap(),
                &restored,
                &fixture.types,
                &fixture.interner,
                &report,
                &handroll::FxHashSet::default(),
            );
            assert!(
                diagnostics
                    .iter()
                    .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
                "{diagnostics:?}"
            );
        }
        let result = analyze_source_with_config(
            r#"import from "./lib" lib
fn first(lib.Widget w) pure → signed { return w.read() }
fn second(lib.Contract w) pure → signed { return w.read() }
fn wrap_widget(lib.Widget w) → signed { return w.read() }
fn wrap_interface(lib.Contract w) → signed { return w.read() }
fn third(lib.Widget w) pure → signed { return wrap_widget(w) }
fn fourth(lib.Contract w) pure → signed { return wrap_interface(w) }
main {}"#,
            config,
        );
        let issues = result
            .diagnostics
            .iter()
            .filter(|d| has_diagnostic(d, DiagnosticId::PureImpureCallForbidden))
            .count();
        assert_eq!(
            issues,
            if is_pure { 0 } else { 4 },
            "{:?}",
            result.diagnostics
        );
        assert!(
            result
                .diagnostics
                .iter()
                .filter(|d| d.is_error())
                .all(|d| has_diagnostic(d, DiagnosticId::PureImpureCallForbidden)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn pure_closure_rejects_mutation_of_outer_captured_binding() {
    // Postfix increment of an outer `mut` binding (`↑` statement form).
    assert_only_diagnostic_la(
        r"
incipit {
    varia signatus n ← 10
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        n ↑
        redde n
    }
    sit signatus ? ← g()
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    // Plain assignment to an outer binding.
    assert_only_diagnostic_la(
        r"
incipit {
    varia signatus n ← 10
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        n ← 11
        redde n
    }
    sit signatus ? ← g()
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    // Indexed store into an outer list.
    assert_only_diagnostic_la(
        r"
incipit {
    varia lista<signatus> xs ← [10]
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        xs[0] ← 11
        redde xs[0]
    }
    sit signatus ? ← g()
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    // Field store through an outer binding.
    assert_only_diagnostic_la(
        r"
genus Capsa { varia signatus valor }
incipit {
    varia Capsa c ← Capsa { valor = 10 }
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        c.valor ← 11
        redde c.valor
    }
    sit signatus ? ← g()
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    // Mutating method call on an outer list.
    assert_only_diagnostic_la(
        r"
incipit {
    varia lista<signatus> xs ← [10]
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        xs.appende(11)
        redde xs[0]
    }
    sit signatus ? ← g()
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    // Mutating call on a locally declared receiver-writing method: even a
    // `purus` method that writes `ego` mutates the captured binding.
    assert_only_diagnostic_la(
        r"
genus Capsulans {
    varia signatus valor
    functio cresce() purus → vacuum {
        ego.valor ↑
    }
}
incipit {
    varia Capsulans c ← Capsulans { valor = 10 }
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        c.cresce()
        redde c.valor
    }
    sit signatus ? ← g()
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    // A nested pure closure is one scope deeper than the enclosing closure's
    // locals: mutating those is still a capture mutation.
    assert_only_diagnostic_la(
        r"
functio externa() purus → signatus {
    varia signatus acc ← 0
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        acc ↑
        redde acc
    }
    sit signatus ? ← g()
    redde acc
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    assert_only_diagnostic_la(
        r"
incipit {
    varia signatus n ← 10
    sit () captura purus → signatus outer ← functio () captura purus → signatus {
        sit () captura purus → signatus inner ← functio () captura purus → signatus {
            n ↑
            redde n
        }
        redde inner()
    }
    sit signatus ? ← outer()
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
}

#[test]
fn pure_closure_rejects_captured_mut_arguments() {
    for call in ["cresce(varia n)", "c.cresce(varia n)"] {
        let source = format!(
            r"
functio cresce(varia signatus x) purus → vacuum {{ x ↑ }}
genus Capsa {{
    functio cresce(varia signatus x) purus → vacuum {{ x ↑ }}
}}
incipit {{
    varia signatus n ← 10
    sit Capsa c ← Capsa {{}}
    sit () captura purus → signatus g ← functio () captura purus → signatus {{
        {call}
        redde n
    }}
    sit signatus ? ← g()
}}
"
        );
        assert_only_diagnostic_la(&source, DiagnosticId::PureCaptureMutationForbidden);
    }
    assert_ok_la(
        r"
functio cresce(varia signatus x) purus → vacuum { x ↑ }
incipit {
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        varia signatus n ← 10
        cresce(varia n)
        redde n
    }
    sit signatus ? ← g()
}
",
    );
}

#[test]
fn pure_captured_mut_argument_corpus_rejects_both_calls() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use crate::test_support::analyze_source_with_config;

    let case = include_str!(
        "../../../../corpus/reference/reject/callable-purity/pure-captured-mut-argument.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let mut config = PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack =
        Some(LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap());
    let result = analyze_source_with_config(source, config);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 2, "unexpected errors: {errors:?}");
    assert!(
        errors
            .iter()
            .all(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden))
    );
}

#[test]
fn pure_closure_rejects_mutation_of_captured_ego() {
    for operation in ["ego.valor ← 11", "ego.valor ↑", "ego.cresce()"] {
        let source = format!(
            r"
genus Capsa {{
    varia signatus valor
    functio cresce() purus → vacuum {{ ego.valor ↑ }}
    functio fac() → () captura purus → signatus {{
        redde functio () captura purus → signatus {{
            {operation}
            redde ego.valor
        }}
    }}
}}
"
        );
        assert_only_diagnostic_la(&source, DiagnosticId::PureCaptureMutationForbidden);
    }
    // A projection through ego and a nested pure closure still target the
    // method receiver, rather than a local of either closure.
    assert_only_diagnostic_la(
        r"
genus Capsa {
    varia lista<signatus> valores
    functio fac() → () captura purus → () captura purus → signatus {
        redde functio () captura purus → () captura purus → signatus ∴ functio () captura purus → signatus {
            ego.valores.appende(11)
            redde ego.valores[0]
        }
    }
}
",
        DiagnosticId::PureCaptureMutationForbidden,
    );
    // Reading the receiver and mutating it outside a closure remain legal.
    assert_ok_la(
        r"
genus Capsa {
    varia signatus valor
    functio fac() purus → () captura purus → signatus {
        ego.valor ↑
        redde functio () captura purus → signatus ∴ ego.valor
    }
}
",
    );
}

#[test]
fn pure_captured_self_corpus_source_rejects_each_write() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use crate::test_support::analyze_source_with_config;

    let case =
        include_str!("../../../../corpus/reference/reject/callable-purity/pure-captured-self.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    let mut config = PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack =
        Some(LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap());
    let result = analyze_source_with_config(source, config);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 3, "unexpected errors: {errors:?}");
    assert!(
        errors
            .iter()
            .all(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "unexpected errors: {errors:?}"
    );
}

#[test]
fn pure_closure_may_mutate_its_own_locals_and_read_captures() {
    // Own locals (incl. `↑`) stay mutable; captured bindings stay readable.
    assert_ok_la(
        r"
incipit {
    varia signatus n ← 10
    sit () captura purus → signatus g ← functio () captura purus → signatus {
        varia signatus localis ← 0
        localis ↑
        localis ← localis + n
        redde localis
    }
    sit signatus ? ← g()
}
",
    );
    // A pure function mutates its own local and `mut` parameter at depth 0.
    assert_ok_la(
        r"
functio accumula(varia signatus acc, signatus delta) purus → signatus {
    varia signatus res ← acc + delta
    acc ← res
    redde res
}
incipit {
    varia signatus x ← 10
    sit signatus ? ← accumula(varia x, 5)
}
",
    );
    // An impure closure inside a pure function is not itself pure: it may
    // still mutate the enclosing function's local, and the pure-closure
    // mutation rule does not apply to it (calling it from the pure function
    // stays forbidden by the impure-call rule).
    assert_ok_la(
        r"
functio externa() purus → signatus {
    varia signatus acc ← 0
    sit () captura → signatus g ← functio () captura → signatus {
        acc ↑
        redde acc
    }
    redde acc
}
incipit {
    sit signatus ? ← externa()
}
",
    );
}

#[test]
fn pure_outer_capture_mutation_english_corpus_sources_reject() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use crate::test_support::analyze_source_with_config;

    fn analyze_en(source: &str) -> Vec<SemanticError> {
        let mut config = PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        result.diagnostics.clone()
    }

    let cases = [
        (
            "incdec",
            r"main {
    mut signed count ← 10
    let () capture pure → signed inc ← fn () capture pure → signed {
        count ↑
        return count
    }
}
",
        ),
        (
            "assign",
            r"main {
    mut signed count ← 10
    let () capture pure → signed inc ← fn () capture pure → signed {
        count ← 11
        return count
    }
}
",
        ),
        (
            "append",
            r"main {
    mut list<signed> xs ← [10]
    let () capture pure → signed inc ← fn () capture pure → signed {
        xs.append(99)
        return xs[0]
    }
}
",
        ),
        (
            "field-store",
            r"class Holder {
    mut signed value
}

main {
    mut Holder c ← Holder { value = 10 }
    let () capture pure → signed read ← fn () capture pure → signed {
        c.value ← 11
        return c.value
    }
}
",
        ),
    ];
    for (label, source) in cases {
        let diagnostics = analyze_en(source);
        let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
        assert!(!errors.is_empty(), "{label}: expected an error");
        assert!(
            errors
                .iter()
                .all(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
            "{label}: unexpected errors: {errors:?}"
        );
    }

    // The accept corpus case (corpus/reference/modifier/purus/closure-local-mutation.fab):
    // a pure closure mutating its own locals while reading a captured binding.
    let diagnostics = analyze_en(
        r"main {
    mut signed factor ← 10
    let () capture pure → signed inc ← fn () capture pure → signed {
        mut signed total ← 0
        total ↑
        total ← total + factor
        return total
    }
    print inc()
}
",
    );
    let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "accept case errors: {errors:?}");
}

#[test]
fn reduction_outer_locals_corpus_checks() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use crate::test_support::analyze_source_with_config;

    let case = include_str!(
        "../../../../corpus/reference/concept/reduction-outer-locals/reduction-outer-locals.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    let mut config = PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack =
        Some(LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap());
    let result = analyze_source_with_config(source, config);
    assert!(
        result.is_ok(),
        "unexpected errors: {:?}",
        result.diagnostics
    );
}

#[test]
fn readonly_rejects_mutable_declaration_parameters() {
    for source in [
        "functio inspice(varia signatus x) immutata → signatus { redde x }",
        "genus Lector { functio lege(varia signatus x) immutata → signatus { redde x } }",
        "implendum Lectum { functio lege(varia signatus x) immutata → signatus }",
    ] {
        assert_diagnostic_la(source, DiagnosticId::ReadonlyMutParamForbidden);
    }
    assert_ok_la("functio inspice(varia signatus x) → signatus { redde x }");
    assert_ok_la("functio inspice(signatus x) immutata → signatus { redde x }");
}

#[test]
fn readonly_rejects_unused_mutable_parameters_in_english() {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(
        "fn inspect(mut signed x, mut signed y) readonly → signed { return 1 }",
        config,
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| {
            diag.kind == crate::SemanticErrorKind::TypeMismatch
                && has_diagnostic(diag, DiagnosticId::ReadonlyMutParamForbidden)
        })
        .collect();
    assert_eq!(errors.len(), 2, "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn readonly_rejects_mutable_axis_parameters() {
    for source in [
        "functio inspice(axis varia signatus x) immutata → signatus { redde x }",
        "implendum Lectum { functio lege(axis varia signatus x) immutata → signatus }",
        "genus Lector { functio lege(axis varia signatus x) immutata → signatus { redde x } }",
    ] {
        assert_diagnostic_la(source, DiagnosticId::ReadonlyMutParamForbidden);
    }
    let result = analyze_source_la("functio inspice(axis varia signatus x) → signatus { redde x }");
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diag| has_diagnostic(diag, DiagnosticId::ReadonlyMutParamForbidden))
    );
}

#[test]
fn readonly_rejects_mutable_axis_parameter_in_english() {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(
        "fn inspect(axis mut signed x) readonly → signed { return 1 }",
        config,
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.kind == crate::SemanticErrorKind::TypeMismatch
                && has_diagnostic(diag, DiagnosticId::ReadonlyMutParamForbidden)),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn readonly_rejects_parameter_and_receiver_writes_but_allows_locals() {
    for source in [
        "functio inspice(signatus x) immutata → signatus { x ← 2 redde x }",
        "functio inspice(signatus x) immutata → signatus { x ↑ redde x }",
        "genus Capsa { varia signatus valor functio muta() immutata → signatus { ego.valor ← 2 redde ego.valor } }",
        "genus Capsa { varia signatus valor functio muta() immutata → signatus { ego.valor ↑ redde ego.valor } }",
    ] {
        assert_diagnostic_la(source, DiagnosticId::ReadonlyMutationForbidden);
    }
    assert_ok_la(
        "functio inspice(signatus x) immutata → signatus { varia signatus y ← x y ↑ redde y }",
    );
    assert_ok_la(
        "genus Capsa { varia signatus valor functio lege() immutata → signatus { redde ego.valor } }",
    );
}

#[test]
fn readonly_imaginary_marker_accepts_real_and_complex_parameters() {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(
        "fn imaginary(f64 x) readonly → cf64 { return x ⅈ } fn rotate(cf64 z) readonly → cf64 { return z ⅈ }",
        config,
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn readonly_rejects_forwarding_and_mutating_calls_in_english() {
    fn analyze(source: &str) -> Vec<SemanticError> {
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        crate::test_support::analyze_source_with_config(source, config)
            .diagnostics
            .clone()
    }
    for source in [
        "fn change(mut signed x) → void { x ↑ } fn inspect(signed x) readonly → void { change(mut x) }",
        "fn take(own list<signed> x) → void {} fn inspect(list<signed> x) readonly → void { take(own x) }",
        "fn inspect(list<signed> x) readonly → void { x.append(1) }",
        "class Box { mut signed value fn change() → void { self.value ↑ } fn inspect() readonly → void { self.change() } }",
        "fn change(mut Box b) → void { b.value ↑ } class Box { mut signed value fn inspect() readonly → void { change(mut self) } }",
        "fn inspect(list<signed> x) readonly → void { x[0] ← 2 }",
    ] {
        let diagnostics = analyze(source);
        assert!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
            "{source}: {diagnostics:?}"
        );
    }
    let diagnostics =
        analyze("fn inspect(signed x) readonly → signed { mut signed y ← x y ↑ print y return y }");
    assert!(diagnostics.iter().all(|d| !d.is_error()), "{diagnostics:?}");
    let diagnostics = analyze("class Box { mut signed value fn change() → void { self.value ↑ } }");
    assert!(
        diagnostics
            .iter()
            .all(|d| !has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
        "{diagnostics:?}"
    );
    let diagnostics = analyze(
        "fn inspect(signed x) readonly → signed { return x } fn change(mut signed x) → void { x ↑ }",
    );
    assert!(diagnostics.iter().all(|d| !d.is_error()), "{diagnostics:?}");
}

#[test]
fn readonly_protects_parameter_captured_by_nested_closure() {
    assert_diagnostic_la(
        r"functio inspice(signatus x) immutata → signatus {
    sit () captura → signatus g ← functio () captura → signatus {
        x ↑
        redde x
    }
    redde g()
}",
        DiagnosticId::ReadonlyMutationForbidden,
    );
    assert_ok_la(
        r"functio inspice(signatus x) immutata → signatus {
    sit () captura → signatus g ← functio () captura → signatus {
        varia signatus y ← x
        y ↑
        redde y
    }
    redde g()
}",
    );
}

#[test]
fn readonly_protects_reference_aliases() {
    for source in [
        "class Cell { mut signed value } fn inspect(Cell x) readonly { ref Cell y ← x y.value ← 2 }",
        "class Cell { mut signed value } fn change(mut Cell x) { x.value ↑ } fn inspect(Cell x) readonly { ref Cell y ← x change(mut y) }",
        "class Cell { mut signed value } fn inspect(Cell x) readonly { ref Cell y ← x ref Cell z ← y z.value ↑ }",
        "class Cell { mut signed value } fn inspect(Cell x, Cell other) readonly { ref Cell y ← other y ← x y.value ↑ }",
    ] {
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let diagnostics =
            &crate::test_support::analyze_source_with_config(source, config).diagnostics;
        assert!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn readonly_reference_rebind_respects_control_flow() {
    for (rebind, readonly_error) in [("y ← local", false), ("if again { y ← local }", true)] {
        let source = format!(
            "class Cell {{ mut signed value = 0 }} fn inspect(Cell x, bool again) readonly {{ mut Cell local ← Cell {{}} ref Cell y ← x {rebind} y.value ↑ }}"
        );
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let diagnostics =
            &crate::test_support::analyze_source_with_config(&source, config).diagnostics;
        assert_eq!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
            readonly_error,
            "{source}: {diagnostics:?}"
        );
        // The independent borrow checker still forbids writing through `ref`.
        assert!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::AssignThroughRef))
        );
    }
}

#[test]
fn readonly_tracks_loop_carried_reference_aliases() {
    for (operation, head, tail) in [
        ("z.value ↑", "", ""),
        ("change(mut z)", "", ""),
        ("z.value ↑", "for ∞ while again {", "}"),
    ] {
        let source = format!(
            "class Cell {{ mut signed value = 0 }} fn change(mut Cell x) {{ x.value ↑ }} fn inspect(Cell x, bool again) readonly {{ mut Cell local ← Cell {{}} ref Cell y ← local ref Cell z ← local for ∞ while again {{ {head} {operation} z ← y y ← x {tail} }} }}"
        );
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let diagnostics =
            &crate::test_support::analyze_source_with_config(&source, config).diagnostics;
        assert!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn readonly_requires_receiver_contract() {
    for (source, rejected) in [
        (
            "class Cell { fn unknown() {} fn inspect() readonly { self.unknown() } }",
            true,
        ),
        (
            "class Cell { fn inspect() readonly {} fn reader() readonly { self.inspect() } }",
            false,
        ),
        (
            "interface Cell { fn change() } fn inspect(Cell x) readonly { x.change() }",
            true,
        ),
    ] {
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let diagnostics =
            &crate::test_support::analyze_source_with_config(source, config).diagnostics;
        assert_eq!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
            rejected,
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn readonly_allows_async_and_local_mutation() {
    assert_ok_la(
        "functio inspice(signatus x) immutata fiet → signatus { varia signatus y ← x y ↑ redde y }",
    );
    assert_ok_la(
        "functio inspice(signatus x) immutata → signatus { varia signatus y ← x y ↑ scribe y redde y }",
    );
}

#[test]
fn readonly_closure_rejects_mut_params_and_protects_params_and_captures() {
    // An authored readonly closure refuses `mut` parameters even when unused.
    assert_diagnostic_la(
        "functio proba(signatus x) → signatus { sit () → signatus g ← functio (in signatus y) immutata → signatus ∴ y redde g() }",
        DiagnosticId::ReadonlyMutParamForbidden,
    );
    // Param and outer-capture writes are refused; its own locals stay mutable.
    assert_diagnostic_la(
        "functio proba(signatus x) → signatus { sit () captura → signatus g ← functio () captura immutata → signatus { x ↑ redde x } redde g() }",
        DiagnosticId::ReadonlyMutationForbidden,
    );
    assert_diagnostic_la(
        "functio proba(signatus x) → signatus { sit () → signatus g ← functio (signatus y) immutata → signatus { y ← 2 redde y } redde g() }",
        DiagnosticId::ReadonlyMutationForbidden,
    );
    assert_ok_la(
        "functio proba(signatus x) → signatus { sit () captura → signatus g ← functio () captura immutata → signatus { varia signatus y ← x y ↑ redde y } redde g() }",
    );
}

#[test]
fn readonly_is_not_inferred_on_unlabeled_closures() {
    // Explicit-only: a capturing closure without `immutata` may still mutate its captures.
    assert_ok_la(
        "functio proba(signatus x) → signatus { sit () captura → signatus g ← functio () captura → signatus { x ↑ redde x } redde g() }",
    );
}

#[test]
fn readonly_receiver_honors_interface_and_imported_contracts() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let analyze = |source: &str| {
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let _ = &pack;
        crate::test_support::analyze_source_with_config(source, config)
            .diagnostics
            .clone()
    };
    // A readonly interface method is a valid contract for a protected receiver.
    let diagnostics = analyze(
        "interface Cell { fn read() readonly → signed } fn inspect(Cell x) readonly → signed { return x.read() }",
    );
    assert!(diagnostics.iter().all(|d| !d.is_error()), "{diagnostics:?}");
    // A non-readonly interface method is refused on a protected receiver.
    let diagnostics =
        analyze("interface Cell { fn change() } fn inspect(Cell x) readonly { x.change() }");
    assert!(
        diagnostics
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
        "{diagnostics:?}"
    );
}

#[test]
fn readonly_closure_tracks_captured_reference_aliases() {
    for (body, rejected) in [
        ("ref Cell y ← x y.value ↑", true),
        ("ref Cell y ← local y ← x y.value ↑", true),
        ("ref Cell y ← x change(mut y)", true),
        (
            "mut Cell inner ← Cell {} ref Cell y ← inner y.value ↑",
            false,
        ),
    ] {
        let source = format!(
            "class Cell {{ mut signed value = 0 }} fn change(mut Cell x) {{ x.value ↑ }} fn inspect(Cell x) → signed {{ mut Cell local ← Cell {{}} let () capture → signed g ← fn () capture readonly → signed {{ {body} return 0 }} return g() }}"
        );
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let diagnostics =
            &crate::test_support::analyze_source_with_config(&source, config).diagnostics;
        assert_eq!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
            rejected,
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn readonly_closure_rejects_captured_reference_rebind_but_allows_local() {
    for (declaration, body, rejected) in [
        // A reference binding captured from an enclosing readonly callable is
        // protected state, even though rebinding it writes no referent.
        ("ref Cell y ← x", "y ← x", true),
        // A reference local declared inside the readonly closure stays mutable.
        ("", "ref Cell y ← x y ← x", false),
    ] {
        let source = format!(
            "class Cell {{ mut signed value = 0 }} fn inspect(Cell x) readonly → signed {{ {declaration} let () capture → signed g ← fn () capture readonly → signed {{ {body} return 0 }} return g() }}"
        );
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let diagnostics =
            &crate::test_support::analyze_source_with_config(&source, config).diagnostics;
        assert_eq!(
            diagnostics
                .iter()
                .any(|d| has_diagnostic(d, DiagnosticId::ReadonlyMutationForbidden)),
            rejected,
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn pure_capture_storage_alias_and_fresh_rebind() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use crate::test_support::analyze_source_with_config;

    let analyze = |source: &str| {
        let mut config = PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        analyze_source_with_config(source, config)
            .diagnostics
            .clone()
    };
    let fixture =
        include_str!("../../../../corpus/reference/reject/callable-purity/pure-outer-alias.fab");
    let source = fixture.split("+++ faber\n").nth(1).unwrap();
    let errors = analyze(source);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );

    let local = source.replace(
        "mut Holder alias ← outer",
        "mut Holder alias ← Holder { value = 3 }",
    );
    let errors = analyze(&local);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");

    let method = source
        .replace(
            "mut signed value\n}",
            "mut signed value\n    fn bump() pure → void { self.value ↑ }\n}",
        )
        .replace("alias.value ↑", "alias.bump()");
    let errors = analyze(&method);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );

    let fresh = source.replace(
        "alias.value ↑",
        "alias ← Holder { value = 3 }\n        alias.value ↑",
    );
    let errors = analyze(&fresh);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");

    let conditional = source.replace(
        "alias.value ↑",
        "if true { alias ← Holder { value = 3 } }\n        alias.value ↑",
    );
    let errors = analyze(&conditional);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
}

#[test]
fn pure_capture_loop_carried_aliases() {
    let fixture = include_str!(
        "../../../../corpus/reference/reject/callable-purity/pure-loop-carried-alias.fab"
    );
    let source = fixture.split("+++ faber\n").nth(1).unwrap();
    let analyze = |source: &str| {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        crate::test_support::analyze_source_with_config(source, config)
            .diagnostics
            .clone()
    };
    let errors = analyze(source);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
    let nested = source.replace("second.value ↑", "for ∞ while true { second.value ↑ }");
    let errors = analyze(&nested);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
    let local = source.replace("first ← outer", "first ← Holder { value = 3 }");
    let errors = analyze(&local);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");
}

#[test]
fn pure_allows_loop_local_alias_reinitialization() {
    let fixture = include_str!(
        "../../../../corpus/reference/modifier/purus/closure-loop-local-rebinding.fab"
    );
    let source = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("\n+++ ")
        .next()
        .unwrap();
    let analyze = |source: &str| {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        crate::test_support::analyze_source_with_config(source, config)
            .diagnostics
            .clone()
    };
    let errors = analyze(source);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");

    // A nested loop re-declares the same iteration-local binding, so its
    // provenance must reset on every analysis round exactly as the outer one.
    let nested = source.replace(
        concat!(
            "            mut Holder v ← Holder { value = 1 }\n",
            "            v.value ↑\n",
            "            total ← total + v.value\n",
            "            v ← outer\n",
        ),
        concat!(
            "            for exclusive 3 {\n",
            "                mut Holder v ← Holder { value = 1 }\n",
            "                v.value ↑\n",
            "                total ← total + v.value\n",
            "                v ← outer\n",
            "            }\n",
        ),
    );
    assert_ne!(nested, source);
    let errors = analyze(&nested);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");
}

#[test]
fn pure_rejects_loop_local_alias_declared_from_capture() {
    let fixture = include_str!(
        "../../../../corpus/reference/modifier/purus/closure-loop-local-rebinding.fab"
    );
    let source = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("\n+++ ")
        .next()
        .unwrap();
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    // Resetting iteration-local provenance must not launder an alias that the
    // declaration itself introduces from a captured binding.
    let aliased = source.replace(
        concat!(
            "            mut Holder v ← Holder { value = 1 }\n",
            "            v.value ↑\n",
        ),
        concat!(
            "            mut Holder v ← outer\n",
            "            v.value ↑\n"
        ),
    );
    assert_ne!(aliased, source);
    let errors = crate::test_support::analyze_source_with_config(&aliased, config)
        .diagnostics
        .clone();
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
}

#[test]
fn pure_allows_loop_binder_fresh_mutation() {
    let fixture = include_str!(
        "../../../../corpus/reference/modifier/purus/closure-loop-binder-fresh-mutation.fab"
    );
    let source = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("\n+++ ")
        .next()
        .unwrap();
    let analyze = |source: &str| {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        crate::test_support::analyze_source_with_config(source, config)
            .diagnostics
            .clone()
    };
    let errors = analyze(source);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");

    // A binder inside a nested loop is re-initialized by its own loop's rounds
    // as well, so the fresh-element mutation must stay accepted there too.
    let nested = source.replace(
        concat!(
            "        for from xs let mut x {\n",
            "            x.value ↑\n",
            "            total ← total + x.value\n",
            "            x ← outer\n",
            "        }\n",
        ),
        concat!(
            "        for exclusive 2 {\n",
            "            for from xs let mut x {\n",
            "                x.value ↑\n",
            "                total ← total + x.value\n",
            "                x ← outer\n",
            "            }\n",
            "        }\n",
        ),
    );
    assert_ne!(nested, source);
    let errors = analyze(&nested);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");
}

#[test]
fn pure_rejects_loop_binder_alias_from_capture() {
    let fixture = include_str!(
        "../../../../corpus/reference/modifier/purus/closure-loop-binder-fresh-mutation.fab"
    );
    let source = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("\n+++ ")
        .next()
        .unwrap();
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    // Resetting binder provenance per iteration must not launder a mutation
    // that the body performs after rebinding the binder to a captured root:
    // within that iteration the binder aliases the capture.
    let aliased = source.replace(
        concat!(
            "            x.value ↑\n",
            "            total ← total + x.value\n",
            "            x ← outer\n",
        ),
        concat!(
            "            x ← outer\n",
            "            x.value ↑\n",
            "            total ← total + x.value\n",
        ),
    );
    assert_ne!(aliased, source);
    let errors = crate::test_support::analyze_source_with_config(&aliased, config)
        .diagnostics
        .clone();
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
}

#[test]
fn pure_inferred_chain_and_impure_leaf() {
    assert_ok_la(
        r"
functio folium(signatus x) → signatus { redde x + 1 }
functio medium(signatus x) → signatus { redde folium(x) }
functio summa(signatus x) purus → signatus { redde medium(x) }
incipit { scribe summa(1) }
",
    );
    assert_diagnostic_la(
        r"
functio folium(signatus x) → signatus { scribe x redde x }
functio medium(signatus x) → signatus { redde folium(x) }
functio summa(signatus x) purus → signatus { redde medium(x) }
",
        DiagnosticId::PureImpureCallForbidden,
    );
    assert_ok_la(
        r"
functio folium(signatus x) → signatus { scribe x redde x }
functio medium(signatus x) → signatus { redde folium(x) }
incipit { scribe medium(1) }
",
    );
}

#[test]
fn pure_inferred_wrapper_respects_callable_field_contract() {
    assert_diagnostic_la(
        r"
genus Capsa { sit (signatus) → signatus cb }
functio medium(Capsa c) → signatus { redde c.cb(1) }
functio voca(Capsa c) purus → signatus { redde medium(c) }
",
        DiagnosticId::PureImpureCallForbidden,
    );
    assert_ok_la(
        r"
genus Capsa { sit (signatus) purus → signatus cb }
functio medium(Capsa c) → signatus { redde c.cb(1) }
functio voca(Capsa c) purus → signatus { redde medium(c) }
",
    );
}

#[test]
fn pure_inferred_method_chain_tracks_impure_leaf() {
    assert_ok_la(
        r"
genus Capsa {
    functio folium(signatus x) → signatus { redde x + 1 }
    functio medium(signatus x) → signatus { redde ego.folium(x) }
    functio voca(signatus x) purus → signatus { redde ego.medium(x) }
}
",
    );
    assert_diagnostic_la(
        r"
genus Capsa {
    functio folium(signatus x) → signatus { scribe x redde x }
    functio medium(signatus x) → signatus { redde ego.folium(x) }
    functio voca(signatus x) purus → signatus { redde ego.medium(x) }
}
",
        DiagnosticId::PureImpureCallForbidden,
    );
}

#[test]
fn pure_rejects_local_receiver_alias_writes() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use crate::test_support::analyze_source_with_config;

    let fixture = include_str!(
        "../../../../corpus/reference/reject/callable-purity/pure-local-receiver-alias.fab"
    );
    let source = fixture.split("+++ faber\n").nth(1).unwrap();
    let analyze = |source: &str| {
        let mut config = PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        analyze_source_with_config(source, config)
            .diagnostics
            .clone()
    };
    let errors = analyze(source);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
    let field_alias = source
        .replace(
            "class Widget {",
            "class Cell { mut signed value }\nclass Widget {\n    mut Cell inner",
        )
        .replace("mut Widget alias ← self", "mut Cell alias ← self.inner")
        .replace(
            "Widget { value = 10 }",
            "Widget { value = 10, inner = Cell { value = 0 } }",
        );
    let errors = analyze(&field_alias);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .filter(|d| d.is_error())
            .all(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
    let forwarded = source
        .replace(
            "class Widget {",
            "fn bump(mut signed n) pure → void { n ↑ }\nclass Widget {",
        )
        .replace("alias.value ↑", "bump(mut alias.value)");
    let errors = analyze(&forwarded);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
    let loop_carried = source.replace("mut Widget alias ← self\n        alias.value ↑", "mut Widget alias ← Widget { value = 0 }\n        for ∞ {\n            alias.value ↑\n            alias ← self\n        }");
    let errors = analyze(&loop_carried);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
    let loop_local = source.replace(
        "mut Widget alias ← self\n        alias.value ↑",
        "for exclusive 3 {\n            mut Widget alias ← Widget { value = 0 }\n            alias.value ↑\n            alias ← self\n        }",
    );
    let errors = analyze(&loop_local);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");
    let fresh = source.replace(
        "mut Widget alias ← self",
        "mut Widget alias ← Widget { value = 0 }",
    );
    let errors = analyze(&fresh);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");
    let rebound = source.replace(
        "alias.value ↑",
        "alias ← Widget { value = 0 }\n        alias.value ↑",
    );
    let errors = analyze(&rebound);
    assert!(errors.iter().all(|d| !d.is_error()), "{errors:?}");
    let conditional = source.replace(
        "alias.value ↑",
        "if true { alias ← Widget { value = 0 } }\n        alias.value ↑",
    );
    let errors = analyze(&conditional);
    assert!(
        errors
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden)),
        "{errors:?}"
    );
}

#[test]
fn pure_local_wrapper_uses_imported_receiver_summary() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
        InterfaceStructExport, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use crate::{PassConfig, Primitive};
    use std::collections::BTreeMap;

    let fixture = include_str!(
        "../../../../corpus/reference/reject/callable-purity/pure-local-imported-wrapper.fab"
    );
    let source = fixture.split("+++ faber\n").nth(1).unwrap();
    for (mutates_receiver, rejected) in [(Some(true), true), (None, true), (Some(false), false)] {
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "Widget".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                name: "Widget".into(),
                is_json: false,
                implements: vec![],
                params: vec![],
                fields: vec![],
                methods: vec![InterfaceMethodExport {
                    name: "grow".into(),
                    visibility: radix_syntax::MemberVisibility::Public,
                    unavailable: vec![],
                    callable: InterfaceCallable {
                        mutates_receiver,
                        type_params: vec![],
                        tensor_edge_policy_requirements: vec![],
                        params: vec![],
                        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
                        err: None,
                        is_async: false,
                        is_generator: false,
                        eligibility: None,
                        device: None,
                        is_capturing: false,
                        is_pure: true,
                        is_readonly: false,
                        is_static: false,
                    },
                }],
                annotation_contract: None,
            }),
        });
        let mut config = PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config.namespace_exports = BTreeMap::from([(
            "util".into(),
            BTreeMap::from([("Widget".into(), VisibilityTier::Public)]),
        )]);
        config.file_interfaces = BTreeMap::from([("util".into(), interface)]);
        // Remove the fixture's field initialization and read: the narrow synthetic
        // interface provides only the method needed to isolate its write summary.
        let source = source
            .replace("util.Widget { value = 10 }", "util.Widget {}")
            .replace("return outer.inner.value", "return 1");
        let result = crate::test_support::analyze_source_with_config(&source, config);
        let has_capture_error = result
            .diagnostics
            .iter()
            .any(|d| has_diagnostic(d, DiagnosticId::PureCaptureMutationForbidden));
        assert_eq!(has_capture_error, rejected, "{:?}", result.diagnostics);
        if !rejected {
            assert!(
                result.diagnostics.iter().all(|d| !d.is_error()),
                "{:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn do_block_purity_and_readonly_scopes() {
    for source in [
        "incipit { fac purus { scribe 1 } }",
        "incipit { itera ∞ { fac purus { scribe 1 } rumpe } }",
        "incipit { fac purus { fac immutata { scribe 1 } } }",
    ] {
        assert_diagnostic_la(source, DiagnosticId::PureHostEffectForbidden);
    }
    assert_diagnostic_la(
        "incipit { varia signatus x ← 1 fac immutata { x ↑ } }",
        DiagnosticId::ReadonlyMutationForbidden,
    );
    assert_ok_la(
        "incipit { varia signatus x ← 1 fac immutata { varia signatus y ← 1 y ↑ fac immutata { tacet } } x ↑ }",
    );
    assert_ok_la("incipit { fac purus { sit () → vacuum f ← functio () → vacuum { scribe 1 } } }");
}

#[test]
fn do_block_pure_rejects_impure_call() {
    assert_diagnostic_la(
        "functio voca((signatus) → signatus f) → vacuum { fac purus { sit signatus x ← f(1) } }",
        DiagnosticId::PureImpureCallForbidden,
    );
}

#[test]
fn do_block_readonly_nested_restores_outer_snapshot() {
    assert_diagnostic_la(
        "incipit { varia signatus x ← 1 fac immutata { fac immutata { tacet } x ↑ } }",
        DiagnosticId::ReadonlyMutationForbidden,
    );
    assert_diagnostic_la(
        "incipit { varia signatus x ← 1 itera ∞ { fac immutata { x ↑ } rumpe } }",
        DiagnosticId::ReadonlyMutationForbidden,
    );
    assert_ok_la("incipit { fac purus { tacet } cape err { scribe 1 } }");
}

#[test]
fn pure_rejects_impure_sink_into_directly_and_transitively() {
    let sink_setup = r#"
@ radix contract "sinking"
implendum Sink<T> {
    functio sink(T res) → vacuum ⇥ textus
    functio flush() → vacuum ⇥ textus
}

genus NoisySink implet Sink<textus> {
    functio sink(textus res) → vacuum ⇥ textus {
        scribe res
    }
    functio flush() → vacuum ⇥ textus {
    }
}
"#;
    let direct = format!(
        r#"{sink_setup}
functio direct_pure(varia NoisySink s) purus → vacuum ⇥ textus {{
    s ⇇ "hi"
}}
"#
    );
    assert_diagnostic_la(&direct, DiagnosticId::PureImpureCallForbidden);

    let transitive = format!(
        r#"{sink_setup}
functio helper(varia NoisySink s) → vacuum ⇥ textus {{
    s ⇇ "hi"
}}
functio caller(varia NoisySink s) purus → vacuum ⇥ textus {{
    helper(varia s)
}}
"#
    );
    assert_diagnostic_la(&transitive, DiagnosticId::PureImpureCallForbidden);
}
