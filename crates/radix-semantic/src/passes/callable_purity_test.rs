//! Semantic tests for `liber` (`free`) capture-freedom and `purus` (`pure`)
//! effect-freedom, subtyping, and diagnostic issues.

use crate::SemanticError;
use crate::test_support::analyze_source_la;

fn assert_ok_la(source: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

fn assert_issue_la(source: &str, expected_issue: &str) {
    let result = analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .any(|d| has_issue(d, expected_issue)),
        "expected issue {expected_issue:?}, got: {:?}",
        result.diagnostics
    );
}

fn assert_only_issue_la(source: &str, expected_issue: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "expected issue {expected_issue}");
    assert!(
        errors.iter().all(|d| has_issue(d, expected_issue)),
        "unexpected errors: {errors:?}"
    );
}

fn has_issue(diag: &SemanticError, expected: &str) -> bool {
    diag.args
        .iter()
        .any(|arg| arg.name == "issue" && arg.value == expected)
}

#[test]
fn pure_allows_local_mut_explicit_mut_param_traps_and_error_channel() {
    assert_ok_la(
        r"
functio auxilium(numerus x) purus → numerus {
    redde x + 1
}

functio accumula(varia numerus acc, lista<numerus> xs) purus → numerus ⇥ textus {
    varia numerus summa ← 0
    summa ← summa + auxilium(xs[0])
    acc ← acc + summa
    redde acc
}

incipit {
    varia numerus a ← 1
    sit numerus ? ← accumula(varia a, [10])
}
",
    );
}

#[test]
fn pure_rejects_host_io_and_ambient_effects() {
    assert_issue_la(
        r#"
functio clamosa(numerus x) purus → numerus {
    scribe x
    redde x
}
"#,
        "pure_host_effect_forbidden",
    );
}

#[test]
fn pure_rejects_async_and_generator_posture() {
    assert_issue_la(
        r#"
functio asynchrona_pura() purus fiet → numerus {
    redde 1
}
"#,
        "pure_async_forbidden",
    );

    assert_issue_la(
        r#"
functio fluens_pura() purus fiunt → numerus {
    cede 1
}
"#,
        "pure_async_forbidden",
    );
}

#[test]
fn pure_rejects_calling_impure_function_or_closure() {
    assert_issue_la(
        r#"
functio impura(numerus x) → numerus {
    scribe x
    redde x
}

functio vocatrix(numerus x) purus → numerus {
    redde impura(x)
}
"#,
        "pure_impure_call_forbidden",
    );

    assert_issue_la(
        r#"
functio voca_clausuram(numerus x, (numerus) → numerus f) purus → numerus {
    redde f(x)
}
"#,
        "pure_impure_call_forbidden",
    );
}

#[test]
fn free_closure_accepts_params_and_module_fns_and_rejects_captures() {
    assert_ok_la(
        r"
functio adde_unum(numerus x) purus → numerus {
    redde x + 1
}

incipit {
    sit (numerus) liber purus → numerus f ← (numerus x) liber purus → numerus ∴ adde_unum(x)
    sit numerus ? ← f(5)
}
",
    );

    assert_issue_la(
        r"
incipit {
    sit numerus externus ← 10
    sit (numerus) liber → numerus f ← (numerus x) liber → numerus ∴ x + externus
    sit numerus ? ← f(5)
}
",
        "free_closure_capture_forbidden",
    );
}

#[test]
fn subtyping_allows_free_pure_to_bare_and_rejects_reverse() {
    assert_ok_la(
        r"
incipit {
    sit (numerus) liber purus → numerus fp ← (numerus x) liber purus → numerus ∴ x + 1
    sit (numerus) → numerus nuda ← fp
    sit (numerus) liber → numerus l_sola ← fp
    sit (numerus) purus → numerus p_sola ← fp
    sit numerus ? ← nuda(1) + l_sola(1) + p_sola(1)
}
",
    );

    let result_pure = analyze_source_la(
        r"
incipit {
    sit (numerus) → numerus nuda ← (numerus x) → numerus ∴ x + 1
    sit (numerus) purus → numerus p ← nuda
    sit numerus ? ← p(1)
}
",
    );
    assert!(
        result_pure.diagnostics.iter().any(|d| d.is_error()),
        "assigning impure function type to pure function type must fail"
    );

    let result_free = analyze_source_la(
        r"
incipit {
    sit (numerus) → numerus nuda ← (numerus x) → numerus ∴ x + 1
    sit (numerus) liber → numerus f ← nuda
    sit numerus ? ← f(1)
}
",
    );
    assert!(
        result_free.diagnostics.iter().any(|d| d.is_error()),
        "assigning capturing function type to free function type must fail"
    );
}

#[test]
fn type_alias_preserves_free_and_pure_qualifiers() {
    assert_ok_la(
        r"
typus PurusOp = (numerus) liber purus → numerus

functio applica_purum(PurusOp f, numerus x) purus → numerus {
    redde f(x)
}

incipit {
    sit PurusOp f ← (numerus x) liber purus → numerus ∴ x + 1
    sit numerus ? ← applica_purum(f, 2)
}
",
    );

    let result_impure_to_alias = analyze_source_la(
        r"
typus PurusOp = (numerus) purus → numerus

incipit {
    sit (numerus) → numerus nuda ← (numerus x) → numerus ∴ x + 1
    sit PurusOp p ← nuda
    sit numerus ? ← p(1)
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
fn free_closure_rejects_ego_even_through_nested_closure() {
    assert_only_issue_la(
        r"
genus Capsa {
    sit numerus valor
    functio fac() → () liber → numerus {
        redde () liber → numerus ∴ ego.valor
    }
}
",
        "free_closure_capture_forbidden",
    );
    assert_only_issue_la(
        r"
genus Capsa {
    sit numerus valor
    functio fac() → () liber → () → numerus {
        redde () liber → () → numerus ∴ () → numerus ∴ ego.valor
    }
}
",
        "free_closure_capture_forbidden",
    );
    assert_ok_la(
        r"
genus Capsa {
    sit numerus valor
    functio fac() → () → numerus {
        redde () → numerus ∴ ego.valor
    }
}
",
    );
}

#[test]
fn pure_rejects_impure_callable_field() {
    assert_only_issue_la(
        r"
genus Capsa { sit (numerus) → numerus cb }
functio voca(Capsa c) purus → numerus {
    redde c.cb(1)
}
",
        "pure_impure_call_forbidden",
    );
    assert_ok_la(
        r"
genus Capsa { sit (numerus) purus → numerus cb }
functio voca(Capsa c) purus → numerus {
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
                type_params: vec![],
                tensor_edge_policy_requirements: vec![],
                params: vec![],
                ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Numerus)),
                err: None,
                is_async: false,
                is_generator: false,
                eligibility: None,
                device: None,
                is_free: false,
                is_pure,
            },
            visibility: radix_syntax::MemberVisibility::Publica,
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
                ("Widget".into(), VisibilityTier::Publica),
                ("Contract".into(), VisibilityTier::Publica),
            ]),
        )]);
        config.file_interfaces = BTreeMap::from([("lib".into(), interface)]);
        let result = analyze_source_with_config(
            r#"import from "./lib" lib
fn first(lib.Widget w) pure → int { return w.read() }
fn second(lib.Contract w) pure → int { return w.read() }
main {}"#,
            config,
        );
        let issues = result
            .diagnostics
            .iter()
            .filter(|d| has_issue(d, "pure_impure_call_forbidden"))
            .count();
        assert_eq!(
            issues,
            if is_pure { 0 } else { 2 },
            "{:?}",
            result.diagnostics
        );
        assert!(
            result
                .diagnostics
                .iter()
                .filter(|d| d.is_error())
                .all(|d| has_issue(d, "pure_impure_call_forbidden")),
            "{:?}",
            result.diagnostics
        );
    }
}
