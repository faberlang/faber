//! K8 foreign calls (wave-one purity rule).
//!
//! A call whose callee names a foreign value — a method called on a binding
//! that names a foreign module (here a Python import), or a direct call of a
//! selectively imported binding — has no Faber body to look through, so the
//! call is an effect: it declines by name (`foreign_call_effect`) rather than
//! as a generic `unproved_call_effect`.

use crate::test_support::analyze_source_for_target_la;
use radix_target::Target;

const GRID: &str = "tensor<f32, [4]>";

fn rejected(source: &str, reason: &str) {
    let result = analyze_source_for_target_la(source, Target::HirPython);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "body unexpectedly certified");
    assert!(
        errors
            .iter()
            .all(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)),
        "not independence errors: {errors:?}"
    );
    assert!(
        errors.iter().any(|d| d
            .args
            .iter()
            .any(|arg| arg.name == "reason" && arg.value == reason)),
        "missing reason {reason}: {errors:?}"
    );
}

/// A Python import, then a public kernel whose `filum` body calls one of the
/// imported names.
fn kernel(helpers: &str, statement: &str) -> String {
    format!(
        r"{helpers}
@ nucleum
@ publica
functio k(in {GRID} out, de {GRID} src) → vacuum {{
    itera ex src apud [i] filum lane sit value {{
        {statement}
    }}
}}
"
    )
}

#[test]
fn foreign_call_on_an_imported_module_is_rejected() {
    let source = kernel(
        r#"importa ex "python:math" math ut m
"#,
        "m.sqrt(value)",
    );
    rejected(&source, "foreign_call_effect");
}

#[test]
fn foreign_call_of_a_selective_import_is_rejected() {
    // The call stands as its own statement: a selective binding is `ignotum`,
    // and wave one admits no `ignotum` store into the f32 lane output.
    let source = kernel(
        r#"importa python "math" fixum sqrt, pi
"#,
        "sqrt(value)",
    );
    rejected(&source, "foreign_call_effect");
}

#[test]
fn ordinary_imports_without_linked_bodies_are_declined_in_lane_calls() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceParam,
        InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use crate::{NumericWidth, Primitive, SemanticParamMode};
    use std::collections::BTreeMap;
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "helper".into(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![],
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::SizedNumeric(Primitive::Float, NumericWidth::F32),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: vec![],
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: true,
            is_readonly: false,
            is_static: false,
        }),
    });
    for (import, call, wrapper) in [
        ("importa ex \"./lib\" lib", "lib.helper(value)", ""),
        ("importa ex \"./lib\" sit { helper ut h }", "h(value)", ""),
        (
            "importa ex \"./lib\" sit { helper ut h }",
            "wrapper(value)",
            "functio wrapper(f32 x) → vacuum { h(x) }",
        ),
        (
            "importa ex \"./lib\" sit { helper ut h }",
            "out[i] ← value\n        h(out[i + 1])",
            "",
        ),
    ] {
        let source = kernel(&format!("{import}\n{wrapper}"), call);
        let result = crate::test_support::analyze_source_with_import_contract_la(
            &source,
            BTreeMap::from([
                (
                    "lib".into(),
                    BTreeMap::from([("helper".into(), VisibilityTier::Public)]),
                ),
                (
                    "./lib".into(),
                    BTreeMap::from([("helper".into(), VisibilityTier::Public)]),
                ),
            ]),
            BTreeMap::from([
                ("lib".into(), interface.clone()),
                ("./lib".into(), interface.clone()),
            ]),
        );
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                && d.args
                    .iter()
                    .any(|a| a.name == "reason" && a.value == "imported_helper_not_inlinable")),
            "{source}: {:?}",
            result.diagnostics
        );
        if call.contains("out[i + 1]") {
            assert!(
                result.diagnostics.iter().any(|d| d
                    .args
                    .iter()
                    .any(|a| a.name == "reason" && a.value == "written_storage_neighbor_read")),
                "{source}: {:?}",
                result.diagnostics
            );
        }
    }
    // Local helpers hide the import two levels below the carried body. The
    // host version must retain its ordinary pure-call rules.
    for (import, call) in [
        ("importa ex \"./lib\" lib", "lib.helper(x)"),
        ("importa ex \"./lib\" sit { helper ut h }", "h(x)"),
    ] {
        for (device, direct) in [(true, false), (false, false), (true, true), (false, true)] {
            let annotation = if device { "@ nucleum\n@ publica\n" } else { "" };
            let body_call = if direct {
                call.replace("x", "1.0")
            } else {
                "wrapper(1.0)".to_owned()
            };
            let source = format!(
                r"{import}
functio leaf(f32 x) → vacuum {{ {call} }}
functio wrapper(f32 x) → vacuum {{ leaf(x) }}
{annotation}functio test() → vacuum {{
    sit i32 result ← reducta ante 4 fer 0 ut acc sit i {{
        {body_call}
        redde acc
    }}
}}
"
            );
            let result = crate::test_support::analyze_source_with_import_contract_la(
                &source,
                BTreeMap::from([
                    (
                        "lib".into(),
                        BTreeMap::from([("helper".into(), VisibilityTier::Public)]),
                    ),
                    (
                        "./lib".into(),
                        BTreeMap::from([("helper".into(), VisibilityTier::Public)]),
                    ),
                ]),
                BTreeMap::from([
                    ("lib".into(), interface.clone()),
                    ("./lib".into(), interface.clone()),
                ]),
            );
            let found = result.diagnostics.iter().any(|d| {
                d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ReductionBodyEffect)
                    && d.args
                        .iter()
                        .any(|a| a.name == "reason" && a.value == "imported_helper_not_inlinable")
            });
            assert_eq!(found, device, "{source}: {:?}", result.diagnostics);
            if !device {
                assert!(result.success(), "{source}: {:?}", result.diagnostics);
            }
        }
    }
}
