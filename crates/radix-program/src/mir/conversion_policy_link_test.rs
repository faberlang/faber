#![cfg(feature = "private-tests")]
//! Package-level conversion `via` policy validation for AIR and localized numeric-host instances.

use super::*;
use radix_module::diagnostics::DiagnosticId;

fn write_package(
    dir: &std::path::Path,
    util_source: &str,
    main_source: &str,
    locale: Option<&str>,
) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    let locale_section =
        locale.map_or_else(String::new, |id| format!("\n[locale]\nlocale = \"{id}\"\n"));
    fs::write(
        dir.join("faber.toml"),
        format!(
            r#"[package]
name = "conversion-policy-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
{locale_section}"#
        ),
    )
    .expect("write faber.toml");
    fs::write(src.join("util.fab"), util_source).expect("write util.fab");
    fs::write(src.join("main.fab"), main_source).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn package_air_conversion_policy_mismatch_is_rejected_and_valid_binding_passes() {
    let util = r#"@ radix lane "air"
@ public
fn quantize<via Round>(f32 x) → i32 {
    return x ↦ i32 via Round ⊥ 0
}
"#;
    let main_mismatch = r#"import from "./util" * as utilModule

main {
    let f32 x ← 1.5
    print utilModule.quantize<via hex>(x)
}
"#;
    let mismatch_dir = crate::test_support::test_temp_dir("air-conv-policy-mismatch");
    let mismatch_entry = write_package(mismatch_dir.as_ref(), util, main_mismatch, None);
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("package AIR specialization must reject incompatible conversion policy binding");
    assert!(
        errors.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::ConversionViaPolicyParamMismatch)
                && radix_module::diagnostics::arg_value(&diag.args, "hint") == Some("hex")
        }),
        "expected SEM016 conversio_via_policy_param_mismatch(hint=hex), got {errors:?}"
    );

    let main_valid = r#"import from "./util" * as utilModule

main {
    let f32 x ← 1.5
    print utilModule.quantize<via floor>(x)
}
"#;
    let valid_dir = crate::test_support::test_temp_dir("air-conv-policy-valid");
    let valid_entry = write_package(valid_dir.as_ref(), util, main_valid, None);
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!(
            "package AIR specialization must accept valid conversion policy binding, got {errors:?}"
        )
    });
}

#[test]
fn package_numeric_host_localized_conversion_policy_binding_is_accepted_and_mismatch_rejected() {
    let util = r#"@ öffentlich
funktion quantize<über Round>(f32 x) → i32 {
    rückgabe x ↦ i32 über Round ⊥ 0
}
"#;
    let main_valid = r#"importiere aus "./util" * als utilModule

start {
    sei f32 x ← 1.5
    drucke utilModule.quantize<über abrunden>(x)
}
"#;
    let valid_dir = crate::test_support::test_temp_dir("de-conv-policy-valid");
    let valid_entry = write_package(valid_dir.as_ref(), util, main_valid, Some("de"));
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!("localized package conversion policy binding `abrunden` must pass, got {errors:?}")
    });

    let main_mismatch = r#"importiere aus "./util" * als utilModule

start {
    sei f32 x ← 1.5
    drucke utilModule.quantize<über hex>(x)
}
"#;
    let mismatch_dir = crate::test_support::test_temp_dir("de-conv-policy-mismatch");
    let mismatch_entry = write_package(mismatch_dir.as_ref(), util, main_mismatch, Some("de"));
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("localized package conversion policy mismatch must be rejected");
    assert!(
        errors.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::ConversionViaPolicyParamMismatch)
                && radix_module::diagnostics::arg_value(&diag.args, "hint") == Some("hex")
        }),
        "expected SEM016 conversio_via_policy_param_mismatch(hint=hex), got {errors:?}"
    );
}

#[test]
fn package_operator_policy_valid_and_mismatch_across_air_and_localized_host() {
    let air_util = r#"@ radix lane "air"
@ public
fn find_gt2<via Op>(tensor<f32, [4]> xs) → f32 ∪ none {
    return reduce via Op from xs let v { return v ≻ 2.0 }
}
"#;
    let air_main_valid = r#"import from "./util" * as utilModule

main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print utilModule.find_gt2<via first>(xs) coalesce 0.0
}
"#;
    let air_valid_dir = crate::test_support::test_temp_dir("air-op-policy-valid");
    let air_valid_entry = write_package(air_valid_dir.as_ref(), air_util, air_main_valid, None);
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &air_valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!("package AIR reduction policy `first` must pass, got {errors:?}")
    });

    let air_main_mismatch = r#"import from "./util" * as utilModule

main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print utilModule.find_gt2<via asc>(xs) coalesce 0.0
}
"#;
    let air_mismatch_dir = crate::test_support::test_temp_dir("air-op-policy-mismatch");
    let air_mismatch_entry =
        write_package(air_mismatch_dir.as_ref(), air_util, air_main_mismatch, None);
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &air_mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("package AIR reduction policy mismatch must be rejected");
    assert!(
        errors
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ReductionUnknownOperator)),
        "expected ReductionUnknownOperator, got {errors:?}"
    );

    let de_util = r#"@ öffentlich
funktion sort_nums<über Dir>(liste<ganzzahl> xs) → liste<ganzzahl> {
    rückgabe sortiere über Dir aus xs
}
"#;
    let de_main_valid = r#"importiere aus "./util" * als utilModule

start {
    sei liste<ganzzahl> xs ← [3, 1, 2]
    drucke utilModule.sort_nums<über absteigend>(xs)
}
"#;
    let de_valid_dir = crate::test_support::test_temp_dir("de-sort-policy-valid");
    let de_valid_entry = write_package(de_valid_dir.as_ref(), de_util, de_main_valid, Some("de"));
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &de_valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!("localized package sort direction `absteigend` must pass, got {errors:?}")
    });

    let de_main_mismatch = r#"importiere aus "./util" * als utilModule

start {
    sei liste<ganzzahl> xs ← [3, 1, 2]
    drucke utilModule.sort_nums<über summe>(xs)
}
"#;
    let de_mismatch_dir = crate::test_support::test_temp_dir("de-sort-policy-mismatch");
    let de_mismatch_entry = write_package(
        de_mismatch_dir.as_ref(),
        de_util,
        de_main_mismatch,
        Some("de"),
    );
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &de_mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("localized package sort policy mismatch must be rejected");
    assert!(
        errors
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::SortUnknownDirection)),
        "expected SortUnknownDirection, got {errors:?}"
    );
}

#[test]
fn package_imported_rope_and_softmax_policy_forwarding_specializes_both_modes() {
    let util = r#"@ public
fn apply_rope<size D, via Layout ∈ [interleaved, half]>(
    tensor<f32, [4]> x,
    signed pos,
    tensor<f32, [1, 2, 3]> table
) → tensor<f32, [4]> {
    return x.rope<size D, via Layout>(pos, table)
}

@ public
fn apply_softmax<via Mask ∈ [full, causal]>(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    return x.softmax<via Mask>()
}
"#;
    let main_source = r#"import from "./util" * as utilModule

main {
    let list<f32> flat ← [1.0, 0.0, 0.0, 0.0]
    let tensor<f32, [4]> x ← flat ↦ tensor<f32, [4]>
    let list<f32> table_flat ← [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    let tensor<f32, [1, 2, 3]> rope_table ← table_flat ↦ tensor<f32, [1, 2, 3]>
    print utilModule.apply_rope<size 4, via interleaved>(x, 0, rope_table)
    print utilModule.apply_rope<size 4, via half>(x, 0, rope_table)
    let list<f32> mflat ← [0.0, 0.0, 0.0, 0.0]
    let tensor<f32, [2, 2]> m ← mflat ↦ tensor<f32, [2, 2]>
    print utilModule.apply_softmax<via full>(m)
    print utilModule.apply_softmax<via causal>(m)
}
"#;
    let dir = crate::test_support::test_temp_dir("tensor-policy-forward-link");
    let entry = write_package(dir.as_ref(), util, main_source, Some("en"));
    let mut observed_ops = Vec::new();
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            for function in &lowered.validated.program().functions {
                for block in &function.blocks {
                    for statement in &block.statements {
                        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                            && let MirIntrinsic::Collection(op) = call.intrinsic
                        {
                            observed_ops.push(op);
                        }
                    }
                }
            }
        },
    )
    .unwrap_or_else(|errors| {
        panic!("package tensor policy forwarding must lower cleanly, got {errors:?}")
    });
    assert!(
        observed_ops.contains(&radix_mir::MirCollectionOp::TensorRope),
        "expected TensorRope in linked package MIR: {observed_ops:?}"
    );
    assert!(
        observed_ops.contains(&radix_mir::MirCollectionOp::TensorRopeHalf),
        "expected TensorRopeHalf in linked package MIR: {observed_ops:?}"
    );
    assert!(
        observed_ops.contains(&radix_mir::MirCollectionOp::TensorSoftmax),
        "expected TensorSoftmax in linked package MIR: {observed_ops:?}"
    );
    assert!(
        observed_ops.contains(&radix_mir::MirCollectionOp::TensorCausalMaskedSoftmax),
        "expected TensorCausalMaskedSoftmax in linked package MIR: {observed_ops:?}"
    );
}

#[test]
fn imported_map_policy_calls_are_specialized_before_package_mir() {
    let util = include_str!(
        "../../../../corpus/behavior/generic-params/imported-policy-in-map-helper/math.fab"
    )
    .split_once("+++ faber\n")
    .unwrap()
    .1;
    let util = format!(
        r#"{util}
@ public
fn forward<via Mask ∈ [full, causal]>(list<signed> xs) → list<tensor<f32, [2, 2]>> {{
    return apply<via Mask>(xs)
}}
"#
    );
    for (import, calls) in [
        ("import from \"./util\" * as utilModule", "utilModule.apply"),
        ("import from \"./util\" let { forward }", "forward"),
        ("import from \"./bridge\" let { relay }", "relay"),
    ] {
        let main = format!(
            r#"{import}

main {{
    let list<signed> xs ← [0]
    let _ a ← {calls}<via full>(xs)
    let _ b ← {calls}<via causal>(xs)
}}
"#
        );
        for mode in [
            radix_types::DeviceMode::Explicit,
            radix_types::DeviceMode::Eligible,
        ] {
            let dir = crate::test_support::test_temp_dir("map-policy-hir-instances");
            let entry = write_package(dir.as_ref(), &util, &main, Some("en"));
            fs::write(
                dir.join("src/bridge.fab"),
                r#"import from "./util" * as utilModule

@ public
fn relay<via Mask ∈ [full, causal]>(list<signed> xs) → list<tensor<f32, [2, 2]>> {
    return utilModule.apply<via Mask>(xs)
}
"#,
            )
            .unwrap();
            with_interpreted_lowered_package_mir(
                &Config::default().with_device_mode(mode),
                &entry,
                &crate::test_support::test_mir_seams(),
                |lowered| {
                    let names: Vec<_> = lowered
                        .validated
                        .program()
                        .functions
                        .iter()
                        .filter_map(|f| {
                            f.name.map(|name| lowered.interner.resolve(name).to_owned())
                        })
                        .collect();
                    assert!(names.iter().any(|name| name == "apply__full"), "{names:?}");
                    assert!(
                        names.iter().any(|name| name == "apply__causal"),
                        "{names:?}"
                    );
                    for (name, expected) in [
                        ("apply__full", radix_mir::MirCollectionOp::TensorSoftmax),
                        ("apply__causal", radix_mir::MirCollectionOp::TensorCausalMaskedSoftmax),
                    ] {
                        let functions = &lowered.validated.program().functions;
                        let parent = functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name)).unwrap();
                        let callees = parent.blocks.iter().flat_map(|b| &b.statements).filter_map(|s| match &s.kind {
                            MirStatementKind::Call { callee: radix_mir::MirCallee::Function(id), .. } => Some(*id),
                            _ => None,
                        });
                        assert!(callees.filter_map(|id| functions.iter().find(|f| f.id == id)).any(|helper| {
                            helper.source.is_none() && helper.blocks.iter().flat_map(|b| &b.statements).any(|s|
                                matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(expected)))
                        }), "{name} must call a source-less helper with {expected:?}");
                    }
                    let helpers = &lowered.tensor_edge_policy_metadata.generic_tensor_policy_helpers;
                    if calls == "relay" {
                        assert_eq!(helpers.len(), 1, "the provider retains a source-less policy site");
                        let helper = lowered.validated.program().functions.iter()
                            .find(|f| f.id == helpers[0].helper).expect("exported helper");
                        assert!(helper.source.is_none());
                        assert!(!lowered.validated.program().functions.iter().any(|f| f.blocks.iter().any(|b|
                            b.statements.iter().any(|s| matches!(&s.kind,
                                MirStatementKind::Call { callee: radix_mir::MirCallee::Function(id), .. } if *id == helper.id)))));
                    } else {
                        assert!(helpers.is_empty());
                    }
                    assert!(lowered.monomorphizations.is_empty());
                },
            )
            .unwrap_or_else(|errors| panic!("package lowering failed: {errors:?}"));
        }
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn imported_policy_corpus_cases_run_on_clif() {
    use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/generic-params");
    for (case, expected) in [
        (
            "accepts-english-reduction-as-ordinary-member-reader-en",
            vec!["1"],
        ),
        (
            "imported-english-reduction-domain-reader-ar",
            vec!["7", "9"],
        ),
        (
            "imported-policy-in-map-helper",
            vec![
                "[0.5, 0.5, 0.5, 0.5]",
                "[0.5, 0.5, 0.5, 0.5]",
                "[1.0, 0.0, 0.5, 0.5]",
                "[1.0, 0.0, 0.5, 0.5]",
            ],
        ),
    ] {
        let out =
            run_package_clif_jit(&ClifPackageRequest::entry(root.join(case).join("main.fab")));
        assert_eq!(out.assert_ok(), expected, "{case}");
    }

    let dir = crate::test_support::test_temp_dir("imported-policy-outside-domain");
    let entry = write_package(
        dir.as_ref(),
        "@ public\nfn tag<via V ∈ [sum]>(signed x) → signed { return x }\n",
        "import from \"./util\" util\nmain { print util.tag<via max>(1) }\n",
        Some("en"),
    );
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("out-of-domain imported policy must be rejected");
    assert!(
        errors
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::PolicyArgOutsideDomain)),
        "{errors:?}"
    );
}
