//! Source-provider proof and caller-relative lane access, for both import forms.
use crate::file_interface::{
    DeviceSourceBodies, FileExport, FileExportKind, FileInterface, InterfaceBodyChannel,
    InterfaceEligibilityContract, InterfaceEligibilityProof, InterfaceLibraryIdentity,
    InterfaceStructExport, InterfaceStructField, InterfaceTypeSnapshot,
    snapshot_interface_callable_with_identity,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::{AnalyzedFixture, analyze_ok_la, analyze_source_with_import_contract_la};
use crate::{FuncSig, NumericWidth, ParamType, Primitive, SemanticParamMode};
use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;
use std::collections::BTreeMap;

const DEP: &str = r"
@ publica
genus Pair { sit f32 x }
@ publica
functio word(i32 x, i32 y) purus generis → i32 { redde x ⊻ y }
@ publica
functio register(vf32[4] x) purus generis → vf32[4] { redde x * 2.0 }
@ publica
functio nominal(Pair x) purus generis → Pair { redde x }
@ publica
functio aggregate_lanes(vector<Pair, [4]> x) purus generis → vector<Pair, [4]> { redde x }
@ publica
functio prove(f32 x) purus generis → f32 { redde x * 2.0 }
@ publica
functio plain(f32 x) → f32 { redde x * 2.0 }
@ publica
functio pure_only(f32 x) purus → f32 { redde x * 2.0 }
";

fn producer_interface() -> FileInterface {
    producer_interface_with(|_| {})
}

fn producer_interface_with(edit: impl FnOnce(&mut FileInterface)) -> FileInterface {
    let fixture = analyze_ok_la(DEP);
    let hir = fixture.hir.as_ref().unwrap();
    let mut interface = FileInterface::new().with_identity(InterfaceLibraryIdentity {
        provider: "fixture".to_owned(),
        package: None,
        module_path: vec!["fp".to_owned()],
    });
    interface.insert(FileExport {
        name: "Pair".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            name: "Pair".to_owned(),
            fields: vec![InterfaceStructField {
                name: "x".to_owned(),
                ty: InterfaceTypeSnapshot::SizedNumeric(Primitive::Float, NumericWidth::F32),
                optional: false,
                required: true,
                default: None,
                modifier: Some(radix_syntax::FieldModifier::Let),
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            params: vec![],
            methods: vec![],
            implements: vec![],
            is_json: false,
            annotation_contract: None,
        }),
    });
    let selected = super::kernel_eligibility::pure_static_helpers(
        hir,
        &fixture.types,
        &fixture.kernel_eligibility,
    );
    for item in &hir.items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let resolver = &fixture.resolver;
        let sig = FuncSig {
            type_params: vec![],
            params: function
                .params
                .iter()
                .map(|param| ParamType {
                    ty: param.ty,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                })
                .collect(),
            ret: function.ret_ty.unwrap(),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: function.is_pure,
            is_static: function.is_static,
            is_readonly: function.is_readonly,
        };
        let mut callable = snapshot_interface_callable_with_identity(
            &sig,
            &fixture.types,
            &fixture.interner,
            resolver,
            interface.identity.as_ref(),
        )
        .unwrap();
        if selected.contains(&item.def_id) {
            callable.eligibility = Some(InterfaceEligibilityContract {
                proof: InterfaceEligibilityProof::PureStaticV1,
                body: InterfaceBodyChannel::Source,
            });
        }
        interface.insert(FileExport {
            name: fixture.interner.resolve(function.name).to_owned(),
            kind: FileExportKind::Function(callable),
        });
    }
    edit(&mut interface);
    interface.device_source_bodies = DeviceSourceBodies::from_producer(
        &interface,
        hir,
        &fixture.types,
        &fixture.resolver,
        &fixture.interner,
        &fixture.kernel_eligibility,
    );
    interface
}

fn check(source: &str, interface: FileInterface) -> AnalyzedFixture {
    let keys = ["./fp", "fp"];
    let tiers: BTreeMap<_, _> = interface
        .exports
        .keys()
        .map(|name| (name.clone(), VisibilityTier::Public))
        .collect();
    analyze_source_with_import_contract_la(
        source,
        BTreeMap::from(keys.map(|key| (key.to_owned(), tiers.clone()))),
        BTreeMap::from(keys.map(|key| (key.to_owned(), interface.clone()))),
    )
}

fn expect_reason(unit: &AnalyzedFixture, diagnostic: DiagnosticId, reason: &str) {
    assert!(
        unit.diagnostics
            .iter()
            .any(|err| err.diagnostic_id == Some(diagnostic)
                && err
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == reason)),
        "expected {diagnostic:?} / {reason}, got {:?}",
        unit.diagnostics
    );
}

#[test]
fn k8_thread_and_kernel_legality_test_admit_fixed_width_source_results() {
    for (import, word, register, nominal) in [
        ("", "fp.word", "fp.register", "fp.nominal"),
        (
            "importa ex \"./fp\" sit { word ut mask, register ut widen, nominal ut keep }",
            "mask",
            "widen",
            "keep",
        ),
    ] {
        let source = format!(
            r#"
importa ex "./fp" fp
{import}
@ publica
@ nucleum
functio apply(tensor<f32, [4]> src, in tensor<f32, [4]> dst, fp.Pair pair, vf32[4] values, i32 bits) → vacuum {{
    itera ex src apud [i] filum lane sit x {{
        sit i32 word ← {word}(bits, 1)
        sit vf32[4] v ← {register}(values)
        sit fp.Pair p ← {nominal}(pair)
        dst[i] ← x + v[0] + p.x + (word ↦ f32)
    }}
}}
"#
        );
        let unit = check(&source, producer_interface());
        assert!(unit.success(), "{source}\n{:?}", unit.diagnostics);
    }
}

#[test]
fn k8_thread_and_kernel_legality_test_refuse_missing_or_incompatible_evidence() {
    for (member, proof, live) in [
        ("plain", None, true),
        ("pure_only", None, true),
        ("prove", None, true),
        (
            "prove",
            Some((
                InterfaceEligibilityProof::PureStaticV1,
                InterfaceBodyChannel::Source,
            )),
            false,
        ),
        (
            "prove",
            Some((
                InterfaceEligibilityProof::PureStaticV1,
                InterfaceBodyChannel::Missing,
            )),
            true,
        ),
        (
            "prove",
            Some((
                InterfaceEligibilityProof::ScalarF32V1,
                InterfaceBodyChannel::Source,
            )),
            true,
        ),
    ] {
        let mut interface = producer_interface();
        let FileExportKind::Function(callable) =
            &mut interface.exports.get_mut(member).unwrap().kind
        else {
            unreachable!()
        };
        callable.eligibility =
            proof.map(|(proof, body)| InterfaceEligibilityContract { proof, body });
        if !live {
            interface.device_source_bodies = None;
        }
        for (import, call) in [
            ("importa ex \"./fp\" fp".to_owned(), format!("fp.{member}")),
            (
                format!("importa ex \"./fp\" sit {{ {member} ut alias }}"),
                "alias".to_owned(),
            ),
        ] {
            let kernel = format!(
                "{import}\n@ publica\n@ nucleum\nfunctio apply(f32 x) → f32 {{ redde {call}(x) }}"
            );
            expect_reason(
                &check(&kernel, interface.clone()),
                DiagnosticId::KernelHostCall,
                "imported_helper_not_inlinable",
            );
            let lane = lane_source(&import, "", &format!("{call}(x)"));
            expect_reason(
                &check(&lane, interface.clone()),
                DiagnosticId::LaneIndependenceUnproven,
                "imported_helper_not_inlinable",
            );
        }
    }
}

#[test]
fn k8_thread_import_refuses_vectors_without_scalar_carriers() {
    let interface = producer_interface();
    let FileExportKind::Function(callable) = &interface.exports["aggregate_lanes"].kind else {
        panic!("expected the producer's callable row");
    };
    assert!(callable.eligibility.is_some() && callable.eligibility_contract_valid());
    let unit = check(
        r#"
importa ex "./fp" fp
functio apply(tensor<f32, [4]> src, in tensor<f32, [4]> dst, vector<fp.Pair, [4]> values) → vacuum {
    itera ex src apud [i] filum lane sit x {
        sit vector<fp.Pair, [4]> result ← fp.aggregate_lanes(values)
        dst[i] ← x
    }
}
"#,
        interface,
    );
    expect_reason(
        &unit,
        DiagnosticId::LaneIndependenceUnproven,
        "imported_helper_not_inlinable",
    );
}

#[test]
fn k8_thread_and_kernel_legality_test_require_a_matching_producer_signature() {
    let interface = producer_interface_with(|interface| {
        let FileExportKind::Function(callable) =
            &mut interface.exports.get_mut("prove").unwrap().kind
        else {
            unreachable!()
        };
        *callable.ret = InterfaceTypeSnapshot::SizedNumeric(Primitive::Int, NumericWidth::I32);
        assert!(callable.eligibility_contract_valid());
    });
    let consumer = r#"
importa ex "./fp" sit { prove ut alias }
@ publica
@ nucleum
functio apply(f32 x) → i32 { redde alias(x) }
"#;
    expect_reason(
        &check(consumer, interface),
        DiagnosticId::KernelHostCall,
        "imported_helper_not_inlinable",
    );
}

#[test]
fn k8_thread_and_kernel_legality_test_use_explicit_local_helpers_outside_inference() {
    let source = r"
functio word(i32 x, i32 y) purus generis → i32 { redde x ⊻ y }
functio scale(f32 x) → f32 { redde x * 2.0 }
@ publica
@ nucleum
functio apply(tensor<f32, [4]> src, in tensor<f32, [4]> dst) → vacuum {
    itera ex src apud [i] filum lane sit x {
        dst[i] ← scale(x) + (word(2, 1) ↦ f32)
    }
}
";
    let unit = crate::test_support::analyze_source_with_config_la(
        source,
        crate::PassConfig {
            infer_kernel_helpers: true,
            ..crate::PassConfig::for_target(radix_target::Target::HirRust)
        },
    );
    assert!(unit.success(), "{:?}", unit.diagnostics);
    let hir = unit.hir.as_ref().unwrap();
    let word = hir.items[0].def_id;
    let scale = hir.items[1].def_id;
    let inferred = unit.kernel_eligibility.eligible_helpers();
    assert!(!inferred.contains(&word));
    assert!(inferred.contains(&scale));
    let device = unit
        .kernel_eligibility
        .device_helpers(hir, &unit.types, &unit.resolver);
    assert!(device.contains(&word) && device.contains(&scale));
}

fn lane_source(import: &str, functions: &str, value: &str) -> String {
    format!(
        r"
{import}
{functions}
functio apply(tensor<f32, [4]> src, in tensor<f32, [4]> dst) → vacuum {{
    itera ex src apud [i] filum lane sit x {{
        dst[i] ← {value}
    }}
}}
"
    )
}

#[test]
fn k8_thread_import_keeps_caller_relative_reads_and_transitive_calls() {
    for (import, proved, pure_only) in [
        ("importa ex \"./fp\" fp", "fp.prove", "fp.pure_only"),
        (
            "importa ex \"./fp\" sit { prove ut good, pure_only ut bad }",
            "good",
            "bad",
        ),
    ] {
        let unsafe_read = lane_source(import, "", &format!("{proved}(dst[i + 1])"));
        expect_reason(
            &check(&unsafe_read, producer_interface()),
            DiagnosticId::LaneIndependenceUnproven,
            "written_storage_neighbor_read",
        );
        for (callee, accepted) in [(proved, true), (pure_only, false)] {
            let wrapper = format!("functio wrap(f32 x) → f32 {{ redde {callee}(x) }}");
            let unit = check(
                &lane_source(import, &wrapper, "wrap(x)"),
                producer_interface(),
            );
            if accepted {
                assert!(unit.success(), "{:?}", unit.diagnostics);
            } else {
                expect_reason(
                    &unit,
                    DiagnosticId::LaneIndependenceUnproven,
                    "imported_helper_not_inlinable",
                );
            }
        }
    }
}

#[test]
fn k8_thread_carried_effect_summary_uses_the_source_gate_transitively() {
    for (import, good, bad) in [
        ("importa ex \"./fp\" fp", "fp.prove", "fp.pure_only"),
        (
            "importa ex \"./fp\" sit { prove ut yes, pure_only ut no }",
            "yes",
            "no",
        ),
    ] {
        for (callee, proved) in [(good, true), (bad, false)] {
            let source = format!(
                r"
{import}
@ nucleum
functio leaf(f32 x) → f32 {{ redde {callee}(x) }}
@ nucleum
functio wrapper(f32 x) → f32 {{ redde leaf(x) }}
@ publica
@ nucleum
functio apply() → f32 {{
    redde reducta ante 4 fer 0.0 ut acc sit i {{
        redde wrapper(acc)
    }}
}}
"
            );
            let unit = check(&source, producer_interface());
            if proved {
                assert!(unit.success(), "{source}\n{:?}", unit.diagnostics);
            } else {
                expect_reason(
                    &unit,
                    DiagnosticId::ReductionBodyEffect,
                    "imported_helper_not_inlinable",
                );
            }
        }
    }
}
