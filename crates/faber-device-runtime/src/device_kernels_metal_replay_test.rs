//! Select recorded standalone Metal emitter replies for the duration of a unit test.
use super::replay::enter;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, RefusalClass};
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn lane_add_program(name: &str, target: &Target) -> radix_kir::Program {
    let mut k = KernelBuilder::new(name);
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(expr::thread_x()),
        expr::add(x.load(expr::thread_x()), z.load(expr::thread_x())),
    );
    let mut p = ProgramBuilder::new(name, target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.build()
}

fn f64_copy_program(target: &Target) -> radix_kir::Program {
    let mut k = KernelBuilder::new("f64_copy");
    let x = k.buffer("x", ScalarType::F64, Access::Read);
    let y = k.buffer("y", ScalarType::F64, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("f64_copy", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    p.build()
}

#[test]
fn msl_entries_validate_exact_kernel_definitions_and_ignore_comments() {
    let target = Target::metal();
    let program = lane_add_program("k", &target);
    let _emitter = enter();
    let printed = super::print(&program, &target).expect("recorded Metal reply prints");
    let msl = printed.artifact.text().expect("Metal artifact is text");
    assert!(msl.contains("kernel void kir_k("), "{msl}");
    let dispatch = radix_kir::DispatchRecord::new(&program, &printed).expect("dispatch record");
    super::validate_dispatch_entries(
        &dispatch,
        "// kernel void fake(\n/* kernel void also_fake( */\nkernel void kir_k(\n    device float* x\n) {}\n",
    )
    .expect("commented fake definitions ignored");
    for invalid in [
        "void kir_k() {}\n",
        "kernel void wrong() {}\n",
        "kernel void kir_k() {}\nkernel void kir_k() {}\n",
        "kernel void kir_k() {}\nkernel void extra() {}\n",
    ] {
        assert!(super::validate_dispatch_entries(&dispatch, invalid).is_err());
    }
    let expected = BTreeSet::from(["kir_k"]);
    assert!(super::validate_msl_entries(&expected, "kernel void kir_k() {}").is_ok());
}

#[test]
fn emit_module_batches_colliding_programs_into_one_library() {
    let target = Target::metal();
    let p1 = lane_add_program("same", &target);
    let p2 = lane_add_program("same", &target);
    let _emitter = enter();
    let module = super::emit_module(&[(p1, target.clone()), (p2, target)])
        .expect("recorded Metal module prints");
    assert_eq!(module.msl.matches("#include <metal_stdlib>").count(), 1);
    assert_eq!(module.entries, vec!["kir_same", "kir_same_2"]);
    assert_eq!(module.programs.len(), 2);
    assert_eq!(module.programs[0].entries, vec!["kir_same"]);
    assert_eq!(module.programs[1].entries, vec!["kir_same_2"]);
    assert!(
        module.programs[0]
            .isolated_msl
            .contains("kernel void kir_same(")
    );
    assert!(
        !module.programs[0]
            .isolated_msl
            .contains("kernel void kir_same_2(")
    );
    assert!(
        module.programs[1]
            .isolated_msl
            .contains("kernel void kir_same_2(")
    );
    assert!(
        !module.programs[1]
            .isolated_msl
            .contains("kernel void kir_same(")
    );
}

#[test]
fn structured_refusals_map_to_expected_print_error_classes() {
    let target = Target::metal();
    let program = lane_add_program("k", &target);
    let f64_program = f64_copy_program(&target);

    let not_yet = super::refusal_to_print_error(
        &program,
        &target,
        super::protocol::InvokeError::Refusal(super::protocol::StructuredRefusal {
            category: "not_yet".to_owned(),
            issue: Some("metal_not_yet".to_owned()),
            shape: Some("integer shift".to_owned()),
            message: "program `k`: integer shift is not implemented".to_owned(),
        }),
    );
    assert_eq!(not_yet.class(), Some(RefusalClass::NotYet));
    assert!(not_yet.to_string().contains("integer shift"));

    let capability = super::refusal_to_print_error(
        &f64_program,
        &target,
        super::protocol::InvokeError::Refusal(super::protocol::StructuredRefusal {
            category: "unsupported".to_owned(),
            issue: Some("msl_capability_refused".to_owned()),
            shape: Some("capability".to_owned()),
            message: "program `f64_copy`: capability refused".to_owned(),
        }),
    );
    assert!(
        matches!(capability, PrintError::Refused { .. }),
        "{capability:?}"
    );

    let impossible = super::refusal_to_print_error(
        &program,
        &target,
        super::protocol::InvokeError::Refusal(super::protocol::StructuredRefusal {
            category: "unsupported".to_owned(),
            issue: Some("metal_unsupported".to_owned()),
            shape: Some("unsupported_op".to_owned()),
            message: "never supported".to_owned(),
        }),
    );
    assert_eq!(impossible.class(), Some(RefusalClass::Impossible));

    let missing = super::refusal_to_print_error(
        &program,
        &target,
        super::protocol::InvokeError::MissingPlugin("no faber-emit-metal".to_owned()),
    );
    assert_eq!(missing.class(), Some(RefusalClass::NotYet));
}

#[cfg(unix)]
fn write_mock_plugin(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("faber-emit-metal");
    std::fs::write(&script, body).expect("write mock plugin");
    let mut perms = std::fs::metadata(&script).expect("metadata").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script, perms).expect("chmod");
    script
}

#[cfg(unix)]
#[test]
fn protocol_rejects_refusal_on_exit_zero_and_forwards_module_and_taken_flags() {
    let dir = tempfile::tempdir().expect("tempdir");
    let caps = r#"{"protocol_version":1,"target":"metal","output_extension":"metal","input_tiers":["kir"],"schema_versions":{"kir":1},"kir_target":"metal"}"#;

    let refusal_on_zero = write_mock_plugin(
        dir.path(),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf 'unpublished\\n'\n\
             printf '%s\\n' '{{\"kind\":\"target_refusal\",\"category\":\"not_yet\",\"issue\":\"metal_not_yet\",\"shape\":\"mock_op\",\"message\":\"refused\"}}' >&2\n\
             exit 0\n"
        ),
    );
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at(
        &refusal_on_zero,
        "metal",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ProgramJson { taken: &[] },
        1,
        &mut metrics,
    )
    .err()
    .expect("refusal on exit 0 must not publish stdout");
    assert!(matches!(err, super::protocol::InvokeError::Refusal(r) if r.category == "not_yet"));
    assert_eq!(metrics.capability_processes, 1);
    assert_eq!(metrics.emit_processes, 1);
    assert_eq!(metrics.emit_batch_sizes.get(&1), Some(&1));

    let mut malformed_metrics = crate::receipt::KirEmitterMetrics::default();
    let malformed_on_zero = write_mock_plugin(
        dir.path(),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf 'unpublished\\n'\n\
             printf '%s\\n' '{{\"kind\":\"target_refusal\"}}' >&2\n\
             exit 0\n"
        ),
    );
    let err = super::protocol::invoke_at(
        &malformed_on_zero,
        "metal",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ModuleJson,
        3,
        &mut malformed_metrics,
    )
    .err()
    .expect("malformed refusal on exit 0 must not publish stdout");
    assert!(matches!(err, super::protocol::InvokeError::Other(_)));
    assert_eq!(malformed_metrics.capability_processes, 1);
    assert_eq!(malformed_metrics.emit_processes, 1);
    assert_eq!(malformed_metrics.emit_batch_sizes.get(&3), Some(&1));

    let incompatible = write_mock_plugin(
        dir.path(),
        "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{\"protocol_version\":1,\"target\":\"metal\",\"output_extension\":\"metal\",\"input_tiers\":[\"hir\"],\"schema_versions\":{\"hir\":1}}'; exit 0; fi\nexit 99\n",
    );
    let mut cap_refusal_metrics = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at(
        &incompatible,
        "metal",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ProgramJson { taken: &[] },
        1,
        &mut cap_refusal_metrics,
    )
    .err()
    .expect("incompatible capabilities must refuse before emit");
    assert!(matches!(err, super::protocol::InvokeError::Other(_)));
    assert_eq!(cap_refusal_metrics.capability_processes, 1);
    assert_eq!(cap_refusal_metrics.emit_processes, 0);
    assert!(cap_refusal_metrics.emit_batch_sizes.is_empty());

    let echo = write_mock_plugin(
        dir.path(),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf '%s' \"$*\"\n"
        ),
    );
    let taken = vec!["kir_same".to_owned()];
    let mut single_metrics = crate::receipt::KirEmitterMetrics::default();
    let args = super::protocol::invoke_at(
        &echo,
        "metal4",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ProgramJson { taken: &taken },
        1,
        &mut single_metrics,
    )
    .expect("metal4 invocation succeeds");
    assert_eq!(args, "emit --json --taken kir_same");
    assert_eq!(single_metrics.capability_processes, 1);
    assert_eq!(single_metrics.emit_processes, 1);
    assert_eq!(single_metrics.emit_batch_sizes.get(&1), Some(&1));

    let mut mod_metrics = crate::receipt::KirEmitterMetrics::default();
    let mod_args = super::protocol::invoke_at(
        &echo,
        "metal",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ModuleJson,
        2,
        &mut mod_metrics,
    )
    .expect("module invocation succeeds");
    assert_eq!(mod_args, "emit --module --json");
    assert_eq!(mod_metrics.capability_processes, 1);
    assert_eq!(mod_metrics.emit_processes, 1);
    assert_eq!(mod_metrics.emit_batch_sizes.get(&2), Some(&1));
}

#[test]
fn replay_metrics_track_single_module_refusal_and_no_emitter_invariants() {
    use crate::receipt::KirSessionPrepareReceipt;
    let target = Target::metal();
    let single_prog = lane_add_program("k", &target);
    let p1 = lane_add_program("same", &target);
    let p2 = lane_add_program("same", &target);
    let _emitter = enter();

    // Single emit path
    let mut single = crate::receipt::KirEmitterMetrics::default();
    let _ = super::print_with_metrics(&single_prog, &target, &mut single).expect("single replay");
    assert_eq!(single.capability_processes, 1);
    assert_eq!(single.emit_processes, 1);
    assert_eq!(
        single.emit_batch_sizes.values().sum::<u64>(),
        single.emit_processes
    );
    assert_eq!(single.emit_batch_sizes.get(&1), Some(&1));

    // Module emit path
    let mut module_metrics = crate::receipt::KirEmitterMetrics::default();
    let _ =
        super::emit_module_with_metrics(&[(p1, target.clone()), (p2, target)], &mut module_metrics)
            .expect("module replay");
    assert_eq!(module_metrics.capability_processes, 1);
    assert_eq!(module_metrics.emit_processes, 1);
    assert_eq!(
        module_metrics.emit_batch_sizes.values().sum::<u64>(),
        module_metrics.emit_processes
    );
    assert_eq!(module_metrics.emit_batch_sizes.get(&2), Some(&1));

    // Local admit refusal path spawns neither capability nor emit subprocesses.
    let f64_target = Target::metal();
    let f64_program = f64_copy_program(&f64_target);
    let mut refusal_metrics = crate::receipt::KirEmitterMetrics::default();
    let err = super::print_with_metrics(&f64_program, &f64_target, &mut refusal_metrics);
    assert!(err.is_err());
    assert_eq!(refusal_metrics.capability_processes, 0);
    assert_eq!(refusal_metrics.emit_processes, 0);
    assert!(refusal_metrics.emit_batch_sizes.is_empty());

    // Disjoint accounting invariant with simulated outer windows (no-emitter path)
    let empty = crate::receipt::KirEmitterMetrics::default();
    let no_emit =
        KirSessionPrepareReceipt::from_measurements(3, 3, 1_000, 600, &empty, 250, &empty);
    assert_eq!(no_emit.capability_processes, 0);
    assert_eq!(no_emit.emit_processes, 0);
    assert!(no_emit.emit_batch_sizes.is_empty());
    assert_eq!(no_emit.image_kernel_count, 3);
    assert_eq!(no_emit.prepared_class_programs, 3);
    assert_eq!(
        no_emit.classification_lowering_ns
            + no_emit.input_serialize_ns
            + no_emit.discovery_capability_ns
            + no_emit.child_invoke_ns
            + no_emit.response_parse_validate_ns
            + no_emit.sink_finalize_ns
            + no_emit.residual_ns,
        no_emit.total_ns
    );
    assert_eq!(no_emit.residual_ns, 150);

    // Disjoint accounting invariant when finish() also runs an emitter batch
    let mut units_em = crate::receipt::KirEmitterMetrics::default();
    units_em.input_serialize_ns = 20;
    units_em.discovery_capability_ns = 80;
    units_em.child_invoke_ns = 200;
    units_em.response_parse_validate_ns = 50;
    units_em.capability_processes = 2;
    units_em.emit_processes = 2;
    units_em.record_batch_size(1);
    units_em.record_batch_size(1);

    let mut total_em = units_em.clone();
    total_em.input_serialize_ns += 30;
    total_em.discovery_capability_ns += 70;
    total_em.child_invoke_ns += 300;
    total_em.response_parse_validate_ns += 40;
    total_em.capability_processes += 1;
    total_em.emit_processes += 1;
    total_em.record_batch_size(2);

    let combined =
        KirSessionPrepareReceipt::from_measurements(2, 2, 1_500, 500, &units_em, 600, &total_em);
    assert_eq!(combined.classification_lowering_ns, 150);
    assert_eq!(combined.sink_finalize_ns, 160);
    assert_eq!(combined.residual_ns, 400);
    assert_eq!(
        combined.classification_lowering_ns
            + combined.input_serialize_ns
            + combined.discovery_capability_ns
            + combined.child_invoke_ns
            + combined.response_parse_validate_ns
            + combined.sink_finalize_ns
            + combined.residual_ns,
        combined.total_ns
    );
    assert_eq!(combined.emit_processes, 3);
    assert_eq!(combined.capability_processes, 3);
    assert_eq!(
        combined.emit_batch_sizes.values().sum::<u64>(),
        combined.emit_processes
    );
}
