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
    let err = super::protocol::invoke_at(
        &refusal_on_zero,
        "metal",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ProgramJson { taken: &[] },
    )
    .err()
    .expect("refusal on exit 0 must not publish stdout");
    assert!(matches!(err, super::protocol::InvokeError::Refusal(r) if r.category == "not_yet"));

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
    )
    .err()
    .expect("malformed refusal on exit 0 must not publish stdout");
    assert!(matches!(err, super::protocol::InvokeError::Other(_)));

    let echo = write_mock_plugin(
        dir.path(),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf '%s' \"$*\"\n"
        ),
    );
    let taken = vec!["kir_same".to_owned()];
    let args = super::protocol::invoke_at(
        &echo,
        "metal4",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ProgramJson { taken: &taken },
    )
    .expect("metal4 invocation succeeds");
    assert_eq!(args, "emit --json --taken kir_same");

    let mod_args = super::protocol::invoke_at(
        &echo,
        "metal",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::ModuleJson,
    )
    .expect("module invocation succeeds");
    assert_eq!(mod_args, "emit --module --json");
}
