//! Select recorded standalone AMD emitter replies for the duration of a unit test.
use super::replay::enter;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::printer::{Artifact, PrintError, RefusalClass};
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use std::path::{Path, PathBuf};

fn lane_add_program() -> radix_kir::Program {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(expr::thread_x()),
        expr::add(x.load(expr::thread_x()), z.load(expr::thread_x())),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.build()
}

fn group_copy_program() -> radix_kir::Program {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    let group = radix_kir::ir::Expr::GroupId(radix_kir::ir::Axis::Y);
    k.store(y.at(group.clone()), x.load(group));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.build()
}

#[test]
fn llvm_entries_validate_exact_kernel_definitions_and_ignore_comments() {
    let program = lane_add_program();
    let target = Target::amdgcn_gfx942();
    let _emitter = enter();
    let printed = super::print_llvm(&program, &target).expect("recorded LLVM reply prints");
    let ir = printed.artifact.text().expect("LLVM artifact is text");
    assert!(ir.contains("define amdgpu_kernel void @kir_k("), "{ir}");
    let dispatch = radix_kir::DispatchRecord::new(&program, &printed).expect("dispatch record");
    super::validate_llvm_entries(
        &dispatch,
        "; define amdgpu_kernel void @fake()\ndefine amdgpu_kernel void @kir_k(ptr addrspace(1) %b0) {\n}\n",
    )
    .expect("commented fake definition ignored");
    for invalid in [
        "define void @kir_k() {}\n",
        "define amdgpu_kernel void @wrong() {}\n",
        "define amdgpu_kernel void @kir_k() {}\ndefine amdgpu_kernel void @kir_k() {}\n",
        "define amdgpu_kernel void @kir_k() {}\ndefine amdgpu_kernel void @extra() {}\n",
    ] {
        assert!(super::validate_llvm_entries(&dispatch, invalid).is_err());
    }
}

#[test]
fn direct_replay_returns_hsaco_and_maps_not_yet_refusal() {
    let target = Target::amdgcn_gfx942();
    let _emitter = enter();
    let printed =
        super::print_direct(&lane_add_program(), &target).expect("recorded direct reply prints");
    let Artifact::Bytes(hsaco) = &printed.artifact else {
        panic!("direct mode returns HSACO bytes");
    };
    assert!(hsaco.starts_with(b"\x7fELF"));
    assert_eq!(printed.stages.len(), 1);
    assert_eq!(printed.stages[0].entry, "kir_k");

    let refused = super::print_direct(&group_copy_program(), &target)
        .expect_err("direct mode refuses GroupId(Y)");
    match refused {
        PrintError::NotImplemented {
            ref feature,
            class: RefusalClass::NotYet,
            ..
        } => {
            assert!(feature.contains("GroupId(Y)"), "{refused}");
        }
        other => panic!("expected NotImplemented(NotYet), got {other:?}"),
    }
}

#[test]
fn hsaco_validation_rejects_non_elf_or_missing_entry() {
    let target = Target::amdgcn_gfx942();
    let program = lane_add_program();
    let _emitter = enter();
    let printed = super::print_direct(&program, &target).expect("recorded direct reply prints");
    let dispatch = radix_kir::DispatchRecord::new(&program, &printed).expect("dispatch record");
    assert!(super::validate_hsaco_entries(&dispatch, b"not an elf kir_k").is_err());
    assert!(super::validate_hsaco_entries(&dispatch, b"\x7fELF without symbol").is_err());
    assert!(super::validate_hsaco_entries(&dispatch, b"\x7fELF...kir_k...").is_ok());
}

#[test]
fn structured_refusals_map_to_expected_print_error_classes() {
    let target = Target::amdgcn_gfx942();
    let program = lane_add_program();

    let not_yet = super::refusal_to_print_error(
        &program,
        &target,
        super::protocol::InvokeError::Refusal(super::protocol::StructuredRefusal {
            category: "not_yet".to_owned(),
            issue: Some("radix-amd-lower_not_yet".to_owned()),
            shape: Some("GroupId(Y)".to_owned()),
            message: "program `t`: GroupId(Y) is not implemented".to_owned(),
        }),
    );
    assert_eq!(not_yet.class(), Some(RefusalClass::NotYet));
    assert!(
        not_yet
            .to_string()
            .contains("GroupId(Y) is not implemented")
    );

    let impossible = super::refusal_to_print_error(
        &program,
        &target,
        super::protocol::InvokeError::Refusal(super::protocol::StructuredRefusal {
            category: "unsupported".to_owned(),
            issue: Some("amd_unsupported".to_owned()),
            shape: Some("unsupported_op".to_owned()),
            message: "never supported".to_owned(),
        }),
    );
    assert_eq!(impossible.class(), Some(RefusalClass::Impossible));

    let toolchain = super::refusal_to_print_error(
        &program,
        &target,
        super::protocol::InvokeError::Refusal(super::protocol::StructuredRefusal {
            category: "toolchain".to_owned(),
            issue: Some("amd_toolchain_error".to_owned()),
            shape: Some("hsaco".to_owned()),
            message: "clang exited with status 1".to_owned(),
        }),
    );
    assert_eq!(toolchain.class(), Some(RefusalClass::Internal));
    assert!(
        toolchain
            .to_string()
            .contains("code object: clang exited with status 1")
    );

    let missing = super::refusal_to_print_error(
        &program,
        &target,
        super::protocol::InvokeError::MissingPlugin("no faber-emit-amd".to_owned()),
    );
    assert_eq!(missing.class(), Some(RefusalClass::NotYet));
}

#[cfg(unix)]
fn write_mock_plugin(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("faber-emit-amd");
    std::fs::write(&script, body).expect("write mock plugin");
    let mut perms = std::fs::metadata(&script).expect("metadata").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script, perms).expect("chmod");
    script
}

#[cfg(unix)]
#[test]
fn protocol_rejects_refusal_on_exit_zero_and_forwards_hsaco_device_libs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let caps = r#"{"protocol_version":1,"target":"amd","output_extension":"ll","input_tiers":["kir"],"schema_versions":{"kir":1},"kir_target":"amdgcn-gfx942"}"#;

    let refusal_on_zero = write_mock_plugin(
        dir.path(),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf 'unpublished\\n'\n\
             printf '%s\\n' '{{\"kind\":\"target_refusal\",\"category\":\"not_yet\",\"issue\":\"amd_not_yet\",\"shape\":\"mock_op\",\"message\":\"refused\"}}' >&2\n\
             exit 0\n"
        ),
    );
    let mut refusal_metrics = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at(
        &refusal_on_zero,
        "amdgcn-gfx942",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::DirectJson,
        1,
        &mut refusal_metrics,
    )
    .err()
    .expect("refusal on exit 0 must not publish stdout");
    assert!(matches!(err, super::protocol::InvokeError::Refusal(r) if r.category == "not_yet"));
    assert_eq!(refusal_metrics.capability_processes, 1);
    assert_eq!(refusal_metrics.emit_processes, 1);

    let malformed_on_zero = write_mock_plugin(
        dir.path(),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf 'unpublished\\n'\n\
             printf '%s\\n' '{{\"kind\":\"target_refusal\"}}' >&2\n\
             exit 0\n"
        ),
    );
    let mut malformed_metrics = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at(
        &malformed_on_zero,
        "amdgcn-gfx942",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::LlvmJson,
        1,
        &mut malformed_metrics,
    )
    .err()
    .expect("malformed refusal on exit 0 must not publish stdout");
    assert!(matches!(err, super::protocol::InvokeError::Other(_)));
    assert_eq!(malformed_metrics.capability_processes, 1);
    assert_eq!(malformed_metrics.emit_processes, 1);

    let hsaco_echo = write_mock_plugin(
        dir.path(),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf '%s' \"$*\"\n"
        ),
    );
    let libs = Path::new("/opt/rocm/amdgcn/bitcode");
    let mut hsaco_metrics = crate::receipt::KirEmitterMetrics::default();
    let args = super::protocol::invoke_at(
        &hsaco_echo,
        "amdgcn-gfx942",
        "+++ sexp kir\n(kir)\n".to_owned(),
        super::protocol::Mode::HsacoJson {
            device_libs: Some(libs),
        },
        1,
        &mut hsaco_metrics,
    )
    .expect("hsaco invocation succeeds");
    assert_eq!(
        args,
        "emit --hsaco --json --amd-device-libs /opt/rocm/amdgcn/bitcode"
    );
    assert_eq!(hsaco_metrics.capability_processes, 1);
    assert_eq!(hsaco_metrics.emit_processes, 1);
    assert_eq!(hsaco_metrics.emit_batch_sizes.get(&1), Some(&1));
}
