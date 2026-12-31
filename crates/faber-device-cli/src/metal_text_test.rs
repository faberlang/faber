use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticId};
use std::fs;
use std::path::PathBuf;

fn test_temp_dir(name: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("faber-{name}-"))
        .tempdir()
        .expect("temp dir")
}

fn diagnostic_has_id(diag: &Diagnostic, id: DiagnosticId) -> bool {
    diag.diagnostic_id == Some(id)
}

#[cfg(feature = "mir-metal")]
const EMIT_METAL_KERNEL_MODULE: &str = r#"+++
locale = "en"
+++

@ kernel
@ public
fn square<size M, size N>(tensor<f32, [M, N]> x) → tensor<f32, [M, N]> {
    return x ⊙ x
}
"#;

#[cfg(feature = "mir-metal")]
const EMIT_METAL_HOST_CONSUMER: &str = r#"+++
locale = "en"
+++

import from "./nn" nn

fn main() → void {
    let _ x ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
    let _ r ← nn.square(x)
    print "ok"
}
"#;

/// SGR-U2: `emit -t metal-text` on a `.fab` entry takes the merged-consumer
/// lane — the same source the build branch compiles — instead of
/// `radix-program::emit`, whose artifact plan has no `MirMetal` arm and reports
/// the input as `package_target_unsupported`. The imported kernel prints as KIR
/// Metal text, the form a Metal session compiles.
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_entry_emits_imported_kernel_msl() {
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
    let dir = test_temp_dir("emit-metal-text");
    fs::create_dir_all(dir.path().join("src")).expect("src");
    fs::write(dir.path().join("src/nn.fab"), EMIT_METAL_KERNEL_MODULE).expect("kernel module");
    fs::write(dir.path().join("src/main.fab"), EMIT_METAL_HOST_CONSUMER).expect("host consumer");
    fs::write(
        dir.path().join("faber.toml"),
        r#"
[package]
name = "emit-metal-text"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("manifest");
    let entry = dir.path().join("src/main.fab");

    assert!(crate::package::use_package_compiler(
        Target::MirMetal,
        &entry,
        false
    ));
    let (config, _) =
        crate::package::config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let code = super::compile_package_metal_text(&config, &entry).expect("metal-text emit");
    assert!(
        code.contains("kernel void"),
        "expected emitted MSL kernels, got:\n{code}"
    );
}

#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_output_populates_gpu_reflection_json() {
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
    let dir = test_temp_dir("emit-metal-reflection");
    fs::create_dir_all(dir.path().join("src")).expect("src");
    fs::write(dir.path().join("src/nn.fab"), EMIT_METAL_KERNEL_MODULE).expect("kernel module");
    fs::write(dir.path().join("src/main.fab"), EMIT_METAL_HOST_CONSUMER).expect("host consumer");
    fs::write(
        dir.path().join("faber.toml"),
        r#"
[package]
name = "emit-metal-reflection"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("manifest");
    let entry = dir.path().join("src/main.fab");

    let (config, _) =
        crate::package::config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let output = super::compile_package_metal_text_output(&config, &entry)
        .expect("metal-text output with reflection");
    assert!(
        output.code.contains("kernel void"),
        "expected emitted MSL kernels, got:\n{}",
        output.code
    );
    let reflection = output
        .reflection
        .as_ref()
        .expect("metal-text output must attach GPU reflection metadata");
    assert!(
        !reflection.kernels.is_empty(),
        "expected at least one reflected kernel"
    );
    let json = radix::services::output_reflection_json(&radix::Output::MetalText(output))
        .expect("serialize GPU reflection JSON")
        .expect("metal-text output must produce GPU reflection JSON");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid GPU reflection JSON");
    assert_eq!(parsed["schema_version"], 1);
    assert_eq!(parsed["target"], "metal");
    let kernels = parsed["kernels"].as_array().expect("kernels array");
    assert!(!kernels.is_empty(), "expected reflected kernels: {json}");
    assert!(
        kernels[0]["entry_name"]
            .as_str()
            .is_some_and(|name| !name.is_empty()),
        "expected non-empty entry_name: {json}"
    );
    assert!(
        kernels[0]["resources"]
            .as_array()
            .is_some_and(|resources| !resources.is_empty()),
        "expected reflected kernel resources: {json}"
    );
}

/// Write a one-file package whose `main.fab` is `source`; return its entry and
/// the temp dir that must outlive it.
#[cfg(feature = "mir-metal")]
fn metal_kernel_package(name: &str, source: &str) -> (PathBuf, impl Sized) {
    let dir = test_temp_dir(name);
    fs::create_dir_all(dir.path().join("src")).expect("src");
    fs::write(dir.path().join("src/main.fab"), source).expect("entry");
    fs::write(
        dir.path().join("faber.toml"),
        format!(
            r#"
[package]
name = "{name}"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#
        ),
    )
    .expect("manifest");
    (dir.path().join("src/main.fab"), dir)
}

/// `faber emit -t metal-text` on a package takes the package lane, which never
/// ran the per-target kernel requirement rows. A `u32` expression with a wide
/// intermediate reached the Metal emitter and was multiplied in a 32-bit
/// `uint` (a silent wrap); the row's refusal now stops it by name. (A narrow
/// intermediate that fits the signed 64-bit carrier is carried and emitted;
/// this `u32` product of up to 64 bits does not fit it.)
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_refuses_a_narrow_expression_with_a_wide_intermediate() {
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
    let (entry, _dir) = metal_kernel_package(
        "emit-metal-wide-intermediate",
        "+++\nlocale = \"en\"\n+++\n@ kernel
@ public
fn k_wide(tensor<u32, [8]> a, tensor<u32, [8]> b, mut tensor<u32, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← (x * b[[i]]) / 4294967296
    }
}
main {}
",
    );
    let (config, _) =
        crate::package::config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let diagnostics = super::compile_package_metal_text(&config, &entry)
        .expect_err("a narrow-typed wide intermediate must not emit");
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic_has_id(diagnostic, DiagnosticId::KernelTargetRequirementsNotMet)
        }),
        "{diagnostics:?}"
    );
}

/// The refusal is the row's, not a blanket 64-bit ban: an `i64` kernel whose
/// intermediate is its own 64-bit type is admitted and emitted in `long`.
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_still_emits_a_native_64_bit_kernel() {
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
    let (entry, _dir) = metal_kernel_package(
        "emit-metal-native-i64",
        "+++\nlocale = \"en\"\n+++\n@ kernel
@ public
fn k_sum(tensor<i64, [8]> a, tensor<i64, [8]> b, mut tensor<i64, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← (x ∧ 4294967295) + (b[[i]] ∧ 4294967295)
    }
}
main {}
",
    );
    let (config, _) =
        crate::package::config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let code = super::compile_package_metal_text(&config, &entry).expect("an i64 kernel emits");
    assert!(
        code.contains("device const long* b_b0 [[buffer(0)]]"),
        "the KIR Metal text carries the i64 buffer in `long`:\n{code}"
    );
}

/// The emit command carries no argument vector, so its lowering plans the CLI
/// surface check-only: a required `@ operand` receives its typed stand-in
/// instead of refusing `package_mir_cli_surface_unsupported` before any kernel
/// text prints. The kernels' Metal is the run's: the operand feeds host loop
/// counts, never the kernel bodies.
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_cli_operand_entry_emits_kernel_msl() {
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
    let (entry, _dir) = metal_kernel_package(
        "emit-metal-cli-operand",
        "+++\nlocale = \"en\"\n+++\n@ kernel
@ public
fn k_scale(tensor<f32, [4]> a, mut tensor<f32, [4]> t) → void {
    for from a at [i] thread lane let x {
        t[[i]] ← x + x
    }
}

@ cli { name = \"emit-metal-cli-operand\" }
@ operand { type = int, binding = n }
main args args {
    let signed n ← args.n
    mut tensor<f32, [4]> t ← tf32[4] {}
    let tensor<f32, [4]> a ← tf32[4] {}
    do device {
        for range 0 ‥ n let step {
            k_scale(a, mut t)
        }
    }
    catch err {
        print \"failed\"
    }
}
",
    );
    let (config, _) =
        crate::package::config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let code = super::compile_package_metal_text(&config, &entry).expect("metal-text emit");
    assert!(
        code.contains("kernel void"),
        "expected the CLI operand entry's MSL kernels, got:\n{code}"
    );
}

#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_admits_static_ranged_u8_kernels() {
    let (entry, _dir) = metal_kernel_package(
        "emit-metal-ranged-u8",
        "+++ toml
locale = \"en\"

+++ faber
@ public
kernel k_ranged<size N>(tensor<u32, [N]> a, mut tensor<u32, [N]> sat_out, mut tensor<u32, [N]> wrap_out) → void {
    for from a at [i] thread lane let v {
        let saturating<u8, 10 … 240> s ← (v ↦ i32 ⊥ 0) ↦ saturating<u8, 10 … 240>
        let wrapping<u8, 10 … 240> w ← (v ↦ i32 ⊥ 0) ↦ wrapping<u8, 10 … 240>
        sat_out[[i]] ← (s ↦ u8) ↦ u32
        wrap_out[[i]] ← (w ↦ u8) ↦ u32
    }
}
main {
    let tu32[4] a ← tu32[4] {}
    mut tu32[4] sat_out ← tu32[4] {}
    mut tu32[4] wrap_out ← tu32[4] {}
    do device { k_ranged<size 4>(a, mut sat_out, mut wrap_out) }
}
",
    );
    let (config, _) =
        crate::package::config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    match super::compile_package_metal_text(&config, &entry) {
        Ok(code) => {
            assert!(
                code.contains("kernel void") && code.contains("10") && code.contains("240"),
                "expected MSL kernel with ranged bounds 10 and 240, got:\n{code}"
            );
        }
        Err(diagnostics) => {
            // `faber` unit tests do not link an in-process Metal printer, so
            // without a recorded replay reply emission must get all the way past
            // the ranged-int gate and KIR lowering before stopping at the printer.
            assert!(
                !diagnostics.iter().any(|diagnostic| {
                    diagnostic.args.iter().any(|arg| {
                        arg.name == "issue"
                            && arg.value == "ranged_policy_target_unsupported_not_yet"
                    })
                }),
                "static ranged u8 kernel must not be refused by the ranged-int target gate: {diagnostics:?}"
            );
            assert!(
                diagnostics.iter().any(|diagnostic| {
                    diagnostic_has_id(diagnostic, DiagnosticId::DeviceUnsupported)
                        && diagnostic.message.contains("without its KIR printer")
                }),
                "expected only the missing KIR printer refusal in unit tests without a Metal emitter: {diagnostics:?}"
            );
        }
    }
}
