//! The inspection command compiles only; it must not run the program's main.
use std::process::Command;

fn inspect(path: &std::path::Path) -> std::process::Output {
    let amd_fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/amd-emitter");
    let metal_fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/metal-emitter");
    let path_env = std::env::var_os("PATH").unwrap_or_default();
    let mut command = Command::new(crate::support::faber_bin::faber_bin());
    command
        .env(
            "PATH",
            std::env::join_paths(
                [metal_fixture, amd_fixture]
                    .into_iter()
                    .chain(std::env::split_paths(&path_env)),
            )
            .unwrap(),
        )
        .args(["debug", "device-kernels"])
        .arg(path);
    command.output().expect("inspect process")
}

#[test]
fn source_without_kernels_is_reported_without_running_main() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("main.fab");
    std::fs::write(&file, "main { print 12345 }\n").unwrap();
    let result = inspect(&file);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        String::from_utf8(result.stdout).unwrap(),
        "no device kernels\n"
    );
}

#[test]
fn every_target_and_kir_launch_is_visible() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("main.fab");
    std::fs::write(
        &file,
        r#"
@ public
kernel fill(mut tf32[4] out) {
    for from out at [i] thread lane let ? {
        out[[i]] ← 2.0
    }
}
main {
    mut tf32[4] out ← tf32[4] {}
    fill(mut out)
    print out
}
"#,
    )
    .unwrap();
    let result = inspect(&file);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    for target in radix_kir::Target::builtins() {
        assert!(text.contains(&format!("target {}\n", target.id)), "{text}");
    }
    assert!(text.contains("program k0 target="), "{text}");
    assert!(text.contains("launch "), "{text}");
    assert!(text.contains("workgroup=["), "{text}");
    #[cfg(feature = "mir-metal")]
    assert!(text.contains("kernel void"), "{text}");
    let repeated = inspect(&file);
    assert_eq!(
        text,
        String::from_utf8(repeated.stdout).unwrap(),
        "stable output"
    );
}

/// Row kernels lower through the constructor's own emitted body and
/// signature to KIR class programs that print for every GPU target: no row
/// kernel is refused on Metal, NVPTX or AMDGCN, and each names its buffers by
/// MIR binding.
#[cfg(feature = "kir-amdgcn")]
#[test]
fn row_kernels_lower_to_kir_classes_that_print_on_every_gpu_target() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/row-norm-literal-shape/rms-layer-softmax-at-literal-shapes/main.fab",
    );
    let result = inspect(&path);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    for target in ["metal", "nvptx-sm80", "amdgcn-gfx942"] {
        let section = text
            .split("target ")
            .find(|s| s.starts_with(&format!("{target}\n")))
            .unwrap_or_else(|| panic!("no {target} section"));
        let narrow = section.matches(".narrow target=").count();
        let standard = section.matches(".standard target=").count();
        assert!(
            narrow >= 10 && narrow == standard,
            "{target}: {narrow} narrow, {standard} standard"
        );
        assert!(
            !section.contains(&format!("printer refused {target}")),
            "{section}"
        );
        assert!(section.contains("param buffer b0: f32 read"), "{target}");
        assert!(section.contains("param range rows"), "{target}");
    }
}

/// A computed prefix, a transpose and a pointwise tail are three staged
/// launches, so inspection shows the three kernels the run route launches
/// instead of one fused transpose plan refused by the lane lowering.
#[test]
fn staged_transpose_body_prints_three_kernels_with_no_refusal() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("main.fab");
    std::fs::write(
        &file,
        r#"
@ public
kernel staged(tensor<f32, [2, 3]> a, tensor<f32, [2, 3]> b, mut tensor<f32, [3, 2]> o) → void {
    let _ t ← a ⊙ b
    let _ f ← t.transpose()
    o ⇇ f ⊙ f
}
main {
    let list<f32> av ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let list<f32> bv ← [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    let tensor<f32, [2, 3]> a ← av ↦ tensor<f32, [2, 3]>
    let tensor<f32, [2, 3]> b ← bv ↦ tensor<f32, [2, 3]>
    mut tensor<f32, [3, 2]> o ← tf32[3, 2] {}
    staged(a, b, mut o)
    print o[[0, 0]]
}
"#,
    )
    .unwrap();
    let result = inspect(&file);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(!text.contains("KIR refused"), "{text}");
    for target in radix_kir::Target::builtins() {
        let section = text
            .split("target ")
            .find(|section| section.starts_with(&format!("{}\n", target.id)))
            .unwrap_or_else(|| panic!("no {} section in {text}", target.id));
        assert_eq!(
            section
                .lines()
                .filter(|line| line.starts_with("kernel ") && !line.starts_with("kernel void"))
                .count(),
            3,
            "{} stages: {section}",
            target.id
        );
        #[cfg(feature = "mir-metal")]
        if target.id.to_string() == "metal" {
            assert_eq!(section.matches("kernel void").count(), 3, "{section}");
            assert!(!section.contains("printer refused"), "{section}");
            // Printed programs follow the same order as the three staged units.
            // The middle unit is the tiled transpose, not either pointwise pass.
            let transpose = section.split("kernel void").nth(2).unwrap();
            assert!(
                transpose.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"),
                "{transpose}"
            );
        }
    }
}
