//! End-to-end KIR lowering, cross-target printing, and CPU/Metal execution for
//! declared distributed sums (`MirFilumForm::Declared` / `CollectionKernelPlan::DistributedSum`),
//! plus `faber debug device-kernels` coverage for `summa-proof.fab` and the
//! original declared-sum corpus cells (`corpus/reference/concept/summa/`).

use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};

const DIRECT_AND_TAIL_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel declared_sum_direct(tensor<f32, [4]> a, mut tensor<f32, [1]> out) → void {
    let f32 total ← reduce via sum from a at [i] let s {
        return s * 1.5
    }
    out[0] ← total
}

@ public
kernel declared_sum_tail(tensor<f32, [4]> a, mut tensor<f32, [2]> out) → void {
    let f32 total ← reduce via sum from a at [i] let s {
        return s * 1.5
    }
    let f32 alias ← total
    out[0] ← alias * 2.0
    out[1] ← alias + 1.0
}

@ public
kernel declared_sum_return(tensor<f32, [4]> a) → f32 {
    return reduce via sum from a at [i] let s {
        return s * 1.5
    }
}

main {
    let list<f32> values ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4]> a ← values ↦ tensor<f32, [4]>
    mut tensor<f32, [1]> direct_out ← [0.0] ↦ tensor<f32, [1]>
    mut tensor<f32, [2]> tail_out ← [0.0, 0.0] ↦ tensor<f32, [2]>
    declared_sum_direct(a, mut direct_out)
    declared_sum_tail(a, mut tail_out)
    let f32 ret ← declared_sum_return(a)

    let bool direct_ok ← (direct_out[[0]] - 15.0).abs() ≺ 0.001
    let bool tail0_ok ← (tail_out[[0]] - 30.0).abs() ≺ 0.001
    let bool tail1_ok ← (tail_out[[1]] - 16.0).abs() ≺ 0.001
    let bool ret_ok ← (ret - 15.0).abs() ≺ 0.001
    if direct_ok and tail0_ok and tail1_ok and ret_ok {
        print "ok"
    } else {
        print "fail"
    }
}
"#;

fn run_faber(args: &[&str], file: &Path) -> Output {
    let home = tempfile::tempdir().unwrap();
    let cuda_fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cuda-emitter");
    let amd_fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/amd-emitter");
    let metal_fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/metal-emitter");
    let path = std::env::var_os("PATH").unwrap_or_default();
    Command::new(crate::support::faber_bin::faber_bin())
        .env("HOME", home.path())
        .env(
            "PATH",
            std::env::join_paths(
                [metal_fixture, cuda_fixture, amd_fixture]
                    .into_iter()
                    .chain(std::env::split_paths(&path)),
            )
            .unwrap(),
        )
        .args(args)
        .arg(file)
        .stdin(Stdio::null())
        .output()
        .expect("run faber")
}

/// The original declared distributed-sum corpus cells.
const ORIGINAL_SUMMA_CELLS: [&str; 3] = ["filum.fab", "filum-rank2.fab", "summa-en.fab"];

/// The entry of the first device kernel the dump states.
fn first_kernel_entry(dump: &str) -> &str {
    dump.lines()
        .find_map(|line| line.strip_prefix("kernel "))
        .map(str::trim)
        .unwrap_or_else(|| panic!("no device kernel stated in:\n{dump}"))
}

fn target_section<'a>(dump: &'a str, target_id: &str) -> &'a str {
    let marker = format!("target {target_id}\n");
    let start = dump
        .find(&marker)
        .unwrap_or_else(|| panic!("missing `{target_id}` section in:\n{dump}"));
    let rest = &dump[start + marker.len()..];
    match rest.find("\ntarget ") {
        Some(end) => &rest[..end],
        None => rest,
    }
}

#[test]
fn declared_distributed_sum_direct_and_tail_lower_across_targets() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let file = dir.path().join("declared_sum.fab");
    fs::write(&file, DIRECT_AND_TAIL_SOURCE).expect("write source");

    let output = run_faber(&["debug", "device-kernels"], &file);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "debug device-kernels failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert!(
        !stdout.contains("distributed sum` is not lowered"),
        "DistributedSum must not be refused:\n{stdout}"
    );
    for (target, printer_compiled) in [
        ("metal", cfg!(feature = "mir-metal")),
        ("nvptx-sm80", cfg!(feature = "device")),
        ("amdgcn-gfx942", cfg!(feature = "kir-amdgcn")),
        ("wgsl", false),
        ("cranelift", cfg!(feature = "mir-clif")),
    ] {
        let section = target_section(&stdout, target);
        assert!(
            !section.contains("KIR refused"),
            "{target} refused a declared sum kernel:\n{section}"
        );
        if printer_compiled {
            assert!(
                !section.contains(&format!("printer refused {target}")),
                "{target} printer refused a declared sum kernel:\n{section}"
            );
        }
        assert!(
            section.contains("grid_reduced"),
            "{target} tail kernel should lower through grid_reduced scratch:\n{section}"
        );
    }
}

#[test]
fn declared_distributed_sum_direct_and_tail_run_on_cpu() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let file = dir.path().join("declared_sum.fab");
    fs::write(&file, DIRECT_AND_TAIL_SOURCE).expect("write source");

    let output = run_faber(&["run", "--target", "clif-jit", "--device", "cpu"], &file);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "CPU run failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert_eq!(stdout.trim(), "ok", "stderr={stderr}");
}

#[cfg(target_os = "macos")]
#[test]
fn declared_distributed_sum_direct_and_tail_run_on_metal() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let file = dir.path().join("declared_sum.fab");
    fs::write(&file, DIRECT_AND_TAIL_SOURCE).expect("write source");

    let output = run_faber(&["run", "--device", "metal"], &file);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.lines().any(|line| line.starts_with("error[E0477]")) {
        assert!(
            std::env::var_os("FABER_REQUIRE_METAL").is_none(),
            "FABER_REQUIRE_METAL is set but Metal was unavailable:\n{stderr}"
        );
        return;
    }
    assert!(
        output.status.success(),
        "Metal run failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert_eq!(stdout.trim(), "ok", "stderr={stderr}");
}

#[test]
fn original_summa_cells_lower_and_print_across_targets() {
    for cell in ORIGINAL_SUMMA_CELLS {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference/concept/summa")
            .join(cell);
        let output = run_faber(&["debug", "device-kernels"], &path);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "debug device-kernels failed on {cell}:\nstdout={stdout}\nstderr={stderr}"
        );
        assert!(
            !stdout.contains("distributed sum` is not lowered"),
            "{cell} must not refuse its declared distributed sum:\n{stdout}"
        );
        let entry = first_kernel_entry(&stdout);
        for (target, printer_compiled) in [
            ("metal", cfg!(feature = "mir-metal")),
            ("nvptx-sm80", cfg!(feature = "device")),
            ("amdgcn-gfx942", cfg!(feature = "kir-amdgcn")),
            ("wgsl", false),
            ("cranelift", cfg!(feature = "mir-clif")),
        ] {
            let section = target_section(&stdout, target);
            assert!(
                section.contains(&format!("kernel {entry}\n")),
                "{cell} `{entry}` should reach {target} as a device unit:\n{section}"
            );
            assert!(
                !section.contains("KIR refused"),
                "{cell} `{entry}` was refused on {target}:\n{section}"
            );
            if printer_compiled {
                assert!(
                    !section.contains(&format!("printer refused {target}")),
                    "{target} printer refused {cell} `{entry}`:\n{section}"
                );
            }
        }
        // The Cranelift printer renames each stage to `kir_<stage>`, so a
        // grid reduction prints `launch kir_<entry>_partials` for stage one
        // and `launch kir_<entry>_combine` for stage two, above the CLIF text.
        let clif = target_section(&stdout, "cranelift");
        assert!(
            clif.contains("; Generated from KIR by the Cranelift printer. Do not edit."),
            "{cell} should print the Cranelift artifact header:\n{clif}"
        );
        let partials = format!("launch kir_{entry}_partials");
        let launch = clif
            .lines()
            .find(|line| line.starts_with(&partials))
            .unwrap_or_else(|| panic!("{cell} should launch `{partials}` on cranelift:\n{clif}"));
        assert!(
            launch.contains("workgroup="),
            "{cell} cranelift launch for `{entry}` should state its workgroup:\n{launch}"
        );
        assert!(
            clif.lines()
                .any(|line| line.starts_with(&format!("launch kir_{entry}_combine"))),
            "{cell} should launch the second grid stage on cranelift:\n{clif}"
        );
    }
}

#[test]
fn debug_device_kernels_routes_tree_reduction_summa_proof() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/kernel/cuda/summa-proof.fab");
    let output = run_faber(&["debug", "device-kernels"], &path);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "debug device-kernels failed:\nstdout={stdout}\nstderr={stderr}"
    );
    for target in ["metal", "nvptx-sm80", "amdgcn-gfx942", "cranelift"] {
        let section = target_section(&stdout, target);
        assert!(
            !section.contains("KIR refused"),
            "{target} should route TreeReduction through lower_tensor_kernel:\n{section}"
        );
    }
}
