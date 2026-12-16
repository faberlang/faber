//! Physical-device proof for cross-package reverse-mode AD.
//!
//! A temporary multi-package fixture mirrors `corpus/product/cross-package-ad`:
//! the caller package's host `@ radix backward` primal (`mlp_loss`) calls
//! exported AIR layers (`linear`, `gelu_layer`) from a dependency package
//! (`layers:nn`), and its `main` also calls one trivial exact `@ public
//! kernel` — without a kernel the device session refuses the package
//! (`E_DEVICE_NONE_ADMITTED`). The proof has four halves:
//!
//! - an import-free twin package computes the primal and gradient lines
//!   through the CLIF JIT host tensor route (the oracle; never skipped);
//! - a CPU device session run of the fixture must print those lines plus the
//!   kernel's exact sum (never skipped);
//! - a Metal device session run must print exactly the CPU session's lines,
//!   with a Metal receipt (skipped without a Metal device);
//! - a CUDA device session run must print exactly the CPU session's lines,
//!   with a CUDA receipt (skipped without a CUDA device;
//!   `FABER_REQUIRE_CUDA` turns that skip into a failure when set). The
//!   `verify:cuda` workflow runs this test with CUDA required.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use crate::package::test_support::test_temp_dir;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

/// Sum of `[1..6]` copied by the kernel: exact on every device.
const KERNEL_SUM_LINE: &str = "21.0";

const LAYERS_NN: &str = r#"+++
locale = "en"

+++
@ public
@ radix { lane = "air" }
fn linear(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b) → tensor<f32, [2, 3]> {
    return (x ⋅ w).added_bias(b)
}

@ public
@ radix { lane = "air" }
fn gelu_layer(tensor<f32, [2, 3]> h) → tensor<f32, [2, 3]> {
    return h.gelu()
}
"#;

const CALLER: &str = r#"+++
locale = "en"
+++
import from "layers:nn" nn


@ public
kernel copy_into(tensor<f32, [6]> a, mut tensor<f32, [6]> out) → void {
    out ⇇ a
}

fn total(tensor<f32, [6]> t) → f32 {
    mut f32 sum ← 0.0

    for exclusive 6 let i {
        sum ← sum + t[[i]]
    }

    return sum
}

@ radix { lane = "air" }
@ radix backward "mlp_backward"
fn mlp_loss(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b, tensor<f32, [2, 3]> target) → f32 {
    let _ h ← nn.linear(x, w, b)
    let _ act ← nn.gelu_layer(h)
    let _ diff ← act - target
    return (diff ⊙ diff).mean()
}

main {
    let list<f32> x_data ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> w_data ← [0.5, -0.5, 1.0, 0.25, 0.5, -0.25]
    let list<f32> b_data ← [0.1, 0.2, 0.3]
    let list<f32> t_data ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x ← x_data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w ← w_data ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b ← b_data ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> target ← t_data ↦ tensor<f32, [2, 3]>
    print mlp_loss(x, w, b, target)
    let _ gs ← mlp_backward(x, w, b, target, null, 1.0)
    print gs[0] ↦ list<f32>
    print gs[1] ↦ list<f32>
    print gs[2] ↦ list<f32>

    let list<f32> kd ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tensor<f32, [6]> k_in ← kd ↦ tensor<f32, [6]>
    mut tensor<f32, [6]> k_out ← tensor<f32, [6]> {}
    copy_into(k_in, mut k_out)
    print total(k_out)
}
"#;

/// The same primal and companion with the layers inlined: no imports, no
/// kernel, so the CLIF JIT host tensor route computes the oracle lines.
const ORACLE: &str = r#"+++
locale = "en"
+++

@ radix { lane = "air" }
@ radix backward "mlp_backward"
fn mlp_loss(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b, tensor<f32, [2, 3]> target) → f32 {
    let _ h ← (x ⋅ w).added_bias(b)
    let _ act ← h.gelu()
    let _ diff ← act - target
    return (diff ⊙ diff).mean()
}

main {
    let list<f32> x_data ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> w_data ← [0.5, -0.5, 1.0, 0.25, 0.5, -0.25]
    let list<f32> b_data ← [0.1, 0.2, 0.3]
    let list<f32> t_data ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x ← x_data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w ← w_data ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b ← b_data ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> target ← t_data ↦ tensor<f32, [2, 3]>
    print mlp_loss(x, w, b, target)
    let _ gs ← mlp_backward(x, w, b, target, null, 1.0)
    print gs[0] ↦ list<f32>
    print gs[1] ↦ list<f32>
    print gs[2] ↦ list<f32>
}
"#;

fn write_en_library_package(lib_root: &Path, name: &str, module: &str, source: &str) {
    let pkg_root = lib_root.join(name);
    std::fs::create_dir_all(pkg_root.join("src")).expect("create library src");
    std::fs::write(
        pkg_root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
             [library]\nprovider = \"{name}\"\n\n\
             [paths]\nsource = \"src\"\n\n\
             [build]\nkind = \"lib\"\ntarget = \"clif\"\ntargets = [\"clif\"]\n\n\
             [reader]\nlocale = \"en\"\n"
        ),
    )
    .expect("write library manifest");
    std::fs::write(pkg_root.join("src").join(format!("{module}.fab")), source)
        .expect("write library module");
}

fn write_en_bin_package(app_root: &Path, name: &str, source: &str) -> PathBuf {
    std::fs::create_dir_all(app_root.join("src")).expect("create bin src");
    std::fs::write(
        app_root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
             [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
             [build]\ntarget = \"clif\"\nkind = \"bin\"\n\n\
             [reader]\nlocale = \"en\"\n"
        ),
    )
    .expect("write bin manifest");
    let entry = app_root.join("src/main.fab");
    std::fs::write(&entry, source).expect("write bin entry");
    entry
}

/// The CLIF JIT host tensor route of the import-free twin: the oracle lines.
fn run_oracle(entry: &Path) -> Vec<String> {
    let mut req = request(entry, ClifTestTarget::Host, &[]);
    req.host_kernels = true;
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "oracle run failed: diagnostics={:?}\nstderr={}",
        run.pre_exec_diagnostics, run.stderr
    );
    run.stdout_lines
}

/// Probe enumeration and driver open directly, rather than treating a failed
/// package run as evidence that no hardware is available.
fn have_metal() -> bool {
    let mut registry = system_device_registry();
    DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("metal").expect("metal spelling"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok()
}

/// Whether a CUDA device opens; with `FABER_REQUIRE_CUDA` set, a missing
/// device is a failure instead of a skip.
fn have_cuda() -> bool {
    let mut registry = system_device_registry();
    let open = DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("cuda").expect("cuda spelling"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok();
    assert!(
        open || std::env::var_os("FABER_REQUIRE_CUDA").is_none(),
        "FABER_REQUIRE_CUDA is set but no CUDA device was enumerated"
    );
    open
}

#[test]
fn cross_package_ad_matches_the_oracle_on_device_sessions() {
    let dir = test_temp_dir("cross-package-ad-hw");
    let lib_root = dir.join("libhome");
    write_en_library_package(&lib_root, "layers", "nn", LAYERS_NN);
    let entry = write_en_bin_package(&dir.join("app"), "cross-pkg-ad-hw", CALLER);
    let oracle_entry = write_en_bin_package(&dir.join("oracle"), "mlp-oracle", ORACLE);

    let mut expected = run_oracle(&oracle_entry);
    assert_eq!(
        expected.len(),
        4,
        "the oracle prints the primal loss and three gradients: {expected:?}"
    );
    expected.push(KERNEL_SUM_LINE.to_owned());

    let mut cpu_req = request(&entry, ClifTestTarget::Cpu, &[]);
    cpu_req.library_home = Some(lib_root.clone());
    let cpu_run = run_package(cpu_req);
    assert_eq!(
        cpu_run.exit_status, 0,
        "cross-package AD CPU device session run failed: diagnostics={:?}\nstderr={}",
        cpu_run.pre_exec_diagnostics, cpu_run.stderr
    );
    let cpu_receipt = cpu_run
        .receipt
        .as_deref()
        .expect("the fixture declares a kernel, so the CPU session admits it");
    assert!(
        cpu_receipt.starts_with("device: selected backend `cpu`"),
        "the run carries its CPU receipt: {cpu_receipt}"
    );
    assert_eq!(cpu_run.stdout_lines, expected, "CPU device session output");

    if have_metal() {
        let mut metal_req = request(&entry, ClifTestTarget::Metal, &[]);
        metal_req.library_home = Some(lib_root.clone());
        let metal_run = run_package(metal_req);
        assert_eq!(
            metal_run.exit_status, 0,
            "Metal device session run failed: diagnostics={:?}\nstderr={}",
            metal_run.pre_exec_diagnostics, metal_run.stderr
        );
        let receipt = metal_run
            .receipt
            .as_deref()
            .expect("the run carries its Metal receipt");
        assert!(
            receipt.starts_with("device: selected backend `metal`"),
            "the run carries its Metal receipt: {receipt}"
        );
        assert_eq!(
            metal_run.stdout_lines, cpu_run.stdout_lines,
            "Metal device session output"
        );
    } else {
        eprintln!("no Metal device: skipped");
    }

    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let mut cuda_req = request(&entry, ClifTestTarget::Cuda, &[]);
    cuda_req.library_home = Some(lib_root);
    let cuda_run = run_package(cuda_req);
    assert_eq!(
        cuda_run.exit_status, 0,
        "CUDA device session run failed: diagnostics={:?}\nstderr={}",
        cuda_run.pre_exec_diagnostics, cuda_run.stderr
    );
    let receipt = cuda_run
        .receipt
        .as_deref()
        .expect("the run carries its CUDA receipt");
    assert!(
        receipt.starts_with("device: selected backend `cuda`"),
        "the run carries its CUDA receipt: {receipt}"
    );
    assert_eq!(
        cuda_run.stdout_lines, cpu_run.stdout_lines,
        "CUDA device session output"
    );
}
