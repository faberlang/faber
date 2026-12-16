//! A lane kernel whose domain identity is carried by lowering
//! builds and runs on Metal when it is called from a function in its own
//! module, and with two `mut` outputs over a domain it only reads. Both are
//! generic over their extents, as the gradus device mel kernels are. Skips
//! without a Metal device.

use super::lane_copy_hw_test::run_on_metal;

fn run(name: &str, source: &str) -> Option<Vec<String>> {
    let root =
        std::env::temp_dir().join(format!("faber-lane-domain-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("temp directory");
    let entry = root.join("main.fab");
    std::fs::write(&entry, source).expect("write source");
    run_on_metal(&entry, &[]).map(|(stdout, _)| stdout)
}

/// Two lane kernels and the function that chains them share a module.
const SAME_MODULE_CALLER: &str = r"@ kernel
@ public
fn bump<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let x {
        dst[[i]] ← x + 1.0
    }
}

@ kernel
@ public
fn twice<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let x {
        dst[[i]] ← x * 2.0
    }
}

fn orchestrate(tensor<f32, [8]> src) → tensor<f32, [8]> {
    mut tensor<f32, [8]> mid ← tf32[8] {}
    mut tensor<f32, [8]> out ← tf32[8] {}
    bump(src, mut mid)
    twice(mid, mut out)
    return out
}

main {
    let tensor<f32, [8]> src ← tf32[8] {}
    let tensor<f32, [8]> out ← orchestrate(src)
    print out[[3]]
}
";

#[test]
fn a_lane_kernel_called_from_its_own_module_runs_on_metal() {
    let Some(out) = run("same-module", SAME_MODULE_CALLER) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(out, ["2.0"]);
}

/// The cos and sin tables of the STT mel front end as one kernel.
const TWO_MUT_OUTPUTS: &str = r"@ kernel
@ public
fn dft_basis<size K, size B>(tensor<f32, [K, B]> bdom, mut tensor<f32, [K, B]> bc, mut tensor<f32, [K, B]> bs) → void {
    for from bdom at [j, b] thread lane let e {
        let i32 r ← (j * b) % 400
        let f32 ang ← 6.283185307179586 * (r ↦ f32) / 400.0
        bc[[j, b]] ← bdom[[j, b]] + ang.cos()
        bs[[j, b]] ← bdom[[j, b]] + ang.sin()
    }
}

main {
    let tensor<f32, [400, 201]> dom ← tensor<f32, [400, 201]> {}
    mut tensor<f32, [400, 201]> bc ← tensor<f32, [400, 201]> {}
    mut tensor<f32, [400, 201]> bs ← tensor<f32, [400, 201]> {}
    dft_basis(dom, mut bc, mut bs)
    print bc[[1, 1]]
    print bs[[1, 1]]
}
";

#[test]
fn a_lane_kernel_with_two_mut_outputs_over_a_read_domain_runs_on_metal() {
    let Some(out) = run("two-outputs", TWO_MUT_OUTPUTS) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(out, ["0.9998766", "0.015707318"]);
}
