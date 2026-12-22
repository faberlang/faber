//! The whole-tensor elementwise kernel over a run-time extent on the KIR
//! tensor lane: `fn add<size N>(..) { o ⇇ a + b }` called with a run-time
//! `let size N` tensor declares one extent parameter per axis and launches one
//! lane per element over the product of the result's extents, the rounded-up
//! last workgroup culled by the `lane < total` guard. The cpu-device test runs
//! the acceptance package at a size read in `main`; the two Metal tests skip
//! without a device.

use super::lane_copy_hw_test::run_on_metal;

fn run(name: &str, source: &str) -> Option<Vec<String>> {
    let root = std::env::temp_dir().join(format!(
        "faber-runtime-elementwise-{name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).expect("temp directory");
    let entry = root.join("main.fab");
    std::fs::write(&entry, source).expect("write source");
    run_on_metal(&entry, &[]).map(|(stdout, _)| stdout)
}

/// The whole output encodes its index, so any unlaunched or culled element
/// (a stale or missing per-call count) reads as the zeros the fresh output
/// starts with. 21 elements dispatches 128 invocations: the guard is the
/// only thing keeping the surplus 107 past element 20.
const RUNTIME_EXTENT_ADD: &str = r#"@ kernel
@ public
fn add<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b, mut tensor<f32, [N]> o) → void {
    o ⇇ a + b
}

main {
    let signed n ← 21
    let size N ← n
    mut tensor<f32, [N]> a ← tf32[N] {}
    mut tensor<f32, [N]> b ← tf32[N] {}
    for range 0‥21 let i {
        a[[i]] ← (i ↦ f32) + 1000.0
        b[[i]] ← i ↦ f32
    }
    mut tensor<f32, [N]> o ← tf32[N] {}
    add(a, b, mut o)
    print o[[0]]
    print o[[20]]
    mut f32 sum ← 0.0
    for range 0‥21 let i {
        sum ← sum + o[[i]]
    }
    print sum
}
"#;

#[test]
fn a_whole_tensor_elementwise_kernel_over_a_runtime_extent_runs_on_metal() {
    let Some(out) = run("runtime-add", RUNTIME_EXTENT_ADD) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    // 1000 + 0, 1020 + 20, and the whole-tensor sum 21 * 1000 + 2 * 210.
    assert_eq!(out, ["1000.0", "1040.0", "21420.0"]);
}

/// The extent channel is a per-call fact: the same kernel at a second
/// run-time shape must bound at THAT call's count, and a shape past one
/// workgroup (257 elements over three 128-lane workgroups) proves the
/// rounded-up launch writes every element.
const SECOND_RUNTIME_SHAPE: &str = r#"@ kernel
@ public
fn add<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b, mut tensor<f32, [N]> o) → void {
    o ⇇ a + b
}

main {
    mut tensor<f32, [21]> small_a ← tf32[21] {}
    mut tensor<f32, [21]> small_b ← tf32[21] {}
    mut tensor<f32, [21]> small_o ← tf32[21] {}
    for range 0‥21 let i {
        small_a[[i]] ← 1.0
        small_b[[i]] ← 1.0
    }
    add(small_a, small_b, mut small_o)
    print small_o[[20]]

    let signed n ← 257
    let size N ← n
    mut tensor<f32, [N]> a ← tf32[N] {}
    mut tensor<f32, [N]> b ← tf32[N] {}
    mut tensor<f32, [N]> o ← tf32[N] {}
    for range 0‥257 let i {
        a[[i]] ← (i ↦ f32) * 0.5
        b[[i]] ← 1000.0
    }
    add(a, b, mut o)
    print o[[127]]
    print o[[128]]
    print o[[256]]
    mut f32 sum ← 0.0
    for range 0‥257 let i {
        sum ← sum + o[[i]]
    }
    print sum
}
"#;

#[test]
fn a_runtime_extent_elementwise_kernel_bounds_each_call_at_its_own_count() {
    let Some(out) = run("second-shape", SECOND_RUNTIME_SHAPE) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    // 2.0 at the first call's last element; the 257-element call carries
    // 1000 + i/2 (63.5 + 1000, 64 + 1000, 128 + 1000) and the whole sum
    // 257 * 1000 + 0.5 * 32896.
    assert_eq!(out, ["2.0", "1063.5", "1064.0", "1128.0", "273448.0"]);
}

#[test]
fn runtime_trailing_suffix_bias_matches_the_cpu_formula_on_metal() {
    use std::path::Path;

    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/a1-bias-runtime");
    for (b, d) in [(2_usize, 3_usize), (3, 5)] {
        let b_arg = b.to_string();
        let d_arg = d.to_string();
        let Some((stdout, _)) = run_on_metal(&package, &[&b_arg, &d_arg]) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let actual: Vec<f64> = stdout
            .iter()
            .map(|line| line.parse().expect("numeric output"))
            .collect();
        let expected: Vec<f64> = (0..b)
            .flat_map(|i| {
                (0..d).map(move |j| {
                    (((i * 7 + j * 3) % 11) as f64) * 0.25 - 0.125
                        + (((j * 5 + 1) % 7) as f64) * 0.125
                        + 0.0625
                })
            })
            .collect();
        assert_eq!(actual, expected, "run-time shape [{b}, {d}]");
    }
}
