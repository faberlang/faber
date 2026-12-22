//! The Accelerate provider class through a real CPU device session: with
//! providers on (`auto`), an f32 matrix product dispatches the routine class;
//! with providers off or deterministic kernels, the same call takes the KIR
//! class. The binary route's `--stats` spellings of these rows are the run
//! toolchain test `cpu_product_stats_name_the_selected_provider_class`; this
//! one proves the selection in-process, from `Config` through package
//! preparation and the session to the launched class program.

use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_package,
};

const SOURCE: &str = r#"@ public
kernel multiply(tf32[128, 128] a, tf32[128, 128] b, mut tf32[128, 128] out) → void {
    out ⇇ a.matmul(b)
}
main {
    mut tf32[128, 128] a ← tf32[128, 128] {}
    mut tf32[128, 128] b ← tf32[128, 128] {}
    a[[0, 0]] ← 1.0
    b[[0, 0]] ← 1.0
    mut tf32[128, 128] out ← tf32[128, 128] {}
    multiply(a, b, mut out)
    print out[[0, 0]]
}
"#;

/// Run the product program once on the CPU device session and return its
/// KIR launch receipt.
fn run_product(providers_none: bool, deterministic: bool) -> ClifRuntimeReceipt {
    let dir = crate::package::test_support::test_temp_dir("kir-product-provider");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, SOURCE).expect("write product program");
    let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
    req.providers_none = providers_none;
    req.deterministic = deterministic;
    let run = run_package(req);
    assert_eq!(run.exit_status, 0, "CPU product run failed: {}", run.stderr);
    // The product of two unit vectors is exactly one in every summation
    // order, so a routine that wrote nothing or misread its extents cannot
    // pass: the printed cell is the routine's own output.
    assert_eq!(
        run.stdout_lines
            .last()
            .and_then(|line| line.trim().parse::<f32>().ok()),
        Some(1.0),
        "the product ran and printed its cell: {:?}",
        run.stdout_lines
    );
    run.runtime_receipt
        .expect("CPU product run emitted runtime receipt")
}

/// The class programs the run's calls launched, in receipt order.
fn launched_classes(receipt: &ClifRuntimeReceipt) -> Vec<&str> {
    receipt
        .kir_launches
        .iter()
        .map(|(_, class, _, _)| class.as_str())
        .collect()
}

#[test]
fn auto_providers_dispatch_the_routine_class_on_the_cpu_session() {
    let receipt = run_product(false, false);
    assert_eq!(
        receipt.kir_not_yet_count, 0,
        "the product kernel lowered through KIR: {receipt:?}"
    );
    let classes = launched_classes(&receipt);
    assert!(
        classes.iter().any(|class| class.ends_with(".routine_gemm")),
        "the provider class launched: {classes:?}"
    );
    assert!(
        classes.iter().all(|class| !class.ends_with(".cpu_row")),
        "with the routine taken, no KIR class launched: {classes:?}"
    );
}

#[test]
fn providers_none_keeps_the_product_on_the_kir_class() {
    let receipt = run_product(true, false);
    let classes = launched_classes(&receipt);
    assert!(
        classes
            .iter()
            .all(|class| !class.ends_with(".routine_gemm")),
        "no provider class with providers off: {classes:?}"
    );
    assert!(
        classes.iter().any(|class| class.ends_with(".cpu_row")),
        "the KIR class launched: {classes:?}"
    );
}

#[test]
fn deterministic_kernels_keep_the_product_on_the_kir_class() {
    let receipt = run_product(false, true);
    let classes = launched_classes(&receipt);
    assert!(
        classes
            .iter()
            .all(|class| !class.ends_with(".routine_gemm")),
        "no provider class under deterministic kernels: {classes:?}"
    );
    assert!(
        classes.iter().any(|class| class.ends_with(".cpu_row")),
        "the KIR class launched: {classes:?}"
    );
}

#[test]
fn symmetric_batch_prefix_products_execute_on_cpu_kir() {
    let source = r#"
import from "norma:console"

@ public
kernel literal(tf32[4, 4] a, tf32[256, 4, 512] b, mut tf32[256, 4, 512] out) → void {
    out ⇇ a.matmul(b)
}
@ public
kernel generic<size B, size N>(tf32[4, 4] a, tensor<f32, [B, 4, N]> b, mut tensor<f32, [B, 4, N]> out) → void {
    out ⇇ a.matmul(b)
}
@ public
kernel prefix(tf32[2, 4, 4] a, tf32[2, 3, 4, 8] b, mut tf32[2, 3, 4, 8] out) → void {
    out ⇇ a.matmul(b)
}
main {
    mut tf32[4, 4] a ← tf32[4, 4] {}
    for exclusive 4 let i { a[[i, i]] ← 1.0 }
    mut tf32[256, 4, 512] b ← tf32[256, 4, 512] {}
    for exclusive 256 let batch {
        for exclusive 4 let row {
            for exclusive 512 let col { b[[batch, row, col]] ← (batch + row + col) ↦ f32 }
        }
    }
    mut tf32[256, 4, 512] x ← tf32[256, 4, 512] {}
    mut tf32[256, 4, 512] y ← tf32[256, 4, 512] {}
    literal(a, b, mut x)
    generic(a, b, mut y)
    mut signed errors ← 0
    for exclusive 256 let batch {
        for exclusive 4 let row {
            for exclusive 512 let col {
                if (x[[batch, row, col]] coalesce 0.0) ≢ (b[[batch, row, col]] coalesce 0.0) { errors ← errors + 1 }
                if (y[[batch, row, col]] coalesce 0.0) ≢ (b[[batch, row, col]] coalesce 0.0) { errors ← errors + 1 }
            }
        }
    }
    mut tf32[2, 4, 4] p ← tf32[2, 4, 4] {}
    for exclusive 2 let batch {
        for exclusive 4 let i { p[[batch, i, i]] ← (batch + 1) ↦ f32 }
    }
    mut tf32[2, 3, 4, 8] q ← tf32[2, 3, 4, 8] {}
    for exclusive 2 let batch {
        for exclusive 3 let head {
            for exclusive 4 let row {
                for exclusive 8 let col { q[[batch, head, row, col]] ← (head + row + col + 1) ↦ f32 }
            }
        }
    }
    mut tf32[2, 3, 4, 8] z ← tf32[2, 3, 4, 8] {}
    prefix(p, q, mut z)
    for exclusive 2 let batch {
        for exclusive 3 let head {
            for exclusive 4 let row {
                for exclusive 8 let col {
                    if (z[[batch, head, row, col]] coalesce 0.0) ≢ (q[[batch, head, row, col]] coalesce 0.0) * ((batch + 1) ↦ f32) { errors ← errors + 1 }
                }
            }
        }
    }
    console.out ⇇ "§\n"(errors)
}
"#;
    let dir = crate::package::test_support::test_temp_dir("symmetric-batch-product");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).unwrap();
    let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
    req.providers_none = true;
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "CPU batch products failed: {}",
        run.stderr
    );
    assert_eq!(run.stdout_lines.last().map(|s| s.trim()), Some("0"));
    let receipt = run
        .runtime_receipt
        .expect("CPU batch products emitted runtime receipt");
    assert_eq!(receipt.kir_not_yet_count, 0, "{receipt:?}");
    assert!(
        receipt.kir_launches.len() >= 3,
        "{:?}",
        receipt.kir_launches
    );
}
