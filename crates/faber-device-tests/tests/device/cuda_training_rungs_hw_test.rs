//! The in-repo training rungs run on CUDA and print their pinned stdout within the kernel
//! tolerance: the five `kir-split` backward/inference fixtures and the hybrid Muon+AdamW
//! optimizer step (`muon-layer-lane`), whose stdout oracle counts values outside tolerance
//! per parameter group.
//!
//! `corpus/training` (the hand-written decoder-layer rung `train-layer-hand`) is not part of
//! this checkout, so this is the closest in-repo oracle to it: the same training kernels
//! (embedding, RMSNorm, RoPE, softmax backward, one prefill layer) plus the shared-read
//! self-product lowering and the AdamW tolerance lines the decoder-layer step reports. Each
//! case prints its case golden on CUDA exactly within atol 1e-6 plus rtol 1e-4.
//!
//! Skips without a CUDA device; `FABER_REQUIRE_CUDA` turns the skip into a failure, so a
//! missing device cannot pass for a run.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection as RegistrySelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

/// Resolve a case name: `tests/fixtures/…` under this crate, `crates/…` from the repository
/// root, anything else under `corpus/`.
fn case_path(case: &str) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    if case.starts_with("tests/fixtures/") {
        manifest.join("../../crates/faber").join(case)
    } else if case.starts_with("crates/") {
        manifest.join("../..").join(case)
    } else {
        manifest.join("../../corpus").join(case)
    }
}

/// The case's entry source: the loose `.fab` file itself, or the package's `main.fab`.
fn source(case: &str) -> PathBuf {
    let path = case_path(case);
    if path.is_file() {
        return path;
    }
    ["src/main.fab", "main.fab"]
        .iter()
        .map(|name| path.join(name))
        .find(|candidate| candidate.is_file())
        .unwrap_or_else(|| panic!("{case} has no main.fab"))
}

/// Whether a CUDA device opens; with `FABER_REQUIRE_CUDA` set, a missing device is a failure
/// instead of a skip.
fn cuda_present() -> bool {
    let mut registry = system_device_registry();
    let open = DeviceSession::open(
        &mut registry,
        RegistrySelection::from_spelling("cuda").expect("cuda selection"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok();
    assert!(
        open || std::env::var_os("FABER_REQUIRE_CUDA").is_none(),
        "FABER_REQUIRE_CUDA is set but no CUDA device was enumerated"
    );
    open
}

/// Whether `got` is `want` within the kernel tolerance: the same words, each number equal to
/// within an absolute 1e-6 plus a relative 1e-4 (the corpus headers' device tolerance).
fn close(got: &[String], want: &[String]) -> bool {
    got.len() == want.len()
        && got.iter().zip(want).all(|(got, want)| {
            let (got, want): (Vec<_>, Vec<_>) = (
                got.split_whitespace().collect(),
                want.split_whitespace().collect(),
            );
            got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| match (g.parse::<f64>(), w.parse::<f64>()) {
                        (Ok(g), Ok(w)) => (g - w).abs() <= 1e-6 + 1e-4 * w.abs(),
                        _ => g == w,
                    })
        })
}

/// The case's printed output on CUDA, or the failure text.
fn run(case: &str, args: &[&str]) -> Result<Vec<String>, String> {
    let path = source(case);
    run_package(request(&path, ClifTestTarget::Cuda, args)).into_stdout_or_err()
}

fn expected(case: &str) -> Vec<String> {
    crate::package::test_support::stdout_section_lines(&source(case))
}

/// Each case with the arguments its `[case] args` header declares.
const CASES: &[(&str, &[&str])] = &[
    ("tests/fixtures/kir-split/rope-backward-ad", &["2"]),
    ("tests/fixtures/kir-split/embedding-backward-ad", &["1"]),
    ("tests/fixtures/kir-split/rmsnorm-backward-ad", &["2"]),
    ("tests/fixtures/kir-split/softmax-backward-ad", &["2"]),
    ("tests/fixtures/kir-split/prefill-layer", &["1", "64", "0"]),
    ("tests/fixtures/kir-split/prefill-layer", &["1", "64", "1"]),
    (
        "crates/radix-program/tests/fixtures/monomorphization/muon-layer-lane.fab",
        &["1"],
    ),
];

#[test]
fn every_case_resolves_its_source_and_pinned_stdout() {
    for (case, _args) in CASES {
        let source = source(case);
        assert!(
            source.is_file(),
            "{case}: source missing at {}",
            source.display()
        );
        assert!(!expected(case).is_empty(), "{case}: no pinned stdout");
    }
}

#[test]
fn training_rungs_print_their_expected_text_on_cuda() {
    if !cuda_present() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let mut failures = Vec::new();
    for (case, args) in CASES {
        match run(case, args) {
            Ok(got) if close(&got, &expected(case)) => eprintln!("OK {case} {args:?}"),
            Ok(got) => failures.push(format!("{case} {args:?}: printed {got:?}")),
            Err(error) => failures.push(format!(
                "{case} {args:?}: {}",
                &error[..error.len().min(600)]
            )),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
