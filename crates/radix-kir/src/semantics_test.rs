use super::*;

/// The default tier's one kernel tolerance is `1e-6 + 1e-6 * |want|`.
#[test]
fn the_kernel_tolerance_is_the_default_tier_envelope() {
    assert_eq!(KERNEL_ATOL, 1e-6);
    assert_eq!(KERNEL_RTOL, 1e-6);
    assert_eq!(KERNEL_TOLERANCE, KernelTolerance::new(1e-6, 1e-6));
    assert!(kernel_within_tolerance(1.0, 1.0));
    // The absolute floor accepts its edge and rejects the next step.
    assert!(kernel_within_tolerance(1e-6, 0.0));
    assert!(!kernel_within_tolerance(2e-6, 0.0));
    assert!(kernel_within_tolerance(-1e-6, 0.0));
    // The relative term is measured against `want`, not the difference.
    assert!(kernel_within_tolerance(1.0e6 + 1.0, 1.0e6));
    assert!(!kernel_within_tolerance(1.0e6 + 2.0, 1.0e6));
    // A non-finite value never agrees with a finite one; identical
    // non-finite values do agree.
    assert!(!kernel_within_tolerance(f64::NAN, 1.0));
    assert!(!kernel_within_tolerance(1.0, f64::NAN));
    assert!(kernel_within_tolerance(f64::NAN, f64::NAN));
    assert!(kernel_within_tolerance(f64::INFINITY, f64::INFINITY));
    assert!(!kernel_within_tolerance(f64::INFINITY, f64::NEG_INFINITY));
}

/// `norma:kernel` is the source spelling the corpus self-checks import; it
/// must carry exactly the tolerance this crate exports.
#[test]
fn the_norma_kernel_module_mirrors_the_exported_tolerance() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/norma/src/kernel.fab");
    let source = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    assert_eq!(
        norma_float_constant(&source, "ATOL"),
        KERNEL_ATOL,
        "norma:kernel.ATOL drifted from radix_kir::KERNEL_ATOL"
    );
    assert_eq!(
        norma_float_constant(&source, "RTOL"),
        KERNEL_RTOL,
        "norma:kernel.RTOL drifted from radix_kir::KERNEL_RTOL"
    );
}

fn norma_float_constant(source: &str, name: &str) -> f64 {
    let prefix = format!("const f64 {name} = ");
    let line = source
        .lines()
        .find(|line| line.trim_start().starts_with(&prefix))
        .unwrap_or_else(|| panic!("norma:kernel has no `{prefix}…` declaration"));
    let literal = line.trim_start()[prefix.len()..].trim_end_matches(';');
    literal
        .parse()
        .unwrap_or_else(|error| panic!("norma:kernel.{name} literal {literal:?}: {error}"))
}
