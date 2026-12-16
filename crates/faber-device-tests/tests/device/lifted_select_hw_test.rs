//! Whole-tensor trigonometry and eager selection on physical Metal, compared
//! element by element with both the MIR oracle and independent f32 math.
//! Set FABER_REQUIRE_METAL=1 to turn missing hardware into a failure.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/metal-lifted-select")
}

fn reference(input: &Path) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, &[])
}

fn assert_outputs(lines: &[String], expected: &[f32], route: &str) {
    assert_eq!(
        lines.len(),
        expected.len(),
        "{route}: every output must be printed"
    );
    for (index, (line, expected)) in lines.iter().zip(expected).enumerate() {
        let actual: f32 = line.parse().expect("numeric output");
        let tolerance = 5e-6 * expected.abs().max(1.0);
        assert!(
            actual.is_finite() && (actual - expected).abs() <= tolerance,
            "{route} output {index}: {actual} != {expected} (tolerance {tolerance})"
        );
    }
}

#[test]
fn lifted_select_matches_reference_at_singleton_and_multi_workgroup_extents() {
    let package = package();
    let mut expected = Vec::new();
    for count in [1, 257] {
        for index in 0..count {
            let x = ((index % 9 - 4) as f32) * 0.25;
            expected.extend([
                x.sin(),
                if x > 0.0 { x } else { -1.0 },
                if x > 0.0 {
                    x.sin() * (-x).exp()
                } else {
                    x.cos() * x * x
                },
            ]);
        }
    }
    let cpu = reference(&package);
    assert_outputs(&cpu, &expected, "reference");
    let Some((metal, _)) = run_on_metal(&package, &[]) else {
        assert!(
            std::env::var_os("FABER_REQUIRE_METAL").is_none(),
            "Metal required but no device ran the package"
        );
        return;
    };
    assert_outputs(&metal, &expected, "Metal");
    let cpu: Vec<f32> = cpu
        .iter()
        .map(|line| line.parse().expect("numeric reference"))
        .collect();
    assert_outputs(&metal, &cpu, "Metal versus reference");
}
