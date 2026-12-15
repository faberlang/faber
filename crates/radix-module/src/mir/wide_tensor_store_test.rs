#![cfg(feature = "private-tests")]
//! Source-to-JIT execution of mixed-width tensor stores.

use crate::codegen::Target;
use crate::driver::{Config, Session};

#[test]
fn wide_tensor_store_jit() {
    const CHILD: &str = "RADIX_WIDE_TENSOR_STORE_CHILD";
    if let Ok(case) = std::env::var(CHILD) {
        let fixture = match case.as_str() {
            "fits" => include_str!("../../../../corpus/behavior/tensor/widened-sum-store/main.fab"),
            "traps" => include_str!("../../../../corpus/behavior/tensor/widened-sum-store-traps/main.fab"),
            "wide-traps" => include_str!("../../../../corpus/behavior/tensor/widened-product-store-traps/main.fab"),
            "negative-wide" => {
                include_str!("../../../../corpus/behavior/tensor/widened-negative-product-store-traps/main.fab")
            }
            "negative-unsigned" => {
                include_str!("../../../../corpus/behavior/tensor/widened-negative-unsigned-store-traps/main.fab")
            }
            "division-traps" => {
                include_str!("../../../../corpus/behavior/tensor/widened-division-store-traps/main.fab")
            }
            "rank-two" => {
                include_str!("../../../../corpus/behavior/tensor-lift/integer-rank-two-scalar-lifts/main.fab")
            }
            "mixed" => include_str!(
                "../../../../corpus/behavior/tensor/tensor-arithmetic-mixed-width-result-narrows-at-the-store/main.fab"
            ),
            "floor" => include_str!("../../../../corpus/behavior/tensor-lift/integer-scalar-orders-floor/main.fab"),
            "exact" => include_str!(
                "../../../../corpus/behavior/exact-integer/wide-integer-tensor-cells-preserve-exact-values/main.fab"
            ),
            _ => panic!("unknown case"),
        };
        let source = fixture.split("+++ text stdout\n").next().unwrap();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root(),
        );
        let unit = crate::program::analyze_prepared_program_name(&session, "main.fab", source).unwrap();
        let lowered =
            crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
                .unwrap();
        let entry = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.source.is_none() && f.name.is_none())
            .unwrap()
            .id;
        match faber_cli::package::run_test_case(
            &lowered.validated,
            &lowered.interner,
            entry,
            &faber_cli::package::CaseDeviceSession::Absent,
        ) {}
    }
    for (case, status, text) in [
        ("fits", 0, "[2147483646, -2147483647]\n[1, -4]\n[9223372036854775808]"),
        ("traps", 70, "2147483648 does not fit in `i32`"),
        ("wide-traps", 70, "27670116110564327421 does not fit in `i64`"),
        ("negative-wide", 70, "-27670116110564327424 does not fit in `i64`"),
        (
            "negative-unsigned",
            70,
            "-1 does not fit in `u64` (declaration of `result`) (a negative value cannot be stored in an unsigned slot)",
        ),
        ("division-traps", 70, "integer division failed"),
        ("mixed", 0, "2"),
        (
            "rank-two",
            0,
            "[1, 2, 3, 4]\n[8, 7, 6, 5]\n[4, 6, 8, 10]\n[10, 6, 5, 4]\n[0, 2, 0, 0]",
        ),
        ("floor", 0, "[-6, 4]\n[-2, 1]\n[-3, 3]\n[1, 0]\n[-2, 1]"),
        (
            "exact",
            0,
            "9007199254740993\n9007199254741000\n9007199254741000\n[9007199254740994, 8]\n[9007199254740993, 7]\n[9007199254740993, 7]",
        ),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::wide_tensor_store_test::wide_tensor_store_jit",
                "--nocapture",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(status), "{case}: {stdout} {stderr}");
        if status == 0 {
            let actual = stdout
                .strip_prefix("\nrunning 1 test\n")
                .unwrap_or(&stdout)
                .trim();
            assert_eq!(actual, text, "{case}: {stderr}");
        } else {
            assert!(stderr.contains(text), "{case}: {stdout} {stderr}");
        }
    }
}

/// An escaping wide tensor keeps its named refusal on both host routes.
#[test]
fn wide_tensor_store_boundaries_refuse() {
    let source = r#"+++ toml
locale = "la"

+++ faber
incipit {
    sit tensor<i64, [2]> a ← [1, 2] ↦ tensor<i64, [2]>
    sit tensor<i64, [2]> b ← [3, 4] ↦ tensor<i64, [2]>
    sit tensor<i64, [2]> result ← (a + b) - b
    nota result.flatten()
}
"#;
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let unit = crate::program::analyze_prepared_program_name(&session, "main.fab", source).unwrap();
    let lowered =
        crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default()).unwrap();
    let route = radix_mir_clif::capability::DeviceRoute::default();
    for object in [false, true] {
        let err = if object {
            match radix_mir_clif::emit_object_with_device(&lowered.validated, &lowered.interner, &route) {
                Ok(_) => panic!("object backend admitted an escaping wide tensor"),
                Err(err) => err,
            }
        } else {
            match radix_mir_clif::emit_jit_with_device(&lowered.validated, &lowered.interner, &[], &route) {
                Ok(_) => panic!("wide tensor escaped its store"),
                Err(err) => err,
            }
        };
        assert_eq!(err.category, "clif-policy");
        assert!(err.detail.contains("device value (tensor)"), "{err:?}");
    }
}

/// The private lift-to-store flow emits on the object route too: the archive exports the exact
/// store, and the object names its tensor-store import.
#[test]
fn wide_tensor_store_emits_on_the_object_route() {
    // The widened sum is exact in a private wide temporary that only the store consumes.
    let source = r#"+++ toml
locale = "la"

+++ faber
incipit {
    sit tensor<i32, [2]> a ← [2147483647, -2147483648] ↦ tensor<i32, [2]>
    sit tensor<i64, [2]> b ← [-1, 1] ↦ tensor<i64, [2]>
    sit tensor<i32, [2]> result ← a + b
    nota result.flatten()
}
"#;
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let unit = crate::program::analyze_prepared_program_name(&session, "main.fab", source).unwrap();
    let lowered =
        crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default()).unwrap();
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let object = radix_mir_clif::emit_object_with_device(&lowered.validated, &lowered.interner, &route)
        .expect("the object route admits the proved lift-to-store flow");
    // The object's undefined-symbol string table names the archive's store entry.
    let name = b"__faber_clif_v1_tensor_store";
    assert!(
        object
            .bytes
            .windows(name.len())
            .any(|window| window == name),
        "object route does not import the tensor store"
    );
}
