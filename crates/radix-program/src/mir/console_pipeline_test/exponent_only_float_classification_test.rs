use super::*;
fn run_clif_jit(source: &str) -> Vec<String> {
    run_case_clif_jit(source, "en")
}
#[test]
fn ue8m0_all_256_encodings_classify_consistently_on_interpreter_and_clif_jit() {
    let source = r"
main {
    for exclusive 256 let raw {
        let float[0, 8, 0] v ↤ (raw ↦ u8 ⊥ 0) ↦ b8
        print v.finite()
        print v.infinite()
        print v.nan()
    }
}
";
    let lines = run_clif_jit(source);
    assert_eq!(lines.len(), 256 * 3);
    for (raw, triple) in lines.chunks_exact(3).enumerate() {
        let expected = if raw == 0xFF {
            ["false", "false", "true"]
        } else {
            ["true", "false", "false"]
        };
        assert_eq!(triple, expected, "UE8M0 encoding 0x{raw:02x} misclassified");
    }
}

#[test]
fn signed_m0_and_u1m0_all_encodings_classify_consistently_on_interpreter_and_clif_jit() {
    let source = r"
main {
    for exclusive 32 let raw {
        let float[1, 4, 0] v ↤ (raw ↦ unsigned[5] ⊥ 0) ↦ bits[5]
        print v.finite()
        print v.infinite()
        print v.nan()
    }
    for exclusive 2 let raw {
        let float[0, 1, 0] v ↤ (raw ↦ unsigned[1] ⊥ 0) ↦ bits[1]
        print v.finite()
        print v.infinite()
        print v.nan()
    }
}
";
    let lines = run_clif_jit(source);
    assert_eq!(lines.len(), (32 + 2) * 3);
    for (raw, triple) in lines[..32 * 3].chunks_exact(3).enumerate() {
        // `float[1, 4, 0]`: bit 4 is sign, bits 0..4 are exponent; exp == 0xF is NaN.
        let expected = if (raw & 0x0F) == 0x0F {
            ["false", "false", "true"]
        } else {
            ["true", "false", "false"]
        };
        assert_eq!(
            triple, expected,
            "float[1, 4, 0] encoding 0x{raw:02x} misclassified"
        );
    }
    for (raw, triple) in lines[32 * 3..].chunks_exact(3).enumerate() {
        let expected = if raw == 1 {
            ["false", "false", "true"]
        } else {
            ["true", "false", "false"]
        };
        assert_eq!(
            triple, expected,
            "float[0, 1, 0] encoding {raw} misclassified"
        );
    }
}

#[test]
fn exponent_only_policies_alias_and_single_evaluation_work_on_interpreter_and_clif_jit() {
    let source = r"
type Scale = float[0, 8, 0]

fn bump(mut i32 c, float[0, 8, 0] v) → float[0, 8, 0] {
    c ← c + 1
    return v
}

main {
    let float[0, 8, 0] e_one ↤ (127 ∷ u8) ↦ b8
    let float[0, 8, 0] e_nan ↤ (255 ∷ u8) ↦ b8
    assert (e_one ↦ f32) ≡ 1.0 and (e_one ↦ f32).finite()

    let Scale aliased ↤ (127 ∷ u8) ↦ b8
    let saturating<float[0, 8, 0]> sat_max ← ∞ ↦ saturating<float[0, 8, 0]>
    let trapping<float[0, 8, 0]> trap_one ← 1.0 ↦ trapping<float[0, 8, 0]>

    print e_one.finite()
    print e_one.infinite()
    print e_one.nan()

    print e_nan.finite()
    print e_nan.infinite()
    print e_nan.nan()

    print aliased.finite()
    print aliased.infinite()
    print aliased.nan()

    print sat_max.finite()
    print sat_max.infinite()
    print sat_max.nan()

    print trap_one.finite()
    print trap_one.infinite()
    print trap_one.nan()

    mut i32 calls ← 0
    print bump(mut calls, e_one).finite()
    print bump(mut calls, e_one).infinite()
    print bump(mut calls, e_nan).nan()
    print calls
}
";
    let lines = run_clif_jit(source);
    let expected = [
        // e_one
        "true", "false", "false", // e_nan
        "false", "false", "true", // aliased
        "true", "false", "false", // sat_max
        "true", "false", "false", // trap_one
        "true", "false", "false", // single-eval counter
        "true", "false", "true", "3",
    ];
    assert_eq!(lines, expected);

    // Ranged float stores are supported on CLIF JIT (declined by name on the interpreter).
    let ranged_source = r"
main {
    let trapping<float[8, 0], 0 … 128> ranged_signed ← 64.0
    let saturating<float[0, 8, 0], 0.5 … 4.0> ranged_sat ← ∞
    print ranged_signed.finite()
    print ranged_signed.infinite()
    print ranged_signed.nan()
    print ranged_sat.finite()
    print ranged_sat.infinite()
    print ranged_sat.nan()
}
";
    assert_eq!(
        run_clif_jit(ranged_source),
        ["true", "false", "false", "true", "false", "false"]
    );
}

#[test]
fn ue8m0_classification_corpus_case_matches_stdout_golden() {
    let case =
        include_str!("../../../../../corpus/behavior/param-float/ue8m0-classification/main.fab");
    let (faber, expected_stdout) = case
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("\n+++ text stdout\n")
        .expect("stdout section");
    let actual_lines = run_clif_jit(faber);
    let expected_lines: Vec<&str> = expected_stdout.lines().collect();
    assert_eq!(actual_lines, expected_lines);
}

#[test]
fn non_exponent_only_param_floats_preserve_infinity_and_nan_classification() {
    let source = r"
fn check_e4m3(u8 raw) → void {
    let float[4, 3] v ↤ raw ↦ b8
    print v.finite()
    print v.infinite()
    print v.nan()
}

fn check_u5m2(unsigned[7] raw) → void {
    let float[0, 5, 2] v ↤ raw ↦ bits[7]
    print v.finite()
    print v.infinite()
    print v.nan()
}

main {
    # Signed E4M3 (M = 3 >= 1): 0x38 = 1.0, 0x78 = +inf, 0xf8 = -inf, 0x7c = NaN
    check_e4m3(56 ∷ u8)
    check_e4m3(120 ∷ u8)
    check_e4m3(248 ∷ u8)
    check_e4m3(124 ∷ u8)

    # Unsigned E5M2 (M = 2 >= 1): 0x3c = 1.0, 0x7c = +inf, 0x7e = NaN
    check_u5m2(60 ↦ unsigned[7])
    check_u5m2(124 ↦ unsigned[7])
    check_u5m2(126 ↦ unsigned[7])
}
";
    let lines = run_clif_jit(source);
    let expected = [
        // E4M3: 1.0, +inf, -inf, NaN
        "true", "false", "false", // +inf
        "false", "true", "false", // -inf
        "false", "true", "false", // NaN
        "false", "false", "true", // U5M2: 1.0, +inf, NaN
        "true", "false", "false", // +inf
        "false", "true", "false", // NaN
        "false", "false", "true",
    ];
    assert_eq!(lines, expected);
}
