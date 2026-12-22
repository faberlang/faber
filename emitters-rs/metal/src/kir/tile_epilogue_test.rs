//! The register-level GEMM epilogue text: activation order and paired-product formulas.

use super::tile::{FragEpilogue, StoreElem, epilogue_lines, store_lines};
use radix_kir::FragId;

#[test]
fn silu_is_applied_to_the_accumulator_slice() {
    assert_eq!(
        epilogue_lines("kir_frag3", FragEpilogue::Silu),
        [
            "for (uint i = 0; i < 8; i++) {",
            "    float8 v = kir_frag3[i];",
            "    kir_frag3[i] = v / (1.0f + exp(-v));",
            "}",
        ]
    );
}

#[test]
fn paired_swiglu_gates_the_accumulator_by_the_paired_fragment() {
    assert_eq!(
        epilogue_lines(
            "kir_frag3",
            FragEpilogue::PairedSwiGLU {
                gate: FragId(4),
                bias_a: None,
                bias_b: None
            }
        ),
        [
            "for (uint i = 0; i < 8; i++) {",
            "    float8 v = kir_frag3[i];",
            "    float8 g = kir_frag4[i];",
            "    kir_frag3[i] = (v / (1.0f + exp(-v))) * g;",
            "}",
        ]
    );
}

#[test]
fn paired_glu_multiplies_by_the_sigmoid_of_the_paired_fragment() {
    assert_eq!(
        epilogue_lines(
            "kir_frag3",
            FragEpilogue::PairedGlu {
                gate: FragId(4),
                bias_a: None,
                bias_b: None
            }
        )[3],
        "    kir_frag3[i] = v * (1.0f / (1.0f + exp(-g)));"
    );
}

#[test]
fn paired_swiglu_and_glu_apply_both_biases_before_activation_and_product() {
    let swiglu = epilogue_lines(
        "kir_frag3",
        FragEpilogue::PairedSwiGLU {
            gate: FragId(4),
            bias_a: Some("ba_ptr"),
            bias_b: Some("bb_ptr"),
        },
    );
    assert_eq!(
        swiglu[2..],
        [
            "for (uint i = 0; i < 8; i++) {",
            "    float8 v = kir_frag3[i];",
            "    v = v + ba;",
            "    float8 g = kir_frag4[i];",
            "    g = g + bb;",
            "    kir_frag3[i] = (v / (1.0f + exp(-v))) * g;",
            "}",
        ]
    );
    let glu = epilogue_lines(
        "kir_frag3",
        FragEpilogue::PairedGlu {
            gate: FragId(4),
            bias_a: Some("ba_ptr"),
            bias_b: Some("bb_ptr"),
        },
    );
    assert_eq!(
        glu[2..],
        [
            "for (uint i = 0; i < 8; i++) {",
            "    float8 v = kir_frag3[i];",
            "    v = v + ba;",
            "    float8 g = kir_frag4[i];",
            "    g = g + bb;",
            "    kir_frag3[i] = v * (1.0f / (1.0f + exp(-g)));",
            "}",
        ]
    );
}

#[test]
fn bias_is_loaded_once_and_added_before_the_activation() {
    assert_eq!(
        epilogue_lines("kir_frag3", FragEpilogue::Bias { bias: "bias + n0" }),
        [
            "    float8 b = float8((bias + n0)[0], (bias + n0)[1], (bias + n0)[2], (bias + n0)[3], (bias + n0)[4], (bias + n0)[5], (bias + n0)[6], (bias + n0)[7]);",
            "for (uint i = 0; i < 8; i++) {",
            "    float8 v = kir_frag3[i];",
            "    kir_frag3[i] = v + b;",
            "}",
        ]
    );
    // Bias before SiLU: the activation reads the biased slice, not the accumulator.
    let silu = epilogue_lines(
        "kir_frag3",
        FragEpilogue::BiasSilu {
            bias: "kir_bias + n0",
        },
    );
    assert_eq!(
        silu[2..5],
        [
            "    float8 v = kir_frag3[i];",
            "    v = v + b;",
            "    kir_frag3[i] = v / (1.0f + exp(-v));",
        ]
    );
}

#[test]
fn scaled_residual_accumulates_in_place_in_f32_without_a_fragment_store() {
    assert_eq!(
        store_lines(
            "kir_frag3",
            Some(FragEpilogue::ScaledResidual {
                residual: "kir_res + m0 * kir_pitch + n0",
                pitch: "kir_pitch",
                scale: "0.5f",
            }),
            StoreElem::F32,
            "kir_out + n0",
            "kir_pitch",
        ),
        [
            "simdgroup_float8x8 kir_frag3_r;",
            "simdgroup_load(kir_frag3_r, kir_res + m0 * kir_pitch + n0, (ulong)(kir_pitch));",
            "for (uint i = 0; i < 8; i++) {",
            "    kir_frag3_r[i] += (0.5f) * kir_frag3[i];",
            "}",
            "simdgroup_store(kir_frag3_r, kir_res + m0 * kir_pitch + n0, (ulong)(kir_pitch));",
        ]
    );
}

#[test]
fn f32_store_keeps_the_accumulator_and_f16_store_narrows_a_half_fragment() {
    let plain = store_lines(
        "kir_frag3",
        Some(FragEpilogue::Silu),
        StoreElem::F32,
        "kir_out + n0",
        "kir_pitch",
    );
    assert_eq!(
        plain.last().unwrap(),
        "simdgroup_store(kir_frag3, kir_out + n0, (ulong)(kir_pitch));"
    );
    let narrowed = store_lines(
        "kir_frag3",
        Some(FragEpilogue::BiasSilu {
            bias: "kir_bias + n0",
        }),
        StoreElem::F16,
        "kir_out16 + n0",
        "kir_pitch",
    );
    assert_eq!(
        narrowed[5..],
        [
            "}",
            "simdgroup_half8x8 kir_frag3_h;",
            "for (uint i = 0; i < 8; i++) {",
            "    kir_frag3_h[i] = half8(kir_frag3[i]);",
            "}",
            "simdgroup_store(kir_frag3_h, kir_out16 + n0, (ulong)(kir_pitch));",
        ]
    );
    assert_eq!(
        store_lines("kir_frag3", None, StoreElem::F16, "kir_out16", "8"),
        [
            "simdgroup_half8x8 kir_frag3_h;",
            "for (uint i = 0; i < 8; i++) {",
            "    kir_frag3_h[i] = half8(kir_frag3[i]);",
            "}",
            "simdgroup_store(kir_frag3_h, kir_out16, (ulong)(8));",
        ]
    );
}
