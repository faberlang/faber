//! Faber-source scalar bits reinterpretations must reach the public Metal driver.

use super::test_support::compile_metal_text;

const BITS_REINTERPRETATION_KERNELS: &str = r#"+++
locale = "en"
+++
@ kernel
@ public
fn float_bits(tensor<f32, [4]> src, mut tensor<b32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← value ↦ b32
    }
}

@ kernel
@ public
fn bits_float(tensor<b32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← value ↦ f32
    }
}

main {
    let tensor<f32, [4]> floats ← tensor<f32, [4]> {}
    let tensor<b32, [4]> bits ← tensor<b32, [4]> {}
    mut tensor<b32, [4]> floats_bits ← tensor<b32, [4]> {}
    mut tensor<f32, [4]> bits_floats ← tensor<f32, [4]> {}
    float_bits(floats, mut floats_bits)
    bits_float(bits, mut bits_floats)
}
"#;

#[test]
fn faber_source_metal_emission_reinterprets_f32_and_b32() {
    let metal = compile_metal_text(BITS_REINTERPRETATION_KERNELS)
        .unwrap_or_else(|error| panic!("Faber source must reach public Metal emission: {error}"));

    assert!(
        metal.contains("t1 = as_type<uint>("),
        "f32 to b32 must assign via a Metal bit cast, not a numeric conversion:\n{metal}"
    );
    assert!(
        metal.contains("t1 = as_type<float>("),
        "b32 to f32 must assign via a Metal bit cast, not a numeric conversion:\n{metal}"
    );
    assert!(
        !metal.contains("t1 = (uint)"),
        "f32 to b32 must not assign through a numeric cast:\n{metal}"
    );
    assert!(
        !metal.contains("t1 = (float)"),
        "b32 to f32 must not assign through a numeric cast:\n{metal}"
    );
}
