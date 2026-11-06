//! Faber-source scalar bits reinterpretations must reach the public Metal driver.

use super::test_support::compile_metal_text;

const BITS_REINTERPRETATION_KERNELS: &str = r#"@ nucleum
@ publica
functio float_bits(tensor<f32, [4]> src, varia tensor<f32, [4]> dst) → vacuum {
    itera ex src apud [i] filum lane sit value {
        sit b32 bits ← value ↦ b32
        dst[[i]] ← bits ↦ f32
    }
}

incipit {
    sit tensor<f32, [4]> floats ← [1.0, -2.5, 0.0, 3.25] ↦ tensor<f32, [4]>
    varia tensor<f32, [4]> roundtripped ← tensor<f32, [4]> {}
    float_bits(floats, varia roundtripped)
    nota roundtripped ↦ lista<f32>
}
"#;

#[test]
fn faber_source_metal_emission_reinterprets_f32_and_b32() {
    let metal = compile_metal_text(BITS_REINTERPRETATION_KERNELS)
        .unwrap_or_else(|error| panic!("Faber source must reach public Metal emission: {error}"));

    assert!(
        metal.contains("t1 = as_type<uint>(l4);"),
        "f32 to b32 must assign via a Metal bit cast, not a numeric conversion:\n{metal}"
    );
    assert!(
        metal.contains("t2 = as_type<float>(l5);"),
        "b32 to f32 must assign via a Metal bit cast, not a numeric conversion:\n{metal}"
    );
    assert!(
        !metal.contains("t1 = (uint)"),
        "f32 to b32 must not assign through a numeric cast:\n{metal}"
    );
    assert!(
        !metal.contains("t2 = (float)"),
        "b32 to f32 must not assign through a numeric cast:\n{metal}"
    );
}
