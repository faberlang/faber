use super::*;

#[test]
fn scalar_f32_trig_outside_kernels_keeps_host_math() {
    let mut types = TypeTable::new();
    let float = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    for (function, input) in [
        (MirMathFunction::Sin, 1.25_f32),
        (MirMathFunction::Cos, -3.5_f32),
    ] {
        let [tag, bits] = run_math_image(
            &types,
            &interner,
            &structs,
            &math_value_program(float, f64::from(input), MathCompute::Scalar(function)),
        );
        let result = match function {
            MirMathFunction::Sin => f64::from(input).sin(),
            MirMathFunction::Cos => f64::from(input).cos(),
            _ => unreachable!(),
        };
        assert_eq!(tag, crate::abi::TAG_FLOAT32);
        assert_eq!(
            f64::from_bits(bits.cast_unsigned()),
            f64::from(result as f32)
        );
    }
}
