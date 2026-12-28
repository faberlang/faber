#![cfg(feature = "private-tests")]
use super::with_lowered_case_mode_and_interner;
use radix_mir::abi::MirKernelSignature;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

#[test]
fn transitive_vector_return_lowers() {
    let case = include_str!("../../../../corpus/behavior/generic-kernel/transitive-vector-return/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(source, "en", true, false, |validated, interner| {
        let types = &validated.validation().types;
        let functions = &validated.program().functions;
        let mut widths = Vec::new();
        for function in functions
            .iter()
            .filter(|f| f.name.is_some_and(|n| interner.resolve(n) == "step"))
        {
            let vector = function
                .locals
                .iter()
                .find_map(|local| match types.get(local.ty.semantic_id()) {
                    Type::Vector(element, shape) => Some((*element, *shape, local.ty)),
                    _ => None,
                })
                .expect("step has vector destination");
            assert!(matches!(types.get_index(vector.1), IndexExpr::Literal(3)));
            let Type::SizedNumeric(Primitive::Float, width) = types.get(vector.0) else {
                panic!("concrete float destination")
            };
            widths.push(*width);
            assert!(
                functions.iter().any(|helper| helper
                    .name
                    .is_some_and(|n| interner.resolve(n) == "eval_vec")
                    && types.equals(helper.return_ty.semantic_id(), vector.2.semantic_id())),
                "matching concrete helper return"
            );
            let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                function,
                validated.validation(),
                interner,
            )
            .expect("kernel ABI");
            let lane = radix_kir_lower::lane::LaneKernel {
                name: "step",
                function,
                signature: &signature,
                context: validated.validation(),
                domain: Some(0),
                rank: 1,
                nested_workgroup: None,
                functions,
                recoverable: &[],
                checked_slots: &[],
            };
            let mut targets = vec![radix_kir::Target::cranelift(), radix_kir::Target::nvptx_sm80()];
            // Metal does not support f64; still check its f32 specialization.
            if *width == NumericWidth::F32 {
                targets.push(radix_kir::Target::metal());
            }
            for target in targets {
                let kir = radix_kir_lower::lane::lower_lane_kernel(
                    &lane,
                    &target,
                    radix_kir::KernelTier::Default,
                    radix_kir::Determinism::Bounded,
                )
                .expect("kernel lowers to KIR");
                radix_kir::validate(&kir, &target).expect("KIR validates");
            }
        }
        assert!(
            widths.contains(&NumericWidth::F32) && widths.contains(&NumericWidth::F64),
            "both specializations: {widths:?}"
        );
    });
}

#[test]
fn direct_vector_return_lowers() {
    let case = include_str!("../../../../corpus/behavior/generic-kernel/transitive-vector-return/main.fab");
    let prefix = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("main {")
        .unwrap()
        .0;
    let source = format!(
        r#"{prefix}
main {{
    let tensor<f32, [4]> a ← tensor<f32, [4]> {{}}
    mut tensor<f32, [4]> b ← tensor<f32, [4]> {{}}
    step<f32>(a, mut b)
    let tensor<f64, [4]> c ← tensor<f64, [4]> {{}}
    mut tensor<f64, [4]> d ← tensor<f64, [4]> {{}}
    step<f64>(c, mut d)
}}
"#
    );
    with_lowered_case_mode_and_interner(&source, "en", true, false, |validated, interner| {
        let steps = validated
            .program()
            .functions
            .iter()
            .filter(|f| f.name.is_some_and(|n| interner.resolve(n) == "step"))
            .count();
        assert_eq!(steps, 2, "both direct specializations");
    });
}
