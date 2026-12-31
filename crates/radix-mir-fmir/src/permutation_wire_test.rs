use super::*;
use crate::schema::WirePermutePlan;

#[cfg(feature = "kir")]
#[test]
fn permute_plan_survives_text_and_binary_device_image_admission() {
    let plan = WireCollectionKernelPlan::Permute(WirePermutePlan {
        dims: vec![2, 3, 4],
        map: vec![1, 2, 0],
        elements: 24,
        workgroup: 64,
    });
    let mut section = sample_device_section();
    let program = &mut section.device_program.program;
    let kernel = &mut program.kernels[0];
    kernel.plan = plan.clone();
    kernel.resources[0].version.shape = Some(vec![2, 3, 4]);
    kernel.resources[0].version.element_count = 24;
    kernel.resources[1].version.shape = Some(vec![3, 4, 2]);
    kernel.resources[1].version.element_count = 24;
    kernel.launch.workgroup.x = 64;
    kernel.launch.dispatch_size.x = 24;
    program.results[0].version = kernel.resources[1].version.clone();
    section.declared_inputs[0].values = (0_u16..24).map(f32::from).collect();

    let text = encode_text_image(&text_image_with_device(Some(section.clone()))).unwrap();
    let text_device = decode_text_image(&text, TOOLCHAIN).unwrap().device.unwrap();
    assert_eq!(text_device.device_program.program.kernels[0].plan, plan);
    let bytes = encode_binary_image(&binary_image_with_device(Some(section.clone()))).unwrap();
    let binary_device = decode_binary_image(&bytes, TOOLCHAIN)
        .unwrap()
        .device
        .unwrap();
    assert_eq!(
        binary_device.device_program.program,
        text_device.device_program.program
    );

    let mut malformed = section.clone();
    let WireCollectionKernelPlan::Permute(facts) =
        &mut malformed.device_program.program.kernels[0].plan
    else {
        unreachable!()
    };
    facts.map = vec![1, 1, 0];
    let bytes = encode_binary_image(&binary_image_with_device(Some(malformed))).unwrap();
    assert!(matches!(
        decode_binary_image(&bytes, TOOLCHAIN),
        Err(FmirImageError::WireProgramInvalid { .. })
    ));
    section.device_program.v = 22;
    let bytes = encode_binary_image(&binary_image_with_device(Some(section))).unwrap();
    assert!(matches!(
        decode_binary_image(&bytes, TOOLCHAIN),
        Err(FmirImageError::DeviceProgramVersionMismatch {
            actual: 22,
            expected: WIRE_DEVICE_PROGRAM_VERSION
        })
    ));
}

#[cfg(not(feature = "kir"))]
#[test]
fn permute_device_image_is_refused_without_kir_validation() {
    let mut section = sample_device_section();
    section.device_program.program.kernels[0].plan =
        WireCollectionKernelPlan::Permute(WirePermutePlan {
            dims: vec![2, 3, 4],
            map: vec![1, 2, 0],
            elements: 24,
            workgroup: 64,
        });
    let text = encode_text_image(&text_image_with_device(Some(section.clone()))).unwrap();
    assert!(matches!(decode_text_image(&text, TOOLCHAIN),
        Err(FmirImageError::WireProgramInvalid { detail }) if detail.contains("requiring KIR validation")));
    let bytes = encode_binary_image(&binary_image_with_device(Some(section))).unwrap();
    assert!(matches!(decode_binary_image(&bytes, TOOLCHAIN),
        Err(FmirImageError::WireProgramInvalid { detail }) if detail.contains("requiring KIR validation")));
}

#[test]
fn permute_wire_carrier_check_refuses_non_f32_and_unknown_types() {
    use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let check =
        |ty| crate::schema::permute_wire_f32_carrier(&types, radix_mir_core::MirType::semantic(ty));
    assert!(check(f32_ty));
    assert!(!check(f64_ty));
    assert!(!check(int_ty));
    assert!(!check(TypeId(u32::MAX)));
}
