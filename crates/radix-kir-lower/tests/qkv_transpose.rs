//! Build and execute the decomposed QKV fixture through device KIR.
mod common;

use radix_kir::{Determinism, ScalarType, Target};
use radix_kir_lower::device_program::{DeviceProgramBuildOptions, ResidentTransposePolicy};
use radix_kir_oracle::{Buffer, Memory, run};
use std::collections::BTreeMap;

#[test]
fn qkv_transposes_and_products_form_device_stages() {
    let options = DeviceProgramBuildOptions {
        resident_transposes: ResidentTransposePolicy::Fold,
        ..Default::default()
    };
    common::shift_span::with_device_program_options(
        "device/qkv-transpose-matmul/src/main.fab",
        &options,
        |lowered, device, emissions| {
            assert_eq!(
                device.launches.len(),
                6,
                "three transposes and three products"
            );
            let mut buffers = BTreeMap::new();
            for unit in &device.kernels {
                for resource in &unit.resources {
                    buffers.entry(resource.buffer.id).or_insert_with(|| {
                        match resource.buffer.name.as_str() {
                            "x" => Buffer::from_f32(&[1., 2., 3., 4., 5., 6.]),
                            "q" => Buffer::from_f32(&[1., 0., 0., 0., 1., 0.]),
                            "k" => Buffer::from_f32(&[0., 1., 0., 0., 0., 1.]),
                            "v" => Buffer::from_f32(&[0., 0., 1., 1., 0., 0.]),
                            _ => Buffer::zeroed(
                                ScalarType::F32,
                                resource.version.element_count as usize,
                            ),
                        }
                    });
                }
            }
            let mut products = Vec::new();
            for launch in &device.launches {
                let unit = &device.kernels[launch.kernel_index];
                let emission = &emissions[launch.kernel_index];
                let programs = radix_kir_lower::profile::lower_kernel(
                    &lowered.validated,
                    &lowered.device_function_metadata,
                    unit,
                    emission,
                    &Target::cranelift(),
                    Determinism::Bounded,
                )
                .expect("device KIR lowering");
                if matches!(
                    unit.plan,
                    radix_kir_lower::CollectionKernelPlan::TiledMatMul(_)
                ) {
                    products.push(
                        unit.resources
                            .iter()
                            .find(|r| r.access == radix_mir::abi::MirKernelResourceAccess::Write)
                            .unwrap()
                            .buffer
                            .id,
                    );
                }
                let mut memory = Memory::new();
                for resource in &unit.resources {
                    memory.buffers.insert(
                        format!("b{}", resource.binding.binding),
                        buffers[&resource.buffer.id].clone(),
                    );
                }
                for program in &programs {
                    assert_eq!(
                        run(program, &mut memory).expect("KIR execution").fault,
                        None
                    );
                }
                for resource in &unit.resources {
                    buffers.insert(
                        resource.buffer.id,
                        memory.buffers[&format!("b{}", resource.binding.binding)].clone(),
                    );
                }
            }
            // The dispatcher maps tuple fields through signature source locals, not names.
            let function = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == device.kernels[0].function)
                .unwrap();
            let returned = match &function.blocks[0].terminator.kind {
                radix_mir::MirTerminatorKind::Return(Some(radix_mir::MirOperand::Temp(temp))) => {
                    radix_mir::MirPlace::temp(*temp)
                }
                radix_mir::MirTerminatorKind::Return(Some(radix_mir::MirOperand::Place(place))) => {
                    place.clone()
                }
                other => panic!("unexpected return {other:?}"),
            };
            let fields = function.blocks[0]
                .statements
                .iter()
                .find_map(|s| match &s.kind {
                    radix_mir::MirStatementKind::Construct {
                        destination,
                        aggregate,
                    } if *destination == returned => Some(aggregate.fields.operands()),
                    _ => None,
                })
                .unwrap();
            let mut local_buffers = BTreeMap::new();
            for (unit, emission) in device.kernels.iter().zip(emissions) {
                let signature_resources: Vec<_> = emission
                    .signature
                    .resources_by_binding()
                    .filter(|r| r.kind == radix_mir::abi::MirKernelResourceKind::StorageBuffer)
                    .collect();
                for (resource, signature) in unit.resources.iter().zip(signature_resources) {
                    if let Some(local) = signature.source_local {
                        local_buffers.entry(local).or_insert(resource.buffer.id);
                    }
                }
            }
            let routed: Vec<_> = fields
                .iter()
                .map(|field| match field {
                    radix_mir::MirOperand::Place(place) => match place.base {
                        radix_mir::MirPlaceBase::Local(local) => local_buffers[&local],
                        _ => panic!("tuple field is not a local"),
                    },
                    _ => panic!("tuple field is not a place"),
                })
                .collect();
            assert_eq!(routed, products, "tuple outputs retain source order");
            assert_eq!(products.len(), 3);
            assert_ne!(products[0], products[1]);
            assert_ne!(products[1], products[2]);
            assert_ne!(products[0], products[2]);
            for (id, expected) in
                products
                    .iter()
                    .zip([[1., 2., 4., 5.], [2., 3., 5., 6.], [3., 1., 6., 4.]])
            {
                let actual: Vec<f32> = buffers[id]
                    .bytes()
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                assert_eq!(actual, expected);
            }
        },
    );
}

#[test]
fn mixed_product_rank_is_refused() {
    let result = std::panic::catch_unwind(|| {
        common::shift_span::with_device_program(
            "behavior/kernel-launch/matmul-rank-recipe-refused/main.fab",
            |_, _, _| (),
        )
    });
    let error = result.expect_err("unplannable rank must be refused");
    let message = error
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| error.downcast_ref::<&str>().copied())
        .unwrap();
    assert!(message.contains("TensorRank"), "{message}");
}
