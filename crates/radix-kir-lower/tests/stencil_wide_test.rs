//! A shifted (stencil) elementwise kernel addresses its tensors in 64 bits:
//! the dispatcher's index-domain check admits a 65,536 x 65,536 tensor, past
//! `INDEX_LIMIT`, for it, and refuses the same tensor for a kernel that does
//! not declare wide buffers.
mod common;

use common::shift_span::with_device_program;
use radix_kir::{ExtentBindings, KernelTier, NamedExtents, Param, ScalarType, StageSpan, Target};
use radix_kir_lower::CollectionKernelPlan;

/// The stencil's side: `65,536 x 65,536` elements, 65,537 past `INDEX_LIMIT`.
const SIDE: u64 = 65_536;

/// Lower the case's `whole` kernel as a spanned stencil for `target`.
fn lower_stencil(case: &str, target: &Target) -> radix_kir::Program {
    with_device_program(case, |lowered, device, emissions| {
        for (unit, emission) in device.kernels.iter().zip(emissions) {
            let name = function_name(lowered, emission);
            if name != "whole" {
                continue;
            }
            assert!(matches!(unit.plan, CollectionKernelPlan::Elementwise));
            let kernel = radix_kir_lower::lane::LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context: lowered.validated.validation(),
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions: &lowered.validated.program().functions,
                recoverable: &[],
                checked_slots: &[],
            };
            return radix_kir_lower::lane::lower_spanned_tensor_kernel_with_provenance(
                &kernel,
                None,
                &unit.plan,
                target,
                KernelTier::Default,
                radix_kir::Determinism::Bounded,
            )
            .expect("the stencil lowers")
            .program;
        }
        panic!("{case}: no `whole` kernel");
    })
}

fn function_name(
    lowered: &radix_mir_lower::lower::LoweredMirUnit<'_>,
    emission: &radix_kir_lower::KernelEmission,
) -> String {
    emission
        .function
        .name
        .map(|n| lowered.interner.resolve(n))
        .unwrap_or("")
        .to_owned()
}

fn buffers(program: &radix_kir::Program) -> Vec<String> {
    program.stages[0]
        .params()
        .iter()
        .filter_map(|param| match param {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_stencil_numbers_its_window_position_in_64_bits() {
    let program = lower_stencil(
        "behavior/tensor-shift/span-stencil/main.fab",
        &Target::nvptx_sm80(),
    );
    assert!(matches!(
        program.stages[0].span,
        StageSpan::SplitLanes { .. }
    ));
    // `group * group_size + thread + first`: every word widens before it
    // combines, so no product or sum passes through 32 bits.
    let position = radix_kir::build::expr::add(
        radix_kir::build::expr::add(
            radix_kir::build::expr::mul(
                radix_kir::build::expr::convert(radix_kir::build::expr::group_x(), ScalarType::U64),
                radix_kir::build::expr::convert(
                    radix_kir::build::expr::group_size_x(),
                    ScalarType::U64,
                ),
            ),
            radix_kir::build::expr::convert(radix_kir::build::expr::thread_x(), ScalarType::U64),
        ),
        radix_kir::build::expr::convert(
            radix_kir::build::expr::extract(
                radix_kir::build::expr::range_of(radix_kir_lower::lane::LANE_WINDOW),
                0,
            ),
            ScalarType::U64,
        ),
    );
    let radix_kir::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("the stage runs a kernel");
    };
    let Some(radix_kir::Stmt::Let { value: first, .. }) = kernel.body.first() else {
        panic!(
            "the position binding comes first: {:?}",
            kernel.body.first()
        );
    };
    assert_eq!(first, &position, "{first:?}");
}

#[test]
fn dispatch_admits_a_stencil_tensor_past_the_index_limit() {
    let target = Target::nvptx_sm80();
    let program = lower_stencil("behavior/tensor-shift/span-stencil/main.fab", &target);
    let buffers = buffers(&program);
    assert_eq!(buffers.len(), 2, "{buffers:?}");
    for buffer in &buffers {
        assert!(
            program.stages[0].wide_buffers.contains(buffer),
            "{buffer} is not wide"
        );
    }
    let mut square = NamedExtents::new();
    for buffer in &buffers {
        square = square.with(buffer, 0, SIDE).with(buffer, 1, SIDE);
    }
    assert_eq!(program.check_index_domain(&square), Ok(()));
    // The element bound is the signed byte domain: 2^60 f64 elements.
    for buffer in &buffers {
        let beyond = NamedExtents::new()
            .with(buffer, 0, 1 << 32)
            .with(buffer, 1, 1 << 28);
        assert!(
            program.check_index_domain(&beyond).is_err(),
            "{buffer}: an axis past INDEX_LIMIT is refused"
        );
    }

    // The dispatcher's own check, on the resolved record of the printed program.
    use radix_kir::printer::{Artifact, Binding, BindingSource, Printed, PrintedStage};
    let stages = program
        .stages
        .iter()
        .map(|stage| {
            let bindings = stage
                .kernel()
                .map(|k| {
                    k.params
                        .iter()
                        .filter_map(|p| match p {
                            radix_kir::Param::Buffer {
                                name,
                                elem,
                                access,
                                align,
                            } => Some(BindingSource::Param(radix_kir::BoundParam::Buffer {
                                name: name.clone(),
                                elem: elem.clone(),
                                access: *access,
                                align: *align,
                            })),
                            _ => None,
                        })
                        .enumerate()
                        .map(|(slot, source)| Binding {
                            slot: slot as u32,
                            source,
                        })
                        .collect()
                })
                .unwrap_or_default();
            PrintedStage {
                entry: stage.name().to_owned(),
                launch: stage.launch.clone(),
                bindings,
            }
        })
        .collect();
    let printed = Printed {
        artifact: Artifact::Text(String::new()),
        stages,
        extent_map: program.extent_map.clone(),
        scratch: program.scratch.clone(),
    };
    let record = radix_kir::DispatchRecord::new(&program, &printed).unwrap();
    let slots: Vec<_> = buffers.iter().map(String::as_str).collect();
    let resolved =
        record.resolve(&mut |name| slots.iter().position(|s| *s == name).map(|s| s as u32));
    let mut extents = ExtentBindings::new();
    for (slot, _) in slots.iter().enumerate() {
        extents.set_slot(slot as u32, &[SIDE, SIDE]);
    }
    assert_eq!(resolved.check_index_domain(&extents), Ok(()));
    // An axis itself past INDEX_LIMIT still fails the dispatch check.
    for (slot, _) in slots.iter().enumerate() {
        let mut wide = ExtentBindings::new();
        wide.set_slot(slot as u32, &[SIDE, 1 << 32]);
        assert!(resolved.check_index_domain(&wide).is_err());
    }
}
