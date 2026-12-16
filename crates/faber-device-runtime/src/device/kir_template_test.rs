//! A KIR class's launch template: the positions its parameter bindings take
//! in a call's `bound`, where a genus argument sits between the resources, and
//! the scratch and fault facts a launch reads without a name or a map.

use super::*;
use radix_kir_lower::device_program::{
    Binding as DeviceBinding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
    DeviceResource,
};
use radix_mir::abi::MirKernelResourceAccess;

/// A resource at `binding`, with no shape: the template reads only its
/// binding number.
fn resource(binding: u32) -> DeviceResource {
    let mut types = radix::module::semantic::TypeTable::new();
    let element_ty = radix_mir::MirType::semantic(types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(binding),
            name: format!("b{binding}"),
            role: BufferRole::Input,
            storage: radix_mir::layout::MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty,
            element_count: 0,
            shape: None,
            reduced_projection: None,
        },
        binding: DeviceBinding { group: 0, binding },
        access: MirKernelResourceAccess::Read,
    }
}

fn buffer(name: &str) -> radix_kir::Param {
    radix_kir::Param::buffer(name, radix_kir::ScalarType::F32, radix_kir::Access::Read)
}

fn scalar(name: &str) -> radix_kir::Param {
    radix_kir::Param::Scalar {
        name: name.to_owned(),
        ty: radix_kir::Type::Scalar(radix_kir::ScalarType::F32),
    }
}

fn bound_buffer(name: &str) -> radix_kir::BoundParam {
    radix_kir::BoundParam::buffer(name, radix_kir::ScalarType::F32, radix_kir::Access::Read)
}

fn bound_scalar(name: &str) -> radix_kir::BoundParam {
    radix_kir::BoundParam::scalar(
        name,
        radix_kir::types::Record {
            name: "r".into(),
            size: 4,
            align: 4,
            fields: vec![],
        },
    )
}

/// One class whose stage binds a resource, a scalar over the genus argument,
/// scratch, a constants block carrying the folded extent and window, and the
/// fault record.
fn record() -> radix_kir::DispatchRecord {
    use radix_kir::{
        BindingSource, ClassPredicate, ExtentMap, Launch, Scratch, ScratchInit, Size, SpanReason,
        StageRecord, StageSpan, TargetId,
    };
    let block = radix_kir::ConstantsBlock::layout(
        "constants",
        &[
            radix_kir::Param::Range {
                name: "window".to_owned(),
            },
            buffer("b1"),
            radix_kir::Param::Extent {
                buffer: "b1".to_owned(),
                axis: 0,
            },
            scalar("b3"),
        ],
    )
    .expect("the constants block lays out");
    let stage = |entry: &str, bindings, span| StageRecord {
        no_buffer_reads: false,
        wide_buffers: Vec::new(),
        entry: entry.to_owned(),
        launch: Launch::linear(Size::lit(32), Size::extent("b1", 0)),
        bindings,
        span,
    };
    radix_kir::DispatchRecord {
        program: "class".to_owned(),
        target: TargetId::new("nvptx-sm80"),
        selection: ClassPredicate::Always,
        stages: vec![
            stage(
                "first",
                vec![
                    radix_kir::Binding {
                        slot: 0,
                        source: BindingSource::Param(bound_buffer("b1")),
                    },
                    radix_kir::Binding {
                        slot: 1,
                        source: BindingSource::Param(bound_scalar("b3")),
                    },
                    radix_kir::Binding {
                        slot: 2,
                        source: BindingSource::Param(bound_buffer("b2")),
                    },
                    // The extent rides the constants block at slot 4, not a
                    // binding of its own.
                    radix_kir::Binding {
                        slot: 3,
                        source: BindingSource::Scratch("s".to_owned()),
                    },
                    radix_kir::Binding {
                        slot: 4,
                        source: BindingSource::Constants(block),
                    },
                    radix_kir::Binding {
                        slot: 5,
                        source: BindingSource::FaultRecord,
                    },
                ],
                StageSpan::Replicate,
            ),
            stage(
                "second",
                vec![
                    radix_kir::Binding {
                        slot: 0,
                        source: BindingSource::Param(bound_buffer("b1")),
                    },
                    radix_kir::Binding {
                        slot: 1,
                        source: BindingSource::Scratch("s".to_owned()),
                    },
                    radix_kir::Binding {
                        slot: 2,
                        source: BindingSource::Param(bound_buffer("b9")),
                    },
                ],
                StageSpan::First {
                    reason: SpanReason::Unstated,
                },
            ),
        ],
        extent_map: ExtentMap {
            entries: Vec::new(),
        },
        scratch: vec![Scratch {
            name: "s".to_owned(),
            elem: radix_kir::Type::Scalar(radix_kir::ScalarType::F32),
            len: Size::lit(8),
            init: ScratchInit::Zero,
        }],
    }
}

/// A genus argument (binding 2) sits between the resources in `bound`, so the
/// resource above it shifts by one; a name no resource declares resolves to
/// no position; scratch is keyed by index and shared by a non-`First` stage;
/// and exactly one stage binds the fault record.
#[test]
fn kir_launch_template_resolves_bound_positions_scratch_and_faults() {
    // Resources at bindings 1 and 3; binding 2 is the genus argument.
    let template = kir_launch_template(&record(), &[resource(1), resource(3)], &[2]);
    assert_eq!(template.fault_stages, 1);
    assert_eq!(template.stages.len(), 2);
    assert!(template.stages[0].fault);
    assert!(!template.stages[1].fault);
    assert_eq!(template.scratch.len(), 1);
    assert_eq!(template.scratch[0].elem_bytes, Some(4));
    assert!(
        template.scratch[0].shared,
        "a replicated stage reads the scratch, so every partition's copy must be current"
    );

    assert!(matches!(
        template.stages[0].bindings.as_slice(),
        [
            KirBindingTemplate::Bound(0),
            KirBindingTemplate::Bound(2),
            KirBindingTemplate::Bound(1),
            KirBindingTemplate::Scratch(Some(0)),
            KirBindingTemplate::Constants(0),
            KirBindingTemplate::FaultRecord,
        ]
    ));
    assert!(matches!(
        template.stages[1].bindings.as_slice(),
        [
            KirBindingTemplate::Bound(0),
            KirBindingTemplate::Scratch(Some(0)),
            KirBindingTemplate::Unbound,
        ]
    ));

    // The constants block carries the window, the extent's resolved slot and
    // the scalar's bound position, all resolved with the image: every folded
    // value rides the block, none a binding of its own.
    let constants = &template.stages[0].constants;
    assert_eq!(constants.len(), 1);
    assert!(matches!(constants[0][0], KirConstantTemplate::Window));
    assert!(matches!(
        constants[0][1],
        KirConstantTemplate::Extent(radix_kir::SlotSize::Extent {
            slot: Some(1),
            axis: 0,
            ..
        })
    ));
    assert!(matches!(
        constants[0][2],
        KirConstantTemplate::Scalar { slot: Some(2) }
    ));
}
