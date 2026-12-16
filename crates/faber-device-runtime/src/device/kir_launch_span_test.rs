//! The runtime span of a KIR stage, from its dispatch record.

use super::{
    KirConstantTemplate, KirScratchTemplate, KirStageTemplate, LaunchSlot, SlotBytes, binding_slot,
    kir_launch_span, kir_launch_template, pack_constants,
};
use radix_device_core::runtime::{InlineWord, LaunchSpan, SlabReadWindow, UnitExtent};
use radix_kir::constants_block::{ConstantEntry, ConstantValue, ConstantsBlock};
use radix_kir::program::{ReadWindow, RelativeRead};
use radix_kir::{
    Access, Binding, BindingSource, ExtentBindings, Launch, OwnedWrite, Param, ResolvedStage,
    ScalarType, Size, SpanReason, StageRecord, StageSpan, WriteTarget,
};

fn buffer(slot: u32, name: &str, access: Access) -> Binding {
    Binding {
        slot,
        source: BindingSource::Param(radix_kir::BoundParam::buffer(name, ScalarType::F32, access)),
    }
}

fn scratch(slot: u32, name: &str) -> Binding {
    Binding {
        slot,
        source: BindingSource::Scratch(name.to_owned()),
    }
}

fn range(slot: u32, name: &str) -> Binding {
    Binding {
        slot,
        source: BindingSource::Constants(block(vec![(0, ConstantValue::Window(name.to_owned()))])),
    }
}

fn stage(bindings: Vec<Binding>, span: StageSpan) -> StageRecord {
    StageRecord {
        no_buffer_reads: false,
        wide_buffers: Vec::new(),
        entry: "k".to_owned(),
        launch: Launch::linear(Size::lit(128), Size::lit(4)),
        bindings,
        span,
    }
}

/// The stage as the dispatcher resolves it, with the same slot function.
fn resolved(stage: &StageRecord) -> ResolvedStage {
    stage.resolve(&mut binding_slot)
}

fn slot(span_bytes: u64) -> LaunchSlot {
    LaunchSlot::Buffer {
        id: 1,
        offset: 0,
        span_bytes,
    }
}

/// A stage's launch template, with a later replicated stage reading each
/// scratch named in `shared` so the template marks those declarations shared.
fn template_for(
    stage_record: &StageRecord,
    shared: &[&str],
) -> (KirStageTemplate, Vec<KirScratchTemplate>) {
    use radix_kir::{
        ClassPredicate, DispatchRecord, ExtentMap, Scratch, ScratchInit, TargetId, Type,
    };
    let mut names: Vec<&str> = stage_record
        .bindings
        .iter()
        .filter_map(|binding| match &binding.source {
            BindingSource::Scratch(name) => Some(name.as_str()),
            _ => None,
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    let scratch: Vec<Scratch> = names
        .iter()
        .map(|name| Scratch {
            name: (*name).to_owned(),
            elem: Type::Scalar(ScalarType::F32),
            len: Size::lit(4),
            init: ScratchInit::Undefined,
        })
        .collect();
    let later: Vec<Binding> = names
        .iter()
        .filter(|name| shared.contains(name))
        .map(|name| Binding {
            slot: 0,
            source: BindingSource::Scratch((*name).to_owned()),
        })
        .collect();
    let mut stages = vec![stage_record.clone()];
    if !later.is_empty() {
        stages.push(stage(later, StageSpan::Replicate));
    }
    let record = DispatchRecord {
        program: "k".to_owned(),
        target: TargetId::new("nvptx-sm80"),
        selection: ClassPredicate::Always,
        stages,
        extent_map: ExtentMap {
            entries: Vec::new(),
        },
        scratch,
    };
    let template = kir_launch_template(&record, &[], &[]);
    (template.stages[0].clone(), template.scratch)
}

/// [`kir_launch_span`] with the template its stage's record resolves.
fn span_for(
    stage: &StageRecord,
    _resolved: &ResolvedStage,
    slots: &[LaunchSlot],
    extents: &ExtentBindings,
    shared: &[&str],
) -> Result<LaunchSpan, String> {
    span_for_halos(stage, slots, extents, shared, &[])
}

/// [`span_for`] with the planned halo of each resource binding.
fn span_for_halos(
    stage: &StageRecord,
    slots: &[LaunchSlot],
    extents: &ExtentBindings,
    shared: &[&str],
    halos: &[(u32, u64)],
) -> Result<LaunchSpan, String> {
    let (template, scratch) = template_for(stage, shared);
    kir_launch_span(
        stage,
        &template,
        &resolved(stage),
        slots,
        extents,
        halos,
        &scratch,
    )
}

/// A `First` stage's written buffers are current everywhere afterwards; its
/// scratch stays on the first partition unless a later split or replicated
/// stage reads it.
#[test]
fn a_first_stage_keeps_scratch_local_unless_a_later_stage_reads_it() {
    let record = stage(
        vec![
            buffer(0, "b0", Access::Read),
            buffer(1, "b1", Access::Write),
            scratch(2, "partials"),
            scratch(3, "carries"),
        ],
        StageSpan::First {
            reason: SpanReason::Staged,
        },
    );
    let slots = [slot(64), slot(64), slot(16), slot(8)];
    let shared = ["carries"];
    let span = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &shared,
    )
    .unwrap();
    let LaunchSpan::First { written, local, .. } = span else {
        panic!("{span:?}");
    };
    let written: Vec<usize> = written.iter().map(|range| range.argument).collect();
    assert_eq!(written, [1, 3]);
    assert_eq!(local, [2]);
}

/// A split's window argument is the binding of the range it names, not the
/// last range of the stage.
#[test]
fn a_split_binds_the_window_it_names() {
    let record = stage(
        vec![
            range(0, "other"),
            buffer(1, "b1", Access::Write),
            range(2, "rows"),
            range(3, "late"),
        ],
        StageSpan::SplitWorkgroups {
            range: "rows".to_owned(),
            workgroups_per_unit: 1,
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("b1".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(16),
                total_bytes: Size::lit(60),
            }],
            reads: Vec::new(),
        },
    );
    let slots = [
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        slot(64),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let span = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap();
    let LaunchSpan::SplitWorkgroups {
        range_arg,
        own_writes,
        ..
    } = span
    else {
        panic!("{span:?}");
    };
    assert_eq!(
        range_arg,
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        }
    );
    assert_eq!(own_writes[0].argument, 1);
    assert_eq!(own_writes[0].bytes_per_unit, 16);
    assert_eq!(own_writes[0].extent, UnitExtent::Clipped(60));
}

#[test]
fn a_mirrored_owned_write_maps_to_a_mirrored_unit_extent() {
    let record = stage(
        vec![range(0, "units"), buffer(1, "output", Access::Write)],
        StageSpan::SplitWorkgroups {
            range: "units".to_owned(),
            workgroups_per_unit: 1,
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("output".to_owned()),
                order: radix_kir::UnitOrder::Mirrored,
                bytes_per_unit: Size::lit(16),
                total_bytes: Size::lit(60),
            }],
            reads: Vec::new(),
        },
    );
    let slots = [LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])), slot(64)];
    let span = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap();
    let LaunchSpan::SplitWorkgroups { own_writes, .. } = span else {
        panic!("{span:?}");
    };
    assert_eq!(own_writes[0].extent, UnitExtent::Mirrored(60));
}

fn fault_record(slot: u32) -> Binding {
    Binding {
        slot,
        source: BindingSource::FaultRecord,
    }
}

fn record_slot() -> LaunchSlot {
    LaunchSlot::Record {
        id: 2,
        offset: 0,
        span_bytes: radix_device_core::runtime::FAULT_RECORD_BYTES,
    }
}

fn lane_split(bindings: Vec<Binding>, lanes: u64) -> StageRecord {
    stage(
        bindings,
        StageSpan::SplitLanes {
            range: "lanes".to_owned(),
            lanes: Size::lit(lanes),
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("b1".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(4),
                total_bytes: Size::lit(4 * lanes),
            }],
            reads: Vec::new(),
        },
    )
}

#[test]
fn a_workgroup_slab_read_uses_the_read_window_not_the_owned_output_unit() {
    let record = stage(
        vec![
            buffer(0, "weight", Access::Read),
            buffer(1, "output", Access::Write),
            range(2, "rows"),
            Binding {
                slot: 3,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "weight".to_owned(),
                    },
                )])),
            },
            Binding {
                slot: 4,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "output".to_owned(),
                    },
                )])),
            },
        ],
        StageSpan::SplitWorkgroups {
            range: "rows".to_owned(),
            workgroups_per_unit: 1,
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("output".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                // Two f32 output rows per unit: deliberately smaller than
                // the corresponding two whole K=4 f32 weight rows.
                bytes_per_unit: Size::lit(8),
                total_bytes: Size::lit(32),
            }],
            reads: vec![ReadWindow {
                target: WriteTarget::Buffer("weight".to_owned()),
                relative: Some(RelativeRead {
                    // 2 rows × K=4 × 4-byte weight elements.
                    bytes_per_unit: Size::lit(32),
                    before_bytes: Size::lit(0),
                    after_bytes: Size::lit(0),
                    align_rows: 1,
                }),
                absolute: None,
            }],
        },
    );
    let slots = [
        slot(8 * 4 * 4),
        slot(8 * 4),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let span = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .expect("stated slab read maps to its own byte window");
    let LaunchSpan::SplitWorkgroups {
        own_writes,
        slab_bindings,
        ..
    } = span
    else {
        panic!("a split workgroup span");
    };
    assert_eq!(own_writes[0].bytes_per_unit, 8);
    assert!(matches!(
        slab_bindings[0].read_window,
        Some(SlabReadWindow::LocalHalo {
            bytes_per_unit: 32,
            before_bytes: 0,
            after_bytes: 0,
            align_units: 1,
        })
    ));
    assert_eq!(slab_bindings[1].read_window, None);
}

/// A lane split that can fault names the binding of its record, so each partition's record is
/// combined whole by the lowest lane; its window argument and owned writes stay by name.
#[test]
fn a_lane_split_that_faults_names_its_fault_record() {
    let record = lane_split(
        vec![
            buffer(0, "b1", Access::Write),
            fault_record(1),
            range(2, "lanes"),
        ],
        100,
    );
    let slots = [
        slot(400),
        record_slot(),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let span = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap();
    let LaunchSpan::Split {
        lane_range_arg,
        lanes,
        own_writes,
        fault_records,
        ..
    } = span
    else {
        panic!("{span:?}");
    };
    assert_eq!(
        (lane_range_arg, lanes),
        (
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            100,
        )
    );
    assert_eq!(own_writes[0].argument, 0);
    assert_eq!(fault_records, [1]);
    // A split with no record combines none.
    let quiet = lane_split(vec![buffer(0, "b1", Access::Write), range(1, "lanes")], 100);
    let slots = [slot(400), LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8]))];
    let LaunchSpan::Split { fault_records, .. } = span_for(
        &quiet,
        &resolved(&quiet),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap() else {
        panic!("a lane split");
    };
    assert!(fault_records.is_empty());
}

/// The lane word of a fault record numbers a lane in 63 bits across every partition's lanes: a
/// faulting split of more lanes is refused by name.
#[test]
fn a_faulting_lane_split_past_the_lane_word_is_refused() {
    let record = lane_split(
        vec![
            buffer(0, "b1", Access::Write),
            fault_record(1),
            range(2, "lanes"),
        ],
        radix_kir::FAULT_LANE_LIMIT + 1,
    );
    let slots = [
        slot(400),
        record_slot(),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let error = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap_err();
    assert!(error.contains("fault record"), "{error}");
}

/// A workgroup split numbers a fault's lane by its own launch, so partitions cannot be ordered:
/// it is refused by name when it writes a record.
#[test]
fn a_faulting_workgroup_split_is_refused_by_name() {
    let record = stage(
        vec![
            buffer(0, "b1", Access::Write),
            fault_record(1),
            range(2, "rows"),
        ],
        StageSpan::SplitWorkgroups {
            range: "rows".to_owned(),
            workgroups_per_unit: 1,
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("b1".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(16),
                total_bytes: Size::lit(64),
            }],
            reads: Vec::new(),
        },
    );
    let slots = [
        slot(64),
        record_slot(),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let error = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap_err();
    assert!(error.contains("workgroup split"), "{error}");
}

/// A first-partition stage writes its fault record on the first partition: the record is
/// broadcast with the written buffers so the host reads it wherever it asks.
#[test]
fn a_first_stage_broadcasts_its_fault_record() {
    let record = stage(
        vec![buffer(0, "b1", Access::Write), fault_record(1)],
        StageSpan::First {
            reason: SpanReason::Staged,
        },
    );
    let slots = [slot(64), record_slot()];
    let LaunchSpan::First { written, .. } = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap() else {
        panic!("a first-partition stage");
    };
    let ranges: Vec<(usize, u64)> = written.iter().map(|w| (w.argument, w.len_bytes)).collect();
    assert_eq!(ranges, [(0, 64), (1, 16)]);
}

fn block(entries: Vec<(u32, ConstantValue)>) -> ConstantsBlock {
    ConstantsBlock {
        name: "stage".to_owned(),
        entries: entries
            .into_iter()
            .map(|(offset, value)| ConstantEntry { offset, value })
            .collect(),
        size: 24,
    }
}

/// The window and the origins may sit inside the stage's constants block: each
/// is an inline word at the block's argument and the entry's offset.
#[test]
fn a_window_and_origins_inside_a_block_are_inline_words() {
    let origin = |buffer: &str| ConstantValue::SlabOrigin {
        buffer: buffer.to_owned(),
    };
    let owned = || {
        vec![OwnedWrite {
            target: WriteTarget::Buffer("b0".to_owned()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(16),
            total_bytes: Size::lit(16),
        }]
    };
    let bindings = || {
        vec![
            buffer(0, "b0", Access::Write),
            Binding {
                slot: 1,
                source: BindingSource::Constants(block(vec![
                    (0, ConstantValue::Window("window".to_owned())),
                    (8, origin("b0")),
                ])),
            },
        ]
    };
    let slots = [slot(64), LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 24]))];
    let workgroups = stage(
        bindings(),
        StageSpan::SplitWorkgroups {
            range: "window".to_owned(),
            workgroups_per_unit: 1,
            owned: owned(),
            reads: Vec::new(),
        },
    );
    let span = span_for(
        &workgroups,
        &resolved(&workgroups),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap();
    let LaunchSpan::SplitWorkgroups {
        range_arg,
        own_writes,
        slab_bindings,
        ..
    } = span
    else {
        panic!("{span:?}");
    };
    assert_eq!(
        range_arg,
        InlineWord {
            argument: 1,
            offset_bytes: 0,
        }
    );
    assert_eq!(own_writes[0].argument, 0);
    assert_eq!(
        slab_bindings[0].origin_argument,
        InlineWord {
            argument: 1,
            offset_bytes: 8,
        }
    );

    let lanes = stage(
        bindings(),
        StageSpan::SplitLanes {
            range: "window".to_owned(),
            lanes: Size::lit(4),
            owned: owned(),
            reads: Vec::new(),
        },
    );
    let span = span_for(
        &lanes,
        &resolved(&lanes),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap();
    let LaunchSpan::Split {
        lane_range_arg,
        slab_bindings,
        ..
    } = span
    else {
        panic!("{span:?}");
    };
    assert_eq!(
        lane_range_arg,
        InlineWord {
            argument: 1,
            offset_bytes: 0,
        }
    );
    assert_eq!(
        slab_bindings[0].origin_argument,
        InlineWord {
            argument: 1,
            offset_bytes: 8,
        }
    );
}

/// A lane kernel whose extent is literal binds its window and slab origin as
/// entries of one constants block: each is an inline word at that argument and the slot's
/// own byte offset, and the split resolves rather than refusing.
#[test]
fn a_window_and_origin_in_a_constants_param_are_inline_words() {
    let bindings = vec![
        buffer(0, "b0", Access::Read),
        buffer(1, "b1", Access::Write),
        Binding {
            slot: 2,
            source: BindingSource::Constants(block(vec![
                (0, ConstantValue::Window("lanes".to_owned())),
                (
                    8,
                    ConstantValue::SlabOrigin {
                        buffer: "b1".to_owned(),
                    },
                ),
            ])),
        },
    ];
    let record = stage(
        bindings,
        StageSpan::SplitLanes {
            range: "lanes".to_owned(),
            lanes: Size::lit(64),
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("b1".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(4),
                total_bytes: Size::lit(256),
            }],
            reads: Vec::new(),
        },
    );
    let slots = [
        slot(256),
        slot(256),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 16])),
    ];
    let span = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .expect("the window and origin in a constants param are found");
    let LaunchSpan::Split {
        lane_range_arg,
        slab_bindings,
        ..
    } = span
    else {
        panic!("{span:?}");
    };
    assert_eq!(
        lane_range_arg,
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        }
    );
    assert_eq!(
        slab_bindings[0].origin_argument,
        InlineWord {
            argument: 2,
            offset_bytes: 8,
        }
    );
}

/// The block packs the window and a replica origin as their eight bytes, an
/// extent as its 32-bit value, and a scalar as its bound bytes.
#[test]
fn pack_constants_writes_each_value_at_its_offset() {
    let params = vec![
        Param::Extent {
            buffer: "b0".to_owned(),
            axis: 0,
        },
        Param::Range {
            name: "window".to_owned(),
        },
        Param::Scalar {
            name: "scale".to_owned(),
            ty: radix_kir::Type::Scalar(ScalarType::F32),
        },
        Param::SlabOrigin {
            buffer: "b1".to_owned(),
        },
    ];
    let block = ConstantsBlock::layout("stage", &params).expect("the block lays out");
    let mut extents = ExtentBindings::new();
    extents.set_slot(0, &[7]);
    let scalar = 1.5f32.to_le_bytes().to_vec();
    let template = [
        KirConstantTemplate::Extent(radix_kir::SlotSize::Extent {
            slot: Some(0),
            axis: 0,
            buffer: "b0".to_owned(),
        }),
        KirConstantTemplate::Window,
        KirConstantTemplate::Scalar { slot: Some(0) },
        KirConstantTemplate::SlabOrigin,
    ];
    for bound in [
        LaunchSlot::Bytes(SlotBytes::from_slice(&scalar)),
        LaunchSlot::ScalarBuffer {
            id: 1,
            offset: 16,
            span_bytes: 4,
            bytes: SlotBytes::from_slice(&scalar),
        },
    ] {
        let mut bytes = Vec::new();
        pack_constants(&block, &template, &extents, &[bound], &mut bytes).expect("the block packs");
        assert_eq!(bytes.len(), usize::try_from(block.size).unwrap());
        assert_eq!(&bytes[0..4], &7u32.to_le_bytes());
        assert_eq!(&bytes[8..16], &super::span_plan::WHOLE_LANE_RANGE);
        assert_eq!(&bytes[16..20], &scalar[..]);
        assert_eq!(&bytes[24..40], &super::span_plan::REPLICA_SLAB_ORIGIN);
    }
}

/// A scalar the call bound as a buffer, or with the wrong number of bytes, is
/// refused by name rather than packed.
#[test]
fn pack_constants_refuses_a_scalar_that_is_not_bytes() {
    let block = ConstantsBlock {
        name: "stage".to_owned(),
        entries: vec![ConstantEntry {
            offset: 0,
            value: ConstantValue::Scalar {
                name: "scale".to_owned(),
                ty: ScalarType::F32,
            },
        }],
        size: 8,
    };
    let extents = ExtentBindings::new();
    let bound = [slot(64)];
    let template = [KirConstantTemplate::Scalar { slot: Some(0) }];
    let mut scratch = Vec::new();
    let error = pack_constants(&block, &template, &extents, &bound, &mut scratch)
        .expect_err("a buffer is not a scalar's bytes");
    assert!(error.contains("scale"), "{error}");
    assert!(error.contains("buffer"), "{error}");

    let bound = [LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 2]))];
    let mut scratch = Vec::new();
    let error = pack_constants(&block, &template, &extents, &bound, &mut scratch)
        .expect_err("two bytes are not a four-byte scalar");
    assert!(error.contains("scale"), "{error}");
    assert!(error.contains('2'), "{error}");
}

#[test]
fn a_lane_split_maps_stated_read_window_to_local_halo_and_skips_written() {
    let mut record = stage(
        vec![
            buffer(0, "b0", Access::Read),
            buffer(1, "b1", Access::Write),
            range(2, "lanes"),
            Binding {
                slot: 3,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "b0".to_owned(),
                    },
                )])),
            },
            Binding {
                slot: 4,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "b1".to_owned(),
                    },
                )])),
            },
        ],
        StageSpan::SplitLanes {
            range: "lanes".to_owned(),
            lanes: Size::lit(16),
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("b1".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(4),
                total_bytes: Size::lit(64),
            }],
            reads: vec![ReadWindow {
                target: WriteTarget::Buffer("b0".to_owned()),
                relative: Some(RelativeRead {
                    bytes_per_unit: Size::lit(4),
                    before_bytes: Size::lit(4),
                    after_bytes: Size::lit(4),
                    align_rows: 1,
                }),
                absolute: None,
            }],
        },
    );
    let slots = [
        slot(64),
        slot(64),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let span = span_for_halos(&record, &slots, &ExtentBindings::new(), &[], &[(0, 4)])
        .expect("lane split maps stated read window to LocalHalo");
    let LaunchSpan::Split { slab_bindings, .. } = span else {
        panic!("expected LaunchSpan::Split, got {span:?}");
    };
    assert_eq!(slab_bindings.len(), 2);
    assert_eq!(
        slab_bindings[0].read_window,
        Some(SlabReadWindow::LocalHalo {
            bytes_per_unit: 4,
            before_bytes: 4,
            after_bytes: 4,
            align_units: 1,
        })
    );
    assert_eq!(slab_bindings[1].read_window, None);
    if let StageSpan::SplitLanes { reads, .. } = &mut record.span {
        reads[0]
            .relative
            .as_mut()
            .expect("relative window")
            .align_rows = 32;
    }
    let span = span_for_halos(&record, &slots, &ExtentBindings::new(), &[], &[(0, 4)])
        .expect("aligned window maps to runtime");
    let LaunchSpan::Split { slab_bindings, .. } = span else {
        panic!("expected split")
    };
    assert!(matches!(
        slab_bindings[0].read_window,
        Some(SlabReadWindow::LocalHalo {
            align_units: 32,
            ..
        })
    ));
}

/// A lane split's stated absolute read is a named gather, whatever the planned
/// halo: an absolute window is not the partition's local margin.
#[test]
fn a_lane_split_maps_absolute_read_window_to_explicit_gather() {
    let record = stage(
        vec![
            buffer(0, "b0", Access::Read),
            buffer(1, "b1", Access::Write),
            range(2, "lanes"),
            Binding {
                slot: 3,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "b0".to_owned(),
                    },
                )])),
            },
            Binding {
                slot: 4,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "b1".to_owned(),
                    },
                )])),
            },
        ],
        StageSpan::SplitLanes {
            range: "lanes".to_owned(),
            lanes: Size::lit(16),
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("b1".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(4),
                total_bytes: Size::lit(64),
            }],
            reads: vec![ReadWindow {
                target: WriteTarget::Buffer("b0".to_owned()),
                relative: None,
                absolute: Some((Size::lit(0), Size::lit(4))),
            }],
        },
    );
    let slots = [
        slot(64),
        slot(64),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let span = span_for_halos(&record, &slots, &ExtentBindings::new(), &[], &[(0, 4)])
        .expect("lane split maps its absolute read to a gather");
    let LaunchSpan::Split { slab_bindings, .. } = span else {
        panic!("expected LaunchSpan::Split, got {span:?}");
    };
    assert_eq!(
        slab_bindings[0].read_window,
        Some(SlabReadWindow::ExplicitGather {
            offset_bytes: 0,
            len_bytes: 4,
        })
    );
    assert_eq!(slab_bindings[1].read_window, None);
}

/// A lane split whose relative read exceeds the planned halo on either side proves
/// no window, so the runtime refuses it by name instead of reading another partition.
#[test]
fn a_lane_split_leaves_a_window_outside_the_planned_halo_unproven() {
    let record = stage(
        vec![
            buffer(0, "b0", Access::Read),
            buffer(1, "b1", Access::Write),
            range(2, "lanes"),
            Binding {
                slot: 3,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "b0".to_owned(),
                    },
                )])),
            },
            Binding {
                slot: 4,
                source: BindingSource::Constants(block(vec![(
                    0,
                    ConstantValue::SlabOrigin {
                        buffer: "b1".to_owned(),
                    },
                )])),
            },
        ],
        StageSpan::SplitLanes {
            range: "lanes".to_owned(),
            lanes: Size::lit(16),
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("b1".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(4),
                total_bytes: Size::lit(64),
            }],
            reads: vec![ReadWindow {
                target: WriteTarget::Buffer("b0".to_owned()),
                relative: Some(RelativeRead {
                    bytes_per_unit: Size::lit(4),
                    before_bytes: Size::lit(8),
                    after_bytes: Size::lit(4),
                    align_rows: 1,
                }),
                absolute: None,
            }],
        },
    );
    let slots = [
        slot(64),
        slot(64),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])),
    ];
    let span = span_for_halos(&record, &slots, &ExtentBindings::new(), &[], &[(0, 4)])
        .expect("an unproven window is left to the runtime");
    let LaunchSpan::Split { slab_bindings, .. } = span else {
        panic!("expected LaunchSpan::Split, got {span:?}");
    };
    assert_eq!(slab_bindings[0].read_window, None);
    assert_eq!(slab_bindings[1].read_window, None);
}

#[test]
fn tiled_write_resolves_its_stride_and_refuses_mirrored_order() {
    let mut record = stage(
        vec![range(0, "units"), buffer(1, "output", Access::Write)],
        StageSpan::SplitWorkgroupsTiled {
            range: "units".to_owned(),
            workgroups_per_unit: 1,
            tile: radix_kir::WriteTile {
                rows: 4,
                columns: 2,
                stride_bytes: Size::lit(20),
            },
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("output".to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(16),
                total_bytes: Size::lit(60),
            }],
            reads: Vec::new(),
        },
    );
    let slots = [LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])), slot(64)];
    let span = span_for(
        &record,
        &resolved(&record),
        &slots,
        &ExtentBindings::new(),
        &[],
    )
    .unwrap();
    let LaunchSpan::SplitWorkgroups { own_writes, .. } = span else {
        panic!("{span:?}")
    };
    assert_eq!(
        own_writes[0].extent,
        UnitExtent::Tiled {
            rows: 4,
            columns: 2,
            stride_bytes: 20,
            total: 60
        }
    );
    let StageSpan::SplitWorkgroupsTiled { owned, .. } = &mut record.span else {
        unreachable!()
    };
    owned[0].order = radix_kir::UnitOrder::Mirrored;
    assert!(
        span_for(
            &record,
            &resolved(&record),
            &slots,
            &ExtentBindings::new(),
            &[]
        )
        .unwrap_err()
        .contains("ascending")
    );
}
