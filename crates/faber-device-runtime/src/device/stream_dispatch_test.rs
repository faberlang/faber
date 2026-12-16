use super::{StreamCandidate, StreamDecision, kir_stage_stream_words, stream_view_bytes};
use radix_device_core::runtime::{
    InlineWord, LaunchGeometry, PartitionBinding, PartitionOperation,
};
use std::num::NonZeroU64;

#[test]
fn stream_input_selects_the_view_not_the_backing_prefix() {
    let bytes = vec![10, 11, 20, 21, 30, 31, 40, 41];
    assert_eq!(
        stream_view_bytes(bytes.clone(), 1, 2, 2),
        Some(vec![20, 21, 30, 31])
    );
    assert_eq!(
        stream_view_bytes(bytes.clone(), 0, 4, 2),
        Some(bytes.clone())
    );
    assert_eq!(stream_view_bytes(bytes.clone(), -1, 1, 2), None);
    assert_eq!(stream_view_bytes(bytes.clone(), 3, 2, 2), None);
    assert_eq!(stream_view_bytes(bytes, 0, u64::MAX, 2), None);
}

fn candidate() -> StreamCandidate {
    StreamCandidate {
        chunk: NonZeroU64::new(4),
        supported_device: true,
        partitions: 1,
        backing_bytes: 8,
        element_bytes: 4,
        fault_record: false,
        private_operation: Ok(PartitionOperation::Lanes {
            lanes: 2,
            bindings: Vec::new(),
            fault_binding: None,
        }),
        lane_range_arg: Some(radix_device_core::runtime::InlineWord {
            argument: 0,
            offset_bytes: 0,
        }),
        entry: "entry".into(),
        geometry: Some(LaunchGeometry::new([1, 1, 1], [1, 1, 1])),
        input_device_current: false,
        halo: false,
    }
}

fn reason(candidate: StreamCandidate) -> String {
    match StreamDecision::decide(candidate) {
        StreamDecision::Fallback(reason) => reason.as_str().to_owned(),
        StreamDecision::Off => "off".to_owned(),
        StreamDecision::Stream { .. } => "stream".to_owned(),
    }
}

#[test]
fn fallback_device_not_streamable_id_is_stable() {
    let mut candidate = candidate();
    candidate.supported_device = false;
    assert_eq!(reason(candidate), "device_not_streamable");
}

#[test]
fn fallback_no_partitions_id_is_stable() {
    let mut candidate = candidate();
    candidate.partitions = 0;
    assert_eq!(reason(candidate), "no_partitions");
}

#[test]
fn fallback_partitions_above_one_id_is_stable() {
    let mut candidate = candidate();
    candidate.partitions = 2;
    assert_eq!(reason(candidate), "partitions_above_one");
}

#[test]
fn fallback_facts_unproven_id_is_stable() {
    let mut candidate = candidate();
    candidate.private_operation = Err(Some("private_partition_facts_unproven".into()));
    assert_eq!(reason(candidate), "facts_unproven");
}

#[test]
fn fallback_fault_record_id_is_stable() {
    let mut candidate = candidate();
    candidate.fault_record = true;
    assert_eq!(reason(candidate), "fault_record");
}

#[test]
fn fallback_multi_stage_id_is_stable() {
    let mut candidate = candidate();
    candidate.geometry = None;
    assert_eq!(reason(candidate), "multi_stage");
}

#[test]
fn fallback_lane_range_absent_id_is_stable() {
    let mut candidate = candidate();
    candidate.lane_range_arg = None;
    assert_eq!(reason(candidate), "lane_range_absent");
}

#[test]
fn fallback_input_device_current_id_is_stable() {
    let mut candidate = candidate();
    candidate.input_device_current = true;
    assert_eq!(reason(candidate), "input_device_current");
}

#[test]
fn fallback_halo_id_is_stable() {
    let mut candidate = candidate();
    candidate.halo = true;
    assert_eq!(reason(candidate), "halo");
}

#[test]
fn fallback_chunk_below_element_id_is_stable() {
    let mut candidate = candidate();
    candidate.element_bytes = 8;
    assert_eq!(reason(candidate), "chunk_below_element");
}

#[test]
fn stream_decision_requires_a_whole_workgroup_per_chunk() {
    let mut too_small = candidate();
    too_small.chunk = NonZeroU64::new(31);
    too_small.backing_bytes = 100;
    too_small.geometry = Some(LaunchGeometry::new([4, 1, 1], [8, 1, 1]));
    assert_eq!(reason(too_small), "chunk_below_element");

    let mut exact = candidate();
    exact.chunk = NonZeroU64::new(32);
    exact.backing_bytes = 100;
    exact.geometry = Some(LaunchGeometry::new([4, 1, 1], [8, 1, 1]));
    assert_eq!(reason(exact), "stream");

    let mut unknown_width = candidate();
    unknown_width.element_bytes = 0;
    assert_eq!(reason(unknown_width), "chunk_below_element");
}

#[test]
fn stream_decision_is_off_without_configuration_or_when_backing_fits() {
    let mut absent = candidate();
    absent.chunk = None;
    assert_eq!(reason(absent), "off");
    let mut fits = candidate();
    fits.backing_bytes = 4;
    assert_eq!(reason(fits), "off");
}

#[test]
fn stream_decision_admits_only_a_lane_operation_with_a_range() {
    assert_eq!(reason(candidate()), "stream");
}

#[test]
fn stream_receipt_accumulates_timing_and_poison() {
    use crate::receipt::StreamReceipt;
    use radix_device_core::stream::StreamOutcome;
    let mut receipt = StreamReceipt::default();
    let mut outcome = StreamOutcome {
        calls: 2,
        chunks: 2,
        chunk_bytes: 64,
        inter_chunk_idle_ns: Some(7),
        streamed_h2d_bytes: 10,
        streamed_d2h_bytes: 11,
        ..Default::default()
    };
    receipt.accumulate(&outcome);
    assert_eq!(receipt.inter_chunk_idle_ns, Some(7));
    outcome.chunk_bytes = 32;
    outcome.inter_chunk_idle_ns = Some(5);
    receipt.accumulate(&outcome);
    assert_eq!(receipt.inter_chunk_idle_ns, Some(12));
    assert_eq!(
        (
            receipt.launches,
            receipt.chunks,
            receipt.h2d_bytes,
            receipt.d2h_bytes,
            receipt.chunk_bytes
        ),
        (4, 4, 20, 22, 64)
    );
    outcome.inter_chunk_idle_ns = None;
    receipt.accumulate(&outcome);
    outcome.inter_chunk_idle_ns = Some(1);
    receipt.accumulate(&outcome);
    assert_eq!(receipt.inter_chunk_idle_ns, None);
    let mut untimed_first = StreamReceipt::default();
    outcome.inter_chunk_idle_ns = None;
    untimed_first.accumulate(&outcome);
    outcome.inter_chunk_idle_ns = Some(1);
    untimed_first.accumulate(&outcome);
    assert_eq!(untimed_first.inter_chunk_idle_ns, None);
}

fn split_lanes_stage(
    constants: Vec<radix_kir::ConstantEntry>,
    span: radix_kir::StageSpan,
) -> radix_kir::StageRecord {
    use radix_kir::{
        Access, Binding, BindingSource, BoundParam, ConstantsBlock, Launch, ScalarType, Size,
        StageRecord,
    };
    let buf = |slot, name: &str, access| Binding {
        slot,
        source: BindingSource::Param(BoundParam::buffer(name, ScalarType::F32, access)),
    };
    StageRecord {
        no_buffer_reads: false,
        wide_buffers: Vec::new(),
        entry: "copy_lanes".to_owned(),
        launch: Launch::linear(Size::lit(8192), Size::lit(64)),
        bindings: vec![
            buf(0, "b0", Access::Read),
            buf(1, "b1", Access::Write),
            Binding {
                slot: 2,
                source: BindingSource::Constants(ConstantsBlock {
                    name: "c0".to_owned(),
                    size: 40,
                    entries: constants,
                }),
            },
        ],
        span,
    }
}

fn lane_bindings() -> Vec<PartitionBinding> {
    vec![
        PartitionBinding {
            argument: 0,
            origin_argument: None,
            element_bytes: 4,
            elements: 8192,
            read_offsets: None,
            written: false,
        },
        PartitionBinding {
            argument: 1,
            origin_argument: None,
            element_bytes: 4,
            elements: 8192,
            read_offsets: None,
            written: true,
        },
    ]
}

#[test]
fn kir_stage_stream_words_populates_slab_origins_for_every_windowed_binding() {
    use radix_kir::{ConstantEntry, ConstantValue, StageSpan};
    let stage = split_lanes_stage(
        vec![
            ConstantEntry {
                offset: 0,
                value: ConstantValue::Window("window".to_owned()),
            },
            ConstantEntry {
                offset: 8,
                value: ConstantValue::SlabOrigin {
                    buffer: "b0".to_owned(),
                },
            },
            ConstantEntry {
                offset: 24,
                value: ConstantValue::SlabOrigin {
                    buffer: "b1".to_owned(),
                },
            },
        ],
        StageSpan::SplitLanes {
            range: "window".to_owned(),
            lanes: radix_kir::Size::lit(8192),
            owned: Vec::new(),
            reads: Vec::new(),
        },
    );
    let mut bindings = lane_bindings();
    let window = kir_stage_stream_words(&stage, &mut bindings);
    assert_eq!(
        window,
        Some(InlineWord {
            argument: 2,
            offset_bytes: 0,
        })
    );
    assert_eq!(
        bindings[0].origin_argument,
        Some(InlineWord {
            argument: 2,
            offset_bytes: 8,
        })
    );
    assert_eq!(
        bindings[1].origin_argument,
        Some(InlineWord {
            argument: 2,
            offset_bytes: 24,
        })
    );
}

#[test]
fn kir_stage_stream_words_refuses_when_any_windowed_binding_lacks_slab_origin() {
    use radix_kir::{ConstantEntry, ConstantValue, StageSpan};
    let stage = split_lanes_stage(
        vec![
            ConstantEntry {
                offset: 0,
                value: ConstantValue::Window("window".to_owned()),
            },
            ConstantEntry {
                offset: 8,
                value: ConstantValue::SlabOrigin {
                    buffer: "b0".to_owned(),
                },
            },
        ],
        StageSpan::SplitLanes {
            range: "window".to_owned(),
            lanes: radix_kir::Size::lit(8192),
            owned: Vec::new(),
            reads: Vec::new(),
        },
    );
    let mut bindings = lane_bindings();
    assert_eq!(kir_stage_stream_words(&stage, &mut bindings), None);
    assert!(bindings.iter().all(|b| b.origin_argument.is_none()));
}

#[test]
fn kir_stage_stream_words_refuses_unspanned_stage() {
    use radix_kir::{ConstantEntry, ConstantValue, SpanReason, StageSpan};
    let stage = split_lanes_stage(
        vec![
            ConstantEntry {
                offset: 0,
                value: ConstantValue::SlabOrigin {
                    buffer: "b0".to_owned(),
                },
            },
            ConstantEntry {
                offset: 16,
                value: ConstantValue::SlabOrigin {
                    buffer: "b1".to_owned(),
                },
            },
        ],
        StageSpan::First {
            reason: SpanReason::Staged,
        },
    );
    let mut bindings = lane_bindings();
    assert_eq!(kir_stage_stream_words(&stage, &mut bindings), None);
}
