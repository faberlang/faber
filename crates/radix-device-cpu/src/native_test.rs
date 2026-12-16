//! The native boundary harness: the executable behavioural contract the
//! native route must keep. Until the callable JIT lands, the executor side
//! is played by mock executors over exactly the frozen descriptor — the
//! compiled code of the later units must satisfy these tests unchanged:
//!
//! - an ok status publishes only changed element-sized ranges (an unchanged
//!   store records nothing);
//! - a recoverable status publishes its pre-status writes and stores `lane
//!   + 1` into the site's slot, and never rolls the launch back;
//! - a status the wrapper cannot deliver — a recoverable one with no fault
//!   record — is refused before anything is published;
//! - a write target whose view is not a whole number of elements is refused
//!   by name before any code runs, and publication never panics on such a
//!   view;
//! - a fatal status publishes nothing, and the launch's buffers stay as
//!   they were;
//! - the wrapper refuses a call it cannot build before any code runs, and
//!   an empty lane interval runs no code;
//! - end to end through the runtime: a packed chunk executor gives
//!   byte-identical results at any worker count, and a recovered launch
//!   commits the chunks before the throwing lane and no later one, at any
//!   worker count.

use crate::engine::{Binding, ChunkPlace, DirectPtr};
use crate::native::{
    self, ChunkCall, ChunkStatus, FATAL_ARITHMETIC, FATAL_BOUNDS, FATAL_GATHER_BOUNDS, GatherRows,
    GatherSite, LANE_NONE, NativeSignature, run_native_chunk,
};
use crate::{CpuRuntime, Kernel, KernelEngine, KernelResult, LaunchContext};
use radix_device_core::backend::DeviceClass;
use radix_device_core::error::E_DEVICE_KERNEL_FAULT;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{Arg, LaunchGeometry, LaunchId, ModuleSource};
use radix_device_core::session::{DeviceSession, SessionHandle};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const ELEMENTS: usize = 1000;
const BLOCK: usize = 4;

/// One launch argument: a buffer view with its backing bytes, or inline
/// bytes.
enum Arg2 {
    View {
        id: u64,
        offset: usize,
        span: usize,
        data: Arc<Vec<u8>>,
    },
    Inline(Vec<u8>),
    Direct {
        id: u64,
        base: *mut u8,
        span: usize,
    },
}

/// A direct-write binding over bytes the test owns for the call's scope,
/// as the runtime owns a lent buffer for a launch.
fn direct(id: u64, data: &mut Vec<u8>) -> Arg2 {
    Arg2::Direct {
        id,
        base: data.as_mut_ptr(),
        span: data.len(),
    }
}

/// A buffer view of `span` bytes at `offset`, over a zeroed backing.
fn view(id: u64, offset: usize, span: usize) -> Arg2 {
    backed(id, offset, span, vec![0; 64])
}

/// A buffer view over the given backing bytes.
fn backed(id: u64, offset: usize, span: usize, data: Vec<u8>) -> Arg2 {
    Arg2::View {
        id,
        offset,
        span,
        data: Arc::new(data),
    }
}

/// A `LaunchContext` over hand-built bindings; the launch snapshot key is
/// fixed.
fn chunk_context(args: Vec<Arg2>) -> LaunchContext {
    let bindings: Vec<Binding> = args
        .into_iter()
        .map(|arg| match arg {
            Arg2::View {
                id,
                offset,
                span,
                data,
            } => Binding::Buffer {
                id,
                data,
                offset,
                span,
            },
            Arg2::Inline(bytes) => Binding::Bytes(bytes),
            Arg2::Direct { id, base, span } => Binding::Direct {
                id,
                base: crate::engine::DirectPtr { base },
                offset: 0,
                span,
            },
        })
        .collect();
    LaunchContext::new(
        LaunchId::new(1),
        7,
        ChunkPlace {
            chunk: 0,
            chunk_count: 1,
            partition: 0,
            partition_count: 1,
        },
        0..1,
        0..BLOCK as u64,
        LaunchGeometry::new([1, 1, 1], [BLOCK as u32, 1, 1]),
        bindings.into(),
    )
}

#[test]
fn malformed_buffer_views_and_write_origins_return_errors_instead_of_overflowing() {
    let context = chunk_context(vec![backed(1, usize::MAX, 1, vec![0; 1])]);
    assert!(context.buffer(0).is_err());

    let mut context = chunk_context(vec![backed(1, usize::MAX, 2, vec![0; 1])]);
    assert!(context.write(0, 1, &[1]).is_err());
}
/// A `LaunchContext` whose argument 0 is a lent direct write target over
/// `data` (view 0..len), followed by `extra` arguments. The launch snapshot
/// key is fixed, like [`chunk_context`].
fn direct_context(data: &mut [u8], extra: Vec<Arg2>) -> LaunchContext {
    let mut bindings: Vec<Binding> = extra
        .into_iter()
        .map(|arg| match arg {
            Arg2::View {
                id,
                offset,
                span,
                data,
            } => Binding::Buffer {
                id,
                data,
                offset,
                span,
            },
            Arg2::Inline(bytes) => Binding::Bytes(bytes),
            Arg2::Direct { id, base, span } => Binding::Direct {
                id,
                base: DirectPtr { base },
                offset: 0,
                span,
            },
        })
        .collect();
    bindings.insert(
        0,
        Binding::Direct {
            id: 9,
            base: DirectPtr {
                base: data.as_mut_ptr(),
            },
            offset: 0,
            span: data.len(),
        },
    );
    LaunchContext::new(
        LaunchId::new(1),
        7,
        ChunkPlace {
            chunk: 0,
            chunk_count: 1,
            partition: 0,
            partition_count: 1,
        },
        0..1,
        0..BLOCK as u64,
        LaunchGeometry::new([1, 1, 1], [BLOCK as u32, 1, 1]),
        bindings.into(),
    )
}

#[test]
fn a_direct_target_writes_the_live_buffer_in_place_and_publishes_nothing() {
    let mut host = vec![0_u8; 8];
    let mut context = direct_context(&mut host, Vec::new());
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    native::run_native_chunk(&mut context, "probe", &signature, 0..1, |call| {
        let args = call.args();
        assert!(args[0].is_target() && args[0].len == 8);
        assert!(
            std::ptr::eq(args[0].read, args[0].scratch.cast_const()),
            "read and scratch are the same live pointer"
        );
        store_element(call, 1, 7.0);
        ChunkStatus::ok()
    })
    .expect("a direct chunk runs");
    assert_eq!(
        &host[4..8],
        &7.0_f32.to_bits().to_le_bytes(),
        "the store landed in the host's live buffer"
    );
    assert!(
        recorded(context).is_empty(),
        "a direct target publishes nothing"
    );
}

#[test]
fn mixed_direct_and_scratch_targets_publish_in_binding_order() {
    for direct_first in [true, false] {
        let mut live = vec![0_u8; 8];
        let args = if direct_first {
            vec![direct(1, &mut live), view(2, 0, 8)]
        } else {
            vec![view(2, 0, 8), direct(1, &mut live)]
        };
        let mut context = chunk_context(args);
        let signature = NativeSignature {
            element_of: vec![Some(4), Some(4)],
            fault_record: None,
            kir_record: false,
            gather: Vec::new(),
        };
        native::run_native_chunk(&mut context, "mixed", &signature, 0..1, |call| {
            for (index, arg) in call.args_mut().iter_mut().enumerate() {
                // SAFETY: each descriptor owns its target for this call.
                let bytes = unsafe { arg.scratch_bytes() }.expect("write target");
                bytes[4..8].copy_from_slice(&(index as u32 + 1).to_le_bytes());
            }
            ChunkStatus::ok()
        })
        .expect("mixed targets run");
        let direct_value: u32 = if direct_first { 1 } else { 2 };
        let scratch_value: u32 = if direct_first { 2 } else { 1 };
        assert_eq!(&live[4..8], &direct_value.to_le_bytes());
        assert_eq!(
            recorded(context),
            vec![(2, 4, scratch_value.to_le_bytes().to_vec())]
        );
    }
}

#[test]
fn a_direct_target_that_is_not_whole_elements_is_refused_before_any_code_runs() {
    let must_not_run = |_: &mut ChunkCall| -> ChunkStatus {
        panic!("no executor code may run for a refused call")
    };
    // A 6 B live view of 4 B elements: the trailing 2 B are not an element.
    let mut host = vec![0_u8; 6];
    let mut context = direct_context(&mut host, Vec::new());
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, must_not_run)
        .expect_err("a partial element has no whole form to write");
    assert!(
        error.contains("write target 0") && error.contains("6 B") && error.contains("4 B"),
        "the refusal names the target and its element width: {error}"
    );
    assert!(recorded(context).is_empty());
}

#[test]
fn a_direct_target_on_a_stage_that_binds_a_fault_record_is_refused() {
    let must_not_run = |_: &mut ChunkCall| -> ChunkStatus {
        panic!("no executor code may run for a refused call")
    };
    let mut host = vec![0_u8; 8];
    let mut context = direct_context(&mut host, vec![view(2, 0, 4)]);
    let signature = NativeSignature {
        element_of: vec![Some(4), None],
        fault_record: Some(1),
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, must_not_run)
        .expect_err("a recoverable-stop stage cannot write in place");
    assert!(
        error.contains("direct write target 0") && error.contains("fault record"),
        "{error}"
    );
    assert!(recorded(context).is_empty());
}

#[test]
fn a_direct_binding_a_signature_names_read_only_is_refused() {
    let must_not_run = |_: &mut ChunkCall| -> ChunkStatus {
        panic!("no executor code may run for a refused call")
    };
    let mut host = vec![0_u8; 8];
    let mut context = direct_context(&mut host, Vec::new());
    let signature = NativeSignature {
        element_of: vec![None],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, must_not_run)
        .expect_err("a lent buffer is a write target, never a read view");
    assert!(
        error.contains("direct write target 0 is a read-only binding"),
        "{error}"
    );
    assert!(recorded(context).is_empty());
}

#[test]
fn a_fatal_status_preserves_direct_stores_before_failure() {
    let mut host = vec![0_u8; 8];
    let mut context = direct_context(&mut host, Vec::new());
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, |call| {
        store_element(call, 0, 3.0);
        ChunkStatus {
            kind: native::STATUS_FATAL,
            lane: 0,
            detail: native::FATAL_ARITHMETIC,
        }
    })
    .expect_err("a fatal status fails the chunk");
    assert!(
        error.contains("lane 0") && error.contains("checked arithmetic"),
        "{error}"
    );
    assert_eq!(
        &host[0..4],
        &3.0_f32.to_bits().to_le_bytes(),
        "the direct contract: a fatal status leaves the lent buffer as the body left it"
    );
    assert!(recorded(context).is_empty());
}

/// The recorded writes of `context`, as `(buffer, start, bytes)`.
fn recorded(context: LaunchContext) -> Vec<(u64, usize, Vec<u8>)> {
    context
        .into_writes()
        .into_iter()
        .map(|write| (write.buffer, write.start, write.bytes))
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn square_signature() -> NativeSignature {
    NativeSignature {
        element_of: vec![None, Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    }
}

/// `out[lane] = in[lane]^2 + 0.5` over the descriptor only: lanes 0 and 3
/// store their own value back unchanged, lanes 1 and 2 change (adjacent, so
/// publication coalesces them).
fn partial_square(call: &mut ChunkCall) -> ChunkStatus {
    let lanes = call.lanes();
    let input = unsafe { call.args()[0].read_bytes() }.to_vec();
    let out = unsafe {
        call.args_mut()[1]
            .scratch_bytes()
            .expect("square binds one write target")
    };
    for lane in lanes {
        let at = lane as usize * 4;
        let value = f32::from_bits(u32::from_le_bytes(
            input[at..at + 4].try_into().expect("4 bytes"),
        ));
        let next = match lane {
            1 => 30.0,
            2 => 40.0,
            _ => value,
        };
        out[at..at + 4].copy_from_slice(&next.to_bits().to_le_bytes());
    }
    ChunkStatus::ok()
}

/// The launch snapshot of the write target: the values the partial square
/// leaves alone must diff as nothing.
fn square_snapshot() -> Vec<u8> {
    f32_bytes(&[1.0, 2.0, 3.0, 4.0])
}

#[test]
fn an_ok_status_publishes_only_changed_element_ranges_and_skips_unchanged_stores() {
    let mut context = chunk_context(vec![
        Arg2::Inline(square_snapshot()),
        backed(2, 0, 16, square_snapshot()),
    ]);
    native::run_native_chunk(
        &mut context,
        "square",
        &square_signature(),
        0..4,
        partial_square,
    )
    .expect("the chunk runs");
    assert_eq!(
        recorded(context),
        vec![(2, 4, f32_bytes(&[30.0, 40.0]))],
        "lanes 0 and 3 stored their own bytes back and record nothing; \
         lanes 1 and 2 coalesce into one element-aligned range"
    );
}

/// Eight f32 elements `0.0 .. 7.0` as a launch snapshot.
fn ramp_snapshot() -> Vec<u8> {
    f32_bytes(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
}

/// Store `value` into element `element` of the first write target's scratch.
fn store_element(call: &mut ChunkCall, element: usize, value: f32) {
    let out = unsafe {
        call.args_mut()[0]
            .scratch_bytes()
            .expect("one write target")
    };
    out[element * 4..element * 4 + 4].copy_from_slice(&value.to_bits().to_le_bytes());
}

fn ramp_signature() -> NativeSignature {
    NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    }
}

#[test]
fn proven_extents_publish_what_the_whole_view_would_for_stores_inside_them() {
    let store = |call: &mut ChunkCall| {
        store_element(call, 2, 20.0);
        store_element(call, 3, 3.0); // unchanged: records nothing
        store_element(call, 4, 40.0);
        ChunkStatus::ok()
    };
    let publish = |extents: Option<native::WriteExtents>| {
        let mut context = chunk_context(vec![backed(2, 0, 32, ramp_snapshot())]);
        native::run_native_chunk_within(
            &mut context,
            "ramp",
            &ramp_signature(),
            0..8,
            extents.as_ref(),
            store,
        )
        .expect("the chunk runs");
        recorded(context)
    };
    let whole = publish(None);
    let proven = publish(Some(native::WriteExtents::from([(0, vec![2..5])])));
    assert_eq!(
        whole,
        vec![(2, 8, f32_bytes(&[20.0])), (2, 16, f32_bytes(&[40.0]))],
        "the unchanged store between the two changes splits the ranges"
    );
    assert_eq!(
        proven, whole,
        "extents change the cost of a chunk, not its result"
    );
}

#[test]
fn a_store_outside_the_proven_extents_is_not_published() {
    // The proof says the chunk writes elements 2..4 only; element 6 is
    // outside it, in scratch the wrapper neither seeds nor diffs.
    let stray = |call: &mut ChunkCall| {
        store_element(call, 2, 20.0);
        store_element(call, 6, 60.0);
        ChunkStatus::ok()
    };
    let mut context = chunk_context(vec![backed(2, 0, 32, ramp_snapshot())]);
    let extents = native::WriteExtents::from([(0, vec![2..4])]);
    native::run_native_chunk_within(
        &mut context,
        "ramp",
        &ramp_signature(),
        0..8,
        Some(&extents),
        stray,
    )
    .expect("the chunk runs");
    assert_eq!(recorded(context), vec![(2, 8, f32_bytes(&[20.0]))]);
}

#[test]
fn extents_seed_the_scratch_from_the_snapshot_so_an_equal_store_records_nothing() {
    // Storing the snapshot's own value back must diff as unchanged, which
    // needs the window seeded from the snapshot rather than left zero.
    let same = |call: &mut ChunkCall| {
        store_element(call, 5, 5.0);
        ChunkStatus::ok()
    };
    let mut context = chunk_context(vec![backed(2, 0, 32, ramp_snapshot())]);
    let extents = native::WriteExtents::from([(0, vec![4..6])]);
    native::run_native_chunk_within(
        &mut context,
        "ramp",
        &ramp_signature(),
        0..8,
        Some(&extents),
        same,
    )
    .expect("the chunk runs");
    assert!(recorded(context).is_empty());
}

#[test]
fn an_extent_that_leaves_the_view_is_no_proof_and_the_target_is_diffed_whole() {
    let low = |call: &mut ChunkCall| {
        store_element(call, 0, 100.0);
        ChunkStatus::ok()
    };
    for ranges in [vec![6..20], vec![usize::MAX / 2..usize::MAX]] {
        let mut context = chunk_context(vec![backed(2, 0, 32, ramp_snapshot())]);
        let extents = native::WriteExtents::from([(0, ranges)]);
        native::run_native_chunk_within(
            &mut context,
            "ramp",
            &ramp_signature(),
            0..8,
            Some(&extents),
            low,
        )
        .expect("the chunk runs");
        assert_eq!(recorded(context), vec![(2, 0, f32_bytes(&[100.0]))]);
    }
}

#[test]
fn a_target_the_extents_do_not_name_is_diffed_whole() {
    let low = |call: &mut ChunkCall| {
        store_element(call, 7, 70.0);
        ChunkStatus::ok()
    };
    let mut context = chunk_context(vec![backed(2, 0, 32, ramp_snapshot())]);
    let extents = native::WriteExtents::from([(5, vec![0..1])]);
    native::run_native_chunk_within(
        &mut context,
        "ramp",
        &ramp_signature(),
        0..8,
        Some(&extents),
        low,
    )
    .expect("the chunk runs");
    assert_eq!(recorded(context), vec![(2, 28, f32_bytes(&[70.0]))]);
}

/// Store `lane * 10.0` into element `lane` of the first write target.
fn store_lane_scaled(call: &mut ChunkCall, fatal_from: Option<u64>) -> ChunkStatus {
    let lanes = call.lanes();
    let out = unsafe { call.args_mut()[0].scratch_bytes() }.expect("one write target");
    for lane in lanes {
        let at = lane as usize * 4;
        out[at..at + 4].copy_from_slice(&((lane as f32) * 10.0).to_bits().to_le_bytes());
        if fatal_from.is_some_and(|from| lane == from) {
            return ChunkStatus::fatal(lane, FATAL_BOUNDS);
        }
    }
    ChunkStatus::ok()
}

#[test]
fn a_direct_target_stores_through_the_lent_bytes_and_publishes_nothing() {
    let mut out = ramp_snapshot();
    let mut context = chunk_context(vec![direct(2, &mut out)]);
    native::run_native_chunk(&mut context, "ramp", &ramp_signature(), 0..8, |call| {
        store_lane_scaled(call, None)
    })
    .expect("the chunk runs");
    assert!(
        recorded(context).is_empty(),
        "a direct target publishes nothing: its stores are already in the buffer"
    );
    let expected: Vec<u8> = (0..8u32)
        .flat_map(|lane| ((lane as f32) * 10.0).to_bits().to_le_bytes())
        .collect();
    assert_eq!(out, expected, "the stores went through the lent bytes");
}

#[test]
fn a_fatal_status_leaves_a_direct_target_partially_written() {
    // A scratch target's writes are dropped on a fatal status; a direct
    // target's stores already landed in the lent buffer, so what the lanes
    // before the fatal one stored stays, and the fault is still returned.
    let mut out = ramp_snapshot();
    let mut context = chunk_context(vec![direct(2, &mut out)]);
    let error = native::run_native_chunk(&mut context, "ramp", &ramp_signature(), 0..8, |call| {
        store_lane_scaled(call, Some(3))
    })
    .expect_err("a fatal status faults the chunk");
    assert!(error.contains("out of range"), "{error}");
    let expected: Vec<u8> = (0..=3u32)
        .flat_map(|lane| ((lane as f32) * 10.0).to_bits().to_le_bytes())
        .collect();
    assert_eq!(&out[..16], &expected[..], "the prefix stores stayed");
}

#[test]
fn a_direct_binding_on_an_entry_with_a_fault_record_is_refused() {
    // A store that already landed cannot be dropped on a fault, so an entry
    // that also carries a fault record may not bind a slot direct.
    let mut out = vec![0u8; 32];
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: Some(0),
        kir_record: false,
        gather: Vec::new(),
    };
    let mut context = chunk_context(vec![direct(2, &mut out)]);
    let error = native::run_native_chunk(&mut context, "guarded", &signature, 0..4, |_| {
        ChunkStatus::ok()
    })
    .expect_err("a direct binding may not ride a fault record");
    assert!(error.contains("fault record"), "{error}");
    assert_eq!(out, vec![0u8; 32], "the executor never ran");
}

#[test]
fn a_recoverable_status_publishes_only_the_proven_prefix_writes() {
    let throw = |call: &mut ChunkCall| {
        store_element(call, 1, 10.0);
        ChunkStatus::recoverable(1, 0)
    };
    let mut context = chunk_context(vec![backed(2, 0, 32, ramp_snapshot()), view(3, 0, 8)]);
    let signature = NativeSignature {
        element_of: vec![Some(4), None],
        fault_record: Some(1),
        kir_record: false,
        gather: Vec::new(),
    };
    let extents = native::WriteExtents::from([(0, vec![0..2])]);
    native::run_native_chunk_within(
        &mut context,
        "ramp",
        &signature,
        0..2,
        Some(&extents),
        throw,
    )
    .expect("a recoverable status is not a chunk fault");
    assert_eq!(
        recorded(context),
        vec![
            (2, 4, f32_bytes(&[10.0])),
            (3, 0, 2u32.to_le_bytes().to_vec())
        ]
    );
}

#[test]
fn a_recoverable_status_writes_a_kir_record_as_the_site_the_lane_and_two_detail_words() {
    let throw = |call: &mut ChunkCall| {
        store_element(call, 1, 10.0);
        ChunkStatus::recoverable(1, 5)
    };
    let mut context = chunk_context(vec![backed(2, 0, 32, ramp_snapshot()), view(3, 0, 16)]);
    let signature = NativeSignature {
        element_of: vec![Some(4), None],
        fault_record: Some(1),
        kir_record: true,
        gather: Vec::new(),
    };
    native::run_native_chunk(&mut context, "ramp", &signature, 0..2, throw)
        .expect("a recoverable status is not a chunk fault");
    let mut record = Vec::new();
    for word in [5u32, 2, 0, 0] {
        record.extend_from_slice(&word.to_le_bytes());
    }
    assert_eq!(
        recorded(context),
        vec![(2, 4, f32_bytes(&[10.0])), (3, 0, record)]
    );
}

/// The element diff as it was written before the block compare: one pair of
/// element slices at a time.
fn naive_changed_element_ranges(
    before: &[u8],
    after: &[u8],
    width: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let Some(whole) = before.len().checked_div(width) else {
        return ranges;
    };
    let before = &before[..whole * width];
    for (element, (old, new)) in before.chunks(width).zip(after.chunks(width)).enumerate() {
        if old == new {
            continue;
        }
        let start = element * width;
        match ranges.last_mut() {
            Some(last) if last.end == start => last.end = start + width,
            _ => ranges.push(start..start + width),
        }
    }
    ranges
}

#[test]
fn the_block_compare_diff_agrees_with_the_element_by_element_diff() {
    // A small deterministic generator: sparse, dense and block-edge changes
    // over every width the engines use, plus widths with no inlined form,
    // lengths with a partial tail, and an `after` of another length.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for width in [1usize, 2, 3, 4, 5, 8, 12, 16, 17, 40] {
        for length in [0usize, 1, 7, 64, 255, 1024, 1025, 4099, 9000] {
            for density in [0u64, 1, 16, 1000] {
                let before: Vec<u8> = (0..length).map(|_| next() as u8).collect();
                let mut after = before.clone();
                for byte in &mut after {
                    if density != 0 && next() % (density * 8 + 1) == 0 {
                        *byte ^= 0x5a;
                    }
                }
                for adjusted in [after.len(), after.len().saturating_sub(1), after.len() + 3] {
                    after.resize(adjusted, 0x11);
                    assert_eq!(
                        native::changed_element_ranges(&before, &after, width),
                        naive_changed_element_ranges(&before, &after, width),
                        "width {width} length {length} density {density} after {adjusted}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_recoverable_status_with_an_invalid_fault_record_is_refused_before_publication() {
    let mut context = chunk_context(vec![view(2, 0, 4), Arg2::Inline(vec![0; 4])]);
    let signature = NativeSignature {
        element_of: vec![Some(4), None],
        fault_record: Some(1),
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, |call| {
        // SAFETY: the call owns this scratch for the executor's duration.
        unsafe { call.args_mut()[0].scratch_bytes().unwrap()[0] = 1 };
        ChunkStatus::recoverable(0, 0)
    })
    .expect_err("inline fault record");
    assert!(
        error.contains("fault record 1 is not a buffer binding"),
        "{error}"
    );
    assert!(recorded(context).is_empty(), "no chunk writes may publish");
}

#[test]
fn a_recoverable_status_publishes_prefix_writes_and_stores_the_lane_plus_one_word() {
    let mut context = chunk_context(vec![backed(2, 0, 8, f32_bytes(&[1.0, 2.0])), view(3, 0, 8)]);
    // The executor writes before it throws: the pre-status write survives.
    let throw_at = |call: &mut ChunkCall| {
        let out = unsafe {
            call.args_mut()[0]
                .scratch_bytes()
                .expect("one write target")
        };
        out[0..4].copy_from_slice(&10.0f32.to_bits().to_le_bytes());
        ChunkStatus::recoverable(5, 1)
    };
    let signature = NativeSignature {
        element_of: vec![Some(4), None],
        fault_record: Some(1),
        kir_record: false,
        gather: Vec::new(),
    };
    native::run_native_chunk(&mut context, "throws", &signature, 0..2, throw_at)
        .expect("a recoverable status is not a chunk fault");
    assert_eq!(
        recorded(context),
        vec![
            (2, 0, f32_bytes(&[10.0])),
            (3, 4, 6u32.to_le_bytes().to_vec()),
        ],
        "the pre-throw element lands, then lane 5 + 1 goes into slot 1"
    );
}

#[test]
fn a_recoverable_status_without_a_fault_record_is_refused_before_it_publishes() {
    let mut context = chunk_context(vec![backed(2, 0, 4, vec![0; 4])]);
    // The executor changes a byte before it throws: publication would record
    // it if the wrapper published first and validated the status after.
    let wrote = |call: &mut ChunkCall| {
        let out = unsafe {
            call.args_mut()[0]
                .scratch_bytes()
                .expect("one write target")
        };
        out[0] = 7;
        ChunkStatus::recoverable(1, 0)
    };
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "throws", &signature, 0..1, wrote)
        .expect_err("no fault record, no recoverable status");
    assert!(error.contains("no fault record"), "{error}");
    assert!(
        recorded(context).is_empty(),
        "a refused chunk publishes nothing, even the byte its executor changed"
    );
}

#[test]
fn a_fatal_status_publishes_nothing_and_names_lane_and_reason() {
    for (status, expected) in [
        (
            ChunkStatus::fatal(3, FATAL_BOUNDS),
            "kernel `probe` lane 3: index out of range",
        ),
        (
            ChunkStatus::fatal(LANE_NONE, FATAL_ARITHMETIC),
            "kernel `probe`: checked arithmetic failed",
        ),
    ] {
        let mut context = chunk_context(vec![view(2, 0, 4)]);
        let wrote = |call: &mut ChunkCall| {
            let out = unsafe {
                call.args_mut()[0]
                    .scratch_bytes()
                    .expect("one write target")
            };
            out[0] = 7;
            status
        };
        let signature = NativeSignature {
            element_of: vec![Some(1)],
            fault_record: None,
            kir_record: false,
            gather: Vec::new(),
        };
        let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, wrote)
            .expect_err("fatal");
        assert_eq!(error, expected);
        assert!(
            recorded(context).is_empty(),
            "a fatal chunk publishes nothing, whatever it wrote into scratch"
        );
    }
}

#[test]
fn an_unknown_status_word_is_fatal_and_publishes_nothing() {
    let mut context = chunk_context(vec![view(2, 0, 4)]);
    let signature = NativeSignature {
        element_of: vec![Some(1)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error =
        native::run_native_chunk(&mut context, "probe", &signature, 0..1, |_| ChunkStatus {
            kind: 42,
            lane: 1,
            detail: 42,
        })
        .expect_err("an unreadable record is fatal");
    assert_eq!(error, "kernel `probe` lane 1: faulted (reason 42)");
    assert!(recorded(context).is_empty());
}

#[test]
fn the_wrapper_refuses_a_call_it_cannot_build_before_any_code_runs() {
    let must_not_run = |_: &mut ChunkCall| -> ChunkStatus {
        panic!("no executor code may run for a refused call")
    };
    // A signature that does not name every binding.
    let mut context = chunk_context(vec![view(2, 0, 4), view(3, 0, 4)]);
    let error = native::run_native_chunk(
        &mut context,
        "probe",
        &empty_signature(),
        0..1,
        must_not_run,
    )
    .expect_err("signature length");
    assert!(
        error.contains("binds 2 arguments but its native signature names 0"),
        "{error}"
    );
    // A write target on an inline binding.
    let mut context = chunk_context(vec![Arg2::Inline(vec![0; 4])]);
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, must_not_run)
        .expect_err("inline write target");
    assert!(
        error.contains("write target 0 is an inline binding"),
        "{error}"
    );
    // A zero element width cannot align publication.
    let mut context = chunk_context(vec![view(2, 0, 4)]);
    let signature = NativeSignature {
        element_of: vec![Some(0)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, must_not_run)
        .expect_err("zero width");
    assert!(error.contains("element width is zero"), "{error}");
}

#[test]
fn a_partial_element_view_is_refused_by_name_before_any_code_runs() {
    let must_not_run = |_: &mut ChunkCall| -> ChunkStatus {
        panic!("no executor code may run for a refused call")
    };
    // A 6 B view of 4 B elements: the trailing 2 B are not an element, and
    // publication is element-sized.
    let mut context = chunk_context(vec![backed(2, 0, 6, vec![0; 6])]);
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let error = native::run_native_chunk(&mut context, "probe", &signature, 0..1, must_not_run)
        .expect_err("a partial element has no whole form to publish");
    assert!(
        error.contains("write target 0") && error.contains("6 B") && error.contains("4 B"),
        "the refusal names the target and its element width: {error}"
    );
    assert!(
        recorded(context).is_empty(),
        "a refused chunk publishes nothing"
    );
}

#[test]
fn changed_element_ranges_records_nothing_for_a_view_without_whole_elements() {
    // One whole 4 B element and a 2 B remainder: the element publishes, the
    // remainder is not an element.
    assert_eq!(
        native::changed_element_ranges(&[0; 6], &[1, 0, 0, 0, 1, 0], 4),
        vec![0..4]
    );
    // A view shorter than one element, and a zero width, name no element at
    // all — and neither panics.
    assert!(native::changed_element_ranges(&[0; 2], &[1, 1], 4).is_empty());
    assert!(native::changed_element_ranges(&[0; 4], &[1, 1, 1, 1], 0).is_empty());
}

/// A signature that names no binding at all.
fn empty_signature() -> NativeSignature {
    NativeSignature {
        element_of: Vec::new(),
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    }
}

#[test]
fn an_empty_lane_interval_runs_nothing_and_publishes_nothing() {
    let mut context = chunk_context(vec![view(2, 0, 4)]);
    let signature = NativeSignature {
        element_of: vec![Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    native::run_native_chunk(&mut context, "probe", &signature, 0..0, partial_square)
        .expect("an idle chunk succeeds");
    assert!(recorded(context).is_empty());
}

/// The lane interval of a chunk: its workgroups times the block size,
/// clamped to the lane domain — the same derivation the interpreted engine
/// uses.
fn chunk_lanes(context: &LaunchContext) -> std::ops::Range<u64> {
    let block = u64::from(context.geometry().block[0].max(1));
    let elements = ELEMENTS as u64;
    let start = context
        .workgroups()
        .start
        .saturating_mul(block)
        .min(elements);
    let end = context.workgroups().end.saturating_mul(block).min(elements);
    start..end
}

/// The stand-in for the compiled square entry: `out[lane] = in[lane]^2 +
/// 0.5` over the packed descriptor, proving every access before it
/// dereferences anything.
fn square_over_packed(call: &mut ChunkCall) -> ChunkStatus {
    let lanes = call.lanes();
    // The mock reads through a copy: the read view is immutable for the
    // duration of the call, and the compiled executor will address it
    // directly.
    let input = unsafe { call.args()[0].read_bytes() }.to_vec();
    let Some(out) = (unsafe { call.args_mut()[1].scratch_bytes() }) else {
        return ChunkStatus::fatal(lanes.start, FATAL_BOUNDS);
    };
    // Every access is proven before it dereferences anything.
    for lane in lanes {
        let at = lane as usize * 4;
        let Some(word) = input.get(at..at + 4) else {
            return ChunkStatus::fatal(lane, FATAL_BOUNDS);
        };
        let value = f32::from_bits(u32::from_le_bytes(word.try_into().expect("4 bytes")));
        out[at..at + 4].copy_from_slice(&value.mul_add(value, 0.5).to_bits().to_le_bytes());
    }
    ChunkStatus::ok()
}

/// Writes `lane + 1` per lane, then stops at lane 2 of the first chunk: the
/// throwing lane keeps its own pre-throw write, and its chunk's later lanes
/// never run.
fn throws_over_packed(call: &mut ChunkCall) -> ChunkStatus {
    let lanes = call.lanes();
    // Later chunks may report fatal outcomes while the first chunk is
    // speculatively executing. Lower suffix chunks still produce writes, and
    // a later suffix chunk faults, so the test covers discarding both kinds
    // of outcome after the sequential stop at lane 2.
    let suffix = lanes.start > 0;
    let Some(out) = (unsafe { call.args_mut()[0].scratch_bytes() }) else {
        return ChunkStatus::fatal(lanes.start, FATAL_BOUNDS);
    };
    for lane in lanes.clone() {
        let at = lane as usize * 4;
        out[at..at + 4].copy_from_slice(&((lane + 1) as f32).to_bits().to_le_bytes());
        if !suffix && lane == 2 {
            return ChunkStatus::recoverable(lane, 0);
        }
    }
    if suffix && lanes.start >= 500 {
        return ChunkStatus::fatal(lanes.start, FATAL_BOUNDS);
    }
    ChunkStatus::ok()
}

/// Writes its first lane's byte into scratch, then reports fatal: the write
/// must never land.
fn boom_over_packed(call: &mut ChunkCall) -> ChunkStatus {
    let lane = call.lanes().start;
    if let Some(out) = unsafe { call.args_mut()[0].scratch_bytes() } {
        let at = lane as usize;
        if at < out.len() {
            out[at] = 7;
        }
    }
    ChunkStatus::fatal(lane, FATAL_BOUNDS)
}

/// The largest chunk count the throwing entry has been given since the last
/// reset: the worker budget decides how many chunks a launch splits into, so
/// a test can show it exercised several splits.
static THROW_CHUNKS: AtomicU64 = AtomicU64::new(0);

/// Resolves every entry through the native boundary: the runtime, the pool
/// and the pending-write path are the production ones; only the executor is
/// a stand-in for compiled code.
struct NativeHarnessEngine;

impl KernelEngine for NativeHarnessEngine {
    fn resolve(&self, _source: &ModuleSource, entry: &str) -> Option<Kernel> {
        let run: fn(&mut LaunchContext) -> KernelResult = match entry {
            "native_square" => |context| {
                let lanes = chunk_lanes(context);
                run_native_chunk(
                    context,
                    "native_square",
                    &square_signature(),
                    lanes,
                    square_over_packed,
                )
            },
            "native_throws" => |context| {
                let lanes = chunk_lanes(context);
                THROW_CHUNKS.fetch_max(context.chunk_count(), Ordering::Relaxed);
                let signature = NativeSignature {
                    element_of: vec![Some(4), None],
                    fault_record: Some(1),
                    kir_record: false,
                    gather: Vec::new(),
                };
                run_native_chunk(
                    context,
                    "native_throws",
                    &signature,
                    lanes,
                    throws_over_packed,
                )
            },
            "native_boom" => |context| {
                let signature = NativeSignature {
                    element_of: vec![Some(1)],
                    fault_record: None,
                    kir_record: false,
                    gather: Vec::new(),
                };
                run_native_chunk(
                    context,
                    "native_boom",
                    &signature,
                    chunk_lanes(context),
                    boom_over_packed,
                )
            },
            _ => return None,
        };
        Some(Arc::new(move |context| run(context)))
    }
}

fn native_session(workers: u32) -> DeviceSession {
    let worker_budget = NonZeroUsize::new(usize::try_from(workers).unwrap_or(usize::MAX))
        .unwrap_or(NonZeroUsize::MIN);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(NativeHarnessEngine),
        worker_budget,
    )));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1 << 20),
            NonZeroU32::new(workers),
            NonZeroU32::MIN,
        )
        .expect("cpu partition admits");
    DeviceSession::from_opened(opened).expect("session over the opened device")
}

fn native_module(session: &mut DeviceSession) -> SessionHandle {
    session
        .compile(&ModuleSource::new(
            b"native harness".as_slice(),
            vec![
                "native_square".to_owned(),
                "native_throws".to_owned(),
                "native_boom".to_owned(),
            ],
        ))
        .expect("module compiles")
}

fn input_bytes() -> Vec<u8> {
    (0..ELEMENTS)
        .flat_map(|i| (i as f32 * 0.37 - 111.0).to_bits().to_le_bytes())
        .collect()
}

fn square_expected() -> Vec<u8> {
    input_bytes()
        .chunks_exact(4)
        .flat_map(|word| {
            let value = f32::from_bits(u32::from_le_bytes(word.try_into().expect("4 bytes")));
            value.mul_add(value, 0.5).to_bits().to_le_bytes()
        })
        .collect()
}

fn run_native_square(workers: u32) -> Vec<u8> {
    let mut session = native_session(workers);
    let module = native_module(&mut session);
    let bytes = (ELEMENTS * 4) as u64;
    let input = session.alloc(bytes).expect("input");
    let output = session.alloc(bytes).expect("output");
    session.write(input, 0, &input_bytes()).expect("write");
    session
        .launch(
            module,
            "native_square",
            &[
                Arg::Buffer {
                    id: input.id(),
                    offset_bytes: 0,
                    span_bytes: bytes,
                },
                Arg::Buffer {
                    id: output.id(),
                    offset_bytes: 0,
                    span_bytes: bytes,
                },
            ],
            LaunchGeometry::new([(ELEMENTS / BLOCK) as u32, 1, 1], [BLOCK as u32, 1, 1]),
        )
        .expect("launch");
    session.read(output, 0, bytes).expect("read")
}

#[test]
fn packed_chunks_run_byte_identically_at_any_worker_count() {
    let one = run_native_square(1);
    assert_eq!(one, square_expected());
    for workers in [2, 3, 7, 8] {
        assert_eq!(run_native_square(workers), one, "{workers} workers");
    }
}

#[test]
fn a_fatal_native_chunk_rolls_the_launch_back_and_names_the_entry_and_lane() {
    let mut session = native_session(2);
    let module = native_module(&mut session);
    let out = session.alloc(8).expect("out");
    session.write(out, 0, &[9; 8]).expect("seed");
    let launch = session
        .launch(
            module,
            "native_boom",
            &[Arg::Buffer {
                id: out.id(),
                offset_bytes: 0,
                span_bytes: 8,
            }],
            LaunchGeometry::new([2, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    let error = session
        .sync()
        .expect_err("a fatal status faults the launch");
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(error.launch_ids, vec![launch]);
    // The wrapper names the entry, lane and reason; the runtime names the
    // launch and the chunk. The facts are named args on the fault — the
    // message prose stays prose and is not asserted here.
    assert!(error.has_arg("entry", "native_boom"), "{error:?}");
    assert!(error.has_arg("lane", "0"), "{error:?}");
    assert!(error.has_arg("reason", "out_of_bounds"), "{error:?}");
    assert_eq!(
        session.read(out, 0, 8).expect("read"),
        vec![9; 8],
        "the scratch write of the fatal chunk never lands"
    );
}

#[test]
fn a_recovered_launch_commits_the_chunks_before_the_throw_at_any_worker_count() {
    // Chunk 0 of a launch always holds workgroup 0, hence lane 0, so the
    // throwing lane 2 sits in the first chunk whatever the worker count; the
    // sequential outcome is therefore the same at every count, although the
    // launch splits into a different number of chunks at each.
    let workgroups = (ELEMENTS / BLOCK) as u64;
    let mut splits = Vec::new();
    for workers in [1, 2, 3, 7, 8] {
        THROW_CHUNKS.store(0, Ordering::Relaxed);
        let (out, record) = run_native_throws(workers);
        let chunks = THROW_CHUNKS.load(Ordering::Relaxed);
        assert_eq!(
            chunks,
            crate::engine::chunk_total(
                workgroups,
                usize::try_from(workers).expect("a worker count fits in usize")
            ),
            "{workers} workers ran an unexpected chunk split"
        );
        splits.push(chunks);
        assert_eq!(out, thrown_prefix_expected(), "{workers} workers");
        assert_eq!(
            record,
            3u32.to_le_bytes(),
            "{workers} workers: lane 2 + 1 lands in site 0's slot, and only \
             the first throwing chunk writes it"
        );
    }
    assert!(
        splits.windows(2).all(|pair| pair[0] != pair[1]),
        "every worker count ran a different chunk split: {splits:?}"
    );
}

/// Run `native_throws` on `workers` workers: the output bytes and the fault
/// record word.
fn run_native_throws(workers: u32) -> (Vec<u8>, Vec<u8>) {
    let mut session = native_session(workers);
    let module = native_module(&mut session);
    let bytes = (ELEMENTS * 4) as u64;
    let out = session.alloc(bytes).expect("out");
    let record = session.alloc(4).expect("fault record");
    session
        .launch(
            module,
            "native_throws",
            &[
                Arg::Buffer {
                    id: out.id(),
                    offset_bytes: 0,
                    span_bytes: bytes,
                },
                Arg::Buffer {
                    id: record.id(),
                    offset_bytes: 0,
                    span_bytes: 4,
                },
            ],
            LaunchGeometry::new([(ELEMENTS / BLOCK) as u32, 1, 1], [BLOCK as u32, 1, 1]),
        )
        .expect("launch");
    session
        .sync()
        .expect("suffix fatal statuses are discarded after the recoverable stop");
    (
        session.read(out, 0, bytes).expect("read"),
        session.read(record, 0, 4).expect("read"),
    )
}

/// The outcome the sequential run reaches, which the interpreted engine
/// produces: lanes 0..2 write `lane + 1`, the throwing lane 2 keeps the write
/// it made before the throw, and every later lane keeps the launch snapshot
/// because the run never reaches it.
fn thrown_prefix_expected() -> Vec<u8> {
    let mut expected = Vec::with_capacity(ELEMENTS * 4);
    for lane in 0..ELEMENTS {
        let value = if lane <= 2 { lane as f32 + 1.0 } else { 0.0 };
        expected.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    expected
}

/// A gather id at or past the table extent is the named gather fault, not a
/// generic bounds refusal: the reason word and the prose both name it, and
/// the id and row extent are found in scan order. With no facts to read, the
/// generic text stays.
#[test]
fn a_gather_bounds_fault_names_the_gather_error() {
    let status = ChunkStatus::fatal(3, FATAL_GATHER_BOUNDS);
    assert_eq!(
        native::fatal_reason_word(status.detail),
        "gather_out_of_range"
    );
    assert_eq!(
        super::fatal_message("rows", status, None),
        "kernel `rows` lane 3: tensor gather id is out of range for table rows"
    );
    assert_eq!(
        super::fatal_message("rows", status, Some((7, 5))),
        "kernel `rows` lane 3: tensor gather id 7 is out of range for table rows 5"
    );
}

#[test]
fn the_first_out_of_range_gather_id_is_the_first_bad_one() {
    assert_eq!(
        native::first_out_of_range_gather_id(&[3, 0, 4, 7, 5], 5),
        Some((7, 5))
    );
    assert_eq!(
        native::first_out_of_range_gather_id(&[3, 0, 4, 2, 1], 5),
        None
    );
    assert_eq!(native::first_out_of_range_gather_id(&[], 5), None);
    assert_eq!(native::first_out_of_range_gather_id(&[0], 0), Some((0, 0)));
}

/// A gather-bounds fault reads the site's ids buffer and row extent, names
/// both in the message, and records them as fault facts beside the reason.
#[test]
fn a_gather_bounds_fault_records_the_id_and_row_extent() {
    let ids: Vec<u8> = [3u32, 0, 4, 7, 5]
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .collect();
    let mut context = chunk_context(vec![
        backed(5, 0, ids.len(), ids),
        Arg2::Inline(5u32.to_le_bytes().to_vec()),
    ]);
    let signature = NativeSignature {
        element_of: vec![None, None],
        fault_record: None,
        kir_record: false,
        gather: vec![GatherSite {
            ids: 0,
            rows: GatherRows::Binding(1),
            id_width: 4,
            id_signed: false,
        }],
    };
    let error = native::run_native_chunk(&mut context, "rows", &signature, 0..15, |_| {
        ChunkStatus::fatal(9, FATAL_GATHER_BOUNDS)
    })
    .expect_err("a gather-bounds fault is fatal");
    assert_eq!(
        error,
        "kernel `rows` lane 9: tensor gather id 7 is out of range for table rows 5"
    );
    let facts = context.take_fault_facts();
    assert!(
        facts.contains(&("reason", "gather_out_of_range".to_owned())),
        "{facts:?}"
    );
    assert!(facts.contains(&("id", "7".to_owned())), "{facts:?}");
    assert!(facts.contains(&("rows", "5".to_owned())), "{facts:?}");
}

#[test]
fn a_gather_fault_reads_the_row_extent_at_the_constants_offset() {
    let ids = 7u32.to_le_bytes().to_vec();
    let mut context = chunk_context(vec![
        backed(5, 0, ids.len(), ids),
        Arg2::Inline([99u32.to_le_bytes(), 5u32.to_le_bytes()].concat()),
    ]);
    let signature = NativeSignature {
        element_of: vec![None, None],
        fault_record: None,
        kir_record: false,
        gather: vec![GatherSite {
            ids: 0,
            rows: GatherRows::Constants {
                binding: 1,
                offset: 4,
            },
            id_width: 4,
            id_signed: false,
        }],
    };
    let error = native::run_native_chunk(&mut context, "rows", &signature, 0..1, |_| {
        ChunkStatus::fatal(0, FATAL_GATHER_BOUNDS)
    })
    .expect_err("gather fault");
    assert_eq!(
        error,
        "kernel `rows` lane 0: tensor gather id 7 is out of range for table rows 5"
    );
}

#[test]
fn a_signed_gather_bounds_fault_preserves_a_negative_id() {
    let ids: Vec<u8> = [-1_i32, 0].iter().flat_map(|id| id.to_le_bytes()).collect();
    let mut context = chunk_context(vec![
        backed(5, 0, ids.len(), ids),
        Arg2::Inline(3u32.to_le_bytes().to_vec()),
    ]);
    let signature = NativeSignature {
        element_of: vec![None, None],
        fault_record: None,
        kir_record: false,
        gather: vec![GatherSite {
            ids: 0,
            rows: GatherRows::Binding(1),
            id_width: 4,
            id_signed: true,
        }],
    };
    let error = native::run_native_chunk(&mut context, "rows", &signature, 0..6, |_| {
        ChunkStatus::fatal(0, FATAL_GATHER_BOUNDS)
    })
    .expect_err("a negative gather id is out of range");
    assert_eq!(
        error,
        "kernel `rows` lane 0: tensor gather id -1 is out of range for table rows 3"
    );
    let facts = context.take_fault_facts();
    assert!(facts.contains(&("id", "-1".to_owned())), "{facts:?}");
    assert!(facts.contains(&("rows", "3".to_owned())), "{facts:?}");
}

/// A literal row extent names the same id and rows without a launch binding
/// for it.
#[test]
fn a_literal_gather_row_extent_is_named_from_the_site() {
    let ids: Vec<u8> = [3u32, 0, 4, 7, 5]
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .collect();
    let mut context = chunk_context(vec![backed(5, 0, ids.len(), ids)]);
    let signature = NativeSignature {
        element_of: vec![None],
        fault_record: None,
        kir_record: false,
        gather: vec![GatherSite {
            ids: 0,
            rows: GatherRows::Literal(5),
            id_width: 4,
            id_signed: false,
        }],
    };
    let error = native::run_native_chunk(&mut context, "rows", &signature, 0..15, |_| {
        ChunkStatus::fatal(3, FATAL_GATHER_BOUNDS)
    })
    .expect_err("a gather-bounds fault is fatal");
    assert_eq!(
        error,
        "kernel `rows` lane 3: tensor gather id 7 is out of range for table rows 5"
    );
}

#[test]
fn a_kir_status_publishes_a_wide_lane_and_its_site() {
    let signature = NativeSignature {
        element_of: vec![None],
        fault_record: Some(0),
        kir_record: true,
        gather: Vec::new(),
    };
    for lane in [(1 << 31) - 1, 1 << 31, (1 << 32) + 17] {
        let mut context = chunk_context(vec![view(3, 0, 32)]);
        native::run_native_chunk(&mut context, "wide", &signature, lane..lane + 1, |call| {
            assert_eq!(call.lanes().start, lane);
            ChunkStatus::recoverable(lane, 7)
        })
        .unwrap();
        let writes = recorded(context);
        let [(3, 0, bytes)] = writes.as_slice() else {
            panic!("{writes:?}");
        };
        assert_eq!(bytes[..4], 7u32.to_le_bytes());
        assert_eq!(
            radix_device_core::runtime::fault_lane_word(bytes),
            Some(lane + 1)
        );
    }
    let lower = (1 << 32) + 5u64;
    let mut prior = vec![0; 32];
    prior[..4].copy_from_slice(&7u32.to_le_bytes());
    prior[8..16].copy_from_slice(&(lower + 1).to_le_bytes());
    let mut context = chunk_context(vec![backed(3, 0, 32, prior)]);
    native::run_native_chunk(
        &mut context,
        "wide",
        &signature,
        lower + 1..lower + 2,
        |_| ChunkStatus::recoverable(lower + 1, 11),
    )
    .unwrap();
    assert!(
        recorded(context).is_empty(),
        "a higher lane cannot replace the first site's code"
    );
    let mut context = chunk_context(vec![view(3, 0, 32)]);
    let error = native::run_native_chunk(&mut context, "wide", &signature, 0..1, |_| {
        ChunkStatus::recoverable(i64::MAX as u64, 7)
    })
    .unwrap_err();
    assert!(error.contains("exceeds the 63-bit fault word"), "{error}");
    assert!(recorded(context).is_empty());
}
