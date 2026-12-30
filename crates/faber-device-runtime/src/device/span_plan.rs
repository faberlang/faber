//! Split proofs, buffer placement, and synchronization audit facts for a logical device.
//!
//! This is the policy boundary between typed kernel recipes and the spanning runtime. It does
//! not derive kernel recipes or launch geometry: `image` supplies the emitted ABI, and
//! `session_dispatch` supplies admitted dense bindings and execution-ordered stage geometries.
//! `launch_spans` returns one `LaunchSpan` per stage. The runtime consumes those explicit write
//! declarations rather than inferring ownership from launch arguments. `split_advice` reuses the
//! shape-independent decisions for `faber check --device`.
//!
//! Lane grids split only with a range input, linear geometry, and proven lane-local writes.
//! Reductions split partial production and replicate combination; scans split prefix blocks
//! and replicate their remaining stages. Single-lane plans replicate. Unproven cases run on
//! the first partition, broadcasting final writes while intermediate scratch stays local.
//! All shape slots, argument positions, write-map bindings, and scratch layouts must describe
//! the same bound call; they are distinct namespaces, not interchangeable integer indices.
//! Byte offsets are relative to bound views. Checked lane-write proofs fail closed to a
//! first-partition declaration, not to a diagnostic or a guessed slice.
//!
//! Placement unions binding roles over program-local buffer identities and caller-supplied
//! aliases, then propagates matmul output demotions until stable. Slabs are axis-zero row cuts;
//! the caller's launchability policy can refuse a proposed role. Original binding roles remain
//! available for audits even when the settled layout is a replica. A potential slab layout from
//! static advice is therefore not evidence of an executable slab launch.
//!
//! Audit classes describe transport or fusion opportunities, not transformations performed here.
//! Only the owned audit/placement state is mutated. These routines do not launch work, transfer
//! bytes, emit diagnostics, read files, or start processes. The dispatcher owns launch admission
//! and execution; `split_advice` owns static report construction and diagnostic conversion.

#[path = "span_plan_layout.rs"]
mod layout;

pub use layout::BackingSpec;

use radix_device_core::{
    runtime::{
        BindingWriteRange, InlineWord, LaunchGeometry, LaunchSpan, Layout, SlabSpec, SpanFallback,
        SpanSyncKind, UnitExtent, UnitWrite,
    },
    span::slab_widest_extent_bytes,
};
use radix_kir_lower::device_program::{BufferId, KernelUnit};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::abi::{LaneWriteMap, LaneWriteSelector, MirKernelResourceAccess};
use radix_mir_values::Value;
use std::collections::BTreeMap;

/// Two little-endian `u32` words encoding the unsplit range `[0, u32::MAX)`.
///
/// The dispatcher binds these eight bytes when reflection declares a range input; the runtime
/// rewrites them for each partition. The words denote lanes or workgroups according to the plan.
pub(super) const WHOLE_LANE_RANGE: [u8; 8] = [0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];

/// Two little-endian `u32` slab-origin words `[origin, stride]` for a whole replica.
///
/// Zero origin leaves coordinates unchanged; zero stride keeps the whole buffer's row layout.
pub(super) const REPLICA_SLAB_ORIGIN: [u8; 16] = [0; 16];

/// One dense tensor write whose byte range has already been admitted by the dispatcher.
///
/// Resource slots, declared binding numbers, and final launch argument positions are distinct:
/// packed scalar/struct arguments can separate their numbering. All ranges start at the bound
/// view's origin, not necessarily at the backing allocation's origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WrittenBinding {
    /// Position of this buffer in the final launch arguments, including preceding struct args.
    /// Returned write offsets are relative to the view bound at this position.
    pub(super) position: usize,
    /// Declared resource binding (distinct from launch position).
    pub(super) binding: u32,
    /// Its kernel resource slot (the index into the call's shapes).
    pub(super) slot: usize,
    /// Length of the bound view in bytes; fallback broadcasts this entire range.
    pub(super) span_bytes: u64,
    /// Storage bytes per logical element, including all components of a vector element.
    /// The caller supplies the admitted storage width, not the width of a semantic type ID.
    pub(super) width: u64,
}

/// Borrowed proof inputs for all stages of one bound kernel call.
///
/// All tables must describe the same kernel image and call. The dispatcher owns buffer admission,
/// contiguity, and overlap checks; this carrier does not validate arbitrary launch arguments.
/// Argument positions refer to the final launch argument list, whereas shape indices are resource
/// slots. Scratch/layout metadata must match the geometries derived for this call.
pub(super) struct SpanFacts<'a> {
    /// Typed recipe selected for the kernel; supplies source slots and stage-specific layouts.
    pub(super) plan: &'a CollectionKernelPlan,
    /// Launch position of the lane-range argument, or `None` when reflection supplies none.
    /// The same argument carries a workgroup range for a grid reduction or scan.
    pub(super) lane_range: Option<usize>,
    /// The bound shape of each resource slot, including count-one scalar/vector resources.
    /// Axes count elements; an empty axis vector has product one, not zero.
    pub(super) shapes: &'a [Vec<u64>],
    /// All written tensor views; empty means there are no tensor bytes to gather/broadcast.
    pub(super) written: &'a [WrittenBinding],
    /// Typed write slices keyed by declared binding. `None` means no lane-slice proof was
    /// recognized and always selects `WritesNotLaneLocal`; it never authorizes a whole-shape
    /// guess. `Some(&[])` is not a fallback: a nonempty write set then has no matching proof.
    pub(super) write_maps: Option<&'a [LaneWriteMap]>,
    /// Original call arguments indexed by `LaneWriteSelector::Argument`, not launch positions.
    /// Only nonnegative integer values can select a fixed row prefix.
    pub(super) scalar_args: &'a [Value],
    /// Optional fault-record launch position and byte length; `None` means no record is bound.
    /// The byte length is used for fallback broadcast; split stages name the position for the
    /// runtime's minimum-nonzero `u32` combination instead.
    pub(super) record: Option<(usize, u64)>,
    /// Reduction/scan partials scratch launch position, or `None` when no scratch is bound.
    /// Earlier stages keep this binding local on a staged first-partition fallback.
    pub(super) partials: Option<usize>,
    /// Optional scan-prefix scratch argument; required, along with `scan`, to split stage one.
    pub(super) prefixes: Option<usize>,
    /// Bound scan dimensions used to compute prefix and partial byte slices.
    /// `None` is normal for other recipes and prevents splitting a scan if its layout is absent.
    pub(super) scan: Option<radix_kir_lower::device_program::launch_geometry::ScanLayout>,
    /// Nonempty, execution-ordered geometry list derived for this call.
    /// Grid dimensions count workgroups; block dimensions count threads per workgroup.
    /// Scan scratch byte products must fit in `u64` before this carrier is constructed.
    pub(super) geometries: &'a [LaunchGeometry],
}

/// Shape-independent span candidate selected from the recipe and emitted ABI.
///
/// This is not a bound-call proof: `launch_spans` still checks geometry and lane write ranges.
/// `static_span` uses the same candidate to avoid inventing a different check-time policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanSpan {
    /// A lane grid emitted with a lane-range input: it splits by lane range
    /// when its geometry is linear and every written tensor is lane-local.
    /// `source_resource` indexes the resource shape that defines the lane domain.
    LaneGrid { source_resource: usize },
    /// A whole-grid reduction emitted with a workgroup-range input and bound
    /// with a partials scratch of `partial_bytes` bytes per workgroup slot: stage one splits
    /// when its geometry is linear, and stage two replicates after the partials all-gather.
    GridReduce { partial_bytes: u64 },
    /// Three-stage scan candidate: prefix blocks split; carries and final application replicate.
    Scan,
    /// A single-lane kernel: it runs whole on every partition.
    /// This candidate is selected only for exactly one supplied stage.
    Replicate,
    /// It runs on the first partition, for this reason.
    First(SpanFallback),
}

/// Select a span candidate without inspecting shapes or launch argument contents.
///
/// `stages` is the actual number of launches; the booleans state whether reflection/binding
/// supplies the range and partial scratch arguments. A three-stage scan or two-stage reduction
/// needs both. Other staged recipes fall back to `Staged`; a one-stage lane grid needs a range.
/// A missing range or partials argument for a supported staged recipe is reported as
/// `NoLaneRange`; a reduction with any other stage count is `Staged`, even with one stage.
/// This does not validate scratch capacities or scan-prefix availability: `launch_spans` handles
/// the latter. No diagnostic is emitted; `First` carries the first-partition fallback reason.
pub(super) fn plan_span(
    plan: &CollectionKernelPlan,
    stages: usize,
    lane_range: bool,
    partials: bool,
) -> PlanSpan {
    // Virtual grid reductions carry value and seen partials in separate
    // buffers. The packed-partial gather below cannot synchronize both.
    if matches!(
        plan,
        CollectionKernelPlan::GridReduce {
            virtual_extents: Some(_),
            ..
        }
    ) {
        return PlanSpan::First(SpanFallback::Staged);
    }
    if matches!(plan, CollectionKernelPlan::Scan { .. }) && stages == 3 {
        return if lane_range && partials {
            PlanSpan::Scan
        } else {
            PlanSpan::First(SpanFallback::NoLaneRange)
        };
    }
    if let CollectionKernelPlan::GridReduce { partial_layout, .. } = plan
        && stages == 2
    {
        return if lane_range && partials {
            PlanSpan::GridReduce {
                partial_bytes: u64::from(partial_layout.element_bytes()),
            }
        } else {
            PlanSpan::First(SpanFallback::NoLaneRange)
        };
    }
    if stages != 1 || matches!(plan, CollectionKernelPlan::GridReduce { .. }) {
        return PlanSpan::First(SpanFallback::Staged);
    }
    match plan {
        CollectionKernelPlan::SingleLane => PlanSpan::Replicate,
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(source_resource),
            head_axes,
            ..
        } if lane_range && head_axes.is_empty() => PlanSpan::LaneGrid {
            source_resource: *source_resource,
        },
        CollectionKernelPlan::LaneGrid { .. } => PlanSpan::First(SpanFallback::NoLaneRange),
        _ => PlanSpan::First(SpanFallback::Recipe),
    }
}

/// Static stage estimate for partition advice: three for scans, two for whole-grid reductions,
/// else one.
///
/// A grid reduction's combine is one launch on a bounded program over Metal, NVPTX or AMDGCN
/// that is ungrouped and not a `d64` sum (the single pass). It stays two-stage for a
/// deterministic program, a grouped reduction, a `d64` sum, Cranelift, and any target without
/// last-workgroup support, and an unfusable computed term adds a separate terms stage ahead of
/// it. This estimate names the staged form that partition advice classifies; runtime planning
/// instead uses the actual stage list supplied by the dispatcher.
pub(super) const fn plan_stages(plan: &CollectionKernelPlan) -> usize {
    if matches!(plan, CollectionKernelPlan::Scan { .. }) {
        3
    } else if matches!(plan, CollectionKernelPlan::GridReduce { .. }) {
        2
    } else {
        1
    }
}

/// One axis of a tensor shape: an extent known as a number (bound at the call,
/// or a literal in the signature), a named extent `S` (a `size` parameter, or
/// the run-time extent it lowers to), or an extent the signature does not
/// name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Extent<S> {
    /// Literal or call-bound extent, measured in elements; zero is a known empty axis.
    Known(u64),
    /// Named extent identity in the caller's symbol/runtime-extent namespace.
    Size(S),
    /// No comparable extent fact; even another unknown does not prove equality.
    Unknown,
}

/// Evidence for comparing shapes as axis sequences: proven equality, difference, or uncertainty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShapeMatch {
    /// Equal rank and every axis proven equal.
    Same,
    /// Unequal rank or at least one pair of unequal known extents.
    Differ,
    /// Only the shapes bound at the call can tell.
    Unknown,
}

/// Compare ranks and axis identities without solving symbolic extent relations.
///
/// Unequal known extents or ranks prove `Differ`, even if another axis is unknown. Equal known
/// values and equal named identities prove an axis equal; every other pairing is `Unknown`, not
/// `Differ`. In particular, distinct names might be bound to the same value. Two rank-zero shapes
/// are `Same`; the caller must keep all named identities in one coherent namespace.
pub(super) fn shapes_match<S: PartialEq>(
    a: impl ExactSizeIterator<Item = Extent<S>>,
    b: impl ExactSizeIterator<Item = Extent<S>>,
) -> ShapeMatch {
    if a.len() != b.len() {
        return ShapeMatch::Differ;
    }
    let mut matched = ShapeMatch::Same;
    for pair in a.zip(b) {
        match pair {
            (Extent::Known(x), Extent::Known(y)) if x != y => return ShapeMatch::Differ,
            (Extent::Known(_), Extent::Known(_)) => {}
            (Extent::Size(x), Extent::Size(y)) if x == y => {}
            _ => matched = ShapeMatch::Unknown,
        }
    }
    matched
}

/// Build one execution-ordered span declaration for each supplied launch geometry.
///
/// The caller must supply at least one stage and the matching reflected arguments/scratch.
/// Lane grids use checked shape/byte arithmetic and typed row-prefix maps. Missing write maps,
/// invalid selectors, overflow in those proofs, or nonlinear lane/reduction geometry select a
/// first-partition fallback rather than a host fault.
/// Scan scratch sizes are trusted products from the bound scan layout, not revalidated here.
/// The dispatcher derives them with `scan_layout_for_call` before constructing these facts.
/// Only the first lane-grid/reduction geometry is checked for linearity. Scan geometry and
/// later replicated stages are trusted to match the recipe and scratch layout.
///
/// Fallback broadcasts every tensor write and any fault record only after the final stage;
/// earlier stages keep partial/prefix scratch local. Split stages instead declare owned slices
/// and minimum-nonzero fault words. Replicated stages need no per-partition write slices.
/// For nonempty geometry input the result has exactly the same length and order. Empty input
/// violates the caller contract and is not validated here. This function does not execute or
/// synchronize the launches, and a fallback reason does not itself diagnose malformed source.
pub(super) fn launch_spans(facts: &SpanFacts<'_>) -> Vec<LaunchSpan> {
    let mut broadcast: Vec<BindingWriteRange> = facts
        .written
        .iter()
        .map(|written| BindingWriteRange {
            argument: written.position,
            offset_bytes: 0,
            len_bytes: written.span_bytes,
        })
        .collect();
    broadcast.extend(facts.record.map(|(argument, len_bytes)| BindingWriteRange {
        argument,
        offset_bytes: 0,
        len_bytes,
    }));
    let stages = facts.geometries.len();
    // Scratch must remain local until its consuming stages finish. Broadcasting each stage's
    // full output would expose incomplete results and move scratch that other partitions never use.
    let first = |reason: SpanFallback| {
        let mut spans = vec![
            LaunchSpan::First {
                written: Vec::new(),
                local: facts.partials.into_iter().chain(facts.prefixes).collect(),
                reason,
            };
            stages.saturating_sub(1)
        ];
        spans.push(LaunchSpan::First {
            written: broadcast.clone(),
            local: Vec::new(),
            reason,
        });
        spans
    };
    let linear = || {
        let LaunchGeometry { grid, block } = facts.geometries[0];
        grid[1] == 1 && grid[2] == 1 && block[1] == 1 && block[2] == 1
    };
    let source_resource = match plan_span(
        facts.plan,
        stages,
        facts.lane_range.is_some(),
        facts.partials.is_some(),
    ) {
        PlanSpan::First(reason) => return first(reason),
        PlanSpan::Replicate => return vec![LaunchSpan::Replicate],
        PlanSpan::GridReduce { partial_bytes } => {
            let (Some(range_arg), Some(partials)) = (facts.lane_range, facts.partials) else {
                return first(SpanFallback::NoLaneRange);
            };
            if !linear() {
                return first(SpanFallback::NotLinear);
            }
            // Each partial slot belongs to one flattened workgroup, including grouped reductions.
            // Gathering that scratch is sufficient: the combination stage then sees identical
            // inputs on every partition and can write its result without an output broadcast.
            return vec![
                LaunchSpan::SplitWorkgroups {
                    range_arg: InlineWord {
                        argument: range_arg,
                        offset_bytes: 0,
                    },
                    workgroups_per_unit: 1,
                    own_writes: vec![UnitWrite {
                        argument: partials,
                        base_bytes: 0,
                        bytes_per_unit: partial_bytes,
                        extent: UnitExtent::Whole,
                    }],
                    min_nonzero_u32: facts
                        .record
                        .map(|(position, _)| position)
                        .into_iter()
                        .collect(),
                    slab_bindings: Vec::new(),
                },
                LaunchSpan::Replicate,
            ];
        }
        PlanSpan::Scan => {
            let (Some(layout), Some(prefix), Some(partials), Some(range_arg)) =
                (facts.scan, facts.prefixes, facts.partials, facts.lane_range)
            else {
                return first(SpanFallback::NoLaneRange);
            };
            let CollectionKernelPlan::Scan {
                group_count,
                partial_layout,
                element_bytes,
                reverse,
                ..
            } = facts.plan
            else {
                return first(SpanFallback::Staged);
            };
            // A scan block owns all group summaries for its source chunk. Keeping those
            // workgroups together makes both prefix bytes and summaries contiguous per unit;
            // the following replicated stages consume the gathered scratch, not partial output.
            return vec![
                LaunchSpan::SplitWorkgroups {
                    range_arg: InlineWord {
                        argument: range_arg,
                        offset_bytes: 0,
                    },
                    workgroups_per_unit: *group_count,
                    own_writes: vec![
                        UnitWrite {
                            argument: prefix,
                            base_bytes: 0,
                            bytes_per_unit: layout.chunk_elements * u64::from(*element_bytes),
                            // A reverse scan's chunk `c` walks positions
                            // `n - 1 - walk`, so its prefix slice is the
                            // mirror of chunk `c` within the `n` elements.
                            extent: if *reverse {
                                UnitExtent::Mirrored(layout.elements * u64::from(*element_bytes))
                            } else {
                                UnitExtent::Whole
                            },
                        },
                        UnitWrite {
                            argument: partials,
                            base_bytes: 0,
                            bytes_per_unit: layout.groups
                                * u64::from(partial_layout.element_bytes()),
                            extent: UnitExtent::Whole,
                        },
                    ],
                    min_nonzero_u32: facts
                        .record
                        .map(|(position, _)| position)
                        .into_iter()
                        .collect(),
                    slab_bindings: Vec::new(),
                },
                LaunchSpan::Replicate,
                LaunchSpan::Replicate,
            ];
        }
        PlanSpan::LaneGrid { source_resource } => source_resource,
    };
    let Some(lane_range_arg) = facts.lane_range else {
        return first(SpanFallback::NoLaneRange);
    };
    if !linear() {
        return first(SpanFallback::NotLinear);
    }
    let Some(domain) = facts.shapes.get(source_resource) else {
        return first(SpanFallback::WritesNotLaneLocal);
    };
    let Some(lanes) = domain.iter().try_fold(1u64, |n, e| n.checked_mul(*e)) else {
        return first(SpanFallback::WritesNotLaneLocal);
    };
    // A missing write-map proof is not permission to infer a dense whole-shape lane slice. The
    // MIR recognizer may decline an unfamiliar store, and treating that decline as lane k owning
    // byte range k*w..(k+1)*w can silently drop writes (notably for square transposes).
    let Some(maps) = facts.write_maps else {
        return first(SpanFallback::WritesNotLaneLocal);
    };
    let own = mapped_writes(facts, domain, lanes, maps);
    match own {
        Some(own_writes) => vec![LaunchSpan::Split {
            lane_range_arg: InlineWord {
                argument: lane_range_arg,
                offset_bytes: 0,
            },
            lanes,
            own_writes,
            min_nonzero_u32: facts
                .record
                .map(|(position, _)| position)
                .into_iter()
                .collect(),
            fault_records: Vec::new(),
            slab_bindings: Vec::new(),
        }],
        None => first(SpanFallback::WritesNotLaneLocal),
    }
}

/// Resolve call-invariant prefixes without reading device memory.
///
/// Every written binding needs at least one map with the lane domain as its exact shape suffix;
/// its full shape product must also match the dense bound byte span. Resolve prefix selectors
/// into a row-major offset and retain distinct byte-slice declarations in encounter order.
/// Every map matching a written binding must be valid; unrelated bindings' maps are ignored.
/// `Some` may be empty when nothing is written. Missing maps, invalid selectors, overflowing
/// arithmetic, or slices outside the bound span return `None`, selecting the ordinary checked
/// kernel path rather than clamping a selector to another row or creating a host fault.
fn mapped_writes(
    facts: &SpanFacts<'_>,
    domain: &[u64],
    lanes: u64,
    maps: &[LaneWriteMap],
) -> Option<Vec<UnitWrite>> {
    let mut writes = Vec::new();
    for written in facts.written {
        let shape = facts.shapes.get(written.slot)?;
        let elements = shape.iter().try_fold(1u64, |n, e| n.checked_mul(*e))?;
        if elements.checked_mul(written.width)? != written.span_bytes {
            return None;
        }
        let mut found = false;
        for map in maps.iter().filter(|map| map.binding == written.binding) {
            found = true;
            if shape.get(map.prefix.len()..)? != domain {
                return None;
            }
            // A prefix selects whole dense rows of the lane domain, not a new lane mapping.
            // Reject bad selectors here so the ordinary checked kernel can diagnose them.
            let mut row = 0u64;
            for (selector, extent) in map.prefix.iter().zip(shape) {
                let coordinate = match selector {
                    LaneWriteSelector::Constant(value) => *value,
                    LaneWriteSelector::Argument(index) => match facts.scalar_args.get(*index)? {
                        Value::Int(value) => u64::try_from(*value).ok()?,
                        Value::UInt(value) => *value,
                        _ => return None,
                    },
                };
                if coordinate >= *extent {
                    return None;
                }
                row = row.checked_mul(*extent)?.checked_add(coordinate)?;
            }
            let row_bytes = lanes.checked_mul(written.width)?;
            let base_bytes = row.checked_mul(row_bytes)?;
            if base_bytes.checked_add(row_bytes)? > written.span_bytes {
                return None;
            }
            let write = UnitWrite {
                argument: written.position,
                base_bytes,
                bytes_per_unit: written.width,
                extent: UnitExtent::Whole,
            };
            // Multiple stores can establish the same slice. Declare it only once so the runtime
            // does not gather identical bytes repeatedly; distinct destination rows stay separate.
            if !writes.contains(&write) {
                writes.push(write);
            }
        }
        if !found {
            return None;
        }
    }
    Some(writes)
}

/// Check-time span classification using a recipe, reflected range input, and declared shapes.
///
/// `Splits` is conditional on the dispatcher's normal geometry and dense-binding construction;
/// it is not a substitute for the bound-call checks in `launch_spans`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticSpan {
    /// The recipe and declared shapes admit splitting under normal dispatcher construction.
    /// Bound geometry, byte widths, selectors, and scratch still have to satisfy `launch_spans`.
    Splits,
    /// It runs whole on every partition (a single lane).
    Replicates,
    /// It runs on the first partition, for this reason.
    First(SpanFallback),
    /// A lane grid whose lane-local writes only the bound shapes can prove.
    DependsOnShapes,
}

/// Classify a recipe using resource-slot shapes and the indices of its written resources.
///
/// A shape entry of `None` means its signature supplies no comparable shape. Missing source or
/// write slots refuse lane-locality; unavailable or incomparable extents defer to bound shapes.
/// Reduction/scan candidates are classified as split without checking their bound scratch here.
/// The expected stage count comes from `plan_stages`, and partial scratch is assumed available.
///
/// This uses whole-domain equality only. `split_advice` additionally recognizes typed write maps
/// as a reason to defer a larger destination's row-prefix proof until the call. Dense views and
/// linear lane/reduction geometry are dispatcher obligations, not established by this function.
pub(super) fn static_span<S: PartialEq + Clone>(
    plan: &CollectionKernelPlan,
    lane_range: bool,
    shapes: &[Option<Vec<Extent<S>>>],
    written: &[usize],
) -> StaticSpan {
    let source_resource = match plan_span(plan, plan_stages(plan), lane_range, true) {
        PlanSpan::First(reason) => return StaticSpan::First(reason),
        PlanSpan::Replicate => return StaticSpan::Replicates,
        PlanSpan::GridReduce { .. } | PlanSpan::Scan => return StaticSpan::Splits,
        PlanSpan::LaneGrid { source_resource } => source_resource,
    };
    let domain = match shapes.get(source_resource) {
        Some(Some(domain)) => domain,
        Some(None) => return StaticSpan::DependsOnShapes,
        None => return StaticSpan::First(SpanFallback::WritesNotLaneLocal),
    };
    let mut verdict = StaticSpan::Splits;
    for slot in written {
        match shapes.get(*slot) {
            Some(Some(shape)) => {
                match shapes_match(shape.iter().cloned(), domain.iter().cloned()) {
                    ShapeMatch::Same => {}
                    ShapeMatch::Differ => {
                        return StaticSpan::First(SpanFallback::WritesNotLaneLocal);
                    }
                    ShapeMatch::Unknown => verdict = StaticSpan::DependsOnShapes,
                }
            }
            Some(None) => verdict = StaticSpan::DependsOnShapes,
            None => return StaticSpan::First(SpanFallback::WritesNotLaneLocal),
        }
    }
    verdict
}

/// Why a cross-partition sync is avoidable: the planner audit's
/// classification.
///
/// These classes are dispatcher facts and conservative opportunities, not proofs that a
/// transformation is legal or implemented. The spanning runtime counts syncs per entry and
/// `SpanSyncKind` without learning a kernel plan. The dispatcher joins classes to those counters
/// for `faber run --stats-file`; static advice reports opportunities for `faber check --device`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Avoidable {
    /// A split launch's own writes are gathered to every partition because this audit does not
    /// use a read set to bound what other partitions consume. This does not assert that the
    /// kernel's MIR lacks typed read maps.
    UnboundedRead,
    /// A whole-grid reduction reads a buffer the immediately preceding lane grid wrote.
    /// This is a fusion candidate, not a proof of compatible effects, reduction operator,
    /// geometry, or emitter support. Fusion could remove the separate partials dependency.
    FusableWithPrevious {
        /// The entry the reduction would fuse into.
        into_entry: String,
    },
    /// A first-partition launch broadcasts its declared writes for the carried fallback reason.
    FirstFallback(SpanFallback),
    /// The entry writes a buffer proposed for slab storage, but its settled verdict is a
    /// replica forced by another entry. `entry` and `binding` identify that forcing requirement;
    /// it may be a propagated matmul demotion rather than a literal read. This class explains
    /// potential write-gather costs, not a measured transfer.
    WholeReadOfSlabCandidate {
        /// The entry whose binding forces the replica layout.
        entry: String,
        /// Its declared binding.
        binding: u32,
    },
    /// A later binding asked for a different layout than the one the buffer
    /// was laid out in, so the dispatcher moved it: a relayout, correct and
    /// visible, never silent.
    LayoutConflict {
        /// The entry whose binding chose the layout at first upload.
        first_entry: String,
        /// The entry whose binding asked for another.
        second_entry: String,
    },
    /// The entry's owned output is read whole by the next kernel, so the
    /// output must be gathered to every partition before that reader runs.
    OutputGatherForNextReader {
        /// The entry that reads the output whole.
        next_entry: String,
    },
}

impl Avoidable {
    /// The synchronization counter category to which this class is attributed.
    /// Several distinct classes share a kind; this is not a unique row identity.
    pub const fn kind(&self) -> SpanSyncKind {
        match self {
            Self::UnboundedRead
            | Self::WholeReadOfSlabCandidate { .. }
            | Self::OutputGatherForNextReader { .. } => SpanSyncKind::OwnWriteGather,
            Self::FusableWithPrevious { .. } => SpanSyncKind::PartialsAllGather,
            Self::FirstFallback(_) => SpanSyncKind::FirstBroadcast,
            Self::LayoutConflict { .. } => SpanSyncKind::Relayout,
        }
    }

    /// The class's stable spelling in the stats artifact and the audit rows.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::UnboundedRead => "unbounded-read",
            Self::FusableWithPrevious { .. } => "fusable-with-previous",
            Self::FirstFallback(_) => "first-fallback",
            Self::WholeReadOfSlabCandidate { .. } => "whole-read-of-slab-candidate",
            Self::LayoutConflict { .. } => "layout-conflict",
            Self::OutputGatherForNextReader { .. } => "output-gather-for-next-reader",
        }
    }

    /// Return the class-specific text used in audit diagnostics and stats artifacts.
    ///
    /// Every current variant returns its class-specific text: a missing-read-set explanation,
    /// related entry name, fallback spelling, forcing binding, layout pair, or next reader. Names
    /// are entry symbols, not necessarily source function names; static advice may replace them
    /// with source names.
    pub fn detail(&self) -> String {
        match self {
            Self::UnboundedRead => "no read set".to_owned(),
            Self::FusableWithPrevious { into_entry } => into_entry.clone(),
            Self::FirstFallback(reason) => reason.as_str().to_owned(),
            Self::WholeReadOfSlabCandidate { entry, binding } => {
                format!("{entry} binding {binding}")
            }
            Self::LayoutConflict {
                first_entry,
                second_entry,
            } => format!("{first_entry} then {second_entry}"),
            Self::OutputGatherForNextReader { next_entry } => next_entry.clone(),
        }
    }
}

/// Classify synchronization implied by the span declarations alone, in stage order.
///
/// Only nonempty split lane writes and nonempty first-partition broadcasts produce rows.
/// Workgroup partial gathers and fault-record combination on split launches alone do not.
/// A first-partition broadcast containing only a fault record still produces a fallback row.
/// Empty input gives an empty vector; duplicate classes from separate stages are retained for
/// the caller to deduplicate.
pub(super) fn span_avoidables(spans: &[LaunchSpan]) -> Vec<Avoidable> {
    let mut found = Vec::new();
    for span in spans {
        match span {
            LaunchSpan::First {
                written, reason, ..
            } if !written.is_empty() => found.push(Avoidable::FirstFallback(*reason)),
            LaunchSpan::Split { own_writes, .. } if !own_writes.is_empty() => {
                found.push(Avoidable::UnboundedRead);
            }
            _ => {}
        }
    }
    found
}

/// One kernel call as the audit sees it: its entry, its plan, the buffer a
/// whole-grid reduction reduces, and the buffers it writes. `K` identifies a
/// buffer: a run-time buffer id when the dispatcher audits a run, a MIR local
/// when `faber check` audits call order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AuditCall<K> {
    /// Launched entry symbol used to attribute a synchronization class.
    pub(super) entry: String,
    /// Whether the recipe is a lane grid, the producer candidate for reduction fusion.
    pub(super) is_lane_grid: bool,
    /// The reduction source key; `None` if unknown or not a `CollectionKernelPlan::GridReduce`.
    pub(super) reduces: Option<K>,
    /// Buffer keys the call may write; empty means no known writes, not proof of no effects.
    /// Unknown keys and aliases absent from these lists cannot establish an audit opportunity.
    pub(super) writes: Vec<K>,
    /// The written buffers whose binding is an owned slab output (the share
    /// each partition computes), a subset of `writes`.
    pub(super) owned_writes: Vec<K>,
    /// Buffers whose original binding role requires whole storage, irrespective of access mode.
    /// These conservatively model possible readers; write-only bindings can also appear here.
    pub(super) whole_reads: Vec<K>,
}

impl<K> AuditCall<K> {
    /// Construct an audit call from caller-supplied buffer keys.
    ///
    /// `reduces` is retained only for a whole-grid reduction; `None` means its source is unknown or
    /// not applicable. Placement roles start empty and can be installed with `with_roles`.
    /// No buffer membership, alias, or write-set validation is performed.
    pub(super) fn new(
        entry: &str,
        plan: &CollectionKernelPlan,
        reduces: Option<K>,
        writes: Vec<K>,
    ) -> Self {
        Self {
            entry: entry.to_owned(),
            is_lane_grid: matches!(plan, CollectionKernelPlan::LaneGrid { .. }),
            reduces: if matches!(plan, CollectionKernelPlan::GridReduce { .. }) {
                reduces
            } else {
                None
            },
            writes,
            owned_writes: Vec::new(),
            whole_reads: Vec::new(),
        }
    }

    /// The call with its placement roles: the written buffers that are owned
    /// slab outputs and the buffers it binds whole. These replace the previous lists; the caller
    /// must ensure the owned outputs are a subset of `writes` and all keys use one namespace.
    pub(super) fn with_roles(mut self, owned_writes: Vec<K>, whole_reads: Vec<K>) -> Self {
        self.owned_writes = owned_writes;
        self.whole_reads = whole_reads;
        self
    }
}

/// Whether `call` binds whole an owned output written by `previous`.
///
/// The caller establishes adjacency and a shared buffer-key namespace. Returns one
/// `OutputGatherForNextReader` class regardless of how many keys overlap; `None` means no
/// previous call or no recognized overlap. This class does not itself perform a gather.
pub(super) fn output_gather_for_next_reader<K: PartialEq>(
    previous: Option<&AuditCall<K>>,
    call: &AuditCall<K>,
) -> Option<Avoidable> {
    let previous = previous?;
    previous
        .owned_writes
        .iter()
        .any(|written| call.whole_reads.contains(written))
        .then(|| Avoidable::OutputGatherForNextReader {
            next_entry: call.entry.clone(),
        })
}

/// Whether `call` reduces a buffer written by the previous lane-grid call.
///
/// The caller establishes adjacency and coherent buffer-key identity. An absent/non-lane-grid
/// predecessor, absent reduction source, or source not in the previous writes returns `None`.
/// `FusableWithPrevious` identifies an opportunity only; kernel fusion is not performed here.
pub(super) fn fusable_with_previous<K: PartialEq>(
    previous: Option<&AuditCall<K>>,
    call: &AuditCall<K>,
) -> Option<Avoidable> {
    let previous = previous.filter(|previous| previous.is_lane_grid)?;
    let source = call.reduces.as_ref()?;
    previous
        .writes
        .contains(source)
        .then(|| Avoidable::FusableWithPrevious {
            into_entry: previous.entry.clone(),
        })
}

/// Runtime audit state for a spanned dispatcher, keyed by launched entry.
///
/// Classes accumulate across all observations; only predecessor matching is specific to the
/// most recent call. `Default` starts with no predecessor and no report rows.
#[derive(Debug, Default)]
pub struct SpanAudit {
    /// Most recently observed call, or `None` before the first observation.
    previous: Option<AuditCall<u64>>,
    /// Distinct classes by launched entry; query-time sorting gives deterministic stats rows.
    found: std::collections::BTreeMap<String, Vec<Avoidable>>,
}

impl SpanAudit {
    /// Record one spanned kernel call's span and predecessor-fusion classes.
    ///
    /// `reduces` and `writes` use session buffer IDs. The caller must observe calls in actual
    /// execution order; this call becomes the predecessor even when it yields no classes.
    /// Classes are merged by entry without duplicating equal rows. Placement-only reader/gather
    /// classes are not inferred here: these calls start without placement roles.
    pub(super) fn observe(
        &mut self,
        entry: &str,
        plan: &CollectionKernelPlan,
        reduces: Option<u64>,
        writes: Vec<u64>,
        spans: &[LaunchSpan],
    ) {
        let call = AuditCall::new(entry, plan, reduces, writes);
        let mut classes = span_avoidables(spans);
        classes.extend(fusable_with_previous(self.previous.as_ref(), &call));
        self.record(entry, classes);
        self.previous = Some(call);
    }

    /// Record that a buffer first laid out for `first_entry` was moved to
    /// another layout when `second_entry` bound it. Attributes the deduplicated class to
    /// `second_entry` without changing the predecessor used by `observe`.
    /// The caller establishes that a relayout occurred; this method does not inspect buffers.
    pub(super) fn layout_conflict(&mut self, first_entry: &str, second_entry: &str) {
        self.record(
            second_entry,
            vec![Avoidable::LayoutConflict {
                first_entry: first_entry.to_owned(),
                second_entry: second_entry.to_owned(),
            }],
        );
    }

    /// Merge externally derived placement classes for `entry` without changing call adjacency.
    /// The dispatcher obtains these from `PlacementPlan::writer_classes`.
    pub(super) fn placement_classes(&mut self, entry: &str, classes: Vec<Avoidable>) {
        self.record(entry, classes);
    }

    /// Keep each distinct class once per entry; an empty observation creates no stats row.
    fn record(&mut self, entry: &str, classes: Vec<Avoidable>) {
        if classes.is_empty() {
            return;
        }
        let known = self.found.entry(entry.to_owned()).or_default();
        for class in classes {
            if !known.contains(&class) {
                known.push(class);
            }
        }
    }

    /// Return owned rows sorted by entry name and then enum-derived class order.
    /// Repeated observations do not create duplicate `(entry, class)` rows.
    pub fn rows(&self) -> Vec<(String, Avoidable)> {
        self.found
            .iter()
            .flat_map(|(entry, classes)| {
                let mut classes = classes.clone();
                classes.sort();
                classes.into_iter().map(|class| (entry.clone(), class))
            })
            .collect()
    }
}

/// What a binding can be under an owned slab layout (axis 0 only today).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SlabRole {
    /// The dense lane-partitioned output of a split lane grid: each partition
    /// writes its own lanes (alignment unit 1).
    LaneOutput,
    /// A lane grid's read of a neighbour window around its own lanes (the
    /// static halo the launch checks) (alignment unit 1).
    LaneHaloRead,
    /// A lane grid's absolute read of a whole-buffer window (the runtime
    /// gathers it by name) (alignment unit 1).
    GatherRead,
    /// The left operand of a bare matmul: each partition reads the rows of its
    /// own output tiles (alignment unit the tile edge).
    MatmulRows,
    /// The output of such a matmul: each partition writes its own rows.
    MatmulOutputRows,
}

impl SlabRole {
    /// Whether the runtime can launch with partition-relative addressing for this slab role.
    ///
    /// `LaneOutput` is launchable via KIR `Param::SlabOrigin` and `LaunchSpan::Split`.
    /// The matmul roles are launchable via KIR `Param::SlabOrigin` and
    /// `LaunchSpan::SplitWorkgroups`: a GEMV's weight rows and output rows cut on
    /// the output dimension, and each output element stays one full K-fold in
    /// the same order.
    pub const fn launchable(self) -> bool {
        match self {
            Self::LaneOutput
            | Self::LaneHaloRead
            | Self::GatherRead
            | Self::MatmulRows
            | Self::MatmulOutputRows => true,
        }
    }
}

/// Why a binding keeps its buffer whole: every partition holds all of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WholeReason {
    /// A single-lane kernel can address the whole binding regardless of declared access mode.
    SingleLane,
    /// A lane-grid binding has no bounded slab-read role in this placement policy.
    /// This reason does not inspect the image's typed read-map side table.
    UnboundedRead,
    /// A lane grid writes it, but only the shapes bound at the call can prove
    /// the write is lane-local.
    ShapesUnproven,
    /// The kernel runs on the first partition (a recipe, a staged launch, a
    /// write that is not lane-local, or a matmul whose left operand is a
    /// replica).
    FirstPartition,
    /// A reduction or scan folds the whole tensor, strided.
    Reduction,
    /// A matmul operand every row tile reads in full (the right operand, a
    /// batched or grouped operand).
    MatmulOperand,
    /// The emitter gives the binding no slab origin: the kernel addresses it
    /// by the global coordinate.
    NoSlabOrigin,
    /// The slab role has no launch form yet (`SlabRole::launchable`).
    NoLaunchForm,
}

impl WholeReason {
    /// The reason's stable spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleLane => "single-lane",
            Self::UnboundedRead => "unbounded-read",
            Self::ShapesUnproven => "shapes-unproven",
            Self::FirstPartition => "first-partition",
            Self::Reduction => "reduction",
            Self::MatmulOperand => "matmul-operand",
            Self::NoSlabOrigin => "no-slab-origin",
            Self::NoLaunchForm => "no-launch-form",
        }
    }
}

/// What one binding of one kernel asks of its buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// A slab addressing specialization. `role` describes the access pattern; `align_rows`
    /// constrains cuts in axis-zero rows, not bytes. The emitter must support relative addressing.
    /// Proposed alignments from `binding_roles` are at least one; unions combine them by LCM.
    Slab { role: SlabRole, align_rows: u64 },
    /// The binding needs the buffer whole.
    Whole(WholeReason),
}

/// A kernel as the placement plan reads it.
///
/// Entry names, resource bindings, reflected origins, and buffer IDs must belong to one image.
/// `span` is the static classification for that same unit, not an independently selected policy.
pub struct PlacementKernel<'a> {
    /// The kernel's source name.
    pub name: &'a str,
    /// Typed resources, accesses, and recipe from the same image as the reflected origins.
    pub unit: &'a KernelUnit,
    /// What the kernel does on a spanned device (`static_span`).
    pub span: StaticSpan,
    /// The slab-origin arguments reflected for this entry, by resource binding. Each `InlineWord`
    /// carries the launch argument and byte offset within it.
    pub slab_origins: &'a [(u32, InlineWord)],
    /// The rows per workgroup the KIR stage's owned GEMV write carries, when the
    /// stage splits workgroups over whole output rows with a literal unit;
    /// `None` for every other stage.
    pub rows_per_workgroup: Option<u64>,
    /// Stated lane read windows, keyed by resource binding: `None` when the launch's first
    /// stage does not split lanes (it states no lane read set), `Some` (possibly empty) when a
    /// lane split states its reads.
    #[allow(dead_code)]
    pub read_windows: Option<&'a [(u32, radix_kir::program::ReadWindow)]>,
}

/// The static halo a relative read window states: its literal before and after
/// bytes, each side on its own. `None` when a side is not a literal size.
fn relative_halo(window: &radix_kir::program::RelativeRead) -> Option<(u64, u64)> {
    if window.align_rows == 0 {
        return None;
    }
    Some((
        window.before_bytes.literal().ok()??,
        window.after_bytes.literal().ok()??,
    ))
}

/// The read window a stage states for a binding, if any.
fn stated_read_window<'a>(
    kernel: &'a PlacementKernel<'_>,
    slot: usize,
) -> Option<&'a radix_kir::program::ReadWindow> {
    let binding = kernel.unit.resources.get(slot)?.binding.binding;
    kernel
        .read_windows
        .unwrap_or_default()
        .iter()
        .find(|(bound, _)| *bound == binding)
        .map(|(_, window)| window)
}

/// Return one original placement role per resource, preserving resource-slot order.
///
/// A binding can propose a slab only if reflection supplies its origin input. Split lane grids
/// propose dense write-only outputs aligned to one row. A GEMV split over workgroups proposes
/// its read-only weight and write-only output aligned to whole output rows per workgroup; tiled
/// matmuls with both batch counts equal to one, and quantized matmuls, propose the read-only
/// left operand at slot zero and write-only outputs, aligned to the tile edge (at least one).
/// In-out accesses are not promoted to owned outputs. Other matmul operands, reductions, scans, and unsupported/uncertain span
/// cases keep the buffer whole.
/// A product over a resident-transposed right operand splits over output
/// columns, so its right operand (the second read-only resource, after the
/// left one) proposes `MatmulRows` with the launch form's alignment and its
/// left operand stays a whole matmul operand: every partition reads all of it.
/// Missing origins select `NoSlabOrigin`; no launchability policy or final union is applied here.
/// An empty resource list produces no roles. This checks only whether an origin is reflected
/// for a binding, not its argument position or the buffer's bound shape; launch admission owns
/// those checks. No buffer allocation, layout transition, or diagnostic occurs.
pub fn binding_roles(kernel: &PlacementKernel<'_>) -> Vec<Role> {
    let unit = kernel.unit;
    let origin = |slot: usize| {
        unit.resources.get(slot).is_some_and(|resource| {
            kernel.slab_origins.iter().any(|(binding, word)| {
                *binding == resource.binding.binding && word.offset_bytes % 8 == 0
            })
        })
    };
    // A GEMV split over workgroups aligns its slabs to whole output rows per
    // workgroup (the KIR stage's owned write unit); a tiled matmul falls back
    // to its tile edge.
    let tile = kernel.rows_per_workgroup.or(match &unit.plan {
        CollectionKernelPlan::TiledMatMul(plan) if plan.batch == 1 && plan.right_batch == 1 => {
            Some(u64::from(plan.tile).max(1))
        }
        CollectionKernelPlan::QuantizedMatMul(plan) => Some(u64::from(plan.tile).max(1)),
        _ => None,
    });
    let is_matmul = matches!(
        unit.plan,
        CollectionKernelPlan::TiledMatMul(_)
            | CollectionKernelPlan::QuantizedMatMul(_)
            | CollectionKernelPlan::GroupedMatMul(_)
    );
    // A product over a resident-transposed right operand splits over output
    // columns, and the rows of that weight slab are those columns: the right
    // operand (the second read-only resource, after the left operand) is the
    // one a partition owns. Its left operand is read whole by every partition.
    let right_transposed = match &unit.plan {
        CollectionKernelPlan::TiledMatMul(plan) => plan.right_transposed,
        _ => false,
    };
    let transposed_right = right_transposed.then(|| {
        unit.resources
            .iter()
            .enumerate()
            .filter(|(_, resource)| resource.access == MirKernelResourceAccess::Read)
            .map(|(slot, _)| slot)
            .nth(1)
    });
    unit.resources
        .iter()
        .enumerate()
        .map(|(slot, resource)| {
            let written = resource.access == MirKernelResourceAccess::Write;
            let owned = |role, align_rows| {
                if origin(slot) {
                    Role::Slab { role, align_rows }
                } else {
                    Role::Whole(WholeReason::NoSlabOrigin)
                }
            };
            match &unit.plan {
                CollectionKernelPlan::SingleLane => Role::Whole(WholeReason::SingleLane),
                CollectionKernelPlan::LaneGrid { .. } => match kernel.span {
                    StaticSpan::Splits if written => owned(SlabRole::LaneOutput, 1),
                    StaticSpan::Splits if resource.access == MirKernelResourceAccess::Read => {
                        match stated_read_window(kernel, slot) {
                            // Prefer the local halo when both independently proven windows
                            // exist; an absolute bound can span the whole tensor.
                            Some(window)
                                if window.relative.as_ref().and_then(relative_halo).is_some() =>
                            {
                                owned(
                                    SlabRole::LaneHaloRead,
                                    window.relative.as_ref().map_or(1, |r| r.align_rows),
                                )
                            }
                            Some(window) if window.absolute.is_some() => {
                                owned(SlabRole::GatherRead, 1)
                            }
                            _ => Role::Whole(WholeReason::UnboundedRead),
                        }
                    }
                    StaticSpan::DependsOnShapes if written => {
                        Role::Whole(WholeReason::ShapesUnproven)
                    }
                    StaticSpan::First(_) | StaticSpan::Replicates => {
                        Role::Whole(WholeReason::FirstPartition)
                    }
                    _ => Role::Whole(WholeReason::UnboundedRead),
                },
                CollectionKernelPlan::GridReduce { .. } | CollectionKernelPlan::Scan { .. } => {
                    Role::Whole(WholeReason::Reduction)
                }
                _ if is_matmul => match tile {
                    Some(tile) if transposed_right == Some(Some(slot)) => {
                        owned(SlabRole::MatmulRows, tile)
                    }
                    Some(_)
                        if right_transposed && resource.access == MirKernelResourceAccess::Read =>
                    {
                        Role::Whole(WholeReason::MatmulOperand)
                    }
                    Some(tile) if slot == 0 && resource.access == MirKernelResourceAccess::Read => {
                        owned(SlabRole::MatmulRows, tile)
                    }
                    Some(tile) if written => owned(SlabRole::MatmulOutputRows, tile),
                    _ => Role::Whole(WholeReason::MatmulOperand),
                },
                _ => Role::Whole(WholeReason::FirstPartition),
            }
        })
        .collect()
}

/// One binding of one kernel to a buffer, with the role the kernel gave it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundRole {
    /// The entry the target launches.
    pub entry: String,
    /// The kernel's source name.
    pub kernel: String,
    /// The binding's declared index.
    pub binding: u32,
    /// Declared read/write posture, used to identify owned outputs in placement audits.
    pub access: MirKernelResourceAccess,
    /// Original per-resource role from `binding_roles`, retained after settling or demotion.
    pub role: Role,
    /// The largest literal side margin this binding's slab read needs, in bytes; zero for
    /// every role except a lane halo read.
    pub halo_bytes: u64,
    /// Literal bytes read per lane when a relative read window is stated.
    pub lane_read_stride: Option<u64>,
    /// Static launch lane count of a `LaneGrid` reader when its `source_resource`
    /// is distinct from this resource and carries a different known shape.
    pub reader_lanes: Option<u64>,
    /// Whether the binding belongs to a rank-one lane grid.
    pub rank_one: bool,
    /// Set when the plan made the binding need the buffer whole after all: a
    /// matmul output whose left operand is a replica. `None` retains the original role, although
    /// other bindings or an unavailable launch form may still force a replica verdict.
    pub demoted: Option<WholeReason>,
}

/// The binding that kept a slab-eligible buffer a replica.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForcedBy {
    /// Entry symbol of the binding chosen to explain the replica verdict.
    pub entry: String,
    /// The kernel's source name.
    pub kernel: String,
    /// Declared binding number within that entry, not its resource-slot index.
    pub binding: u32,
    /// Whole-buffer requirement, propagated demotion, or unavailable launch form.
    pub reason: WholeReason,
}

impl std::fmt::Display for ForcedBy {
    /// The spelling the refusal and the `placement[]` row carry.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} binding {} ({})",
            self.entry,
            self.binding,
            self.reason.as_str()
        )
    }
}

/// How a buffer is held across the partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Every partition holds the entire logical buffer. `forced_by` explains the selected
    /// whole-buffer requirement, propagated demotion, or missing launch form when any binding
    /// proposed a slab. `None` means no slab role was proposed, not an unexplained refusal.
    Replica { forced_by: Option<ForcedBy> },
    /// Cut along axis 0 into shares aligned to `align_rows` rows, the LCM of all slab
    /// alignments, with `halo_bytes` held past each edge of a share.
    Slab { align_rows: u64, halo_bytes: u64 },
}

/// The device facts the replica-versus-slab policy reads.
///
/// They come from the opened device's partitions, never from live session statistics, so the
/// same program places the same way whatever ran before it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlacementLimits {
    /// The smallest partition budget in bytes, or `None`/zero when the budget is unknown.
    pub min_budget: Option<u64>,
    /// The partitions the split launch runs on. Fewer than two partitions cannot shard.
    pub partitions: u64,
}

impl PlacementLimits {
    /// Limits with no budget and no partitions: every buffer is then a replica.
    pub const fn unknown() -> Self {
        Self {
            min_budget: None,
            partitions: 0,
        }
    }
}

/// The layout the replica-versus-slab policy chooses for one buffer, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChosenLayout {
    /// Every partition holds the whole buffer, for the named reason.
    Replica { reason: String },
    /// Cut along axis 0 into aligned shares.
    Slab,
}

/// Whether the lane shares of a split launch coincide with the owned row shares of an aligned
/// slab. A slab is cut into `ceil(lanes / align_rows)` alignment units shared evenly over
/// `partitions`, while the launch splits `lanes` evenly; a write whose lane share is not exactly
/// the slab's owned rows would be refused by the runtime.
#[must_use]
pub fn lane_shares_coincide(lanes: u64, align_rows: u64, partitions: u64) -> bool {
    if lanes == 0 || align_rows == 0 || partitions == 0 {
        return false;
    }
    let units = lanes.div_ceil(align_rows);
    (0..partitions).all(|index| {
        let (unit_first, unit_end) = even_share(units, partitions, index);
        let (lane_first, lane_end) = even_share(lanes, partitions, index);
        unit_first.saturating_mul(align_rows).min(lanes) == lane_first
            && unit_end.saturating_mul(align_rows).min(lanes) == lane_end
    })
}

/// The per-partition bytes a settled layout occupies: a replica its whole backing, a slab
/// its widest share plus the halo. A binding without a plan allocates as a plain replica,
/// so it occupies its backing too. The per-launch placement accumulator adds this once a
/// binding settles, so a later binding's [`slab_policy_batch`] verdict sees the launch's working
/// set and promotes rather than refusing the allocation at the budgeted runtime.
///
/// The slab side calls [`slab_widest_extent_bytes`], the arithmetic the spanning runtime
/// allocates by, so aligned units and the halo on both edges of an interior share are
/// counted exactly as the allocation will be.
#[must_use]
pub fn layout_occupancy_bytes(layout: Option<&Layout>, backing_bytes: u64, partitions: u64) -> u64 {
    let Some(Layout::Slab(spec)) = layout else {
        return backing_bytes;
    };
    slab_widest_extent_bytes(*spec, backing_bytes, partitions)
}

/// Whether a `Verdict::Slab` buffer has an unaligned tiled `LaneHaloRead` domain.
pub(super) fn has_unaligned_tiled_read(placement: &BufferPlacement, lanes: u64) -> bool {
    placement.bindings.iter().any(|b| match b.role {
        Role::Slab {
            role: SlabRole::LaneHaloRead,
            align_rows,
        } => align_rows == 0 || lanes % align_rows != 0,
        _ => false,
    })
}

/// Whether every binding of `placement` qualifies for the under-budget rank-one stencil fast path.
pub(super) fn is_bounded_stencil(
    placement: &BufferPlacement,
    lanes: u64,
    align_rows: u64,
    halo_bytes: u64,
    backing_bytes: u64,
    partitions: u64,
    rank_one: bool,
) -> bool {
    rank_one
        && halo_bytes > 0
        && align_rows == 1
        && lanes >= partitions
        && partitions >= 2
        && lanes > 0
        && backing_bytes.is_multiple_of(lanes)
        && placement.bindings.iter().any(|b| {
            matches!(
                b.role,
                Role::Slab {
                    role: SlabRole::LaneOutput,
                    ..
                }
            )
        })
        && placement.bindings.iter().all(|b| {
            b.rank_one
                && match b.role {
                    Role::Slab {
                        role: SlabRole::LaneOutput,
                        ..
                    } => true,
                    Role::Slab {
                        role: SlabRole::LaneHaloRead,
                        ..
                    } => b.lane_read_stride == Some(backing_bytes / lanes),
                    _ => false,
                }
        })
}

/// Whether `placement` has no `GatherRead` bindings (so a zero-halo slab stays partition-local).
pub(super) fn is_local_only(placement: &BufferPlacement) -> bool {
    !placement.bindings.iter().any(|b| {
        matches!(
            b.role,
            Role::Slab {
                role: SlabRole::GatherRead,
                ..
            }
        )
    })
}

/// Whether every `LaneHaloRead` binding has a known positive per-lane byte stride and
/// reads within each partition's slab extent.
///
/// A block-reduction reader with fewer lanes than partitions (for example `B = 1` reading a
/// `256`-element buffer across `P >= 2` partitions) spans `[0, backing_bytes)` from partition 0,
/// which exceeds partition 0's local slab extent `[0, backing_bytes / P)` and would be refused
/// at runtime preflight. A dynamic or zero per-lane stride cannot be proven to stay within
/// each partition's extent and fails closed to `Replica`.
fn reader_shares_fit_slab(
    bindings: &[BoundRole],
    lanes: u64,
    align_rows: u64,
    halo_bytes: u64,
    backing_bytes: u64,
    partitions: u64,
) -> bool {
    let has_lane_halo_read = bindings.iter().any(|b| {
        matches!(
            b.role,
            Role::Slab {
                role: SlabRole::LaneHaloRead,
                ..
            }
        )
    });
    if !has_lane_halo_read {
        return true;
    }
    if lanes == 0 || align_rows == 0 || partitions < 2 || !backing_bytes.is_multiple_of(lanes) {
        return false;
    }
    let row_bytes = backing_bytes / lanes;
    let units = lanes.div_ceil(align_rows);
    bindings.iter().all(|b| {
        let Role::Slab {
            role: SlabRole::LaneHaloRead,
            ..
        } = b.role
        else {
            return true;
        };
        let Some(stride) = b.lane_read_stride.filter(|s| *s > 0) else {
            return false;
        };
        if backing_bytes == 0 {
            return true;
        }
        if !backing_bytes.is_multiple_of(stride) {
            return false;
        }
        let inferred_reader_lanes = backing_bytes / stride;
        let reader_lanes = b
            .reader_lanes
            .filter(|&count| count > 0)
            .unwrap_or(inferred_reader_lanes);
        (0..partitions).all(|part| {
            let (r_first, r_end) = even_share(reader_lanes, partitions, part);
            if r_first >= r_end {
                return true;
            }
            let req_lo = r_first.saturating_mul(stride).saturating_sub(b.halo_bytes);
            let req_hi = r_end
                .saturating_mul(stride)
                .saturating_add(b.halo_bytes)
                .min(backing_bytes);
            let (u_first, u_end) = even_share(units, partitions, part);
            let own_lo = u_first
                .saturating_mul(align_rows)
                .min(lanes)
                .saturating_mul(row_bytes);
            let own_hi = u_end
                .saturating_mul(align_rows)
                .min(lanes)
                .saturating_mul(row_bytes);
            if own_lo >= own_hi {
                return false;
            }
            let ext_lo = own_lo.saturating_sub(halo_bytes);
            let ext_hi = own_hi.saturating_add(halo_bytes).min(backing_bytes);
            req_lo >= ext_lo && req_hi <= ext_hi
        })
    })
}

/// One contiguous even share `[first, end)` of `units` over `count`, in partition order.
fn even_share(units: u64, count: u64, index: u64) -> (u64, u64) {
    let base = units / count;
    let remainder = units % count;
    let first = index * base + index.min(remainder);
    (first, first + base + u64::from(index < remainder))
}

/// One settled slab candidate evaluated by [`slab_policy_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabCandidate {
    /// Required slab row alignment.
    pub align_rows: u64,
    /// Axis-0 lane count of the bound backing.
    pub lanes: u64,
    /// Logical byte length of the bound backing.
    pub backing_bytes: u64,
    /// Largest side halo needed by readers of this buffer, in bytes.
    pub halo_bytes: u64,
}

/// One bound buffer evaluated by [`PlacementPlan::choose_layouts`].
#[derive(Debug, Clone, Copy)]
pub struct LayoutCandidate<'a> {
    /// Settled placement group for the buffer.
    pub placement: &'a BufferPlacement,
    /// Axis-0 lane count of the bound backing.
    pub lanes: u64,
    /// Logical byte length of the bound backing.
    pub backing_bytes: u64,
    /// Whether the bound tensor is rank one.
    pub rank_one: bool,
}

/// Two-pass replica-versus-slab policy across a set of settled slab candidates.
///
/// Pass 1 sums the combined replica footprint (`reserved_bytes` plus every candidate's
/// `backing_bytes + halo_bytes`) against the smallest partition's budget. If the aggregate fits,
/// all candidates stay replicas. Otherwise Pass 2 promotes every slab-eligible candidate (whose
/// lane shares coincide with aligned owned rows) to [`ChosenLayout::Slab`] together, preventing
/// greedy binding-order OOM where an earlier buffer stays a replica and leaves insufficient
/// headroom for later slabbed buffers.
#[must_use]
pub fn slab_policy_batch(
    candidates: &[SlabCandidate],
    limits: PlacementLimits,
    reserved_bytes: u64,
) -> Vec<ChosenLayout> {
    if limits.partitions < 2 {
        return vec![
            ChosenLayout::Replica {
                reason: "single partition".to_owned(),
            };
            candidates.len()
        ];
    }
    let Some(min_budget) = limits.min_budget.filter(|budget| *budget > 0) else {
        return vec![
            ChosenLayout::Replica {
                reason: "budget unknown".to_owned(),
            };
            candidates.len()
        ];
    };
    let aggregate_needed = candidates.iter().fold(reserved_bytes, |acc, candidate| {
        acc.saturating_add(candidate.backing_bytes)
            .saturating_add(candidate.halo_bytes)
    });
    if aggregate_needed <= min_budget {
        let reason =
            format!("fits per-partition budget ({aggregate_needed} <= {min_budget} bytes)");
        return vec![ChosenLayout::Replica { reason }; candidates.len()];
    }
    candidates
        .iter()
        .map(|candidate| {
            if !lane_shares_coincide(candidate.lanes, candidate.align_rows, limits.partitions) {
                ChosenLayout::Replica {
                    reason: format!(
                        "lane shares misaligned ({} lanes, align {} rows, {} partitions)",
                        candidate.lanes, candidate.align_rows, limits.partitions
                    ),
                }
            } else {
                ChosenLayout::Slab
            }
        })
        .collect()
}

/// The replica-versus-slab policy for a settled slab candidate.
///
/// A buffer is a replica unless its full replica plus the halo its readers need plus the
/// launch's `reserved_bytes` — the working set already placed before it in binding order
/// (see [`layout_occupancy_bytes`]) and the fault arena's reservation floor — would exceed
/// the smallest partition's budget. Only such per-launch, plan-derived facts feed the
/// verdict, never live session statistics. An unknown budget, fewer than two partitions, or
/// lane shares that do not coincide with the slab's aligned owned rows also keep it a
/// replica, each with a named reason.
#[cfg(test)]
#[must_use]
pub fn slab_policy(
    align_rows: u64,
    limits: PlacementLimits,
    lanes: u64,
    backing_bytes: u64,
    halo_bytes: u64,
    reserved_bytes: u64,
) -> ChosenLayout {
    slab_policy_batch(
        &[SlabCandidate {
            align_rows,
            lanes,
            backing_bytes,
            halo_bytes,
        }],
        limits,
        reserved_bytes,
    )
    .into_iter()
    .next()
    .unwrap_or_else(|| ChosenLayout::Replica {
        reason: "replica".to_owned(),
    })
}

/// One program buffer in the placement plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferPlacement {
    /// Representative display name retained during alias merging.
    /// Names are labels, not alias identities; distinct groups can share a name.
    pub name: String,
    /// Whether any resource version in this group has more than one element. Scalar arguments
    /// and zero/singleton-element tensors do not by themselves set this reporting flag.
    pub tensor: bool,
    /// Bindings in insertion order; alias merging appends groups in buffer-id order.
    pub bindings: Vec<BoundRole>,
    /// Settled layout shared by every aliased identity and binding in this group.
    pub verdict: Verdict,
    /// The first axis bound anywhere in this group, when every binding that carries one agrees;
    /// the lane count a split launch runs over.
    pub lanes: Option<u64>,
}

/// The placement of every buffer: for each, the union of its roles over
/// every kernel that binds it, and the one layout that union allows.
///
/// A buffer is a slab when every binding is a slab role admitted by the caller's policy and no
/// binding is demoted. Otherwise it is a replica; a forcing binding is named if a slab was
/// proposed. A matmul with a proposed row-slab left operand whose union becomes a replica also
/// demotes its row-slab outputs. Demotions propagate through consumers until stable.
///
/// The plan is keyed by program-local `BufferId` groups, not source names. The caller supplies
/// `aliases` where distinct program identities use the same host storage at kernel call sites;
/// the plan unions those identities before settling roles. It does not discover aliases itself
/// or establish equivalence between independently constructed device programs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlacementPlan {
    /// Settled groups by smallest aliased ID; unaliased buffers keep their own IDs.
    buffers: BTreeMap<BufferId, BufferPlacement>,
    /// Each aliased id to the lowest id of its group, where `buffers` holds
    /// the group.
    roots: BTreeMap<BufferId, BufferId>,
    /// Device facts the replica-versus-slab policy reads.
    limits: PlacementLimits,
}

impl PlacementPlan {
    /// Plan `kernels`. `launchable` says which slab roles the caller can
    /// execute; a role it refuses binds whole (`WholeReason::NoLaunchForm`).
    ///
    /// `aliases` must use this program's buffer IDs; transitive groups use their smallest ID as
    /// the lookup key. `limits` are the opened device's partition facts; they are read by
    /// [`Self::chosen_layout`], never from live session statistics. Empty kernels produce no
    /// placements, even if aliases are supplied. The policy is queried repeatedly and must be
    /// stable. Whole-buffer requirements outrank
    /// propagated demotions, which outrank unavailable launch forms when choosing an explanation;
    /// ties retain the first binding in insertion order. Only the returned plan is mutated.
    ///
    /// An alignment LCM that exceeds `u64` conservatively keeps the buffer replicated.
    pub(super) fn build(
        kernels: &[PlacementKernel<'_>],
        aliases: &[(BufferId, BufferId)],
        launchable: impl Fn(SlabRole) -> bool,
        limits: PlacementLimits,
    ) -> Self {
        /// Follow the strictly decreasing alias-parent chain; an absent entry is its own root.
        /// The construction below maintains acyclicity without path compression during lookup.
        fn find(roots: &BTreeMap<BufferId, BufferId>, mut id: BufferId) -> BufferId {
            while let Some(next) = roots.get(&id) {
                id = *next;
            }
            id
        }
        let mut buffers: BTreeMap<BufferId, BufferPlacement> = BTreeMap::new();
        for kernel in kernels {
            let roles = binding_roles(kernel);
            for (slot, (resource, role)) in kernel.unit.resources.iter().zip(roles).enumerate() {
                let tensor = resource.version.element_count > 1;
                let lanes = resource
                    .version
                    .shape
                    .as_ref()
                    .and_then(|shape| shape.first().copied());
                let placement =
                    buffers
                        .entry(resource.buffer.id)
                        .or_insert_with(|| BufferPlacement {
                            name: resource.buffer.name.clone(),
                            tensor,
                            bindings: Vec::new(),
                            verdict: Verdict::Replica { forced_by: None },
                            lanes,
                        });
                placement.tensor |= tensor;
                placement.lanes = match (placement.lanes, lanes) {
                    (Some(seen), Some(bound)) if seen != bound => None,
                    (None, _) => None,
                    (seen, _) => seen,
                };
                let halo_bytes = if matches!(
                    role,
                    Role::Slab {
                        role: SlabRole::LaneHaloRead,
                        ..
                    }
                ) {
                    kernel
                        .read_windows
                        .unwrap_or_default()
                        .iter()
                        .find(|(bound, _)| *bound == resource.binding.binding)
                        .and_then(|(_, window)| window.relative.as_ref())
                        .and_then(relative_halo)
                        .map_or(0, |(before, after)| before.max(after))
                } else {
                    0
                };
                let reader_lanes = match &kernel.unit.plan {
                    CollectionKernelPlan::LaneGrid {
                        source_resource: Some(source_resource),
                        ..
                    } if *source_resource != slot => {
                        let source_lanes = kernel
                            .unit
                            .resources
                            .get(*source_resource)
                            .and_then(|source| source.version.shape.as_ref())
                            .and_then(|shape| {
                                shape.iter().try_fold(1u64, |acc, &e| acc.checked_mul(e))
                            })
                            .filter(|&count| count > 0);
                        let resource_lanes = resource
                            .version
                            .shape
                            .as_ref()
                            .and_then(|shape| {
                                shape.iter().try_fold(1u64, |acc, &e| acc.checked_mul(e))
                            })
                            .filter(|&count| count > 0);
                        source_lanes.filter(|&src| resource_lanes != Some(src))
                    }
                    _ => None,
                };
                placement.bindings.push(BoundRole {
                    entry: kernel.unit.entry.clone(),
                    kernel: kernel.name.to_owned(),
                    binding: resource.binding.binding,
                    access: resource.access,
                    role,
                    halo_bytes,
                    lane_read_stride: stated_read_window(kernel, slot)
                        .and_then(|window| window.relative.as_ref())
                        .and_then(|relative| relative.bytes_per_unit.literal().ok().flatten()),
                    reader_lanes,
                    rank_one: matches!(
                        kernel.unit.plan,
                        CollectionKernelPlan::LaneGrid { rank: 1, .. }
                    ),
                    demoted: None,
                });
            }
        }
        let mut roots: BTreeMap<BufferId, BufferId> = BTreeMap::new();
        // Linking only larger roots to smaller ones prevents cycles and gives a deterministic
        // representative independent of which alias first supplied the shared host value.
        for (a, b) in aliases {
            let (a, b) = (find(&roots, *a), find(&roots, *b));
            if a != b {
                roots.insert(a.max(b), a.min(b));
            }
        }
        for (id, root) in roots.clone() {
            let root = find(&roots, root);
            roots.insert(id, root);
            let Some(moved) = buffers.remove(&id) else {
                continue;
            };
            let target = buffers.entry(root).or_insert_with(|| BufferPlacement {
                name: moved.name.clone(),
                tensor: false,
                bindings: Vec::new(),
                verdict: Verdict::Replica { forced_by: None },
                lanes: None,
            });
            target.tensor |= moved.tensor;
            target.lanes = match (target.lanes, moved.lanes) {
                (Some(seen), Some(bound)) if seen != bound => None,
                (None, _) => None,
                (seen, _) => seen,
            };
            target.bindings.extend(moved.bindings);
        }
        let mut plan = Self {
            buffers,
            roots,
            limits,
        };
        plan.settle(kernels, &launchable);
        plan
    }

    /// Resolve a buffer ID to its group representative, or return an unaliased ID unchanged.
    /// `build` flattens parent chains before storing `roots`, so one lookup suffices here.
    fn root(&self, id: BufferId) -> BufferId {
        self.roots.get(&id).copied().unwrap_or(id)
    }

    /// Compute verdicts, demoting row-slab matmul outputs when their proposed left operand is
    /// a replica. The original roles stay intact so later audits can explain lost slab candidates.
    /// Each changing iteration marks at least one previously undemoted binding; no demotion is
    /// reversed, so this fixed-point pass terminates for a stable launchability policy.
    fn settle(&mut self, kernels: &[PlacementKernel<'_>], launchable: &impl Fn(SlabRole) -> bool) {
        loop {
            for placement in self.buffers.values_mut() {
                placement.verdict = Self::verdict_of(&placement.bindings, launchable);
            }
            let mut moved = false;
            for kernel in kernels {
                let Some(left) = kernel
                    .unit
                    .resources
                    .first()
                    .map(|resource| self.root(resource.buffer.id))
                else {
                    continue;
                };
                let rows = self.buffers.get(&left).is_some_and(|placement| {
                    placement.bindings.iter().any(|bound| {
                        bound.entry == kernel.unit.entry
                            && matches!(
                                bound.role,
                                Role::Slab {
                                    role: SlabRole::MatmulRows,
                                    ..
                                }
                            )
                    })
                });
                if !rows || matches!(self.buffers[&left].verdict, Verdict::Slab { .. }) {
                    continue;
                }
                for resource in &kernel.unit.resources {
                    let root = self.root(resource.buffer.id);
                    let Some(placement) = self.buffers.get_mut(&root) else {
                        continue;
                    };
                    for bound in &mut placement.bindings {
                        if bound.entry == kernel.unit.entry
                            && matches!(
                                bound.role,
                                Role::Slab {
                                    role: SlabRole::MatmulOutputRows,
                                    ..
                                }
                            )
                        {
                            if bound.demoted.is_none() {
                                bound.demoted = Some(WholeReason::FirstPartition);
                                moved = true;
                            }
                        }
                    }
                }
            }
            if !moved {
                return;
            }
        }
    }

    /// Return a replica explanation before computing slab alignment; tied reasons keep insertion
    /// order. With no forcing reason, take the LCM of all original slab alignments (one if empty).
    fn verdict_of(bindings: &[BoundRole], launchable: &impl Fn(SlabRole) -> bool) -> Verdict {
        // Why each binding needs the buffer whole, in the order a reader
        // should be told: the kernel's own work first, then the plan's
        // demotion of a matmul output, then a slab role no launch form serves.
        let whole = |bound: &BoundRole| match (bound.role, bound.demoted) {
            (Role::Whole(reason), _) => Some((0, reason)),
            (Role::Slab { .. }, Some(reason)) => Some((1, reason)),
            (Role::Slab { role, .. }, None) if !launchable(role) => {
                Some((2, WholeReason::NoLaunchForm))
            }
            (Role::Slab { .. }, None) => None,
        };
        let forcing = bindings
            .iter()
            .filter_map(|bound| whole(bound).map(|(tier, reason)| (tier, bound, reason)))
            .min_by_key(|(tier, _, _)| *tier);
        if let Some((_, bound, reason)) = forcing {
            let has_slab = bindings
                .iter()
                .any(|bound| matches!(bound.role, Role::Slab { .. }));
            return Verdict::Replica {
                forced_by: has_slab.then(|| ForcedBy {
                    entry: bound.entry.clone(),
                    kernel: bound.kernel.clone(),
                    binding: bound.binding,
                    reason,
                }),
            };
        }
        let Some(align_rows) = bindings
            .iter()
            .filter_map(|bound| match bound.role {
                Role::Slab { align_rows, .. } => Some(align_rows),
                Role::Whole(_) => None,
            })
            .try_fold(1u64, checked_lcm)
        else {
            return Verdict::Replica { forced_by: None };
        };
        let halo_bytes = bindings
            .iter()
            .filter(|bound| matches!(bound.role, Role::Slab { .. }))
            .map(|bound| bound.halo_bytes)
            .max()
            .unwrap_or(0);
        Verdict::Slab {
            align_rows,
            halo_bytes,
        }
    }

    /// The plan's partition count, or 0 without a plan.
    pub fn partitions(&self) -> u64 {
        self.limits.partitions
    }

    /// Choose layouts for one or more bound buffers of a launch using a two-pass budget check.
    ///
    /// Pass 1 settles forced replicas, alignment/reader-fit refusals, and under-budget local/stencil
    /// fast-path slabs into `fixed_bytes`. Pass 2 evaluates all remaining budget-gated slab
    /// candidates together via [`slab_policy_batch`] so that when their combined replica footprint
    /// exceeds the smallest partition's budget, all slab-eligible candidates promote to `Slab`
    /// together instead of greedily keeping earlier bindings as replicas.
    pub fn choose_layouts(
        &self,
        candidates: &[LayoutCandidate<'_>],
        reserved_bytes: u64,
    ) -> Vec<ChosenLayout> {
        let mut results: Vec<Option<ChosenLayout>> = vec![None; candidates.len()];
        let mut fixed_bytes = reserved_bytes;
        let mut budget_indices: Vec<usize> = Vec::new();
        let mut budget_candidates: Vec<SlabCandidate> = Vec::new();

        for (index, candidate) in candidates.iter().enumerate() {
            let placement = candidate.placement;
            let lanes = candidate.lanes;
            let backing_bytes = candidate.backing_bytes;
            let rank_one = candidate.rank_one;
            match &placement.verdict {
                Verdict::Slab {
                    align_rows,
                    halo_bytes,
                } => {
                    // A tiled reader may access the rest of its last tile even when
                    // the final lane share is clipped. It therefore needs an aligned
                    // domain end as well as aligned interior cuts.
                    if has_unaligned_tiled_read(placement, lanes) {
                        results[index] = Some(ChosenLayout::Replica {
                            reason: "tiled read domain is not aligned".to_owned(),
                        });
                        fixed_bytes = fixed_bytes.saturating_add(backing_bytes);
                        continue;
                    }
                    if self.limits.partitions >= 2
                        && !reader_shares_fit_slab(
                            &placement.bindings,
                            lanes,
                            *align_rows,
                            *halo_bytes,
                            backing_bytes,
                            self.limits.partitions,
                        )
                    {
                        results[index] = Some(ChosenLayout::Replica {
                            reason: "reader lane share exceeds slab extent".to_owned(),
                        });
                        fixed_bytes = fixed_bytes.saturating_add(backing_bytes);
                        continue;
                    }
                    // A haloed stencil needs a rank-one read/write pipeline whose every
                    // reader advances exactly one backing row per lane. Zero-halo slab
                    // verdicts need no such stencil-specific proof.
                    let bounded_stencil = is_bounded_stencil(
                        placement,
                        lanes,
                        *align_rows,
                        *halo_bytes,
                        backing_bytes,
                        self.limits.partitions,
                        rank_one,
                    );
                    // An absolute gather bound can be conservative (including a carrier-capped
                    // generic index). Keep a fitting replica instead of turning that bound into
                    // an unnecessary slab gather; do not clamp it or change budget-forced slabs.
                    let local_only = is_local_only(placement);
                    if (bounded_stencil || (*halo_bytes == 0 && local_only))
                        && self.limits.partitions >= 2
                        && lanes >= self.limits.partitions
                        && lanes > 0
                        && backing_bytes.is_multiple_of(lanes)
                    {
                        let slab_bytes = slab_widest_extent_bytes(
                            SlabSpec {
                                row_bytes: backing_bytes / lanes,
                                align_rows: *align_rows,
                                halo_bytes: *halo_bytes,
                            },
                            backing_bytes,
                            self.limits.partitions,
                        );
                        if slab_bytes < backing_bytes
                            && self.limits.min_budget.is_some_and(|budget| {
                                budget > 0 && slab_bytes.saturating_add(fixed_bytes) <= budget
                            })
                            && lane_shares_coincide(lanes, *align_rows, self.limits.partitions)
                        {
                            results[index] = Some(ChosenLayout::Slab);
                            fixed_bytes = fixed_bytes.saturating_add(slab_bytes);
                            continue;
                        }
                    }
                    budget_indices.push(index);
                    budget_candidates.push(SlabCandidate {
                        align_rows: *align_rows,
                        lanes,
                        backing_bytes,
                        halo_bytes: *halo_bytes,
                    });
                }
                Verdict::Replica {
                    forced_by: Some(forced),
                } => {
                    results[index] = Some(ChosenLayout::Replica {
                        reason: forced.to_string(),
                    });
                    fixed_bytes = fixed_bytes.saturating_add(backing_bytes);
                }
                Verdict::Replica { forced_by: None } => {
                    results[index] = Some(ChosenLayout::Replica {
                        reason: "replica".to_owned(),
                    });
                    fixed_bytes = fixed_bytes.saturating_add(backing_bytes);
                }
            }
        }

        if !budget_candidates.is_empty() {
            let batch = slab_policy_batch(&budget_candidates, self.limits, fixed_bytes);
            for (index, layout) in budget_indices.into_iter().zip(batch) {
                results[index] = Some(layout);
            }
        }

        results
            .into_iter()
            .map(|entry| {
                entry.unwrap_or_else(|| ChosenLayout::Replica {
                    reason: "replica".to_owned(),
                })
            })
            .collect()
    }

    /// The layout for `placement` when its backing of `backing_bytes` binds with
    /// `reserved_bytes` already placed earlier in the same launch, and why.
    /// Proven zero-halo slabs without gather readers and rank-one stencils can prefer a smaller
    /// slab even under budget; other candidates use the budget policy. The choice reads only the plan,
    /// bound shape and backing, never live session statistics.
    pub fn chosen_layout(
        &self,
        placement: &BufferPlacement,
        lanes: u64,
        backing_bytes: u64,
        reserved_bytes: u64,
        rank_one: bool,
    ) -> ChosenLayout {
        self.choose_layouts(
            &[LayoutCandidate {
                placement,
                lanes,
                backing_bytes,
                rank_one,
            }],
            reserved_bytes,
        )
        .into_iter()
        .next()
        .unwrap_or_else(|| ChosenLayout::Replica {
            reason: "replica".to_owned(),
        })
    }

    /// Replace one group's settled verdict, for a test that pins the policy on a
    /// buffer whose role fixture cannot itself carry the alignment.
    #[cfg(test)]
    pub fn force_verdict(&mut self, id: BufferId, verdict: Verdict) {
        if let Some(placement) = self.buffers.get_mut(&self.root(id)) {
            placement.verdict = verdict;
        }
    }

    /// Look up `id` through its alias root; `None` means no supplied kernel binds that group.
    pub fn buffer(&self, id: BufferId) -> Option<&BufferPlacement> {
        self.buffers.get(&self.root(id))
    }

    /// Every group with any resource version containing more than one element, in root-ID order.
    /// Singleton/empty tensors are omitted like scalars; this is a size-based reporting filter.
    pub fn tensors(&self) -> impl Iterator<Item = (BufferId, &BufferPlacement)> {
        self.buffers
            .iter()
            .filter(|(_, placement)| placement.tensor)
            .map(|(id, placement)| (*id, placement))
    }

    /// Return the first matching binding's original role through `id`'s alias root.
    /// `None` means the buffer or binding is absent. Propagated demotions and launchability do
    /// not rewrite this role. The settled verdict reflects the policy supplied to `build`;
    /// with the static all-roles policy, even that verdict does not establish executability.
    pub fn role_of(&self, id: BufferId, entry: &str, binding: u32) -> Option<Role> {
        self.buffer(id)?
            .bindings
            .iter()
            .find(|bound| bound.entry == entry && bound.binding == binding)
            .map(|bound| bound.role)
    }

    /// The classes of `entry`'s writes the plan explains: a written buffer
    /// that could be a slab but is a replica because another kernel binds it
    /// whole (`Avoidable::WholeReadOfSlabCandidate`). Duplicate forcing bindings are omitted;
    /// an empty result means no cross-entry forcing write was found, not that no sync occurs.
    pub fn writer_classes(&self, entry: &str) -> Vec<Avoidable> {
        let mut found = Vec::new();
        for (_, forced) in self.forced_writes(entry) {
            let class = Avoidable::WholeReadOfSlabCandidate {
                entry: forced.entry.clone(),
                binding: forced.binding,
            };
            if !found.contains(&class) {
                found.push(class);
            }
        }
        found
    }

    /// The buffers `entry` writes in a slab role that are replicas because a
    /// binding of another kernel needs them whole, with that binding. Same-entry reasons and
    /// unavailable launch forms are excluded; results follow root-buffer order.
    /// Forcing may come from an original whole role or a propagated demotion. There is one
    /// result per qualifying buffer group; different groups can name the same forcing binding.
    /// An empty vector is not proof of transport-free execution.
    pub fn forced_writes(&self, entry: &str) -> Vec<(&BufferPlacement, &ForcedBy)> {
        self.buffers
            .values()
            .filter_map(|placement| {
                let Verdict::Replica {
                    forced_by: Some(forced),
                } = &placement.verdict
                else {
                    return None;
                };
                let writes = placement.bindings.iter().any(|bound| {
                    bound.entry == entry
                        && bound.access == MirKernelResourceAccess::Write
                        && matches!(bound.role, Role::Slab { .. })
                });
                (writes && forced.entry != entry && forced.reason != WholeReason::NoLaunchForm)
                    .then_some((placement, forced))
            })
            .collect()
    }
}

/// Combine alignment units without overflowing when independent readers are composed.
fn checked_lcm(a: u64, b: u64) -> Option<u64> {
    // Divide by the common factor first to avoid an unnecessarily large intermediate product.
    /// Greatest common divisor; Euclidean remainders decrease until a zero divisor terminates.
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    if a == 0 || b == 0 {
        return Some(a.max(b));
    }
    (a / gcd(a, b)).checked_mul(b)
}

#[cfg(test)]
#[path = "span_plan_test.rs"]
pub mod tests;
