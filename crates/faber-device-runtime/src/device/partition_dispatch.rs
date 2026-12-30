//! Translate typed MIR access proofs into private-partition launch operations.
//!
//! Included by `session_dispatch`, this module adds no scheduler or device execution. It combines
//! image-provided read windows and identity-sum bindings with one call's resource types, shapes,
//! and launch-argument positions. Function IDs must belong to the image installed in this
//! dispatcher; resource slots, binding numbers, and argument positions are distinct namespaces.
//!
//! Missing proofs, unsupported shapes/plans/stages, and recoverable fault sites return structured
//! device-unsupported errors before the caller configures or launches the stage. Success describes
//! either linearized lane work over one call-site extent product of any rank, an i32 identity
//! sum, or its already-completed combine stage. It does
//! not itself allocate device storage, transfer, launch, or mutate the session; `session_dispatch`
//! consumes the operation immediately before launch.

use super::*;
use radix_device_core::runtime::{InlineWord, PartitionBinding, PartitionOperation};

impl SessionKernelDispatcher {
    /// Replace the private-placement proofs for this dispatcher's image, without merging old rows.
    ///
    /// `reads` contains lane-relative read windows and full-domain write facts; `sums` maps a
    /// reduction function to its proven i32 identity-sum source binding, not a resource index.
    /// Both maps must come from the same validated MIR as the installed kernels. Empty maps
    /// disable the corresponding private operations; this setter does not validate their origin.
    pub fn set_partition_facts(
        &mut self,
        reads: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneReadMap>>,
        sums: BTreeMap<MirFunctionId, u32>,
    ) {
        self.read_maps = reads;
        self.identity_sums = sums;
    }

    /// Describe one physical stage using proofs for `unit` and this call's concrete bindings.
    ///
    /// `kinds` and `shapes` are indexed by `unit.resources`; `positions` translates those slots
    /// into launch-argument positions, including any intervening genus arguments. `stage` is
    /// zero-based. `fault_binding` is the optional fault-record argument position, passed through
    /// for lane work; `None` means there is no record. The caller must supply a position for
    /// every resource. No session state is changed by this query.
    ///
    /// # Errors
    /// Returns a device-unsupported `HostError` naming the entry. Recoverable sites use refusal
    /// `private_recoverable_commit_unproven`; absent/incompatible proofs, shapes, element kinds,
    /// plans, or stages use `private_partition_facts_unproven`.
    ///
    /// # Panics
    /// The sum path directly indexes `positions` at the source and destination resource slots;
    /// an incomplete position row can panic. The dispatcher constructs one position per resource.
    pub(super) fn private_partition_operation(
        &self,
        unit: &KernelUnit,
        kinds: &[Result<ElementKind, UnsupportedElement>],
        shapes: &[Vec<u64>],
        positions: &[usize],
        stage: usize,
        fault_binding: Option<usize>,
    ) -> HostResult<PartitionOperation> {
        // Partition-local completion alone cannot prove the source order in which recoverable
        // writes should commit. Refuse before deriving even an otherwise valid access window.
        if self.faults.has_recoverable_sites(&unit.entry) {
            return Err(HostError::device_not_yet(
                "private placement lacks an ordered recoverable-write commit proof",
            )
            .with_arg("refusal", "private_recoverable_commit_unproven")
            .with_arg("entry", unit.entry.clone()));
        }
        let refuse = || {
            HostError::device_not_yet("kernel has no verified private-partition execution plan")
                .with_arg("refusal", "private_partition_facts_unproven")
                .with_arg("entry", unit.entry.clone())
        };
        // Packed word images do not carry private logical-lane coordinates,
        // including when a native resource supplies the grid or reduction.
        if kinds.iter().any(|kind| {
            matches!(
                kind.as_ref().ok().map(|kind| kind.scalar),
                Some(ScalarKind::PackedWord { .. })
            )
        }) {
            return Err(refuse());
        }
        match &unit.plan {
            CollectionKernelPlan::LaneGrid {
                source_resource,
                head_axes,
                ..
            } => {
                if stage != 0 || !head_axes.is_empty() {
                    return Err(refuse());
                }
                let source_resource = source_resource.ok_or_else(refuse)?;
                let source_shape = shapes
                    .get(source_resource)
                    .filter(|shape| !shape.is_empty())
                    .ok_or_else(refuse)?;
                let source_kind = *kinds
                    .get(source_resource)
                    .and_then(|kind| kind.as_ref().ok())
                    .ok_or_else(refuse)?;
                let domain = source_kind
                    .cell_count_for_shape(source_shape)
                    .ok_or_else(refuse)?;
                let maps = self.read_maps.get(&unit.function).ok_or_else(refuse)?;
                let mut bindings = Vec::new();
                for map in maps {
                    let slot = unit
                        .resources
                        .iter()
                        .position(|r| r.binding.binding == map.binding)
                        .ok_or_else(refuse)?;
                    let resource = unit.resources.get(slot).ok_or_else(refuse)?;
                    if resource.access != map.access {
                        return Err(refuse());
                    }
                    // Every lane binding must address the source's own coordinate space: equal
                    // extent products with different shapes (a flattened or reordered view) would
                    // reinterpret the canonical axis facts against a different geometry.
                    let kind = *kinds
                        .get(slot)
                        .and_then(|k| k.as_ref().ok())
                        .ok_or_else(refuse)?;
                    let elements = shapes
                        .get(slot)
                        .filter(|shape| *shape == source_shape)
                        .and_then(|shape| kind.cell_count_for_shape(shape))
                        .ok_or_else(refuse)?;
                    let written = map.access != MirKernelResourceAccess::Read;
                    // A private output slice must be completely initialized; a partial writer
                    // would leave holes whose prior contents are not available in that partition.
                    if written && !map.writes_full_lane_domain {
                        return Err(refuse());
                    }
                    let origin_argument = self
                        .slab_origins
                        .get(&unit.entry)
                        .and_then(|origins| {
                            origins.iter().find(|origin| origin.buffer == map.binding)
                        })
                        .map(|origin| InlineWord {
                            argument: origin.position as usize,
                            offset_bytes: origin.offset_bytes as usize,
                        });
                    bindings.push(PartitionBinding {
                        argument: *positions.get(slot).ok_or_else(refuse)?,
                        origin_argument,
                        element_bytes: kind.width() as u64,
                        elements,
                        read_offsets: map.min_offset.zip(map.max_offset),
                        written,
                    });
                }
                if bindings.is_empty() {
                    return Err(refuse());
                }
                Ok(PartitionOperation::Lanes {
                    lanes: domain,
                    bindings,
                    fault_binding,
                })
            }
            CollectionKernelPlan::GridReduce {
                source_resource,
                group_shape: None,
                ..
            } => {
                let binding = *self.identity_sums.get(&unit.function).ok_or_else(refuse)?;
                let source = unit
                    .resources
                    .iter()
                    .position(|r| r.binding.binding == binding)
                    .ok_or_else(refuse)?;
                if Some(source) != *source_resource {
                    return Err(refuse());
                }
                let written: Vec<_> = unit
                    .resources
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.access != MirKernelResourceAccess::Read)
                    .map(|(i, _)| i)
                    .collect();
                if written.len() != 1 {
                    return Err(refuse());
                }
                let destination = written[0];
                for slot in [source, destination] {
                    if !kinds.get(slot).is_some_and(|k| {
                        matches!(
                            k,
                            Ok(ElementKind {
                                scalar: ScalarKind::I32,
                                lanes: None
                            })
                        )
                    }) {
                        return Err(refuse());
                    }
                }
                let count = shapes
                    .get(source)
                    .filter(|s| s.len() == 1)
                    .ok_or_else(refuse)?[0];
                if shapes.get(destination).map(Vec::as_slice) != Some(&[1]) {
                    return Err(refuse());
                }
                // The private sum operation includes its combine. The logical second stage
                // remains in the launch sequence, but must not reduce the same source again.
                if stage == 0 {
                    Ok(PartitionOperation::SumI32 {
                        source: positions[source],
                        destination: positions[destination],
                        elements: count,
                    })
                } else if stage == 1 {
                    Ok(PartitionOperation::CompletedStage {
                        producer_entry: unit.entry.clone(),
                    })
                } else {
                    Err(refuse())
                }
            }
            _ => Err(refuse()),
        }
    }
}

impl SessionKernelDispatcher {
    /// The private-partition operation of one stage of a KIR class program,
    /// refused by name: no stage a KIR program states has one yet.
    ///
    /// A private-placement runtime windows a launch by lane: each partition
    /// holds the bytes of its own lanes (a slab cut) and the kernel adds an
    /// origin word to its global coordinates. A KIR row stage splits by
    /// workgroup unit (`R` rows per unit, its last unit possibly partly full)
    /// and a KIR program has no origin parameter, so the lane operation
    /// cannot describe it. The refusal names the stage's own span, so a stage
    /// that gains a fitting form changes its message and no other fact.
    ///
    /// # Errors
    /// Always a device-unsupported `HostError` with refusal
    /// `private_kir_stage_unproven`, naming the entry, stage and span.
    pub(super) fn kir_partition_operation(
        &self,
        unit: &KernelUnit,
        stage: &radix_kir::StageRecord,
    ) -> HostResult<PartitionOperation> {
        use radix_kir::StageSpan;
        let (kind, span) = match &stage.span {
            StageSpan::SplitLanes { .. } => {
                ("split_lanes", "a lane split with no private window facts")
            }
            StageSpan::SplitWorkgroups { .. } => (
                "split_workgroups",
                "a workgroup-unit split, which private lane windows do not describe",
            ),
            StageSpan::SplitWorkgroupsTiled { .. } => (
                "split_workgroups_tiled",
                "a tiled workgroup split, which private lane windows do not describe",
            ),
            StageSpan::Replicate => ("replicate", "a replicated stage"),
            StageSpan::First { .. } => ("first", "a first-partition stage"),
        };
        Err(HostError::device_not_yet(format!(
            "private placement has no partition operation for KIR stage `{}`: {span}",
            stage.entry
        ))
        .with_arg("refusal", "private_kir_stage_unproven")
        .with_arg("entry", unit.entry.clone())
        .with_arg("stage", stage.entry.clone())
        .with_arg("span", kind))
    }
}

/// The linear element count of one nonempty call-site shape: the product of its extents.
///
/// The lane domain and every lane binding are linearized coordinates, so a rank-N lane grid
/// plans over its extent product exactly as a rank-one grid plans over its single extent.
/// Empty shapes and extent-product overflow return `None`.
#[allow(dead_code)]
fn linear_extent(shape: &[u64]) -> Option<u64> {
    let (first, rest) = shape.split_first()?;
    rest.iter()
        .try_fold(*first, |product, extent| product.checked_mul(*extent))
}
