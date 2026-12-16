//! Resolve placement for bound dispatcher backings.

use super::{
    BufferPlacement, ChosenLayout, Layout, PlacementPlan, SlabCandidate, SlabSpec, Verdict,
    has_unaligned_tiled_read, is_bounded_stencil, is_local_only, lane_shares_coincide,
    reader_shares_fit_slab, slab_policy_batch, slab_widest_extent_bytes,
};
use std::collections::BTreeMap;

/// One bound or fresh backing evaluated by [`PlacementPlan::layouts_for_backings`].
#[derive(Debug, Clone, Copy)]
pub struct BackingSpec<'a> {
    /// Settled placement group for the backing, or `None` when not in the plan or packed.
    pub placement: Option<&'a BufferPlacement>,
    /// Logical tensor dimensions.
    pub shape: &'a [i64],
    /// Logical backing size in bytes.
    pub backing_bytes: u64,
    /// Whether the binding addresses the entire backing from offset zero.
    pub whole_backing: bool,
    /// Physical backing identity shared by aliased bindings. Bindings carrying the same `group`
    /// are reconciled to one shared layout and counted once in the aggregate budget.
    pub group: usize,
}

fn assign_group_layout(
    results: &mut [Option<Layout>],
    members: &[(usize, &BackingSpec<'_>)],
    layout: &Layout,
) {
    for &(index, spec) in members {
        results[index] = spec.placement.is_some().then(|| layout.clone());
    }
}

impl PlacementPlan {
    /// Resolve all backings of a launch together using the two-pass budget check, reconciling
    /// aliased bindings that share a physical backing (`group`).
    ///
    /// Pass 1 reconciles each physical backing group across all its aliased members: if any member
    /// has no plan entry, requires a `Replica`, is a partial/non-axis-0 view, fails alignment or
    /// reader-share checks, or requires an incompatible `SlabSpec`, the entire group settles as a
    /// `Replica` counted once in `fixed_bytes`. Compatible fast-path slab groups settle as `Slab`
    /// into `fixed_bytes`. Pass 2 evaluates all remaining budget-gated slab groups together via
    /// [`slab_policy_batch`] so pairs of large candidates promote to `Slab` together rather than
    /// OOMing as `Replica + Slab`.
    pub fn layouts_for_backings(
        &self,
        specs: &[BackingSpec<'_>],
        reserved_bytes: u64,
    ) -> Vec<Option<Layout>> {
        let mut results: Vec<Option<Layout>> = vec![None; specs.len()];
        let mut group_order: BTreeMap<usize, usize> = BTreeMap::new();
        let mut groups: Vec<Vec<(usize, &BackingSpec<'_>)>> = Vec::new();
        for (index, spec) in specs.iter().enumerate() {
            let group_idx = if let Some(&existing) = group_order.get(&spec.group) {
                existing
            } else {
                let idx = groups.len();
                group_order.insert(spec.group, idx);
                groups.push(Vec::new());
                idx
            };
            groups[group_idx].push((index, spec));
        }

        let mut fixed_bytes = reserved_bytes;
        let mut budget_groups: Vec<(Vec<(usize, &BackingSpec<'_>)>, SlabSpec)> = Vec::new();
        let mut budget_candidates: Vec<SlabCandidate> = Vec::new();

        for members in groups {
            let group_backing_bytes = members
                .iter()
                .map(|(_, spec)| spec.backing_bytes)
                .max()
                .unwrap_or(0);

            // If any aliased member requires a Replica or lacks a placement entry, the shared
            // physical backing must stay a Replica for every member.
            if let Some(forced_by) = members.iter().find_map(|(_, spec)| match spec.placement {
                Some(placement) => match &placement.verdict {
                    Verdict::Replica { forced_by } => {
                        Some(forced_by.as_ref().map(ToString::to_string))
                    }
                    Verdict::Slab { .. } => None,
                },
                None => None,
            }) {
                assign_group_layout(&mut results, &members, &Layout::Replica { forced_by });
                fixed_bytes = fixed_bytes.saturating_add(group_backing_bytes);
                continue;
            }
            if members.iter().any(|(_, spec)| spec.placement.is_none()) {
                assign_group_layout(&mut results, &members, &Layout::replica());
                fixed_bytes = fixed_bytes.saturating_add(group_backing_bytes);
                continue;
            }

            let mut reconciled: Option<(u64, u64, SlabSpec)> = None;
            let mut all_local_only = true;
            let mut all_bounded_stencil = true;
            let mut refusal_reason: Option<String> = None;

            for &(_, spec) in &members {
                let Some(placement) = spec.placement else {
                    continue;
                };
                let Verdict::Slab {
                    align_rows,
                    halo_bytes,
                } = &placement.verdict
                else {
                    continue;
                };
                let rows = spec
                    .shape
                    .first()
                    .and_then(|rows| u64::try_from(*rows).ok())
                    .filter(|rows| {
                        *rows > 0
                            && u32::try_from(*rows).is_ok()
                            && spec.backing_bytes.is_multiple_of(*rows)
                    });
                let Some(rows) = rows.filter(|_| spec.whole_backing) else {
                    refusal_reason = Some(format!(
                        "{}: not an axis-0 cut of a whole backing",
                        placement.name
                    ));
                    break;
                };
                if has_unaligned_tiled_read(placement, rows) {
                    refusal_reason = Some("tiled read domain is not aligned".to_owned());
                    break;
                }
                if self.limits.partitions >= 2
                    && !reader_shares_fit_slab(
                        &placement.bindings,
                        rows,
                        *align_rows,
                        *halo_bytes,
                        spec.backing_bytes,
                        self.limits.partitions,
                    )
                {
                    refusal_reason = Some("reader lane share exceeds slab extent".to_owned());
                    break;
                }
                let slab_spec = SlabSpec {
                    row_bytes: spec.backing_bytes / rows,
                    align_rows: *align_rows,
                    halo_bytes: *halo_bytes,
                };
                if let Some((prev_rows, prev_bytes, prev_spec)) = reconciled {
                    if prev_rows != rows
                        || prev_bytes != spec.backing_bytes
                        || prev_spec != slab_spec
                    {
                        refusal_reason =
                            Some("aliased bindings require incompatible slab layouts".to_owned());
                        break;
                    }
                } else {
                    reconciled = Some((rows, spec.backing_bytes, slab_spec));
                }
                all_local_only &= is_local_only(placement);
                all_bounded_stencil &= is_bounded_stencil(
                    placement,
                    rows,
                    *align_rows,
                    *halo_bytes,
                    spec.backing_bytes,
                    self.limits.partitions,
                    spec.shape.len() == 1,
                );
            }

            if let Some(reason) = refusal_reason {
                assign_group_layout(
                    &mut results,
                    &members,
                    &Layout::Replica {
                        forced_by: Some(reason),
                    },
                );
                fixed_bytes = fixed_bytes.saturating_add(group_backing_bytes);
                continue;
            }

            let Some((rows, backing_bytes, slab_spec)) = reconciled else {
                assign_group_layout(&mut results, &members, &Layout::replica());
                fixed_bytes = fixed_bytes.saturating_add(group_backing_bytes);
                continue;
            };

            if (all_bounded_stencil || (slab_spec.halo_bytes == 0 && all_local_only))
                && self.limits.partitions >= 2
                && rows >= self.limits.partitions
                && rows > 0
                && backing_bytes.is_multiple_of(rows)
            {
                let slab_bytes =
                    slab_widest_extent_bytes(slab_spec, backing_bytes, self.limits.partitions);
                if slab_bytes < backing_bytes
                    && self.limits.min_budget.is_some_and(|budget| {
                        budget > 0 && slab_bytes.saturating_add(fixed_bytes) <= budget
                    })
                    && lane_shares_coincide(rows, slab_spec.align_rows, self.limits.partitions)
                {
                    assign_group_layout(&mut results, &members, &Layout::Slab(slab_spec));
                    fixed_bytes = fixed_bytes.saturating_add(slab_bytes);
                    continue;
                }
            }

            budget_groups.push((members, slab_spec));
            budget_candidates.push(SlabCandidate {
                align_rows: slab_spec.align_rows,
                lanes: rows,
                backing_bytes,
                halo_bytes: slab_spec.halo_bytes,
            });
        }

        if !budget_candidates.is_empty() {
            let chosen = slab_policy_batch(&budget_candidates, self.limits, fixed_bytes);
            for ((members, slab_spec), choice) in budget_groups.into_iter().zip(chosen) {
                let layout = match choice {
                    ChosenLayout::Replica { reason } => Layout::Replica {
                        forced_by: Some(reason),
                    },
                    ChosenLayout::Slab => Layout::Slab(slab_spec),
                };
                assign_group_layout(&mut results, &members, &layout);
            }
        }

        results
    }

    /// Resolve the dispatcher's backing shape and settled placement to a runtime layout.
    pub fn layout_for_backing(
        &self,
        placement: &BufferPlacement,
        shape: &[i64],
        backing_bytes: u64,
        whole_backing: bool,
        reserved_bytes: u64,
    ) -> Layout {
        self.layouts_for_backings(
            &[BackingSpec {
                placement: Some(placement),
                shape,
                backing_bytes,
                whole_backing,
                group: 0,
            }],
            reserved_bytes,
        )
        .into_iter()
        .next()
        .flatten()
        .unwrap_or_else(Layout::replica)
    }
}
