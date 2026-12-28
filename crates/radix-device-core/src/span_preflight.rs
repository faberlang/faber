//! Read-only preflight planning for split slabs and private lane windows.
//! Planning refusals are resolved before the driver encodes a launch.
use super::*;

/// Extract the backend allocation ID without exposing a driver to planning.
pub(super) trait AllocationId {
    fn allocation_id(&self) -> u64;
}

impl AllocationId for DeviceHandle {
    fn allocation_id(&self) -> u64 {
        self.id
    }
}

/// Immutable facts needed for preflight, with no driver or clock access.
pub(super) struct Preflight<'a, H> {
    pub(super) children: usize,
    pub(super) memory: SpanMemory,
    pub(super) class: DeviceClass,
    pub(super) planner_job: crate::cluster_plan::JobId,
    pub(super) buffers: &'a BTreeMap<u64, Logical<H>>,
}

impl SpanningRuntime {
    fn preflight_context(&self) -> Preflight<'_, DeviceHandle> {
        Preflight {
            children: self.children.len(),
            memory: self.memory,
            class: self.class,
            planner_job: self.planner_job,
            buffers: &self.machine.buffers.entries,
        }
    }

    pub(super) fn preflight_split_slabs(
        &self,
        args: &[Arg<'_>],
        lane_range_arg: InlineWord,
        own_writes: &[UnitWrite],
        slab_bindings: &[SlabBinding],
        shares: &[(u64, u64)],
    ) -> HostResult<SplitSlabPlan> {
        self.preflight_context().split_slabs_with_windows(
            args,
            lane_range_arg,
            own_writes,
            slab_bindings,
            shares,
            &self.slab_windows,
        )
    }

    pub(super) fn preflight_private_lanes(
        &self,
        launch: PrivateLaneLaunch<'_, '_>,
    ) -> HostResult<PrivateLanePlan> {
        self.preflight_context().private_lanes(launch)
    }
}

impl<H: AllocationId> Preflight<'_, H> {
    fn logical(&self, buffer: u64) -> HostResult<&Logical<H>> {
        self.buffers
            .get(&buffer)
            .ok_or_else(|| HostError::device_invalid_handle("unknown or released spanned buffer"))
    }

    #[cfg(test)]
    pub(super) fn split_slabs(
        &self,
        args: &[Arg<'_>],
        lane_range_arg: InlineWord,
        own_writes: &[UnitWrite],
        slab_bindings: &[SlabBinding],
        shares: &[(u64, u64)],
    ) -> HostResult<SplitSlabPlan> {
        let empty = BTreeMap::new();
        self.split_slabs_with_windows(
            args,
            lane_range_arg,
            own_writes,
            slab_bindings,
            shares,
            &empty,
        )
    }

    pub(super) fn split_slabs_with_windows(
        &self,
        args: &[Arg<'_>],
        lane_range_arg: InlineWord,
        own_writes: &[UnitWrite],
        slab_bindings: &[SlabBinding],
        shares: &[(u64, u64)],
        slab_windows: &BTreeMap<u64, (u64, u64)>,
    ) -> HostResult<SplitSlabPlan> {
        let children = self.children;
        let mut plan = SplitSlabPlan {
            admitted_args: BTreeSet::new(),
            admitted_buffers: BTreeSet::new(),
            per_child_origins: vec![BTreeMap::new(); children],
            per_child_local_buffers: vec![BTreeMap::new(); children],
            halo_transfers: Vec::new(),
            explicit_gathers: Vec::new(),
        };
        let written_args: BTreeSet<usize> = own_writes.iter().map(|w| w.argument).collect();
        let mut seen_args = BTreeSet::new();
        let mut seen_origins = BTreeSet::new();
        for binding in slab_bindings {
            if !seen_args.insert(binding.argument) {
                return Err(HostError::invalid_args(format!(
                    "duplicate slab binding for argument {}",
                    binding.argument
                ))
                .with_arg("refusal", "slab_origin_arg_malformed"));
            }
            let origin = binding.origin_argument;
            if inline_word_bytes(args, lane_range_arg).is_none()
                || inline_bytes(args, origin, 16).is_none()
                || inline_words_overlap(origin, 16, lane_range_arg, 8)
                || !seen_origins.insert(origin)
                || seen_origins
                    .iter()
                    .any(|other| *other != origin && inline_words_overlap(*other, 16, origin, 16))
            {
                return Err(HostError::invalid_args(format!(
                    "slab origin word at argument {} offset {} is malformed or overlaps another inline word",
                    origin.argument, origin.offset_bytes
                ))
                .with_arg("refusal", "slab_origin_arg_malformed"));
            }
            if binding.element_bytes == 0 {
                return Err(
                    HostError::invalid_args("slab binding element_bytes must be positive")
                        .with_arg("refusal", "slab_origin_arg_malformed"),
                );
            }
            let (buffer, offset_bytes, span_bytes) =
                SpanningRuntime::buffer_arg(args, binding.argument)?;
            let logical = self.logical(buffer)?;
            if !matches!(logical.layout, Layout::Slab(_)) {
                // Replica buffer bound to a slab-capable kernel: keep [0, 0] origin.
                continue;
            }
            if offset_bytes != 0 || span_bytes != logical.len_bytes {
                return Err(HostError::device_not_yet(format!(
                    "argument {} binds a partial view of slab buffer {buffer}",
                    binding.argument
                ))
                .with_arg("refusal", "slab_partial_view_in_launch")
                .with_arg("buffer", buffer.to_string())
                .with_arg("argument", binding.argument.to_string()));
            }
            let is_written = written_args.contains(&binding.argument);
            if !is_written && binding.read_window.is_none() {
                return Err(HostError::device_not_yet(format!(
                    "argument {} reads slab buffer {buffer} without a proven read window",
                    binding.argument
                ))
                .with_arg("refusal", "slab_read_unproven")
                .with_arg("buffer", buffer.to_string())
                .with_arg("argument", binding.argument.to_string()));
            }
            plan.admitted_args.insert(binding.argument);
            plan.admitted_buffers.insert(buffer);
            let window = slab_windows
                .get(&buffer)
                .copied()
                .unwrap_or((0, logical.len_bytes));
            self.plan_split_slab_binding(binding, buffer, logical, window, shares, &mut plan)?;
        }
        // Buffers without slab-origin metadata are globally addressed by the
        // lowered kernel. A read-only slab therefore needs a whole temporary
        // on every partition, gathered from its owners before the split launch.
        // Writes are excluded: they need an origin-bearing binding, and must
        // never be mistaken for a read that can be copied into a temporary.
        for (argument, arg) in args.iter().enumerate() {
            if seen_args.contains(&argument) || written_args.contains(&argument) {
                continue;
            }
            let Arg::Buffer {
                id: buffer,
                offset_bytes,
                span_bytes,
            } = arg
            else {
                continue;
            };
            let logical = self.logical(*buffer)?;
            if !matches!(logical.layout, Layout::Slab(_)) {
                continue;
            }
            if *offset_bytes != 0 || *span_bytes != logical.len_bytes {
                return Err(HostError::device_not_yet(format!(
                    "argument {argument} binds a partial view of slab buffer {buffer}"
                ))
                .with_arg("refusal", "slab_partial_view_in_launch")
                .with_arg("buffer", buffer.to_string())
                .with_arg("argument", argument.to_string()));
            }
            for (owner, &(lo, hi)) in logical.owned.iter().enumerate() {
                if lo < hi && !logical.residency.valid[owner].covers(lo, hi) {
                    return Err(HostError::internal(format!(
                        "slab buffer {buffer} owner partition {owner} does not hold current bytes for [{lo}, {hi})"
                    ))
                    .with_arg("refusal", "slab_stale_source")
                    .with_arg("buffer", buffer.to_string()));
                }
            }
            plan.admitted_args.insert(argument);
            plan.admitted_buffers.insert(*buffer);
            for (child, &(first, end)) in shares.iter().enumerate() {
                if first != end {
                    plan.explicit_gathers
                        .push((child, argument, *buffer, logical.len_bytes));
                }
            }
        }
        Ok(plan)
    }

    fn plan_split_slab_binding(
        &self,
        binding: &SlabBinding,
        buffer: u64,
        logical: &Logical<H>,
        window: (u64, u64),
        shares: &[(u64, u64)],
        plan: &mut SplitSlabPlan,
    ) -> HostResult<()> {
        let sorted_owned = logical
            .owned
            .windows(2)
            .all(|pair| pair[0].0 <= pair[1].0 && pair[0].1 <= pair[1].1);
        for (child, &(first, end)) in shares.iter().enumerate() {
            if first == end {
                continue;
            }
            self.plan_split_slab_child(
                binding,
                buffer,
                logical,
                window,
                child,
                (first, end),
                sorted_owned,
                plan,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_split_slab_child(
        &self,
        binding: &SlabBinding,
        buffer: u64,
        logical: &Logical<H>,
        window: (u64, u64),
        child: usize,
        share: (u64, u64),
        sorted_owned: bool,
        plan: &mut SplitSlabPlan,
    ) -> HostResult<()> {
        let (ext_lo, ext_hi) = logical.residency.extent[child];
        if Self::plan_split_slab_read(
            binding,
            buffer,
            logical,
            window,
            child,
            share,
            sorted_owned,
            plan,
        )? {
            return Ok(());
        }
        let Some(handle) = &logical.handles.as_slice()[child] else {
            return Err(HostError::device_not_yet(format!(
                "partition {child} has no allocation for slab buffer {buffer}"
            ))
            .with_arg("refusal", "slab_empty_partition_share")
            .with_arg("buffer", buffer.to_string())
            .with_arg("partition", child.to_string()));
        };
        let global_ext_lo = window.0.checked_add(ext_lo).ok_or_else(|| {
            HostError::invalid_args("slab extent origin overflows")
                .with_arg("refusal", "slab_origin_overflow")
        })?;
        if global_ext_lo % binding.element_bytes != 0 {
            return Err(HostError::device_not_yet(format!(
                "partition {child} slab extent origin {global_ext_lo} is not aligned to \
                 {} bytes",
                binding.element_bytes
            ))
            .with_arg("refusal", "slab_origin_unaligned")
            .with_arg("buffer", buffer.to_string()));
        }
        let origin = global_ext_lo / binding.element_bytes;
        let words = slab_origin_bytes(origin, binding.local_stride);
        plan.per_child_origins[child].insert(binding.origin_argument, words);
        plan.per_child_local_buffers[child]
            .insert(binding.argument, (handle.allocation_id(), ext_hi - ext_lo));
        Ok(())
    }

    /// Returns true when this child needs a whole-buffer temporary.
    #[allow(clippy::too_many_arguments)]
    fn plan_split_slab_read(
        binding: &SlabBinding,
        buffer: u64,
        logical: &Logical<H>,
        window: (u64, u64),
        child: usize,
        share: (u64, u64),
        sorted_owned: bool,
        plan: &mut SplitSlabPlan,
    ) -> HostResult<bool> {
        let Some(read_window) = binding.read_window else {
            return Ok(false);
        };
        let (global_origin, global_len_bytes) = window;
        let (first, end) = share;
        let (ext_lo, ext_hi) = logical.residency.extent[child];
        let (req_lo, req_hi) = match read_window {
            SlabReadWindow::LocalHalo {
                bytes_per_unit,
                before_bytes,
                after_bytes,
                align_units,
            } => {
                if align_units == 0 || first % align_units != 0 || end % align_units != 0 {
                    return Err(HostError::device_not_yet(format!(
                        "partition {child} lane share [{first}, {end}) is not aligned to {align_units}"
                    )).with_arg("refusal", "slab_read_unaligned_share")
                      .with_arg("buffer", buffer.to_string())
                      .with_arg("partition", child.to_string()));
                }
                let overflow = || {
                    HostError::invalid_args("slab read window overflows byte offsets")
                        .with_arg("refusal", "slab_read_window_overflow")
                };
                let req_lo_global = first
                    .checked_mul(bytes_per_unit)
                    .ok_or_else(overflow)?
                    .saturating_sub(before_bytes);
                let req_hi_global = end
                    .checked_mul(bytes_per_unit)
                    .and_then(|end| end.checked_add(after_bytes))
                    .ok_or_else(overflow)?
                    .min(global_len_bytes);
                let Some(req_lo) = req_lo_global.checked_sub(global_origin) else {
                    return Err(HostError::device_not_yet(format!(
                        "partition {child} read [{req_lo_global}, {req_hi_global}) of slab buffer \
                         {buffer} precedes its sub-cluster window origin {global_origin}"
                    ))
                    .with_arg("refusal", "slab_read_outside_extent")
                    .with_arg("buffer", buffer.to_string())
                    .with_arg("partition", child.to_string()));
                };
                let Some(req_hi) = req_hi_global.checked_sub(global_origin) else {
                    return Err(HostError::device_not_yet(format!(
                        "partition {child} read [{req_lo_global}, {req_hi_global}) of slab buffer \
                         {buffer} precedes its sub-cluster window origin {global_origin}"
                    ))
                    .with_arg("refusal", "slab_read_outside_extent")
                    .with_arg("buffer", buffer.to_string())
                    .with_arg("partition", child.to_string()));
                };
                if req_lo < ext_lo || req_hi > ext_hi {
                    return Err(HostError::device_not_yet(format!(
                        "partition {child} read [{req_lo}, {req_hi}) of slab buffer \
                         {buffer} exceeds its local extent [{ext_lo}, {ext_hi})"
                    ))
                    .with_arg("refusal", "slab_read_outside_extent")
                    .with_arg("buffer", buffer.to_string())
                    .with_arg("partition", child.to_string()));
                }
                (req_lo, req_hi)
            }
            SlabReadWindow::ExplicitGather {
                offset_bytes: req_lo_global,
                len_bytes,
            } => {
                let req_hi_global = req_lo_global
                    .checked_add(len_bytes)
                    .ok_or_else(|| HostError::invalid_args("slab gather range overflows"))?;
                if req_hi_global > global_len_bytes {
                    return Err(HostError::invalid_args(
                        "slab gather range exceeds buffer length",
                    ));
                }
                let local_range = req_lo_global
                    .checked_sub(global_origin)
                    .zip(req_hi_global.checked_sub(global_origin));
                let covered_locally = local_range.is_some_and(|(lo, hi)| {
                    lo >= ext_lo && hi <= ext_hi && hi <= logical.len_bytes
                });
                if !covered_locally {
                    if global_origin != 0 || global_len_bytes != logical.len_bytes {
                        return Err(HostError::device_not_yet(format!(
                            "partition {child} explicit gather [{req_lo_global}, {req_hi_global}) \
                             exceeds sub-cluster slab window"
                        ))
                        .with_arg("refusal", "slab_read_outside_extent")
                        .with_arg("buffer", buffer.to_string())
                        .with_arg("partition", child.to_string()));
                    }
                    for (owner, &(o_lo, o_hi)) in logical.owned.iter().enumerate() {
                        if o_lo < o_hi && !logical.residency.valid[owner].covers(o_lo, o_hi) {
                            return Err(HostError::internal(format!(
                                "slab buffer {buffer} owner partition {owner} does not \
                                 hold current bytes for [{o_lo}, {o_hi})"
                            ))
                            .with_arg("refusal", "slab_stale_source")
                            .with_arg("buffer", buffer.to_string()));
                        }
                    }
                    plan.explicit_gathers.push((
                        child,
                        binding.argument,
                        buffer,
                        logical.len_bytes,
                    ));
                    plan.per_child_origins[child].insert(binding.origin_argument, [0u8; 16]);
                    return Ok(true);
                }
                local_range.unwrap_or((0, 0))
            }
        };
        if req_lo < req_hi && !logical.residency.valid[child].covers(req_lo, req_hi) {
            Self::plan_slab_missing_transfers(
                buffer,
                logical,
                child,
                req_lo,
                req_hi,
                sorted_owned,
                &mut plan.halo_transfers,
            )?;
        }
        Ok(false)
    }

    fn plan_slab_missing_transfers(
        buffer: u64,
        logical: &Logical<H>,
        dest_child: usize,
        req_lo: u64,
        req_hi: u64,
        sorted_owned: bool,
        out: &mut Vec<WindowTransfer>,
    ) -> HostResult<()> {
        let mut missing = RangeSet::of(req_lo, req_hi);
        for &(v_lo, v_hi) in logical.residency.valid[dest_child].ranges() {
            missing.remove(v_lo, v_hi);
        }
        let dest_ext_lo = logical.residency.extent[dest_child].0;
        for &(m_lo, m_hi) in missing.ranges() {
            let mut covered = m_lo;
            let start_owner = if sorted_owned {
                logical.owned.partition_point(|&(_, o_hi)| o_hi <= m_lo)
            } else {
                0
            };
            for (owner, &(o_lo, o_hi)) in logical.owned.iter().enumerate().skip(start_owner) {
                if sorted_owned && o_lo >= m_hi {
                    break;
                }
                if o_lo >= o_hi || owner == dest_child {
                    continue;
                }
                let lo = m_lo.max(o_lo);
                let hi = m_hi.min(o_hi);
                if lo >= hi {
                    continue;
                }
                if !logical.residency.valid[owner].covers(lo, hi) {
                    return Err(HostError::internal(format!(
                        "slab buffer {buffer} owner partition {owner} does not hold current \
                         bytes for [{lo}, {hi})"
                    ))
                    .with_arg("refusal", "slab_stale_source")
                    .with_arg("buffer", buffer.to_string()));
                }
                let src_ext_lo = logical.residency.extent[owner].0;
                out.push(WindowTransfer {
                    buffer,
                    from: owner,
                    to: dest_child,
                    source_offset: lo - src_ext_lo,
                    destination_offset: lo - dest_ext_lo,
                    global_offset: lo,
                    len: hi - lo,
                });
                covered = covered.max(hi);
            }
            if covered < m_hi {
                return Err(HostError::internal(format!(
                    "slab buffer {buffer} has no current owner for [{covered}, {m_hi})"
                ))
                .with_arg("refusal", "slab_stale_source")
                .with_arg("buffer", buffer.to_string()));
            }
        }
        Ok(())
    }

    pub(super) fn private_lanes(
        &self,
        launch: PrivateLaneLaunch<'_, '_>,
    ) -> HostResult<PrivateLanePlan> {
        let PrivateLaneLaunch {
            args,
            geometry,
            lane_range_arg,
            lanes,
            bindings,
            fault_binding,
            own_writes: _,
            min_nonzero_u32,
        } = launch;
        let refuse = |message: &str, reason: &str| {
            HostError::device_unsupported(message).with_arg("refusal", reason)
        };
        if self.memory != SpanMemory::Private || self.children < 2 {
            return Err(refuse(
                "private lane windows require multiple private child stores",
                "private_window_requires_private_stores",
            ));
        }
        if bindings.is_empty() {
            return Err(refuse(
                "private lane launch has no compiler-proven buffer facts",
                "private_partition_facts_empty",
            ));
        }
        if geometry.grid[1..] != [1, 1] || geometry.block[1..] != [1, 1] {
            return Err(HostError::invalid_args(
                "a private lane launch needs a linear workgroup range",
            )
            .with_arg("refusal", "workgroup_range_not_linear"));
        }
        if inline_word_bytes(args, lane_range_arg).is_none() {
            return Err(HostError::invalid_args(
                "private launch range is not an aligned 8-byte inline word",
            )
            .with_arg("refusal", "private_lane_range_abi_invalid"));
        }
        lane_range_bytes(0, lanes)?;
        let available = u64::from(geometry.grid[0])
            .checked_mul(u64::from(geometry.block[0]))
            .ok_or_else(|| HostError::invalid_args("private lane geometry overflows"))?;
        if available < lanes {
            return Err(HostError::invalid_args(
                "private lane geometry does not cover the compiler-proven domain",
            )
            .with_arg("refusal", "private_lane_geometry_short"));
        }

        let count = self.children;
        let shares = lane_shares(
            lanes,
            u64::try_from(count)
                .map_err(|_| HostError::invalid_args("private partition count overflows"))?,
        );
        let placement = private::local_placement(self.planner_job, count)?;
        let PrivateBindingFacts {
            typed_args,
            buffers,
            writes,
        } = self.private_binding_facts(launch)?;

        match (fault_binding, min_nonzero_u32) {
            (Some(binding), [fault]) if binding == *fault => {}
            (None, []) => {}
            _ => {
                return Err(refuse(
                    "private lane fault binding disagrees with the split fault reduction",
                    "private_fault_binding_mismatch",
                ));
            }
        }

        let mut fault_ranges = Vec::new();
        if let Some(position) = fault_binding {
            let (buffer, offset, span) = SpanningRuntime::buffer_arg(args, position)?;
            let logical = self.logical(buffer)?;
            let end = offset.checked_add(span);
            if span == 0
                || !span.is_multiple_of(4)
                || !offset.is_multiple_of(BUFFER_BINDING_ALIGNMENT_BYTES)
                || end.is_none_or(|end| end > logical.len_bytes)
                || matches!(logical.layout, Layout::Slab(_))
            {
                return Err(refuse(
                    "private fault records must be aligned replicated u32 buffer ranges",
                    "private_fault_buffer_layout_invalid",
                ));
            }
            fault_ranges.push((buffer, offset, span));
        }

        let transfers = self.private_lane_transfers(&buffers, &placement, &shares, lanes)?;

        let (windows, replica_reads) =
            self.private_lane_windows(args, fault_binding, &typed_args, &shares)?;
        let origin_words = self.private_lane_origins(args, bindings, count)?;

        Ok(PrivateLanePlan {
            shares,
            windows,
            origin_words,
            transfers,
            replica_reads,
            writes,
            fault_ranges,
        })
    }

    fn private_binding_facts(
        &self,
        launch: PrivateLaneLaunch<'_, '_>,
    ) -> HostResult<PrivateBindingFacts> {
        let PrivateLaneLaunch {
            args,
            geometry: _,
            lane_range_arg,
            lanes,
            bindings,
            fault_binding: _,
            own_writes,
            min_nonzero_u32: _,
        } = launch;
        let refuse = |message: &str, reason: &str| {
            HostError::device_unsupported(message).with_arg("refusal", reason)
        };
        let not_yet = |message: &str, reason: &str| {
            HostError::device_not_yet(message).with_arg("refusal", reason)
        };
        let mut typed_args = BTreeMap::new();
        let mut buffers: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        let mut writes = Vec::new();
        let mut expected_writes = Vec::new();

        for binding in bindings {
            if binding.element_bytes == 0 {
                return Err(HostError::invalid_args(
                    "private binding element width must be positive",
                ));
            }
            if binding.elements != lanes {
                return Err(refuse(
                    "private lane resource extent differs from its lane domain",
                    "private_binding_extent_mismatch",
                )
                .with_arg("argument", binding.argument.to_string()));
            }
            let (buffer, offset, span) = SpanningRuntime::buffer_arg(args, binding.argument)?;
            let logical = self.logical(buffer)?;
            let expected_bytes = binding
                .elements
                .checked_mul(binding.element_bytes)
                .ok_or_else(|| HostError::invalid_args("private resource extent overflows"))?;
            if offset != 0 || span != logical.len_bytes || expected_bytes != logical.len_bytes {
                return Err(not_yet(
                    "private lane resources must bind their complete dense logical tensor",
                    "private_binding_not_full_dense_tensor",
                )
                .with_arg("argument", binding.argument.to_string()));
            }
            if let Layout::Slab(spec) = &logical.layout
                && (spec.row_bytes != binding.element_bytes || spec.align_rows != 1)
            {
                return Err(not_yet(
                    "private lane windows require an element-aligned one-dimensional slab",
                    "private_slab_layout_not_lane_aligned",
                )
                .with_arg("argument", binding.argument.to_string()));
            }
            if binding.written && !matches!(logical.layout, Layout::Slab(_)) {
                return Err(not_yet(
                    "a private lane write needs owner-partitioned slab storage",
                    "private_lane_write_requires_owned_slab",
                )
                .with_arg("argument", binding.argument.to_string()));
            }
            let radius = private::read_radius(binding)?;
            if let Some((previous_width, previous_radius)) = buffers.get_mut(&buffer) {
                if *previous_width != binding.element_bytes {
                    return Err(refuse(
                        "one private logical buffer has conflicting element widths",
                        "private_binding_element_width_conflict",
                    )
                    .with_arg("buffer", buffer.to_string()));
                }
                *previous_radius = (*previous_radius).max(radius);
            } else {
                buffers.insert(buffer, (binding.element_bytes, radius));
            }
            if typed_args
                .insert(
                    binding.argument,
                    (buffer, binding.element_bytes, binding.written),
                )
                .is_some()
            {
                return Err(refuse(
                    "private lane facts name one argument more than once",
                    "private_binding_argument_duplicate",
                )
                .with_arg("argument", binding.argument.to_string()));
            }
            if binding.written {
                writes.push((binding.argument, buffer, binding.element_bytes));
                expected_writes.push((
                    binding.argument,
                    0_u64,
                    binding.element_bytes,
                    UnitExtent::Whole,
                ));
            }
            if let Some(origin_argument) = binding.origin_argument {
                let origin_bytes = inline_bytes(args, origin_argument, 16);
                if origin_bytes.is_none_or(|bytes| bytes.iter().any(|byte| *byte != 0))
                    || inline_words_overlap(origin_argument, 16, lane_range_arg, 8)
                {
                    return Err(refuse(
                        "private slab origin is not a zeroed two-word inline argument",
                        "private_slab_origin_abi_invalid",
                    )
                    .with_arg("argument", binding.argument.to_string())
                    .with_arg("origin_argument", origin_argument.argument.to_string()));
                }
            } else if matches!(logical.layout, Layout::Slab(_)) && self.class != DeviceClass::Cpu {
                return Err(refuse(
                    "private GPU slab binding has no reflected origin argument",
                    "private_slab_origin_unproven",
                )
                .with_arg("argument", binding.argument.to_string()));
            }
        }

        let mut actual_writes = own_writes
            .iter()
            .map(|write| {
                (
                    write.argument,
                    write.base_bytes,
                    write.bytes_per_unit,
                    write.extent,
                )
            })
            .collect::<Vec<_>>();
        expected_writes.sort_unstable();
        actual_writes.sort_unstable();
        if actual_writes != expected_writes {
            return Err(refuse(
                "private lane split writes disagree with the compiler-proven dense writes",
                "private_lane_write_map_mismatch",
            ));
        }
        Ok(PrivateBindingFacts {
            typed_args,
            buffers,
            writes,
        })
    }

    fn private_lane_transfers(
        &self,
        buffers: &BTreeMap<u64, (u64, u64)>,
        placement: &crate::cluster_plan::ClusterPlacement,
        shares: &[(u64, u64)],
        lanes: u64,
    ) -> HostResult<Vec<WindowTransfer>> {
        let refuse = |message: &str, reason: &str| {
            HostError::device_unsupported(message).with_arg("refusal", reason)
        };
        let mut transfers = Vec::new();
        for (&buffer, &(element_bytes, radius)) in buffers {
            let logical = self.logical(buffer)?;
            let state =
                private::buffer_state(self.planner_job, buffer, logical, element_bytes, placement)?;
            let copies = private::plan_halos(&state, element_bytes, radius)?;
            if radius == 0 {
                continue;
            }
            for (partition, &(first, end)) in shares.iter().enumerate() {
                if first == end {
                    continue;
                }
                let required_start = first.saturating_sub(radius) * element_bytes;
                let required_end = end.saturating_add(radius).min(lanes) * element_bytes;
                let extent = logical.residency.extent[partition];
                if extent.0 > required_start || extent.1 < required_end {
                    return Err(refuse(
                        "private allocation does not cover the proven lane read footprint",
                        "private_halo_extent_too_small",
                    )
                    .with_arg("buffer", buffer.to_string())
                    .with_arg("partition", partition.to_string()));
                }
            }
            for copy in copies {
                let (source_offset, destination_offset) = private::local_copy_offsets(
                    copy,
                    logical.residency.extent[copy.from],
                    logical.residency.extent[copy.to],
                )?;
                transfers.push(WindowTransfer {
                    from: copy.from,
                    to: copy.to,
                    buffer,
                    global_offset: copy.global_offset,
                    source_offset,
                    destination_offset,
                    len: copy.len,
                });
            }
        }

        Ok(transfers)
    }

    fn private_lane_windows(
        &self,
        args: &[Arg<'_>],
        fault_binding: Option<usize>,
        typed_args: &BTreeMap<usize, (u64, u64, bool)>,
        shares: &[(u64, u64)],
    ) -> HostResult<(Vec<LaunchWindow>, Vec<u64>)> {
        let count = shares.len();
        let refuse = |message: &str, reason: &str| {
            HostError::device_unsupported(message).with_arg("refusal", reason)
        };
        let not_yet = |message: &str, reason: &str| {
            HostError::device_not_yet(message).with_arg("refusal", reason)
        };
        let mut windows = Vec::with_capacity(count);
        let mut replica_reads = BTreeSet::new();
        for (child, &(lane_start, lane_end)) in shares.iter().enumerate() {
            let mut descriptors = Vec::new();
            for (argument, arg) in args.iter().enumerate() {
                if fault_binding == Some(argument) {
                    continue;
                }
                let Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } = arg
                else {
                    continue;
                };
                let logical = self.logical(*id)?;
                if matches!(logical.layout, Layout::Slab(_)) && !typed_args.contains_key(&argument)
                {
                    return Err(refuse(
                        "a private slab launch argument has no typed binding fact",
                        "private_slab_binding_unproven",
                    )
                    .with_arg("argument", argument.to_string()));
                }
                if !typed_args.contains_key(&argument) {
                    if *offset_bytes != 0 || *span_bytes != logical.len_bytes {
                        return Err(not_yet(
                            "an untyped private replica must bind its complete logical buffer",
                            "private_binding_not_full_dense_tensor",
                        )
                        .with_arg("argument", argument.to_string()));
                    }
                    if matches!(logical.layout, Layout::Replica { .. }) {
                        replica_reads.insert(*id);
                    }
                }
                let origin_bytes = logical.residency.extent[child].0;
                descriptors.push(BufferWindow {
                    binding: u32::try_from(argument)
                        .map_err(|_| HostError::invalid_args("buffer argument index overflows"))?,
                    logical_bytes: logical.len_bytes,
                    origin_bytes,
                });
            }
            windows.push(LaunchWindow {
                buffers: descriptors,
                lane_start,
                lane_end,
            });
        }

        Ok((windows, replica_reads.into_iter().collect()))
    }

    fn private_lane_origins(
        &self,
        args: &[Arg<'_>],
        bindings: &[PartitionBinding],
        count: usize,
    ) -> HostResult<Vec<BTreeMap<InlineWord, [u8; 16]>>> {
        let refuse = |message: &str, reason: &str| {
            HostError::device_unsupported(message).with_arg("refusal", reason)
        };
        let mut origin_words = vec![BTreeMap::new(); count];

        for binding in bindings {
            let Some(origin_argument) = binding.origin_argument else {
                continue;
            };
            let (buffer, _, _) = SpanningRuntime::buffer_arg(args, binding.argument)?;
            let logical = self.logical(buffer)?;
            for (child, origin_word) in origin_words.iter_mut().enumerate() {
                let origin_bytes = logical.residency.extent[child].0;
                if !origin_bytes.is_multiple_of(binding.element_bytes) {
                    return Err(refuse(
                        "private slab origin is not aligned to its element width",
                        "private_slab_origin_unaligned",
                    ));
                }
                let words = slab_origin_bytes(origin_bytes / binding.element_bytes, 0);
                if origin_word.keys().any(|&other| {
                    other != origin_argument && inline_words_overlap(other, 16, origin_argument, 16)
                }) {
                    return Err(refuse(
                        "private slab origins overlap in the constants block",
                        "private_slab_origin_conflict",
                    ));
                }
                if let Some(previous) = origin_word.insert(origin_argument, words)
                    && previous != words
                {
                    return Err(refuse(
                        "one private origin argument describes conflicting buffer windows",
                        "private_slab_origin_conflict",
                    )
                    .with_arg("origin_argument", origin_argument.argument.to_string()));
                }
            }
        }

        Ok(origin_words)
    }
}

#[cfg(test)]
#[path = "span_origin_test.rs"]
mod origin_test;
