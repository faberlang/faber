//! Recursive N-dimensional mesh helpers on [`SpanningRuntime`].
//!
//! Keeps hierarchical `from_nested_mesh`, outer-axis unit splitting, and recursive
//! `alloc_slab_window_inner` window translation modular and separate from flat span logic.

use super::{
    ClusterFabric, DeviceHandle, DeviceHandleKind, DeviceMesh, DeviceRuntime, HostError,
    HostResult, Layout, Logical, SlabSpec, SpanMemory, SpanningRuntime, lane_shares, lifecycle,
    residency, slab_share,
};

impl SpanningRuntime {
    /// Construct a recursive nested spanning runtime over `children` covering the
    /// outermost axis of `mesh` (`mesh.rank() >= 2`).
    ///
    /// Each child must itself span `mesh.strides()[0]` leaf partitions (either a nested
    /// `SpanningRuntime` or a remote sub-cluster adapter). This tier splits
    /// lanes, workgroups, and slab windows using [`DeviceMesh::outer_lane_shares`] so
    /// every leaf receives the exact same owned range, global origin, and fault-reduction
    /// semantics as a flat `P`-partition span.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `mesh.rank() < 2`, `children.len()` does
    /// not match `mesh.axes()[0].size()`, any child does not report
    /// [`DeviceRuntime::spans_partitions`], or children mix device classes.
    pub fn from_nested_mesh(
        mesh: DeviceMesh,
        children: Vec<Box<dyn DeviceRuntime>>,
        fabric: Option<Box<dyn ClusterFabric>>,
    ) -> HostResult<Self> {
        let Some((outer, _)) = mesh.split_outer() else {
            return Err(HostError::invalid_args(
                "nested mesh spanning runtime requires a mesh of rank >= 2",
            ));
        };
        let expected = usize::try_from(outer.size())
            .map_err(|_| HostError::invalid_args("nested mesh outer axis overflows usize"))?;
        if children.len() != expected {
            return Err(HostError::invalid_args(format!(
                "nested mesh outer axis `{}` expects {expected} sub-cluster children, got {}",
                outer.name(),
                children.len()
            )));
        }
        if children.iter().any(|child| !child.spans_partitions()) {
            return Err(HostError::invalid_args(
                "all children of a nested mesh spanning runtime must span partitions",
            ));
        }
        let leaf_stride = mesh.strides()[0];
        let mut runtime = Self::from_children(children, fabric)?;
        runtime.mesh = Some(mesh);
        runtime.leaf_stride = leaf_stride;
        Ok(runtime)
    }

    /// The fixed-shape [`DeviceMesh`] attached to this spanning runtime, if constructed
    /// via [`Self::from_mesh`] or [`Self::from_nested_mesh`].
    #[must_use]
    pub const fn mesh(&self) -> Option<&DeviceMesh> {
        self.mesh.as_ref()
    }

    /// Whether this spanning runtime delegates to nested sub-cluster children (`leaf_stride > 1`).
    #[must_use]
    pub const fn is_nested(&self) -> bool {
        self.leaf_stride > 1
    }

    /// Split `unit_count` units starting at `base_unit` across direct children so that
    /// nested tiers produce the exact same leaf ranges as flat `lane_shares`.
    pub(super) fn split_units(&self, unit_count: u64, base_unit: u64) -> Vec<(u64, u64)> {
        let raw = if self.leaf_stride > 1
            && let Some(mesh) = &self.mesh
        {
            mesh.outer_lane_shares(unit_count)
        } else {
            lane_shares(unit_count, self.children.len() as u64)
        };
        if base_unit == 0 {
            raw
        } else {
            raw.into_iter()
                .map(|(lo, hi)| (base_unit.saturating_add(lo), base_unit.saturating_add(hi)))
                .collect()
        }
    }

    /// Global `(origin_bytes, global_len_bytes)` for logical buffer `buffer`.
    pub(super) fn slab_window(&self, buffer: u64, logical: &Logical) -> (u64, u64) {
        self.slab_windows
            .get(&buffer)
            .copied()
            .unwrap_or((0, logical.len_bytes))
    }

    pub(super) fn alloc_slab_window_inner(
        &mut self,
        global_len_bytes: u64,
        spec: &SlabSpec,
        owned: (u64, u64),
        extent: (u64, u64),
        zeroed: bool,
    ) -> HostResult<DeviceHandle> {
        self.check_fatal()?;
        let layout = Layout::Slab(*spec);
        let window_len = extent
            .1
            .checked_sub(extent.0)
            .ok_or_else(|| HostError::invalid_args("slab window extent is inverted"))?;
        if self.memory == SpanMemory::Shared || self.children.len() == 1 {
            let handle = self.children[0].alloc_slab_window(
                global_len_bytes,
                spec,
                owned,
                extent,
                zeroed,
            )?;
            if self.memory == SpanMemory::Private && self.prebuilt_children {
                self.single_child_buffers
                    .insert(handle.id, (window_len, layout));
                self.record_peak_placement();
            }
            return Ok(handle);
        }
        let SlabSpec {
            row_bytes,
            align_rows,
            halo_bytes,
        } = *spec;
        if row_bytes == 0 || align_rows == 0 {
            return Err(HostError::invalid_args(
                "a slab needs a nonzero row size and alignment unit",
            )
            .with_arg("refusal", "slab_spec_zero"));
        }
        if !global_len_bytes.is_multiple_of(row_bytes) {
            return Err(HostError::invalid_args(format!(
                "a slab of {global_len_bytes} B is not a whole number of {row_bytes} B rows"
            ))
            .with_arg("refusal", "slab_len_not_whole_rows"));
        }
        if owned.0 > owned.1
            || owned.0 < extent.0
            || owned.1 > extent.1
            || extent.1 > global_len_bytes
            || !owned.0.is_multiple_of(row_bytes)
            || !owned.1.is_multiple_of(row_bytes)
        {
            return Err(HostError::invalid_args(
                "slab window owned/extent bounds are misaligned or out of range",
            )
            .with_arg("refusal", "slab_window_bounds_invalid"));
        }
        let unit_bytes = row_bytes
            .checked_mul(align_rows)
            .ok_or_else(|| HostError::invalid_args("slab alignment unit overflows"))?;
        if !owned.0.is_multiple_of(unit_bytes) {
            return Err(
                HostError::invalid_args("slab window start is not aligned to align_rows")
                    .with_arg("refusal", "slab_window_bounds_invalid"),
            );
        }
        let total_rows = global_len_bytes / row_bytes;
        let owned_first_unit = owned.0 / unit_bytes;
        let owned_end_unit = (owned.1 / row_bytes).div_ceil(align_rows);
        let sub_units = owned_end_unit.saturating_sub(owned_first_unit);
        let unit_shares = self.split_units(sub_units, owned_first_unit);

        let count = self.children.len();
        let mut global_owned = Vec::with_capacity(count);
        let mut global_extent = Vec::with_capacity(count);
        let mut local_owned = Vec::with_capacity(count);
        let mut local_extent = Vec::with_capacity(count);
        for (first, end) in unit_shares {
            let (g_owned, g_extent) = slab_share(
                row_bytes,
                align_rows,
                halo_bytes,
                global_len_bytes,
                total_rows,
                first,
                end,
            );
            global_owned.push(g_owned);
            global_extent.push(g_extent);
            if g_owned.0 == g_owned.1 {
                let local_pos = g_owned.0.saturating_sub(extent.0).min(window_len);
                local_owned.push((local_pos, local_pos));
                local_extent.push((local_pos, local_pos));
            } else {
                let l_owned_lo = g_owned.0.checked_sub(extent.0).ok_or_else(|| {
                    HostError::invalid_args("child slab owned start precedes window")
                })?;
                let l_owned_hi = g_owned
                    .1
                    .checked_sub(extent.0)
                    .filter(|&hi| hi <= window_len)
                    .ok_or_else(|| {
                        HostError::invalid_args("child slab owned end exceeds window")
                    })?;
                let l_ext_lo = g_extent.0.checked_sub(extent.0).ok_or_else(|| {
                    HostError::invalid_args("child slab extent start precedes window")
                })?;
                let l_ext_hi = g_extent
                    .1
                    .checked_sub(extent.0)
                    .filter(|&hi| hi <= window_len)
                    .ok_or_else(|| {
                        HostError::invalid_args("child slab extent end exceeds window")
                    })?;
                local_owned.push((l_owned_lo, l_owned_hi));
                local_extent.push((l_ext_lo, l_ext_hi));
            }
        }
        let mut frame = lifecycle::AllocationFrame::new(&local_extent, true);
        let handles = loop {
            match frame.next() {
                lifecycle::AllocationNext::Complete(handles) => break handles,
                lifecycle::AllocationNext::Request {
                    child,
                    len: _,
                    pending,
                } => {
                    let allocated = self.children[child].alloc_slab_window(
                        global_len_bytes,
                        spec,
                        global_owned[child],
                        global_extent[child],
                        zeroed,
                    );
                    match allocated {
                        Ok(handle) => frame = pending.acquired(handle),
                        Err(error) => {
                            let mut rollback = pending.rollback();
                            loop {
                                match rollback.next() {
                                    lifecycle::AllocationRollbackNext::Request {
                                        child,
                                        handle,
                                        pending,
                                    } => {
                                        self.children[child].release(handle)?;
                                        rollback = pending.released();
                                    }
                                    lifecycle::AllocationRollbackNext::Complete => break,
                                }
                            }
                            return Err(self.allocation_refusal(error, child, &layout));
                        }
                    }
                }
            }
        };
        let id = self
            .machine
            .publish_buffer(|| Logical {
                handles,
                len_bytes: window_len,
                layout: layout.clone(),
                residency: residency::Residency::new(local_extent),
                owned: local_owned,
            })
            .ok_or_else(|| HostError::internal("spanning runtime id space exhausted"))?;
        if extent.0 != 0 || extent.1 != global_len_bytes {
            self.slab_windows.insert(id, (extent.0, global_len_bytes));
        }
        self.record_peak_placement();
        self.logical_handle(
            id,
            DeviceHandleKind::Buffer {
                len_bytes: window_len,
            },
        )
    }
}
