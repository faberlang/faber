//! Fixed-shape N-dimensional device mesh and coordinate/axis algebra.
//!
//! A [`DeviceMesh`] represents a cluster or multi-device topology as an ordered
//! product of named fixed-size axes from outermost (slowest interconnect, e.g.
//! `pod`) to innermost (fastest interconnect, e.g. `device`), generalizing the
//! flat 1D partition range `0..P` without imposing overhead on degenerate shapes:
//!
//! - `[1]` ([`DeviceMesh::single`]): default single-device baseline;
//! - `[K]` ([`DeviceMesh::flat`]): single-host multi-partition span;
//! - `[W, K]` ([`DeviceMesh::hosts_and_devices`]): flat single-coordinator cluster;
//! - `[D_0, ..., D_{n-1}]` (`rank >= 3`): multi-tier hierarchical meshes where
//!   control fan-out and collectives decompose one axis at a time.
//!
//! All coordinate mappings, axis sub-group slices, link-tier classifications,
//! and recursive lane-share decompositions are pure arithmetic with zero I/O or
//! backend dependencies.

use crate::error::{HostError, HostResult};
use crate::runtime::PeerLinkClass;
use std::collections::BTreeSet;
use std::ops::Range;

/// Interconnect tier associated with one axis of a [`DeviceMesh`].
///
/// Ordered from fastest (innermost) to slowest (outermost).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MeshLinkTier {
    /// Same physical device / execution store.
    IntraDevice,
    /// Direct intra-host device-to-device fabric (NVLink, XGMI, PCIe P2P).
    IntraNodePeer,
    /// Intra-pod / top-of-rack inter-host network.
    IntraPodFabric,
    /// Inter-pod / spine cluster network.
    InterPodFabric,
}

impl MeshLinkTier {
    /// Default [`PeerLinkClass`] expected when crossing this interconnect tier.
    #[must_use]
    pub const fn default_peer_link_class(self) -> PeerLinkClass {
        match self {
            Self::IntraDevice => PeerLinkClass::SameDevice,
            Self::IntraNodePeer => PeerLinkClass::Peer,
            Self::IntraPodFabric | Self::InterPodFabric => PeerLinkClass::ClusterPeer,
        }
    }
}

/// One named dimension of a [`DeviceMesh`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MeshAxis {
    name: String,
    size: u32,
    tier: MeshLinkTier,
}

impl MeshAxis {
    /// Construct a validated mesh axis with a nonempty name and positive size.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `name` is blank or `size == 0`.
    pub fn new(name: impl Into<String>, size: u32, tier: MeshLinkTier) -> HostResult<Self> {
        let name = name.into();
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(HostError::invalid_args("mesh axis name must not be empty"));
        }
        if size == 0 {
            return Err(HostError::invalid_args(format!(
                "mesh axis `{trimmed}` size must be nonzero"
            )));
        }
        Ok(Self {
            name: trimmed.to_owned(),
            size,
            tier,
        })
    }

    /// Axis name (unique within its containing [`DeviceMesh`]).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Fixed extent along this axis (`>= 1`).
    #[must_use]
    pub const fn size(&self) -> u32 {
        self.size
    }

    /// Interconnect tier crossed when moving along this axis.
    #[must_use]
    pub const fn tier(&self) -> MeshLinkTier {
        self.tier
    }
}

/// One coordinate tuple `(c_0, c_1, ..., c_{n-1})` in a [`DeviceMesh`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MeshCoord(Vec<u32>);

impl MeshCoord {
    /// Coordinate components in outer-to-inner axis order.
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.0
    }

    /// Number of axes in this coordinate.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Component along `axis`, if in range.
    #[must_use]
    pub fn get(&self, axis: usize) -> Option<u32> {
        self.0.get(axis).copied()
    }
}

/// One 1D collective sub-group obtained by fixing all mesh coordinates except `axis`.
///
/// Members are ordered by ascending coordinate along `axis`, so adjacent entries
/// are direct 1D halo/ring neighbors along that axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AxisGroup {
    axis: usize,
    members: Vec<usize>,
    self_position: usize,
}

impl AxisGroup {
    /// Mesh axis index along which this group varies.
    #[must_use]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    /// Linear partition ranks belonging to this sub-group in axis-coordinate order.
    #[must_use]
    pub fn members(&self) -> &[usize] {
        &self.members
    }

    /// Position (`0..members.len()`) of the queried rank inside [`Self::members`].
    #[must_use]
    pub const fn self_position(&self) -> usize {
        self.self_position
    }

    /// Number of ranks in this sub-group (`axes[axis].size`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Always `false` for groups produced by a valid [`DeviceMesh`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Wrapping `(prev_rank, next_rank)` ring neighbors for [`Self::self_position`].
    #[must_use]
    pub fn ring_neighbors(&self) -> (usize, usize) {
        let len = self.members.len();
        if len <= 1 {
            let only = self.members.first().copied().unwrap_or(0);
            return (only, only);
        }
        let prev = if self.self_position == 0 {
            len - 1
        } else {
            self.self_position - 1
        };
        let next = (self.self_position + 1) % len;
        (self.members[prev], self.members[next])
    }

    /// Non-wrapping `(left_rank, right_rank)` 1D halo neighbors along this axis.
    #[must_use]
    pub fn halo_neighbors(&self) -> (Option<usize>, Option<usize>) {
        let left = self
            .self_position
            .checked_sub(1)
            .and_then(|pos| self.members.get(pos).copied());
        let right = self.members.get(self.self_position + 1).copied();
        (left, right)
    }

    /// Plan `ceil(log2(len))` binomial tree rounds rooted at `root_pos` inside this group,
    /// returning `(sender_linear_rank, receiver_linear_rank)` pairs per round.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] when `root_pos >= self.len()`.
    pub fn binomial_tree_rounds(&self, root_pos: usize) -> HostResult<Vec<Vec<(usize, usize)>>> {
        let len = self.members.len();
        if root_pos >= len {
            return Err(HostError::invalid_args(format!(
                "binomial tree root position {root_pos} out of range for axis group of length {len}"
            )));
        }
        let mut rounds = Vec::new();
        let mut reached = 1usize;
        while reached < len {
            let count = reached.min(len - reached);
            let mut round = Vec::with_capacity(count);
            for offset in 0..count {
                let sender_pos = (root_pos + offset) % len;
                let receiver_pos = (root_pos + reached + offset) % len;
                round.push((self.members[sender_pos], self.members[receiver_pos]));
            }
            rounds.push(round);
            reached = reached.saturating_add(count);
        }
        Ok(rounds)
    }
}

/// Fixed-shape N-dimensional device mesh ordered from outermost to innermost axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeviceMesh {
    axes: Vec<MeshAxis>,
    strides: Vec<usize>,
    total_partitions: usize,
}

impl DeviceMesh {
    /// Construct a validated N-dimensional mesh from ordered outer-to-inner axes.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `axes` is empty, contains duplicate axis
    /// names, or its partition product overflows `usize` or `u32`.
    pub fn new(axes: Vec<MeshAxis>) -> HostResult<Self> {
        if axes.is_empty() {
            return Err(HostError::invalid_args(
                "device mesh must declare at least one axis",
            ));
        }
        let mut seen = BTreeSet::new();
        for axis in &axes {
            if !seen.insert(axis.name.as_str()) {
                return Err(HostError::invalid_args(format!(
                    "duplicate mesh axis name `{}`",
                    axis.name
                )));
            }
        }
        let mut strides = vec![1usize; axes.len()];
        let mut total = 1usize;
        for idx in (0..axes.len()).rev() {
            strides[idx] = total;
            let extent = usize::try_from(axes[idx].size)
                .map_err(|_| HostError::invalid_args("mesh axis extent overflows usize"))?;
            total = total
                .checked_mul(extent)
                .ok_or_else(|| HostError::invalid_args("device mesh partition count overflows"))?;
        }
        if u32::try_from(total).is_err() {
            return Err(HostError::invalid_args(
                "device mesh total partitions exceeds u32::MAX",
            ));
        }
        Ok(Self {
            axes,
            strides,
            total_partitions: total,
        })
    }

    /// Degenerate 1-partition default mesh (`[1]`, `IntraDevice`).
    #[must_use]
    pub fn single() -> Self {
        Self {
            axes: vec![MeshAxis {
                name: "device".to_owned(),
                size: 1,
                tier: MeshLinkTier::IntraDevice,
            }],
            strides: vec![1],
            total_partitions: 1,
        }
    }

    /// 1D mesh `[partitions]` over a single interconnect tier (e.g. single host `[8]`).
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `partitions == 0`.
    pub fn flat(partitions: u32, tier: MeshLinkTier) -> HostResult<Self> {
        let resolved_tier = if partitions == 1 {
            MeshLinkTier::IntraDevice
        } else {
            tier
        };
        Self::new(vec![MeshAxis::new("device", partitions, resolved_tier)?])
    }

    /// 2D cluster mesh `[hosts, devices_per_host]`.
    ///
    /// Degenerates to `[1]` when `hosts == 1 && devices_per_host == 1` and `[K]` when
    /// `hosts == 1 && devices_per_host > 1` so single-host topologies carry no redundant
    /// host axis.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if either extent is zero or their product overflows.
    pub fn hosts_and_devices(
        hosts: u32,
        devices_per_host: u32,
        host_tier: MeshLinkTier,
        device_tier: MeshLinkTier,
    ) -> HostResult<Self> {
        if hosts == 0 || devices_per_host == 0 {
            return Err(HostError::invalid_args(
                "hosts and devices_per_host must both be nonzero",
            ));
        }
        if hosts == 1 {
            return Self::flat(devices_per_host, device_tier);
        }
        Self::new(vec![
            MeshAxis::new("host", hosts, host_tier)?,
            MeshAxis::new("device", devices_per_host, device_tier)?,
        ])
    }

    /// Parse a concise mesh specification string.
    ///
    /// Supports both unnamed `x`-separated dimensions (`"1"`, `"8"`, `"2x4"`, `"2x2x2"`,
    /// `"32x64x8"`) and named `,`-separated dimensions (`"pod=32,host=64,gpu=8"`).
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] on syntax errors, zero sizes, duplicate names,
    /// or partition count overflow.
    pub fn parse(spec: &str) -> HostResult<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(HostError::invalid_args("mesh specification is empty"));
        }
        if trimmed.contains('=') {
            let parts: Vec<&str> = trimmed.split(',').collect();
            let count = parts.len();
            let mut axes = Vec::with_capacity(count);
            for (idx, part) in parts.into_iter().enumerate() {
                let Some((raw_name, raw_size)) = part.split_once('=') else {
                    return Err(HostError::invalid_args(format!(
                        "invalid named mesh axis `{part}` (expected `name=size`)"
                    )));
                };
                let size = raw_size.trim().parse::<u32>().map_err(|_| {
                    HostError::invalid_args(format!(
                        "invalid mesh axis size `{}` for `{}`",
                        raw_size.trim(),
                        raw_name.trim()
                    ))
                })?;
                let tier = default_tier_for_axis(idx, count, size);
                axes.push(MeshAxis::new(raw_name, size, tier)?);
            }
            return Self::new(axes);
        }
        let parts: Vec<&str> = trimmed.split(['x', 'X']).collect();
        let count = parts.len();
        let mut axes = Vec::with_capacity(count);
        for (idx, part) in parts.into_iter().enumerate() {
            let size = part.trim().parse::<u32>().map_err(|_| {
                HostError::invalid_args(format!("invalid mesh dimension `{}`", part.trim()))
            })?;
            let name = default_name_for_axis(idx, count);
            let tier = default_tier_for_axis(idx, count, size);
            axes.push(MeshAxis::new(name, size, tier)?);
        }
        Self::new(axes)
    }

    /// Number of dimensions in the mesh (`>= 1`).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    /// Total number of partitions (`product(axis.size)`).
    #[must_use]
    pub const fn total_partitions(&self) -> usize {
        self.total_partitions
    }

    /// Whether this mesh degenerates to a single partition (`total_partitions == 1`).
    #[must_use]
    pub const fn is_single(&self) -> bool {
        self.total_partitions == 1
    }

    /// Ordered axis descriptors from outermost to innermost.
    #[must_use]
    pub fn axes(&self) -> &[MeshAxis] {
        &self.axes
    }

    /// Row-major linear partition strides for each axis.
    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Shape vector `[size_0, size_1, ..., size_{n-1}]`.
    #[must_use]
    pub fn shape(&self) -> Vec<u32> {
        self.axes.iter().map(MeshAxis::size).collect()
    }

    /// Look up an axis index by name.
    #[must_use]
    pub fn axis_index(&self, name: &str) -> Option<usize> {
        self.axes.iter().position(|axis| axis.name == name)
    }

    /// Convert a linear partition rank (`0..total_partitions`) into its N-D [`MeshCoord`].
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `linear_rank >= total_partitions`.
    pub fn coord_of(&self, linear_rank: usize) -> HostResult<MeshCoord> {
        if linear_rank >= self.total_partitions {
            return Err(HostError::invalid_args(format!(
                "linear rank {linear_rank} exceeds mesh total partitions {}",
                self.total_partitions
            )));
        }
        let mut remainder = linear_rank;
        let mut coords = Vec::with_capacity(self.axes.len());
        for &stride in &self.strides {
            let c = remainder / stride;
            remainder %= stride;
            let c_u32 = u32::try_from(c)
                .map_err(|_| HostError::invalid_args("mesh coordinate overflows u32"))?;
            coords.push(c_u32);
        }
        Ok(MeshCoord(coords))
    }

    /// Convert an N-D coordinate slice into its row-major linear partition rank.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if rank differs or any coordinate is out of bounds.
    pub fn linear_rank(&self, coord: &[u32]) -> HostResult<usize> {
        if coord.len() != self.axes.len() {
            return Err(HostError::invalid_args(format!(
                "mesh coordinate rank {} does not match mesh rank {}",
                coord.len(),
                self.axes.len()
            )));
        }
        let mut rank = 0usize;
        for ((&c, axis), &stride) in coord.iter().zip(&self.axes).zip(&self.strides) {
            if c >= axis.size {
                return Err(HostError::invalid_args(format!(
                    "coordinate {c} out of bounds for axis `{}` of size {}",
                    axis.name, axis.size
                )));
            }
            let c_usize = usize::try_from(c)
                .map_err(|_| HostError::invalid_args("mesh coordinate overflows usize"))?;
            rank = rank
                .checked_add(
                    c_usize
                        .checked_mul(stride)
                        .ok_or_else(|| HostError::invalid_args("mesh rank overflows"))?,
                )
                .ok_or_else(|| HostError::invalid_args("mesh rank overflows"))?;
        }
        Ok(rank)
    }

    /// Return the outermost axis index at which `from` and `to` differ, or `None` when equal.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if either rank is out of bounds.
    pub fn differing_axis(&self, from: usize, to: usize) -> HostResult<Option<usize>> {
        if from >= self.total_partitions || to >= self.total_partitions {
            return Err(HostError::invalid_args(format!(
                "mesh ranks ({from}, {to}) out of range for total partitions {}",
                self.total_partitions
            )));
        }
        if from == to {
            return Ok(None);
        }
        let mut rem_a = from;
        let mut rem_b = to;
        for (axis_idx, &stride) in self.strides.iter().enumerate() {
            let ca = rem_a / stride;
            let cb = rem_b / stride;
            if ca != cb {
                return Ok(Some(axis_idx));
            }
            rem_a %= stride;
            rem_b %= stride;
        }
        Ok(None)
    }

    /// Interconnect tier crossed by a transfer from `from` to `to`.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if either rank is out of bounds.
    pub fn link_tier(&self, from: usize, to: usize) -> HostResult<MeshLinkTier> {
        match self.differing_axis(from, to)? {
            None => Ok(MeshLinkTier::IntraDevice),
            Some(axis) => Ok(self.axes[axis].tier),
        }
    }

    /// Return the 1D [`AxisGroup`] containing `linear_rank` along `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `linear_rank` or `axis` is out of bounds.
    pub fn axis_group(&self, linear_rank: usize, axis: usize) -> HostResult<AxisGroup> {
        if axis >= self.axes.len() {
            return Err(HostError::invalid_args(format!(
                "mesh axis {axis} out of range for rank {}",
                self.axes.len()
            )));
        }
        let coord = self.coord_of(linear_rank)?;
        let self_pos = usize::try_from(coord.0[axis])
            .map_err(|_| HostError::invalid_args("mesh coordinate overflows usize"))?;
        let stride = self.strides[axis];
        let base = linear_rank - self_pos * stride;
        let size = usize::try_from(self.axes[axis].size)
            .map_err(|_| HostError::invalid_args("mesh axis extent overflows usize"))?;
        let members = (0..size).map(|pos| base + pos * stride).collect();
        Ok(AxisGroup {
            axis,
            members,
            self_position: self_pos,
        })
    }

    /// Partition the entire mesh into all disjoint 1D [`AxisGroup`] slices along `axis`.
    ///
    /// Each returned group has `self_position == 0` (the lowest coordinate on `axis`).
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `axis >= self.rank()`.
    pub fn axis_groups(&self, axis: usize) -> HostResult<Vec<AxisGroup>> {
        if axis >= self.axes.len() {
            return Err(HostError::invalid_args(format!(
                "mesh axis {axis} out of range for rank {}",
                self.axes.len()
            )));
        }
        let stride = self.strides[axis];
        let size = usize::try_from(self.axes[axis].size)
            .map_err(|_| HostError::invalid_args("mesh axis extent overflows usize"))?;
        let block = stride * size;
        let group_count = self.total_partitions / size;
        let mut groups = Vec::with_capacity(group_count);
        for outer in 0..(self.total_partitions / block) {
            let block_base = outer * block;
            for inner in 0..stride {
                let base = block_base + inner;
                let members = (0..size).map(|pos| base + pos * stride).collect();
                groups.push(AxisGroup {
                    axis,
                    members,
                    self_position: 0,
                });
            }
        }
        Ok(groups)
    }

    /// Split the outermost axis off a mesh with `rank >= 2`, returning
    /// `(outer_axis, inner_mesh)`. Returns `None` for 1D meshes.
    #[must_use]
    pub fn split_outer(&self) -> Option<(&MeshAxis, Self)> {
        if self.axes.len() <= 1 {
            return None;
        }
        let outer = &self.axes[0];
        let inner = Self {
            axes: self.axes[1..].to_vec(),
            strides: self.strides[1..].to_vec(),
            total_partitions: self.strides[0],
        };
        Some((outer, inner))
    }

    /// Contiguous linear partition range owned by coordinate `outer_index` along axis 0.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `outer_index >= axes[0].size`.
    pub fn outer_slice_range(&self, outer_index: u32) -> HostResult<Range<usize>> {
        let outer_size = self.axes[0].size;
        if outer_index >= outer_size {
            return Err(HostError::invalid_args(format!(
                "outer index {outer_index} out of range for axis `{}` of size {outer_size}",
                self.axes[0].name
            )));
        }
        let idx = usize::try_from(outer_index)
            .map_err(|_| HostError::invalid_args("outer index overflows usize"))?;
        let stride = self.strides[0];
        let start = idx * stride;
        Ok(start..(start + stride))
    }

    /// Partition `total_lanes` across the outermost axis using **leaf-balanced**
    /// flat semantics: `total_lanes` is first balanced evenly across all
    /// `total_partitions` leaf partitions (the first `total_lanes % total_partitions`
    /// leaves take one extra lane), and those contiguous leaf shares are summed
    /// per coordinate along axis `0`.
    ///
    /// Recursively applying `outer_lane_shares` along [`Self::split_outer`] down to
    /// leaves therefore reproduces flat [`lane_shares`](crate::span::SpanningRuntime)
    /// identically.
    ///
    /// Contrast this with [`AxisPlacement::sharded_with_replication`]: for `6` units
    /// on a `2 × 2` mesh, leaf-balanced shares across 4 leaves are `[2, 2, 1, 1]`,
    /// yielding outer aggregates `[0, 4)` and `[4, 6)`; whereas axis-local sharding
    /// over axis `0` (with axis `1` replicated) yields `[0, 3)` and `[3, 6)`.
    #[must_use]
    pub fn outer_lane_shares(&self, total_lanes: u64) -> Vec<(u64, u64)> {
        let total_parts = self.total_partitions as u64;
        let outer_count = usize::try_from(self.axes[0].size).unwrap_or(1);
        let leaf_stride = self.strides[0] as u64;
        let base = total_lanes / total_parts;
        let remainder = total_lanes % total_parts;
        let prefix_lanes = |leaf_end: u64| leaf_end * base + leaf_end.min(remainder);
        let mut shares = Vec::with_capacity(outer_count);
        for idx in 0..outer_count {
            let start_leaf = (idx as u64) * leaf_stride;
            let end_leaf = start_leaf + leaf_stride;
            shares.push((prefix_lanes(start_leaf), prefix_lanes(end_leaf)));
        }
        shares
    }
}

/// Partitioning policy for mapping a logical dimension onto a [`DeviceMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartitionPolicy {
    /// Balance evenly across all leaf partitions of the mesh and aggregate
    /// leaves along axis `0` ([`DeviceMesh::outer_lane_shares`]).
    ///
    /// Example: `6` units on `[2, 2]` gives leaf counts `[2, 2, 1, 1]` and
    /// outer aggregates `[0, 4)` and `[4, 6)`.
    LeafBalanced,
    /// Partition evenly across the ranks along `partitioned_axis`, while every
    /// axis in `replicated_axes` holds identical copies of that slice.
    ///
    /// Example: `6` units on `[2, 2]` with `partitioned_axis = 0` and
    /// `replicated_axes = [1]` gives axis-local shares `[0, 3)` and `[3, 6)`
    /// across both inner replicas.
    AxisShardedWithReplication,
}

/// Canonical placement descriptor capturing partitioned axis, unit name,
/// ordered rank groups, replication axes, alignment quantum, and policy.
///
/// WHY: Separating [`PartitionPolicy::LeafBalanced`] from
/// [`PartitionPolicy::AxisShardedWithReplication`] prevents silent ownership
/// drift on multi-axis meshes when an outer axis (e.g. context parallelism)
/// shards a dimension while inner axes (e.g. tensor parallelism) replicate it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AxisPlacement {
    partitioned_axis: usize,
    axis_size: u32,
    total_partitions: usize,
    outer_stride: usize,
    unit: String,
    rank_groups: Vec<AxisGroup>,
    replicated_axes: Vec<usize>,
    align_units: u64,
    policy: PartitionPolicy,
}

impl AxisPlacement {
    /// Construct an [`AxisPlacement`] that shards `unit` evenly along
    /// `partitioned_axis` while replicating each shard identically across
    /// `replicated_axes`, rounded up to whole `align_units` quanta.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `partitioned_axis >= mesh.rank()`,
    /// `unit` is blank, `align_units == 0`, or `replicated_axes` contains
    /// out-of-range axes, duplicates, or `partitioned_axis`.
    pub fn sharded_with_replication(
        mesh: &DeviceMesh,
        partitioned_axis: usize,
        unit: impl Into<String>,
        replicated_axes: Vec<usize>,
        align_units: u64,
    ) -> HostResult<Self> {
        let unit = validate_placement_args(mesh, partitioned_axis, unit, align_units)?;
        let mut seen = BTreeSet::new();
        for &axis in &replicated_axes {
            if axis >= mesh.rank() {
                return Err(HostError::invalid_args(format!(
                    "replicated axis {axis} out of range for mesh rank {}",
                    mesh.rank()
                )));
            }
            if axis == partitioned_axis {
                return Err(HostError::invalid_args(format!(
                    "replicated axis {axis} cannot match partitioned axis"
                )));
            }
            if !seen.insert(axis) {
                return Err(HostError::invalid_args(format!(
                    "duplicate replicated axis {axis}"
                )));
            }
        }
        let rank_groups = mesh.axis_groups(partitioned_axis)?;
        Ok(Self {
            partitioned_axis,
            axis_size: mesh.axes[partitioned_axis].size,
            total_partitions: mesh.total_partitions,
            outer_stride: mesh.strides[0],
            unit,
            rank_groups,
            replicated_axes,
            align_units,
            policy: PartitionPolicy::AxisShardedWithReplication,
        })
    }

    /// Construct a [`PartitionPolicy::LeafBalanced`] placement descriptor along
    /// axis `0`, matching [`DeviceMesh::outer_lane_shares`] and `SpanningRuntime`
    /// `Layout::Slab` alignment rounding.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `unit` is blank or `align_units == 0`.
    pub fn leaf_balanced(
        mesh: &DeviceMesh,
        unit: impl Into<String>,
        align_units: u64,
    ) -> HostResult<Self> {
        let unit = validate_placement_args(mesh, 0, unit, align_units)?;
        let rank_groups = mesh.axis_groups(0)?;
        Ok(Self {
            partitioned_axis: 0,
            axis_size: mesh.axes[0].size,
            total_partitions: mesh.total_partitions,
            outer_stride: mesh.strides[0],
            unit,
            rank_groups,
            replicated_axes: Vec::new(),
            align_units,
            policy: PartitionPolicy::LeafBalanced,
        })
    }

    /// Partitioning policy (`LeafBalanced` or `AxisShardedWithReplication`).
    #[must_use]
    pub const fn policy(&self) -> PartitionPolicy {
        self.policy
    }

    /// Mesh axis index along which the logical dimension is partitioned.
    #[must_use]
    pub const fn partitioned_axis(&self) -> usize {
        self.partitioned_axis
    }

    /// Number of shard coordinates along [`Self::partitioned_axis`].
    #[must_use]
    pub const fn axis_size(&self) -> u32 {
        self.axis_size
    }

    /// Logical unit name (`"block"`, `"row"`, `"kv_head"`, etc.).
    #[must_use]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Ordered 1D rank groups along [`Self::partitioned_axis`].
    #[must_use]
    pub fn rank_groups(&self) -> &[AxisGroup] {
        &self.rank_groups
    }

    /// Distinct mesh axis indices along which each shard is replicated.
    #[must_use]
    pub fn replicated_axes(&self) -> &[usize] {
        &self.replicated_axes
    }

    /// Minimum unit alignment quantum (`>= 1`).
    #[must_use]
    pub const fn align_units(&self) -> u64 {
        self.align_units
    }

    /// Number of whole `align_units` quanta needed to cover `total_units`,
    /// matching `SpanningRuntime::place` (`rows.div_ceil(align_rows)`).
    #[must_use]
    pub const fn aligned_chunks(&self, total_units: u64) -> u64 {
        total_units.div_ceil(self.align_units)
    }

    /// Convert a chunk range `[first_chunk, end_chunk)` into an aligned item
    /// range clamped to `total_units` (matching `span.rs::slab_share`).
    fn align_range(&self, first_chunk: u64, end_chunk: u64, total_units: u64) -> (u64, u64) {
        let lo = first_chunk
            .saturating_mul(self.align_units)
            .min(total_units);
        let hi = end_chunk.saturating_mul(self.align_units).min(total_units);
        (lo, hi)
    }

    /// Contiguous `[start, end)` ranges across `0..axis_size` for `total_units`.
    ///
    /// Empty shares (`start == end`) occur cleanly when `aligned_chunks < divisor`.
    #[must_use]
    pub fn shares(&self, total_units: u64) -> Vec<(u64, u64)> {
        let chunks = self.aligned_chunks(total_units);
        let mut out = Vec::with_capacity(usize::try_from(self.axis_size).unwrap_or(0));
        for rank in 0..self.axis_size {
            let (first_chunk, end_chunk) = self.chunk_range_for_rank(u64::from(rank), chunks);
            out.push(self.align_range(first_chunk, end_chunk, total_units));
        }
        out
    }

    fn chunk_range_for_rank(&self, axis_rank: u64, chunks: u64) -> (u64, u64) {
        match self.policy {
            PartitionPolicy::AxisShardedWithReplication => {
                let count = u64::from(self.axis_size);
                let base = chunks / count;
                let rem = chunks % count;
                let start = axis_rank * base + axis_rank.min(rem);
                let len = base + u64::from(axis_rank < rem);
                (start, start + len)
            }
            PartitionPolicy::LeafBalanced => {
                let total_parts = self.total_partitions as u64;
                let leaf_stride = self.outer_stride as u64;
                let base = chunks / total_parts;
                let rem = chunks % total_parts;
                let prefix_chunks = |leaf_end: u64| leaf_end * base + leaf_end.min(rem);
                let start_leaf = axis_rank * leaf_stride;
                let end_leaf = start_leaf + leaf_stride;
                (prefix_chunks(start_leaf), prefix_chunks(end_leaf))
            }
        }
    }

    /// Contiguous `[start, end)` range owned by `axis_rank` along [`Self::partitioned_axis`].
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `axis_rank >= self.axis_size()`.
    pub fn share_for_axis_rank(
        &self,
        axis_rank: usize,
        total_units: u64,
    ) -> HostResult<(u64, u64)> {
        let limit = usize::try_from(self.axis_size)
            .map_err(|_| HostError::invalid_args("axis extent overflows usize"))?;
        if axis_rank >= limit {
            return Err(HostError::invalid_args(format!(
                "axis rank {axis_rank} out of range for axis size {limit}"
            )));
        }
        let rank_u64 = u64::try_from(axis_rank)
            .map_err(|_| HostError::invalid_args("axis rank overflows u64"))?;
        let chunks = self.aligned_chunks(total_units);
        let (first_chunk, end_chunk) = self.chunk_range_for_rank(rank_u64, chunks);
        Ok(self.align_range(first_chunk, end_chunk, total_units))
    }

    /// Contiguous `[start, end)` range visible to `linear_rank` in `mesh`.
    ///
    /// Under [`PartitionPolicy::AxisShardedWithReplication`], ranks differing only
    /// along [`Self::replicated_axes`] resolve to the identical shard slice.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `linear_rank >= mesh.total_partitions()`
    /// or `mesh` disagrees on [`Self::partitioned_axis`] size.
    pub fn share_for_linear_rank(
        &self,
        mesh: &DeviceMesh,
        linear_rank: usize,
        total_units: u64,
    ) -> HostResult<(u64, u64)> {
        let Some(axis) = mesh.axes.get(self.partitioned_axis) else {
            return Err(HostError::invalid_args(format!(
                "mesh rank {} has no axis {}",
                mesh.rank(),
                self.partitioned_axis
            )));
        };
        if axis.size != self.axis_size {
            return Err(HostError::invalid_args(format!(
                "mesh axis {} has size {}, expected {}",
                self.partitioned_axis, axis.size, self.axis_size
            )));
        }
        let coord = mesh.coord_of(linear_rank)?;
        let axis_coord = usize::try_from(coord.as_slice()[self.partitioned_axis])
            .map_err(|_| HostError::invalid_args("axis coordinate overflows usize"))?;
        self.share_for_axis_rank(axis_coord, total_units)
    }

    /// Unique owning `axis_rank` (`0..axis_size`) for `unit_index` in `0..total_units`.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `total_units == 0` or `unit_index >= total_units`.
    pub fn owner_of(&self, unit_index: u64, total_units: u64) -> HostResult<usize> {
        if total_units == 0 || unit_index >= total_units {
            return Err(HostError::invalid_args(format!(
                "unit index {unit_index} out of bounds for {total_units} `{}` units",
                self.unit
            )));
        }
        for (rank, (lo, hi)) in self.shares(total_units).into_iter().enumerate() {
            if lo <= unit_index && unit_index < hi {
                return Ok(rank);
            }
        }
        Err(HostError::internal(format!(
            "unit index {unit_index} not covered by any rank on axis {}",
            self.partitioned_axis
        )))
    }

    /// Replication factor when mapping `total_heads` across [`Self::axis_size`] ranks
    /// (e.g. `tp_size > kv_heads`): returns `1` when `total_heads >= axis_size`, or
    /// `axis_size / total_heads` when `axis_size > total_heads`.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `total_heads == 0` or neither count
    /// evenly divides the other.
    pub fn replica_factor(&self, total_heads: u64) -> HostResult<u64> {
        if total_heads == 0 {
            return Err(HostError::invalid_args(
                "replicated head count must be positive",
            ));
        }
        let axis_count = u64::from(self.axis_size);
        if axis_count <= total_heads {
            if !total_heads.is_multiple_of(axis_count) {
                return Err(HostError::invalid_args(format!(
                    "{total_heads} `{}` units not divisible by axis size {axis_count}",
                    self.unit
                )));
            }
            return Ok(1);
        }
        if !axis_count.is_multiple_of(total_heads) {
            return Err(HostError::invalid_args(format!(
                "axis size {axis_count} exceeding {total_heads} `{}` units must be a multiple",
                self.unit
            )));
        }
        Ok(axis_count / total_heads)
    }

    /// Per-rank `[start_head, end_head)` ranges across `0..axis_size`, assigning
    /// identical 1-unit slices to consecutive `replica_factor` ranks when
    /// `axis_size > total_heads` (e.g. `tp_size = 4, kv_heads = 2` gives
    /// `[(0, 1), (0, 1), (1, 2), (1, 2)]`).
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] on the same divisibility rules as
    /// [`Self::replica_factor`].
    pub fn replicated_unit_shares(&self, total_heads: u64) -> HostResult<Vec<(u64, u64)>> {
        let rep = self.replica_factor(total_heads)?;
        let count = usize::try_from(self.axis_size)
            .map_err(|_| HostError::invalid_args("axis extent overflows usize"))?;
        let mut out = Vec::with_capacity(count);
        if u64::from(self.axis_size) <= total_heads {
            let per_rank = total_heads / u64::from(self.axis_size);
            for rank in 0..self.axis_size {
                let start = u64::from(rank) * per_rank;
                out.push((start, start + per_rank));
            }
        } else {
            for rank in 0..self.axis_size {
                let head = u64::from(rank) / rep;
                out.push((head, head + 1));
            }
        }
        Ok(out)
    }
}

fn validate_placement_args(
    mesh: &DeviceMesh,
    partitioned_axis: usize,
    unit: impl Into<String>,
    align_units: u64,
) -> HostResult<String> {
    if partitioned_axis >= mesh.rank() {
        return Err(HostError::invalid_args(format!(
            "partitioned axis {partitioned_axis} out of range for mesh rank {}",
            mesh.rank()
        )));
    }
    let raw = unit.into();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HostError::invalid_args(
            "placement unit name must not be empty",
        ));
    }
    if align_units == 0 {
        return Err(HostError::invalid_args(
            "placement alignment quantum must be nonzero",
        ));
    }
    Ok(trimmed.to_owned())
}

fn default_name_for_axis(index: usize, rank: usize) -> String {
    if rank == 1 {
        return "device".to_owned();
    }
    if index + 1 == rank {
        return "device".to_owned();
    }
    if index + 2 == rank {
        return "host".to_owned();
    }
    if rank == 3 && index == 0 {
        return "pod".to_owned();
    }
    format!("tier{index}")
}

fn default_tier_for_axis(index: usize, rank: usize, size: u32) -> MeshLinkTier {
    if rank == 1 && size == 1 {
        return MeshLinkTier::IntraDevice;
    }
    if index + 1 == rank {
        MeshLinkTier::IntraNodePeer
    } else if index + 2 == rank {
        MeshLinkTier::IntraPodFabric
    } else {
        MeshLinkTier::InterPodFabric
    }
}

#[cfg(test)]
#[path = "mesh_test.rs"]
mod tests;
