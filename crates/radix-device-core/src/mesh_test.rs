use super::*;
use std::collections::BTreeSet;

fn flat_even_shares(lanes: u64, count: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(count as usize);
    let mut cursor = 0u64;
    for idx in 0..count {
        let len = lanes / count + u64::from(idx < lanes % count);
        out.push((cursor, cursor + len));
        cursor += len;
    }
    out
}

fn recursive_leaf_shares(mesh: &DeviceMesh, first: u64, end: u64) -> Vec<(u64, u64)> {
    let outer_shares = mesh.outer_lane_shares(end - first);
    match mesh.split_outer() {
        None => outer_shares
            .into_iter()
            .map(|(lo, hi)| (first + lo, first + hi))
            .collect(),
        Some((_, inner)) => outer_shares
            .into_iter()
            .flat_map(|(lo, hi)| recursive_leaf_shares(&inner, first + lo, first + hi))
            .collect(),
    }
}

#[test]
fn single_mesh_is_degenerate_zero_overhead_default() {
    let mesh = DeviceMesh::single();
    assert!(mesh.is_single());
    assert_eq!(mesh.rank(), 1);
    assert_eq!(mesh.total_partitions(), 1);
    assert_eq!(mesh.shape(), vec![1]);
    assert_eq!(mesh.split_outer(), None);
    assert_eq!(mesh.coord_of(0).unwrap().as_slice(), &[0]);
    assert_eq!(mesh.linear_rank(&[0]).unwrap(), 0);
    assert_eq!(mesh.differing_axis(0, 0).unwrap(), None);
    assert_eq!(mesh.link_tier(0, 0).unwrap(), MeshLinkTier::IntraDevice);
    let group = mesh.axis_group(0, 0).unwrap();
    assert_eq!(group.members(), &[0]);
    assert_eq!(group.ring_neighbors(), (0, 0));
    assert_eq!(group.halo_neighbors(), (None, None));
    assert!(group.binomial_tree_rounds(0).unwrap().is_empty());
    assert_eq!(DeviceMesh::parse("1").unwrap(), mesh);
    assert_eq!(
        DeviceMesh::hosts_and_devices(
            1,
            1,
            MeshLinkTier::IntraPodFabric,
            MeshLinkTier::IntraNodePeer
        )
        .unwrap(),
        mesh
    );
}

#[test]
fn parse_supports_unnamed_and_named_shapes_and_rejects_invalid_specs() {
    let m1 = DeviceMesh::parse("8").unwrap();
    assert_eq!(m1.shape(), vec![8]);
    assert_eq!(m1.axes()[0].name(), "device");
    assert_eq!(m1.axes()[0].tier(), MeshLinkTier::IntraNodePeer);

    let m2 = DeviceMesh::parse("2x4").unwrap();
    assert_eq!(m2.shape(), vec![2, 4]);
    assert_eq!(m2.axes()[0].name(), "host");
    assert_eq!(m2.axes()[0].tier(), MeshLinkTier::IntraPodFabric);
    assert_eq!(m2.axes()[1].name(), "device");
    assert_eq!(m2.axes()[1].tier(), MeshLinkTier::IntraNodePeer);

    let m3 = DeviceMesh::parse("32x64x8").unwrap();
    assert_eq!(m3.shape(), vec![32, 64, 8]);
    assert_eq!(m3.total_partitions(), 16_384);
    assert_eq!(m3.strides(), &[512, 8, 1]);
    assert_eq!(m3.axes()[0].name(), "pod");
    assert_eq!(m3.axes()[0].tier(), MeshLinkTier::InterPodFabric);
    assert_eq!(m3.axes()[1].name(), "host");
    assert_eq!(m3.axes()[1].tier(), MeshLinkTier::IntraPodFabric);
    assert_eq!(m3.axes()[2].name(), "device");
    assert_eq!(m3.axes()[2].tier(), MeshLinkTier::IntraNodePeer);

    let named = DeviceMesh::parse("pod=32,host=64,gpu=8").unwrap();
    assert_eq!(named.shape(), vec![32, 64, 8]);
    assert_eq!(named.axis_index("pod"), Some(0));
    assert_eq!(named.axis_index("host"), Some(1));
    assert_eq!(named.axis_index("gpu"), Some(2));
    assert_eq!(named.axis_index("missing"), None);

    let m4 = DeviceMesh::parse("2x2x2x2").unwrap();
    assert_eq!(m4.rank(), 4);
    assert_eq!(m4.total_partitions(), 16);
    assert_eq!(m4.axes()[0].name(), "tier0");
    assert_eq!(m4.axes()[1].name(), "tier1");
    assert_eq!(m4.axes()[2].name(), "host");
    assert_eq!(m4.axes()[3].name(), "device");

    for bad in [
        "",
        "0",
        "2x0x4",
        "pod=4,pod=2",
        "pod=0",
        "pod",
        "100000x100000",
    ] {
        assert!(
            DeviceMesh::parse(bad).is_err(),
            "spec `{bad}` must be rejected"
        );
    }
}

#[test]
fn coordinates_link_tiers_and_axis_groups_hold_across_3d_16384_gpu_mesh() {
    let mesh = DeviceMesh::parse("32x64x8").unwrap();

    // Sample coordinates across all pods, hosts, and GPUs.
    for rank in [0usize, 1, 7, 8, 511, 512, 8191, 8192, 16_383] {
        let coord = mesh.coord_of(rank).unwrap();
        assert_eq!(mesh.linear_rank(coord.as_slice()).unwrap(), rank);
    }
    assert_eq!(mesh.coord_of(521).unwrap().as_slice(), &[1, 1, 1]);
    assert_eq!(mesh.linear_rank(&[31, 63, 7]).unwrap(), 16_383);
    assert!(mesh.coord_of(16_384).is_err());
    assert!(mesh.linear_rank(&[32, 0, 0]).is_err());

    // Link tier reflects outermost differing axis.
    assert_eq!(mesh.link_tier(0, 0).unwrap(), MeshLinkTier::IntraDevice);
    assert_eq!(mesh.link_tier(0, 5).unwrap(), MeshLinkTier::IntraNodePeer);
    assert_eq!(mesh.link_tier(0, 8).unwrap(), MeshLinkTier::IntraPodFabric);
    assert_eq!(
        mesh.link_tier(0, 512).unwrap(),
        MeshLinkTier::InterPodFabric
    );
    assert_eq!(
        mesh.link_tier(521, 527).unwrap(),
        MeshLinkTier::IntraNodePeer
    );
    assert_eq!(
        mesh.link_tier(521, 529).unwrap(),
        MeshLinkTier::IntraPodFabric
    );
    assert_eq!(
        mesh.link_tier(521, 1033).unwrap(),
        MeshLinkTier::InterPodFabric
    );

    // Axis 0 (pod) group for rank 521 (pod=1, host=1, gpu=1) is all 32 pods at (host=1, gpu=1).
    let pod_group = mesh.axis_group(521, 0).unwrap();
    assert_eq!(pod_group.len(), 32);
    assert_eq!(pod_group.self_position(), 1);
    assert_eq!(pod_group.ring_neighbors(), (9, 1033));
    assert_eq!(pod_group.halo_neighbors(), (Some(9), Some(1033)));

    // Binomial tree on the 32-pod group takes exactly log2(32) = 5 rounds and reaches all 32 pods.
    let rounds = pod_group.binomial_tree_rounds(1).unwrap();
    assert_eq!(rounds.len(), 5);
    let mut reached = BTreeSet::from([521usize]);
    for round in rounds {
        for (sender, receiver) in round {
            assert!(reached.contains(&sender));
            assert!(reached.insert(receiver));
        }
    }
    assert_eq!(reached.len(), 32);
    assert_eq!(
        reached,
        pod_group.members().iter().copied().collect::<BTreeSet<_>>()
    );
}

#[test]
fn axis_groups_partition_every_rank_exactly_once_for_each_axis() {
    let mesh = DeviceMesh::parse("2x3x4").unwrap();
    for axis in 0..mesh.rank() {
        let groups = mesh.axis_groups(axis).unwrap();
        assert_eq!(
            groups.len(),
            mesh.total_partitions() / (mesh.axes()[axis].size() as usize)
        );
        let mut seen = BTreeSet::new();
        for group in &groups {
            assert_eq!(group.axis(), axis);
            assert_eq!(group.len(), mesh.axes()[axis].size() as usize);
            for &rank in group.members() {
                assert!(
                    seen.insert(rank),
                    "rank {rank} appeared twice on axis {axis}"
                );
            }
        }
        assert_eq!(seen.len(), mesh.total_partitions());
    }
}

#[test]
fn recursive_outer_lane_shares_match_flat_lane_shares_for_all_shapes_and_sizes() {
    for spec in [
        "1", "4", "8", "2x2", "2x4", "4x2", "2x2x2", "3x2x2", "2x2x2x2",
    ] {
        let mesh = DeviceMesh::parse(spec).unwrap();
        let total = mesh.total_partitions() as u64;
        for lanes in 0..=64u64 {
            let expected = flat_even_shares(lanes, total);
            let actual = recursive_leaf_shares(&mesh, 0, lanes);
            assert_eq!(
                actual, expected,
                "recursive split diverged from flat shares for mesh `{spec}` lanes={lanes}"
            );
        }
    }
}

#[test]
fn outer_slice_ranges_tile_mesh_contiguously() {
    let mesh = DeviceMesh::parse("3x4x2").unwrap();
    assert_eq!(mesh.outer_slice_range(0).unwrap(), 0..8);
    assert_eq!(mesh.outer_slice_range(1).unwrap(), 8..16);
    assert_eq!(mesh.outer_slice_range(2).unwrap(), 16..24);
    assert!(mesh.outer_slice_range(3).is_err());
    let (outer, inner) = mesh.split_outer().unwrap();
    assert_eq!(outer.size(), 3);
    assert_eq!(inner.shape(), vec![4, 2]);
    assert_eq!(inner.total_partitions(), 8);
}

#[test]
fn axis_placement_distinguishes_leaf_balanced_from_axis_sharded_with_replication() {
    // 1D: leaf-balanced and axis-sharded agree for uneven counts (`6` across `4`).
    let m1 = DeviceMesh::parse("4").unwrap();
    let leaf_1d = AxisPlacement::leaf_balanced(&m1, "block", 1).unwrap();
    let shard_1d = AxisPlacement::sharded_with_replication(&m1, 0, "block", vec![], 1).unwrap();
    assert_eq!(
        m1.outer_lane_shares(6),
        vec![(0, 2), (2, 4), (4, 5), (5, 6)]
    );
    assert_eq!(leaf_1d.shares(6), vec![(0, 2), (2, 4), (4, 5), (5, 6)]);
    assert_eq!(shard_1d.shares(6), vec![(0, 2), (2, 4), (4, 5), (5, 6)]);

    // 2D `2 x 2` (`cp = 2`, `tp = 2`), `total_units = 6`:
    // LeafBalanced balances across 4 leaves (`2, 2, 1, 1`) -> `[0, 4)` and `[4, 6)` (block 3 -> outer rank 0).
    // AxisShardedWithReplication shards across `cp_size = 2` (`[0, 3)` and `[3, 6)`) with inner `tp` replicas.
    let m2 = DeviceMesh::parse("cp=2,tp=2").unwrap();
    let leaf_2x2 = AxisPlacement::leaf_balanced(&m2, "block", 1).unwrap();
    let cp_2x2 = AxisPlacement::sharded_with_replication(&m2, 0, "block", vec![1], 1).unwrap();
    assert_eq!(leaf_2x2.policy(), PartitionPolicy::LeafBalanced);
    assert_eq!(cp_2x2.policy(), PartitionPolicy::AxisShardedWithReplication);
    assert_eq!(cp_2x2.unit(), "block");
    assert_eq!(cp_2x2.partitioned_axis(), 0);
    assert_eq!(cp_2x2.replicated_axes(), &[1]);
    assert_eq!(cp_2x2.align_units(), 1);
    assert_eq!(cp_2x2.rank_groups(), m2.axis_groups(0).unwrap().as_slice());

    assert_eq!(m2.outer_lane_shares(6), vec![(0, 4), (4, 6)]);
    assert_eq!(leaf_2x2.shares(6), vec![(0, 4), (4, 6)]);
    assert_eq!(cp_2x2.shares(6), vec![(0, 3), (3, 6)]);
    assert_eq!(leaf_2x2.owner_of(3, 6).unwrap(), 0);
    assert_eq!(cp_2x2.owner_of(3, 6).unwrap(), 1);
    // Both TP replicas inside each CP group see the same replicated block range.
    assert_eq!(cp_2x2.share_for_linear_rank(&m2, 0, 6).unwrap(), (0, 3));
    assert_eq!(cp_2x2.share_for_linear_rank(&m2, 1, 6).unwrap(), (0, 3));
    assert_eq!(cp_2x2.share_for_linear_rank(&m2, 2, 6).unwrap(), (3, 6));
    assert_eq!(cp_2x2.share_for_linear_rank(&m2, 3, 6).unwrap(), (3, 6));

    // 2D `3 x 2` uneven vectors (`5` and `10` blocks):
    let m3x2 = DeviceMesh::parse("cp=3,tp=2").unwrap();
    let leaf_3x2 = AxisPlacement::leaf_balanced(&m3x2, "block", 1).unwrap();
    let cp_3x2 = AxisPlacement::sharded_with_replication(&m3x2, 0, "block", vec![1], 1).unwrap();
    assert_eq!(m3x2.outer_lane_shares(5), vec![(0, 2), (2, 4), (4, 5)]);
    assert_eq!(leaf_3x2.shares(5), vec![(0, 2), (2, 4), (4, 5)]);
    assert_eq!(cp_3x2.shares(5), vec![(0, 2), (2, 4), (4, 5)]);
    // For `10` on `3 x 2`, leaf counts are `[2, 2, 2, 2, 1, 1]` -> `[0, 4), [4, 8), [8, 10)` vs
    // axis-local `[0, 4), [4, 7), [7, 10)`.
    assert_eq!(m3x2.outer_lane_shares(10), vec![(0, 4), (4, 8), (8, 10)]);
    assert_eq!(leaf_3x2.shares(10), vec![(0, 4), (4, 8), (8, 10)]);
    assert_eq!(cp_3x2.shares(10), vec![(0, 4), (4, 7), (7, 10)]);
    assert_eq!(leaf_3x2.owner_of(7, 10).unwrap(), 1);
    assert_eq!(cp_3x2.owner_of(7, 10).unwrap(), 2);

    // 3D `2 x 2 x 2` (`pp=2, cp=2, tp=2`): uneven `7` and `5`, plus middle-axis sharding.
    let m3d = DeviceMesh::parse("pp=2,cp=2,tp=2").unwrap();
    let leaf_3d = AxisPlacement::leaf_balanced(&m3d, "block", 1).unwrap();
    let outer_3d =
        AxisPlacement::sharded_with_replication(&m3d, 0, "block", vec![1, 2], 1).unwrap();
    assert_eq!(m3d.outer_lane_shares(7), vec![(0, 4), (4, 7)]);
    assert_eq!(leaf_3d.shares(7), vec![(0, 4), (4, 7)]);
    assert_eq!(outer_3d.shares(7), vec![(0, 4), (4, 7)]);
    // `5` on `2 x 2 x 2`: leaves are `[1, 1, 1, 1, 1, 0, 0, 0]` -> `[0, 4), [4, 5)` vs `[0, 3), [3, 5)`.
    assert_eq!(m3d.outer_lane_shares(5), vec![(0, 4), (4, 5)]);
    assert_eq!(leaf_3d.shares(5), vec![(0, 4), (4, 5)]);
    assert_eq!(outer_3d.shares(5), vec![(0, 3), (3, 5)]);
    // Middle axis (`cp`, axis 1) sharded with `pp` (0) and `tp` (2) replicated: `6` -> `[0, 3), [3, 6)`.
    let mid_3d = AxisPlacement::sharded_with_replication(&m3d, 1, "block", vec![0, 2], 1).unwrap();
    assert_eq!(mid_3d.shares(6), vec![(0, 3), (3, 6)]);
    for linear in 0..8 {
        let coord = m3d.coord_of(linear).unwrap();
        let expected = if coord.get(1) == Some(0) {
            (0, 3)
        } else {
            (3, 6)
        };
        assert_eq!(
            mid_3d.share_for_linear_rank(&m3d, linear, 6).unwrap(),
            expected
        );
    }
}

#[test]
fn axis_placement_handles_empty_owners_and_validation_errors() {
    let m3x2 = DeviceMesh::parse("cp=3,tp=2").unwrap();
    let cp = AxisPlacement::sharded_with_replication(&m3x2, 0, "block", vec![1], 1).unwrap();
    let leaf = AxisPlacement::leaf_balanced(&m3x2, "block", 1).unwrap();

    // `total_units < axis_size` leaves trailing empty owners `(k, k)` without panics.
    assert_eq!(cp.shares(2), vec![(0, 1), (1, 2), (2, 2)]);
    assert_eq!(leaf.shares(2), vec![(0, 2), (2, 2), (2, 2)]);
    assert_eq!(cp.owner_of(0, 2).unwrap(), 0);
    assert_eq!(cp.owner_of(1, 2).unwrap(), 1);
    assert!(cp.owner_of(2, 2).is_err());

    // Zero total units yields empty shares on every rank and fails `owner_of`.
    assert_eq!(cp.shares(0), vec![(0, 0), (0, 0), (0, 0)]);
    assert_eq!(leaf.shares(0), vec![(0, 0), (0, 0), (0, 0)]);
    assert!(cp.owner_of(0, 0).is_err());

    // Fail-closed constructor and lookup validation.
    assert!(AxisPlacement::sharded_with_replication(&m3x2, 2, "block", vec![], 1).is_err());
    assert!(AxisPlacement::sharded_with_replication(&m3x2, 0, "   ", vec![1], 1).is_err());
    assert!(AxisPlacement::sharded_with_replication(&m3x2, 0, "block", vec![1], 0).is_err());
    assert!(AxisPlacement::sharded_with_replication(&m3x2, 0, "block", vec![0], 1).is_err());
    assert!(AxisPlacement::sharded_with_replication(&m3x2, 0, "block", vec![2], 1).is_err());
    assert!(AxisPlacement::sharded_with_replication(&m3x2, 0, "block", vec![1, 1], 1).is_err());
    assert!(cp.share_for_axis_rank(3, 6).is_err());
    assert!(cp.share_for_linear_rank(&m3x2, 6, 6).is_err());
    let wrong = DeviceMesh::parse("cp=2,tp=2").unwrap();
    assert!(cp.share_for_linear_rank(&wrong, 0, 6).is_err());
}

#[test]
fn axis_placement_models_replicated_inner_heads() {
    let m_cp_tp4 = DeviceMesh::parse("cp=2,tp=4").unwrap();
    let tp4 = AxisPlacement::sharded_with_replication(&m_cp_tp4, 1, "kv_head", vec![0], 1).unwrap();

    // `tp_size > kv_heads`: `4` TP ranks replicate `2` KV heads in pairs (`replica_factor = 2`).
    assert_eq!(tp4.replica_factor(2).unwrap(), 2);
    assert_eq!(
        tp4.replicated_unit_shares(2).unwrap(),
        vec![(0, 1), (0, 1), (1, 2), (1, 2)]
    );

    // `tp_size == kv_heads` and `kv_heads > tp_size`: `replica_factor = 1`.
    assert_eq!(tp4.replica_factor(4).unwrap(), 1);
    assert_eq!(
        tp4.replicated_unit_shares(4).unwrap(),
        vec![(0, 1), (1, 2), (2, 3), (3, 4)]
    );
    assert_eq!(tp4.replica_factor(8).unwrap(), 1);
    assert_eq!(
        tp4.replicated_unit_shares(8).unwrap(),
        vec![(0, 2), (2, 4), (4, 6), (6, 8)]
    );

    // Non-divisible head/TP pairs fail closed.
    assert!(tp4.replica_factor(0).is_err());
    assert!(tp4.replica_factor(3).is_err());
    assert!(tp4.replica_factor(6).is_err());
}

#[test]
fn axis_placement_matches_slab_alignment_unit_rounding() {
    use crate::runtime::SlabSpec;
    use crate::span::slab_widest_extent_bytes;

    for spec in ["4", "2x2", "2x2x2"] {
        let mesh = DeviceMesh::parse(spec).unwrap();
        for align_rows in [1u64, 2, 3, 4, 8] {
            let placement = AxisPlacement::leaf_balanced(&mesh, "row", align_rows).unwrap();
            let row_bytes = 64u64;
            let halo_bytes = 32u64;
            let slab = SlabSpec {
                row_bytes,
                align_rows,
                halo_bytes,
            };
            for rows in 0..=24u64 {
                let len_bytes = rows * row_bytes;
                let units = rows.div_ceil(align_rows);
                assert_eq!(placement.aligned_chunks(rows), units);

                // Every leaf's unit range rounded by `align_rows` and clamped to `rows`
                // sums across each outer axis group to `placement.shares(rows)` and agrees
                // with `slab_widest_extent_bytes`.
                let leaf_shares = flat_even_shares(units, mesh.total_partitions() as u64);
                let stride = mesh.strides()[0];
                let expected_outer: Vec<(u64, u64)> = leaf_shares
                    .chunks(stride)
                    .map(|group| {
                        let lo_chunk = group.first().map_or(0, |r| r.0);
                        let hi_chunk = group.last().map_or(0, |r| r.1);
                        (
                            lo_chunk.saturating_mul(align_rows).min(rows),
                            hi_chunk.saturating_mul(align_rows).min(rows),
                        )
                    })
                    .collect();
                assert_eq!(placement.shares(rows), expected_outer);

                let expected_widest = leaf_shares
                    .iter()
                    .map(|&(first, end)| {
                        let lo = first.saturating_mul(align_rows).min(rows) * row_bytes;
                        let hi = end.saturating_mul(align_rows).min(rows) * row_bytes;
                        if lo == hi {
                            0
                        } else {
                            let ext_lo = lo.saturating_sub(halo_bytes);
                            let ext_hi = hi.saturating_add(halo_bytes).min(len_bytes);
                            ext_hi - ext_lo
                        }
                    })
                    .max()
                    .unwrap_or(0);
                assert_eq!(
                    slab_widest_extent_bytes(slab, len_bytes, mesh.total_partitions() as u64),
                    expected_widest,
                    "mesh={spec} rows={rows} align_rows={align_rows}"
                );
            }
        }
    }
}
