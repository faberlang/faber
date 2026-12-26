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
