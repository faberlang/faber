use super::*;

#[test]
fn subcluster_leaf_peak_validation_preserves_order_and_rejects_mismatches() {
    let valid = wire::WorkerStats {
        sub_global_partitions: 2,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: vec![100, 1],
        ..wire::WorkerStats::default()
    };
    assert_eq!(
        validate_subcluster_leaf_peaks_for_topology(&valid, 1, Some((2, 1024)))
            .expect("valid asymmetric peaks"),
        vec![100, 1]
    );
    assert_eq!(resolve_subcluster_leaf_peaks(&[100, 1], 2, 2), vec![100, 1]);

    // Missing measurements stay empty and never repeat sub_max_partition_peak_bytes.
    let missing = wire::WorkerStats {
        sub_global_partitions: 2,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: Vec::new(),
        ..wire::WorkerStats::default()
    };
    assert!(
        validate_subcluster_leaf_peaks_for_topology(&missing, 1, Some((2, 1024)))
            .expect("missing peaks allowed")
            .is_empty()
    );
    assert!(resolve_subcluster_leaf_peaks(&[], 2, 2).is_empty());

    // Self-consistent payload with wrong cardinality against admitted leaf count is rejected.
    let wrong_admitted = wire::WorkerStats {
        sub_global_partitions: 3,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: vec![100, 50, 1],
        ..wire::WorkerStats::default()
    };
    assert!(
        validate_subcluster_leaf_peaks_for_topology(&wrong_admitted, 1, Some((2, 1024))).is_err()
    );
    assert!(resolve_subcluster_leaf_peaks(&[100, 50, 1], 3, 2).is_empty());

    // Non-empty leaf peaks from a flat leaf worker (no sub-cluster admission) are rejected.
    assert!(validate_subcluster_leaf_peaks_for_topology(&valid, 1, None).is_err());

    // Internally inconsistent payload is rejected even if admitted count matches global count.
    let malformed = wire::WorkerStats {
        sub_global_partitions: 2,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: vec![100],
        ..wire::WorkerStats::default()
    };
    assert!(validate_subcluster_leaf_peaks_for_topology(&malformed, 1, Some((2, 1024))).is_err());

    // Single-leaf control passes with exact 1-element vector.
    let single_leaf = wire::WorkerStats {
        sub_global_partitions: 1,
        sub_max_partition_peak_bytes: 64,
        sub_leaf_peak_bytes: vec![64],
        ..wire::WorkerStats::default()
    };
    assert_eq!(
        validate_subcluster_leaf_peaks_for_topology(&single_leaf, 1, Some((1, 1024)))
            .expect("single leaf"),
        vec![64]
    );
}
