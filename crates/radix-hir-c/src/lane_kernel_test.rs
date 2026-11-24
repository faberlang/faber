//! C emission and execution proofs for lane kernels on the pthread chunk pool.
//!
//! The case programs are copied from
//! `corpus/behavior/kernel-launch/disjoint-writes-stay-byte-identical-at-every-worker-count`
//! and `corpus/behavior/kernel-launch/two-mut-outputs-are-written-independently`. Corpus files
//! carry TOML front matter, so their text is inlined here and the exact corpus stdout is
//! asserted at fixed worker counts 1, 2 and 7. Refusal tests pin the named not-yet reasons
//! by diagnostic identity.

use crate::lane_kernel::{
    LANE_ALLOCATION_REFUSAL, LANE_FAULT_REFUSAL, LANE_NESTED_LOOP_REFUSAL, LANE_STATEMENTS_REFUSAL,
    LANE_WINDOW_REFUSAL,
};
use crate::test_support::{emitted, rejected, run_c_with_worker_count};
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

fn workers(count: u32) -> HostWorkerCount {
    HostWorkerCount::Fixed(NonZeroU32::new(count).expect("positive worker count"))
}

const SCATTER: &str = r#"
@ public
kernel scatter(tensor<f32, [128]> src, mut tensor<f32, [128]> out) → void {
    for from src at [i] thread lane let v {
        out[[i]] ← v * v - 0.5
    }
}

main {
    mut tensor<f32, [128]> src ← tf32[128] {}
    mut tensor<f32, [128]> out ← tf32[128] {}

    for range 0 ‥ 128 let i {
        src[[i]] ← (i - 64) ↦ f32
    }

    scatter(src, mut out)

    for range 0 ‥ 128 let i {
        print out[[i]]
    }
}
"#;

const SCATTER_STDOUT: &str = "4095.5\n3968.5\n3843.5\n3720.5\n3599.5\n3480.5\n3363.5\n3248.5\n3135.5\n3024.5\n2915.5\n2808.5\n2703.5\n2600.5\n2499.5\n2400.5\n2303.5\n2208.5\n2115.5\n2024.5\n1935.5\n1848.5\n1763.5\n1680.5\n1599.5\n1520.5\n1443.5\n1368.5\n1295.5\n1224.5\n1155.5\n1088.5\n1023.5\n960.5\n899.5\n840.5\n783.5\n728.5\n675.5\n624.5\n575.5\n528.5\n483.5\n440.5\n399.5\n360.5\n323.5\n288.5\n255.5\n224.5\n195.5\n168.5\n143.5\n120.5\n99.5\n80.5\n63.5\n48.5\n35.5\n24.5\n15.5\n8.5\n3.5\n0.5\n-0.5\n0.5\n3.5\n8.5\n15.5\n24.5\n35.5\n48.5\n63.5\n80.5\n99.5\n120.5\n143.5\n168.5\n195.5\n224.5\n255.5\n288.5\n323.5\n360.5\n399.5\n440.5\n483.5\n528.5\n575.5\n624.5\n675.5\n728.5\n783.5\n840.5\n899.5\n960.5\n1023.5\n1088.5\n1155.5\n1224.5\n1295.5\n1368.5\n1443.5\n1520.5\n1599.5\n1680.5\n1763.5\n1848.5\n1935.5\n2024.5\n2115.5\n2208.5\n2303.5\n2400.5\n2499.5\n2600.5\n2703.5\n2808.5\n2915.5\n3024.5\n3135.5\n3248.5\n3363.5\n3480.5\n3599.5\n3720.5\n3843.5\n3968.5\n";

const SPLIT: &str = r#"
@ public
kernel split(tensor<f32, [64]> src, mut tensor<f32, [64]> doubled, mut tensor<f32, [64]> tripled) → void {
    for from src at [i] thread lane let v {
        doubled[[i]] ← v * 2.0
        tripled[[i]] ← v * 3.0 + 1.0
    }
}

main {
    mut tensor<f32, [64]> src ← tf32[64] {}
    mut tensor<f32, [64]> doubled ← tf32[64] {}
    mut tensor<f32, [64]> tripled ← tf32[64] {}

    for range 0 ‥ 64 let i {
        src[[i]] ← (i + 1) ↦ f32
    }

    split(src, mut doubled, mut tripled)

    for range 0 ‥ 64 let i {
        print "§ § §"(i, doubled[[i]], tripled[[i]])
    }
}
"#;

const SPLIT_STDOUT: &str = "0 2.0 4.0\n1 4.0 7.0\n2 6.0 10.0\n3 8.0 13.0\n4 10.0 16.0\n5 12.0 19.0\n6 14.0 22.0\n7 16.0 25.0\n8 18.0 28.0\n9 20.0 31.0\n10 22.0 34.0\n11 24.0 37.0\n12 26.0 40.0\n13 28.0 43.0\n14 30.0 46.0\n15 32.0 49.0\n16 34.0 52.0\n17 36.0 55.0\n18 38.0 58.0\n19 40.0 61.0\n20 42.0 64.0\n21 44.0 67.0\n22 46.0 70.0\n23 48.0 73.0\n24 50.0 76.0\n25 52.0 79.0\n26 54.0 82.0\n27 56.0 85.0\n28 58.0 88.0\n29 60.0 91.0\n30 62.0 94.0\n31 64.0 97.0\n32 66.0 100.0\n33 68.0 103.0\n34 70.0 106.0\n35 72.0 109.0\n36 74.0 112.0\n37 76.0 115.0\n38 78.0 118.0\n39 80.0 121.0\n40 82.0 124.0\n41 84.0 127.0\n42 86.0 130.0\n43 88.0 133.0\n44 90.0 136.0\n45 92.0 139.0\n46 94.0 142.0\n47 96.0 145.0\n48 98.0 148.0\n49 100.0 151.0\n50 102.0 154.0\n51 104.0 157.0\n52 106.0 160.0\n53 108.0 163.0\n54 110.0 166.0\n55 112.0 169.0\n56 114.0 172.0\n57 116.0 175.0\n58 118.0 178.0\n59 120.0 181.0\n60 122.0 184.0\n61 124.0 187.0\n62 126.0 190.0\n63 128.0 193.0\n";

#[test]
fn disjoint_writes_stay_byte_identical_at_fixed_1_2_and_7() {
    let code = emitted(SCATTER);
    assert!(code.contains("faber_lane_chunk_"), "{code}");
    assert!(code.contains("faber_lane_launch("), "{code}");
    assert!(code.contains("faber_lane_log_write("), "{code}");
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(SCATTER, workers(count)),
            SCATTER_STDOUT,
            "disjoint scatter with {count} workers"
        );
    }
}

#[test]
fn two_mut_outputs_are_written_independently_at_fixed_1_2_and_7() {
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(SPLIT, workers(count)),
            SPLIT_STDOUT,
            "independent outputs with {count} workers"
        );
    }
}

#[test]
fn a_lane_writing_kernel_is_a_positive_run_at_fixed_1_2_and_7() {
    // The lane-writing kernel the grid slice refused now runs on the chunk pool.
    let source = r#"
@ public
kernel lanes(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let x { out[[i]] ← x + 1.0 }
}
main {
    mut tensor<f32, [4]> out ← tf32[4] {}
    for range 0 ‥ 4 let i {
        out[[i]] ← (i + 1) ↦ f32
    }
    lanes(mut out)
    for range 0 ‥ 4 let i {
        print out[[i]]
    }
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "2.0\n3.0\n4.0\n5.0\n",
            "lane writes with {count} workers"
        );
    }
}

#[test]
fn lane_kernel_refusals_keep_their_named_reasons() {
    assert_eq!(
        rejected(
            r#"
kernel windows(tensor<f32, [4, 8]> src, mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let x {
        let _ row ← src[[i, 0 ‥ 8]]
        out[[i]] ← x + 1.0
    }
}
main { }
"#
        ),
        LANE_WINDOW_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel with_statement(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    out[[0]] ← 0.0
    for from src at [i] thread lane let x { out[[i]] ← x }
}
main { }
"#
        ),
        LANE_STATEMENTS_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel allocating(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let x {
        let vf32[4] kept ← [0.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
        out[[i]] ← x + 1.0
    }
}
main { }
"#
        ),
        LANE_ALLOCATION_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel nested(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    for from src at [i] thread lane let x {
        for range 0 ‥ 2 let r {
            out[[i]] ← x + (r ↦ f32)
        }
    }
}
main { }
"#
        ),
        LANE_NESTED_LOOP_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel failable(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void ⇥ string {
    for from src at [i] thread lane let x { out[[i]] ← x }
}
main { }
"#
        ),
        LANE_FAULT_REFUSAL
    );
}

#[test]
fn grid_kernels_keep_the_grid_protocol() {
    // A grid fold beside a lane loop keeps the grid slice's catch-all refusal, and a
    // plain grid kernel still lowers through the fold helpers.
    assert_eq!(
        rejected(
            r#"
kernel mixed(tensor<f32, [4]> xs, mut tensor<f32, [4]> out) → f32 {
    for from out at [i] thread lane let x { out[[i]] ← x }
    return reduce via sum from xs at [i] thread lane let x { return x }
}
main { }
"#
        ),
        "kernel without a verified C grid-reduction execution plan"
    );
    let source = r#"
@ public
kernel total(tensor<f32, [4]> xs) → f32 {
    return reduce via sum from xs at [i] thread lane let x { return x }
}
main {
    mut tensor<f32, [4]> xs ← tf32[4] {}
    xs[[0]] ← 1.0
    xs[[1]] ← 2.0
    xs[[2]] ← 3.0
    xs[[3]] ← 4.0
    print total(xs)
}
"#;
    assert_eq!(
        run_c_with_worker_count(source, workers(2)),
        "10.0\n",
        "grid kernels are unchanged"
    );
}
