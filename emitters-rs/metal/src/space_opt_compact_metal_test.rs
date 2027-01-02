//! Metal MSL emission inspection tests for `space_opt_compact` (`#3103`).

use crate::document::emit_metal_programs_with_taken;
use radix_kir::{ScalarType, Target};
use radix_kir_lower::space_opt_compact::{
    SpaceOptCompactConfig, build_survivor_compaction_program,
};

#[test]
fn space_opt_6_5_metal_msl_inspection_integer_offsets_and_convergent_barriers() {
    let metal = Target::metal();
    let mut cfg = SpaceOptCompactConfig::new("prefix_compact", 300, 4096);
    cfg.count_scalar = ScalarType::U32;
    cfg.id_scalar = ScalarType::U64;
    cfg.workgroup_x_override = Some(64);

    let (program, layout) =
        build_survivor_compaction_program(&cfg, &metal).expect("compaction program builds");

    assert_eq!(layout.workgroup_x, 64);
    assert_eq!(layout.num_groups, 5);
    assert_eq!(layout.local_offsets_bytes, 1200);
    assert_eq!(layout.group_counts_bytes, 20);
    assert_eq!(layout.group_offsets_bytes, 20);
    assert_eq!(layout.total_scratch_bytes, 1240);
    assert_eq!(layout.shared_memory_bytes, 64 * 4);
    println!(
        "space_opt_6_5 Metal compaction scratch bytes: local_offsets={} + group_counts={} + group_offsets={} = {} total bytes (shared={})",
        layout.local_offsets_bytes,
        layout.group_counts_bytes,
        layout.group_offsets_bytes,
        layout.total_scratch_bytes,
        layout.shared_memory_bytes,
    );

    let emitted =
        emit_metal_programs_with_taken(&[(program, metal)], &[]).expect("Metal MSL emission");
    assert_eq!(emitted.len(), 1);
    let msl = &emitted[0].msl;

    assert_eq!(
        emitted[0].entries.len(),
        3,
        "expected 3 stages (local_scan, group_offsets, scatter):\n{msl}"
    );
    assert_eq!(
        msl.matches("kernel void ").count(),
        3,
        "expected 3 MSL kernels:\n{msl}"
    );
    assert!(
        msl.contains("kir_prefix_compact_local_scan")
            && msl.contains("kir_prefix_compact_group_offsets")
            && msl.contains("kir_prefix_compact_scatter"),
        "missing expected stage kernel names:\n{msl}"
    );

    // Pure integer counters & IDs: zero float or double types anywhere in emitted MSL.
    assert!(
        msl.contains("uint") && msl.contains("ulong"),
        "expected uint counters and ulong global IDs:\n{msl}"
    );
    assert!(
        !msl.contains("float") && !msl.contains("double"),
        "compaction MSL must be integer-only with zero float/double:\n{msl}"
    );

    let ls_start = msl
        .find("kernel void kir_prefix_compact_local_scan")
        .expect("local_scan kernel");
    let go_start = msl
        .find("kernel void kir_prefix_compact_group_offsets")
        .expect("group_offsets kernel");
    let sc_start = msl
        .find("kernel void kir_prefix_compact_scatter")
        .expect("scatter kernel");

    let ls_body = &msl[ls_start..go_start];
    let go_body = &msl[go_start..sc_start];
    let sc_body = &msl[sc_start..];

    // Stage 1: shared threadgroup array, convergent barriers, and zero pre-barrier fault writes.
    assert!(
        ls_body.contains("threadgroup uint sh_sh_scan[64];"),
        "local_scan missing threadgroup sh_sh_scan[64]:\n{ls_body}"
    );
    let barrier_count = ls_body
        .matches("threadgroup_barrier(mem_flags::mem_threadgroup);")
        .count();
    assert_eq!(
        barrier_count,
        1 + 2 * 6,
        "expected 1 initial barrier + 2 barriers per 6 Hillis-Steele steps (13 total):\n{ls_body}"
    );
    assert!(
        !ls_body.contains("kir_fault_write"),
        "local_scan must have zero kir_fault_write calls before or after barriers:\n{ls_body}"
    );
    let tile_guard_ls = ls_body.find("< ").expect("local_scan tile_len guard");
    let flag_load_ls = ls_body
        .find("b_survivor_flags[")
        .expect("local_scan flag load");
    assert!(
        tile_guard_ls < flag_load_ls,
        "local_scan must guard tile_len before reading b_survivor_flags:\n{ls_body}"
    );

    // Stage 2: barrier-free ascending loop updating x_compact_group_offsets and b_active_count[0].
    assert!(
        !go_body.contains("threadgroup_barrier")
            && go_body.contains("x_compact_group_counts[")
            && go_body.contains("x_compact_group_offsets[")
            && go_body.contains("b_active_count["),
        "group_offsets stage missing expected integer scan:\n{go_body}"
    );

    // Stage 3: guarded tile_len & nonzero flag checks before scatter store + checked overflow fault.
    let tile_guard_sc = sc_body.find("< ").expect("scatter tile_len guard");
    let flag_load_sc = sc_body
        .find("b_survivor_flags[")
        .expect("scatter flag load");
    let ids_store_sc = sc_body
        .find("b_survivor_ids[")
        .expect("scatter survivor_ids store");
    assert!(
        tile_guard_sc < flag_load_sc && flag_load_sc < ids_store_sc,
        "scatter must guard tile_len before flag load and survivor_ids store:\n{sc_body}"
    );
    assert!(
        sc_body.contains("kir_fault_write"),
        "scatter must include overflow-safe global prefix ID fault guard:\n{sc_body}"
    );
}
