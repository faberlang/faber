//! Focused unit tests for `space_opt_compact` (`#3103`). Zero embedded Faber source.

use crate::space_opt_compact::{
    SpaceOptCompactConfig, SpaceOptCompactError, SpaceOptCompactLayout,
    build_survivor_compaction_program, build_survivor_compaction_stages,
};
use radix_kir::{FAULT_FATAL_ARITHMETIC, Program, ScalarType, Target};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::{KirLaneStage, compile_lane_stage};
use radix_kir_oracle::{
    Buffer, FaultKind, Memory, Value, run as run_oracle, run_legalized as run_oracle_legalized,
};

const GUARD_SLOTS: usize = 8;
const ID_SENTINEL: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
const COUNT_SENTINEL: u64 = 0x5A5A_5A5A_1234_5678u64;

fn encode_u32s(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn encode_ids(vals: &[u64], id_scalar: ScalarType) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| match id_scalar {
            ScalarType::U32 => (v as u32).to_le_bytes().to_vec(),
            ScalarType::U64 => v.to_le_bytes().to_vec(),
            other => panic!("unexpected id_scalar {other:?}"),
        })
        .collect()
}

fn encode_scalar(val: u64, scalar: ScalarType) -> Vec<u8> {
    match scalar {
        ScalarType::U32 => (val as u32).to_le_bytes().to_vec(),
        ScalarType::U64 => val.to_le_bytes().to_vec(),
        other => panic!("unexpected scalar {other:?}"),
    }
}

fn decode_ids(bytes: &[u8], id_scalar: ScalarType) -> Vec<u64> {
    match id_scalar {
        ScalarType::U32 => bytes
            .chunks_exact(4)
            .map(|c| u64::from(u32::from_le_bytes(c.try_into().expect("4 bytes"))))
            .collect(),
        ScalarType::U64 => bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")))
            .collect(),
        other => panic!("unexpected id_scalar {other:?}"),
    }
}

fn sentinel_value(scalar: ScalarType, raw: u64) -> u64 {
    match scalar {
        ScalarType::U32 => raw & u64::from(u32::MAX),
        ScalarType::U64 => raw,
        other => panic!("unexpected scalar {other:?}"),
    }
}

fn host_compact_reference(flags: &[u32], tile_len: u64, prefix_offset: u64) -> Vec<u64> {
    let eff_len = (tile_len as usize).min(flags.len());
    flags[..eff_len]
        .iter()
        .enumerate()
        .filter(|&(_, &flag)| flag != 0)
        .map(|(i, _)| prefix_offset + i as u64)
        .collect()
}

fn invoke_clif_stage_status(
    stage: &KirLaneStage,
    buffers: &mut [(&str, Vec<u8>)],
    scalars: &[(&str, Vec<u8>)],
    scratches: &mut [(&str, Vec<u8>)],
    lane_end: u64,
) -> [u32; 4] {
    use radix_kir::param::BoundParam;
    use radix_kir::printer::BindingSource;

    let mut constants_storage: Vec<Vec<u8>> = stage
        .stage
        .bindings
        .iter()
        .filter_map(|b| match &b.source {
            BindingSource::Constants(block) => {
                let mut bytes = vec![0u8; block.size as usize];
                for entry in &block.entries {
                    let radix_kir::ConstantValue::Scalar { name, .. } = &entry.value else {
                        panic!("unexpected constant entry: {:?}", entry.value);
                    };
                    let (_, val) = scalars
                        .iter()
                        .find(|(s, _)| s == name)
                        .expect("bound scalar");
                    let start = entry.offset as usize;
                    bytes[start..start + val.len()].copy_from_slice(val);
                }
                Some(bytes)
            }
            _ => None,
        })
        .collect();

    let mut const_idx = 0usize;
    let rows: Vec<PackedArgRepr> = stage
        .stage
        .bindings
        .iter()
        .map(|b| match &b.source {
            BindingSource::Param(BoundParam::Buffer { name, .. }) => {
                let (_, bytes) = buffers
                    .iter_mut()
                    .find(|(n, _)| n == name)
                    .expect("bound buffer");
                PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: bytes.as_mut_ptr(),
                    len: bytes.len(),
                    element: 0,
                }
            }
            BindingSource::Scratch(name) => {
                let (_, bytes) = scratches
                    .iter_mut()
                    .find(|(n, _)| n == name)
                    .expect("bound scratch");
                PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: bytes.as_mut_ptr(),
                    len: bytes.len(),
                    element: 1,
                }
            }
            BindingSource::Constants(_) => {
                let bytes = &mut constants_storage[const_idx];
                const_idx += 1;
                PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 0,
                }
            }
            other => panic!("unexpected binding source: {other:?}"),
        })
        .collect();

    let mut status = [u32::MAX; 4];
    unsafe {
        (stage.entry())(0, lane_end, rows.as_ptr(), rows.len(), status.as_mut_ptr());
    }
    status
}

struct CompiledClifCompaction {
    stage0: KirLaneStage,
    stage1: KirLaneStage,
    stage2: KirLaneStage,
    layout: SpaceOptCompactLayout,
}

impl CompiledClifCompaction {
    fn compile(program: &Program, target: &Target, layout: SpaceOptCompactLayout) -> Self {
        Self {
            stage0: compile_lane_stage(program, target, 0).expect("compile local_scan"),
            stage1: compile_lane_stage(program, target, 1).expect("compile group_offsets"),
            stage2: compile_lane_stage(program, target, 2).expect("compile scatter"),
            layout,
        }
    }

    fn execute_into(
        &self,
        flags: &[u32],
        tile_len: u64,
        prefix_offset: u64,
        survivor_ids_bytes: &mut Vec<u8>,
        active_count_bytes: &mut Vec<u8>,
        scratches: &mut [(&str, Vec<u8>)],
    ) -> [u32; 4] {
        let mut buffers = vec![
            (self.layout.flags_input_name.as_str(), encode_u32s(flags)),
            (
                self.layout.survivor_ids_output_name.as_str(),
                std::mem::take(survivor_ids_bytes),
            ),
            (
                self.layout.active_count_output_name.as_str(),
                std::mem::take(active_count_bytes),
            ),
        ];
        let tile_len_bytes = encode_scalar(tile_len, self.layout.count_scalar);
        let prefix_offset_bytes = encode_scalar(prefix_offset, self.layout.id_scalar);
        let scalars = [
            (self.layout.tile_len_param.as_str(), tile_len_bytes),
            (
                self.layout.prefix_offset_param.as_str(),
                prefix_offset_bytes,
            ),
        ];

        let total_lanes = self.layout.num_groups * u64::from(self.layout.workgroup_x);
        let st0 =
            invoke_clif_stage_status(&self.stage0, &mut buffers, &scalars, scratches, total_lanes);
        assert_eq!(
            st0[abi::STATUS_KIND],
            abi::STATUS_OK,
            "local_scan faulted: {st0:?}"
        );

        let st1 = invoke_clif_stage_status(&self.stage1, &mut buffers, &scalars, scratches, 1);
        assert_eq!(
            st1[abi::STATUS_KIND],
            abi::STATUS_OK,
            "group_offsets faulted: {st1:?}"
        );

        let st2 =
            invoke_clif_stage_status(&self.stage2, &mut buffers, &scalars, scratches, total_lanes);

        *survivor_ids_bytes = std::mem::take(&mut buffers[1].1);
        *active_count_bytes = std::mem::take(&mut buffers[2].1);
        st2
    }
}

fn run_oracle_compaction(
    program: &Program,
    target: &Target,
    layout: &SpaceOptCompactLayout,
    flags: &[u32],
    tile_len: u64,
    prefix_offset: u64,
    legalized: bool,
) -> (Option<FaultKind>, u64, Vec<u64>) {
    let max_tile = layout.max_tile_len as usize;
    let id_sentinel = sentinel_value(layout.id_scalar, ID_SENTINEL);
    let init_ids = vec![id_sentinel; max_tile + GUARD_SLOTS];
    let init_count = vec![sentinel_value(layout.count_scalar, COUNT_SENTINEL)];

    let mut mem = Memory::new()
        .with_buffer(
            &layout.flags_input_name,
            Buffer::from_bytes(ScalarType::U32, encode_u32s(flags)),
        )
        .with_buffer(
            &layout.survivor_ids_output_name,
            Buffer::from_bytes(layout.id_scalar, encode_ids(&init_ids, layout.id_scalar)),
        )
        .with_buffer(
            &layout.active_count_output_name,
            Buffer::from_bytes(
                layout.count_scalar,
                encode_ids(&init_count, layout.count_scalar),
            ),
        )
        .with_scalar(&layout.tile_len_param, Value::Int(i128::from(tile_len)))
        .with_scalar(
            &layout.prefix_offset_param,
            Value::Int(i128::from(prefix_offset)),
        );

    let exec = if legalized {
        run_oracle_legalized(program, target, &mut mem).expect("oracle legalized run")
    } else {
        run_oracle(program, &mut mem).expect("oracle run")
    };
    let count = decode_ids(
        mem.buffers[&layout.active_count_output_name].bytes(),
        layout.count_scalar,
    )[0];
    let ids = decode_ids(
        mem.buffers[&layout.survivor_ids_output_name].bytes(),
        layout.id_scalar,
    );
    (exec.fault.map(|f| f.kind), count, ids)
}

fn verify_compaction_everywhere(
    flags: &[u32],
    tile_len: u64,
    prefix_offset: u64,
    wg_x_override: Option<u32>,
    count_scalar: ScalarType,
    id_scalar: ScalarType,
) {
    let max_tile_len = flags.len() as u64;
    let id_sentinel = sentinel_value(id_scalar, ID_SENTINEL);
    let expected = host_compact_reference(flags, tile_len, prefix_offset);
    let exp_count = expected.len() as u64;

    // 1. Metal target on KIR Oracle (exercises shared memory + convergent barriers when wg_x > 1).
    let metal = Target::metal();
    let mut metal_cfg = SpaceOptCompactConfig::new("compact_metal", max_tile_len, 1_048_576);
    metal_cfg.count_scalar = count_scalar;
    metal_cfg.id_scalar = id_scalar;
    metal_cfg.workgroup_x_override = wg_x_override;
    let (metal_prog, metal_layout) =
        build_survivor_compaction_program(&metal_cfg, &metal).expect("metal build");

    for legalized in [false, true] {
        let (fault, count, ids) = run_oracle_compaction(
            &metal_prog,
            &metal,
            &metal_layout,
            flags,
            tile_len,
            prefix_offset,
            legalized,
        );
        assert_eq!(fault, None);
        assert_eq!(count, exp_count);
        assert_eq!(&ids[..expected.len()], expected.as_slice());
        assert!(
            ids[expected.len()..].iter().all(|&v| v == id_sentinel),
            "destination/guard sentinel overwritten: {:?}",
            &ids[expected.len()..]
        );
    }

    // 2. Cranelift target on BOTH KIR Oracle AND compiled Cranelift CPU KIR.
    let clif = Target::cranelift();
    let mut clif_cfg = SpaceOptCompactConfig::new("compact_clif", max_tile_len, 1_048_576);
    clif_cfg.count_scalar = count_scalar;
    clif_cfg.id_scalar = id_scalar;
    clif_cfg.workgroup_x_override = wg_x_override;
    let (clif_prog, clif_layout) =
        build_survivor_compaction_program(&clif_cfg, &clif).expect("clif build");

    let (o_fault, o_count, o_ids) = run_oracle_compaction(
        &clif_prog,
        &clif,
        &clif_layout,
        flags,
        tile_len,
        prefix_offset,
        true,
    );
    assert_eq!(o_fault, None);
    assert_eq!(o_count, exp_count);
    assert_eq!(&o_ids[..expected.len()], expected.as_slice());
    assert!(o_ids[expected.len()..].iter().all(|&v| v == id_sentinel));

    let compiled = CompiledClifCompaction::compile(&clif_prog, &clif, clif_layout.clone());
    let mut ids_bytes = encode_ids(&vec![id_sentinel; flags.len() + GUARD_SLOTS], id_scalar);
    let mut count_bytes = encode_ids(
        &[sentinel_value(count_scalar, COUNT_SENTINEL)],
        count_scalar,
    );
    let mut scratches = [
        (
            clif_layout.local_offsets_scratch_name.as_str(),
            vec![0xAAu8; clif_layout.local_offsets_bytes as usize],
        ),
        (
            clif_layout.group_counts_scratch_name.as_str(),
            vec![0xBBu8; clif_layout.group_counts_bytes as usize],
        ),
        (
            clif_layout.group_offsets_scratch_name.as_str(),
            vec![0xCCu8; clif_layout.group_offsets_bytes as usize],
        ),
    ];
    let status = compiled.execute_into(
        flags,
        tile_len,
        prefix_offset,
        &mut ids_bytes,
        &mut count_bytes,
        &mut scratches,
    );
    assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
    let c_count = decode_ids(&count_bytes, count_scalar)[0];
    let c_ids = decode_ids(&ids_bytes, id_scalar);
    assert_eq!(c_count, exp_count);
    assert_eq!(&c_ids[..expected.len()], expected.as_slice());
    assert!(
        c_ids[expected.len()..].iter().all(|&v| v == id_sentinel),
        "CPU KIR overwrote trailing/guard slots: {:?}",
        &c_ids[expected.len()..]
    );
}

#[test]
fn space_opt_6_5_example_flags_offset_20_and_edge_tiles() {
    // Exact issue example: flags = [0, 1, 0, 1, 1, 0], prefix_offset = 20 -> [21, 23, 24].
    let example_flags = [0u32, 1, 0, 1, 1, 0];
    verify_compaction_everywhere(
        &example_flags,
        6,
        20,
        Some(4),
        ScalarType::U32,
        ScalarType::U64,
    );
    verify_compaction_everywhere(
        &example_flags,
        6,
        20,
        None,
        ScalarType::U64,
        ScalarType::U64,
    );

    // All-zero tile.
    let zero_flags = [0u32; 6];
    verify_compaction_everywhere(
        &zero_flags,
        6,
        20,
        Some(4),
        ScalarType::U32,
        ScalarType::U64,
    );

    // All-one tile.
    let one_flags = [1u32; 6];
    verify_compaction_everywhere(&one_flags, 6, 20, Some(4), ScalarType::U32, ScalarType::U64);

    // One-active-last-lane.
    let last_only = [0u32, 0, 0, 0, 0, 1];
    verify_compaction_everywhere(&last_only, 6, 20, Some(4), ScalarType::U32, ScalarType::U64);

    // Non-1 truthy flag values must count as active 1 (not adding flag magnitude to offsets).
    let truthy_flags = [0u32, 7, 0, 42, u32::MAX, 0];
    verify_compaction_everywhere(
        &truthy_flags,
        6,
        20,
        Some(4),
        ScalarType::U32,
        ScalarType::U64,
    );
}

#[test]
fn space_opt_6_5_uneven_multigroup_and_reuse_smaller_active_count() {
    // Uneven multi-group tile: max_tile_len = 19, wg_x = 4 (5 groups) and wg_x = 8 (3 groups).
    let flags_large: Vec<u32> = (0..19)
        .map(|i| if i % 3 != 0 { (i as u32) + 1 } else { 0 })
        .collect();
    for wg in [4u32, 8u32] {
        verify_compaction_everywhere(
            &flags_large,
            19,
            1_000,
            Some(wg),
            ScalarType::U32,
            ScalarType::U64,
        );
    }

    // Reuse the exact same compiled program & dirty output/scratch buffers across 4 calls:
    // 1) large active count -> 2) smaller active count -> 3) tile_len = 7 < 19 with 1s in 7..19
    // -> 4) tile_len = 0 with all 1s.
    let clif = Target::cranelift();
    let mut cfg = SpaceOptCompactConfig::new("reuse_clif", 19, 4096);
    cfg.workgroup_x_override = Some(4);
    let (program, layout) = build_survivor_compaction_program(&cfg, &clif).expect("build reuse");
    assert_eq!(layout.num_groups, 5);
    assert_eq!(layout.local_offsets_bytes, 19 * 4);
    assert_eq!(layout.group_counts_bytes, 5 * 4);
    assert_eq!(layout.group_offsets_bytes, 5 * 4);
    assert_eq!(layout.total_scratch_bytes, 19 * 4 + 5 * 4 + 5 * 4);

    let compiled = CompiledClifCompaction::compile(&program, &clif, layout.clone());
    let mut ids_bytes = encode_ids(&vec![ID_SENTINEL; 19 + GUARD_SLOTS], ScalarType::U64);
    let mut count_bytes = encode_ids(&[COUNT_SENTINEL], ScalarType::U32);
    let mut scratches = [
        (
            layout.local_offsets_scratch_name.as_str(),
            vec![0xFFu8; layout.local_offsets_bytes as usize],
        ),
        (
            layout.group_counts_scratch_name.as_str(),
            vec![0xEEu8; layout.group_counts_bytes as usize],
        ),
        (
            layout.group_offsets_scratch_name.as_str(),
            vec![0xDDu8; layout.group_offsets_bytes as usize],
        ),
    ];

    // Call 1: 12 active out of 19.
    let status1 = compiled.execute_into(
        &flags_large,
        19,
        500,
        &mut ids_bytes,
        &mut count_bytes,
        &mut scratches,
    );
    assert_eq!(status1[abi::STATUS_KIND], abi::STATUS_OK);
    let exp1 = host_compact_reference(&flags_large, 19, 500);
    assert_eq!(
        decode_ids(&count_bytes, ScalarType::U32)[0],
        exp1.len() as u64
    );
    let ids1 = decode_ids(&ids_bytes, ScalarType::U64);
    assert_eq!(&ids1[..exp1.len()], exp1.as_slice());
    assert!(ids1[19..].iter().all(|&v| v == ID_SENTINEL));

    // Call 2: smaller active count (3 active) reusing dirty buffers and scratches.
    let flags_small: Vec<u32> = (0..19)
        .map(|i| if matches!(i, 2 | 9 | 18) { 1 } else { 0 })
        .collect();
    let status2 = compiled.execute_into(
        &flags_small,
        19,
        900,
        &mut ids_bytes,
        &mut count_bytes,
        &mut scratches,
    );
    assert_eq!(status2[abi::STATUS_KIND], abi::STATUS_OK);
    assert_eq!(decode_ids(&count_bytes, ScalarType::U32)[0], 3);
    let ids2 = decode_ids(&ids_bytes, ScalarType::U64);
    assert_eq!(&ids2[..3], &[902, 909, 918]);
    // Untouched trailing destination slots 3..exp1.len() still hold Call 1 values (not overwritten
    // by Call 2!), and guard slots 19.. remain untouched.
    assert_eq!(&ids2[3..exp1.len()], &exp1[3..]);
    assert!(ids2[19..].iter().all(|&v| v == ID_SENTINEL));

    // Call 3: partial tile_len = 7 < max_tile_len = 19 even when flags[7..19] are all 1s.
    let mut flags_partial = vec![1u32; 19];
    flags_partial[0] = 0;
    flags_partial[3] = 0;
    flags_partial[5] = 0;
    let status3 = compiled.execute_into(
        &flags_partial,
        7,
        2_000,
        &mut ids_bytes,
        &mut count_bytes,
        &mut scratches,
    );
    assert_eq!(status3[abi::STATUS_KIND], abi::STATUS_OK);
    let exp3 = host_compact_reference(&flags_partial, 7, 2_000);
    assert_eq!(exp3, vec![2_001, 2_002, 2_004, 2_006]);
    assert_eq!(decode_ids(&count_bytes, ScalarType::U32)[0], 4);
    let ids3 = decode_ids(&ids_bytes, ScalarType::U64);
    assert_eq!(&ids3[..4], exp3.as_slice());
    assert!(ids3[19..].iter().all(|&v| v == ID_SENTINEL));

    // Call 4: empty tile_len = 0 even when all flags[0..19] are 1s -> active_count == 0, no IDs written.
    let all_ones = vec![1u32; 19];
    let before_ids4 = ids3.clone();
    let status4 = compiled.execute_into(
        &all_ones,
        0,
        3_000,
        &mut ids_bytes,
        &mut count_bytes,
        &mut scratches,
    );
    assert_eq!(status4[abi::STATUS_KIND], abi::STATUS_OK);
    assert_eq!(decode_ids(&count_bytes, ScalarType::U32)[0], 0);
    let ids4 = decode_ids(&ids_bytes, ScalarType::U64);
    assert_eq!(ids4, before_ids4);
}

#[test]
fn space_opt_6_5_wgsl_u32_and_prefix_offset_overflow_fault() {
    // 1. WGSL (!Feature::Int64) with U32 counter and U32 global IDs on Oracle + CPU KIR parity.
    let wgsl = Target::wgsl();
    let mut wgsl_cfg = SpaceOptCompactConfig::new("wgsl_compact", 11, 1024);
    wgsl_cfg.count_scalar = ScalarType::U32;
    wgsl_cfg.id_scalar = ScalarType::U32;
    wgsl_cfg.workgroup_x_override = Some(4);
    let (wgsl_prog, wgsl_layout) =
        build_survivor_compaction_program(&wgsl_cfg, &wgsl).expect("wgsl u32 build");
    assert_eq!(wgsl_layout.num_groups, 3);

    let flags = vec![1u32, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0];
    let expected = host_compact_reference(&flags, 11, 100);
    for legalized in [false, true] {
        let (fault, count, ids) =
            run_oracle_compaction(&wgsl_prog, &wgsl, &wgsl_layout, &flags, 11, 100, legalized);
        assert_eq!(fault, None);
        assert_eq!(count, expected.len() as u64);
        assert_eq!(&ids[..expected.len()], expected.as_slice());
        assert!(
            ids[expected.len()..]
                .iter()
                .all(|&v| v == sentinel_value(ScalarType::U32, ID_SENTINEL))
        );
    }
    verify_compaction_everywhere(&flags, 11, 100, Some(4), ScalarType::U32, ScalarType::U32);

    // 2. Runtime prefix_offset = u64::MAX - 2 with active lane at idx = 4 -> FATAL_ARITHMETIC fault!
    let overflow_flags = vec![0u32, 0, 1, 0, 1, 0];
    let safe_flags = vec![0u32, 0, 1, 0, 0, 0];
    let near_max = u64::MAX - 2;

    for target in [Target::metal(), Target::cranelift()] {
        let mut cfg = SpaceOptCompactConfig::new("overflow_check", 6, 4096);
        cfg.workgroup_x_override = Some(4);
        let (prog, layout) = build_survivor_compaction_program(&cfg, &target).expect("build");

        // Boundary fit: active idx = 2 => (u64::MAX - 2) + 2 == u64::MAX (succeeds, inactive idx = 4).
        let (safe_fault, safe_count, safe_ids) =
            run_oracle_compaction(&prog, &target, &layout, &safe_flags, 6, near_max, true);
        assert_eq!(safe_fault, None);
        assert_eq!(safe_count, 1);
        assert_eq!(safe_ids[0], u64::MAX);

        // Overflow at active idx = 4: (u64::MAX - 2) + 4 wraps -> must fault FATAL_ARITHMETIC!
        let (fault, _, _) =
            run_oracle_compaction(&prog, &target, &layout, &overflow_flags, 6, near_max, true);
        assert_eq!(
            fault,
            Some(FaultKind::Explicit {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            }),
            "expected FATAL_ARITHMETIC fault on {target:?}"
        );
    }

    let clif = Target::cranelift();
    let mut clif_cfg = SpaceOptCompactConfig::new("overflow_clif", 6, 4096);
    clif_cfg.workgroup_x_override = Some(4);
    let (clif_prog, clif_layout) =
        build_survivor_compaction_program(&clif_cfg, &clif).expect("clif build");
    let compiled = CompiledClifCompaction::compile(&clif_prog, &clif, clif_layout.clone());
    let mut ids_bytes = encode_ids(&vec![ID_SENTINEL; 6 + GUARD_SLOTS], ScalarType::U64);
    let mut count_bytes = encode_ids(&[COUNT_SENTINEL], ScalarType::U32);
    let mut scratches = [
        (
            clif_layout.local_offsets_scratch_name.as_str(),
            vec![0u8; clif_layout.local_offsets_bytes as usize],
        ),
        (
            clif_layout.group_counts_scratch_name.as_str(),
            vec![0u8; clif_layout.group_counts_bytes as usize],
        ),
        (
            clif_layout.group_offsets_scratch_name.as_str(),
            vec![0u8; clif_layout.group_offsets_bytes as usize],
        ),
    ];
    let st_fault = compiled.execute_into(
        &overflow_flags,
        6,
        near_max,
        &mut ids_bytes,
        &mut count_bytes,
        &mut scratches,
    );
    assert_eq!(st_fault[abi::STATUS_KIND], abi::STATUS_FATAL);
    assert_eq!(st_fault[abi::STATUS_DETAIL], abi::FATAL_ARITHMETIC);

    // 3. Degenerate wg_x = 1 single-lane workgroup compaction across Metal, WGSL, and Cranelift.
    verify_compaction_everywhere(&flags, 11, 42, Some(1), ScalarType::U32, ScalarType::U32);
    let mut wgsl_wg1 = wgsl_cfg;
    wgsl_wg1.workgroup_x_override = Some(1);
    let (wg1_prog, wg1_layout) =
        build_survivor_compaction_program(&wgsl_wg1, &wgsl).expect("wgsl wg1");
    assert_eq!(wg1_layout.workgroup_x, 1);
    assert_eq!(wg1_layout.num_groups, 11);
    assert_eq!(wg1_layout.shared_memory_bytes, 0);
    let (wg1_fault, wg1_count, wg1_ids) =
        run_oracle_compaction(&wg1_prog, &wgsl, &wg1_layout, &flags, 11, 42, true);
    assert_eq!(wg1_fault, None);
    let exp_wg1 = host_compact_reference(&flags, 11, 42);
    assert_eq!(wg1_count, exp_wg1.len() as u64);
    assert_eq!(&wg1_ids[..exp_wg1.len()], exp_wg1.as_slice());
}

#[test]
fn space_opt_6_5_validation_rejects_bad_widths_budget_and_names() {
    let metal = Target::metal();
    let wgsl = Target::wgsl();

    // 1. max_tile_len == 0
    let zero_tile = SpaceOptCompactConfig::new("bad", 0, 4096);
    assert!(matches!(
        build_survivor_compaction_stages(&zero_tile, &metal),
        Err(SpaceOptCompactError::InvalidMaxTileLen { max_tile_len: 0 })
    ));

    // 2. max_tile_len > u32::MAX (and > counter_limit)
    let over_u32 = SpaceOptCompactConfig::new("bad", u64::from(u32::MAX) + 1, u64::MAX);
    assert!(matches!(
        build_survivor_compaction_program(&over_u32, &metal),
        Err(SpaceOptCompactError::CounterLimitExceeded { .. })
    ));

    let mut over_u64 = SpaceOptCompactConfig::new("bad", u64::from(u32::MAX) + 1, u64::MAX);
    over_u64.count_scalar = ScalarType::U64;
    assert!(matches!(
        build_survivor_compaction_program(&over_u64, &metal),
        Err(SpaceOptCompactError::AddressLimitExceeded { .. })
    ));

    let mut over_limit = SpaceOptCompactConfig::new("bad", 17, 4096);
    over_limit.counter_limit = Some(16);
    assert!(matches!(
        build_survivor_compaction_program(&over_limit, &metal),
        Err(SpaceOptCompactError::CounterLimitExceeded {
            max_tile_len: 17,
            limit: 16
        })
    ));

    // 3. Reject non-integer / signed scalar types for count_scalar and id_scalar.
    for bad_count in [
        ScalarType::F32,
        ScalarType::F64,
        ScalarType::I32,
        ScalarType::I64,
        ScalarType::U8,
    ] {
        let mut cfg = SpaceOptCompactConfig::new("bad_count", 16, 4096);
        cfg.count_scalar = bad_count;
        assert!(matches!(
            build_survivor_compaction_program(&cfg, &metal),
            Err(SpaceOptCompactError::UnsupportedScalarType {
                role: "count_scalar",
                ..
            })
        ));
    }
    for bad_id in [
        ScalarType::F32,
        ScalarType::F64,
        ScalarType::I32,
        ScalarType::I64,
        ScalarType::U16,
    ] {
        let mut cfg = SpaceOptCompactConfig::new("bad_id", 16, 4096);
        cfg.id_scalar = bad_id;
        assert!(matches!(
            build_survivor_compaction_program(&cfg, &metal),
            Err(SpaceOptCompactError::UnsupportedScalarType {
                role: "id_scalar",
                ..
            })
        ));
    }

    // 4. Reject U64 on Target::wgsl() (!Feature::Int64).
    let wgsl_u64_id = SpaceOptCompactConfig::new("wgsl_u64_id", 16, 4096);
    assert!(matches!(
        build_survivor_compaction_program(&wgsl_u64_id, &wgsl),
        Err(SpaceOptCompactError::UnsupportedScalarType {
            role: "id_scalar",
            scalar: ScalarType::U64
        })
    ));
    let mut wgsl_u64_cnt = SpaceOptCompactConfig::new("wgsl_u64_cnt", 16, 4096);
    wgsl_u64_cnt.count_scalar = ScalarType::U64;
    wgsl_u64_cnt.id_scalar = ScalarType::U32;
    assert!(matches!(
        build_survivor_compaction_program(&wgsl_u64_cnt, &wgsl),
        Err(SpaceOptCompactError::UnsupportedScalarType {
            role: "count_scalar",
            scalar: ScalarType::U64
        })
    ));

    // 5. Reject tight max_scratch_bytes budget (1 byte below required).
    let mut exact_cfg = SpaceOptCompactConfig::new("tight", 300, 1240);
    exact_cfg.workgroup_x_override = Some(64);
    let (_, exact_layout) =
        build_survivor_compaction_program(&exact_cfg, &metal).expect("exact 1240");
    assert_eq!(exact_layout.total_scratch_bytes, 1240);
    let mut one_short = exact_cfg;
    one_short.max_scratch_bytes = 1239;
    assert!(matches!(
        build_survivor_compaction_program(&one_short, &metal),
        Err(SpaceOptCompactError::ScratchBudgetExceeded {
            required_bytes: 1240,
            budget_bytes: 1239
        })
    ));

    // 6. Reject bad workgroup_x (0, non-power-of-two, exceeds max_workgroup, exceeds shared_bytes).
    for bad_wg in [0u32, 3, 6, 2048] {
        let mut cfg = SpaceOptCompactConfig::new("bad_wg", 16, 4096);
        cfg.workgroup_x_override = Some(bad_wg);
        assert!(matches!(
            build_survivor_compaction_program(&cfg, &metal),
            Err(SpaceOptCompactError::InvalidWorkgroupOrGrid { .. })
        ));
    }
    let mut tight_shared_target = Target::metal();
    tight_shared_target.shared_bytes = 128;
    let mut too_much_shared = SpaceOptCompactConfig::new("bad_shared", 64, 4096);
    too_much_shared.count_scalar = ScalarType::U64;
    too_much_shared.workgroup_x_override = Some(32); // 32 * 8 = 256 > 128
    assert!(matches!(
        build_survivor_compaction_program(&too_much_shared, &tight_shared_target),
        Err(SpaceOptCompactError::InvalidWorkgroupOrGrid { .. })
    ));

    // 7. Reject empty or colliding names.
    let empty_prog = SpaceOptCompactConfig::new("", 16, 4096);
    assert!(matches!(
        build_survivor_compaction_program(&empty_prog, &metal),
        Err(SpaceOptCompactError::InvalidParameterName(_))
    ));

    let mut empty_buf = SpaceOptCompactConfig::new("bad_name", 16, 4096);
    empty_buf.flags_input_name = String::new();
    assert!(matches!(
        build_survivor_compaction_program(&empty_buf, &metal),
        Err(SpaceOptCompactError::InvalidParameterName(_))
    ));

    let mut collide = SpaceOptCompactConfig::new("collide", 16, 4096);
    collide.local_offsets_scratch_name = collide.survivor_ids_output_name.clone();
    assert!(matches!(
        build_survivor_compaction_program(&collide, &metal),
        Err(SpaceOptCompactError::InvalidParameterName(_))
    ));
}
