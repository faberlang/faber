//! Experimental factorization of a preflight-validated minimum of load sums.
//!
//! The caller proves the input envelope, integer arithmetic and output mapping. This
//! generator refuses any term that cannot be represented by the schedule interface.

use std::fmt::Write;

use radix_kir::ir::StorePolicy;
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, Place, ScalarType};

use super::recognize::Reduction;

#[derive(Default)]
struct Terms {
    outside: Vec<String>,
    shared: Vec<String>,
    inner_lane: Vec<String>,
}

fn load_index(expr: &Expr) -> Result<&Expr, String> {
    match expr {
        Expr::Convert {
            value,
            to: ScalarType::I64,
            policy: StorePolicy::Plain,
            ..
        } => load_index(value),
        Expr::Load {
            from: Place::Buffer { index, .. },
            width: AccessWidth::W1,
            ..
        } => Ok(index),
        _ => Err("schedule requires scalar i32 loads from t, optionally widened to i64".into()),
    }
}

fn sum(terms: &[String]) -> String {
    if terms.is_empty() {
        "0".into()
    } else {
        terms.join(" + ")
    }
}

// Remove multiset intersection, retaining duplicate terms and their multiplicity.
fn take_common(groups: &mut [Vec<String>]) -> Vec<String> {
    if groups.is_empty() {
        return Vec::new();
    }
    let candidates = groups[0].clone();
    let mut common = Vec::new();
    for term in candidates {
        if groups.iter().all(|group| group.contains(&term)) {
            for group in groups.iter_mut() {
                if let Some(pos) = group.iter().position(|item| item == &term) {
                    group.remove(pos);
                }
            }
            common.push(term);
        }
    }
    common
}

fn vector(groups: &[Vec<String>], start: usize) -> String {
    let last = groups.len() - 1;
    let lanes = (0..4)
        .map(|i| sum(&groups[(start + i).min(last)]))
        .collect::<Vec<_>>();
    format!("int4({})", lanes.join(", "))
}

/// Bounds established by the caller's runtime preflight.
pub struct ScheduleBounds {
    pub groups: u32,
    pub prefix_count: u32,
    pub prefix_max: u32,
    pub table_count: u32,
}

fn validate_shape(extent: u32, alternatives: usize) -> Result<(), String> {
    if extent == 0 || extent > 256 || alternatives == 0 || alternatives > 32 {
        return Err("schedule needs 1..=256 extent and 1..=32 alternatives".into());
    }
    Ok(())
}

/// Prove each index against the supplied envelope and generate an opt-in schedule.
///
/// The caller must independently validate the runtime envelope, buffer identity,
/// element types and aliasing, all value arithmetic and faults, effects of moving
/// loads, and the dispatch mapping. Dispatch 128 threads if paired, otherwise 256.
pub fn generate(r: &Reduction, bounds: &ScheduleBounds, paired: bool) -> Result<String, String> {
    generate_impl(r, bounds, paired, false, None)
}

/// Generate the paired producer preserving the original per-coordinate scratch output.
///
/// In addition to `generate`'s preflight, the caller must prove each tiled dynamic-start
/// index matches its globally bounded index, and validate the original producer ABI,
/// scratch extent, dispatch shape, and fault behavior. `bounds.groups` is the total
/// group count across the globally remapped repetitions. Dispatch 128 threads.
pub fn generate_producer(r: &Reduction, bounds: &ScheduleBounds) -> Result<String, String> {
    if bounds.groups == 0
        || u64::from(bounds.groups) * u64::from(r.extent) > u64::from(u32::MAX) + 1
    {
        return Err("producer scratch index exceeds u32 domain".into());
    }
    generate_impl(r, bounds, true, true, None)
}

/// Generate the paired full-output kernel after the caller has proved the
/// original combine stage and all producer preconditions.
pub fn generate_fused(
    r: &Reduction,
    bounds: &ScheduleBounds,
    tile_rows: u32,
) -> Result<String, String> {
    if tile_rows == 0
        || tile_rows > bounds.groups
        || bounds.groups % tile_rows != 0
        || tile_rows.checked_mul(r.extent).is_none()
    {
        return Err("invalid last-tile scratch geometry".into());
    }
    generate_impl(r, bounds, true, false, Some(tile_rows))
}

fn generate_impl(
    r: &Reduction,
    bounds: &ScheduleBounds,
    paired: bool,
    producer: bool,
    fused_rows: Option<u32>,
) -> Result<String, String> {
    validate_shape(r.extent, r.alternatives.len())?;
    let mut terms = Vec::with_capacity(r.alternatives.len());
    for alternative in &r.alternatives {
        let mut partition = Terms::default();
        for expr in alternative {
            let index = super::index::proven_index(
                load_index(expr)?,
                r.counter,
                r.extent,
                bounds.groups,
                bounds.prefix_count,
                bounds.prefix_max,
                bounds.table_count,
            )?;
            let load = format!("t[{}]", index.text);
            match (index.inner, index.lane) {
                (false, _) => partition.outside.push(load),
                (true, false) => partition.shared.push(load),
                (true, true) => partition.inner_lane.push(load),
            }
        }
        terms.push(partition);
    }
    let mut outside: Vec<_> = terms
        .iter_mut()
        .map(|term| std::mem::take(&mut term.outside))
        .collect();
    let mut shared: Vec<_> = terms
        .iter_mut()
        .map(|term| std::mem::take(&mut term.shared))
        .collect();
    let mut inner_lane: Vec<_> = terms
        .iter_mut()
        .map(|term| std::mem::take(&mut term.inner_lane))
        .collect();
    let common_outside = take_common(&mut outside);
    let common_shared = take_common(&mut shared);
    let common_inner_lane = take_common(&mut inner_lane);
    if inner_lane.iter().any(|terms| !terms.is_empty()) {
        return Err("lane-dependent inner loads differ across alternatives".into());
    }
    let chunks = r.alternatives.len().div_ceil(4);
    if paired {
        return generate_two(
            r.extent,
            &outside,
            &shared,
            &common_outside,
            &common_shared,
            &common_inner_lane,
            chunks,
            producer,
            fused_rows.map(|rows| (bounds.groups, rows)),
        );
    }
    let mut out = String::new();
    writeln!(out, "#include <metal_stdlib>\nusing namespace metal;\nkernel void candidate(device const int *t [[buffer(0)]], device const uchar *prefixes [[buffer(1)]], device int *out [[buffer(2)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint simd_group [[simdgroup_index_in_threadgroup]], uint simd_count [[simdgroups_per_threadgroup]]) {{").map_err(|e| e.to_string())?;
    writeln!(
        out,
        "  const uint start = 0;\n  const uint e = min(lane, {}u);",
        r.extent - 1
    )
    .map_err(|e| e.to_string())?;
    writeln!(out, "  const int common_left = {};", sum(&common_outside))
        .map_err(|e| e.to_string())?;
    for chunk in 0..chunks {
        writeln!(
            out,
            "  const int4 left{chunk} = {};",
            vector(&outside, chunk * 4)
        )
        .map_err(|e| e.to_string())?;
        writeln!(out, "  threadgroup int4 right{chunk}[256];").map_err(|e| e.to_string())?;
    }
    writeln!(
        out,
        "  {{ const uint f = e;\n    const int common_right = {};",
        sum(&common_shared)
    )
    .map_err(|e| e.to_string())?;
    for chunk in 0..chunks {
        writeln!(
            out,
            "    right{chunk}[lane] = {} + common_right;",
            vector(&shared, chunk * 4)
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(
        out,
        "  }}\n  threadgroup_barrier(mem_flags::mem_threadgroup);"
    )
    .map_err(|e| e.to_string())?;
    for chunk in 0..chunks {
        writeln!(out, "  int4 best{chunk} = int4(INT_MAX);").map_err(|e| e.to_string())?;
    }
    writeln!(
        out,
        "  #pragma unroll 2\n  for (uint f = 0; f < {}u; ++f) {{\n    int cost = {};",
        r.extent,
        sum(&common_inner_lane)
    )
    .map_err(|e| e.to_string())?;
    for chunk in 0..chunks {
        writeln!(
            out,
            "    best{chunk} = min(best{chunk}, right{chunk}[f] + cost);"
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(out, "  }}").map_err(|e| e.to_string())?;
    for chunk in 0..chunks {
        writeln!(out, "  best{chunk} += left{chunk};").map_err(|e| e.to_string())?;
    }
    writeln!(out, "  int4 best = best0;").map_err(|e| e.to_string())?;
    for chunk in 1..chunks {
        writeln!(out, "  best = min(best, best{chunk});").map_err(|e| e.to_string())?;
    }
    writeln!(out, "  int v = lane < {}u ? common_left + min(min(best.x, best.y), min(best.z, best.w)) : INT_MAX;\n  int reduced = simd_min(v);\n  threadgroup int scratch[256];\n  if (simd_is_first()) scratch[simd_group] = reduced;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (lane == 0) {{\n    int winner = INT_MAX;\n    for (uint i = 0; i < simd_count; ++i) winner = min(winner, scratch[i]);\n    out[group] = winner;\n  }}\n}}", r.extent).map_err(|e| e.to_string())?;
    Ok(out)
}

fn generate_two(
    extent: u32,
    outside: &[Vec<String>],
    shared: &[Vec<String>],
    common_outside: &[String],
    common_shared: &[String],
    common_inner_lane: &[String],
    chunks: usize,
    producer: bool,
    fused_tile: Option<(u32, u32)>,
) -> Result<String, String> {
    let mut out = String::new();
    if producer {
        writeln!(out, "#include <metal_stdlib>\nusing namespace metal;\nkernel void scheduled_producer(constant uint2 *k_stage [[buffer(0)]], device const int *t [[buffer(1)]], device const uchar *prefixes [[buffer(2)]], device int *out [[buffer(3)]], device atomic_uint *kir_fault [[buffer(4)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {{\n  const int start = *(constant int*)((constant uchar*)k_stage);\n  (void)kir_fault;\n  const uint e0 = min(lane, {}u), e1 = min(lane + 128u, {}u);", extent-1, extent-1).map_err(|e| e.to_string())?;
    } else if fused_tile.is_some() {
        writeln!(out, "#include <metal_stdlib>\nusing namespace metal;\nkernel void scheduled_fused(device const int *t [[buffer(0)]], device const uchar *prefixes [[buffer(1)]], device int *out [[buffer(2)]], device int *tile_scratch [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint simd_group [[simdgroup_index_in_threadgroup]], uint simd_count [[simdgroups_per_threadgroup]]) {{\n  const uint start = 0;\n  const uint e0 = min(lane, {}u), e1 = min(lane + 128u, {}u);", extent-1, extent-1).map_err(|e| e.to_string())?;
    } else {
        writeln!(out, "#include <metal_stdlib>\nusing namespace metal;\nkernel void candidate(device const int *t [[buffer(0)]], device const uchar *prefixes [[buffer(1)]], device int *out [[buffer(2)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint simd_group [[simdgroup_index_in_threadgroup]], uint simd_count [[simdgroups_per_threadgroup]]) {{\n  const uint start = 0;\n  const uint e0 = min(lane, {}u), e1 = min(lane + 128u, {}u);", extent-1, extent-1).map_err(|e| e.to_string())?;
    }
    for chunk in 0..chunks {
        writeln!(out, "  threadgroup int4 right{chunk}[256];").map_err(|e| e.to_string())?;
    }
    for i in 0..2 {
        writeln!(
            out,
            "  {{ const uint e = e{i}, f = e;\n    const int common_right = {};",
            sum(common_shared)
        )
        .map_err(|e| e.to_string())?;
        for chunk in 0..chunks {
            writeln!(
                out,
                "    right{chunk}[lane + {}u] = {} + common_right;",
                i * 128,
                vector(shared, chunk * 4)
            )
            .map_err(|e| e.to_string())?;
        }
        writeln!(out, "  }}").map_err(|e| e.to_string())?;
    }
    writeln!(out, "  threadgroup_barrier(mem_flags::mem_threadgroup);")
        .map_err(|e| e.to_string())?;
    for i in 0..2 {
        for chunk in 0..chunks {
            writeln!(out, "  int4 best{i}_{chunk} = int4(INT_MAX);").map_err(|e| e.to_string())?;
        }
    }
    writeln!(
        out,
        "  #pragma unroll 2\n  for (uint f = 0; f < {extent}u; ++f) {{"
    )
    .map_err(|e| e.to_string())?;
    for i in 0..2 {
        writeln!(
            out,
            "    {{ const uint e = e{i}; int cost = {};",
            sum(common_inner_lane)
        )
        .map_err(|e| e.to_string())?;
        for chunk in 0..chunks {
            writeln!(
                out,
                "      best{i}_{chunk} = min(best{i}_{chunk}, right{chunk}[f] + cost);"
            )
            .map_err(|e| e.to_string())?;
        }
        writeln!(out, "    }}").map_err(|e| e.to_string())?;
    }
    writeln!(out, "  }}").map_err(|e| e.to_string())?;
    if !producer {
        writeln!(out, "  int v = INT_MAX;").map_err(|e| e.to_string())?;
    }
    for i in 0..2 {
        writeln!(
            out,
            "  {{ const uint e = e{i}; const int common_left = {};",
            sum(common_outside)
        )
        .map_err(|e| e.to_string())?;
        for chunk in 0..chunks {
            writeln!(
                out,
                "    best{i}_{chunk} += {};",
                vector(outside, chunk * 4)
            )
            .map_err(|e| e.to_string())?;
        }
        writeln!(out, "    int4 best = best{i}_0;").map_err(|e| e.to_string())?;
        for chunk in 1..chunks {
            writeln!(out, "    best = min(best, best{i}_{chunk});").map_err(|e| e.to_string())?;
        }
        if producer {
            writeln!(out, "    if (lane + {}u < {extent}u) out[group * {extent}u + lane + {}u] = common_left + min(min(best.x, best.y), min(best.z, best.w));\n  }}", i*128, i*128).map_err(|e| e.to_string())?;
        } else if let Some((groups, rows)) = fused_tile {
            let first = groups - rows;
            writeln!(out, "    if (lane + {}u < {extent}u) {{\n      const int lane_value = common_left + min(min(best.x, best.y), min(best.z, best.w));\n      v = min(v, lane_value);\n      if (group >= {first}u && group < {groups}u) tile_scratch[(group - {first}u) * {extent}u + lane + {}u] = lane_value;\n    }}\n  }}", i*128, i*128).map_err(|e| e.to_string())?;
        } else {
            writeln!(out, "    if (lane + {}u < {extent}u) v = min(v, common_left + min(min(best.x, best.y), min(best.z, best.w)));\n  }}", i*128).map_err(|e| e.to_string())?;
        }
    }
    if producer {
        writeln!(out, "}}").map_err(|e| e.to_string())?;
    } else {
        writeln!(out, "  int reduced = simd_min(v);\n  threadgroup int scratch[128];\n  if (simd_is_first()) scratch[simd_group] = reduced;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (lane == 0) {{\n    int winner = INT_MAX;\n    for (uint i = 0; i < simd_count; ++i) winner = min(winner, scratch[i]);\n    out[group] = winner;\n  }}\n}}").map_err(|e| e.to_string())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use radix_kir::ir::Constant;
    use radix_kir::{AlignFact, VarId};

    fn terms(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn common_terms_preserve_multiplicity_and_permutation() {
        let mut groups = vec![terms(&["a", "a", "b"]), terms(&["b", "a", "c"])];
        assert_eq!(take_common(&mut groups), terms(&["a", "b"]));
        assert_eq!(groups, vec![terms(&["a"]), terms(&["c"])]);
    }

    #[test]
    fn vector_padding_repeats_last_actual_alternative() {
        let groups = vec![terms(&["a"]), terms(&["b"]), terms(&["c"])];
        assert_eq!(vector(&groups, 0), "int4(a, b, c, c)");
    }

    #[test]
    fn fused_entry_writes_last_tile_and_reduces_to_group_output() {
        let reduction = Reduction {
            counter: VarId(0),
            extent: 2,
            alternatives: vec![vec![Expr::Load {
                from: Place::Buffer {
                    param: "table".into(),
                    index: Box::new(Expr::u32(0)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            }]],
        };
        let bounds = ScheduleBounds {
            groups: 1,
            prefix_count: 1,
            prefix_max: 0,
            table_count: 1,
        };
        let source = generate_fused(&reduction, &bounds, 1).expect("bounded fused kernel");
        assert!(source.contains("kernel void scheduled_fused("));
        assert!(source.contains("t [[buffer(0)]]"));
        assert!(source.contains("prefixes [[buffer(1)]]"));
        assert!(source.contains("out [[buffer(2)]]"));
        assert!(source.contains("tile_scratch [[buffer(3)]]"));
        assert!(source.contains("group >= 0u && group < 1u"));
        assert!(source.contains("tile_scratch[(group - 0u) * 2u + lane + 0u] = lane_value"));
        assert!(source.contains("tile_scratch[(group - 0u) * 2u + lane + 128u] = lane_value"));
        assert!(source.contains("out[group] = winner"));
        let loop_position = source.find("for (uint f =").unwrap();
        let write_position = source.find("tile_scratch[(group -").unwrap();
        let reduce_position = source.find("simd_min(v)").unwrap();
        assert!(loop_position < write_position && write_position < reduce_position);
        assert!(generate_fused(&reduction, &bounds, 0).is_err());
        assert!(generate_fused(&reduction, &bounds, 2).is_err());
        let mut misaligned = bounds;
        misaligned.groups = 5;
        assert!(generate_fused(&reduction, &misaligned, 2).is_err());
    }

    #[test]
    fn invalid_extents_and_excess_alternatives_are_refused() {
        assert!(validate_shape(0, 1).is_err());
        assert!(validate_shape(257, 1).is_err());
        assert!(validate_shape(1, 0).is_err());
        assert!(validate_shape(1, 33).is_err());
        assert!(validate_shape(256, 32).is_ok());
    }

    #[test]
    fn non_load_term_is_refused_for_both_schedules() {
        let reduction = Reduction {
            counter: VarId(0),
            extent: 2,
            alternatives: vec![vec![Expr::Const(Constant::Int {
                ty: ScalarType::I32,
                value: 1,
            })]],
        };
        let bounds = ScheduleBounds {
            groups: 1,
            prefix_count: 1,
            prefix_max: 0,
            table_count: 1,
        };
        for paired in [false, true] {
            assert!(generate(&reduction, &bounds, paired).is_err());
        }
    }

    #[test]
    fn index_guard_applies_to_both_schedules() {
        let load = Expr::Load {
            from: Place::Buffer {
                param: "table".into(),
                index: Box::new(Expr::Const(Constant::Int {
                    ty: ScalarType::U32,
                    value: 1,
                })),
            },
            width: AccessWidth::W1,
            align: AlignFact::Element,
        };
        let reduction = Reduction {
            counter: VarId(0),
            extent: 2,
            alternatives: vec![vec![load]],
        };
        let mut bounds = ScheduleBounds {
            groups: 1,
            prefix_count: 1,
            prefix_max: 0,
            table_count: 1,
        };
        for paired in [false, true] {
            assert!(generate(&reduction, &bounds, paired).is_err());
        }
        bounds.table_count = 2;
        for paired in [false, true] {
            let result = generate(&reduction, &bounds, paired);
            assert!(result.is_ok(), "{result:?}");
        }
    }

    #[test]
    fn producer_keeps_stage_scalar_and_writes_each_coordinate() {
        let reduction = Reduction {
            counter: VarId(0),
            extent: 3,
            alternatives: vec![vec![Expr::Load {
                from: Place::Buffer {
                    param: "table".into(),
                    index: Box::new(Expr::ScalarOf("start".into())),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            }]],
        };
        let bounds = ScheduleBounds {
            groups: 4,
            prefix_count: 1,
            prefix_max: 0,
            table_count: 1,
        };
        let source = generate_producer(&reduction, &bounds).expect("bounded producer");
        assert!(source.contains("kernel void scheduled_producer("));
        assert!(source.contains("const int start = *(constant int*)((constant uchar*)k_stage)"));
        assert!(source.contains("t[start]"));
        assert!(source.contains("out[group * 3u + lane + 0u]"));
        assert!(source.contains("out[group * 3u + lane + 128u]"));
        assert!(!source.contains("simd_min"));
        assert!(!source.contains("out[group]"));
    }

    #[test]
    fn producer_rejects_scratch_address_overflow() {
        let reduction = Reduction {
            counter: VarId(0),
            extent: 3,
            alternatives: vec![vec![]],
        };
        let bounds = ScheduleBounds {
            groups: u32::MAX,
            prefix_count: 1,
            prefix_max: 0,
            table_count: 1,
        };
        assert!(generate_producer(&reduction, &bounds).is_err());
    }
}
