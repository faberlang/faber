use super::recognize::Plan;
use std::fmt::Write;

/// Refuse schedules whose addressing, packed scores, or group sums exceed u32.
pub fn generate(plans: &[Plan], threshold: u32) -> Result<String, String> {
    if plans.len() != 4 || threshold == 0 {
        return Err("four plans and a positive threshold are required".into());
    }
    let mut previous = 0;
    let first = &plans[0];
    for p in plans {
        if p.words != first.words
            || p.stride != first.stride
            || p.offsets != first.offsets
            || p.optional_count != first.optional_count
            || p.pack != first.pack
        {
            return Err("inconsistent input layout or packing between plans".into());
        }
        let w = u64::from(p.width);
        let rows = u64::from(p.rows);
        let words = u64::from(p.words);
        if w <= previous
            || w % 4 != 0
            || rows == 0
            || rows > w
            || p.max_base != p.width - p.rows
            || words == 0
        {
            return Err("invalid or unordered geometry".into());
        }
        previous = w;
        let total = w.checked_pow(4).ok_or("geometry overflow")?;
        let per_axis = w.checked_pow(3).ok_or("geometry overflow")? / 16;
        let tiles = rows.checked_mul(per_axis).ok_or("geometry overflow")?;
        if total > u64::from(u32::MAX) + 1 || tiles > (1 << 20) || tiles % 128 != 0 {
            return Err("geometry exceeds the bounded aligned dispatch".into());
        }
        let count = words.checked_mul(32).ok_or("count overflow")?;
        let packed = count
            .checked_mul(u64::from(p.pack))
            .and_then(|v| v.checked_add(count))
            .ok_or("packed score overflow")?;
        let sum = count.checked_mul(2048).ok_or("group sum overflow")?;
        let cross = count.checked_mul(count).ok_or("cross product overflow")?;
        if u64::from(p.pack) <= count
            || packed > u64::from(u32::MAX)
            || sum > u64::from(u32::MAX)
            || cross > u64::from(u32::MAX)
        {
            return Err("packed score or group sum overflows".into());
        }
        for (i, offset) in p.offsets.iter().enumerate() {
            let extent = if i == 4 {
                u64::from(p.optional_count)
            } else {
                w
            };
            if extent == 0 || u64::from(*offset) + extent > u64::from(p.stride) {
                return Err("feature slice exceeds stride".into());
            }
            let index = (words - 1) * u64::from(p.stride) + u64::from(*offset) + extent - 1;
            if index > u64::from(u32::MAX) {
                return Err("feature index overflows".into());
            }
        }
    }
    let mut out = String::from(
        r#"#include <metal_stdlib>
using namespace metal;
struct Row { uint support, hits, eligible, n, h, id; };
struct Geometry { uint width, offset, audit, selector; };
// Caller dispatches exactly rows*width^3/2048 groups of 128 threads.
// Offset is base*width^3/16; audit requires width^4 output elements.
kernel void scheduled_counts(device const uint *features [[buffer(0)]],
                             device const uint *event [[buffer(1)]],
                             device Row *output [[buffer(2)]],
                             device uint *audit [[buffer(3)]],
                             constant Geometry &g [[buffer(4)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 group_pos [[threadgroup_position_in_grid]],
                             uint3 thread_shape [[threads_per_threadgroup]]) {
    uint rows, max_base;
    switch (g.width) {
"#,
    );
    for p in plans {
        writeln!(
            out,
            "    case {}u: rows={}u; max_base={}u; break;",
            p.width, p.rows, p.max_base
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(out, r#"    default: return;
    }}
    const uint words = {words}u, stride = {stride}u, o0 = {o0}u, o1 = {o1}u, o2 = {o2}u, o3 = {o3}u, o4 = {o4}u, optional_count = {optional}u, pack = {pack}u;
    uint group = group_pos.x;
    uint w = g.width, axis_tiles = (w * w * w) / 16u;
    uint window = rows * axis_tiles;
    if (any(thread_shape != uint3(128u, 1u, 1u)) || group_pos.y != 0u || group_pos.z != 0u || g.audit > 1u || g.selector > optional_count ||
        g.offset % axis_tiles != 0u || g.offset / axis_tiles > max_base ||
        group >= window / 128u || group >= 8192u) return;
    uint tile = g.offset + group * 128u + tid;
    uint blocks = w / 4u;
    uint d0 = (tile % blocks) * 4u;
    uint c0 = ((tile / blocks) % blocks) * 4u;
    uint b = (tile / (blocks * blocks)) % w;
    uint a = tile / (blocks * blocks * w);
    uint4 ns[4] = {{uint4(0), uint4(0), uint4(0), uint4(0)}};
    uint4 hs[4] = {{uint4(0), uint4(0), uint4(0), uint4(0)}};
    for (uint k = 0; k < words; ++k) {{
        uint base = k * stride;
        uint common = features[base + o0 + a] & features[base + o1 + b];
        if (g.selector != optional_count) common &= features[base + o4 + g.selector];
        uint4 dv = uint4(features[base+o3+d0], features[base+o3+d0+1u],
                         features[base+o3+d0+2u], features[base+o3+d0+3u]);
        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {{
            uint4 mask = (common & features[base+o2+c0+c]) & dv;
            ns[c] += popcount(mask);
            hs[c] += popcount(mask & event[k]);
        }}
    }}
    uint support = 0u, hits = 0u, eligible = 0u, best_n = 0u, best_h = 0u, best_id = 0u;
    #pragma unroll
    for (uint c = 0; c < 4u; ++c) for (uint d = 0; d < 4u; ++d) {{
        uint n = ns[c][d], h = hs[c][d];
        uint id = ((a * w + b) * w + c0 + c) * w + d0 + d;
        if (g.audit == 1u) audit[id] = n * pack + h;
        support += n; hits += h;
        if (n >= {threshold}u) {{
            ++eligible;
            uint lhs = h * best_n, rhs = best_h * n;
            if (best_n == 0u || lhs > rhs || (lhs == rhs && (n > best_n || (n == best_n && id < best_id)))) {{ best_n=n; best_h=h; best_id=id; }}
        }}
    }}
    threadgroup Row partial[128];
    partial[tid] = Row{{support,hits,eligible,best_n,best_h,best_id}};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 64u; step != 0u; step >>= 1u) {{
        if (tid < step) {{
            Row left = partial[tid], right = partial[tid + step];
            left.support += right.support; left.hits += right.hits; left.eligible += right.eligible;
            uint lhs = right.h * left.n, rhs = left.h * right.n;
            if (right.n != 0u && (left.n == 0u || lhs > rhs || (lhs == rhs && (right.n > left.n || (right.n == left.n && right.id < left.id))))) {{
                left.n=right.n; left.h=right.h; left.id=right.id;
            }}
            partial[tid] = left;
        }}
        if (step > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (tid == 0u) output[group] = partial[0];
}}
"#, words=first.words, stride=first.stride, o0=first.offsets[0], o1=first.offsets[1], o2=first.offsets[2], o3=first.offsets[3], o4=first.offsets[4], optional=first.optional_count, pack=first.pack).map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(test)]
#[path = "generate_test.rs"]
mod tests;
