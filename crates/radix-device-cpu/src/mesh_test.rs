//! Real-compute multi-dimensional `DeviceMesh` invariance tests over private
//! `CpuRuntime` partitions.
//!
//! Validates that the degenerate `[1]` single-device default and 1D/2D/3D/4D
//! mesh splits (`[4]`, `[8]`, `[2, 2]`, `[2, 4]`, `[4, 2]`, `[2, 2, 2]`,
//! `[2, 4, 2]`, `[2, 2, 2, 2]`) execute real CPU kernels over private stores
//! and produce bit-exact numerical outputs, fault winners, and axis-by-axis
//! reductions.

use crate::{ClosureEngine, CpuRuntime, LaunchContext};
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::DeviceDiscoveryEntry;
use radix_device_core::mesh::DeviceMesh;
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use radix_device_core::runtime::{
    Arg, BindingWriteRange, DeviceRuntime, FAULT_RECORD_BYTES, InlineWord, LaunchGeometry,
    LaunchSpan, Layout, ModuleSource, SlabBinding, SlabReadWindow, SlabSpec, SpanFallback,
    UnitExtent, UnitWrite,
};
use radix_device_core::span::SpanningRuntime;
use std::num::NonZeroUsize;
use std::sync::Arc;

const MESH_SHAPES: [&str; 9] = [
    "1", "4", "8", "2x2", "2x4", "4x2", "2x2x2", "2x4x2", "2x2x2x2",
];

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("missing u32 at offset {offset}"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| "failed to decode u32".to_owned())?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| format!("missing u64 at offset {offset}"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| "failed to decode u64".to_owned())?;
    Ok(u64::from_le_bytes(arr))
}

fn read_f32(bytes: &[u8], elem: usize) -> Result<f32, String> {
    let at = elem * 4;
    let slice = bytes
        .get(at..at + 4)
        .ok_or_else(|| format!("missing f32 element {elem}"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| "failed to decode f32".to_owned())?;
    Ok(f32::from_le_bytes(arr))
}

fn read_i32(bytes: &[u8], elem: usize) -> Result<i32, String> {
    let at = elem * 4;
    let slice = bytes
        .get(at..at + 4)
        .ok_or_else(|| format!("missing i32 element {elem}"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| "failed to decode i32".to_owned())?;
    Ok(i32::from_le_bytes(arr))
}

/// 1D neighbor smoothing stencil over slab-addressed `f32` buffers:
/// `out[g] = 0.25 * u[clamp(g - 1)] + 0.5 * u[g] + 0.25 * u[clamp(g + 1)]`.
///
/// Arguments:
/// - `0`: input slab `u` (f32)
/// - `1`: output slab `out` (f32)
/// - `2`: inline `[first_lane: u32, end_lane: u32]`
/// - `3`: inline `[u_origin_elem: u64, u_stride: u64]`
/// - `4`: inline `[out_origin_elem: u64, out_stride: u64]`
/// - `5`: inline `[total_elements: u64]`
fn smooth_slab_kernel(ctx: &mut LaunchContext) -> Result<(), String> {
    let u = ctx.buffer(0)?;
    let range = ctx.bytes(2)?;
    let first = u64::from(read_u32(range, 0)?);
    let end = u64::from(read_u32(range, 4)?);
    let u_origin = read_u64(ctx.bytes(3)?, 0)?;
    let out_origin = read_u64(ctx.bytes(4)?, 0)?;
    let total = read_u64(ctx.bytes(5)?, 0)?;
    let mut updates: Vec<(usize, [u8; 4])> = Vec::new();
    for local in ctx.lanes() {
        let g = first + local;
        if g >= end || g >= total {
            continue;
        }
        let left_g = g.saturating_sub(1);
        let right_g = (g + 1).min(total - 1);
        let left = read_f32(u, usize::try_from(left_g - u_origin).map_err(|_| "left")?)?;
        let mid = read_f32(u, usize::try_from(g - u_origin).map_err(|_| "mid")?)?;
        let right = read_f32(u, usize::try_from(right_g - u_origin).map_err(|_| "right")?)?;
        let value = 0.25_f32 * left + 0.5_f32 * mid + 0.25_f32 * right;
        let out_slot = usize::try_from(g - out_origin).map_err(|_| "out")? * 4;
        updates.push((out_slot, value.to_le_bytes()));
    }
    for (slot, bytes) in updates {
        ctx.write(1, slot, &bytes)?;
    }
    Ok(())
}

/// Elementwise `out[g] = 2.5 * a[g] + b[g]` plus deterministic KIR fault record
/// injection on lanes `137` and `411` (lowest lane `137` must win across any mesh).
///
/// Arguments:
/// - `0`: `a` (f32 replica)
/// - `1`: `b` (f32 replica)
/// - `2`: `out` (f32 replica)
/// - `3`: `faults` (32-byte KIR fault record replica)
/// - `4`: inline `[first_lane: u32, end_lane: u32]`
fn add_and_fault_kernel(ctx: &mut LaunchContext) -> Result<(), String> {
    let a = ctx.buffer(0)?;
    let b = ctx.buffer(1)?;
    let range = ctx.bytes(4)?;
    let first = u64::from(read_u32(range, 0)?);
    let end = u64::from(read_u32(range, 4)?);
    // Model per-partition atomic-min fault recording: only the lowest faulting lane
    // inside this partition's `[first, end)` share claims the partition's fault slot,
    // while different partitions independently record their own lowest lane for
    // `SpanningRuntime::combine_lowest_lane` to reduce across the mesh.
    let partition_fault_winner = [137u64, 411u64]
        .into_iter()
        .filter(|&lane| first <= lane && lane < end)
        .min();
    let mut updates: Vec<(usize, [u8; 4])> = Vec::new();
    let mut winning_fault: Option<u64> = None;
    for local in ctx.lanes() {
        let g = first + local;
        if g >= end {
            continue;
        }
        let idx = usize::try_from(g).map_err(|_| "idx")?;
        let av = read_f32(a, idx)?;
        let bv = read_f32(b, idx)?;
        let val = 2.5_f32 * av + bv;
        updates.push((idx * 4, val.to_le_bytes()));
        if partition_fault_winner == Some(g) {
            winning_fault = Some(g);
        }
    }
    for (slot, bytes) in updates {
        ctx.write(2, slot, &bytes)?;
    }
    if let Some(lane) = winning_fault {
        let mut record = [0u8; FAULT_RECORD_BYTES as usize];
        record[0..4].copy_from_slice(&42u32.to_le_bytes());
        // KIR lane word is 1-indexed (0 means no fault).
        record[8..16].copy_from_slice(&(lane + 1).to_le_bytes());
        record[16..24].copy_from_slice(&(lane * 10).to_le_bytes());
        ctx.write(3, 0, &record)?;
    }
    Ok(())
}

/// Exact `i64` sum of all `i32` elements owned by a partition's `[first, end)` share,
/// written into `partial[0..8]` on that partition's local store.
fn local_partial_sum_kernel(ctx: &mut LaunchContext) -> Result<(), String> {
    if ctx.chunk_index() != 0 {
        return Ok(());
    }
    let data = ctx.buffer(0)?;
    let range = ctx.bytes(2)?;
    let first = u64::from(read_u32(range, 0)?);
    let end = u64::from(read_u32(range, 4)?);
    let mut sum = 0i64;
    for g in first..end {
        let idx = usize::try_from(g).map_err(|_| "idx")?;
        sum += i64::from(read_i32(data, idx)?);
    }
    ctx.write(1, 0, &sum.to_le_bytes())
}

/// Workgroup-split reduction stage 1: each workgroup `w` in `[first_wg, end_wg)` sums its
/// contiguous `block_size`-element tile of `data` into `partials[w]`.
fn workgroup_sum_stage1_kernel(ctx: &mut LaunchContext) -> Result<(), String> {
    let data = ctx.buffer(0)?;
    let range = ctx.bytes(2)?;
    let first_wg = u64::from(read_u32(range, 0)?);
    let end_wg = u64::from(read_u32(range, 4)?);
    let total = read_u64(ctx.bytes(3)?, 0)?;
    let tile = read_u64(ctx.bytes(4)?, 0)?;
    let mut updates = Vec::new();
    for local in ctx.lanes() {
        if local % tile != 0 {
            continue;
        }
        let wg = first_wg + local / tile;
        if wg >= end_wg {
            continue;
        }
        let start = wg * tile;
        let stop = (start + tile).min(total);
        let mut sum = 0i64;
        for idx in start..stop {
            sum += i64::from(read_i32(data, usize::try_from(idx).map_err(|_| "idx")?)?);
        }
        updates.push((
            usize::try_from(wg).map_err(|_| "wg")? * 8,
            sum.to_le_bytes(),
        ));
    }
    for (slot, bytes) in updates {
        ctx.write(1, slot, &bytes)?;
    }
    Ok(())
}

/// Replicated reduction stage 2: sums all `num_groups` `i64` partials into `result[0..8]`.
fn workgroup_sum_stage2_kernel(ctx: &mut LaunchContext) -> Result<(), String> {
    if ctx.chunk_index() != 0 {
        return Ok(());
    }
    let partials = ctx.buffer(0)?;
    let num_groups = read_u64(ctx.bytes(2)?, 0)?;
    let mut total = 0i64;
    for wg in 0..num_groups {
        let off = usize::try_from(wg).map_err(|_| "wg")? * 8;
        let bytes: [u8; 8] = partials
            .get(off..off + 8)
            .ok_or_else(|| "missing partial".to_owned())?
            .try_into()
            .map_err(|_| "decode i64".to_owned())?;
        total += i64::from_le_bytes(bytes);
    }
    ctx.write(1, 0, &total.to_le_bytes())
}

/// First-partition fallback kernel: adds `delta` to `buf[0..4]` on partition 0 only.
fn first_bump_kernel(ctx: &mut LaunchContext) -> Result<(), String> {
    if ctx.chunk_index() != 0 {
        return Ok(());
    }
    let buf = ctx.buffer(0)?;
    let delta = read_u32(ctx.bytes(1)?, 0)?;
    let current = read_u32(buf, 0)?;
    ctx.write(0, 0, &(current.wrapping_add(delta)).to_le_bytes())
}

fn make_engine() -> Arc<ClosureEngine> {
    Arc::new(
        ClosureEngine::new()
            .with_kernel("smooth_slab", smooth_slab_kernel)
            .with_kernel("add_and_fault", add_and_fault_kernel)
            .with_kernel("local_partial_sum", local_partial_sum_kernel)
            .with_kernel("workgroup_sum_stage1", workgroup_sum_stage1_kernel)
            .with_kernel("workgroup_sum_stage2", workgroup_sum_stage2_kernel)
            .with_kernel("first_bump", first_bump_kernel),
    )
}

fn discovered_cpu(rt: &mut CpuRuntime) -> DeviceDiscoveryEntry {
    rt.discover()
        .expect("discover CPU")
        .devices()
        .values()
        .next()
        .cloned()
        .expect("discovered CPU entry")
}

fn make_cpu_vdev(entry: &DeviceDiscoveryEntry, index: u32, budget_bytes: u64) -> VirtualDevice {
    VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(u64::from(index)),
        DeviceClass::Cpu,
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities.clone(),
        MemoryBudget::new(budget_bytes),
        SafePhysicalLimit::new(budget_bytes),
    )
    .expect("virtual CPU device")
}

fn open_direct_single_cpu(engine: Arc<ClosureEngine>) -> CpuRuntime {
    let mut rt = CpuRuntime::new(engine, NonZeroUsize::new(2).unwrap());
    let entry = discovered_cpu(&mut rt);
    rt.open_partition(&make_cpu_vdev(&entry, 0, 16 << 20))
        .expect("open direct single CPU");
    rt
}

fn open_mesh_cpu(mesh: DeviceMesh, engine: Arc<ClosureEngine>) -> SpanningRuntime {
    let count = mesh.total_partitions();
    let workers_per_part = NonZeroUsize::new(1).unwrap();
    let mut children: Vec<Box<dyn DeviceRuntime>> = Vec::with_capacity(count);
    let mut vdevs = Vec::with_capacity(count);
    for idx in 0..count {
        let mut cpu = CpuRuntime::new(engine.clone(), workers_per_part);
        let entry = discovered_cpu(&mut cpu);
        children.push(Box::new(cpu));
        vdevs.push(make_cpu_vdev(&entry, u32::try_from(idx).unwrap(), 16 << 20));
    }
    let mut rt = SpanningRuntime::from_mesh(mesh, children, None).expect("from_mesh");
    rt.open_partitions(&vdevs).expect("open_partitions");
    rt
}

fn encode_f32s(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn slab_halo_stencil_matches_single_cpu_baseline_across_1d_2d_3d_4d_meshes() {
    const N: usize = 512;
    const STEPS: usize = 4;
    let total_bytes = (N * 4) as u64;
    let initial: Vec<f32> = (0..N)
        .map(|i| ((i as f32) * 0.125_f32).sin() * 10.0_f32 + (i as f32) * 0.03125_f32)
        .collect();
    let initial_bytes = encode_f32s(&initial);
    let source = ModuleSource::new(Vec::new(), vec!["smooth_slab".to_owned()]);
    let n_bytes = (N as u64).to_le_bytes();
    let zero_origin = [0u8; 16];
    let full_range = {
        let mut r = [0u8; 8];
        r[0..4].copy_from_slice(&0u32.to_le_bytes());
        r[4..8].copy_from_slice(&(N as u32).to_le_bytes());
        r
    };
    let geom = LaunchGeometry::new([(N / 32) as u32, 1, 1], [32, 1, 1]);

    // 1. Direct unspanned single CpuRuntime baseline (no SpanningRuntime wrapper at all).
    let engine = make_engine();
    let mut direct = open_direct_single_cpu(engine.clone());
    let direct_mod = direct.compile(&source).expect("compile direct");
    let mut direct_a = direct.alloc_zeroed(total_bytes).expect("alloc a");
    let mut direct_b = direct.alloc_zeroed(total_bytes).expect("alloc b");
    direct
        .write(direct_a.clone(), 0, &initial_bytes)
        .expect("write initial");
    for _ in 0..STEPS {
        let args = [
            Arg::Buffer {
                id: direct_a.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: direct_b.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Bytes(&full_range),
            Arg::Bytes(&zero_origin),
            Arg::Bytes(&zero_origin),
            Arg::Bytes(&n_bytes),
        ];
        direct
            .launch(direct_mod, "smooth_slab", &args, geom)
            .expect("launch direct");
        std::mem::swap(&mut direct_a, &mut direct_b);
    }
    let golden = decode_f32s(&direct.read(direct_a.clone(), 0, total_bytes).expect("read"));
    direct.release(direct_a).unwrap();
    direct.release(direct_b).unwrap();

    // 2. Run across [1] and 1D/2D/3D/4D mesh shapes over private CpuRuntime partitions.
    let slab_layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 4,
    });
    for spec in MESH_SHAPES {
        let mesh = DeviceMesh::parse(spec).unwrap();
        let is_single = mesh.is_single();
        let mut rt = open_mesh_cpu(mesh.clone(), engine.clone());
        assert_eq!(rt.mesh(), Some(&mesh));
        let module = rt.compile(&source).expect("compile mesh");
        let mut buf_a = if is_single {
            rt.alloc_zeroed(total_bytes).expect("alloc single a")
        } else {
            rt.alloc_laid_out_zeroed(total_bytes, &slab_layout)
                .expect("alloc slab a")
        };
        let mut buf_b = if is_single {
            rt.alloc_zeroed(total_bytes).expect("alloc single b")
        } else {
            rt.alloc_laid_out_zeroed(total_bytes, &slab_layout)
                .expect("alloc slab b")
        };
        rt.write(buf_a.clone(), 0, &initial_bytes)
            .expect("write slab");
        let span = LaunchSpan::Split {
            lane_range_arg: InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            lanes: N as u64,
            own_writes: vec![UnitWrite {
                argument: 1,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: Vec::new(),
            fault_records: Vec::new(),
            slab_bindings: vec![
                SlabBinding {
                    argument: 0,
                    origin_argument: InlineWord {
                        argument: 3,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: Some(SlabReadWindow::LocalHalo {
                        bytes_per_unit: 4,
                        before_bytes: 4,
                        after_bytes: 4,
                        align_units: 1,
                    }),
                },
                SlabBinding {
                    argument: 1,
                    origin_argument: InlineWord {
                        argument: 4,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                },
            ],
        };
        for _ in 0..STEPS {
            let args = [
                Arg::Buffer {
                    id: buf_a.id,
                    offset_bytes: 0,
                    span_bytes: total_bytes,
                },
                Arg::Buffer {
                    id: buf_b.id,
                    offset_bytes: 0,
                    span_bytes: total_bytes,
                },
                Arg::Bytes(&full_range),
                Arg::Bytes(&zero_origin),
                Arg::Bytes(&zero_origin),
                Arg::Bytes(&n_bytes),
            ];
            if is_single {
                rt.launch(module, "smooth_slab", &args, geom)
                    .expect("launch single mesh");
            } else {
                rt.launch_spanned(module, "smooth_slab", &args, geom, &span)
                    .expect("launch spanned mesh");
            }
            std::mem::swap(&mut buf_a, &mut buf_b);
        }
        let actual = decode_f32s(&rt.read(buf_a.clone(), 0, total_bytes).expect("read mesh"));
        assert_eq!(actual.len(), golden.len());
        for (idx, (&got, &exp)) in actual.iter().zip(&golden).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "mesh `{spec}` diverged from direct [1] golden at element {idx}: got={got}, exp={exp}"
            );
        }
        let stats = rt.stats().span.expect("span stats");
        if is_single {
            assert_eq!(stats.transfers, 0, "[1] mesh must move zero bytes");
            assert_eq!(stats.moved_bytes, 0);
        } else {
            assert!(
                stats.transfers > 0,
                "multi-partition mesh `{spec}` must perform halo exchanges"
            );
        }
        rt.release(buf_a).unwrap();
        rt.release(buf_b).unwrap();
    }
}

#[test]
fn split_elementwise_and_fault_combine_are_invariant_across_mesh_shapes() {
    const N: usize = 512;
    let total_bytes = (N * 4) as u64;
    let a_vals: Vec<f32> = (0..N).map(|i| (i as f32) * 0.5_f32 - 12.0_f32).collect();
    let b_vals: Vec<f32> = (0..N).map(|i| ((i * 7) % 19) as f32 * 0.25_f32).collect();
    let a_bytes = encode_f32s(&a_vals);
    let b_bytes = encode_f32s(&b_vals);
    let expected: Vec<f32> = a_vals
        .iter()
        .zip(&b_vals)
        .map(|(&a, &b)| 2.5_f32 * a + b)
        .collect();
    let full_range = {
        let mut r = [0u8; 8];
        r[0..4].copy_from_slice(&0u32.to_le_bytes());
        r[4..8].copy_from_slice(&(N as u32).to_le_bytes());
        r
    };
    let geom = LaunchGeometry::new([(N / 32) as u32, 1, 1], [32, 1, 1]);
    let source = ModuleSource::new(Vec::new(), vec!["add_and_fault".to_owned()]);
    let engine = make_engine();

    for spec in MESH_SHAPES {
        let mesh = DeviceMesh::parse(spec).unwrap();
        let mut rt = open_mesh_cpu(mesh, engine.clone());
        let module = rt.compile(&source).expect("compile");
        let buf_a = rt.alloc_zeroed(total_bytes).unwrap();
        let buf_b = rt.alloc_zeroed(total_bytes).unwrap();
        let buf_out = rt.alloc_zeroed(total_bytes).unwrap();
        let buf_fault = rt.alloc_zeroed(FAULT_RECORD_BYTES).unwrap();
        rt.write(buf_a.clone(), 0, &a_bytes).unwrap();
        rt.write(buf_b.clone(), 0, &b_bytes).unwrap();
        let args = [
            Arg::Buffer {
                id: buf_a.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: buf_b.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: buf_out.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: buf_fault.id,
                offset_bytes: 0,
                span_bytes: FAULT_RECORD_BYTES,
            },
            Arg::Bytes(&full_range),
        ];
        let span = LaunchSpan::Split {
            lane_range_arg: InlineWord {
                argument: 4,
                offset_bytes: 0,
            },
            lanes: N as u64,
            own_writes: vec![UnitWrite {
                argument: 2,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: Vec::new(),
            fault_records: vec![3],
            slab_bindings: Vec::new(),
        };
        if rt.mesh().unwrap().is_single() {
            rt.launch(module, "add_and_fault", &args, geom).unwrap();
        } else {
            rt.launch_spanned(module, "add_and_fault", &args, geom, &span)
                .unwrap();
        }
        let got_out = decode_f32s(&rt.read(buf_out.clone(), 0, total_bytes).unwrap());
        for (idx, (&got, &exp)) in got_out.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "mesh `{spec}` elementwise mismatch at {idx}"
            );
        }
        let fault = rt.read(buf_fault.clone(), 0, FAULT_RECORD_BYTES).unwrap();
        assert_eq!(
            u32::from_le_bytes(fault[0..4].try_into().unwrap()),
            42,
            "mesh `{spec}` fault code mismatch"
        );
        assert_eq!(
            u64::from_le_bytes(fault[8..16].try_into().unwrap()),
            138, // 1-indexed winning lane 137
            "mesh `{spec}` lowest faulting lane must win across all partitions"
        );
        assert_eq!(
            u64::from_le_bytes(fault[16..24].try_into().unwrap()),
            1370,
            "mesh `{spec}` fault detail must belong to winning lane 137"
        );
        rt.release(buf_a).unwrap();
        rt.release(buf_b).unwrap();
        rt.release(buf_out).unwrap();
        rt.release(buf_fault).unwrap();
    }
}

#[test]
fn axis_by_axis_mesh_reduction_matches_direct_single_cpu_sum() {
    const N: usize = 512;
    let total_bytes = (N * 4) as u64;
    let inputs: Vec<i32> = (0..N).map(|i| ((i as i32 * 37) % 1009) - 500).collect();
    let expected_sum: i64 = inputs.iter().map(|&v| i64::from(v)).sum();
    let mut input_bytes = Vec::with_capacity(N * 4);
    for &v in &inputs {
        input_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let source = ModuleSource::new(Vec::new(), vec!["local_partial_sum".to_owned()]);
    let engine = make_engine();

    for spec in MESH_SHAPES {
        let mesh = DeviceMesh::parse(spec).unwrap();
        let count = mesh.total_partitions();
        // Run each leaf partition's real CpuRuntime on its recursive mesh lane share.
        let mut leaf_partials = Vec::with_capacity(count);
        let mut cursor = 0u64;
        for rank in 0..count {
            let share = (N as u64) / (count as u64)
                + u64::from((rank as u64) < (N as u64) % (count as u64));
            let first = cursor;
            let end = cursor + share;
            cursor = end;

            let mut cpu = CpuRuntime::new(engine.clone(), NonZeroUsize::new(1).unwrap());
            let entry = discovered_cpu(&mut cpu);
            cpu.open_partition(&make_cpu_vdev(
                &entry,
                u32::try_from(rank).unwrap(),
                16 << 20,
            ))
            .unwrap();
            let module = cpu.compile(&source).unwrap();
            let buf_in = cpu.alloc_zeroed(total_bytes).unwrap();
            let buf_out = cpu.alloc_zeroed(8).unwrap();
            cpu.write(buf_in.clone(), 0, &input_bytes).unwrap();
            let mut range = [0u8; 8];
            range[0..4].copy_from_slice(&(first as u32).to_le_bytes());
            range[4..8].copy_from_slice(&(end as u32).to_le_bytes());
            let args = [
                Arg::Buffer {
                    id: buf_in.id,
                    offset_bytes: 0,
                    span_bytes: total_bytes,
                },
                Arg::Buffer {
                    id: buf_out.id,
                    offset_bytes: 0,
                    span_bytes: 8,
                },
                Arg::Bytes(&range),
            ];
            cpu.launch(
                module,
                "local_partial_sum",
                &args,
                LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            )
            .unwrap();
            let bytes = cpu.read(buf_out.clone(), 0, 8).unwrap();
            leaf_partials.push(i64::from_le_bytes(bytes.try_into().unwrap()));
            cpu.release(buf_in).unwrap();
            cpu.release(buf_out).unwrap();
        }

        // Reduce strictly one mesh axis at a time from innermost (rank-1) to outermost (0)
        // using `DeviceMesh::axis_groups` and verify exact agreement with the [1] baseline.
        let mut values = leaf_partials;
        let mut active_mesh = mesh.clone();
        loop {
            let last_axis = active_mesh.rank() - 1;
            let groups = active_mesh.axis_groups(last_axis).unwrap();
            let reduced: Vec<i64> = groups
                .iter()
                .map(|group| group.members().iter().map(|&idx| values[idx]).sum())
                .collect();
            values = reduced;
            if active_mesh.rank() == 1 {
                break;
            }
            let remaining_axes = active_mesh.axes()[..last_axis].to_vec();
            active_mesh = DeviceMesh::new(remaining_axes).unwrap();
        }
        assert_eq!(values.len(), 1);
        assert_eq!(
            values[0], expected_sum,
            "axis-by-axis mesh reduction mismatch for `{spec}`"
        );
    }
}

/// Recursively construct a true nested tree of `SpanningRuntime::from_nested_mesh`
/// over private `CpuRuntime` leaves, matching arbitrary mesh rank (2D, 3D, 4D, ...).
fn build_recursive_mesh_cpu(
    mesh: &DeviceMesh,
    engine: &Arc<ClosureEngine>,
    vdevs: &mut Vec<VirtualDevice>,
    next_index: &mut u32,
) -> SpanningRuntime {
    let workers_per_part = NonZeroUsize::new(1).unwrap();
    match mesh.split_outer() {
        None => {
            let count = mesh.total_partitions();
            let mut children: Vec<Box<dyn DeviceRuntime>> = Vec::with_capacity(count);
            for _ in 0..count {
                let mut cpu = CpuRuntime::new(engine.clone(), workers_per_part);
                let entry = discovered_cpu(&mut cpu);
                children.push(Box::new(cpu));
                vdevs.push(make_cpu_vdev(&entry, *next_index, 16 << 20));
                *next_index += 1;
            }
            SpanningRuntime::from_mesh(mesh.clone(), children, None).expect("leaf from_mesh")
        }
        Some((outer, inner)) => {
            let outer_size = usize::try_from(outer.size()).unwrap();
            let mut children: Vec<Box<dyn DeviceRuntime>> = Vec::with_capacity(outer_size);
            for _ in 0..outer_size {
                let child = build_recursive_mesh_cpu(&inner, engine, vdevs, next_index);
                children.push(Box::new(child));
            }
            SpanningRuntime::from_nested_mesh(mesh.clone(), children, None)
                .expect("from_nested_mesh")
        }
    }
}

fn open_recursive_mesh_cpu(mesh: DeviceMesh, engine: Arc<ClosureEngine>) -> SpanningRuntime {
    let mut vdevs = Vec::with_capacity(mesh.total_partitions());
    let mut next_index = 0u32;
    let mut root = build_recursive_mesh_cpu(&mesh, &engine, &mut vdevs, &mut next_index);
    assert_eq!(vdevs.len(), mesh.total_partitions());
    root.open_partitions(&vdevs)
        .expect("open recursive nested partitions");
    root
}

const RECURSIVE_MESH_SHAPES: [&str; 6] = ["2x2", "2x4", "4x2", "2x2x2", "3x2x2", "2x2x2x2"];

#[test]
fn recursive_nested_mesh_slab_halo_matches_single_cpu_for_even_and_uneven_sizes() {
    let engine = make_engine();
    let source = ModuleSource::new(Vec::new(), vec!["smooth_slab".to_owned()]);
    let slab_layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 4,
    });

    // Test both power-of-two (512) and uneven non-divisible (517) element counts.
    for n in [512usize, 517usize] {
        const STEPS: usize = 4;
        let total_bytes = (n * 4) as u64;
        let initial: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.125_f32).sin() * 10.0_f32 + (i as f32) * 0.03125_f32)
            .collect();
        let initial_bytes = encode_f32s(&initial);
        let n_bytes = (n as u64).to_le_bytes();
        let zero_origin = [0u8; 16];
        let full_range = {
            let mut r = [0u8; 8];
            r[0..4].copy_from_slice(&0u32.to_le_bytes());
            r[4..8].copy_from_slice(&(n as u32).to_le_bytes());
            r
        };
        let geom = LaunchGeometry::new([n.div_ceil(32) as u32, 1, 1], [32, 1, 1]);

        let mut direct = open_direct_single_cpu(engine.clone());
        let direct_mod = direct.compile(&source).unwrap();
        let mut da = direct.alloc_zeroed(total_bytes).unwrap();
        let mut db = direct.alloc_zeroed(total_bytes).unwrap();
        direct.write(da.clone(), 0, &initial_bytes).unwrap();
        for _ in 0..STEPS {
            let args = [
                Arg::Buffer {
                    id: da.id,
                    offset_bytes: 0,
                    span_bytes: total_bytes,
                },
                Arg::Buffer {
                    id: db.id,
                    offset_bytes: 0,
                    span_bytes: total_bytes,
                },
                Arg::Bytes(&full_range),
                Arg::Bytes(&zero_origin),
                Arg::Bytes(&zero_origin),
                Arg::Bytes(&n_bytes),
            ];
            direct
                .launch(direct_mod, "smooth_slab", &args, geom)
                .unwrap();
            std::mem::swap(&mut da, &mut db);
        }
        let golden = decode_f32s(&direct.read(da.clone(), 0, total_bytes).unwrap());
        direct.release(da).unwrap();
        direct.release(db).unwrap();

        let span = LaunchSpan::Split {
            lane_range_arg: InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            lanes: n as u64,
            own_writes: vec![UnitWrite {
                argument: 1,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: Vec::new(),
            fault_records: Vec::new(),
            slab_bindings: vec![
                SlabBinding {
                    argument: 0,
                    origin_argument: InlineWord {
                        argument: 3,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: Some(SlabReadWindow::LocalHalo {
                        bytes_per_unit: 4,
                        before_bytes: 4,
                        after_bytes: 4,
                        align_units: 1,
                    }),
                },
                SlabBinding {
                    argument: 1,
                    origin_argument: InlineWord {
                        argument: 4,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                },
            ],
        };

        for spec in RECURSIVE_MESH_SHAPES {
            let mesh = DeviceMesh::parse(spec).unwrap();
            let total_parts = mesh.total_partitions();
            let mut rt = open_recursive_mesh_cpu(mesh, engine.clone());
            assert!(rt.is_nested());
            let module = rt.compile(&source).unwrap();
            let mut buf_a = rt.alloc_laid_out_zeroed(total_bytes, &slab_layout).unwrap();
            let mut buf_b = rt.alloc_laid_out_zeroed(total_bytes, &slab_layout).unwrap();
            rt.write(buf_a.clone(), 0, &initial_bytes).unwrap();
            for _ in 0..STEPS {
                let args = [
                    Arg::Buffer {
                        id: buf_a.id,
                        offset_bytes: 0,
                        span_bytes: total_bytes,
                    },
                    Arg::Buffer {
                        id: buf_b.id,
                        offset_bytes: 0,
                        span_bytes: total_bytes,
                    },
                    Arg::Bytes(&full_range),
                    Arg::Bytes(&zero_origin),
                    Arg::Bytes(&zero_origin),
                    Arg::Bytes(&n_bytes),
                ];
                rt.launch_spanned(module, "smooth_slab", &args, geom, &span)
                    .unwrap();
                std::mem::swap(&mut buf_a, &mut buf_b);
            }
            let actual = decode_f32s(&rt.read(buf_a.clone(), 0, total_bytes).unwrap());
            for (idx, (&got, &exp)) in actual.iter().zip(&golden).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "recursive nested mesh `{spec}` (n={n}) diverged at element {idx}: got={got}, exp={exp}"
                );
            }
            let stats = rt.stats().span.expect("span stats");
            assert_eq!(stats.partitions, total_parts as u64);
            assert_eq!(
                stats.capacity.expect("capacity").peak_per_partition.len(),
                total_parts,
                "recursive nested mesh `{spec}` must report one peak per leaf partition"
            );
            rt.release(buf_a).unwrap();
            rt.release(buf_b).unwrap();
            let mod_device = rt
                .discover()
                .unwrap()
                .devices()
                .values()
                .next()
                .unwrap()
                .identity
                .clone();
            rt.release(radix_device_core::device_handle::DeviceHandle {
                class: DeviceClass::Cpu,
                kind: radix_device_core::device_handle::DeviceHandleKind::Module,
                id: module.get(),
                device: mod_device,
                partition: VirtualDevicePartitionId::new(0),
            })
            .unwrap();
        }
    }
}

#[test]
fn recursive_nested_mesh_own_write_gather_fault_combine_workgroup_reduce_and_first() {
    const N: usize = 517;
    let total_bytes = (N * 4) as u64;
    let a_vals: Vec<f32> = (0..N).map(|i| (i as f32) * 0.5_f32 - 12.0_f32).collect();
    let b_vals: Vec<f32> = (0..N).map(|i| ((i * 7) % 19) as f32 * 0.25_f32).collect();
    let expected_add: Vec<f32> = a_vals
        .iter()
        .zip(&b_vals)
        .map(|(&a, &b)| 2.5_f32 * a + b)
        .collect();
    let a_bytes = encode_f32s(&a_vals);
    let b_bytes = encode_f32s(&b_vals);

    let i32_inputs: Vec<i32> = (0..N).map(|i| ((i as i32 * 37) % 1009) - 500).collect();
    let expected_sum: i64 = i32_inputs.iter().map(|&v| i64::from(v)).sum();
    let mut i32_bytes = Vec::with_capacity(N * 4);
    for &v in &i32_inputs {
        i32_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let tile = 32u64;
    let num_groups = (N as u64).div_ceil(tile);
    let partials_bytes = num_groups * 8;
    let engine = make_engine();
    let source = ModuleSource::new(
        Vec::new(),
        vec![
            "add_and_fault".to_owned(),
            "workgroup_sum_stage1".to_owned(),
            "workgroup_sum_stage2".to_owned(),
            "first_bump".to_owned(),
        ],
    );

    let full_range = {
        let mut r = [0u8; 8];
        r[0..4].copy_from_slice(&0u32.to_le_bytes());
        r[4..8].copy_from_slice(&(N as u32).to_le_bytes());
        r
    };
    let wg_range = {
        let mut r = [0u8; 8];
        r[0..4].copy_from_slice(&0u32.to_le_bytes());
        r[4..8].copy_from_slice(&(num_groups as u32).to_le_bytes());
        r
    };
    let n_bytes = (N as u64).to_le_bytes();
    let tile_bytes = tile.to_le_bytes();
    let groups_bytes = num_groups.to_le_bytes();
    let delta_bytes = 7u32.to_le_bytes();

    for spec in RECURSIVE_MESH_SHAPES {
        let mesh = DeviceMesh::parse(spec).unwrap();
        let mut rt = open_recursive_mesh_cpu(mesh, engine.clone());
        let module = rt.compile(&source).unwrap();

        // 1. Replicated OwnWriteGather + hierarchical KIR fault combine (lowest lane 137 wins).
        let buf_a = rt.alloc_zeroed(total_bytes).unwrap();
        let buf_b = rt.alloc_zeroed(total_bytes).unwrap();
        let buf_out = rt.alloc_zeroed(total_bytes).unwrap();
        let buf_fault = rt.alloc_zeroed(FAULT_RECORD_BYTES).unwrap();
        rt.write(buf_a.clone(), 0, &a_bytes).unwrap();
        rt.write(buf_b.clone(), 0, &b_bytes).unwrap();
        let add_args = [
            Arg::Buffer {
                id: buf_a.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: buf_b.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: buf_out.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: buf_fault.id,
                offset_bytes: 0,
                span_bytes: FAULT_RECORD_BYTES,
            },
            Arg::Bytes(&full_range),
        ];
        rt.launch_spanned(
            module,
            "add_and_fault",
            &add_args,
            LaunchGeometry::new([num_groups as u32, 1, 1], [tile as u32, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 4,
                    offset_bytes: 0,
                },
                lanes: N as u64,
                own_writes: vec![UnitWrite {
                    argument: 2,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: vec![3],
                slab_bindings: Vec::new(),
            },
        )
        .unwrap();
        let got_add = decode_f32s(&rt.read(buf_out.clone(), 0, total_bytes).unwrap());
        for (idx, (&got, &exp)) in got_add.iter().zip(&expected_add).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "recursive `{spec}` add_and_fault mismatch at {idx}"
            );
        }
        let fault = rt.read(buf_fault.clone(), 0, FAULT_RECORD_BYTES).unwrap();
        assert_eq!(u32::from_le_bytes(fault[0..4].try_into().unwrap()), 42);
        assert_eq!(u64::from_le_bytes(fault[8..16].try_into().unwrap()), 138);
        assert_eq!(u64::from_le_bytes(fault[16..24].try_into().unwrap()), 1370);

        // 2. Two-stage reduction: SplitWorkgroups + PartialsAllGather + Replicate.
        let buf_in = rt.alloc_zeroed(total_bytes).unwrap();
        let buf_partials = rt.alloc_zeroed(partials_bytes).unwrap();
        let buf_sum = rt.alloc_zeroed(8).unwrap();
        rt.write(buf_in.clone(), 0, &i32_bytes).unwrap();
        let stage1_args = [
            Arg::Buffer {
                id: buf_in.id,
                offset_bytes: 0,
                span_bytes: total_bytes,
            },
            Arg::Buffer {
                id: buf_partials.id,
                offset_bytes: 0,
                span_bytes: partials_bytes,
            },
            Arg::Bytes(&wg_range),
            Arg::Bytes(&n_bytes),
            Arg::Bytes(&tile_bytes),
        ];
        rt.launch_spanned(
            module,
            "workgroup_sum_stage1",
            &stage1_args,
            LaunchGeometry::new([num_groups as u32, 1, 1], [tile as u32, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 1,
                    base_bytes: 0,
                    bytes_per_unit: 8,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .unwrap();
        let stage2_args = [
            Arg::Buffer {
                id: buf_partials.id,
                offset_bytes: 0,
                span_bytes: partials_bytes,
            },
            Arg::Buffer {
                id: buf_sum.id,
                offset_bytes: 0,
                span_bytes: 8,
            },
            Arg::Bytes(&groups_bytes),
        ];
        rt.launch_spanned(
            module,
            "workgroup_sum_stage2",
            &stage2_args,
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .unwrap();
        let got_sum =
            i64::from_le_bytes(rt.read(buf_sum.clone(), 0, 8).unwrap().try_into().unwrap());
        assert_eq!(
            got_sum, expected_sum,
            "recursive `{spec}` SplitWorkgroups+Replicate reduction mismatch"
        );

        // 3. First fallback + FirstBroadcast (must run EXACTLY ONCE on leaf 0, not per pod!).
        let buf_counter = rt.alloc_zeroed(4).unwrap();
        let first_args = [
            Arg::Buffer {
                id: buf_counter.id,
                offset_bytes: 0,
                span_bytes: 4,
            },
            Arg::Bytes(&delta_bytes),
        ];
        for _ in 0..3 {
            rt.launch_spanned(
                module,
                "first_bump",
                &first_args,
                LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
                &LaunchSpan::First {
                    written: vec![BindingWriteRange {
                        argument: 0,
                        offset_bytes: 0,
                        len_bytes: 4,
                    }],
                    local: Vec::new(),
                    reason: SpanFallback::Unstated,
                },
            )
            .unwrap();
        }
        let counter = u32::from_le_bytes(
            rt.read(buf_counter.clone(), 0, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            counter, 21,
            "recursive `{spec}` First fallback must execute exactly once per launch (3 * 7 = 21)"
        );

        for h in [
            buf_a,
            buf_b,
            buf_out,
            buf_fault,
            buf_in,
            buf_partials,
            buf_sum,
            buf_counter,
        ] {
            rt.release(h).unwrap();
        }
    }
}
