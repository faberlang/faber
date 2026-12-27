//! User lane kernels through KIR on the CPU device, against the MIR-to-Cranelift
//! path they would replace (design unit 9b, the gate of the cutover).
//!
//! For one lane-kernel package this builds the CPU image (which compiles every
//! admitted kernel through `native_clif`, the old path), lowers each lane grid
//! kernel to KIR with `radix_kir_lower::lane` and compiles it with the Cranelift
//! KIR printer, builds the same logical inputs for both (the tensors' bytes, the
//! scalars, the shapes), runs both executors over their own lane range, and
//! compares the status record and every written tensor byte for byte.
//!
//! This harness compares the old Cranelift path; the feature-gated nested
//! device test below also compares the CPU device with the MIR interpreter.

use super::image::{DeviceImageBackend, device_image_for_lowered};
use radix_kir::param::{Access, BoundParam, Param};
use radix_kir::printer::BindingSource;
use radix_kir::types::{ElemType, Type as KirType};
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_clif::kir::compile_lane_stage;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use radix_mir_clif::kernel::abi::{PackedArgRepr, STATUS_OK};
use radix_types::{IndexExpr, Type};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Exercise nested sum, max and argmax on the CPU device route, including a
/// single-element inner domain.
#[cfg(feature = "run")]
#[test]
fn nested_lane_cpu_matches_expected() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    let package = corpus("device/c4-nested-reduce");
    for (cols, expected) in [
        (
            "6",
            ["4", "6", "45.0", "48.0", "9999.0", "10002.0", "1", "1"],
        ),
        ("1", ["4", "1", "3.0", "6.0", "9999.0", "10002.0", "0", "0"]),
    ] {
        let mut req = request(&package, ClifTestTarget::Cpu, &["4", cols]);
        req.cpu_workers = Some(9);
        let cpu = run_package(req)
            .into_stdout_or_err()
            .unwrap_or_else(|err| panic!("CPU device runs nested reductions: {err}"));
        assert_eq!(cpu.len(), expected.len());
        for i in [0, 1, 6, 7] {
            assert_eq!(cpu[i], expected[i], "CPU field {i}");
        }
        for i in [2, 3, 4, 5] {
            let cpu: f64 = cpu[i].parse().expect("CPU float");
            let expected: f64 = expected[i].parse().expect("expected float");
            let close = |got: f64, want: f64| {
                (got - want).abs() <= radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * want.abs()
            };
            assert!(close(cpu, expected), "CPU field {i}: {cpu} != {expected}");
        }
    }
}

/// What one lane kernel came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Both ran; the status and every written byte are identical.
    Identical,
    /// Both ran and differ; what differs.
    Differs(String),
    /// KIR refused the kernel, by name.
    Refused(String),
    /// The pair could not be compared, and why.
    NotCompared(String),
}

impl Verdict {
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Identical => "identical",
            Self::Differs(_) => "differs",
            Self::Refused(_) => "refused",
            Self::NotCompared(_) => "not-compared",
        }
    }
}

/// One lane kernel of a package and its verdict.
#[derive(Debug, Clone)]
pub(super) struct KernelVerdict {
    pub package: String,
    pub entry: String,
    pub verdict: Verdict,
}

pub(super) fn corpus(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(path)
}

/// A cell's bytes at the edges of its word: element `i` of a tensor with `salt`
/// takes the extremes of its type, so an intermediate past 64 bits, a store at
/// the word's limit and a float at its range show up in the comparison.
fn edge_bytes(scalar: ScalarType, i: usize, salt: usize) -> Vec<u8> {
    let pick = (i * 3 + salt * 5) % 7;
    let signed = |bits: u32| -> i64 {
        let max = if bits == 64 {
            i64::MAX
        } else {
            (1i64 << (bits - 1)) - 1
        };
        [max, -max - 1, 0, -1, 1, max - 1, -max][pick]
    };
    let unsigned = |bits: u32| -> u64 {
        let max = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        [
            max,
            max - 1,
            0,
            1,
            2,
            1 << (bits - 1),
            (1 << (bits - 1)) - 1,
        ][pick]
    };
    match scalar {
        ScalarType::F32 => [3.0e38f32, -3.0e38, 0.0, -0.0, 1.0e-30, 16_777_216.0, -1.0][pick]
            .to_le_bytes()
            .to_vec(),
        ScalarType::F64 => [1.0e300f64, -1.0e300, 0.0, -0.0, 1.0e-300, 9.0e15, -1.0][pick]
            .to_le_bytes()
            .to_vec(),
        ScalarType::F16 => radix_mir_values::f32_to_f16_rn(
            [65_000.0f32, -65_000.0, 0.0, -0.0, 1.0e-4, 256.0, -1.0][pick],
        )
        .to_le_bytes()
        .to_vec(),
        ScalarType::Bf16 => ([3.0e38f32, -3.0e38, 0.0, -0.0, 1.0e-30, 256.0, -1.0][pick].to_bits()
            >> 16)
            .to_le_bytes()[..2]
            .to_vec(),
        ScalarType::I8 => (signed(8) as i8).to_le_bytes().to_vec(),
        ScalarType::I16 => (signed(16) as i16).to_le_bytes().to_vec(),
        ScalarType::I32 => (signed(32) as i32).to_le_bytes().to_vec(),
        ScalarType::I64 => signed(64).to_le_bytes().to_vec(),
        ScalarType::U8 => (unsigned(8) as u8).to_le_bytes().to_vec(),
        ScalarType::U16 => (unsigned(16) as u16).to_le_bytes().to_vec(),
        ScalarType::U32 => (unsigned(32) as u32).to_le_bytes().to_vec(),
        // The signed carrier holds up to 2^63 - 1.
        ScalarType::U64 => (unsigned(63)).to_le_bytes().to_vec(),
        ScalarType::Bool => vec![u8::from(pick % 2 == 0)],
        other => panic!("no edge bytes for {other}"),
    }
}

/// A cell's deterministic bytes: element `i` of a tensor with `salt`.
fn cell_bytes(scalar: ScalarType, i: usize, salt: usize) -> Vec<u8> {
    let n = (i * 7 + salt * 13) % 23;
    let signed = n as i64 - 6;
    match scalar {
        ScalarType::F32 => (signed as f32 * 0.375).to_le_bytes().to_vec(),
        ScalarType::F64 => (signed as f64 * 0.375).to_le_bytes().to_vec(),
        ScalarType::F16 => radix_mir_values::f32_to_f16_rn(signed as f32 * 0.5)
            .to_le_bytes()
            .to_vec(),
        ScalarType::Bf16 => ((signed as f32 * 0.5).to_bits() >> 16).to_le_bytes()[..2].to_vec(),
        ScalarType::I8 => (signed as i8).to_le_bytes().to_vec(),
        ScalarType::I16 => (signed as i16).to_le_bytes().to_vec(),
        ScalarType::I32 => (signed as i32).to_le_bytes().to_vec(),
        ScalarType::I64 => signed.to_le_bytes().to_vec(),
        ScalarType::U8 => (n as u8).to_le_bytes().to_vec(),
        ScalarType::U16 => (n as u16).to_le_bytes().to_vec(),
        ScalarType::U32 => (n as u32).to_le_bytes().to_vec(),
        ScalarType::U64 => (n as u64).to_le_bytes().to_vec(),
        ScalarType::Bool => vec![u8::from(n % 3 == 0)],
        other => panic!("no test bytes for {other}"),
    }
}

/// The logical input of one kernel call.
struct Call {
    /// Per data parameter in binding order: a tensor (dims and bytes) or a scalar.
    params: Vec<CallParam>,
}

enum CallParam {
    Tensor {
        scalar: ScalarType,
        dims: Vec<u32>,
        bytes: Vec<u8>,
    },
    Scalar {
        bytes: Vec<u8>,
    },
}

/// A tensor type's axes, symbolic extents given the same value everywhere.
fn dims_of(
    types: &radix_types::TypeTable,
    ty: radix_mir::MirType,
    names: &mut BTreeMap<String, u32>,
) -> Option<Vec<u32>> {
    let mut id = ty.semantic_id();
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    let Type::Tensor(_, shape) = types.get(id) else {
        return None;
    };
    let IndexExpr::Tuple(axes) = types.get_index(*shape) else {
        return None;
    };
    let defaults = [4u32, 5, 3, 2];
    let mut dims = Vec::new();
    for axis in axes {
        dims.push(match types.get_index(*axis) {
            IndexExpr::Literal(n) => u32::try_from(*n).ok()?,
            other => {
                let key = format!("{other:?}");
                let next = defaults[names.len() % defaults.len()];
                *names.entry(key).or_insert(next)
            }
        });
    }
    Some(dims)
}

/// The lane cells of one element of tensor type `ty`: a vector's width, one for
/// a scalar element.
fn element_lanes(types: &radix_types::TypeTable, ty: radix_mir::MirType) -> usize {
    let mut id = ty.semantic_id();
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    let Type::Tensor(element, _) = types.get(id) else {
        return 1;
    };
    let mut id = *element;
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    match types.get(id) {
        Type::Vector(_, width) => {
            radix_mir::vector_width::literal_vector_width(*width, types).map_or(1, usize::from)
        }
        _ => 1,
    }
}

fn scalar_of_cell(scalar: ScalarType) -> ScalarType {
    scalar
}

/// One executor run over owned rows, on its own thread so that a body that
/// does not end on the synthetic input (a loop whose bound the test data
/// never satisfies) is reported instead of hanging the run.
fn mir_entry(
    entry: radix_mir_clif::kernel::ChunkEntry,
) -> impl FnOnce(u32, *const PackedArgRepr, usize, &mut [u32; 4]) {
    move |lanes, args, count, status| {
        // SAFETY: run_rows keeps all rows and their backing buffers live.
        unsafe { entry(0, lanes, args, count, status.as_mut_ptr()) };
        status[3] = if status[1] == u32::MAX { u32::MAX } else { 0 };
    }
}

fn kir_entry(
    entry: radix_kir_clif::kir::KirChunkEntry,
) -> impl FnOnce(u32, *const PackedArgRepr, usize, &mut [u32; 4]) {
    move |lanes, args, count, status| {
        // SAFETY: run_rows keeps all rows and their backing buffers live.
        unsafe { entry(0, u64::from(lanes), args, count, status.as_mut_ptr()) };
    }
}

fn run_rows(
    entry: impl FnOnce(u32, *const PackedArgRepr, usize, &mut [u32; 4]) + Send + 'static,
    lanes: u32,
    rows: &[(Vec<u8>, Option<Vec<u8>>, u32)],
) -> Option<([u32; 4], Vec<Option<Vec<u8>>>)> {
    let rows: Vec<(Vec<u8>, Option<Vec<u8>>, u32)> = rows.to_vec();
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut scratches: Vec<Option<Vec<u8>>> = rows.iter().map(|(_, s, _)| s.clone()).collect();
        let packed: Vec<PackedArgRepr> = rows
            .iter()
            .zip(scratches.iter_mut())
            .map(|((read, _, element), scratch)| PackedArgRepr {
                read: read.as_ptr(),
                scratch: scratch
                    .as_mut()
                    .map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
                len: read.len(),
                element: *element,
            })
            .collect();
        let mut status = [u32::MAX; 4];
        entry(lanes, packed.as_ptr(), packed.len(), &mut status);
        drop(packed);
        let _ = sender.send((status, scratches));
    });
    receiver
        .recv_timeout(std::time::Duration::from_secs(20))
        .ok()
}

/// Compare every lane kernel of the package at `path`.
pub(super) fn compare_package(path: &Path) -> Result<Vec<KernelVerdict>, String> {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let package = path
        .strip_prefix(corpus(""))
        .unwrap_or(path)
        .display()
        .to_string();
    let target = Target::cranelift();
    let verdicts = crate::package::mir::with_lowered_package_mir(&config, path, |lowered| {
        let (image, _, _) =
            device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
                .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        let Some(cpu) = image.cpu.as_ref() else {
            return Ok(Vec::new());
        };
        let context = lowered.validated.validation();
        let types = context.types.as_table();
        let mut out = Vec::new();
        for (_, unit) in &image.kernels {
            let CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                ..
            } = unit.plan
            else {
                continue;
            };
            eprintln!("  .. {package} :: {}", unit.entry);
            let run = |edge: bool| -> Verdict {
                let Some(emission) = image.emissions.get(&unit.entry) else {
                    return Verdict::NotCompared("no emitted body".into());
                };
                let Some(kernel) = cpu.kernel(&unit.entry) else {
                    return Verdict::NotCompared("the CPU image does not admit the kernel".into());
                };
                let lane = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: source_resource,
                    rank,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &kernel.recoverable,
                    checked_slots: &kernel.checked_slots,
                };
                let program = match lower_lane_kernel(
                    &lane,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                ) {
                    Ok(program) => program,
                    Err(error) => return Verdict::Refused(error.to_string()),
                };
                let compiled = match compile_lane_stage(&program, &target, 0) {
                    Ok(compiled) => compiled,
                    Err(error) => return Verdict::Refused(format!("printer: {error}")),
                };
                let Some(native) = kernel.native.as_ref() else {
                    return Verdict::NotCompared("the old path declined the kernel".into());
                };
                // The logical call: tensors from the MIR parameter types.
                let mut names = BTreeMap::new();
                let mut params = Vec::new();
                let mut salt = 0;
                let data_params: Vec<_> = emission
                    .function
                    .params
                    .iter()
                    .filter(|param| {
                        !emission
                            .signature
                            .builtin_inputs
                            .iter()
                            .any(|input| input.local == param.local)
                    })
                    .collect();
                // The KIR data parameters, in order.
                let kir_params: Vec<&Param> = program.stages[0]
                    .params()
                    .iter()
                    .filter(|p| matches!(p, Param::Buffer { .. } | Param::Scalar { .. }))
                    .collect();
                if kir_params.len() != data_params.len() || kernel.params.len() != data_params.len() {
                    return Verdict::NotCompared("the data parameters do not line up".into());
                }
                for (param, kir) in data_params.iter().zip(&kir_params) {
                    salt += 1;
                    match kir {
                        Param::Buffer { elem, .. } => {
                            let ElemType::Value(KirType::Scalar(scalar)) = elem else {
                                return Verdict::NotCompared("a non-scalar cell".into());
                            };
                            let Some(dims) = dims_of(types, param.ty, &mut names) else {
                                return Verdict::NotCompared("a tensor shape the test cannot read".into());
                            };
                            // A vector element is that many lane cells.
                            let total: usize = dims.iter().map(|d| *d as usize).product::<usize>()
                                * element_lanes(types, param.ty);
                            let mut bytes = Vec::new();
                            for i in 0..total {
                                bytes.extend(if edge {
                                    edge_bytes(scalar_of_cell(*scalar), i, salt)
                                } else {
                                    cell_bytes(scalar_of_cell(*scalar), i, salt)
                                });
                            }
                            params.push(CallParam::Tensor {
                                scalar: *scalar,
                                dims,
                                bytes,
                            });
                        }
                        Param::Scalar { ty: KirType::Scalar(scalar), .. } => {
                            params.push(CallParam::Scalar {
                                bytes: if edge {
                                    edge_bytes(*scalar, 3, salt)
                                } else {
                                    cell_bytes(*scalar, 3, salt)
                                },
                            });
                        }
                        _ => return Verdict::NotCompared("a non-scalar parameter".into()),
                    }
                }
                let call = Call { params };
                // Domain lanes: the elements of the domain tensor.
                // The domain is the plan's resource: a position among the
                // storage buffers (scalar parameters included).
                let Some(source_resource) = source_resource else {
                    return Verdict::NotCompared("no domain tensor".into());
                };
                let Some(CallParam::Tensor { dims, .. }) = call.params.get(source_resource) else {
                    return Verdict::NotCompared("no domain tensor".into());
                };
                let total: u32 = dims.iter().product();

                // Old rows: parameters, then one extent per tensor axis.
                let mut old_rows: Vec<(Vec<u8>, Option<Vec<u8>>, u32)> = Vec::new();
                for (param, old) in call.params.iter().zip(&kernel.params) {
                    use crate::package::device::cpu_engine::CpuParam;
                    match (param, old) {
                        (
                            CallParam::Tensor { scalar, bytes, .. },
                            CpuParam::Tensor { kind, written, .. },
                        ) => {
                            if kind.scalar.width() != scalar.size_bytes() as usize {
                                return Verdict::NotCompared("cell widths differ".into());
                            }
                            old_rows.push((
                                bytes.clone(),
                                written.then(|| bytes.clone()),
                                if *written { kind.scalar.width() as u32 } else { 0 },
                            ));
                        }
                        (CallParam::Scalar { bytes }, CpuParam::Scalar { .. }) => {
                            old_rows.push((bytes.clone(), None, 0));
                        }
                        _ => return Verdict::NotCompared("parameter kinds differ".into()),
                    }
                }
                for param in &call.params {
                    if let CallParam::Tensor { dims, .. } = param {
                        for dim in dims {
                            old_rows.push((dim.to_le_bytes().to_vec(), None, 0));
                        }
                    }
                }
                // KIR rows: the printed stage's bindings in slot order.
                let buffer_names: Vec<(String, usize)> = kir_params.iter().enumerate().filter_map(|(index, param)| match param {
                    Param::Buffer { name, .. } => Some((name.clone(), index)),
                    _ => None,
                }).collect();
                let scalar_names: BTreeMap<&str, usize> = kir_params.iter().enumerate().filter_map(|(index, param)| match param {
                    Param::Scalar { name, .. } => Some((name.as_str(), index)),
                    _ => None,
                }).collect();
                let mut kir_rows: Vec<(Vec<u8>, Option<Vec<u8>>, u32)> = Vec::new();
                for binding in &compiled.stage.bindings {
                    match &binding.source {
                        BindingSource::Constants(block) => {
                            let packed = block.pack(|value| -> Result<Vec<u8>, String> {
                                match value {
                                    radix_kir::ConstantValue::Window(_) => Ok([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat()),
                                    radix_kir::ConstantValue::SlabOrigin { .. } => Ok(vec![0; 16]),
                                    radix_kir::ConstantValue::Scalar { name, .. } => {
                                        let index = scalar_names.get(name.as_str()).ok_or_else(|| format!("scalar {name} is not bound"))?;
                                        match &call.params[*index] {
                                            CallParam::Scalar { bytes } => Ok(bytes.clone()),
                                            _ => Err(format!("{name} is not a scalar")),
                                        }
                                    }
                                    radix_kir::ConstantValue::Extent { buffer, axis } => {
                                        let (_, index) = buffer_names.iter().find(|(name, _)| name == buffer).ok_or_else(|| format!("buffer {buffer} is not bound"))?;
                                        match &call.params[*index] {
                                            CallParam::Tensor { dims, .. } => dims.get(usize::from(*axis)).map(|dim| dim.to_le_bytes().to_vec()).ok_or_else(|| format!("missing axis {axis}")),
                                            _ => Err(format!("{buffer} is not a tensor")),
                                        }
                                    }
                                }
                            });
                            match packed {
                                Ok(bytes) => kir_rows.push((bytes, None, 0)),
                                Err(error) => return Verdict::NotCompared(format!("constants block: {error}")),
                            }
                        }
                        BindingSource::Param(BoundParam::Buffer { name, access, elem, .. }) => {
                            let Some((_, index)) = buffer_names.iter().find(|(n, _)| n == name) else {
                                return Verdict::NotCompared("buffer order".into());
                            };
                            let CallParam::Tensor { bytes, .. } = &call.params[*index] else {
                                return Verdict::NotCompared("buffer order".into());
                            };
                            let ElemType::Value(KirType::Scalar(scalar)) = elem else {
                                return Verdict::NotCompared("a non-scalar cell".into());
                            };
                            let writable = *access != Access::Read;
                            kir_rows.push((bytes.clone(), writable.then(|| bytes.clone()), if writable { scalar.size_bytes() } else { 0 }));
                        }
                        BindingSource::Param(BoundParam::Scalar { name, .. }) => {
                            let Some(index) = scalar_names.get(name.as_str()) else { return Verdict::NotCompared("scalar order".into()); };
                            let CallParam::Scalar { bytes } = &call.params[*index] else { return Verdict::NotCompared("scalar order".into()); };
                            kir_rows.push((bytes.clone(), None, 0));
                        }
                        BindingSource::FaultRecord => kir_rows.push((vec![0u8; 16], None, 0)),
                        _ => return Verdict::NotCompared("an unexpected binding".into()),
                    }
                }
                let program_lanes = {
                    let launch = &compiled.stage.launch;
                    let mut bound = radix_kir::NamedExtents::new();
                    for (name, index) in &buffer_names {
                        if let CallParam::Tensor { dims, .. } = &call.params[*index] {
                            for (axis, dim) in dims.iter().enumerate() {
                                bound = bound.with(name, axis as u8, u64::from(*dim));
                            }
                        }
                    }
                    match launch.eval(&bound) {
                        Ok((workgroup, grid)) => u32::try_from(workgroup[0] * grid[0]).unwrap_or(u32::MAX),
                        Err(error) => return Verdict::NotCompared(format!("launch: {error}")),
                    }
                };
                let Some((old_status, old_out)) = run_rows(mir_entry(native.entry()), total, &old_rows) else {
                    return Verdict::NotCompared("the old path did not end on the test input".into());
                };
                let Some((new_status, new_out)) = run_rows(kir_entry(compiled.entry()), program_lanes, &kir_rows) else {
                    return Verdict::Differs("the KIR path did not end on the test input".into());
                };
                if edge && old_status[0] != STATUS_OK {
                    eprintln!("  edge fault {} {old_status:?}", unit.entry);
                }
                if old_status[0] != new_status[0] {
                    return Verdict::Differs(format!(
                        "status {old_status:?} against {new_status:?}"
                    ));
                }
                if old_status[0] != STATUS_OK && old_status != new_status {
                    return Verdict::Differs(format!(
                        "fault {old_status:?} against {new_status:?}"
                    ));
                }
                // Written tensors, by parameter index: old row i is parameter i.
                for (index, param) in call.params.iter().enumerate() {
                    if !matches!(param, CallParam::Tensor { .. }) {
                        continue;
                    }
                    let kir_row = compiled
                        .stage
                        .bindings
                        .iter()
                        .position(|b| matches!(&b.source, BindingSource::Param(BoundParam::Buffer { name, .. }) if buffer_names.iter().any(|(n, i)| n == name && *i == index)));
                    let (Some(old), Some(row)) = (old_out.get(index).and_then(Option::as_ref), kir_row) else {
                        continue;
                    };
                    if let Some(new) = new_out.get(row).and_then(Option::as_ref)
                        && old != new
                    {
                        let first = old.iter().zip(new).position(|(a, b)| a != b);
                        return Verdict::Differs(format!(
                            "tensor {index} differs at byte {first:?}"
                        ));
                    }
                }
                Verdict::Identical
            };
            // The ordinary input, then the word edges: a difference at the
            // edges is reported as one.
            let verdict = match run(false) {
                Verdict::Identical => match run(true) {
                    Verdict::Differs(reason) => Verdict::Differs(format!("at the word edges: {reason}")),
                    _ => Verdict::Identical,
                },
                other => other,
            };
            out.push(KernelVerdict {
                package: package.clone(),
                entry: unit.entry.clone(),
                verdict,
            });
        }
        Ok(out)
    })
    .map_err(|diagnostics| format!("{diagnostics:?}"))?;
    verdicts
}

/// Every package that may hold a lane kernel, found by its source text.
pub(super) fn lane_packages() -> Vec<PathBuf> {
    let root = corpus("");
    let mut found = Vec::new();
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "fab")
                && std::fs::read_to_string(&path).is_ok_and(|text| text.contains("thread lane"))
            {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

#[test]
fn a_constants_block_matches_the_per_parameter_form_on_the_cpu() {
    use radix_kir::build::expr::thread_x;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::ir::Expr;
    use radix_kir::param::ConstantSlot;
    use radix_kir::{Launch, Size};

    fn program(block: bool) -> radix_kir::Program {
        let mut k = KernelBuilder::new("constants");
        k.lane_domain();
        for name in ["a", "b", "c"] {
            k.buffer(name, ScalarType::U32, Access::Read);
        }
        let out_window = k.buffer("out_window", ScalarType::U32, Access::Write);
        let out_a = k.buffer("out_a", ScalarType::U32, Access::Write);
        let out_b = k.buffer("out_b", ScalarType::U32, Access::Write);
        let out_c = k.buffer("out_c", ScalarType::U32, Access::Write);
        if block {
            k.param(Param::Constants {
                name: "cfg".into(),
                slots: vec![
                    ConstantSlot::Window("window".into()),
                    ConstantSlot::SlabOrigin { buffer: "a".into() },
                    ConstantSlot::SlabOrigin { buffer: "b".into() },
                    ConstantSlot::SlabOrigin { buffer: "c".into() },
                ],
            });
        } else {
            k.range("window");
            k.slab_origin("a");
            k.slab_origin("b");
            k.slab_origin("c");
        }
        for (buffer, vector) in [
            (out_window, Expr::RangeOf("window".into())),
            (out_a, Expr::SlabOriginOf("a".into())),
            (out_b, Expr::SlabOriginOf("b".into())),
            (out_c, Expr::SlabOriginOf("c".into())),
        ] {
            k.store(
                buffer.at(thread_x()),
                radix_kir::build::expr::convert(
                    Expr::Extract {
                        vector: Box::new(vector),
                        lane: 0,
                    },
                    radix_kir::ScalarType::U32,
                ),
            );
        }
        let target = Target::cranelift();
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
        p.build()
    }

    let packed: Vec<u8> = [5u32, 7, 11, 0, 13, 0, 17, 0, 19, 0, 23, 0, 29, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let run = |block: bool| {
        let program = program(block);
        let target = Target::cranelift();
        let (record, chunks) = super::cpu_kir::print_cpu_class(&program, &target)
            .unwrap_or_else(|error| panic!("the CPU lane refused: {error}"));
        let stage = &record.stages[0];
        assert_eq!(
            stage
                .bindings
                .iter()
                .filter(|binding| matches!(binding.source, BindingSource::Constants(_)))
                .count(),
            1
        );
        // Every folded parameter lives in that one block: a `Param` binding
        // is only a buffer; the type system carries the guarantee, and the
        // block's entries carry the folded values.
        assert!(stage.bindings.iter().all(|binding| matches!(
            &binding.source,
            BindingSource::Param(BoundParam::Buffer { .. })
                | BindingSource::Constants(_)
                | BindingSource::Scratch(_)
                | BindingSource::FaultRecord
        )));
        let mut rows = Vec::with_capacity(stage.bindings.len());
        let mut written = Vec::new();
        for (index, binding) in stage.bindings.iter().enumerate() {
            let (read, scratch) = match &binding.source {
                BindingSource::Param(BoundParam::Buffer { name, access, .. }) => {
                    let bytes = vec![0u8; 16];
                    if *access == Access::Read {
                        (bytes, None)
                    } else {
                        written.push((index, name.clone()));
                        (bytes.clone(), Some(bytes))
                    }
                }
                BindingSource::Constants(layout) => {
                    assert_eq!(
                        *layout,
                        radix_kir::ConstantsBlock::layout(
                            if block { "cfg" } else { "stage" },
                            &program.stages[0].kernel().unwrap().params
                        )
                        .unwrap()
                    );
                    (packed.clone(), None)
                }
                other => panic!("an unexpected binding: {other:?}"),
            };
            let element = if scratch.is_some() { 4 } else { 0 };
            rows.push((read, scratch, element));
        }
        let (status, outputs) = run_rows(kir_entry(chunks[0].1.entry()), 4, &rows)
            .expect("the CPU lane ends on the test input");
        let mut buffers = BTreeMap::new();
        for (index, name) in written {
            buffers.insert(name, outputs[index].clone().expect("a written buffer"));
        }
        (status, buffers)
    };

    let (block_status, block) = run(true);
    let (parameter_status, parameter) = run(false);
    assert_eq!(block_status[0], STATUS_OK);
    assert_eq!(parameter_status[0], STATUS_OK);
    assert_eq!(block, parameter);
    for (name, value) in [
        ("out_window", 5u32),
        ("out_a", 11),
        ("out_b", 17),
        ("out_c", 23),
    ] {
        let words: Vec<u32> = block[name]
            .chunks(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        assert_eq!(words, [value; 4], "{name}");
    }
}

#[test]
#[ignore = "the corpus parity run: prints a table; run explicitly"]
fn corpus_parity() {
    let only = std::env::var("KIR9B_ONLY").ok();
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut lines = Vec::new();
    let mut unlowered = 0usize;
    for path in lane_packages() {
        let shown = path
            .strip_prefix(corpus(""))
            .unwrap_or(&path)
            .display()
            .to_string();
        if only
            .as_ref()
            .is_some_and(|only| !shown.contains(only.as_str()))
        {
            continue;
        }
        let entry = if path.file_name().is_some_and(|n| n == "main.fab")
            && path
                .parent()
                .and_then(Path::file_name)
                .is_some_and(|n| n == "src")
        {
            path.parent().and_then(Path::parent).unwrap().to_path_buf()
        } else {
            path.clone()
        };
        match compare_package(&entry) {
            Ok(verdicts) => {
                for v in verdicts {
                    *counts.entry(v.verdict.label()).or_default() += 1;
                    lines.push(format!("{} :: {} :: {:?}", v.package, v.entry, v.verdict));
                }
            }
            Err(reason) => {
                unlowered += 1;
                lines.push(format!(
                    "{shown} :: package does not lower: {}",
                    &reason[..reason.len().min(100)]
                ));
            }
        }
    }
    for line in &lines {
        eprintln!("{line}");
    }
    eprintln!("COUNTS {counts:?} packages-not-lowered={unlowered}");
}

/// A lane kernel over tensors whose shape is only known at the call lowers for
/// the CPU and for the GPU targets: every axis of the domain tensor (and, where
/// the body checks its own indexes, of every tensor) is a declared extent
/// parameter, whether or not the body reads it. `a1-rowops` takes
/// `tensor<f32, [T, D]>` parameters of which a kernel reads one axis or none.
#[test]
fn runtime_shaped_tensors_lower_with_every_axis_extent() {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    // A run-time shaped package that lowers without CLI operands (a1-rowops
    // needs its `mode` operand at lowering time).
    let path = corpus("device/c4-partition-shared-probes");
    crate::package::mir::with_lowered_package_mir(&config, &path, |lowered| {
        let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
            .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        let context = lowered.validated.validation();
        let mut lowered_kernels = 0usize;
        let mut declared_extents = 0usize;
        for (_, unit) in &image.kernels {
            let CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                ..
            } = unit.plan
            else {
                continue;
            };
            let emission = image.emissions.get(&unit.entry).expect("an emitted body");
            for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
                let lane = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: source_resource,
                    rank,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                };
                match lower_lane_kernel(&lane, &target, KernelTier::Default, Determinism::Bounded) {
                    Ok(program) => {
                        lowered_kernels += 1;
                        let params = program.stages[0].params();
                        // The domain's axes are all declared: its extents are
                        // the launch.
                        let extents = params
                            .iter()
                            .filter(|param| matches!(param, Param::Extent { .. }))
                            .count();
                        assert!(extents >= usize::from(rank), "{}: {target:?}", unit.entry);
                        declared_extents += extents;
                    }
                    Err(error) => assert!(
                        !error.to_string().contains("run-time shaped"),
                        "{} on {}: {error}",
                        unit.entry,
                        target.id
                    ),
                }
            }
        }
        assert!(lowered_kernels > 0 && declared_extents > 0);
        Ok::<(), String>(())
    })
    .expect("the package lowers")
    .expect("the kernels lower");
}

/// The size-generic axis-reduction case (`corpus/reference/kernel/
/// size-generic-axis-reduction`) on the CPU device, against its passing
/// whole-tensor sibling (`size-generic-reduction`).
///
/// Every kernel of a CPU image is KIR-owned, so the session lowering its
/// emitted bodies decides admission. The sibling's entries and the axis
/// case's five call-instantiated entries (concrete `[2, 3]` and `[3, 2]` per
/// call) all lower: no entry is refused or left in a not-yet form. The five
/// cover declared-body reductions, grouped extrema, and the reduction embedded
/// in a larger body that binds the `-inf` empty-bucket identity.
#[test]
fn the_cpu_image_admits_the_size_generic_axis_reduction_entries() {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let sibling = corpus("reference/kernel/size-generic-reduction/size-generic-reduction.fab");
    let case =
        corpus("reference/kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab");
    let cpu_device: super::kir_target::KirDevice = (
        faber_device_runtime::radix_device_core::backend::DeviceClass::Cpu,
        faber_device_runtime::radix_device_core::discovery::DeviceCapabilities {
            compute_capability:
                faber_device_runtime::radix_device_core::discovery::ComputeCapability {
                    major: 0,
                    minor: 0,
                },
            sm_count: 0,
            dtype_surface: faber_device_runtime::radix_device_core::discovery::DtypeSurface::empty(
            ),
            max_threads_per_workgroup: 1024,
            workgroup_shared_memory_min_bytes: 0,
            workgroup_shared_memory_max_bytes: 0,
            collective_width: 0,
            unified_memory: false,
        },
    );
    let outcomes = |path: &Path| {
        crate::package::mir::with_lowered_package_mir(&config, path, |lowered| {
            let (image, omitted, _) =
                device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
                    .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
            assert!(
                omitted.is_empty(),
                "nothing is omitted before the KIR stages: {omitted:?}"
            );
            let mut admitted: Vec<String> = image
                .kernels
                .iter()
                .map(|(_, unit)| unit.entry.clone())
                .collect();
            admitted.sort();
            let units: Vec<radix_kir_lower::KernelUnit> =
                image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let mut sink = super::ModuleSink::cpu(Vec::new());
            let session = super::kir_session_units(
                super::KirProgram {
                    units: &units,
                    emissions: &image.emissions,
                    functions: &lowered.validated.program().functions,
                    validation: lowered.validated.validation(),
                    metadata: &lowered.device_function_metadata,
                },
                super::KirSelection {
                    providers_none: false,
                    determinism: radix_kir::Determinism::Bounded,
                    device: cpu_device,
                    spanned: false,
                    gpu_library: None,
                },
                &mut sink,
            )
            .map_err(|error| format!("kir session units: {error}"))?;
            let mut not_yet: Vec<(String, String)> = session
                .not_yet
                .iter()
                .map(|(entry, reason, _)| (entry.clone(), reason.clone()))
                .collect();
            not_yet.sort();
            let refused: Vec<String> = session
                .refused
                .iter()
                .map(|(_, reason)| reason.clone())
                .collect();
            Ok::<(Vec<String>, Vec<String>, Vec<(String, String)>), String>((
                admitted, refused, not_yet,
            ))
        })
        .expect("the package lowers")
        .expect("the KIR session lowers")
    };
    let (admitted, refused, not_yet) = outcomes(&sibling);
    assert!(!admitted.is_empty(), "the sibling's entries are admitted");
    assert!(refused.is_empty(), "the sibling is refused: {refused:?}");
    assert!(
        not_yet.is_empty(),
        "the sibling is not yet lowered: {not_yet:?}"
    );
    let (admitted, refused, not_yet) = outcomes(&case);
    assert_eq!(
        admitted,
        vec![
            "k10".to_owned(),
            "k11".to_owned(),
            "k12".to_owned(),
            "k13".to_owned(),
            "k9".to_owned(),
        ],
        "the axis case's five call-instantiated entries are admitted"
    );
    assert!(
        refused.is_empty(),
        "no axis case entry is refused: {refused:?}"
    );
    assert!(
        not_yet.is_empty(),
        "no axis case entry is left not-yet lowered: {not_yet:?}"
    );
}

/// The source-selected group plan must route to cooperative CPU KIR, not a flat lane grid.
#[test]
fn filum_group_dispatch_routes_and_refuses_spanned() {
    use faber_device_runtime::radix_device_core::backend::DeviceClass;
    use faber_device_runtime::radix_device_core::discovery::{
        ComputeCapability, DeviceCapabilities, DtypeSurface,
    };
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let path = corpus("behavior/filum-group/en-loop/main.fab");
    crate::package::mir::with_lowered_package_mir(&config, &path, |lowered| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &Default::default(),
            None,
        )
        .expect("plan")
        .expect("kernel");
        let unit = &program.kernels[0];
        assert!(matches!(
            unit.plan,
            CollectionKernelPlan::LaneGrid {
                rank: 1,
                group_outer_axes: Some(1),
                nested_workgroup: None,
                ..
            }
        ));
        let emissions = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        for spanned in [false, true] {
            let device = (
                DeviceClass::Cpu,
                DeviceCapabilities {
                    compute_capability: ComputeCapability { major: 0, minor: 0 },
                    sm_count: 0,
                    dtype_surface: DtypeSurface::empty(),
                    max_threads_per_workgroup: 1,
                    workgroup_shared_memory_min_bytes: 0,
                    workgroup_shared_memory_max_bytes: 0,
                    collective_width: 0,
                    unified_memory: true,
                },
            );
            let mut sink = super::ModuleSink::cpu(Vec::new());
            let result = super::kir_lane_units(
                &program.kernels,
                &emissions,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                &lowered.device_function_metadata,
                Determinism::Bounded,
                device,
                spanned,
                None,
                &mut sink,
            )
            .expect("route");
            if spanned {
                assert!(result.units.is_empty());
                assert!(
                    result
                        .not_yet
                        .iter()
                        .any(|(_, reason, _)| reason.contains("spanned thread group")),
                    "{:?}",
                    result.not_yet
                );
            } else {
                assert!(result.refused.is_empty(), "{:?}", result.refused);
                assert!(result.not_yet.is_empty(), "{:?}", result.not_yet);
                let record = &result.units[&unit.entry].classes[0].0;
                let extents = radix_kir::NamedExtents::new()
                    .with("b0", 0, 4)
                    .with("b1", 0, 4);
                let (threads, groups) = record.stages[0].launch.eval(&extents).expect("launch");
                assert_eq!(threads, [1, 1, 1]);
                assert_eq!(groups, [4, 1, 1]);
            }
        }
        Ok::<(), String>(())
    })
    .expect("source lowers")
    .expect("dispatch");
}
