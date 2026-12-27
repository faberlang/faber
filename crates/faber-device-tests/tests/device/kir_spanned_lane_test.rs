//! Lane kernels on a spanned launch go through KIR: each lane grid takes the partition's lane
//! window as a stated `Range` parameter and states how its lanes split over the partitions, and
//! running the spanned program over `N` windows writes the bits, and reports the fault, of the
//! unspanned program (the KIR oracle is the executor; no device is needed).
//!
//! The lane corpus is also checked without execution: every lane grid, spanned and unspanned,
//! is lowered and validated on every target row, and a target-conditional step (the exact
//! integer-to-`f32` proof on a target without binary64, for one) must not make the partition
//! window a new refusal.
#![cfg(all(
    feature = "device",
    feature = "device-runtime",
    feature = "mir-clif",
    feature = "mir-metal",
    feature = "device"
))]

use super::image::{DeviceImageBackend, device_image_for_lowered};
use radix_kir::{
    Determinism, ElemType, KernelTier, Param, ScalarType, StageSpan, Target, Type as KirType,
    ValidationError, WriteTarget,
};
use radix_kir_lower::RefusalClass;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::lane::{
    LANE_WINDOW, LaneKernel, lower_lane_kernel, lower_spanned_lane_kernel,
};
use radix_kir_oracle::{Buffer, Memory, Value, run};
use radix_types::{IndexExpr, Type};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn corpus(path: &str) -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(path)
}

/// The extent of the axis a run-time shaped tensor takes in the oracle runs.
fn axis_extent(axis: u32) -> u64 {
    [5, 7, 3, 2][axis as usize % 4]
}

/// The axes of tensor type `ty`, run-time shaped ones given the extents of
/// [`axis_extent`].
fn axes(types: &radix_types::TypeTable, ty: radix_mir::MirType) -> Vec<u64> {
    let mut id = ty.semantic_id();
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    let Type::Tensor(_, shape) = types.get(id) else {
        return Vec::new();
    };
    let dims = match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        _ => vec![*shape],
    };
    dims.iter()
        .enumerate()
        .map(|(axis, dim)| match types.get_index(*dim) {
            IndexExpr::Literal(n) => *n,
            _ => axis_extent(u32::try_from(axis).unwrap_or(0)),
        })
        .collect()
}

/// The lane cells one element of tensor type `ty` holds: a vector's width, one otherwise.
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

/// One cell of deterministic input.
fn cell(scalar: ScalarType, i: usize, salt: usize) -> Vec<u8> {
    let n = ((i * 7 + salt * 13) % 23) as i64 - 6;
    match scalar {
        ScalarType::F32 => (n as f32 * 0.375).to_le_bytes().to_vec(),
        ScalarType::F64 => (n as f64 * 0.375).to_le_bytes().to_vec(),
        ScalarType::F16 => radix_mir_values::f32_to_f16_rn(n as f32 * 0.5)
            .to_le_bytes()
            .to_vec(),
        ScalarType::Bf16 => ((n as f32 * 0.5).to_bits() >> 16).to_le_bytes()[..2].to_vec(),
        ScalarType::I8 => (n as i8).to_le_bytes().to_vec(),
        ScalarType::I16 => (n as i16).to_le_bytes().to_vec(),
        ScalarType::I32 => (n as i32).to_le_bytes().to_vec(),
        ScalarType::I64 => n.to_le_bytes().to_vec(),
        ScalarType::U8 => (n.unsigned_abs() as u8).to_le_bytes().to_vec(),
        ScalarType::U16 => (n.unsigned_abs() as u16).to_le_bytes().to_vec(),
        ScalarType::U32 => (n.unsigned_abs() as u32).to_le_bytes().to_vec(),
        ScalarType::U64 => n.unsigned_abs().to_le_bytes().to_vec(),
        ScalarType::Bool => vec![u8::from(n % 3 == 0)],
        other => panic!("no test bytes for {other}"),
    }
}

/// What one lane kernel of a package lowered to, for the unspanned and the
/// spanned launch, and the memory both run over.
struct Case {
    package: String,
    entry: String,
    plain: radix_kir::Program,
    spanned: radix_kir::Program,
    memory: Memory,
    write_only: Vec<String>,
}

/// One lane kernel the target refused to lower, and the launch that refused it.
#[derive(Debug, Clone)]
struct Refusal {
    package: String,
    target: String,
    entry: String,
    error: String,
}

/// Every lane grid of the package at `path` that lowers for `target`, on both launches.
fn cases(path: &str, target: &Target) -> Vec<Case> {
    cases_and_refusals(path, target).0
}

/// Every lane grid of the package at `path` that lowers for `target` on both launches, and the
/// lane grids the target refused, each with the launch's own refusal text.
fn cases_and_refusals(path: &str, target: &Target) -> (Vec<Case>, Vec<Refusal>) {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let package = path.to_owned();
    crate::package::mir::with_lowered_package_mir(&config, &corpus(path), |lowered| {
        let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
            .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        let context = lowered.validated.validation();
        let types = context.types.as_table();
        let mut out = Vec::new();
        let mut refusals = Vec::new();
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
            let lane = LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(source_resource),
                rank,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            let lower =
                |lower: fn(
                    &LaneKernel<'_>,
                    &Target,
                    KernelTier,
                    Determinism,
                )
                    -> Result<radix_kir::Program, radix_kir_lower::LowerError>| {
                    lower(&lane, target, KernelTier::Default, Determinism::Bounded)
                };
            let (plain, spanned) = (lower(lower_lane_kernel), lower(lower_spanned_lane_kernel));
            let (plain, spanned) = match (plain, spanned) {
                (Ok(plain), Ok(spanned)) => (plain, spanned),
                (plain, spanned) => {
                    // A refusal is information: the count assertions below name every one.
                    let launch =
                        |lowered: Result<radix_kir::Program, radix_kir_lower::LowerError>| {
                            match lowered {
                                Ok(_) => "lowered".to_owned(),
                                Err(error) => format!("{error}"),
                            }
                        };
                    refusals.push(Refusal {
                        package: path.to_owned(),
                        target: target.id.0.clone(),
                        entry: unit.entry.clone(),
                        error: format!(
                            "unspanned: {}; spanned: {}",
                            launch(plain),
                            launch(spanned)
                        ),
                    });
                    continue;
                }
            };
            // The input: every tensor parameter by its type, every scalar a small number.
            let mut memory = Memory::new();
            let mut salt = 0;
            let data: Vec<_> = emission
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
            let kir = plain.stages[0].params();
            let mut next = 0;
            for param in kir {
                match param {
                    Param::Buffer {
                        name,
                        elem: ElemType::Value(KirType::Scalar(scalar)),
                        ..
                    } => {
                        salt += 1;
                        let ty = data[next].ty;
                        next += 1;
                        let dims = axes(types, ty);
                        let elements: u64 = dims.iter().product();
                        let total = usize::try_from(elements).unwrap() * element_lanes(types, ty);
                        let mut bytes = Vec::new();
                        for i in 0..total {
                            bytes.extend(cell(*scalar, i, salt));
                        }
                        for (axis, extent) in dims.iter().enumerate() {
                            memory = memory.with_extent(name, u8::try_from(axis).unwrap(), *extent);
                        }
                        memory = memory.with_buffer(name, Buffer::from_bytes(*scalar, bytes));
                    }
                    Param::Scalar {
                        name,
                        ty: KirType::Scalar(scalar),
                    } => {
                        next += 1;
                        let value = if scalar.is_float() {
                            Value::F32(1.5)
                        } else {
                            Value::Int(3)
                        };
                        memory = memory.with_scalar(name, value);
                    }
                    Param::Scalar {
                        name,
                        ty: KirType::Record(record),
                    } => {
                        next += 1;
                        memory = memory.with_record(name, vec![0; record.size as usize]);
                    }
                    _ => {}
                }
            }
            out.push(Case {
                package: package.clone(),
                entry: unit.entry.clone(),
                plain,
                spanned,
                memory,
                write_only: unit
                    .resources
                    .iter()
                    .filter(|resource| resource.access == radix_mir::MirKernelResourceAccess::Write)
                    .map(|resource| format!("b{}", resource.binding.binding))
                    .collect(),
            });
        }
        Ok::<_, String>((out, refusals))
    })
    .expect("the package lowers")
    .expect("the kernels lower")
}

/// Lower one lane kernel with read-only, read-write and written-only buffers.
fn access_programs(target: &Target) -> (radix_kir::Program, radix_kir::Program, Vec<String>) {
    let dir = tempfile::tempdir().expect("temporary package");
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        r#"+++ toml
locale = "en"

+++ faber
@ public
kernel access_modes(tensor<f32, [4]> input, mut tensor<f32, [4]> both, mut tensor<f32, [4]> output) → void {
    for from input at [i] thread lane let value {
        let f32 old ← both[[i]]
        both[[i]] ← old + value
        output[[i]] ← old
    }
}
main {}
"#,
    )
    .expect("package source");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
        let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
            .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        let context = lowered.validated.validation();
        let (_, unit) = image
            .kernels
            .iter()
            .find(|(_, unit)| {
                matches!(
                    unit.plan,
                    radix_kir_lower::CollectionKernelPlan::LaneGrid { .. }
                )
            })
            .expect("access-mode lane grid");
        let emission = image.emissions.get(&unit.entry).expect("kernel emission");
        let source_resource = 0usize;
        let rank = 1u8;
        let mut function = emission.function.clone();
        function.blocks.truncate(1);
        let body = function.blocks.first_mut().expect("kernel entry block");
        body.statements.clear();
        body.terminator.kind = radix_mir::MirTerminatorKind::Return(None);
        let mut signature = emission.signature.clone();
        signature.output.access = radix_mir::MirKernelResourceAccess::ReadWrite;
        let mut role_unit = unit.clone();
        role_unit.plan = radix_kir_lower::CollectionKernelPlan::LaneGrid {
            source_resource,
            rank,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        };
        let rw_binding = signature.output.binding;
        let readwrite = role_unit
            .resources
            .iter_mut()
            .find(|resource| resource.binding.binding == rw_binding)
            .expect("read-write output binding");
        readwrite.access = radix_mir::MirKernelResourceAccess::ReadWrite;
        let lane = LaneKernel {
            name: &unit.entry,
            function: &function,
            signature: &signature,
            context,
            domain: Some(source_resource),
            rank,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let nested_lane = LaneKernel {
            name: lane.name,
            function: lane.function,
            signature: lane.signature,
            context: lane.context,
            domain: Some(lane.domain),
            rank: lane.rank,
            nested_workgroup: Some(256),
            functions: lane.functions,
            recoverable: lane.recoverable,
            checked_slots: lane.checked_slots,
        };
        assert_eq!(
            lower_lane_kernel(
                &nested_lane,
                target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect_err("a nested plan with no reduction site is refused"),
            radix_kir_lower::LowerError::Unsupported {
                form: "a nested-workgroup plan with no nested reduction".into(),
                class: radix_kir_lower::RefusalClass::NotYet,
            }
        );
        assert_eq!(
            lower_spanned_lane_kernel(
                &nested_lane,
                target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect_err("nested workgroups are not spanned"),
            radix_kir_lower::LowerError::Unsupported {
                form: "a spanned nested-workgroup lane launch".into(),
                class: RefusalClass::NotYet,
            }
        );
        let plain = lower_lane_kernel(&lane, target, KernelTier::Default, Determinism::Bounded)
            .map_err(|error| error.to_string())?;
        let spanned =
            lower_spanned_lane_kernel(&lane, target, KernelTier::Default, Determinism::Bounded)
                .map_err(|error| error.to_string())?;
        assert_eq!(
            unit.resources
                .iter()
                .filter(|resource| resource.access == radix_mir::MirKernelResourceAccess::Read)
                .count(),
            1
        );
        assert_eq!(
            role_unit
                .resources
                .iter()
                .filter(|resource| resource.access == radix_mir::MirKernelResourceAccess::ReadWrite)
                .count(),
            1
        );
        let written: Vec<String> = role_unit
            .resources
            .iter()
            .filter(|resource| resource.access != radix_mir::MirKernelResourceAccess::ReadWrite)
            .map(|resource| format!("b{}", resource.binding.binding))
            .collect();
        assert_eq!(written.len(), 2);
        let buffers: Vec<(String, radix_kir::Access)> = spanned.stages[0]
            .params()
            .iter()
            .filter_map(|param| match param {
                Param::Buffer { name, access, .. } => Some((name.clone(), *access)),
                _ => None,
            })
            .collect();
        assert_eq!(buffers.len(), 3);
        assert_eq!(
            buffers
                .iter()
                .filter(|(_, access)| *access == radix_kir::Access::Read)
                .count(),
            1
        );
        let origins: Vec<String> = spanned.stages[0]
            .params()
            .iter()
            .flat_map(|param| match param {
                Param::Constants { slots, .. } => slots
                    .iter()
                    .filter_map(|slot| match slot {
                        radix_kir::param::ConstantSlot::SlabOrigin { buffer } => {
                            Some(buffer.clone())
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .collect();
        assert_eq!(origins, written);

        if target.kind == radix_kir::TargetKind::Metal {
            let origin_bindings: Vec<_> = spanned.stages[0]
                .params()
                .iter()
                .enumerate()
                .flat_map(|(position, param)| match param {
                    Param::Constants { slots, .. } => slots
                        .iter()
                        .enumerate()
                        .filter_map(move |(index, slot)| match slot {
                            radix_kir::param::ConstantSlot::SlabOrigin { buffer } => Some((
                                buffer
                                    .strip_prefix('b')
                                    .and_then(|binding| binding.parse().ok())
                                    .expect("KIR buffer name"),
                                faber_device_runtime::radix_device_core::runtime::InlineWord {
                                    argument: position as usize,
                                    offset_bytes: radix_kir::param::constant_slot_offset(
                                        slots, index,
                                    )
                                    .unwrap()
                                        as usize,
                                },
                            )),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                    _ => Vec::new(),
                })
                .collect();
            let placement = super::span_plan::PlacementKernel {
                name: &unit.entry,
                unit: &role_unit,
                span: super::span_plan::StaticSpan::Splits,
                slab_origins: &origin_bindings,
                rows_per_workgroup: None,
                read_windows: None,
            };
            let roles = super::span_plan::binding_roles(&placement);
            let output = role_unit
                .resources
                .iter()
                .position(|resource| resource.access == radix_mir::MirKernelResourceAccess::Write)
                .expect("written-only output");
            assert_eq!(
                roles[output],
                super::span_plan::Role::Slab {
                    role: super::span_plan::SlabRole::LaneOutput,
                    align_rows: 1,
                }
            );
        }
        let unchanged_accesses: Vec<String> = buffers
            .iter()
            .filter(|(name, _)| !origins.contains(name))
            .map(|(name, _)| name.clone())
            .collect();
        Ok::<_, String>((plain, spanned, unchanged_accesses))
    })
    .expect("the access-mode package lowers")
    .expect("the access-mode kernel lowers")
}

#[cfg(feature = "mir-metal")]
fn thirty_output_spanned_program(target: &Target) -> radix_kir::Program {
    let dir = tempfile::tempdir().expect("temporary package");
    let entry = dir.path().join("main.fab");
    let mut parameters = vec!["tensor<f32, [4]> input".to_owned()];
    let mut stores = Vec::new();
    for index in 0..30 {
        parameters.push(format!("mut tensor<f32, [4]> out{index}"));
        stores.push(format!("        out{index}[[i]] ← value"));
    }
    let source = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nkernel many_outputs({}) → void {{\n    for from input at [i] thread lane let value {{\n{}\n    }}\n}}\nmain {{}}\n",
        parameters.join(", "),
        stores.join("\n")
    );
    std::fs::write(&entry, source).expect("write generated kernel");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
        let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
            .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        let context = lowered.validated.validation();
        let (_, unit) = image
            .kernels
            .iter()
            .find(|(_, unit)| matches!(unit.plan, CollectionKernelPlan::LaneGrid { .. }))
            .ok_or_else(|| "generated lane grid is missing".to_owned())?;
        let CollectionKernelPlan::LaneGrid {
            source_resource,
            rank,
            ..
        } = &unit.plan
        else {
            unreachable!();
        };
        let emission = image.emissions.get(&unit.entry).expect("kernel emission");
        let lane = LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context,
            domain: Some(*source_resource),
            rank: *rank,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        lower_spanned_lane_kernel(&lane, target, KernelTier::Default, Determinism::Bounded)
            .map_err(|error| error.to_string())
    })
    .expect("generated kernel package lowers")
    .expect("generated kernel lowers to KIR")
}

/// Thirty output origins occupy one constants binding, not thirty Metal bindings.
#[cfg(feature = "mir-metal")]
#[test]
fn thirty_spanned_outputs_share_one_constants_binding_in_printed_text() {
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let metal = Target::metal();
    let program = thirty_output_spanned_program(&metal);
    let params = program.stages[0].params();
    let resource_buffers = params
        .iter()
        .filter(|param| matches!(param, Param::Buffer { .. }))
        .count();
    let extents = params
        .iter()
        .filter(|param| matches!(param, Param::Extent { .. }))
        .count();
    let blocks = params
        .iter()
        .filter(|param| matches!(param, Param::Constants { .. }))
        .count();
    assert_eq!(blocks, 1);
    let printed = crate::package::device_kernels_metal::print(&program, &metal)
        .expect("Metal prints generated spanned outputs");
    let text = printed.artifact.text().expect("Metal text");
    let fault_buffers = printed.stages[0]
        .bindings
        .iter()
        .filter(|binding| matches!(&binding.source, radix_kir::BindingSource::FaultRecord))
        .count();
    let buffers = resource_buffers + fault_buffers;
    assert_eq!(
        text.matches("[[buffer").count(),
        buffers + extents + 1,
        "buffers={buffers}, extents={extents}, blocks={blocks}: {text}"
    );
}

/// Return the target declaration line for one named buffer.
fn access_declaration<'a>(text: &'a str, buffer: &str, marker: &str) -> &'a str {
    text.lines()
        .find(|line| line.contains(buffer) && line.contains(marker))
        .unwrap_or_else(|| panic!("no access declaration for {buffer} in:\n{text}"))
}

/// The `[first, end)` share of `lanes` lanes of each of `count` partitions, as the spanning
/// runtime cuts them (the first shares one lane longer).
fn shares(lanes: u64, count: u64) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut start = 0u64;
    for index in 0..count {
        let share = lanes / count + u64::from(index < lanes % count);
        out.push((
            u32::try_from(start).unwrap(),
            u32::try_from(start + share).unwrap(),
        ));
        start += share;
    }
    out
}

fn state(memory: &Memory) -> Vec<(String, Vec<u8>)> {
    memory
        .buffers
        .iter()
        .map(|(name, buffer)| (name.clone(), buffer.bytes().to_vec()))
        .collect()
}

/// Where two buffer states first differ, in words short enough to read.
fn first_difference(a: &[(String, Vec<u8>)], b: &[(String, Vec<u8>)]) -> Option<String> {
    for ((name, left), (_, right)) in a.iter().zip(b) {
        if left.len() != right.len() {
            return Some(format!(
                "{name} is {} bytes, not {}",
                left.len(),
                right.len()
            ));
        }
        if let Some(at) = left.iter().zip(right).position(|(l, r)| l != r) {
            let differing = left.iter().zip(right).filter(|(l, r)| l != r).count();
            return Some(format!(
                "{name} differs at byte {at} ({differing} bytes differ of {})",
                left.len()
            ));
        }
    }
    None
}

const PACKAGES: [&str; 3] = [
    "device/c4-partition-shared-probes",
    "device/air-lane-vjp",
    "device/a2-flood-stencil",
];

/// Spanned lowering adds an origin only for the written-only output; the read and read-write
/// declarations remain exactly those the unspanned Metal printer sees.
#[cfg(feature = "mir-metal")]
#[test]
fn spanned_lane_access_modes_only_add_the_written_only_origin() {
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let metal = Target::metal();
    let (plain, spanned, unchanged_accesses) = access_programs(&metal);
    let plain_text = crate::package::device_kernels_metal::print(&plain, &metal)
        .expect("unspanned Metal print")
        .artifact
        .text()
        .expect("Metal text")
        .to_owned();
    let spanned_text = crate::package::device_kernels_metal::print(&spanned, &metal)
        .expect("spanned Metal print")
        .artifact
        .text()
        .expect("Metal text")
        .to_owned();
    for buffer in &unchanged_accesses {
        let declaration = format!("b_{buffer}");
        assert_eq!(
            access_declaration(&plain_text, &declaration, "[[buffer"),
            access_declaration(&spanned_text, &declaration, "[[buffer"),
            "Metal access declaration for {buffer}"
        );
    }
}

/// A lane grid on a spanned launch takes the lane window as its last parameter, and states a
/// split of its lanes when every lane writes only its own cells: the stripes the validator proves
/// and the cells of a multi-axis domain the MIR lane-write proof names. Its program validates.
#[test]
fn a_spanned_lane_grid_states_its_window_and_its_split() {
    let mut split = 0;
    let mut first = 0;
    let mut refusals = Vec::new();
    for target in [Target::metal(), Target::nvptx_sm80()] {
        for package in PACKAGES {
            let (cases, refused) = cases_and_refusals(package, &target);
            refusals.extend(refused);
            for case in cases {
                let stage = &case.spanned.stages[0];
                let range_pos = stage
                    .params()
                    .iter()
                    .position(|p| matches!(p, Param::Constants { name, slots }
                        if name == LANE_WINDOW
                            && matches!(slots.first(), Some(radix_kir::param::ConstantSlot::Window(window)) if window == LANE_WINDOW)))
                    .unwrap_or_else(|| {
                        panic!(
                            "{} {}: missing lane window constants block",
                            case.package, case.entry
                        )
                    });
                // A partition binds an origin for the buffers it addresses
                // locally: every write-only buffer (a read-write KIR access that
                // no load reads) and every read-only one.
                let expected_buffers: Vec<&str> = case.spanned.stages[0]
                    .params()
                    .iter()
                    .filter_map(|param| match param {
                        Param::Buffer { name, access, .. }
                            if case.write_only.contains(name)
                                || *access == radix_kir::Access::Read =>
                        {
                            Some(name.as_str())
                        }
                        _ => None,
                    })
                    .collect();
                let actual_origins: Vec<&str> = match &stage.params()[range_pos] {
                    Param::Constants { slots, .. } => slots[1..]
                        .iter()
                        .map(|slot| match slot {
                            radix_kir::param::ConstantSlot::SlabOrigin { buffer } => {
                                buffer.as_str()
                            }
                            other => panic!(
                                "{} {}: expected slab origin after window, got {other:?}",
                                case.package, case.entry
                            ),
                        })
                        .collect(),
                    other => panic!("expected constants block, got {other:?}"),
                };
                assert_eq!(
                    actual_origins, expected_buffers,
                    "{} {}: slab origins follow the window in buffer order",
                    case.package, case.entry
                );
                radix_kir::validate(&case.spanned, &target).unwrap_or_else(|errors| {
                    panic!("{} {}: {errors:#?}", case.package, case.entry)
                });
                match &stage.span {
                    StageSpan::SplitLanes {
                        range,
                        lanes,
                        owned,
                        ..
                    } => {
                        split += 1;
                        assert_eq!(range, LANE_WINDOW);
                        assert!(!owned.is_empty());
                        for write in owned {
                            assert!(matches!(write.target, WriteTarget::Buffer(_)));
                            let per_lane = write.bytes_per_unit.literal().unwrap().unwrap();
                            // The owned bytes are the lanes' stripes, end to end.
                            let bound = bindings_of(&case.memory);
                            assert_eq!(
                                write.total_bytes.eval(&bound).ok(),
                                lanes.eval(&bound).ok().map(|lanes| lanes * per_lane),
                                "{} {}",
                                case.package,
                                case.entry
                            );
                        }
                    }
                    StageSpan::First { .. } => first += 1,
                    other => panic!("{} {}: {other:?}", case.package, case.entry),
                }
                // The unspanned program takes no window and keeps its lane launch.
                assert!(
                    !case.plain.stages[0]
                        .params()
                        .iter()
                        .any(|param| matches!(param, Param::Range { .. }))
                );
            }
        }
    }
    assert!(
        split >= 8,
        "lane grids split their lanes ({split} did); refused: {refusals:#?}"
    );
    assert!(first <= split, "{first} stayed on the first partition");
}

/// The package a lane-kernel source file belongs to: the package root of a
/// `src/main.fab`, the file itself otherwise (as [`super::kir_lane_test`]
/// reads the lane corpus).
fn package_entry(path: &Path) -> PathBuf {
    if path.file_name().is_some_and(|name| name == "main.fab")
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "src")
    {
        path.parent()
            .and_then(Path::parent)
            .unwrap_or(path)
            .to_path_buf()
    } else {
        path.to_path_buf()
    }
}

/// Whether `error` is a refusal of the span itself (a split the target refuses,
/// or a size an owned write states), rather than of the kernel's body.
fn names_the_span(error: &ValidationError) -> bool {
    match error {
        ValidationError::StageSpan { .. } => true,
        ValidationError::Size { context, .. } => context.starts_with("stage span"),
        _ => false,
    }
}

/// What the launch of `lowered` is refused for on `target`, by identity: the
/// lowering error, or every validation refusal that is not the span's own.
fn refusals(
    lowered: Result<radix_kir::Program, radix_kir_lower::LowerError>,
    target: &Target,
    spanned: bool,
) -> BTreeSet<String> {
    let program = match lowered {
        Ok(program) => program,
        Err(error) => return BTreeSet::from([format!("lowering: {error}")]),
    };
    match radix_kir::validate(&program, target) {
        Ok(_) => BTreeSet::new(),
        Err(errors) => errors
            .into_iter()
            .filter(|error| !(spanned && names_the_span(error)))
            .map(|error| format!("validation: {error:?}"))
            .collect(),
    }
}

#[test]
fn rank1_halo_lowering_states_relative_smooth_and_absolute_pin_reads() {
    let cases = cases("device/c4-rank1-halo", &Target::nvptx_sm80());
    let smooth = cases
        .iter()
        .find(|case| {
            let StageSpan::SplitLanes { reads, .. } = &case.spanned.stages[0].span else {
                return false;
            };
            reads.iter().any(|read| {
                read.target == WriteTarget::Buffer("b0".to_owned())
                    && read.relative.as_ref().is_some_and(|window| {
                        window.before_bytes.literal() == Ok(Some(4))
                            && window.after_bytes.literal() == Ok(Some(4))
                    })
            })
        })
        .unwrap_or_else(|| {
            panic!(
                "no smooth relative halo among {:?}",
                cases
                    .iter()
                    .map(|case| (&case.entry, &case.spanned.stages[0].span))
                    .collect::<Vec<_>>()
            )
        });
    let StageSpan::SplitLanes { reads, .. } = &smooth.spanned.stages[0].span else {
        panic!("smooth is split over lane windows");
    };
    let smooth_origins: Vec<&str> = smooth.spanned.stages[0]
        .params()
        .iter()
        .flat_map(|param| match param {
            Param::Constants { slots, .. } => slots
                .iter()
                .filter_map(|slot| match slot {
                    radix_kir::param::ConstantSlot::SlabOrigin { buffer } => Some(buffer.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect();
    assert!(
        smooth_origins.contains(&"b0"),
        "smooth reflects the read-only input's slab origin: {smooth_origins:?}"
    );
    let halo = reads
        .iter()
        .find(|read| read.target == WriteTarget::Buffer("b0".to_owned()))
        .and_then(|read| read.relative.as_ref())
        .expect("smooth states a relative read window for u");
    assert_eq!(halo.bytes_per_unit.literal(), Ok(Some(4)));
    assert_eq!(halo.before_bytes.literal(), Ok(Some(4)));
    assert_eq!(halo.after_bytes.literal(), Ok(Some(4)));

    let pin = cases
        .iter()
        .find(|case| {
            let StageSpan::SplitLanes { reads, .. } = &case.spanned.stages[0].span else {
                return false;
            };
            reads.iter().any(|read| {
                read.target == WriteTarget::Buffer("b0".to_owned())
                    && read.relative.is_none()
                    && read.absolute.is_some()
            })
        })
        .expect("pin lane kernel with its absolute read");
    let StageSpan::SplitLanes { reads, .. } = &pin.spanned.stages[0].span else {
        panic!("pin is split over lane windows");
    };
    let pin_origins: Vec<&str> = pin.spanned.stages[0]
        .params()
        .iter()
        .flat_map(|param| match param {
            Param::Constants { slots, .. } => slots
                .iter()
                .filter_map(|slot| match slot {
                    radix_kir::param::ConstantSlot::SlabOrigin { buffer } => Some(buffer.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect();
    assert!(
        pin_origins.contains(&"b0"),
        "pin reflects the read-only input's slab origin: {pin_origins:?}"
    );
    let pin_read = reads
        .iter()
        .find(|read| read.target == WriteTarget::Buffer("b0".to_owned()))
        .expect("pin states a read window for u");
    assert!(pin_read.relative.is_none(), "{pin_read:#?}");
    let (offset, length) = pin_read.absolute.as_ref().expect("pin's absolute read");
    assert_eq!(offset.literal(), Ok(Some(0)));
    assert!(length.literal().unwrap().unwrap() >= 8 * 4, "{pin_read:#?}");
}

/// The extents the oracle run binds, as launch bindings.
fn bindings_of(memory: &Memory) -> radix_kir::NamedExtents {
    memory.extents.iter().fold(
        radix_kir::NamedExtents::new(),
        |bound, ((buffer, axis), value)| bound.with(buffer, *axis, *value),
    )
}

/// Running the spanned program over the `N` windows of a launch, partition after partition, gives
/// the bytes of every buffer, and the lowest faulting lane, of the unspanned program.
#[test]
fn a_spanned_lane_grid_over_n_windows_is_the_unspanned_launch() {
    let mut compared = 0;
    let mut refusals = Vec::new();
    for target in [Target::metal(), Target::nvptx_sm80()] {
        for package in PACKAGES {
            let (cases, refused) = cases_and_refusals(package, &target);
            refusals.extend(refused);
            for case in cases {
                let mut whole = case.memory.clone();
                let expected = run(&case.plain, &mut whole)
                    .unwrap_or_else(|error| panic!("{} {}: {error}", case.package, case.entry));
                // A grid that states no split runs whole on the first partition, as an unsplit window.
                let lanes = match &case.spanned.stages[0].span {
                    StageSpan::SplitLanes { lanes, .. } => {
                        Some(lanes.eval(&bindings_of(&case.memory)).expect("lane count"))
                    }
                    _ => None,
                };
                for count in [1u64, 2, 3, 5] {
                    let mut memory = case.memory.clone();
                    let mut fault = None;
                    let windows = match lanes {
                        Some(lanes) => shares(lanes, count),
                        None => vec![(0, u32::MAX)],
                    };
                    for (first, end) in windows {
                        memory.ranges.insert(LANE_WINDOW.to_owned(), (first, end));
                        let execution = run(&case.spanned, &mut memory).unwrap_or_else(|error| {
                            panic!("{} {} over {count}: {error}", case.package, case.entry)
                        });
                        // The lowest faulting lane across the partitions wins.
                        if let Some(report) = execution.fault
                            && fault
                                .as_ref()
                                .is_none_or(|old: &radix_kir_oracle::FaultReport| {
                                    report.lane < old.lane
                                })
                        {
                            fault = Some(report);
                        }
                    }
                    if let Some(difference) = first_difference(&state(&memory), &state(&whole)) {
                        panic!(
                            "{} {} over {count} partitions: written bytes: {difference}",
                            case.package, case.entry
                        );
                    }
                    assert_eq!(
                        fault, expected.fault,
                        "{} {} over {count} partitions: the lowest faulting lane",
                        case.package, case.entry
                    );
                }
                compared += 1;
            }
        }
    }
    assert!(
        compared >= 8,
        "{compared} lane grids compared; refused: {refusals:#?}"
    );
}

/// Running a spanned lane grid with partition-sized slab output buffers and
/// non-zero `SlabOrigin` words across 2 and 4 partitions writes the exact same
/// bytes as the unspanned 1-partition reference.
#[test]
fn a_spanned_lane_grid_with_nonzero_slab_origins_matches_unspanned_oracle() {
    let target = Target::nvptx_sm80();
    let mut checked = 0usize;
    for package in PACKAGES {
        for case in cases(package, &target) {
            let mut whole = case.memory.clone();
            run(&case.plain, &mut whole).expect("unspanned reference");
            let StageSpan::SplitLanes { lanes, owned, .. } = &case.spanned.stages[0].span else {
                continue;
            };
            let total_lanes = lanes.eval(&bindings_of(&case.memory)).expect("lanes");
            for count in [2u64, 4u64] {
                for (first, end) in shares(total_lanes, count) {
                    let mut part = case.memory.clone();
                    part.ranges.insert(LANE_WINDOW.to_owned(), (first, end));
                    let mut slab_outs = Vec::new();
                    for write in owned {
                        let WriteTarget::Buffer(name) = &write.target else {
                            continue;
                        };
                        let write_only = case.spanned.stages[0].params().iter().any(|p| {
                            matches!(
                                p,
                                Param::Buffer {
                                    name: b,
                                    access: radix_kir::Access::Write,
                                    ..
                                } if b == name
                            )
                        });
                        if !write_only {
                            continue;
                        }
                        let bytes_per_lane = write
                            .bytes_per_unit
                            .eval(&bindings_of(&case.memory))
                            .expect("bytes per lane");
                        let full = part.buffers.get(name).expect("output buffer");
                        let elem = full.elem();
                        let elem_bytes = u64::from(elem.size_bytes());
                        let elems_per_lane = bytes_per_lane / elem_bytes;
                        let origin = first * elems_per_lane as u32;
                        let local_len = usize::try_from((end - first) as u64 * elems_per_lane)
                            .expect("local len");
                        part.buffers.insert(
                            name.clone(),
                            radix_kir_oracle::Buffer::zeroed(elem, local_len),
                        );
                        part.slab_origins
                            .insert(name.clone(), (u64::from(origin), 0));
                        slab_outs.push((name.clone(), origin as usize, local_len));
                    }
                    let exec = run(&case.spanned, &mut part)
                        .unwrap_or_else(|e| panic!("slab oracle {count} [{first},{end}): {e}"));
                    assert_eq!(exec.fault, None);
                    for (name, origin, local_len) in slab_outs {
                        let actual = part.buffers.get(&name).expect("local slab");
                        let expected = whole.buffers.get(&name).expect("whole ref");
                        for local_i in 0..local_len {
                            let got = actual.read(local_i as i128).expect("read local");
                            let want = expected
                                .read((origin + local_i) as i128)
                                .expect("read whole");
                            assert_eq!(
                                got,
                                want,
                                "{name} at global {} (local {local_i}, origin {origin}, count {count})",
                                origin + local_i
                            );
                        }
                    }
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "expected at least one split lane case");
}

/// The window's `u32` facts must not turn an unbounded integer-to-f32 conversion into
/// admission on a target without binary64. A whole `i64` value has no bound below binary64's
/// exact integers, so this kernel needs Float64 in its ordinary form; without the unspanned
/// admission check, the windowed form passes on Metal and WGSL.
#[test]
fn a_spanned_lane_grid_keeps_the_unspanned_float64_refusal() {
    let dir = tempfile::tempdir().expect("temporary package");
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        r#"+++ toml
locale = "en"

+++ faber
@ public
kernel widen<size N>(i64 wide, mut tensor<f32, [N]> out) → void {
    for from out at [i] thread lane let prior {
        out[i] ← wide ↦ f32
    }
}
main {
    mut tensor<f32, [4]> out ← tf32[4] {}
    widen(1, mut out)
}
"#,
    )
    .expect("package source");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(
        &config,
        &entry,
        |lowered| {
            let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
                .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
            let (_, unit) = image
                .kernels
                .iter()
                .find(|(_, unit)| matches!(unit.plan, CollectionKernelPlan::LaneGrid { .. }))
                .expect("the widening lane kernel");
            let CollectionKernelPlan::LaneGrid { source_resource, rank, .. } = unit.plan else {
                panic!("expected a lane grid");
            };
            let emission = image.emissions.get(&unit.entry).expect("kernel emission");
            let lane = LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context: lowered.validated.validation(),
                domain: Some(source_resource),
                rank,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            for target in [Target::metal(), Target::wgsl()] {
                let plain = lower_lane_kernel(&lane, &target, KernelTier::Default, Determinism::Bounded)
                    .expect("ordinary lowering retains the conversion");
                let errors = radix_kir::validate(&plain, &target).expect_err("Float64 is unavailable");
                assert!(errors.iter().any(|error| matches!(
                    error,
                    ValidationError::Unsupported { missing, .. }
                        if missing.iter().any(|requirement| requirement.feature == radix_kir::Feature::Float64)
                )), "{errors:?}");
                let result = lower_spanned_lane_kernel(&lane, &target, KernelTier::Default, Determinism::Bounded);
                assert!(matches!(result, Err(radix_kir_lower::LowerError::Unsupported { .. })),
                    "{} must keep the ordinary launch's target refusal", target.id);
            }
            Ok::<_, String>(())
        },
    )
    .expect("package lowers")
    .expect("device image builds");
}

/// Every lane grid of the lane corpus is refused on exactly the target rows,
/// spanned and unspanned, apart from a refusal that names the span itself. A
/// target-conditional lowering step (the exact-integer-to-`f32` proof on a
/// target without binary64, for one) must not make the partition window a new
/// refusal.
#[test]
fn a_spanned_lane_grid_refuses_only_what_its_unspanned_launch_does() {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let targets = Target::builtins();
    let mut compared = 0usize;
    let mut accepted = 0usize;
    let mut packages = 0usize;
    let mut mismatches = Vec::new();
    for path in super::kir_lane_test::lane_packages() {
        let entry = package_entry(&path);
        let shown = entry
            .strip_prefix(corpus(""))
            .unwrap_or(&entry)
            .display()
            .to_string();
        let Ok(outcome) =
            crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
                let Ok((image, _, _)) =
                    device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
                else {
                    return Vec::new();
                };
                let context = lowered.validated.validation();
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
                    let Some(emission) = image.emissions.get(&unit.entry) else {
                        continue;
                    };
                    let lane = LaneKernel {
                        name: &unit.entry,
                        function: &emission.function,
                        signature: &emission.signature,
                        context,
                        domain: Some(source_resource),
                        rank,
                        nested_workgroup: None,
                        functions: &[],
                        recoverable: &[],
                        checked_slots: &[],
                    };
                    for target in &targets {
                        let plain = refusals(
                            lower_lane_kernel(
                                &lane,
                                target,
                                KernelTier::Default,
                                Determinism::Bounded,
                            ),
                            target,
                            false,
                        );
                        let spanned = refusals(
                            lower_spanned_lane_kernel(
                                &lane,
                                target,
                                KernelTier::Default,
                                Determinism::Bounded,
                            ),
                            target,
                            true,
                        );
                        out.push((unit.entry.clone(), target.id.to_string(), plain, spanned));
                    }
                }
                out
            })
        else {
            continue;
        };
        if !outcome.is_empty() {
            packages += 1;
        }
        for (kernel, target, plain, spanned) in outcome {
            compared += 1;
            if plain.is_empty() {
                accepted += 1;
            }
            if plain.is_empty() != spanned.is_empty() {
                mismatches.push(format!(
                    "{shown} :: {kernel} :: {target}: unspanned {}, spanned {}",
                    if plain.is_empty() {
                        "accepted".to_owned()
                    } else {
                        format!("refused {plain:?}")
                    },
                    if spanned.is_empty() {
                        "accepted".to_owned()
                    } else {
                        format!("refused {spanned:?}")
                    }
                ));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "a spanned lane grid refused what its unspanned launch does not:\n{}",
        mismatches.join("\n")
    );
    assert!(
        compared >= 100 && accepted >= 50,
        "{compared} lane grids compared ({accepted} accepted by the unspanned launch) over {} target rows in {packages} packages",
        targets.len()
    );
}

/// Every lane kernel of the `numba-particles` benchmark lowers for Metal, the
/// target without binary64, and validates without needing `Float64`. This
/// mirrors the production `LaneKernel` inputs (including helper functions and
/// reflected fault slots), but exercises the ordinary, unspanned lane lowering
/// path rather than production's plan-specific wrapper selection.
#[cfg(feature = "run")]
#[test]
fn the_numba_particles_lane_kernels_lower_for_metal_without_float64() {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_check_lowered_package_mir(
        &config,
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/faber/tests/fixtures/numba-particles"),
        |lowered| {
            let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
                .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
            let target = Target::metal();
            let context = lowered.validated.validation();
            let mut checked = Vec::new();
            for (_, unit) in &image.kernels {
                let CollectionKernelPlan::LaneGrid {
                    source_resource,
                    rank,
                    nested_workgroup,
                    ..
                } = unit.plan
                else {
                    continue;
                };
                let emission = image
                    .emissions
                    .get(&unit.entry)
                    .unwrap_or_else(|| panic!("missing emission for lane kernel {}", unit.entry));
                let source = emission.function.name.map_or_else(
                    || unit.entry.clone(),
                    |name| lowered.interner.resolve(name).to_owned(),
                );
                let (recoverable, checked_slots) =
                    super::kir_lane::fault_slots(unit, emission, context);
                let lane = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: Some(source_resource),
                    rank,
                    nested_workgroup,
                    functions: &lowered.validated.program().functions,
                    recoverable: &recoverable,
                    checked_slots: &checked_slots,
                };
                let kernel =
                    lower_lane_kernel(&lane, &target, KernelTier::Default, Determinism::Bounded)
                        .unwrap_or_else(|error| panic!("{source} ({}): {error:?}", unit.entry));
                let capability = radix_kir::capability::report(&kernel, &target);
                assert!(
                    !capability
                        .needs
                        .iter()
                        .any(|requirement| requirement.feature == radix_kir::Feature::Float64),
                    "{source} needs Float64: {}\n{:?}",
                    capability.render(),
                    kernel.stages
                );
                if let Err(errors) = radix_kir::validate(&kernel, &target) {
                    panic!("{source}: {errors:?}\n{:?}", kernel.stages);
                }
                checked.push(source);
            }
            checked.sort();
            for kernel in ["integra", "semina"] {
                assert!(
                    checked.iter().any(|name| name == kernel),
                    "expected the {kernel} lane kernel among {checked:?}"
                );
            }
            Ok::<_, String>(())
        },
    )
    .expect("package lowers")
    .expect("device image builds");
}

/// The quant matvec shape: a `mut` local reassigned across an `if/else`
/// inside the lane loop, one arm a `u8` cell load, the other the same load
/// under a nibble mask. The exact-integer-to-`f32` proof bounds the cell
/// through the mask, so the kernel lowers for Metal, the target without
/// binary64, with no Float64 requirement left.
#[test]
fn a_mut_local_reassigned_across_an_if_in_the_lane_loop_needs_no_float64() {
    let dir = tempfile::tempdir().expect("temporary package");
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        r#"+++ toml
locale = "en"

+++ faber
@ public
kernel linear_matvec_u8<size Out, size In>(tensor<u8, [Out, In]> weight, tensor<f32, [In]> x, mut tensor<f32, [Out]> y, i32 bits) → void {
    for from y at [row] thread lane let e {
        let i32 rr ← (row ↦ i32) ∧ 65535
        mut f32 acc ← 0.0 ∷ f32
        for exclusive In let j {
            let i32 ji ← (j ↦ i32) ∧ 65535
            mut u8 q ← 0 ∷ u8
            if bits ≡ 8 {
                q ← weight[[rr, ji]]
            }
            else {
                q ← weight[[rr, ji]] ∧ (15 ∷ u8)
            }
            acc ← acc + (q ↦ f32) * x[[ji]]
        }
        y[[row]] ← acc
    }
}

main {
    let tensor<u8, [1, 4]> w ← tu8[1, 4] {}
    let tensor<f32, [4]> x ← tf32[4] {}
    mut tensor<f32, [1]> y ← tf32[1] {}
    linear_matvec_u8<size 1, size 4>(w, x, mut y, 4 ∷ i32)
}
"#,
    )
    .expect("package source");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
        let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
            .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        let target = Target::metal();
        let context = lowered.validated.validation();
        let mut checked = Vec::new();
        for (_, unit) in &image.kernels {
            let CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                ..
            } = unit.plan
            else {
                continue;
            };
            let emission = image.emissions.get(&unit.entry).expect("kernel emission");
            let source = emission.function.name.map_or_else(
                || unit.entry.clone(),
                |name| lowered.interner.resolve(name).to_owned(),
            );
            let lane = LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(source_resource),
                rank,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            let kernel =
                lower_lane_kernel(&lane, &target, KernelTier::Default, Determinism::Bounded)
                    .unwrap_or_else(|error| panic!("{source}: {error:?}"));
            let capability = radix_kir::capability::report(&kernel, &target);
            assert!(
                !capability
                    .needs
                    .iter()
                    .any(|requirement| requirement.feature == radix_kir::Feature::Float64),
                "{source} needs Float64: {}\n{:?}",
                capability.render(),
                kernel.stages
            );
            if let Err(errors) = radix_kir::validate(&kernel, &target) {
                panic!("{source}: {errors:?}\n{:?}", kernel.stages);
            }
            checked.push(source);
        }
        assert_eq!(checked.len(), 1, "the matvec lane kernel: {checked:?}");
        Ok::<_, String>(())
    })
    .expect("package lowers")
    .expect("device image builds");
}
