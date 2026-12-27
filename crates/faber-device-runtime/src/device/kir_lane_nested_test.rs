//! Source-driven nested lane reductions: a `thread lane` reduce written inside
//! a lane loop reaches KIR as one cooperative workgroup fold, and the lowered
//! program runs on the KIR oracle for Cranelift and for Metal, with selected
//! source cases also executed through the compiled Cranelift stage.
//!
//! Inline cases are Faber packages written to a temporary directory; the
//! acceptance kernels reuse `corpus/device/l-nested-reduce`. They lower
//! through the lowered-package-MIR path, so the plan's cooperative width, the
//! emitted lane body and the reduction site all come from source.
//!
//! Divergent control and grouped nested reductions stay hand-MIR tests in
//! `radix-kir-lower/tests/lane_nested.rs` and `lane/nested_test.rs`: source
//! cannot express them, and MIR refuses a grouped nested reduction before KIR.
//! Two more refusals stay there for the same reason: a reduction with no
//! coordinate binders (rank zero) over an unshaped or literal-shaped source is
//! refused earlier by MIR lowering ("thread lane reduce over a source that is
//! not a ranked tensor"), and the extent clause takes identifiers only, so a
//! source cannot write a literal extent that is not the reduction's own source.
//! Both keep their KIR identities in `lane/nested_test.rs`
//! `nested_call_refusals_keep_their_identities`. A local tensor source reaches
//! KIR with no bound extent, but it is refused first as a body that reads a
//! buffer it writes.

use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use radix_kir::ir::StorePolicy;
use radix_kir::param::Param;
use radix_kir::program::KernelDomain;
use radix_kir::{Determinism, ElemType, FAULT_FATAL_BOUNDS, KernelTier, Target, Type as KirType};
use radix_kir_lower::KernelEmission;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use radix_kir_lower::{LowerError, RefusalClass};
use radix_kir_oracle::{Buffer, Execution, Memory, Value, run};
use std::collections::BTreeMap;

/// The three source-driven reductions: a whole-number sum, a max with a
/// coalesce value, and an argmax into a scalar-indexed output. The domain is a
/// separate tensor from the reduction source, so the inner extent is
/// independent of the launch.
const REDUCTIONS: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_sum<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via sum from src at [k] thread lane let s {
            return s
        }
    }
}

@ kernel
@ public
fn nested_max<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via max from src at [k] thread lane let s {
            return s
        } coalesce 0.0
    }
}

@ kernel
@ public
fn nested_argmax<size M, size N>(tf32[M] src, tf32[N] xs, mut ti32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← (reduce via argmax from src at [k] thread lane let s {
            return s
        } coalesce (-1)) ↦ i32
    }
}

main {
    let tf32[8] src ← tf32[8] {}
    let tf32[4] xs ← tf32[4] {}
    let ti32[4] at ← ti32[4] {}
    mut tf32[4] sums ← tf32[4] {}
    mut ti32[4] picks ← ti32[4] {}
    nested_sum(src, xs, mut sums)
    nested_max(src, xs, mut sums)
    nested_argmax(src, xs, mut picks)
}
"#;

/// A whole-number sum nested in a lane loop.
const SUM_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_sum<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via sum from src at [k] thread lane let s {
            return s
        }
    }
}

main {
    let tf32[8] src ← tf32[8] {}
    let tf32[4] xs ← tf32[4] {}
    mut tf32[4] out ← tf32[4] {}
    nested_sum(src, xs, mut out)
}
"#;

/// A max with a coalesce value nested in a lane loop.
const MAX_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_max<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via max from src at [k] thread lane let s {
            return s
        } coalesce 0.0
    }
}

main {
    let tf32[8] src ← tf32[8] {}
    let tf32[4] xs ← tf32[4] {}
    mut tf32[4] out ← tf32[4] {}
    nested_max(src, xs, mut out)
}
"#;

/// An argmax into a scalar-indexed output tensor.
const ARGMAX_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_argmax<size M, size N>(tf32[M] src, tf32[N] xs, mut ti32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← (reduce via argmax from src at [k] thread lane let s {
            return s
        } coalesce (-1)) ↦ i32
    }
}

main {
    let tf32[8] src ← tf32[8] {}
    let tf32[4] xs ← tf32[4] {}
    mut ti32[4] picks ← ti32[4] {}
    nested_argmax(src, xs, mut picks)
}
"#;

/// Two nested reduction sites in one lane body.
const TWO_SITES: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_two<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] sums, mut tf32[N] maxes) → void {
    for from xs at [i] thread lane let v {
        sums[[i]] ← reduce via sum from src at [k] thread lane let s {
            return s
        }
        maxes[[i]] ← reduce via max from src at [k] thread lane let s {
            return s
        } coalesce 0.0
    }
}

main {
    let tf32[5] src ← tf32[5] {}
    let tf32[4] xs ← tf32[4] {}
    mut tf32[4] sums ← tf32[4] {}
    mut tf32[4] maxes ← tf32[4] {}
    nested_two(src, xs, mut sums, mut maxes)
}
"#;

/// A parameter-driven checked index before the reduction: the read is checked
/// against the source's run-time extent and reports the fault record's bounds
/// site.
const CHECKED_INDEX: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_checked<size M, size N>(tf32[M] src, tf32[N] xs, ti32[1] at, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        let f32 pick ← src[[at[[0]]]]
        out[[i]] ← (reduce via sum from src at [k] thread lane let s {
            return s
        }) + pick
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[3] xs ← tf32[3] {}
    let ti32[1] at ← ti32[1] {}
    mut tf32[3] out ← tf32[3] {}
    nested_checked(src, xs, at, mut out)
}
"#;

/// A checked narrowing store before the reduction: `vals[[i]] + vals[[i]]` is an
/// `i32` sum that may not fit the `u8` output cell, so the store is split into a
/// range check and a guarded plain store.
const NARROWING_STORE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_narrow<size M, size N>(tf32[M] src, tf32[N] xs, ti32[N] vals, mut tu8[N] narrow, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        narrow[[i]] ← vals[[i]] + vals[[i]]
        out[[i]] ← reduce via sum from src at [k] thread lane let s {
            return s
        }
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[3] xs ← tf32[3] {}
    let ti32[3] vals ← ti32[3] {}
    mut tu8[3] narrow ← tu8[3] {}
    mut tf32[3] out ← tf32[3] {}
    nested_narrow(src, xs, vals, mut narrow, mut out)
}
"#;

/// A rank-zero reduction (no coordinate binders) over an unshaped source.
/// MIR lowering refuses it before KIR can report the nested-call identity.
const RANK_ZERO_UNSHAPED: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_flat<size N>(tf32[_] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via sum from src thread lane let s {
            return s
        }
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[3] xs ← tf32[3] {}
    mut tf32[3] out ← tf32[3] {}
    nested_flat(src, xs, mut out)
}
"#;

/// The same rank-zero reduction over a literal-shaped source: no coordinate
/// binders still leave MIR lowering with no ranked axes to fold, so the
/// refusal is the same one the unshaped source gets.
const RANK_ZERO_SHAPED: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_flat_shaped<size N>(tf32[4] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via sum from src thread lane let s {
            return s
        }
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[3] xs ← tf32[3] {}
    mut tf32[3] out ← tf32[3] {}
    nested_flat_shaped(src, xs, mut out)
}
"#;

/// A body that reads the buffer it writes.
const READS_ITS_WRITE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_alias<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← out[[i]] + reduce via sum from src at [k] thread lane let s {
            return s
        }
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[3] xs ← tf32[3] {}
    mut tf32[3] out ← tf32[3] {}
    nested_alias(src, xs, mut out)
}
"#;

/// A local tensor source: the copy writes the local, so the nested reduction
/// reading it is refused as a body that reads a buffer it writes.
const LOCAL_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_local<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        let tf32[M] local ← src
        out[[i]] ← reduce via sum from local at [k] thread lane let s {
            return s
        }
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[3] xs ← tf32[3] {}
    mut tf32[3] out ← tf32[3] {}
    nested_local(src, xs, mut out)
}
"#;

/// A decimal sum nested in a lane loop.
const D64_SUM: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_d64<size M, size N>(td64[M] src, tf32[N] xs, mut td64[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via sum from src at [k] thread lane let s {
            return s
        }
    }
}

main {
    let td64[4] src ← td64[4] {}
    let tf32[3] xs ← tf32[3] {}
    mut td64[3] out ← td64[3] {}
    nested_d64(src, xs, mut out)
}
"#;

/// A term whose body holds a statement before the return.
const TERM_STATEMENTS: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn nested_term<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] out) → void {
    for from xs at [i] thread lane let v {
        out[[i]] ← reduce via sum from src at [k] thread lane let s {
            let f32 doubled ← s * 2.0
            return doubled
        }
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[3] xs ← tf32[3] {}
    mut tf32[3] out ← tf32[3] {}
    nested_term(src, xs, mut out)
}
"#;

/// One lane kernel of a package, lowered for both targets with the plan's
/// cooperative width.
struct Kernel {
    /// Source function name (or entry symbol when unnamed).
    source_name: String,
    /// The split path declares one workgroup per outer coordinate.
    domain: KernelDomain,
    /// The fault-record slot of each checked run-time site, in reflection order.
    checked_slots: Vec<u32>,
    /// `(target name, program)`, validated for its target.
    programs: Vec<(&'static str, radix_kir::Program)>,
}

fn targets() -> [(&'static str, Target); 2] {
    [
        ("cranelift", Target::cranelift()),
        ("metal", Target::metal()),
    ]
}

fn unit_source_name(
    unit: &radix_kir_lower::KernelUnit,
    functions: &[radix_mir::MirFunction],
    interner: &radix::module::lexer::Interner,
) -> String {
    functions
        .iter()
        .find(|function| function.id == unit.function)
        .and_then(|function| function.name)
        .map(|symbol| interner.resolve(symbol).to_owned())
        .unwrap_or_else(|| unit.entry.clone())
}

/// Lower every lane grid kernel of the package at `entry` with the plan's
/// cooperative width for each target.
fn kernels_at(entry: &std::path::Path, check_cli: bool) -> Vec<Kernel> {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let lower = |lowered: &radix::module::mir::LoweredMirUnit<'_>| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .map_err(|diagnostics| format!("device program: {diagnostics:?}"))?
        .ok_or_else(|| "the package admits no device kernel".to_owned())?;
        let context = lowered.validated.validation();
        let functions = &lowered.validated.program().functions;
        let mut out = Vec::new();
        for (unit, emission) in program.kernels.iter().zip(&emissions) {
            let CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                nested_workgroup,
                ..
            } = &unit.plan
            else {
                continue;
            };
            assert_eq!(
                *nested_workgroup,
                Some(256),
                "{}: the plan's cooperative width",
                unit.entry
            );
            let (recoverable, checked_slots) =
                super::kir_lane::fault_slots(unit, emission, context);
            let mut lowered_programs = Vec::new();
            for (name, target) in targets() {
                let lane = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: Some(*source_resource),
                    rank: *rank,
                    nested_workgroup: *nested_workgroup,
                    functions,
                    recoverable: &recoverable,
                    checked_slots: &checked_slots,
                };
                let lowered =
                    lower_lane_kernel(&lane, &target, KernelTier::Default, Determinism::Bounded)
                        .unwrap_or_else(|error| panic!("{} on {name} lowers: {error}", unit.entry));
                radix_kir::validate(&lowered, &target).unwrap_or_else(|errors| {
                    panic!("{} on {name} validates: {errors:?}", unit.entry)
                });
                lowered_programs.push((name, lowered));
            }
            let domain = lowered_programs
                .first()
                .and_then(|(_, lowered)| lowered.stages[0].kernel().map(|k| k.domain))
                .expect("a kernel stage");
            out.push(Kernel {
                source_name: unit_source_name(unit, functions, &lowered.interner),
                domain,
                checked_slots,
                programs: lowered_programs,
            });
        }
        Ok::<_, String>(out)
    };
    let result = if check_cli {
        crate::test_support::with_check_lowered_package_mir(&config, entry, lower)
    } else {
        crate::test_support::with_lowered_package_mir(&config, entry, lower)
    };
    result
        .expect("the package lowers")
        .expect("the kernels lower")
}

/// Write `source` to a temporary package, lower it, and lower every lane grid
/// kernel with the plan's cooperative width for each target.
fn kernels(source: &str) -> Vec<Kernel> {
    let dir = tempfile::tempdir().expect("temporary package");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("package source");
    kernels_at(&entry, false)
}

/// The one lane kernel of a single-kernel package.
fn kernel(source: &str) -> Kernel {
    let mut kernels = kernels(source);
    assert_eq!(kernels.len(), 1, "one lane kernel lowers");
    kernels.remove(0)
}

/// One buffer parameter's cells and per-axis extents, in binding order.
struct Cells<'a> {
    values: &'a [Value],
    extents: &'a [u64],
}

/// Bind every buffer parameter of the program's kernel stage from `cells`, in
/// binding order, with its extents.
fn memory(program: &radix_kir::Program, cells: &[Cells<'_>]) -> Memory {
    let mut memory = Memory::new();
    let mut next = 0usize;
    for param in program.stages[0].params() {
        let Param::Buffer {
            name,
            elem: ElemType::Value(KirType::Scalar(scalar)),
            ..
        } = param
        else {
            continue;
        };
        let bound = &cells[next];
        next += 1;
        let mut buffer = Buffer::zeroed(*scalar, bound.values.len());
        for (index, value) in bound.values.iter().enumerate() {
            buffer
                .write(
                    i128::try_from(index).expect("an index in i128"),
                    value,
                    StorePolicy::Plain,
                )
                .unwrap_or_else(|error| panic!("{name} cell {index}: {error:?}"));
        }
        memory = memory.with_buffer(name, buffer);
        for (axis, extent) in bound.extents.iter().enumerate() {
            memory = memory.with_extent(name, u8::try_from(axis).expect("an axis in u8"), *extent);
        }
    }
    assert_eq!(next, cells.len(), "every buffer parameter is bound");
    memory
}

/// The `cells` of `count` equal values.
fn repeated(value: Value, count: usize) -> Vec<Value> {
    vec![value; count]
}

/// Invoke the compiled KIR stage with the same buffers and extents as the oracle.
fn compiled(
    program: &radix_kir::Program,
    memory: &Memory,
    lanes: u32,
) -> ([u32; 4], BTreeMap<String, Vec<u8>>) {
    use radix_kir::param::{Access, BoundParam};
    use radix_kir::printer::BindingSource;
    use radix_mir_clif::kernel::abi::PackedArgRepr;

    let stage = radix_kir_clif::kir::compile_lane_stage(program, &Target::cranelift(), 0)
        .expect("compile the source KIR stage");
    let mut extents = radix_kir::size::NamedExtents::new();
    for ((name, axis), value) in &memory.extents {
        extents = extents.with(name, *axis, *value);
    }
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut names = Vec::new();
    for binding in &stage.stage.bindings {
        let (bytes, writable, name) = match &binding.source {
            BindingSource::Param(BoundParam::Buffer { name, access, .. }) => (
                memory.buffers[name].bytes().to_vec(),
                *access != Access::Read,
                Some(name.clone()),
            ),
            BindingSource::Param(BoundParam::Scalar { name, .. }) => {
                (memory.records[name].clone(), false, None)
            }
            BindingSource::Scratch(name) => {
                let scratch = program.scratch.iter().find(|s| &s.name == name).unwrap();
                let len = scratch.len.eval(&extents).unwrap() as usize
                    * scratch.elem.size_bytes() as usize;
                (vec![0; len], true, Some(name.clone()))
            }
            BindingSource::FaultRecord => (vec![0; 16], false, None),
            BindingSource::Constants(block) => {
                let mut bytes = vec![0; block.size as usize];
                for entry in &block.entries {
                    let value = match &entry.value {
                        radix_kir::ConstantValue::Extent { buffer, axis } => {
                            (memory.extents[&(buffer.clone(), *axis)] as u32)
                                .to_le_bytes()
                                .to_vec()
                        }
                        radix_kir::ConstantValue::Scalar { name, ty } => {
                            match &memory.scalars[name] {
                                Value::F32(v) => v.to_le_bytes().to_vec(),
                                Value::F64(v) => v.to_le_bytes().to_vec(),
                                Value::Int(v) => {
                                    v.to_le_bytes()[..ty.size_bytes() as usize].to_vec()
                                }
                                other => panic!("unsupported scalar {other:?}"),
                            }
                        }
                        radix_kir::ConstantValue::Window(name) => {
                            let (a, b) = memory.ranges.get(name).copied().unwrap_or((0, u32::MAX));
                            [a.to_le_bytes(), b.to_le_bytes()].concat()
                        }
                        radix_kir::ConstantValue::SlabOrigin { buffer } => {
                            let (a, b) = memory.slab_origins.get(buffer).copied().unwrap_or((0, 0));
                            [a.to_le_bytes(), b.to_le_bytes()].concat()
                        }
                    };
                    let start = entry.offset as usize;
                    bytes[start..start + value.len()].copy_from_slice(&value);
                }
                (bytes, false, None)
            }
        };
        writes.push(writable.then(|| bytes.clone()));
        reads.push(bytes);
        names.push(name);
    }
    let rows: Vec<_> = reads
        .iter()
        .zip(writes.iter_mut())
        .map(|(read, write)| PackedArgRepr {
            read: read.as_ptr(),
            scratch: write.as_mut().map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
            len: read.len(),
            element: u32::from(write.is_some()),
        })
        .collect();
    let mut status = [u32::MAX; 4];
    // SAFETY: rows and their backing allocations stay alive for the call, and
    // every writable allocation is the same length as its input snapshot.
    unsafe {
        (stage.entry())(
            0,
            u64::from(lanes),
            rows.as_ptr(),
            rows.len(),
            status.as_mut_ptr(),
        )
    };
    let output = names
        .into_iter()
        .zip(writes)
        .filter_map(|(name, bytes)| Some((name?, bytes?)))
        .collect();
    (status, output)
}

/// The `f32` values of a buffer, in order.
fn floats(values: &[Value]) -> Vec<f32> {
    values
        .iter()
        .map(|value| match value {
            Value::F32(value) => *value,
            other => panic!("not an f32: {other:?}"),
        })
        .collect()
}

/// Every output cell of `name`, in order.
fn read_all(memory: &Memory, name: &str, count: usize) -> Vec<Value> {
    let buffer = memory.buffer(name).expect("a written buffer");
    (0..count)
        .map(|index| {
            buffer
                .read(i128::try_from(index).expect("an index in i128"))
                .expect("a written cell")
        })
        .collect()
}

/// The one frame name of a run: the first buffer the program writes.
fn output(program: &radix_kir::Program) -> String {
    program.stages[0]
        .params()
        .iter()
        .find_map(|param| match param {
            Param::Buffer { name, access, .. } if *access != radix_kir::param::Access::Read => {
                Some(name.clone())
            }
            _ => None,
        })
        .expect("a written output buffer")
}

const DOMAIN: u64 = 4;

#[test]
fn a_source_nested_sum_is_exact_at_every_inner_extent() {
    let kernel = kernel(SUM_SOURCE);
    assert_eq!(kernel.domain, KernelDomain::Cooperative);
    for n in [1u64, 3, 257, 1000] {
        // Whole numbers: the defined fold is exact in `f32`.
        let values: Vec<Value> = (0..n)
            .map(|i| Value::F32(((i * 7 % 19) as f32) - 9.0))
            .collect();
        let xs = repeated(
            Value::F32(0.0),
            usize::try_from(DOMAIN).expect("a small domain"),
        );
        let out = repeated(
            Value::F32(0.0),
            usize::try_from(DOMAIN).expect("a small domain"),
        );
        let expected =
            radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &floats(&values), 256)
                .expect("the reference sum is defined");
        for (name, program) in &kernel.programs {
            let mut memory = memory(
                program,
                &[
                    Cells {
                        values: &values,
                        extents: &[n],
                    },
                    Cells {
                        values: &xs,
                        extents: &[DOMAIN],
                    },
                    Cells {
                        values: &out,
                        extents: &[DOMAIN],
                    },
                ],
            );
            let execution =
                run(program, &mut memory).unwrap_or_else(|error| panic!("{name} n={n}: {error}"));
            assert_eq!(execution.fault, None, "{name} n={n}");
            for cell in read_all(&memory, &output(program), usize::try_from(DOMAIN).unwrap()) {
                let Value::F32(actual) = cell else {
                    panic!("the sum writes f32");
                };
                assert_eq!(actual.to_bits(), expected.to_bits(), "{name} n={n}");
            }
        }
    }
}

#[test]
fn source_sum_compiled_cpu_preserves_defined_fold_order() {
    let kernel = kernel(SUM_SOURCE);
    let program = &kernel.programs[0].1;
    for n in [1usize, 255, 256, 257, 1000] {
        let input: Vec<f32> = (0..n)
            .map(|i| match i {
                0 => 1.0e20,
                1 => -1.0e20,
                256 => 3.0,
                _ => 0.0,
            })
            .collect();
        let values: Vec<Value> = input.iter().copied().map(Value::F32).collect();
        let outer = repeated(Value::F32(0.0), 4);
        let memory = memory(
            program,
            &[
                Cells {
                    values: &values,
                    extents: &[n as u64],
                },
                Cells {
                    values: &outer,
                    extents: &[4],
                },
                Cells {
                    values: &outer,
                    extents: &[4],
                },
            ],
        );
        let expected =
            radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &input, 256).unwrap();
        if n == 257 {
            let sequential = input.iter().copied().fold(0.0f32, |a, b| a + b);
            assert_ne!(expected.to_bits(), sequential.to_bits());
        }
        let (status, buffers) = compiled(program, &memory, 4);
        assert_eq!(
            status[0],
            radix_mir_clif::kernel::abi::STATUS_OK,
            "n={n}: {status:?}"
        );
        for bytes in buffers[&output(program)].chunks_exact(4) {
            let got = f32::from_le_bytes(bytes.try_into().unwrap());
            assert_eq!(got.to_bits(), expected.to_bits(), "n={n}");
        }
    }
}

/// Run one max source through both targets and compare bit patterns: the fold
/// is the defined ordered max over 256 lanes, so NaN placement and ties do not
/// depend on the extent.
fn check_max(kernel: &Kernel, values: &[f32]) {
    let cells: Vec<Value> = values.iter().copied().map(Value::F32).collect();
    let n = u64::try_from(cells.len()).expect("a small extent");
    let xs = repeated(
        Value::F32(0.0),
        usize::try_from(DOMAIN).expect("a small domain"),
    );
    let out = repeated(
        Value::F32(0.0),
        usize::try_from(DOMAIN).expect("a small domain"),
    );
    let expected = radix_kir::fold::defined_ordered(radix_kir::fold::FoldOp::Max, values, 256)
        .expect("the reference max is defined")
        .value;
    for (name, program) in &kernel.programs {
        let mut memory = memory(
            program,
            &[
                Cells {
                    values: &cells,
                    extents: &[n],
                },
                Cells {
                    values: &xs,
                    extents: &[DOMAIN],
                },
                Cells {
                    values: &out,
                    extents: &[DOMAIN],
                },
            ],
        );
        let execution =
            run(program, &mut memory).unwrap_or_else(|error| panic!("{name} {values:?}: {error}"));
        assert_eq!(execution.fault, None, "{name} {values:?}");
        for cell in read_all(&memory, &output(program), usize::try_from(DOMAIN).unwrap()) {
            let Value::F32(actual) = cell else {
                panic!("the max writes f32");
            };
            assert_eq!(actual.to_bits(), expected.to_bits(), "{name} {values:?}");
        }
    }
}

#[test]
fn a_source_nested_max_keeps_the_ordered_law_and_its_coalesce_value() {
    let kernel = kernel(MAX_SOURCE);
    assert_eq!(kernel.domain, KernelDomain::Cooperative);
    // Whole-number extents, with the maximum above the coalesce value.
    for n in [1u64, 3, 257, 1000] {
        let values: Vec<f32> = (0..n).map(|i| ((i * 5 % 17) as f32) - 3.0).collect();
        check_max(&kernel, &values);
    }
    // The ordered law: a NaN loses to a number, every value negative leaves the
    // maximum below the coalesce value, a tie keeps one value, and an all-NaN
    // source answers its coalesce value.
    for values in [
        &[1.0f32, 5.0, -3.0, 5.0, 2.0][..],
        &[1.0, f32::NAN, 3.0],
        &[f32::NAN, f32::NAN, f32::NAN],
        &[f32::NAN, 2.0, f32::NAN],
        &[-7.0, -2.0, -9.0],
    ] {
        check_max(&kernel, values);
    }
}

#[test]
fn a_source_nested_argmax_keeps_the_lowest_index_and_its_coalesce_value() {
    let kernel = kernel(ARGMAX_SOURCE);
    assert_eq!(kernel.domain, KernelDomain::Cooperative);
    // Whole-number extents: a tie keeps the first index; the source is scaled so
    // the same cases run at 1, 3, 257 and 1000 cells.
    for n in [1u64, 3, 257, 1000] {
        let values: Vec<Value> = (0..n)
            .map(|i| Value::F32(((i * 11 % 23) as f32) - 11.0))
            .collect();
        let expected = radix_kir::fold::defined_ordered(
            radix_kir::fold::FoldOp::ArgMax,
            &floats(&values),
            256,
        )
        .expect("the reference argmax is defined")
        .coordinates[0];
        let xs = repeated(
            Value::F32(0.0),
            usize::try_from(DOMAIN).expect("a small domain"),
        );
        let out = repeated(
            Value::Int(0),
            usize::try_from(DOMAIN).expect("a small domain"),
        );
        for (name, program) in &kernel.programs {
            let mut memory = memory(
                program,
                &[
                    Cells {
                        values: &values,
                        extents: &[n],
                    },
                    Cells {
                        values: &xs,
                        extents: &[DOMAIN],
                    },
                    Cells {
                        values: &out,
                        extents: &[DOMAIN],
                    },
                ],
            );
            let execution =
                run(program, &mut memory).unwrap_or_else(|error| panic!("{name} n={n}: {error}"));
            assert_eq!(execution.fault, None, "{name} n={n}");
            for cell in read_all(&memory, &output(program), usize::try_from(DOMAIN).unwrap()) {
                let Value::Int(actual) = cell else {
                    panic!("the argmax writes an integer index");
                };
                assert_eq!(actual, i128::from(expected), "{name} n={n}");
            }
        }
    }
    // The identities, spelled out: a tie keeps index 1, a NaN loses to a
    // number, and an all-NaN source answers its first index, 0.
    let cases: [(&[f32], i128); 3] = [
        (&[1.0, 5.0, -3.0, 5.0, 2.0], 1),
        (&[1.0, f32::NAN, 3.0], 2),
        (&[f32::NAN, f32::NAN, f32::NAN], 0),
    ];
    for (values, expected) in cases {
        let cells: Vec<Value> = values.iter().copied().map(Value::F32).collect();
        let n = u64::try_from(cells.len()).expect("a small extent");
        let xs = repeated(
            Value::F32(0.0),
            usize::try_from(DOMAIN).expect("a small domain"),
        );
        let out = repeated(
            Value::Int(0),
            usize::try_from(DOMAIN).expect("a small domain"),
        );
        for (name, program) in &kernel.programs {
            let mut memory = memory(
                program,
                &[
                    Cells {
                        values: &cells,
                        extents: &[n],
                    },
                    Cells {
                        values: &xs,
                        extents: &[DOMAIN],
                    },
                    Cells {
                        values: &out,
                        extents: &[DOMAIN],
                    },
                ],
            );
            let execution = run(program, &mut memory)
                .unwrap_or_else(|error| panic!("{name} {values:?}: {error}"));
            assert_eq!(execution.fault, None, "{name} {values:?}");
            for cell in read_all(&memory, &output(program), usize::try_from(DOMAIN).unwrap()) {
                assert_eq!(cell, Value::Int(expected), "{name} {values:?}");
            }
        }
    }
}

#[test]
fn two_source_nested_sites_lower_two_folds() {
    let kernel = kernel(TWO_SITES);
    let values = [1.5f32, 2.0, -0.5, 4.0, 0.25];
    let cells: Vec<Value> = values.iter().copied().map(Value::F32).collect();
    let sum = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &values, 256)
        .expect("the reference sum is defined");
    let max = radix_kir::fold::defined_ordered(radix_kir::fold::FoldOp::Max, &values, 256)
        .expect("the reference max is defined")
        .value;
    let domain = usize::try_from(DOMAIN).expect("a small domain");
    let xs = repeated(Value::F32(0.0), domain);
    let out = repeated(Value::F32(0.0), domain);
    for (name, program) in &kernel.programs {
        let stage = program.stages[0].kernel().expect("a kernel stage");
        let folds = stage
            .body
            .iter()
            .filter(|statement| matches!(statement, radix_kir::Stmt::Fold(_)))
            .count();
        assert_eq!(folds, 2, "{name}: one fold per nested site");
        let writes: Vec<String> = program.stages[0]
            .params()
            .iter()
            .filter_map(|param| match param {
                Param::Buffer { name, access, .. } if *access != radix_kir::param::Access::Read => {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(writes.len(), 2, "{name}: one written buffer per site");
        let mut memory = memory(
            program,
            &[
                Cells {
                    values: &cells,
                    extents: &[u64::try_from(cells.len()).unwrap()],
                },
                Cells {
                    values: &xs,
                    extents: &[DOMAIN],
                },
                Cells {
                    values: &out,
                    extents: &[DOMAIN],
                },
                Cells {
                    values: &out,
                    extents: &[DOMAIN],
                },
            ],
        );
        let execution = run(program, &mut memory).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(execution.fault, None, "{name}");
        let mut found: Vec<u32> = Vec::new();
        for buffer in &writes {
            for cell in read_all(&memory, buffer, domain) {
                let Value::F32(actual) = cell else {
                    panic!("the two-site kernel writes f32");
                };
                if !found.contains(&actual.to_bits()) {
                    found.push(actual.to_bits());
                }
            }
        }
        let mut expected = vec![sum.to_bits(), max.to_bits()];
        found.sort_unstable();
        expected.sort_unstable();
        assert_eq!(found, expected, "{name}: a sum fold and a max fold");
    }
}

#[test]
fn a_parameter_driven_checked_index_reports_its_bounds_site() {
    let kernel = kernel(CHECKED_INDEX);
    let src = [1.0f32, 2.0, 3.0, 4.0];
    let src_cells: Vec<Value> = src.iter().copied().map(Value::F32).collect();
    let xs = repeated(Value::F32(0.0), usize::try_from(DOMAIN).unwrap());
    let at = [7i32];
    let at_cells: Vec<Value> = at
        .iter()
        .copied()
        .map(|value| Value::Int(i128::from(value)))
        .collect();
    let out = repeated(Value::F32(0.0), usize::try_from(DOMAIN).unwrap());
    // Both targets lower and validate the checked read (see `kernels`). The
    // bounds check runs on the device tier: the CPU tier binds no element
    // counts, so it reads indexes unchecked.
    let (name, program) = kernel
        .programs
        .iter()
        .find(|(name, _)| *name == "metal")
        .expect("the metal program");
    let mut memory = memory(
        program,
        &[
            Cells {
                values: &src_cells,
                extents: &[u64::try_from(src.len()).unwrap()],
            },
            Cells {
                values: &xs,
                extents: &[DOMAIN],
            },
            Cells {
                values: &at_cells,
                extents: &[],
            },
            Cells {
                values: &out,
                extents: &[DOMAIN],
            },
        ],
    );
    let Execution { fault, .. } =
        run(program, &mut memory).unwrap_or_else(|error| panic!("{name}: {error}"));
    let report = fault.unwrap_or_else(|| panic!("{name}: the checked read faults"));
    assert_eq!(report.lane, 0, "{name}");
    assert_eq!(
        report.kind,
        radix_kir_oracle::FaultKind::Explicit {
            code: FAULT_FATAL_BOUNDS,
            detail: Some(Value::Int(7)),
        },
        "{name}"
    );
}

#[test]
fn a_checked_narrowing_store_before_the_reduce_faults_its_lane() {
    let kernel = kernel(NARROWING_STORE);
    let src = [1.0f32, 2.0, 3.0, 4.0];
    let src_cells: Vec<Value> = src.iter().copied().map(Value::F32).collect();
    let xs = repeated(Value::F32(0.0), usize::try_from(DOMAIN).unwrap());
    let vals = [1i32, 2, 200];
    let val_cells: Vec<Value> = vals
        .iter()
        .copied()
        .map(|value| Value::Int(i128::from(value)))
        .collect();
    let narrow = repeated(Value::Int(0), usize::try_from(DOMAIN).unwrap());
    let out = repeated(Value::F32(0.0), usize::try_from(DOMAIN).unwrap());
    for (name, program) in &kernel.programs {
        let mut memory = memory(
            program,
            &[
                Cells {
                    values: &src_cells,
                    extents: &[u64::try_from(src.len()).unwrap()],
                },
                Cells {
                    values: &xs,
                    extents: &[DOMAIN],
                },
                Cells {
                    values: &val_cells,
                    extents: &[DOMAIN],
                },
                Cells {
                    values: &narrow,
                    extents: &[DOMAIN],
                },
                Cells {
                    values: &out,
                    extents: &[DOMAIN],
                },
            ],
        );
        let Execution { fault, .. } =
            run(program, &mut memory).unwrap_or_else(|error| panic!("{name}: {error}"));
        let report = fault.unwrap_or_else(|| panic!("{name}: the narrowing store faults"));
        // The store's narrowing is a checked site: the fault names its
        // fault-record slot, not a bare arithmetic code.
        assert_eq!(
            report.kind,
            radix_kir_oracle::FaultKind::Explicit {
                code: kernel.checked_slots[0],
                detail: None,
            },
            "{name}"
        );
        // The lanes below the overflowing one stored; the faulting lane did not.
        let narrow = read_all(&memory, "b3", usize::try_from(DOMAIN).unwrap());
        assert_eq!(narrow[0], Value::Int(2), "{name}");
        assert_eq!(narrow[2], Value::Int(0), "{name}");
    }
}

/// A reduction with no coordinate binders cannot reach KIR: MIR lowering
/// refuses the source before the nested call exists, whether the source is
/// unshaped or literal-shaped.
#[test]
fn a_rank_zero_reduction_over_an_unshaped_source_is_refused_before_kir() {
    for source in [RANK_ZERO_UNSHAPED, RANK_ZERO_SHAPED] {
        let dir = tempfile::tempdir().expect("temporary package");
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, source).expect("package source");
        let config = radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif);
        let diagnostics =
            match crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
                let _ = super::device_program_with_emissions(
                    &lowered.validated,
                    &lowered.interner,
                    &lowered.companions,
                    &lowered.device_function_metadata,
                    &DeviceProgramBuildOptions::default(),
                    None,
                );
            }) {
                Ok(()) => panic!("MIR admitted a nested source with no coordinate binders"),
                Err(diagnostics) => diagnostics,
            };
        assert!(
            diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id
                    == Some(radix::module::diagnostics::DiagnosticId::PackageBuildFailed)
                    && crate::test_support::diagnostic_has_arg(
                        diagnostic,
                        "issue",
                        "unsupported_mir_lowering_thread_lane_reduce_over_a_source_that_is_not_a_ranked_tensor",
                    )
            }),
            "{diagnostics:?}"
        );
    }
}

/// The first refusal of the package's one lane grid kernel, lowered with the
/// cooperative width.
fn refusal(source: &str) -> LowerError {
    let dir = tempfile::tempdir().expect("temporary package");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("package source");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap_or_else(|diagnostics| panic!("device program: {diagnostics:?}"))
        .expect("the package admits a device kernel");
        let context = lowered.validated.validation();
        let functions = &lowered.validated.program().functions;
        for (unit, emission) in program.kernels.iter().zip(&emissions) {
            let CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                ..
            } = &unit.plan
            else {
                continue;
            };
            let (recoverable, checked_slots) =
                super::kir_lane::fault_slots(unit, emission, context);
            let lane = LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(*source_resource),
                rank: *rank,
                nested_workgroup: Some(256),
                functions,
                recoverable: &recoverable,
                checked_slots: &checked_slots,
            };
            return match lower_lane_kernel(
                &lane,
                &Target::metal(),
                KernelTier::Default,
                Determinism::Bounded,
            ) {
                Ok(_) => panic!("{} lowered instead of refusing", unit.entry),
                Err(error) => error,
            };
        }
        panic!("the package has no lane grid kernel");
    })
    .expect("the package lowers")
}

/// A source can read a tensor it writes and a decimal sum can nest in a lane
/// loop, so those refusals come from source and hold in the cooperative form.
///
/// The other three refusals have no cooperative source spelling that reaches
/// the KIR check:
/// - A rank-zero reduction over an unshaped source is refused earlier by MIR
///   lowering, so `a_rank_zero_reduction_over_an_unshaped_source_is_refused_before_kir`
///   asserts its diagnostic identity (`PKG001` and the MIR issue) instead.
/// - An extent that is not the source's cannot be written: `apud` binds
///   coordinate identifiers only and the extents come from the source's type.
///   Its KIR identity stays in `radix-kir-lower` `lane/nested_test.rs`
///   `nested_call_refusals_keep_their_identities`, and the nearest source
///   spelling, a local tensor source, is refused first as a body that reads a
///   buffer it writes (below).
/// - Source block term bodies lower through a function term helper, which
///   staged nested terms admit and execute (covered by
///   `source_nested_reduction_term_with_statements_runs_via_staged_terms`
///   below); the inline-term-body statement refusal remains pinned in
///   `radix-kir-lower` `lane/nested_test.rs`.
#[test]
fn source_nested_reduction_refusals_keep_their_identities() {
    let refused = |form: &str| LowerError::Unsupported {
        form: form.into(),
        class: RefusalClass::NotYet,
    };
    assert_eq!(
        refusal(READS_ITS_WRITE),
        refused("a nested reduction in a lane body that reads a tensor it writes")
    );
    // A local tensor source is the nearest source spelling of a source that is
    // not a kernel parameter; writing the local and then reading it is caught
    // first, before the extent guard can see that it has no bound extent.
    assert_eq!(
        refusal(LOCAL_SOURCE),
        refused("a nested reduction in a lane body that reads a tensor it writes")
    );
    assert_eq!(
        refusal(D64_SUM),
        refused("a d64 nested reduction sum or product")
    );
}

const TWO_HELPER_SITES: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn two_helpers<size M, size N>(tf32[M] src, tf32[N] xs, mut tf32[N] first, mut tf32[N] second, mut tf32[N] later) → void {
    for from xs at [i] thread lane let v {
        let f32 a ← reduce via sum from src at [k] thread lane let x {
            let f32 t ← x * 2.0
            return t + v
        }
        let f32 b ← reduce via sum from src at [k] thread lane let x {
            let f32 t ← x * 3.0
            return t - v
        }
        let f32 live ← a * 2.0 + b
        first[[i]] ← a
        second[[i]] ← b
        later[[i]] ← live
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[4] xs ← tf32[4] {}
    mut tf32[4] a ← tf32[4] {}
    mut tf32[4] b ← tf32[4] {}
    mut tf32[4] c ← tf32[4] {}
    two_helpers(src, xs, mut a, mut b, mut c)
}
"#;

#[test]
fn two_staged_helper_sites_preserve_live_locals() {
    let kernel = kernel(TWO_HELPER_SITES);
    let program = &kernel.programs[0].1;
    assert_eq!(
        program
            .scratch
            .iter()
            .filter(|s| s.name.starts_with("nested_terms"))
            .count(),
        2
    );
    let source = [
        Value::F32(1.0),
        Value::F32(2.0),
        Value::F32(3.0),
        Value::F32(4.0),
    ];
    let outer = [
        Value::F32(1.0),
        Value::F32(2.0),
        Value::F32(3.0),
        Value::F32(4.0),
    ];
    let zero = repeated(Value::F32(0.0), 4);
    let mut mem = memory(
        program,
        &[
            Cells {
                values: &source,
                extents: &[4],
            },
            Cells {
                values: &outer,
                extents: &[4],
            },
            Cells {
                values: &zero,
                extents: &[4],
            },
            Cells {
                values: &zero,
                extents: &[4],
            },
            Cells {
                values: &zero,
                extents: &[4],
            },
        ],
    );
    let (status, native) = compiled(program, &mem, 4);
    assert_eq!(
        status[0],
        radix_mir_clif::kernel::abi::STATUS_OK,
        "{status:?}"
    );
    assert_eq!(run(program, &mut mem).unwrap().fault, None);
    let outputs: Vec<_> = program.stages[0]
        .params()
        .iter()
        .filter_map(|p| match p {
            Param::Buffer { name, access, .. } if *access != radix_kir::param::Access::Read => {
                Some(name)
            }
            _ => None,
        })
        .collect();
    assert_eq!(outputs.len(), 3);
    for i in 0..4 {
        let a = 20.0 + 4.0 * (i as f32 + 1.0);
        let b = 30.0 - 4.0 * (i as f32 + 1.0);
        for (name, expected) in outputs.iter().zip([a, b, a * 2.0 + b]) {
            assert_eq!(
                mem.buffer(name).unwrap().read(i as i128).unwrap(),
                Value::F32(expected)
            );
            let got = f32::from_le_bytes(native[*name][i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(got, expected, "{name} row {i}");
        }
    }
}

const FAULTING_HELPER: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn helper_fault<size M, size N>(tf32[M] src, tf32[N] xs, ti32[N] indices, mut tf32[N] out) → void {
    for from xs at [i] thread lane {
        let i32 at ← indices[[i]]
        out[[i]] ← reduce via sum from src at [k] thread lane let x {
            let f32 picked ← src[[at]]
            return x + picked
        }
    }
}

main {
    let tf32[4] src ← tf32[4] {}
    let tf32[4] xs ← tf32[4] {}
    let ti32[4] indices ← ti32[4] {}
    mut tf32[4] out ← tf32[4] {}
    helper_fault(src, xs, indices, mut out)
}
"#;

#[test]
fn compiled_cpu_reports_nested_helper_bounds_fault() {
    let kernel = kernel(FAULTING_HELPER);
    let program = &kernel.programs[0].1;
    let zero = repeated(Value::F32(0.0), 4);
    let indices = repeated(Value::Int(4), 4);
    let mem = memory(
        program,
        &[
            Cells {
                values: &zero,
                extents: &[4],
            },
            Cells {
                values: &zero,
                extents: &[4],
            },
            Cells {
                values: &indices,
                extents: &[4],
            },
            Cells {
                values: &zero,
                extents: &[4],
            },
        ],
    );
    let (status, _) = compiled(program, &mem, 4);
    use radix_mir_clif::kernel::abi;
    assert_eq!(status, [abi::STATUS_FATAL, 0, abi::FATAL_BOUNDS, 0]);
}

/// Source block term bodies lower through a function term helper and execute
/// via staged nested terms on both Cranelift and Metal.
#[test]
fn source_nested_reduction_term_with_statements_runs_via_staged_terms() {
    let kernel = kernel(TERM_STATEMENTS);
    assert_eq!(kernel.domain, KernelDomain::Cooperative);
    // `TERM_STATEMENTS` monomorphizes `M = 4`, `N = 3`.
    let src = [1.5f32, -2.0, 4.0, 0.5];
    let values: Vec<Value> = src.iter().copied().map(Value::F32).collect();
    let doubled: Vec<f32> = src.iter().map(|v| v * 2.0).collect();
    let expected = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &doubled, 256)
        .expect("the reference sum is defined");
    let outer: u64 = 3;
    let xs = repeated(
        Value::F32(0.0),
        usize::try_from(outer).expect("a small domain"),
    );
    let out = repeated(
        Value::F32(0.0),
        usize::try_from(outer).expect("a small domain"),
    );
    let n = u64::try_from(src.len()).expect("a small extent");
    for (name, program) in &kernel.programs {
        assert!(
            program
                .scratch
                .iter()
                .any(|scratch| scratch.name.starts_with("nested_terms")),
            "{name}: expected staged nested_terms scratch"
        );
        let mut memory = memory(
            program,
            &[
                Cells {
                    values: &values,
                    extents: &[n],
                },
                Cells {
                    values: &xs,
                    extents: &[outer],
                },
                Cells {
                    values: &out,
                    extents: &[outer],
                },
            ],
        );
        let execution = run(program, &mut memory).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(execution.fault, None, "{name}");
        for cell in read_all(&memory, &output(program), usize::try_from(outer).unwrap()) {
            let Value::F32(actual) = cell else {
                panic!("the sum writes f32");
            };
            assert_eq!(actual.to_bits(), expected.to_bits(), "{name}");
        }
    }
}

fn metal_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 32 * 1024,
        collective_width: 32,
        unified_memory: false,
    }
}

fn cpu_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 0,
        collective_width: 0,
        unified_memory: true,
    }
}

/// The lane kernels of the package at `entry` as the given device's KIR units
/// route them, paired with a map from entry symbol to source function name.
fn units_at_device(
    entry: &std::path::Path,
    device: (DeviceClass, DeviceCapabilities),
    check_cli: bool,
) -> (super::KirRowUnits, BTreeMap<String, String>) {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let route = |lowered: &radix::module::mir::LoweredMirUnit<'_>| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap_or_else(|diagnostics| panic!("device program: {diagnostics:?}"))
        .expect("the package admits a device kernel");
        let functions = &lowered.validated.program().functions;
        let names: BTreeMap<String, String> = program
            .kernels
            .iter()
            .map(|unit| {
                (
                    unit.entry.clone(),
                    unit_source_name(unit, functions, &lowered.interner),
                )
            })
            .collect();
        let emissions: BTreeMap<String, KernelEmission> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        let mut sink = if device.0 == DeviceClass::Cpu {
            super::ModuleSink::cpu(Vec::new())
        } else {
            super::ModuleSink::default()
        };
        let _metal_emitter = crate::device_kernels_metal::replay::enter();
        let units = super::kir_lane_units(
            &program.kernels,
            &emissions,
            functions,
            lowered.validated.validation(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            device,
            false,
            None,
            &mut sink,
        )
        .expect("lane units");
        (units, names)
    };
    let result = if check_cli {
        crate::test_support::with_check_lowered_package_mir(&config, entry, route)
    } else {
        crate::test_support::with_lowered_package_mir(&config, entry, route)
    };
    result.expect("the package lowers")
}

/// The lane kernels of the package at `entry` as the Metal device's KIR units
/// route them.
fn units_at(entry: &std::path::Path) -> super::KirRowUnits {
    units_at_device(
        entry,
        (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
        false,
    )
    .0
}

fn corpus_device_package(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

/// Run the acceptance package's source kernels through both executable KIR paths.
#[test]
fn corpus_nested_kernels_match_serial_f64_on_oracle_and_compiled_cpu() {
    let kernels = kernels_at(&corpus_device_package("l-nested-reduce"), true);
    for n in [1usize, 300, 960] {
        let a: Vec<f32> = (0..n)
            .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.03125)
            .collect();
        let b: Vec<f32> = (0..n)
            .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.0625)
            .collect();
        let outer = [0.75f32, 1.0, 1.25, 1.5];
        let row: Vec<_> = a.iter().copied().map(Value::F32).collect();
        let row_b: Vec<_> = b.iter().copied().map(Value::F32).collect();
        let outer_values: Vec<_> = outer.iter().copied().map(Value::F32).collect();
        let zero = repeated(Value::F32(0.0), 4);
        let integers: Vec<_> = (0..n)
            .map(|i| Value::Int((i as i128 % 5 - 2) * 1_000_000_000 + i as i128))
            .collect();
        let integer_zero = repeated(Value::Int(0), 4);
        let inner_extent = [n as u64];
        for name in ["rms_norm", "softmax_stats", "dot_rows", "sum_i64"] {
            let kernel = kernels.iter().find(|k| k.source_name == name).unwrap();
            let program = &kernel.programs[0].1;
            let cells = match name {
                "rms_norm" => vec![
                    Cells {
                        values: &row,
                        extents: &inner_extent,
                    },
                    Cells {
                        values: &outer_values,
                        extents: &[4],
                    },
                    Cells {
                        values: &zero,
                        extents: &[4],
                    },
                ],
                "softmax_stats" => vec![
                    Cells {
                        values: &row,
                        extents: &inner_extent,
                    },
                    Cells {
                        values: &outer_values,
                        extents: &[4],
                    },
                    Cells {
                        values: &zero,
                        extents: &[4],
                    },
                    Cells {
                        values: &zero,
                        extents: &[4],
                    },
                ],
                "dot_rows" => vec![
                    Cells {
                        values: &row,
                        extents: &inner_extent,
                    },
                    Cells {
                        values: &row_b,
                        extents: &inner_extent,
                    },
                    Cells {
                        values: &outer_values,
                        extents: &[4],
                    },
                    Cells {
                        values: &zero,
                        extents: &[4],
                    },
                ],
                _ => vec![
                    Cells {
                        values: &integers,
                        extents: &inner_extent,
                    },
                    Cells {
                        values: &outer_values,
                        extents: &[4],
                    },
                    Cells {
                        values: &integer_zero,
                        extents: &[4],
                    },
                ],
            };
            let mut mem = memory(program, &cells);
            for param in program.stages[0].params() {
                if let Param::Scalar {
                    name,
                    ty: KirType::Scalar(_),
                } = param
                {
                    mem = mem.with_scalar(name, Value::F32(n as f32));
                }
            }
            let (status, native) = compiled(program, &mem, 4);
            assert_eq!(
                status[0],
                radix_mir_clif::kernel::abi::STATUS_OK,
                "{name} n={n}: {status:?}"
            );
            let execution = run(program, &mut mem).unwrap();
            assert_eq!(execution.fault, None, "{name} n={n}");
            let outputs: Vec<_> = program.stages[0]
                .params()
                .iter()
                .filter_map(|p| match p {
                    Param::Buffer { name, access, .. }
                        if *access != radix_kir::param::Access::Read =>
                    {
                        Some(name)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                outputs.len(),
                if name == "softmax_stats" { 2 } else { 1 },
                "{name}"
            );
            let ss: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum();
            let dot: f64 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum();
            for i in 0..4 {
                if name == "sum_i64" {
                    let want: i128 = integers.iter().map(|v| v.as_int().unwrap()).sum();
                    assert_eq!(
                        mem.buffer(outputs[0])
                            .unwrap()
                            .read(i as i128)
                            .unwrap()
                            .as_int(),
                        Some(want)
                    );
                    let bytes = &native[outputs[0]][i * 8..i * 8 + 8];
                    assert_eq!(
                        i128::from(i64::from_le_bytes(bytes.try_into().unwrap())),
                        want
                    );
                    continue;
                }
                let bias = f64::from(outer[i]);
                let top = a
                    .iter()
                    .map(|x| f64::from(*x) + bias)
                    .fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = a.iter().map(|x| (f64::from(*x) + bias - top).exp()).sum();
                let expected = match name {
                    "rms_norm" => vec![bias / (ss / n as f64 + 0.00001).sqrt()],
                    "softmax_stats" => vec![top, sum],
                    _ => vec![dot + bias],
                };
                for (output, want) in outputs.iter().zip(expected) {
                    let oracle = f64::from(
                        mem.buffer(output)
                            .unwrap()
                            .read(i as i128)
                            .unwrap()
                            .as_f32()
                            .unwrap(),
                    );
                    let bytes = &native[*output][i * 4..i * 4 + 4];
                    let cpu = f64::from(f32::from_le_bytes(bytes.try_into().unwrap()));
                    for (route, got) in [("oracle", oracle), ("cpu", cpu)] {
                        assert!(
                            (got - want).abs()
                                <= radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * want.abs(),
                            "{name} n={n} row={i} {output} {route}: {got} != {want}"
                        );
                    }
                }
            }
        }
    }
}

/// The cooperative plan reaches `kir_lane_units` from source: the sum, max and
/// argmax kernels are printed, not kept in `not_yet`.
#[test]
fn a_source_nested_reduction_routes_through_kir_lane_units() {
    let dir = tempfile::tempdir().expect("temporary package");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, REDUCTIONS).expect("package source");
    let out = units_at(&entry);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_eq!(
        out.units.len(),
        3,
        "the sum, max and argmax kernels all print: {:?}",
        out.not_yet
    );
}

/// The `corpus/device/c4-nested-reduce` package's `nsum`, `nmax` and `nargmax`
/// kernels lower under `KernelDomain::Cooperative` and route through KIR on
/// both the CPU and Metal targets rather than falling back to the old emitter.
#[test]
fn c4_nested_reduce_corpus_kernels_route_through_kir() {
    let package = corpus_device_package("c4-nested-reduce");
    let lowered = kernels_at(&package, true);
    let mut entries: Vec<&str> = lowered
        .iter()
        .map(|kernel| kernel.source_name.as_str())
        .collect();
    entries.sort_unstable();
    assert_eq!(entries, ["nargmax", "nmax", "nsum"]);
    for kernel in &lowered {
        assert_eq!(
            kernel.domain,
            KernelDomain::Cooperative,
            "{}: lowers as a cooperative workgroup fold",
            kernel.source_name
        );
    }
    for (label, device) in [
        ("cpu", (DeviceClass::Cpu, cpu_caps())),
        (
            "metal",
            (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
        ),
    ] {
        let (out, names) = units_at_device(&package, device, true);
        assert!(out.refused.is_empty(), "{label}: {:?}", out.refused);
        assert!(out.not_yet.is_empty(), "{label}: {:?}", out.not_yet);
        let mut routed: Vec<&str> = out
            .units
            .keys()
            .map(|entry| names[entry].as_str())
            .collect();
        routed.sort_unstable();
        assert_eq!(
            routed,
            ["nargmax", "nmax", "nsum"],
            "{label}: all three nested reduction kernels route through KIR"
        );
    }
}

/// The `corpus/device/c4-nested-reduce-fault` package's pre-reduce throwing
/// kernel lowers under `KernelDomain::Cooperative` and routes through KIR on
/// both the CPU and Metal targets.
#[test]
fn c4_nested_reduce_fault_corpus_kernel_routes_through_kir() {
    let package = corpus_device_package("c4-nested-reduce-fault");
    let lowered = kernels_at(&package, true);
    assert_eq!(lowered.len(), 1);
    assert_eq!(lowered[0].source_name, "guarded_sum");
    assert_eq!(lowered[0].domain, KernelDomain::Cooperative);
    for (label, device) in [
        ("cpu", (DeviceClass::Cpu, cpu_caps())),
        (
            "metal",
            (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
        ),
    ] {
        let (out, names) = units_at_device(&package, device, true);
        assert!(out.refused.is_empty(), "{label}: {:?}", out.refused);
        assert!(out.not_yet.is_empty(), "{label}: {:?}", out.not_yet);
        let routed: Vec<&str> = out
            .units
            .keys()
            .map(|entry| names[entry].as_str())
            .collect();
        assert_eq!(
            routed,
            ["guarded_sum"],
            "{label}: pre-reduce fault kernel routes through KIR"
        );
    }
}
