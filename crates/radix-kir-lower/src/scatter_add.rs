//! Table-row scatter-add through KIR: independent ID validation followed by
//! one-owner-per-output-element ordered accumulation.
//!
//! A [`ScatterAddSpec`] states the destination table's row extent `V` and row
//! width `D`, the update/id count `T` as [`Size`]s, the operand parameters, and
//! the element type shared by updates and output. [`build`] emits one two-stage
//! program:
//!
//! 1. **ID-bounds validation** (`<name>.scatter_add.validate_ids`): one lane per
//!    id index `t ∈ 0..T`, independent of `D`, faulting with
//!    [`FAULT_FATAL_GATHER_BOUNDS`] (unsigned ids) or
//!    [`FAULT_FATAL_GATHER_SIGNED_BOUNDS`] (signed ids) and the packed 64-bit
//!    `(V + 1) << 32 | (id & 0xffff_ffff)` detail whenever an id is negative or
//!    at/past `V`. Because this stage launches over `T` alone, invalid ids still
//!    fault when `D == 0` at run time.
//! 2. **Ordered accumulation** (`<name>.scatter_add.accumulate`): one lane per
//!    output element `(row, col)` over `V × D`. Each output cell has a single
//!    writer (no atomics) that initializes its accumulator to `0.0`, scans
//!    `t = 0..T` in ascending source order, adds `updates[t, col]` whenever
//!    `ids[t] == row`, and writes `output[row * D + col]`. Untouched rows and
//!    empty update inputs (`T == 0`) naturally write exact `0.0`.
//!
//! The validation stage's fault is a gather-bounds fault, so a host that
//! already names gather ids and table rows reads it the same way.

use crate::LowerError;
use crate::row_stats::{min, size_expr};
use radix_kir::build::expr::{
    add, and, bit_and, bit_or, convert, div, eq, extract, ge, group_x, index, lit_float, lit_i32,
    lit_u32, lit_u64, lt, mul, or, rem, select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, Determinism, FAULT_FATAL_GATHER_BOUNDS, FAULT_FATAL_GATHER_SIGNED_BOUNDS, KernelTier,
    Launch, OwnedWrite, Program, ScalarType, Size, StageSpan, Target, WriteTarget,
};

/// Default maximum lanes per workgroup for both the ID-validation and
/// accumulation stages; targets with a smaller `max_workgroup` clamp to
/// `target.max_workgroup`.
pub const SCATTER_ADD_LANES: u32 = 128;

/// Name of the elements window `Range` parameter owned by the accumulation stage.
pub const SCATTER_ADD_WINDOW: &str = "elements";

/// One scatter-add kernel parameter, in binding order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScatterAddParam {
    /// Row indices, rank-1 `u32`, read.
    Ids(String),
    /// Row indices, rank-1 signed `i32`, read.
    SignedIds(String),
    /// Source update rows `[T, D]`, read.
    Updates(String, ScalarType),
    /// Destination accumulated rows `[V, D]`, written.
    Output(String, ScalarType),
    /// A logical extent bound by the dispatcher.
    Extent { buffer: String, axis: u8 },
}

/// Shape, parameter bindings, and element type of a scatter-add KIR program.
#[derive(Debug, Clone, PartialEq)]
pub struct ScatterAddSpec {
    pub name: String,
    /// Destination row count `V`; ids must satisfy `0 <= id < V`.
    pub result_rows: Size,
    /// Row width `D` shared by updates `[T, D]` and output `[V, D]`.
    pub result_cols: Size,
    /// Update / id count `T`.
    pub id_count: Size,
    /// Parameters in binding order.
    pub params: Vec<ScatterAddParam>,
    /// Floating-point element type shared by updates and output.
    pub elem: ScalarType,
    pub determinism: Determinism,
}

impl ScatterAddSpec {
    /// The parameter name of the row-id vector, if present.
    #[must_use]
    pub fn ids_name(&self) -> Option<&str> {
        self.params.iter().find_map(|param| match param {
            ScatterAddParam::Ids(name) | ScatterAddParam::SignedIds(name) => Some(name.as_str()),
            _ => None,
        })
    }
}

/// Accumulator scalar type for exact source-order addition.
///
/// `f32` accumulates in `f32` (matching the AIR `f32` oracle bit-for-bit);
/// `f64` accumulates in `f64`; narrow floats (`f16` / `bf16`) widen to `f32`
/// per addition and round back to storage precision at store.
fn accumulator_scalar(elem: ScalarType) -> Option<ScalarType> {
    match elem {
        ScalarType::F16 | ScalarType::Bf16 | ScalarType::F32 => Some(ScalarType::F32),
        ScalarType::F64 => Some(ScalarType::F64),
        _ => None,
    }
}

/// Build the two-stage scatter-add program for `target` at `tier`.
///
/// # Errors
///
/// Returns [`LowerError::Shape`] for a non-float element type, mismatched
/// updates/output element types, duplicate or missing required parameters, or
/// a target whose `max_workgroup` is zero.
pub fn build(
    spec: &ScatterAddSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let acc_scalar =
        accumulator_scalar(spec.elem).ok_or(shape("a scatter-add operand that is not a float"))?;
    if target.max_workgroup == 0 {
        return Err(shape("target maximum workgroup is zero"));
    }
    let lanes = SCATTER_ADD_LANES.min(target.max_workgroup);

    let mut ids_param: Option<(String, bool)> = None;
    let mut updates_param: Option<String> = None;
    let mut output_param: Option<String> = None;
    let mut extents: Vec<(String, u8)> = Vec::new();

    for param in &spec.params {
        match param {
            ScatterAddParam::Ids(param_name) => {
                if ids_param.is_some() {
                    return Err(shape("duplicate scatter-add ids parameter"));
                }
                ids_param = Some((param_name.clone(), false));
            }
            ScatterAddParam::SignedIds(param_name) => {
                if ids_param.is_some() {
                    return Err(shape("duplicate scatter-add ids parameter"));
                }
                ids_param = Some((param_name.clone(), true));
            }
            ScatterAddParam::Updates(param_name, elem) => {
                if updates_param.is_some() {
                    return Err(shape("duplicate scatter-add updates parameter"));
                }
                if *elem != spec.elem {
                    return Err(shape(
                        "a scatter-add updates buffer of another element type",
                    ));
                }
                updates_param = Some(param_name.clone());
            }
            ScatterAddParam::Output(param_name, elem) => {
                if output_param.is_some() {
                    return Err(shape("duplicate scatter-add output parameter"));
                }
                if *elem != spec.elem {
                    return Err(shape("a scatter-add output buffer of another element type"));
                }
                output_param = Some(param_name.clone());
            }
            ScatterAddParam::Extent { buffer, axis } => {
                extents.push((buffer.clone(), *axis));
            }
        }
    }

    let (ids_name, signed_ids) = ids_param.ok_or(shape("no ids parameter"))?;
    let updates_name = updates_param.ok_or(shape("no updates parameter"))?;
    let output_name = output_param.ok_or(shape("no output parameter"))?;

    let validate_kernel = build_validate_ids_stage(
        spec,
        &ids_name,
        signed_ids,
        &updates_name,
        &output_name,
        lanes,
        &extents,
    )?;
    let accumulate_kernel = build_accumulate_stage(
        spec,
        &ids_name,
        signed_ids,
        &updates_name,
        &output_name,
        acc_scalar,
        lanes,
        &extents,
    )?;

    let validate_units = Size::Max(
        Box::new(Size::DivCeil(
            Box::new(spec.id_count.clone()),
            Box::new(Size::lit(u64::from(lanes))),
        )),
        Box::new(Size::lit(1)),
    );
    let out_bytes = u64::from(spec.elem.size_bytes());
    let output_elements = Size::Mul(
        Box::new(spec.result_rows.clone()),
        Box::new(spec.result_cols.clone()),
    );
    let accumulate_units = Size::DivCeil(
        Box::new(output_elements.clone()),
        Box::new(Size::lit(u64::from(lanes))),
    );

    let program_name = format!("{}.scatter_add", spec.name);
    let mut program = ProgramBuilder::new(&program_name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        validate_kernel,
        Launch::linear(Size::lit(u64::from(lanes)), validate_units),
    );
    program.stage(
        accumulate_kernel,
        Launch::linear(Size::lit(u64::from(lanes)), accumulate_units),
    );
    program.span(StageSpan::SplitWorkgroups {
        range: SCATTER_ADD_WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(output_name),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(out_bytes * u64::from(lanes)),
            total_bytes: Size::Mul(Box::new(Size::lit(out_bytes)), Box::new(output_elements)),
        }],
        reads: Vec::new(),
    });
    Ok(vec![program.build()])
}

/// Phase 1: validate every `ids[t]` (`t ∈ 0..T`) against `0 <= id < V`,
/// independent of output width `D`.
fn build_validate_ids_stage(
    spec: &ScatterAddSpec,
    ids_name: &str,
    signed_ids: bool,
    updates_name: &str,
    output_name: &str,
    lanes: u32,
    extents: &[(String, u8)],
) -> Result<radix_kir::Kernel, LowerError> {
    let stage_name = format!("{}.scatter_add.validate_ids", spec.name);
    let mut kernel = KernelBuilder::new(&stage_name);
    let id_scalar = if signed_ids {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let ids = kernel.buffer(ids_name, id_scalar, Access::Read);
    let mut needs_updates_buffer = false;
    let mut needs_output_buffer = false;
    for (buffer, axis) in extents {
        if size_references_extent(&spec.result_rows, buffer, *axis)
            || size_references_extent(&spec.id_count, buffer, *axis)
        {
            if buffer == updates_name {
                needs_updates_buffer = true;
            } else if buffer == output_name {
                needs_output_buffer = true;
            }
            kernel.extent(buffer, *axis);
        }
    }
    if needs_updates_buffer {
        kernel.buffer(updates_name, spec.elem, Access::Read);
    }
    if needs_output_buffer {
        kernel.buffer(output_name, spec.elem, Access::Read);
    }

    let rows = size_expr(&mut kernel, &spec.result_rows)?;
    let rows_u = kernel.bind(convert(rows, ScalarType::U64));
    let count = size_expr(&mut kernel, &spec.id_count)?;
    let count_u = kernel.bind(convert(count, ScalarType::U64));
    let idx = kernel.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(lanes)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    let live = kernel.bind(lt(idx.clone(), count_u));

    kernel.if_then(live, |kb| {
        validate_id(kb, ids.load(idx), signed_ids, rows_u);
    });

    Ok(kernel.finish())
}

/// Phase 2: one owner per output element `(row, col)` accumulating matching
/// update rows in exact ascending source order `t = 0..T`.
fn build_accumulate_stage(
    spec: &ScatterAddSpec,
    ids_name: &str,
    signed_ids: bool,
    updates_name: &str,
    output_name: &str,
    acc_scalar: ScalarType,
    lanes: u32,
    extents: &[(String, u8)],
) -> Result<radix_kir::Kernel, LowerError> {
    let stage_name = format!("{}.scatter_add.accumulate", spec.name);
    let mut kernel = KernelBuilder::new(&stage_name);
    let id_scalar = if signed_ids {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let ids = kernel.buffer(ids_name, id_scalar, Access::Read);
    let updates = kernel.buffer(updates_name, spec.elem, Access::Read);
    let output = kernel.buffer(output_name, spec.elem, Access::Write);
    for (buffer, axis) in extents {
        kernel.extent(buffer, *axis);
    }

    let rows = size_expr(&mut kernel, &spec.result_rows)?;
    let cols = size_expr(&mut kernel, &spec.result_cols)?;
    let count = size_expr(&mut kernel, &spec.id_count)?;
    let cols_u = kernel.bind(convert(cols, ScalarType::U64));
    let total = kernel.bind(mul(convert(rows, ScalarType::U64), cols_u.clone()));

    let window = kernel.range(SCATTER_ADD_WINDOW);
    let units = kernel.bind(index(div(
        add(total.clone(), lit_u64(u64::from(lanes) - 1)),
        lit_u64(u64::from(lanes)),
    )));
    let unit = kernel.bind(index(add(extract(window.clone(), 0), group_x())));
    let end = kernel.bind(min(extract(window, 1), units));
    let in_window = kernel.bind(lt(unit.clone(), end));
    let element = kernel.bind(add(
        mul(convert(unit, ScalarType::U64), lit_u64(u64::from(lanes))),
        convert(thread_x(), ScalarType::U64),
    ));
    let live = kernel.bind(and(in_window, lt(element.clone(), total)));

    // Keep `div`/`rem` inside `live` so a runtime zero width (`cols_u == 0`,
    // making `total == 0` and `live == false`) never divides by zero.
    kernel.if_then(live, |kb| {
        let row = kb.bind(div(element.clone(), cols_u.clone()));
        let col = kb.bind(rem(element.clone(), cols_u.clone()));
        let acc = kb.var(acc_scalar, lit_float(acc_scalar, 0.0));
        scan_updates(kb, &ids, signed_ids, count, row, |kb, t| {
            let src = kb.bind(add(mul(t, cols_u.clone()), col.clone()));
            let loaded = kb.bind(updates.load(src));
            let term = if acc_scalar == spec.elem {
                loaded
            } else {
                kb.bind(convert(loaded, acc_scalar))
            };
            let next = kb.bind(add(acc.get(), term));
            kb.assign(acc, next);
        });
        let final_val = if acc_scalar == spec.elem {
            acc.get()
        } else {
            kb.bind(convert(acc.get(), spec.elem))
        };
        kb.store(output.at(element), final_val);
    });

    Ok(kernel.finish())
}

/// Widen only a nonnegative signed id. The predicate retains whether the original was negative.
pub(crate) fn widen_id(
    kb: &mut KernelBuilder,
    id: radix_kir::Expr,
    signed: bool,
) -> (radix_kir::Expr, radix_kir::Expr) {
    let negative = kb.bind(if signed {
        lt(id.clone(), lit_i32(0))
    } else {
        lt(lit_i32(0), lit_i32(0))
    });
    let safe = if signed {
        kb.bind(select(negative.clone(), lit_i32(0), id))
    } else {
        id
    };
    (kb.bind(convert(safe, ScalarType::U64)), negative)
}

pub(crate) fn validate_id(
    kb: &mut KernelBuilder,
    id: radix_kir::Expr,
    signed: bool,
    extent: radix_kir::Expr,
) {
    let id = kb.bind(id);
    let (wide, negative) = widen_id(kb, id.clone(), signed);
    let out_of_bounds = kb.bind(or(negative, ge(wide, extent.clone())));
    kb.if_then(out_of_bounds, |kb| {
        let biased = kb.bind(add(extent, lit_u64(1)));
        let high = kb.bind(mul(biased, lit_u64(4_294_967_296)));
        let low = if signed {
            let wide = kb.bind(convert(id, ScalarType::I64));
            let masked = kb.bind(bit_and(
                wide,
                convert(lit_u64(4_294_967_295), ScalarType::I64),
            ));
            kb.bind(convert(masked, ScalarType::U64))
        } else {
            kb.bind(convert(id, ScalarType::U64))
        };
        let packed = kb.bind(bit_or(high, low));
        let code = if signed {
            FAULT_FATAL_GATHER_SIGNED_BOUNDS
        } else {
            FAULT_FATAL_GATHER_BOUNDS
        };
        kb.fault(code, Some(packed));
    });
}

/// Both scatter recipes scan the original ID lane order, with no atomics or reassociation.
pub(crate) fn scan_updates(
    kb: &mut KernelBuilder,
    ids: &radix_kir::build::BufferRef,
    signed: bool,
    count: radix_kir::Expr,
    row: radix_kir::Expr,
    mut update: impl FnMut(&mut KernelBuilder, radix_kir::Expr),
) {
    kb.for_range(lit_u32(0), count, Size::lit(1), |kb, t| {
        let t = kb.bind(convert(t, ScalarType::U64));
        let id = kb.bind(ids.load(t.clone()));
        // A target may launch the data stage before delivering the validation fault.
        let matches_row = if signed {
            let non_negative = kb.bind(ge(id.clone(), lit_i32(0)));
            let safe_id = kb.bind(select(non_negative.clone(), id, lit_i32(0)));
            let id_u = kb.bind(convert(safe_id, ScalarType::U64));
            kb.bind(and(non_negative, eq(id_u, row.clone())))
        } else {
            let id_u = kb.bind(convert(id, ScalarType::U64));
            kb.bind(eq(id_u, row.clone()))
        };
        kb.if_then(matches_row, |kb| update(kb, t));
    });
}

fn size_references_extent(size: &Size, buffer: &str, axis: u8) -> bool {
    match size {
        Size::Extent { buffer: b, axis: a } => b == buffer && *a == axis,
        Size::Add(l, r)
        | Size::Sub(l, r)
        | Size::Mul(l, r)
        | Size::DivCeil(l, r)
        | Size::Min(l, r)
        | Size::Max(l, r) => {
            size_references_extent(l, buffer, axis) || size_references_extent(r, buffer, axis)
        }
        Size::RoundDown { value, multiple } => {
            size_references_extent(value, buffer, axis)
                || size_references_extent(multiple, buffer, axis)
        }
        Size::Literal(_) => false,
    }
}

#[cfg(test)]
#[path = "scatter_add_test.rs"]
mod tests;
