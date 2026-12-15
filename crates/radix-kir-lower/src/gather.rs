//! Static-axis gather through KIR: one lane per output element.
//!
//! A [`GatherSpec`] is the recipe builder's shape statement: the table's row
//! extent `V` and row width `D`, the id count `T` (the output's row count) as
//! [`Size`]s, the operand parameters and the one element type the table and
//! the output keep. [`build`] emits one program: a launch lane per output
//! element `(batch, k, c)` over `outer × T × D`, with no fold — a gather copies
//! one table element per output element, so there is no order to state.
//!
//! A lane reads its id `i = ids[k]` and, when it is out of range, stops the
//! chunk with a gather-bounds fault. Unsigned ids use
//! [`radix_kir::FAULT_FATAL_GATHER_BOUNDS`]; signed ids use
//! [`radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS`] so the device decoder can
//! retain a negative id. The 64-bit detail carries
//! both facts the ruled fault names: the table's row extent biased by one in
//! the high half and the offending id in the low half; otherwise it stores
//! `table[batch, i, c]`. That is the interpreter's and the host gather's rule: an id
//! outside the table's row extent is a named fatal fault, never a clamped or
//! wrapped row.

use crate::LowerError;
use crate::row_stats::{min, size_expr};
use radix_kir::build::expr::{
    add, and, bit_and, bit_or, convert, div, extract, ge, group_x, index, lit_i32, lit_u64, lt,
    mul, or, rem, select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, Determinism, FAULT_FATAL_GATHER_BOUNDS, FAULT_FATAL_GATHER_SIGNED_BOUNDS, KernelTier,
    Launch, OwnedWrite, Program, ScalarType, Size, StageSpan, Target, WriteTarget,
};

/// Lanes of a workgroup. The body is elementwise, so any workgroup size is
/// legal; 128 matches the row kernels' workgroups.
pub const GATHER_LANES: u32 = 128;

/// The name of the elements window, the `Range` parameter the launch reads.
pub const GATHER_WINDOW: &str = "elements";

/// One kernel parameter, in binding order. The elements window is the
/// launch's, not a parameter here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GatherParam {
    /// The table, read.
    Table(String, ScalarType),
    /// The ids, rank one `u32`, read.
    Ids(String),
    /// The ids, rank one signed `i32`, read.
    SignedIds(String),
    /// The gathered rows, written.
    Output(String, ScalarType),
    /// A logical extent the dispatcher binds.
    Extent { buffer: String, axis: u8 },
}

/// Everything a gather program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct GatherSpec {
    pub name: String,
    /// Product of dimensions before the selected axis.
    pub outer: Size,
    /// The table's row extent: an id at or past it is the fatal fault.
    pub table_rows: Size,
    /// Product of dimensions after the selected axis.
    pub table_cols: Size,
    /// The id count, the output's row count.
    pub id_count: Size,
    /// Parameters in binding order.
    pub params: Vec<GatherParam>,
    /// The one element type of the table and the output.
    pub elem: ScalarType,
    pub determinism: Determinism,
}

impl GatherSpec {
    /// The parameter name of the row-id vector, if the spec carries one.
    #[must_use]
    pub fn ids_name(&self) -> Option<&str> {
        self.params.iter().find_map(|param| match param {
            GatherParam::Ids(name) | GatherParam::SignedIds(name) => Some(name.as_str()),
            _ => None,
        })
    }
}

/// Build the gather program for `target` at `tier`: one program, no shape
/// classes (the body has no fold and no target-order to name).
///
/// # Errors
///
/// [`LowerError::Shape`] for an operand element type that is not a float, an
/// ids parameter that is not `u32`, a spec whose parameters do not carry the
/// table, ids and output, a negative row width, or a workgroup the target
/// refuses.
pub fn build(
    spec: &GatherSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let compute = match spec.elem {
        ScalarType::F32 | ScalarType::F64 | ScalarType::Bf16 => spec.elem,
        _ => return Err(shape("a gather operand that is not a float")),
    };
    if u64::from(GATHER_LANES) > u64::from(target.max_workgroup) {
        return Err(shape("a workgroup larger than the target's maximum"));
    }
    let mut table = None;
    let mut ids = None;
    let mut signed_ids = false;
    let mut output = None;
    let mut output_name = String::new();
    let name = format!("{}.gather", spec.name);
    let mut kernel = KernelBuilder::new(&name);
    for param in &spec.params {
        match param {
            GatherParam::Table(param_name, elem) => {
                if *elem != compute {
                    return Err(shape("a gather table of another element type"));
                }
                table = Some(kernel.buffer(param_name, *elem, Access::Read));
            }
            GatherParam::Ids(param_name) => {
                ids = Some(kernel.buffer(param_name, ScalarType::U32, Access::Read));
            }
            GatherParam::SignedIds(param_name) => {
                signed_ids = true;
                ids = Some(kernel.buffer(param_name, ScalarType::I32, Access::Read));
            }
            GatherParam::Output(param_name, elem) => {
                if *elem != compute {
                    return Err(shape("a gather output of another element type"));
                }
                output_name.clone_from(param_name);
                output = Some(kernel.buffer(param_name, *elem, Access::Write));
            }
            GatherParam::Extent { buffer, axis } => {
                kernel.extent(buffer, *axis);
            }
        }
    }
    let table = table.ok_or(shape("no table parameter"))?;
    let ids = ids.ok_or(shape("no ids parameter"))?;
    let output = output.ok_or(shape("no output parameter"))?;

    // The element geometry: the launch takes the `Size`s directly, the body
    // their `u32` words and `u64` flat offsets (`row * width + column`, as the
    // row kernels index).
    let rows = size_expr(&mut kernel, &spec.table_rows)?;
    let cols = size_expr(&mut kernel, &spec.table_cols)?;
    let count = size_expr(&mut kernel, &spec.id_count)?;
    let cols_u = kernel.bind(convert(cols, ScalarType::U64));
    let count_u = kernel.bind(convert(count, ScalarType::U64));
    let outer = size_expr(&mut kernel, &spec.outer)?;
    let total = kernel.bind(mul(
        mul(convert(outer, ScalarType::U64), count_u.clone()),
        cols_u.clone(),
    ));
    let window = kernel.range(GATHER_WINDOW);
    let units = kernel.bind(index(div(
        add(total.clone(), lit_u64(u64::from(GATHER_LANES) - 1)),
        lit_u64(u64::from(GATHER_LANES)),
    )));
    let unit = kernel.bind(index(add(extract(window.clone(), 0), group_x())));
    let end = kernel.bind(min(extract(window, 1), units));
    let in_window = kernel.bind(lt(unit.clone(), end));
    let element = kernel.bind(add(
        mul(
            convert(unit, ScalarType::U64),
            lit_u64(u64::from(GATHER_LANES)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    let live = kernel.bind(and(in_window, lt(element.clone(), total)));
    // Empty IDs and runtime zero widths have no live lanes. Keep all divisions
    // inside the guard so an executor never divides by either zero extent.
    kernel.if_then(live, |k_builder| {
        let flat_row = k_builder.bind(div(element.clone(), cols_u.clone()));
        let k = k_builder.bind(rem(flat_row.clone(), count_u.clone()));
        let batch = k_builder.bind(div(flat_row, count_u));
        let c = k_builder.bind(rem(element.clone(), cols_u.clone()));
        let id = k_builder.bind(ids.load(k.clone()));
        let negative = if signed_ids {
            k_builder.bind(lt(id.clone(), lit_i32(0)))
        } else {
            k_builder.bind(lt(lit_i32(0), lit_i32(0)))
        };
        // Avoid converting a negative signed id to u64 before the explicit bounds
        // fault; that conversion itself would fail and obscure the named gather fault.
        let safe_id = if signed_ids {
            k_builder.bind(select(negative.clone(), lit_i32(0), id.clone()))
        } else {
            id.clone()
        };
        let id_u = k_builder.bind(convert(safe_id, ScalarType::U64));
        let out_of_bounds = k_builder.bind(or(negative, ge(id_u.clone(), rows.clone())));
        k_builder.if_else(
            out_of_bounds,
            |k_builder| {
                // The record's 64-bit detail names both facts the host's
                // gather message reads: the row extent biased by one in the
                // high half (a record without facts is the zero detail) and
                // the offending id in the low half. The high half moves by a
                // multiply: a KIR shift is exact and the lost bits would be
                // a fault the Metal printer refuses.
                let rows_u = k_builder.bind(convert(rows.clone(), ScalarType::U64));
                let biased = k_builder.bind(add(rows_u, lit_u64(1)));
                let high = k_builder.bind(mul(biased, lit_u64(4_294_967_296)));
                let id_low = if signed_ids {
                    let id_wide = k_builder.bind(convert(id.clone(), ScalarType::I64));
                    let masked = k_builder.bind(bit_and(
                        id_wide,
                        convert(lit_u64(4_294_967_295), ScalarType::I64),
                    ));
                    k_builder.bind(convert(masked, ScalarType::U64))
                } else {
                    k_builder.bind(convert(id.clone(), ScalarType::U64))
                };
                let packed = k_builder.bind(bit_or(high, id_low));
                let fault_code = if signed_ids {
                    FAULT_FATAL_GATHER_SIGNED_BOUNDS
                } else {
                    FAULT_FATAL_GATHER_BOUNDS
                };
                k_builder.fault(fault_code, Some(packed));
            },
            |k_builder| {
                let row = k_builder.bind(add(
                    mul(batch, convert(rows.clone(), ScalarType::U64)),
                    id_u,
                ));
                let src = k_builder.bind(add(mul(row, cols_u.clone()), c));
                let dst = element;
                let value = table.load(src);
                k_builder.store(output.at(dst), value);
            },
        );
    });

    let out_bytes = u64::from(spec.elem.size_bytes());
    let elements = Size::Mul(
        Box::new(spec.outer.clone()),
        Box::new(Size::Mul(
            Box::new(spec.id_count.clone()),
            Box::new(spec.table_cols.clone()),
        )),
    );
    let units_size = Size::Max(
        Box::new(Size::DivCeil(
            Box::new(elements.clone()),
            Box::new(Size::lit(u64::from(GATHER_LANES))),
        )),
        Box::new(Size::lit(1)),
    );
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(GATHER_LANES)), units_size),
    );
    // Workgroups split over the partitions in units; a unit's workgroups own
    // their contiguous `GATHER_LANES`-element stripe of the output.
    program.span(StageSpan::SplitWorkgroups {
        range: GATHER_WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(output_name),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(out_bytes * u64::from(GATHER_LANES)),
            total_bytes: Size::Mul(Box::new(Size::lit(out_bytes)), Box::new(elements)),
        }],
        reads: Vec::new(),
    });
    Ok(vec![program.build()])
}

/// Copy one indexed cell only after checking its ID, even if a device has
/// queued this stage before delivering the independent validation stage's fault.
pub(crate) fn copy_indexed(
    kernel: &mut KernelBuilder,
    id: radix_kir::Expr,
    signed: bool,
    extent: radix_kir::Expr,
    copy: impl FnOnce(&mut KernelBuilder, radix_kir::Expr),
) {
    let id = kernel.bind(id);
    let (wide, negative) = crate::scatter_add::widen_id(kernel, id, signed);
    kernel.if_then(
        and(
            radix_kir::build::expr::not(negative),
            lt(wide.clone(), extent),
        ),
        |kb| copy(kb, wide),
    );
}

#[cfg(test)]
#[path = "gather_test.rs"]
mod tests;
