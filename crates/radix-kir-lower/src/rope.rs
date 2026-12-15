//! Rotary position embedding through KIR: one lane per rotated pair of a
//! consecutive row, element lanes for half pairing.
//!
//! A [`RopeSpec`] is the recipe builder's shape statement: the pairing
//! ([`rotate_half`](RopeSpec::rotate_half)), the row count and row width as
//! [`Size`]s, the rotated width and position as [`RopeScalar`]s, the operand
//! parameters and the one element type every rope operand keeps. [`build`]
//! emits one program. Consecutive pairing puts one lane on one pair of
//! adjacent columns, for any width: a literal even width splits the rows ×
//! `width/2` pairs into units of [`ROPE_LANES`] lanes, while an odd or
//! run-time width gives each workgroup one row and walks that row's pairs in
//! lane-sized chunks. Half pairing keeps one lane per output element, because
//! a pair's two columns are `dim/2` apart and do not form one byte stripe.
//! There is no fold or target order.
//!
//! A pair lane reads `x0`, `x1`, the row's cosine and the row's sine once and
//! stores both results; a lane on a column at or past `dim` copies instead.
//! The pair index is `k = c / 2` and the table holds `cos = table[r, k, 1]`,
//! `sin = table[r, k, 2]`, so the pair becomes `x0 * cos - x1 * sin`,
//! `x0 * sin + x1 * cos` (`radix-mir-interpreter/src/runtime/tensor_layers.rs`,
//! `tensor_rope`). A row of odd width ends on a single column, which its lane
//! copies alone. Every index is `u32`: a pair or slot count is bounded by the
//! element count the index domain admits (range.rs).
//!
//! The position is bound and carried but never read: the per-row table
//! already encodes every angle, so addressing cannot come from `pos`
//! (kernel_plan/build.rs keeps `per_row = true` for exactly that reason,
//! and the interpreter validates `_pos` and ignores it).

use crate::LowerError;
use crate::row_stats::{min, size_expr};
use radix_kir::Expr;
use radix_kir::build::expr::{
    add, and, convert, div, eq, extract, group_x, index, lit_u32, lt, mul, rem, scalar_of, select,
    sub, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, Determinism, KernelTier, Launch, OwnedWrite, Program, ScalarType, Size, StageSpan,
    Target, WriteTarget,
};

/// Lanes of a workgroup. The body has no fold, so any workgroup size is
/// legal; 128 matches the row kernels' workgroups.
pub const ROPE_LANES: u32 = 128;

/// The name of the elements window, the `Range` parameter the launch reads.
pub const ROPE_WINDOW: &str = "elements";

/// A rotated width or position as the program takes it: a literal, or a
/// by-value scalar parameter named for its MIR binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RopeScalar {
    Literal(u64),
    /// The [`crate::recipes::buffer_name`] of the binding.
    Binding(String),
}

/// One kernel parameter, in binding order. The elements window is the
/// launch's, not a parameter here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RopeParam {
    Input(String, ScalarType),
    Output(String, ScalarType),
    Table(String, ScalarType),
    /// A by-value scalar: a run-time rotated width or position. The position
    /// scalar is declared and never read (see the module header).
    Scalar(String, ScalarType),
    /// A logical extent the dispatcher binds.
    Extent {
        buffer: String,
        axis: u8,
    },
}

/// Everything a rotary-embedding program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeSpec {
    pub name: String,
    /// `TensorRopeHalf`'s half pairing; `false` is `TensorRope`'s
    /// consecutive pairs.
    pub rotate_half: bool,
    /// The row count: the product of the input's leading axes, the table's
    /// first axis.
    pub rows: Size,
    /// The row width, the input's last axis; elements at or past `dim` copy.
    pub width: Size,
    /// The rotated width, positive and even.
    pub dim: RopeScalar,
    /// The position, carried unused (see the module header).
    pub pos: RopeScalar,
    /// Parameters in binding order.
    pub params: Vec<RopeParam>,
    /// The one element type of the input, output and table.
    pub elem: ScalarType,
    pub determinism: Determinism,
}

/// Build the rotary-embedding program for `target` at `tier`: one program,
/// no shape classes (the body has no fold and no target-order to name).
///
/// # Errors
///
/// [`LowerError::Shape`] for an operand element type that is not `f32` or
/// `f64`, a scalar parameter that is not an integer, a spec whose parameters
/// do not carry the input, output and table, or a workgroup the target
/// refuses.
pub fn build(
    spec: &RopeSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let compute = match spec.elem {
        ScalarType::F32 | ScalarType::F64 => spec.elem,
        _ => return Err(shape("a rope operand that is not an f32 or f64 float")),
    };
    if u64::from(ROPE_LANES) > u64::from(target.max_workgroup) {
        return Err(shape("a workgroup larger than the target's maximum"));
    }
    let integer = |ty| {
        matches!(
            ty,
            ScalarType::I32 | ScalarType::I64 | ScalarType::U32 | ScalarType::U64
        )
        .then_some(ty)
        .ok_or(shape("a rope scalar operand that is not an integer"))
    };
    let mut input = None;
    let mut output = None;
    let mut table = None;
    let mut output_name = String::new();
    let name = format!(
        "{}.{}",
        spec.name,
        if spec.rotate_half { "half" } else { "pairs" }
    );
    let mut kernel = KernelBuilder::new(&name);
    for param in &spec.params {
        match param {
            RopeParam::Input(param_name, elem) => {
                if *elem != compute {
                    return Err(shape("a rope input of another element type"));
                }
                input = Some(kernel.buffer(param_name, *elem, Access::Read));
            }
            RopeParam::Table(param_name, elem) => {
                if *elem != compute {
                    return Err(shape("a rope table of another element type"));
                }
                table = Some(kernel.buffer(param_name, *elem, Access::Read));
            }
            RopeParam::Output(param_name, elem) => {
                if *elem != compute {
                    return Err(shape("a rope output of another element type"));
                }
                output_name.clone_from(param_name);
                output = Some(kernel.buffer(param_name, *elem, Access::Write));
            }
            RopeParam::Scalar(param_name, ty) => {
                kernel.scalar(param_name, integer(*ty)?);
            }
            RopeParam::Extent { buffer, axis } => {
                kernel.extent(buffer, *axis);
            }
        }
    }
    let input = input.ok_or(shape("no input parameter"))?;
    let output = output.ok_or(shape("no output parameter"))?;
    let table = table.ok_or(shape("no table parameter"))?;

    // The element geometry: the launch takes the `Size`s directly, the body
    // their `u32` words and flat offsets. Tensor element counts fit the
    // index domain (range.rs), including products of distinct axes, so pair
    // and slot counts do too.
    let rows = size_expr(&mut kernel, &spec.rows)?;
    let width = size_expr(&mut kernel, &spec.width)?;
    let even_width = matches!(spec.width, Size::Literal(w) if w > 0 && w % 2 == 0);
    // Consecutive pairing puts one lane on one pair of adjacent columns. A
    // literal even width lets a workgroup own a run of pairs; an odd or
    // run-time width gives a workgroup one whole row, because a row whose
    // last pair holds a single column cannot state a run of pairs as a
    // contiguous byte stripe.
    let pair_stripes = !spec.rotate_half && even_width;
    let pair_rows = !spec.rotate_half && !even_width;
    let window = kernel.range(ROPE_WINDOW);
    let unit = kernel.bind(index(add(extract(window.clone(), 0), group_x())));
    // The unit domain: rows for pair lanes on a width whose pairs need not end
    // on a byte stripe, else the whole pair or element count in `ROPE_LANES`
    // runs.
    let total = if pair_rows {
        rows.clone()
    } else if pair_stripes {
        kernel.bind(div(index(mul(rows.clone(), width.clone())), lit_u32(2)))
    } else {
        kernel.bind(index(mul(rows.clone(), width.clone())))
    };
    let units = if pair_rows {
        rows.clone()
    } else {
        kernel.bind(index(div(
            index(add(total.clone(), lit_u32(ROPE_LANES - 1))),
            lit_u32(ROPE_LANES),
        )))
    };
    let end = kernel.bind(min(extract(window, 1), units));
    let in_window = kernel.bind(lt(unit.clone(), end));
    let dim = match &spec.dim {
        RopeScalar::Literal(value) => lit_u32(
            u32::try_from(*value).map_err(|_| shape("a rope dim outside the index domain"))?,
        ),
        RopeScalar::Binding(param_name) => convert(scalar_of(param_name), ScalarType::U32),
    };
    let half = kernel.bind(div(dim.clone(), lit_u32(2)));
    let flat =
        |row: &Expr, column: &Expr| index(add(mul(row.clone(), width.clone()), column.clone()));
    // One lane on one pair: it loads the two columns, the cosine and the sine
    // once, and stores both results, or copies both columns at or past `dim`.
    let pair_lane = |k: &mut KernelBuilder, row: Expr, pair: Expr| {
        let i0 = k.bind(index(mul(pair.clone(), lit_u32(2))));
        let i1 = k.bind(add(i0.clone(), lit_u32(1)));
        // A row of odd width ends mid-pair: its second column belongs to the
        // next row, which writes it.
        let second = if even_width {
            None
        } else {
            Some(k.bind(lt(i1.clone(), width.clone())))
        };
        let store_second = |k: &mut KernelBuilder, value: Expr| match &second {
            Some(second) => k.if_then(second.clone(), |k| {
                k.store(output.at(flat(&row, &i1)), value);
            }),
            None => k.store(output.at(flat(&row, &i1)), value),
        };
        // A copy reads the second column only where it belongs to this row,
        // so a row's last single column is neither loaded past the buffer nor
        // written into the next row.
        let copy_second = |k: &mut KernelBuilder| match &second {
            Some(second) => k.if_then(second.clone(), |k| {
                let x1 = k.bind(input.load(flat(&row, &i1)));
                k.store(output.at(flat(&row, &i1)), x1);
            }),
            None => {
                let x1 = k.bind(input.load(flat(&row, &i1)));
                k.store(output.at(flat(&row, &i1)), x1);
            }
        };
        k.if_else(
            lt(pair.clone(), half.clone()),
            |k| {
                // The table entry `(r * dim/2 + k) * 3` of the interleaved
                // `[rows, dim/2, 3]` table; lane 1 is the cosine, lane 2 the
                // sine, lane 0 the angle nothing reads.
                let entry = k.bind(index(mul(
                    add(mul(row.clone(), half.clone()), pair),
                    lit_u32(3),
                )));
                let cos = k.bind(table.load(add(entry.clone(), lit_u32(1))));
                let sin = k.bind(table.load(add(entry, lit_u32(2))));
                let x0 = k.bind(input.load(flat(&row, &i0)));
                let x1 = k.bind(input.load(flat(&row, &i1)));
                let y0 = sub(mul(x0.clone(), cos.clone()), mul(x1.clone(), sin.clone()));
                let y1 = add(mul(x0, sin), mul(x1, cos));
                k.store(output.at(flat(&row, &i0)), y0);
                store_second(k, y1);
            },
            |k| {
                let x0 = k.bind(input.load(flat(&row, &i0)));
                k.store(output.at(flat(&row, &i0)), x0);
                copy_second(k);
            },
        );
    };
    if pair_rows {
        // Every lane of a workgroup covers one pair of the workgroup's row.
        kernel.if_then(in_window, |k| {
            let pairs = k.bind(index(div(add(width.clone(), lit_u32(1)), lit_u32(2))));
            let chunks = k.bind(index(div(
                index(add(pairs.clone(), lit_u32(ROPE_LANES - 1))),
                lit_u32(ROPE_LANES),
            )));
            k.for_range(lit_u32(0), chunks, Size::lit(1), |k, chunk| {
                let pair = k.bind(add(mul(chunk, lit_u32(ROPE_LANES)), thread_x()));
                k.if_then(lt(pair.clone(), pairs.clone()), |k| {
                    pair_lane(k, unit.clone(), pair);
                });
            });
        });
    } else if pair_stripes {
        let pairs = kernel.bind(index(div(add(width.clone(), lit_u32(1)), lit_u32(2))));
        let slot = kernel.bind(index(add(
            mul(unit.clone(), lit_u32(ROPE_LANES)),
            thread_x(),
        )));
        let live = kernel.bind(and(in_window, lt(slot.clone(), total)));
        let row = kernel.bind(div(slot.clone(), pairs.clone()));
        let pair = kernel.bind(rem(slot, pairs));
        kernel.if_then(live, |k| pair_lane(k, row.clone(), pair.clone()));
    } else {
        let element = kernel.bind(index(add(mul(unit, lit_u32(ROPE_LANES)), thread_x())));
        let live = kernel.bind(and(in_window, lt(element.clone(), total)));
        let r = kernel.bind(div(element.clone(), width.clone()));
        let c = kernel.bind(rem(element, width.clone()));
        // Half pairing has no pair-lane stripe: its two columns of one pair
        // are `dim/2` apart, so a lane copies one output element.
        kernel.if_then(live, |k| {
            k.if_else(
                lt(c.clone(), dim.clone()),
                |k| {
                    // A zero dim has no rotated lane, so the modulus is never
                    // what a run reads; the divisor guard keeps it total.
                    let divisor = k.bind(select(
                        eq(half.clone(), lit_u32(0)),
                        lit_u32(1),
                        half.clone(),
                    ));
                    let pair_k = k.bind(rem(c.clone(), divisor));
                    let i1 = k.bind(add(pair_k.clone(), half.clone()));
                    let first = k.bind(lt(c.clone(), half.clone()));
                    // The table entry `(r * dim/2 + k) * 3` of the interleaved
                    // `[rows, dim/2, 3]` table; lane 1 is the cosine, lane 2 the
                    // sine, lane 0 the angle nothing reads.
                    let entry = k.bind(index(mul(
                        add(mul(r.clone(), half.clone()), pair_k.clone()),
                        lit_u32(3),
                    )));
                    let cos = k.bind(table.load(add(entry.clone(), lit_u32(1))));
                    let sin = k.bind(table.load(add(entry, lit_u32(2))));
                    let x0 = k.bind(input.load(flat(&r, &pair_k)));
                    let x1 = k.bind(input.load(flat(&r, &i1)));
                    let y0 = k.bind(sub(
                        mul(x0.clone(), cos.clone()),
                        mul(x1.clone(), sin.clone()),
                    ));
                    let y1 = add(mul(x0, sin), mul(x1, cos));
                    k.store(output.at(flat(&r, &c)), select(first, y0, y1));
                },
                |k| {
                    k.store(output.at(flat(&r, &c)), input.load(flat(&r, &c)));
                },
            );
        });
    }

    let out_bytes = u64::from(spec.elem.size_bytes());
    let lanes = u64::from(ROPE_LANES);
    let elements = Size::Mul(Box::new(spec.rows.clone()), Box::new(spec.width.clone()));
    // `bytes_per_unit` is one size for every unit, so a unit's writes are a
    // stripe only when its byte offset is a multiple of that size. A pair run
    // of an odd width drifts by one element per row, so those units are rows:
    // a row's bytes are contiguous for any width.
    let (units_size, bytes_per_unit) = if pair_rows {
        (
            spec.rows.clone(),
            Size::Mul(Box::new(spec.width.clone()), Box::new(Size::lit(out_bytes))),
        )
    } else if pair_stripes {
        (
            Size::DivCeil(Box::new(elements.clone()), Box::new(Size::lit(lanes * 2))),
            Size::lit(out_bytes * lanes * 2),
        )
    } else {
        (
            Size::DivCeil(Box::new(elements.clone()), Box::new(Size::lit(lanes))),
            Size::lit(out_bytes * lanes),
        )
    };
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(lanes), units_size),
    );
    // Workgroups split over the partitions in units; a pair-row unit owns its
    // row, a pair-stripe unit owns `ROPE_LANES` consecutive pairs, and an
    // element unit owns `ROPE_LANES` consecutive elements.
    program.span(StageSpan::SplitWorkgroups {
        range: ROPE_WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(output_name),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit,
            total_bytes: Size::Mul(Box::new(Size::lit(out_bytes)), Box::new(elements)),
        }],
        reads: Vec::new(),
    });
    Ok(vec![program.build()])
}

#[cfg(test)]
#[path = "rope_test.rs"]
mod tests;
