//! Explicitly opted-in producer schedule. The returned plan is conditional on
//! the runtime preflight documented on [`ProducerPlan`]; ordinary printing and
//! dispatch do not use this module.
#[path = "schedule/combine.rs"]
mod combine;
#[path = "schedule/generate.rs"]
mod generate;
#[path = "schedule/index.rs"]
mod index;
#[path = "schedule/recognize.rs"]
mod recognize;

use radix_kir::ir::StorePolicy;
use radix_kir::param::{Access, Param};
use radix_kir::program::{KernelDomain, StageWork};
use radix_kir::types::{AccessWidth, ElemType, Type};
use radix_kir::{Expr, Place, Program, ScalarType, VarId};

/// A conditional producer specialization. Before use the caller must verify:
/// exact buffer shapes and sizes, pairwise non-aliasing of table/prefix/output,
/// all prefix bytes <= `prefix_max`, every table value in
/// `i32::MIN / max_terms..=i32::MAX / max_terms` (integer division truncating
/// toward zero), start in `0..=max_start` aligned to
/// `start_step`, the original launch and output geometry, and 128 threads per
/// scheduled workgroup. A failed preflight must run the original program.
pub struct ProducerPlan {
    pub source: String,
    pub rows: u32,
    pub start_step: u32,
    pub max_start: u32,
    pub max_terms: u32,
    pub prefix_max: u8,
}

/// Propose an opt-in schedule from actual KIR and logical binding shapes.
/// Shapes are in ABI order, with an empty or one-element scalar shape; callers
/// may omit the scalar shape. Returns `None` on any unproved condition.
pub fn producer(program: &Program, shapes: &[Vec<u64>]) -> Option<ProducerPlan> {
    try_producer(program, shapes).ok()
}

/// Propose a full-output fused schedule after proving the combine stage.
/// `rows` is the total output element count, one 128-thread workgroup each.
/// The caller must enforce [`ProducerPlan`]'s buffer/value preflight, including
/// exact combine shapes, and dispatch the fused kernel over all `rows`.
/// The generated ABI has four buffers: table, prefixes, full output, and the
/// original producer's last-tile scratch. The scratch must have the producer
/// output's exact shape and be disjoint from the other three buffers.
pub fn fused(
    producer_program: &Program,
    producer_shapes: &[Vec<u64>],
    combine_program: &Program,
    combine_shapes: &[Vec<u64>],
) -> Option<ProducerPlan> {
    try_fused(
        producer_program,
        producer_shapes,
        combine_program,
        combine_shapes,
    )
    .ok()
}

fn try_fused(
    producer_program: &Program,
    producer_shapes: &[Vec<u64>],
    combine_program: &Program,
    combine_shapes: &[Vec<u64>],
) -> Result<ProducerPlan, String> {
    let prepared = prepare_producer(producer_program, producer_shapes)?;
    let producer_output = producer_shapes
        .last()
        .ok_or("missing producer output shape")?;
    let [input, output] = match combine_shapes {
        [scalar, input, output] if scalar_shape_supported(scalar) => [input, output],
        [input, output] => [input, output],
        _ => return Err("unexpected combine shapes".into()),
    };
    if input != producer_output
        || output.as_slice()
            != [
                u64::from(prepared.max_start + prepared.start_step),
                u64::from(prepared.per_outer),
            ]
    {
        return Err("combine shapes differ".into());
    }
    if combine_program.target != producer_program.target
        || !supported_target(&combine_program.target.0)
        || combine_program.stages.len() != 1
        || !combine_program.scratch.is_empty()
        || combine_program.selection.is_some()
    {
        return Err("unsupported combine program".into());
    }
    let stage = &combine_program.stages[0];
    let StageWork::Kernel(kernel) = &stage.work else {
        return Err("combine is not a kernel".into());
    };
    if !matches!(
        kernel.domain,
        KernelDomain::Lane | KernelDomain::Cooperative
    ) || kernel.signature != kernel.params
        || !kernel.assumptions.is_empty()
        || !kernel.shared.is_empty()
        || !kernel.private.is_empty()
    {
        return Err("unsupported combine kernel".into());
    }
    let [
        Param::Scalar { name: scalar, .. },
        Param::Buffer { name: input, .. },
        Param::Buffer { name: output, .. },
    ] = kernel.params.as_slice()
    else {
        return Err("unsupported combine ABI".into());
    };
    if scalar == input || scalar == output || input == output {
        return Err("duplicate combine binding".into());
    }
    if launch_lanes(&stage.launch)? != prepared.rows {
        return Err("combine launch differs".into());
    }
    let workgroup = match stage.launch.workgroup[0]
        .fold()
        .map_err(|e| e.to_string())?
    {
        radix_kir::size::Size::Literal(n) => u32::try_from(n).map_err(|_| "workgroup too large")?,
        _ => return Err("nonliteral workgroup".into()),
    };
    combine::verify_recognized(
        kernel,
        prepared.reduction.extent,
        prepared.per_outer,
        prepared.rows,
        workgroup,
        prepared.max_start,
    )?;
    let source = generate::generate_fused(&prepared.reduction, &prepared.bounds, prepared.rows)?;
    Ok(prepared.into_plan(source, true))
}

fn try_producer(program: &Program, shapes: &[Vec<u64>]) -> Result<ProducerPlan, String> {
    let prepared = prepare_producer(program, shapes)?;
    let source = generate::generate_producer(&prepared.reduction, &prepared.bounds)?;
    Ok(prepared.into_plan(source, false))
}

struct Prepared {
    reduction: recognize::Reduction,
    bounds: generate::ScheduleBounds,
    rows: u32,
    per_outer: u32,
    start_step: u32,
    max_start: u32,
    max_terms: u32,
    prefix_max: u8,
}

impl Prepared {
    fn into_plan(self, source: String, fused: bool) -> ProducerPlan {
        ProducerPlan {
            source,
            rows: if fused { self.bounds.groups } else { self.rows },
            start_step: self.start_step,
            max_start: self.max_start,
            max_terms: self.max_terms,
            prefix_max: self.prefix_max,
        }
    }
}

fn prepare_producer(program: &Program, shapes: &[Vec<u64>]) -> Result<Prepared, String> {
    let [table_shape, prefix_shape, output_shape] = match shapes {
        [scalar, table, prefix, output] if scalar_shape_supported(scalar) => {
            [table, prefix, output]
        }
        [table, prefix, output] => [table, prefix, output],
        _ => return Err("unexpected binding shapes".into()),
    };
    let [table_len] = table_shape.as_slice() else {
        return Err("table rank".into());
    };
    let [prefix_rows, prefix_width] = prefix_shape.as_slice() else {
        return Err("prefix rank".into());
    };
    let [tile_rows, groups_per_outer, width] = output_shape.as_slice() else {
        return Err("output rank".into());
    };
    let (table_count, prefix_count, tile_rows, per_outer, width) = (
        u32::try_from(*table_len).map_err(|_| "table size")?,
        u32::try_from(
            prefix_rows
                .checked_mul(*prefix_width)
                .ok_or("prefix size")?,
        )
        .map_err(|_| "prefix size")?,
        u32::try_from(*tile_rows).map_err(|_| "tile rows")?,
        u32::try_from(*groups_per_outer).map_err(|_| "group count")?,
        u32::try_from(*width).map_err(|_| "width")?,
    );
    let prefix_rows = u32::try_from(*prefix_rows).map_err(|_| "prefix rows")?;
    if table_count == 0
        || prefix_count == 0
        || tile_rows == 0
        || width == 0
        || width > 256
        || !per_outer.is_power_of_two()
        || prefix_rows < tile_rows
        || prefix_rows % tile_rows != 0
    {
        return Err("unsupported shape".into());
    }
    let rows = tile_rows.checked_mul(per_outer).ok_or("rows overflow")?;
    let groups = prefix_rows
        .checked_mul(per_outer)
        .ok_or("groups overflow")?;
    let max_start = prefix_rows - tile_rows;
    let prefix_max =
        u8::try_from((width - 1).min(u32::from(u8::MAX))).map_err(|_| "prefix bound")?;
    if groups.checked_mul(width).is_none() || rows.checked_mul(width).is_none() {
        return Err("lane overflow".into());
    }
    if !supported_target(&program.target.0)
        || program.stages.len() != 1
        || !program.scratch.is_empty()
        || program.selection.is_some()
    {
        return Err("unsupported program".into());
    }
    let stage = &program.stages[0];
    let StageWork::Kernel(kernel) = &stage.work else {
        return Err("not a kernel".into());
    };
    if kernel.domain != KernelDomain::Lane
        || kernel.signature != kernel.params
        || !kernel.shared.is_empty()
        || !kernel.private.is_empty()
        || !kernel.assumptions.is_empty()
    {
        return Err("unsupported kernel".into());
    }
    let (scalar, table, prefix, output) = match kernel.params.as_slice() {
        [
            Param::Scalar {
                name: scalar,
                ty: Type::Scalar(ScalarType::I32),
            },
            Param::Buffer {
                name: table,
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::Read,
                ..
            },
            Param::Buffer {
                name: prefix,
                elem: ElemType::Value(Type::Scalar(ScalarType::U8)),
                access: Access::Read,
                ..
            },
            Param::Buffer {
                name: output,
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::ReadWrite | Access::Write,
                ..
            },
        ] => (scalar, table, prefix, output),
        _ => return Err("unsupported parameter ABI".into()),
    };
    let names = [scalar, table, prefix, output];
    if names
        .iter()
        .enumerate()
        .any(|(i, a)| names.iter().skip(i + 1).any(|b| a == b))
    {
        return Err("duplicate parameter name".into());
    }
    if launch_lanes(&stage.launch)? != rows.checked_mul(width).ok_or("lane overflow")? {
        return Err("launch and output differ".into());
    }
    let mut reduction = recognize::recognize(kernel)?;
    if reduction.extent != width {
        return Err("reduction width differs".into());
    }
    recognize::verify_entry_recognized(kernel, max_start)?;
    recognize::audit_computations(kernel, &reduction, max_start)?;
    let max_terms = u32::try_from(
        reduction
            .alternatives
            .iter()
            .map(Vec::len)
            .max()
            .ok_or("no alternatives")?,
    )
    .map_err(|_| "terms overflow")?;
    if max_terms == 0 || max_terms > i32::MAX as u32 {
        return Err("invalid terms".into());
    }
    for alternative in &mut reduction.alternatives {
        for term in alternative {
            let Expr::Load {
                from: Place::Buffer { param, index },
                width: AccessWidth::W1,
                ..
            } = term
            else {
                return Err("not a scalar load".into());
            };
            if param != table {
                return Err("wrong table".into());
            }
            index_contract(index, scalar, prefix, reduction.counter)?;
            index::prove_remap(index, width, per_outer)?;
            index::prove_index(
                index,
                reduction.counter,
                width,
                groups,
                prefix_count,
                u32::from(prefix_max),
                table_count,
            )?;
            index::prove_tiled_index(
                index,
                reduction.counter,
                width,
                rows,
                prefix_count,
                u32::from(prefix_max),
                table_count,
                max_start,
            )?;
            *param = "t".into();
        }
    }
    let bounds = generate::ScheduleBounds {
        groups,
        prefix_count,
        prefix_max: u32::from(prefix_max),
        table_count,
    };
    Ok(Prepared {
        reduction,
        bounds,
        rows,
        per_outer,
        start_step: tile_rows,
        max_start,
        max_terms,
        prefix_max,
    })
}

fn scalar_shape_supported(shape: &[u64]) -> bool {
    shape.is_empty() || shape == [1]
}

fn supported_target(target: &str) -> bool {
    matches!(target, "metal" | "metal4")
}

#[cfg(test)]
mod tests {
    use super::{scalar_shape_supported, supported_target};

    #[test]
    fn only_metal_targets_are_supported() {
        assert!(supported_target("metal"));
        assert!(supported_target("metal4"));
        assert!(!supported_target("cuda"));
        assert!(!supported_target("metal5"));
    }

    #[test]
    fn scalar_shape_accepts_only_scalar_encodings() {
        assert!(scalar_shape_supported(&[]));
        assert!(scalar_shape_supported(&[1]));
        assert!(!scalar_shape_supported(&[0]));
        assert!(!scalar_shape_supported(&[2]));
        assert!(!scalar_shape_supported(&[1, 1]));
    }
}

fn launch_lanes(launch: &radix_kir::program::Launch) -> Result<u32, String> {
    fn literal(size: &radix_kir::size::Size) -> Result<u64, String> {
        match size.fold().map_err(|e| e.to_string())? {
            radix_kir::size::Size::Literal(n) if n > 0 => Ok(n),
            _ => Err("nonliteral launch".into()),
        }
    }
    for axis in 1..3 {
        if literal(&launch.workgroup[axis])? != 1 || literal(&launch.grid[axis])? != 1 {
            return Err("nonlinear launch".into());
        }
    }
    let lanes = literal(&launch.workgroup[0])?
        .checked_mul(literal(&launch.grid[0])?)
        .ok_or("launch overflow")?;
    u32::try_from(lanes).map_err(|_| "launch too large".into())
}

fn index_contract(expr: &Expr, scalar: &str, prefix: &str, counter: VarId) -> Result<(), String> {
    match expr {
        Expr::Const(_) | Expr::GroupId(_) | Expr::GroupSize(_) | Expr::ThreadId(_) => Ok(()),
        Expr::Var(var) if *var == counter => Ok(()),
        Expr::ScalarOf(name) if name == scalar => Ok(()),
        Expr::Convert {
            value,
            policy: StorePolicy::Plain,
            ..
        } => index_contract(value, scalar, prefix, counter),
        Expr::Arith(_, a, b) | Expr::Compare(_, a, b) => {
            index_contract(a, scalar, prefix, counter)?;
            index_contract(b, scalar, prefix, counter)
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            index_contract(cond, scalar, prefix, counter)?;
            index_contract(then, scalar, prefix, counter)?;
            index_contract(otherwise, scalar, prefix, counter)
        }
        Expr::Load {
            from: Place::Buffer { param, index },
            width: AccessWidth::W1,
            ..
        } if param == prefix => index_contract(index, scalar, prefix, counter),
        _ => Err("unsupported index expression".into()),
    }
}
