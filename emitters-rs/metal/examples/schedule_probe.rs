//! Opt-in research sidecar; it does not modify dispatch or establish equivalence.
#[path = "../src/kir/schedule/combine.rs"]
mod combine;
#[path = "../src/kir/schedule/generate.rs"]
mod generate;
#[path = "../src/kir/schedule/index.rs"]
mod index;
#[path = "../src/kir/schedule/recognize.rs"]
mod recognize;

use radix_kir::ir::StorePolicy;
use radix_kir::param::{Access, Param};
use radix_kir::program::StageWork;
use radix_kir::types::{AccessWidth, ElemType, Type};
use radix_kir::{Expr, Place, ScalarType};

fn launch_count(launch: &radix_kir::program::Launch) -> Result<(u32, u32), String> {
    fn literal(size: &radix_kir::size::Size) -> Result<u64, String> {
        match size.fold().map_err(|e| e.to_string())? {
            radix_kir::size::Size::Literal(n) if n > 0 => Ok(n),
            _ => Err("launch must have positive literal dimensions".into()),
        }
    }
    for axis in 1..3 {
        if literal(&launch.workgroup[axis])? != 1 || literal(&launch.grid[axis])? != 1 {
            return Err("launch Y and Z dimensions must be 1".into());
        }
    }
    let workgroup =
        u32::try_from(literal(&launch.workgroup[0])?).map_err(|_| "workgroup exceeds u32")?;
    let n = u64::from(workgroup)
        .checked_mul(literal(&launch.grid[0])?)
        .ok_or("launch overflow")?;
    Ok((
        u32::try_from(n).map_err(|_| "launch exceeds u32")?,
        workgroup,
    ))
}

fn index_contract(
    e: &Expr,
    scalar: &str,
    prefix: &str,
    counter: radix_kir::VarId,
) -> Result<(), String> {
    match e {
        Expr::Const(_) | Expr::GroupId(_) | Expr::GroupSize(_) | Expr::ThreadId(_) => Ok(()),
        Expr::Var(v) if *v == counter => Ok(()),
        Expr::ScalarOf(name) if name == scalar => Ok(()),
        Expr::Convert {
            value,
            policy: StorePolicy::Plain,
            ..
        } => index_contract(value, scalar, prefix, counter),
        Expr::Arith(_, a, b) => {
            index_contract(a, scalar, prefix, counter)?;
            index_contract(b, scalar, prefix, counter)
        }
        Expr::Compare(_, a, b) => {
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
        _ => Err(format!("unsupported or unbound index expression: {e:?}")),
    }
}

fn run() -> Result<(), String> {
    let mut paired = false;
    let mut width = None;
    let mut groups = None;
    let mut groups_per_outer = None;
    let mut prefix_count = None;
    let mut prefix_max = None;
    let mut table_count = None;
    let mut max_terms = None;
    let mut path = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--paired" if !paired => paired = true,
            "--reduce-lanes" if width.is_none() => {
                width = Some(
                    args.next()
                        .ok_or("missing reduction width")?
                        .parse::<u32>()
                        .map_err(|_| "invalid reduction width")?,
                )
            }
            "--groups" if groups.is_none() => {
                groups = Some(
                    args.next()
                        .ok_or("missing group count")?
                        .parse::<u32>()
                        .map_err(|_| "invalid group count")?,
                )
            }
            "--groups-per-outer" if groups_per_outer.is_none() => {
                groups_per_outer = Some(
                    args.next()
                        .ok_or("missing groups per outer")?
                        .parse::<u32>()
                        .map_err(|_| "invalid groups per outer")?,
                );
            }
            "--prefix-count" if prefix_count.is_none() => {
                prefix_count = Some(
                    args.next()
                        .ok_or("missing prefix count")?
                        .parse::<u32>()
                        .map_err(|_| "invalid prefix count")?,
                )
            }
            "--prefix-max" if prefix_max.is_none() => {
                prefix_max = Some(
                    args.next()
                        .ok_or("missing prefix max")?
                        .parse::<u32>()
                        .map_err(|_| "invalid prefix max")?,
                )
            }
            "--table-count" if table_count.is_none() => {
                table_count = Some(
                    args.next()
                        .ok_or("missing table count")?
                        .parse::<u32>()
                        .map_err(|_| "invalid table count")?,
                )
            }
            "--max-terms" if max_terms.is_none() => {
                max_terms = Some(
                    args.next()
                        .ok_or("missing max terms")?
                        .parse::<usize>()
                        .map_err(|_| "invalid max terms")?,
                )
            }
            _ if !arg.starts_with('-') && path.is_none() => path = Some(arg),
            _ => {
                return Err("usage: schedule_probe [--paired] [--reduce-lanes WIDTH] --groups COUNT --groups-per-outer COUNT --prefix-count N --prefix-max N --table-count N --max-terms N INPUT".into());
            }
        }
    }
    let groups = groups
        .filter(|n| *n > 0)
        .ok_or("nonzero --groups required")?;
    let groups_per_outer = groups_per_outer
        .filter(|n| *n > 0)
        .ok_or("nonzero --groups-per-outer required")?;
    if groups % groups_per_outer != 0 {
        return Err("group count must be a multiple of nonzero groups per outer".into());
    }
    let prefix_count = prefix_count
        .filter(|n| *n > 0)
        .ok_or("nonzero --prefix-count required")?;
    let prefix_max = prefix_max.ok_or("--prefix-max required")?;
    if prefix_max > u32::from(u8::MAX) {
        return Err("prefix bound exceeds u8".into());
    }
    let table_count = table_count
        .filter(|n| *n > 0)
        .ok_or("nonzero --table-count required")?;
    let max_terms = max_terms
        .filter(|n| *n > 0)
        .ok_or("nonzero --max-terms required")?;
    let text = std::fs::read_to_string(path.ok_or("missing input")?).map_err(|e| e.to_string())?;
    let offset = text.find("(kir-programs").ok_or("missing KIR payload")?;
    let programs =
        radix_kir::program_codec::decode_programs(&text[offset..]).map_err(|e| e.to_string())?;
    if programs.len() != 2 {
        return Err("expected two programs".into());
    }
    if programs[1].0.target.0 != "metal"
        || !programs[1].0.scratch.is_empty()
        || programs[1].0.stages.len() != 1
        || !matches!(programs[1].0.stages[0].work, StageWork::Kernel(_))
    {
        return Err("expected second single-stage kernel program".into());
    }
    let (program, _) = &programs[0];
    if program.target.0 != "metal" || program.stages.len() != 1 || !program.scratch.is_empty() {
        return Err("expected single-stage Metal program without program scratch".into());
    }
    let StageWork::Kernel(k) = &program.stages[0].work else {
        return Err("expected first-stage kernel".into());
    };
    if k.signature != k.params
        || !k.shared.is_empty()
        || !k.private.is_empty()
        || !k.assumptions.is_empty()
    {
        return Err("unsupported kernel ABI or scratch".into());
    }
    let (scalar, table, prefix) = match k.params.as_slice() {
        [
            Param::Scalar {
                name: s,
                ty: Type::Scalar(ScalarType::I32),
            },
            Param::Buffer {
                name: t,
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::Read,
                ..
            },
            Param::Buffer {
                name: p,
                elem: ElemType::Value(Type::Scalar(ScalarType::U8)),
                access: Access::Read,
                ..
            },
            Param::Buffer {
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::ReadWrite | Access::Write,
                ..
            },
        ] => (s, t, p),
        _ => {
            return Err(
                "expected i32 scalar, read-only i32 table, read-only u8 index and i32 output"
                    .into(),
            );
        }
    };
    if scalar == table || scalar == prefix || table == prefix {
        return Err("overlapping parameter names".into());
    }
    let mut reduction = recognize::recognize(k)?;
    let actual_width = reduction.extent;
    if width.is_some_and(|n| n != actual_width) {
        return Err("requested lane reduction width differs from first reduction extent".into());
    }
    let width = actual_width;
    let StageWork::Kernel(k1) = &programs[1].0.stages[0].work else {
        return Err("expected combine kernel".into());
    };
    if !k1.assumptions.is_empty() || k1.signature != k1.params {
        return Err("unsupported combine assumptions or ABI".into());
    }
    let (rows, workgroup) = launch_count(&programs[1].0.stages[0].launch)?;
    let (first_lanes, _) = launch_count(&program.stages[0].launch)?;
    if rows % groups_per_outer != 0
        || groups % rows != 0
        || u64::from(rows) * u64::from(width) != u64::from(first_lanes)
    {
        return Err("incompatible producer/combine launch sizes or repetition alignment".into());
    }
    let max_start = ((groups / rows) - 1)
        .checked_mul(rows / groups_per_outer)
        .ok_or("start overflow")?;
    recognize::verify_entry(k, max_start)?;
    combine::verify(k, k1, width, groups_per_outer, rows, workgroup, max_start)?;
    if reduction.alternatives.iter().any(|a| a.len() > max_terms) {
        return Err("alternative exceeds asserted max terms".into());
    }
    if u64::from(groups) * u64::from(width) > u64::from(u32::MAX) {
        return Err("remapped lane overflows u32".into());
    }
    for alt in &mut reduction.alternatives {
        for term in alt {
            let Expr::Load {
                from: Place::Buffer { param, index },
                width: AccessWidth::W1,
                ..
            } = term
            else {
                return Err("candidate terms must be scalar table loads".into());
            };
            if param != table {
                return Err("candidate term reads unexpected table".into());
            }
            index_contract(index, scalar, prefix, reduction.counter)?;
            index::prove_remap(index, width, groups_per_outer)?;
            index::prove_index(
                index,
                reduction.counter,
                width,
                groups,
                prefix_count,
                prefix_max,
                table_count,
            )?;
            *param = "t".into();
        }
    }
    let bounds = generate::ScheduleBounds {
        groups,
        prefix_count,
        prefix_max,
        table_count,
    };
    let msl = generate::generate(&reduction, &bounds, paired)?;
    eprintln!("experimental sidecar only: not a compiler rewrite or ordinary dispatch fusion");
    eprintln!(
        "extent={width} alternatives={} terms_per_candidate={:?} outer_groups={groups} threads_per_group={}",
        reduction.alternatives.len(),
        reduction
            .alternatives
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        if paired { 128 } else { 256 }
    );
    eprintln!(
        "combine checked: original_lanes={rows} workgroup={workgroup} groups_per_outer={groups_per_outer} max_start={max_start}"
    );
    eprintln!(
        "external contract: start=0; prove all input and intermediate integer bounds, checked faults unreachable, load/store validity and arithmetic equivalence; buffers must not alias; aligned outer repetitions and disjoint scratch/output regions are required; dispatch exactly the reported group/thread shape."
    );
    print!("{msl}");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("schedule probe: {e}");
        std::process::exit(1);
    }
}
