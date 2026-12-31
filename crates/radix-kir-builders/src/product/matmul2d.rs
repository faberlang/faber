//! Metal 4 `mpp::tensor_ops::matmul2d` dense `f16` GEMM lowering.
//!
//! Lowers eligible dense `f16` `NN` (`RightLayout::RowMajor`) and `NT`
//! (`RightLayout::OutIn`) products into a single workgroup-cooperative
//! [`radix_kir::Stmt::Matmul2d`] with `f32` cooperative accumulators and
//! shape-sensitive tile selection across `(M, N, K)` regimes.

use crate::LowerError;
use crate::product::{
    Classes, ProductSpec, RightLayout, build_one_row, classes_of, index_product, is_direct_gemv,
    read_buffers,
};
use crate::row_stats::{nonzero, size_expr};
use radix_kir::build::expr::{add, div, group_x, index, lit_u32, mul, sub};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::capability::Feature;
use radix_kir::ir::CompareOp;
use radix_kir::{
    Access, ClassPredicate, Determinism, KernelTier, Launch, Program, ScalarType, Size, SpanReason,
    StageSpan, Target,
};

/// Selected `mpp::tensor_ops::matmul2d` tile geometry for one `(M, N, K)` regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Matmul2dTile {
    pub tile_m: u16,
    pub tile_n: u16,
    pub simdgroups: u8,
}

/// Deterministically select `(TM, TN, NSG)` by `(M, N, K)` regime so short and
/// medium sequences (`M ~ 64–160`) saturate threadgroups instead of
/// under-utilizing cores, while large or runtime `M` uses a wider `64×64` tile.
#[must_use]
pub const fn select_matmul2d_tile(m: Option<u64>, n: Option<u64>, _k: Option<u64>) -> Matmul2dTile {
    let narrow_n = matches!(n, Some(v) if v <= 32);
    match m {
        Some(v) if v <= 64 => Matmul2dTile {
            tile_m: 32,
            tile_n: 32,
            simdgroups: 4,
        },
        Some(v) if v <= 192 => Matmul2dTile {
            tile_m: 32,
            tile_n: if narrow_n { 32 } else { 64 },
            simdgroups: 4,
        },
        _ => Matmul2dTile {
            tile_m: 64,
            tile_n: if narrow_n { 32 } else { 64 },
            simdgroups: 4,
        },
    }
}

/// Attempt to lower `spec` to a Metal 4 `Stmt::Matmul2d` class list.
///
/// Returns `Ok(None)` for any ineligible target, determinism mode, dtype,
/// layout, batching, or degenerate shape so callers fall through unchanged to
/// existing classes.
///
/// # Errors
///
/// Propagates extent-expression or one-row lowering errors when eligible.
pub fn try_build_classes(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Option<Vec<Program>>, LowerError> {
    if !is_eligible(spec, target) {
        return Ok(None);
    }
    let literal = |size: &Size| size.literal().ok().flatten();
    let m_lit = literal(&spec.m);
    let n_lit = literal(&spec.n);
    let k_lit = literal(&spec.k);
    let tile = select_matmul2d_tile(m_lit, n_lit, k_lit);
    let threads = u32::from(tile.simdgroups).saturating_mul(target.subgroup_width);
    if target.subgroup_width != 32 || threads == 0 || threads > target.max_workgroup {
        return Ok(None);
    }
    if let (Some(m), Some(n)) = (m_lit, n_lit) {
        let grid = m
            .div_ceil(u64::from(tile.tile_m))
            .checked_mul(n.div_ceil(u64::from(tile.tile_n)));
        if grid.is_none_or(|g| g == 0 || g > target.max_grid[0]) {
            return Ok(None);
        }
    }

    let matmul_program = build_matmul2d(spec, target, tier, tile)?;
    Ok(Some(match classes_of(spec) {
        Classes::OneRow => return Ok(None),
        Classes::OneRowThenTile => {
            let mut first = build_one_row(spec, target, tier)?;
            first.selection = Some(ClassPredicate::Compare {
                lhs: spec.m.clone(),
                op: CompareOp::Eq,
                rhs: Size::lit(1),
            });
            vec![first, matmul_program]
        }
        Classes::Tile => vec![matmul_program],
    }))
}

fn is_eligible(spec: &ProductSpec, target: &Target) -> bool {
    let literal = |size: &Size| size.literal().ok().flatten();
    let m_lit = literal(&spec.m);
    let n_lit = literal(&spec.n);
    let k_lit = literal(&spec.k);
    if !target.supports(Feature::Matmul2d)
        || spec.determinism != Determinism::Bounded
        || spec.scaled.is_some()
        || spec.bias.is_some()
        || spec.left.1 != ScalarType::F16
        || spec.right.1 != ScalarType::F16
        || !matches!(spec.output.1, ScalarType::F32 | ScalarType::F16)
        || !matches!(spec.layout, RightLayout::RowMajor | RightLayout::OutIn)
        || literal(&spec.batch) != Some(1)
        || literal(&spec.right_batch) != Some(1)
        || k_lit == Some(1)
        || m_lit == Some(1)
        || is_direct_gemv(spec)
    {
        return false;
    }
    if matches!(m_lit, Some(0)) || matches!(n_lit, Some(0)) || matches!(k_lit, Some(0)) {
        return false;
    }
    let limit = u64::from(u32::MAX);
    if [m_lit, n_lit, k_lit]
        .into_iter()
        .flatten()
        .any(|v| v > limit)
    {
        return false;
    }
    true
}

fn build_matmul2d(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
    tile: Matmul2dTile,
) -> Result<Program, LowerError> {
    let mut kernel = KernelBuilder::new(&format!("{}.matmul2d", spec.name));
    let (left, right) = read_buffers(&mut kernel, spec);
    let output = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    let m = {
        let value = size_expr(&mut kernel, &spec.m)?;
        kernel.bind(value)
    };
    let k = {
        let value = size_expr(&mut kernel, &spec.k)?;
        kernel.bind(value)
    };
    let n = {
        let value = size_expr(&mut kernel, &spec.n)?;
        kernel.bind(value)
    };

    let tm = u32::from(tile.tile_m);
    let tn = u32::from(tile.tile_n);
    let tiles_n = kernel.bind(div(index(add(n.clone(), lit_u32(tn - 1))), lit_u32(tn)));
    let gid = group_x();
    let tile_row_idx = kernel.bind(div(gid.clone(), nonzero(tiles_n.clone())));
    let tile_col_idx = kernel.bind(index(sub(
        gid,
        index_product(tile_row_idx.clone(), tiles_n),
    )));
    let tile_row = kernel.bind(index(mul(tile_row_idx, lit_u32(tm))));
    let tile_col = kernel.bind(index(mul(tile_col_idx, lit_u32(tn))));

    kernel.matmul2d(
        tile.tile_m,
        tile.tile_n,
        tile.simdgroups,
        spec.layout == RightLayout::OutIn,
        ScalarType::F16,
        ScalarType::F32,
        spec.output.1,
        left.at(lit_u32(0)),
        right.at(lit_u32(0)),
        output.at(lit_u32(0)),
        m,
        n,
        k,
        tile_row,
        tile_col,
    );

    let grid = Size::Mul(
        Box::new(Size::DivCeil(
            Box::new(spec.m.clone()),
            Box::new(Size::lit(u64::from(tile.tile_m))),
        )),
        Box::new(Size::DivCeil(
            Box::new(spec.n.clone()),
            Box::new(Size::lit(u64::from(tile.tile_n))),
        )),
    );
    let workgroup = Size::lit(u64::from(tile.simdgroups) * u64::from(target.subgroup_width));
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    program.stage(kernel.finish(), Launch::linear(workgroup, grid));
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    Ok(program.build())
}

#[cfg(test)]
#[path = "matmul2d_test.rs"]
mod tests;
