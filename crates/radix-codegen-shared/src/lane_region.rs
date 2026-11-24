//! Structural selection of top-level lane regions from analyzed HIR.
//!
//! This borrowed query requires one coherent analyzed HIR identity namespace. Its result borrows
//! the original region-bearing expression for exactly the input block's lifetime; it does not
//! prove kernel legality, rank, shape coverage, numeric range, ABI suitability, or backend support.
//! It constructs no MIR, renders no diagnostics, stores no persistent analysis, and performs no I/O.

use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirIteraMode, HirReductionOp,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};

/// Structural category of a selected top-level lane region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneRegionKind {
    /// An `Ex` iteration with a lane binder.
    Iteration,
    /// A recognized grid reduction with a lane binder.
    Reduction,
}

/// A recognized region, retaining its original HIR expression identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneRegionSelection<'hir> {
    /// Original outer region-bearing expression, including supported wrappers.
    pub expression: &'hir HirExpression,
    /// Underlying lane binder identity and interned name. `None` for a grouped reduction
    /// written without `thread lane let … { … }`: its term is the element itself, and no source
    /// name refers to the lane.
    pub lane_binding: Option<(DefId, Symbol)>,
    /// Whether the expression is an iteration or reduction.
    pub kind: LaneRegionKind,
}

/// Structural refusal while scanning a block for its single executable lane region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneRegionError {
    /// A second region follows a previously recognized region.
    SecondRegion { first_span: Span, second_span: Span },
    /// Executable work follows an iteration region.
    PostLoopStatement {
        region_span: Span,
        statement_span: Span,
    },
}

/// Select the single top-level lane region using the structural MIR-preparation contract.
///
/// Only top-level statements and the optional tail are inspected. This query is not an admission
/// proof: target and kernel legality remain responsibilities of later phases.
///
/// # Errors
/// Returns an error when more than one top-level lane region is present or
/// executable work follows an iteration region.
pub fn select_lane_region(
    block: &HirBlock,
) -> Result<Option<LaneRegionSelection<'_>>, LaneRegionError> {
    let mut regions: Vec<&HirExpression> = block.statements.iter().filter_map(lane_loop).collect();
    if let Some(tail) = block.expr.as_deref().and_then(tail_lane_loop) {
        regions.push(tail);
    }
    let Some(first) = regions.first().copied() else {
        return Ok(None);
    };
    if let Some(second) = regions.get(1) {
        return Err(LaneRegionError::SecondRegion {
            first_span: first.span,
            second_span: second.span,
        });
    }
    let returned_alias = block.statements.iter().find_map(|statement| {
        let HirStatementKind::Local(local) = &statement.kind else {
            return None;
        };
        local
            .init
            .as_ref()
            .filter(|init| init.id == first.id)
            .map(|_| local.def_id)
    });
    let after_loop = block.statements.iter()
        .skip_while(|statement| lane_loop(statement).is_none_or(|expr| expr.id != first.id))
        .skip(1)
        .find(|statement| {
            let returns_alias = returned_alias.is_some_and(|alias| matches!(
                &statement.kind,
                HirStatementKind::Redde(Some(expr)) if matches!(&expr.kind, HirExpressionKind::Path(def_id) if *def_id == alias)
            ));
            !returns_alias && !matches!(statement.kind, HirStatementKind::Tacet | HirStatementKind::Redde(None))
        });
    let trailing = block.expr.as_deref().filter(|expr| expr.id != first.id);
    if !is_reduce_region(first)
        && let Some(statement_span) = after_loop
            .map(|statement| statement.span)
            .or(trailing.map(|expr| expr.span))
    {
        return Err(LaneRegionError::PostLoopStatement {
            region_span: first.span,
            statement_span,
        });
    }
    let (kind, lane_binding) = if let Some(reduction) = grid_reduction_from_expr(first) {
        let HirExpressionKind::Reduction { filum, .. } = &reduction.kind else {
            return Ok(None);
        };
        (LaneRegionKind::Reduction, *filum)
    } else {
        let HirExpressionKind::Itera {
            filum: Some(binding),
            mode: HirIteraMode::Ex,
            ..
        } = &first.kind
        else {
            return Ok(None);
        };
        (LaneRegionKind::Iteration, Some(*binding))
    };
    Ok(Some(LaneRegionSelection {
        expression: first,
        lane_binding,
        kind,
    }))
}

/// Return a grid reduction using the existing one-conversion/coalesce recognition rule.
///
/// A conversion without a recovery path is only a type annotation around the reduction, so it
/// forwards to the same recognition as an implicit store narrowing.
pub fn grid_reduction_from_expr(expr: &HirExpression) -> Option<&HirExpression> {
    let expr = peel_conversion(expr);
    let reduction = match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, _) => lhs.as_ref(),
        _ => expr,
    };
    matches!(
        &reduction.kind,
        HirExpressionKind::Reduction {
            filum: Some(_),
            group: None,
            ..
        }
    )
    .then_some(reduction)
    .or_else(|| grouped_grid_reduction(reduction))
}

fn lane_loop(statement: &HirStatement) -> Option<&HirExpression> {
    match &statement.kind {
        HirStatementKind::Expr(expr) => tail_lane_loop(expr),
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .and_then(|expr| grouped_grid_reduction(expr).map(|_| expr)),
        HirStatementKind::Redde(Some(expr)) if grid_reduction_from_expr(expr).is_some() => {
            Some(expr)
        }
        _ => None,
    }
}

fn tail_lane_loop(expr: &HirExpression) -> Option<&HirExpression> {
    if matches!(
        &expr.kind,
        HirExpressionKind::Itera {
            filum: Some(_),
            mode: HirIteraMode::Ex,
            ..
        }
    ) {
        return Some(expr);
    }
    // `x ← reduce …` and `out ⇇ reduce …` both hand the reduction's result to a destination;
    // a device body forwards the copy-into to its output buffer.
    let candidate = match &expr.kind {
        HirExpressionKind::Assign(_, value) | HirExpressionKind::CopyInto { value, .. } => {
            value.as_ref()
        }
        _ => expr,
    };
    grid_reduction_from_expr(candidate).map(|_| candidate)
}

/// A grouped reduction a device runs as one whole-grid collective: `sum`, `count`, `max` or
/// `min`, with or without a `thread lane let … { … }` term (without one, the term is the
/// element itself).
fn grouped_grid_reduction(expr: &HirExpression) -> Option<&HirExpression> {
    matches!(
        &expr.kind,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum
                | HirReductionOp::Count
                | HirReductionOp::Max
                | HirReductionOp::Min,
            group: Some(_),
            ..
        }
    )
    .then_some(expr)
}

fn peel_conversion(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::Conversio {
            source,
            implicit,
            recovery: None,
            ..
        } if implicit.is_some() || source.ty == expr.ty => peel_conversion(source),
        _ => expr,
    }
}

fn is_reduce_region(expr: &HirExpression) -> bool {
    grid_reduction_from_expr(expr).is_some()
}

#[cfg(test)]
#[path = "lane_region_test.rs"]
mod tests;
