//! Structural selection of top-level lane regions from analyzed HIR.
//!
//! This borrowed query requires one coherent analyzed HIR identity namespace. Its result borrows
//! the original region-bearing expression for exactly the input block's lifetime; it does not
//! prove kernel legality, rank, shape coverage, numeric range, ABI suitability, or backend support.
//! It constructs no MIR, renders no diagnostics, stores no persistent analysis, and performs no I/O.

use radix_hir::{
    HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirFilumDirective, HirForMode,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::Span;
use radix_types::DefId;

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
    /// Whether the region's head authored the `thread lane` directive. The directive binds no
    /// name: the lowering names the lane parameter itself, and no source name refers to the lane.
    pub filum_authored: bool,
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
    select_lane_region_filtered(block, &|_| false)
}

/// Select lane regions, including size-generic range candidates for device lowering.
pub fn select_lane_region_with_ranges<'a>(
    block: &'a HirBlock,
    range_bound: impl Fn(DefId) -> bool,
) -> Result<Option<LaneRegionSelection<'a>>, LaneRegionError> {
    select_lane_region_filtered(block, &range_bound)
}

fn select_lane_region_filtered<'a>(
    block: &'a HirBlock,
    range_bound: &impl Fn(DefId) -> bool,
) -> Result<Option<LaneRegionSelection<'a>>, LaneRegionError> {
    let mut regions: Vec<&HirExpression> = block
        .statements
        .iter()
        .filter_map(|s| lane_loop(s, range_bound))
        .collect();
    if let Some(tail) = block
        .expr
        .as_deref()
        .and_then(|expr| tail_lane_loop(expr, range_bound))
    {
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
        .skip_while(|statement| lane_loop(statement, range_bound).is_none_or(|expr| expr.id != first.id))
        .skip(1)
        .find(|statement| {
            let returns_alias = returned_alias.is_some_and(|alias| matches!(
                &statement.kind,
                HirStatementKind::Return(Some(expr)) if matches!(&expr.kind, HirExpressionKind::Path(def_id) if *def_id == alias)
            ));
            !returns_alias && !matches!(statement.kind, HirStatementKind::Pass | HirStatementKind::Return(None))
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
    let (kind, filum_authored) = if let Some(reduction) = grid_reduction_from_expr(first) {
        let HirExpressionKind::Reduction { filum, .. } = &reduction.kind else {
            return Ok(None);
        };
        (LaneRegionKind::Reduction, filum.is_some())
    } else {
        (LaneRegionKind::Iteration, true)
    };
    Ok(Some(LaneRegionSelection {
        expression: first,
        filum_authored,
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

fn lane_loop<'a>(
    statement: &'a HirStatement,
    range_bound: &impl Fn(DefId) -> bool,
) -> Option<&'a HirExpression> {
    match &statement.kind {
        HirStatementKind::Expr(expr) => tail_lane_loop(expr, range_bound),
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .filter(|expr| grid_reduction_from_expr(expr).is_some()),
        HirStatementKind::Return(Some(expr)) if grid_reduction_from_expr(expr).is_some() => {
            Some(expr)
        }
        _ => None,
    }
}

fn tail_lane_loop<'a>(
    expr: &'a HirExpression,
    range_bound: &impl Fn(DefId) -> bool,
) -> Option<&'a HirExpression> {
    if matches!(
        &expr.kind,
        HirExpressionKind::For {
            filum: Some(_),
            mode: HirForMode::From,
            ..
        } | HirExpressionKind::ForLockstep {
            thread: Some(_),
            ..
        }
    ) || generic_exclusive_lane_range(expr).is_some_and(range_bound)
        || lockstep_lane_head(expr)
    {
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

/// A size-named exclusive range can use the tensor carrying that size as its launch domain.
pub fn generic_exclusive_lane_range(expr: &HirExpression) -> Option<DefId> {
    let HirExpressionKind::For {
        filum:
            Some(radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                ..
            }),
        mode: HirForMode::Range,
        iter,
        ..
    } = &expr.kind
    else {
        return None;
    };
    let HirExpressionKind::Range {
        end,
        step: None,
        kind: radix_hir::HirRangeKind::Exclusive,
        implied_start: true,
        ..
    } = &iter.kind
    else {
        return None;
    };
    if let HirExpressionKind::Path(def) = end.kind {
        Some(def)
    } else {
        None
    }
}

/// Find a lockstep clause on the generated same-domain spine of this loop head.
/// The prefix contains only the current clause's binder prelude.
pub fn lockstep_lane_head(mut expr: &HirExpression) -> bool {
    let Some(domain) = iteration_thread(expr) else {
        return false;
    };
    loop {
        match &expr.kind {
            HirExpressionKind::ForLockstep { .. } => return true,
            HirExpressionKind::For {
                body,
                guard_prelude_len,
                ..
            } => {
                let Some(next) = next_head_clause(body, *guard_prelude_len, domain) else {
                    return false;
                };
                expr = next;
            }
            _ => return false,
        }
    }
}

/// Thread directive of an iteration, irrespective of its source carrier.
pub fn iteration_thread(expr: &HirExpression) -> Option<radix_hir::HirFilum> {
    match &expr.kind {
        HirExpressionKind::For { filum, .. } => *filum,
        HirExpressionKind::ForLockstep { thread, .. } => *thread,
        _ => None,
    }
}

/// The next clause is the sole statement after the binder prelude and shares the directive.
pub fn next_head_clause(
    body: &HirBlock,
    prelude: usize,
    thread: radix_hir::HirFilum,
) -> Option<&HirExpression> {
    if body.expr.is_some() {
        return None;
    }
    let [stmt] = body.statements.get(prelude..)? else {
        return None;
    };
    let HirStatementKind::Expr(expr) = &stmt.kind else {
        return None;
    };
    (iteration_thread(expr) == Some(thread)).then_some(expr)
}

/// A grouped reduction a device runs as one whole-grid collective: `sum`, `count`, `max` or
/// `min`, with or without a `thread lane let … { … }` term (without one, the term is the
/// element itself). Grouped `argmax`/`argmin` with an explicit `thread` directive and explicitly
/// ordered products use the defined grid tree too.
fn grouped_grid_reduction(expr: &HirExpression) -> Option<&HirExpression> {
    let HirExpressionKind::Reduction {
        op,
        group: Some(_),
        filum,
        ..
    } = &expr.kind
    else {
        return None;
    };
    (matches!(
        op,
        HirReductionOp::Sum | HirReductionOp::Count | HirReductionOp::Max | HirReductionOp::Min
    ) || (matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin) && filum.is_some())
        || (*op == HirReductionOp::Product && *filum == Some(HirFilumDirective::Ordered)))
    .then_some(expr)
}

fn peel_conversion(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::Conversion {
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
