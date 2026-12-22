//! `reducta` reductions for Go.
//!
//! A reduction is one immediately invoked function: it walks a shaped source's
//! row-major data, derives each coordinate from the flat position, evaluates
//! the single-`redde` term, and folds it into per-bucket state, mirroring the
//! MIR fold (`lower_reduction_expr`). Sum/product/all/any/count accumulate;
//! first keeps the first element whose predicate held (the predicate still runs for
//! every element) and is `nil` when none held; max/min/argmax/argmin keep a running winner (the first winner wins ties, NaN
//! is replaced by the first number); an empty max/min/arg result falls to the
//! `vel` identity, or `nil` when the reduction's type is optional. The `pro`
//! group key selects one of the result tensor's buckets and traps when
//! it is out of range; a bracketed key list (`per [i, j]`) evaluates every key,
//! traps when any one is out of its own extent, and folds them row-major into
//! one flat bucket index. `thread` selects fixed-block folding inside kernels
//! and keeps the plain fold outside them; its binder is not read. Grouped
//! argmax/argmin keep the named refusal. A term body with local statements runs
//! them in a value closure that yields the final `redde`; a body that does not
//! end in a valued `redde` keeps the named refusal.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{
    EXACT_ADD, EXACT_CLAMP_I, EXACT_CLAMP_U, EXACT_I, EXACT_MUL, EXACT_STORE, EXACT_U, EXACT_WRAP,
    EXACT_X, INF_ADD, INF_CMP, INF_I, INF_MUL,
};
use radix_hir::{HirBinOp, HirReductionOp as Op, HirStatement, HirStatementKind, HirUnOp};
use radix_types::{IndexExpr, Primitive};

pub(super) struct ReductionParts<'a> {
    pub op: Op,
    pub source: &'a HirExpression,
    /// Authored `et` companions walked with the primary over one shared index;
    /// empty for a single-source reduction.
    pub lockstep: &'a [radix_hir::HirReductionLockstep],
    /// Synthetic per-rank coordinate identities typecheck fills for a lockstep
    /// head with no authored `apud`; at most one for the walked rank-one route.
    pub walk_coordinates: &'a [(radix_hir::DefId, radix_lexer::Symbol)],
    pub coordinates: &'a [(radix_hir::DefId, radix_lexer::Symbol)],
    pub group: Option<&'a HirExpression>,
    /// Authored `thread lane` directive; a permission, not a binder.
    pub filum: Option<radix_hir::HirFilumDirective>,
    pub binding: Option<&'a (radix_hir::DefId, radix_lexer::Symbol)>,
    /// Whether the source declared the reduction binder `varia`.
    pub mutable: bool,
    /// Binder-conversion prelude statements with the raw element binder the
    /// conversion reads; empty for an unconverted binder. The walk assigns the
    /// raw binder the element, runs the prelude (its last local is the authored
    /// binder), and only then evaluates the filter and term.
    pub prelude: &'a [HirStatement],
    pub raw_binding: Option<&'a (radix_hir::DefId, radix_lexer::Symbol)>,
    pub filter: Option<&'a HirExpression>,
    pub body: Option<&'a radix_hir::HirBlock>,
    pub identity: Option<&'a HirExpression>,
}

/// The single valued `redde` (or tail expression) of a reduction term body,
/// after any local statements that run before it.
fn term_expr(body: &radix_hir::HirBlock) -> Option<&HirExpression> {
    match (body.statements.as_slice(), body.expr.as_deref()) {
        (_, Some(tail)) => Some(tail),
        ([.., last], None) => match &last.kind {
            HirStatementKind::Return(Some(value)) => Some(value),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a term body is just its value: no statements run before it.
fn is_bare_term(body: &radix_hir::HirBlock) -> bool {
    match (body.statements.as_slice(), body.expr.as_deref()) {
        ([], Some(_)) => true,
        ([stmt], None) => matches!(stmt.kind, HirStatementKind::Return(Some(_))),
        _ => false,
    }
}

fn decline(message: &str, issue: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
    }
}

fn refusal() -> CodegenError {
    decline(
        "reduction expressions are not lowered for the go target",
        "go_reduction_expression_reached_codegen",
    )
}

fn parameter_refusal() -> CodegenError {
    CodegenError::not_yet(
        "parameterized reduction operator is not lowered for the go target",
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_reduction_expression_reached_codegen",
        )],
    )
}

fn is_arg(op: Op) -> bool {
    matches!(op, Op::ArgMax | Op::ArgMin)
}

fn is_pick(op: Op) -> bool {
    matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::First)
}

/// Number of coordinates a reduction walks: the source's shape rank.
fn source_rank(codegen: &GoCodegen<'_>, shape: radix_types::IndexId) -> usize {
    match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.len(),
        _ => 1,
    }
}

fn literal_extent(codegen: &GoCodegen<'_>, index: radix_types::IndexId) -> Option<usize> {
    match codegen.types.get_index(index) {
        IndexExpr::Literal(n) => usize::try_from(*n).ok(),
        _ => None,
    }
}

/// Element type and extents (one per group key) of a grouped reduction's
/// result tensor.
fn result_buckets(
    codegen: &GoCodegen<'_>,
    result: radix_types::TypeId,
    keys: usize,
) -> Option<(radix_types::TypeId, Vec<radix_types::IndexId>)> {
    let Type::Tensor(element, shape) =
        normalize_receiver_type(codegen.types.get(result), codegen.types)
    else {
        return None;
    };
    let extents = match codegen.types.get_index(*shape) {
        IndexExpr::Tuple(dims) => dims.get(..keys)?.to_vec(),
        _ if keys == 1 => vec![*shape],
        _ => return None,
    };
    Some((*element, extents))
}

/// Resolve a retained result axis from the already-evaluated reduction source.
fn result_extent_source(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    extent: radix_types::IndexId,
    matrix_source: bool,
    source_name: &str,
) -> Option<String> {
    if let Some(literal) = literal_extent(codegen, extent) {
        return Some(literal.to_string());
    }
    let source_ty = source.ty?;
    let shape = match normalize_receiver_type(codegen.types.get(source_ty), codegen.types) {
        Type::Tensor(_, shape) | Type::Matrix(_, shape) => *shape,
        _ => return None,
    };
    let source_extents = match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        _ => vec![shape],
    };
    let axis = source_extents.iter().position(|dim| *dim == extent)?;
    if matrix_source {
        match axis {
            0 => Some(format!("{source_name}.Rows")),
            1 => Some(format!("{source_name}.Cols")),
            _ => None,
        }
    } else {
        Some(format!("{source_name}.Magnitudines()[{axis}]"))
    }
}

/// Temporaries of one emitted reduction closure.
struct Names {
    src: String,
    acc: String,
    score: String,
    seen: String,
    win: String,
    pos: String,
    elem: String,
    dims: String,
    rest: String,
    value: String,
    key: String,
    result_extents: String,
    bucket_count: String,
}

impl Names {
    fn new(codegen: &GoCodegen<'_>) -> Self {
        let site = codegen.next_site_key();
        Self {
            src: codegen.temp_name('s', site),
            acc: codegen.temp_name('a', site),
            score: codegen.temp_name('c', site),
            seen: codegen.temp_name('n', site),
            win: codegen.temp_name('w', site),
            pos: codegen.temp_name('k', site),
            elem: codegen.temp_name('e', site),
            dims: codegen.temp_name('d', site),
            rest: codegen.temp_name('r', site),
            value: codegen.temp_name('t', site),
            key: codegen.temp_name('g', site),
            result_extents: codegen.temp_name('x', site),
            bucket_count: codegen.temp_name('q', site),
        }
    }
}

/// Go types a reduction closure declares.
struct Shapes {
    failable: bool,
    result_ty: radix_types::TypeId,
    result: String,
    int: String,
    term: String,
    acc: String,
    acc_result: String,
    integer: Option<IntegerReduction>,
    /// The folded term uses the big integer carrier: the accumulator slots and
    /// every folded value are `*big.Int`, so the folds and identities go
    /// through the runtime's exact helpers, never Go arithmetic.
    big_term: bool,
    wide_fold: Option<radix_types::NumericWidth>,
}

/// Keep block partials in the exact carrier until the reduction's result type
/// applies its trapping, wrapping, or saturating store policy.
#[derive(Clone, Copy)]
struct IntegerReduction {
    term: super::exact::IntShape,
    result: super::exact::IntShape,
}

// Recover the checker's constant range proof when HIR has lost the wide
// reduction type. Refuse unknown leaves, effects, filters and large walks.
fn product_interval(
    expr: &HirExpression,
    binding: radix_hir::DefId,
    bounds: (i128, i128),
    budget: &mut usize,
) -> Option<(i128, i128)> {
    *budget = budget.checked_sub(1)?;
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(n)) => Some((i128::from(*n), i128::from(*n))),
        HirExpressionKind::Path(id) if *id == binding => Some(bounds),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            let (lo, hi) = product_interval(inner, binding, bounds, budget)?;
            Some((hi.checked_neg()?, lo.checked_neg()?))
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let (a, b) = product_interval(lhs, binding, bounds, budget)?;
            let (c, d) = product_interval(rhs, binding, bounds, budget)?;
            match op {
                HirBinOp::Add => Some((a.checked_add(c)?, b.checked_add(d)?)),
                HirBinOp::Sub => Some((a.checked_sub(d)?, b.checked_sub(c)?)),
                HirBinOp::Mul => {
                    let p = [
                        a.checked_mul(c)?,
                        a.checked_mul(d)?,
                        b.checked_mul(c)?,
                        b.checked_mul(d)?,
                    ];
                    Some((*p.iter().min()?, *p.iter().max()?))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

pub(crate) fn wide_product_tree(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod,
            lhs,
            rhs,
        ) => {
            super::inf::is_liftable(codegen, lhs)
                && super::inf::is_liftable(codegen, rhs)
                && (wide_product_tree(codegen, lhs) || wide_product_tree(codegen, rhs))
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => wide_product_tree(codegen, inner),
        _ => proven_wide_product(expr),
    }
}

pub(crate) fn proven_wide_product(expr: &HirExpression) -> bool {
    let HirExpressionKind::Reduction {
        op: Op::Product,
        source,
        binding: Some(binding),
        body: Some(body),
        group: None,
        filter: None,
        lockstep,
        prelude,
        mutable: false,
        ..
    } = &expr.kind
    else {
        return false;
    };
    if !lockstep.is_empty() || !prelude.is_empty() || !is_bare_term(body) {
        return false;
    }
    let HirExpressionKind::Range {
        end,
        step: None,
        implied_start: true,
        kind,
        ..
    } = &source.kind
    else {
        return false;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(end)) = &end.kind else {
        return false;
    };
    let Some(count) = end.checked_add(u64::from(matches!(
        kind,
        radix_hir::HirRangeKind::Inclusive
    ))) else {
        return false;
    };
    if !(2..=255).contains(&count) {
        return false;
    }
    let Some(term) = term_expr(body) else {
        return false;
    };
    let interval = |lo, hi| product_interval(term, binding.0, (lo, hi), &mut 128);
    let Some((lo, hi)) = interval(0, i128::from(count - 1)) else {
        return false;
    };
    let necessarily_wide = (0..count).any(|i| {
        interval(i128::from(i), i128::from(i))
            .is_some_and(|(lo, hi)| lo > i128::from(u64::MAX) || hi < i128::from(i64::MIN))
    });
    let magnitude = lo.unsigned_abs().max(hi.unsigned_abs());
    let bits = u128::BITS - magnitude.leading_zeros();
    let total = u128::from(bits) * u128::from(count);
    necessarily_wide && total > 128 && total <= 255
}

pub(crate) fn is_exact_reduction(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Reduction {
        op,
        source,
        group,
        body,
        ..
    } = &expr.kind
    else {
        return false;
    };
    if proven_wide_product(expr) || !matches!(op, Op::Sum | Op::Product) || group.is_some() {
        return false;
    }
    let Some(result_ty) = expr.ty else {
        return false;
    };
    if matches!(codegen.types.get(result_ty), Type::Option(_)) {
        return false;
    }
    let Some(source_ty) = source.ty else {
        return false;
    };
    let element = match normalize_receiver_type(codegen.types.get(source_ty), codegen.types) {
        Type::Range(element, _) | Type::Tensor(element, _) | Type::Matrix(element, _) => *element,
        _ => return false,
    };
    let term_ty = match body.as_ref().and_then(term_expr) {
        Some(term) => term.ty.unwrap_or(result_ty),
        None => element,
    };
    super::exact::shape_of_type_id(codegen, term_ty).is_some()
        && super::exact::shape_of_type_id(codegen, result_ty).is_some()
}

pub(super) fn generate_reduction_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    parts: &ReductionParts<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_reduction_expr_with_mode(codegen, expr, parts, false, false, writer)
}

pub(super) fn generate_exact_reduction_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    parts: &ReductionParts<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_reduction_expr_with_mode(codegen, expr, parts, true, false, writer)
}

pub(crate) fn generate_failable_reduction(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Reduction {
        op,
        source,
        lockstep,
        walk_coordinates,
        coordinates,
        group,
        filum,
        binding,
        filter,
        body,
        identity,
        mutable,
        prelude,
        raw_binding,
        ..
    } = &expr.kind
    else {
        return Err(refusal());
    };
    let parts = ReductionParts {
        op: *op,
        source,
        lockstep,
        walk_coordinates,
        coordinates,
        group: group.as_deref(),
        filum: *filum,
        binding: binding.as_ref(),
        mutable: *mutable,
        prelude,
        raw_binding: raw_binding.as_ref(),
        filter: filter.as_deref(),
        body: body.as_ref(),
        identity: identity.as_deref(),
    };
    let exact = is_exact_reduction(codegen, expr);
    let saved = if proven_wide_product(expr)
        || expr
            .ty
            .is_some_and(|ty| super::inf::big_int_width(codegen, ty).is_some())
    {
        codegen.install_wide_reduction_return(expr.ty)
    } else if exact {
        codegen.install_exact_reduction_return(expr.ty)
    } else {
        codegen.replace_current_return_ty(expr.ty)
    };
    let result = generate_reduction_expr_with_mode(codegen, expr, &parts, exact, true, writer);
    codegen.replace_current_return_ty(saved);
    result
}

fn generate_reduction_expr_with_mode(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    parts: &ReductionParts<'_>,
    exact_result: bool,
    failable: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ReductionParts {
        op,
        source,
        lockstep,
        walk_coordinates,
        coordinates,
        group,
        filum,
        binding,
        prelude,
        raw_binding,
        filter,
        body,
        identity,
        mutable,
    } = parts;
    let op = *op;
    if matches!(op, Op::Param(_)) {
        return Err(parameter_refusal());
    }
    if *filum == Some(radix_hir::HirFilumDirective::Ordered) {
        return Err(decline(
            "ordered thread reduction",
            "ordered_thread_reduction",
        ));
    }
    let kernel_parallel = filum.is_some() && codegen.current_kernel_name().is_some();
    if kernel_parallel && failable {
        return Err(decline(
            "failable kernel-parallel reductions are not lowered for the go target",
            "kernel_failable_reduction",
        ));
    }
    if kernel_parallel && filter.is_some() {
        return Err(decline(
            "filtered kernel-parallel reductions are not lowered for the go target",
            "go_reduction_expression_reached_codegen",
        ));
    }
    if kernel_parallel && !prelude.is_empty() {
        return Err(decline(
            "kernel-parallel binder-conversion reductions are not lowered for the go target",
            "go_reduction_binder_conversion_unsupported",
        ));
    }
    let (result_ty, element, rank, matrix_source, range_source) =
        reduction_source_shape(codegen, expr, source, op, *group, coordinates)?;
    if range_source && kernel_parallel {
        return Err(decline(
            "kernel-parallel range reductions are not lowered for the go target",
            "go_reduction_source_unsupported",
        ));
    }
    let term = match body {
        Some(body) => Some(term_expr(body).ok_or_else(refusal)?),
        None => None,
    };
    // A term body with local statements runs as one value closure per element.
    let term_block = body.filter(|body| !is_bare_term(body));

    let int_ty = codegen.types.primitive(Primitive::Int);
    let result_ty_is_option = matches!(codegen.types.get(result_ty), Type::Option(_));
    let keys: Vec<&HirExpression> = group
        .map(radix_hir::reduction_group_keys)
        .unwrap_or_default();
    let names = Names::new(codegen);
    let (acc_ty, extent_dims) = match group {
        Some(_) => result_buckets(codegen, result_ty, keys.len())
            .filter(|_| !keys.is_empty())
            .ok_or_else(|| {
                decline(
                    "grouped result extents must be literal or source-derived on the go target",
                    "go_reduction_group_extent_unsupported",
                )
            })?,
        None => (result_ty, Vec::new()),
    };
    let extents = extent_dims
        .iter()
        .map(|dim| {
            if kernel_parallel && literal_extent(codegen, *dim).is_none() {
                return None;
            }
            result_extent_source(codegen, source, *dim, matrix_source, &names.src)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            decline(
                "grouped result extents must be literal or source-derived on the go target",
                "go_reduction_group_extent_unsupported",
            )
        })?;
    let bucket_extents = extents
        .iter()
        .enumerate()
        .map(|(axis, _)| format!("{}[{axis}]", names.result_extents))
        .collect::<Vec<_>>();
    // A term body without a declared type falls back to the accumulator type;
    // a missing body on `first` or a range `count` is an unconditional `true`
    // predicate, and otherwise reduces the source element itself.
    let term_ty = match term {
        Some(term) => term.ty.unwrap_or(acc_ty),
        None if op == Op::First || (op == Op::Count && range_source) => {
            codegen.types.primitive(Primitive::Bool)
        }
        None => element,
    };
    let acc_result = match op {
        Op::Count => types::type_to_go(codegen, int_ty)?,
        Op::All | Op::Any => "bool".to_owned(),
        _ if group.is_some() => types::type_to_go(codegen, acc_ty)?,
        _ if result_ty_is_option => shapes_term_for_option(codegen, result_ty)?,
        _ => types::type_to_go(codegen, acc_ty)?,
    };
    let result_value_ty = if group.is_some() {
        acc_ty
    } else {
        match codegen.types.get(result_ty) {
            Type::Option(inner) => *inner,
            _ => result_ty,
        }
    };
    let wide_product = proven_wide_product(expr);
    let integer = if !wide_product && matches!(op, Op::Sum | Op::Product) {
        match (
            super::exact::shape_of_type_id(codegen, term_ty),
            super::exact::shape_of_type_id(codegen, result_value_ty),
        ) {
            (Some(term), Some(result)) => Some(IntegerReduction { term, result }),
            _ => None,
        }
    } else {
        None
    };
    let acc = if wide_product {
        "*big.Int".to_owned()
    } else if integer.is_some() {
        codegen.rt_helper(&EXACT_X)?
    } else {
        acc_result.clone()
    };
    let result = if wide_product {
        acc.clone()
    } else if exact_result && integer.is_some() && group.is_none() && !result_ty_is_option {
        acc.clone()
    } else {
        types::type_to_go(codegen, result_ty)?
    };
    let shapes = Shapes {
        failable,
        result_ty,
        result,
        int: types::type_to_go(codegen, int_ty)?,
        term: types::type_to_go(codegen, term_ty)?,
        acc: acc.clone(),
        acc_result: if wide_product {
            acc.clone()
        } else {
            acc_result
        },
        integer,
        big_term: wide_product || super::inf::big_int_width(codegen, term_ty).is_some(),
        wide_fold: super::inf::wide_width(codegen, result_value_ty),
    };
    if group.is_some() && matches!(op, Op::Max | Op::Min) && identity.is_none() {
        return Err(decline(
            "grouped max/min reductions need a vel identity on the go target",
            "go_reduction_term_unsupported",
        ));
    }
    write_prologue(
        codegen,
        writer,
        &names,
        &shapes,
        op,
        source,
        &extents,
        rank,
        range_source,
    )?;
    let walk = Walk {
        op,
        rank,
        matrix_source,
        range_source,
        coordinates,
        binding: binding.copied(),
        prelude,
        raw_binding: raw_binding.copied(),
        filter: *filter,
        mutable: *mutable,
        keys: &keys,
        extents: &bucket_extents,
        buckets: &names.bucket_count,
        term,
        term_block,
        float_term: shapes.term.starts_with("float"),
    };
    if kernel_parallel {
        write_kernel_walk(codegen, writer, &names, &shapes, &walk)?;
    } else if !lockstep.is_empty() {
        write_lockstep_range_walk(
            codegen,
            source,
            lockstep,
            walk_coordinates,
            writer,
            &names,
            &shapes,
            &walk,
        )?;
    } else if range_source {
        write_range_walk(codegen, source, writer, &names, &shapes, &walk)?;
    } else {
        write_walk(codegen, writer, &names, &shapes, &walk)?;
    }
    write_epilogue(
        codegen,
        writer,
        &names,
        &shapes,
        op,
        group.is_some(),
        exact_result,
        *identity,
        result_ty_is_option,
        rank,
        &bucket_extents,
        &names.bucket_count,
    )
}

fn reduction_source_shape(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    source: &HirExpression,
    op: Op,
    group: Option<&HirExpression>,
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
) -> Result<(radix_types::TypeId, radix_types::TypeId, usize, bool, bool), CodegenError> {
    let Some(result_ty) = expr.ty else {
        return Err(refusal());
    };
    let Some(source_ty) = source.ty else {
        return Err(refusal());
    };
    let range_source = matches!(source.kind, HirExpressionKind::Range { .. });
    let (element, shape, matrix_source) = if range_source {
        if !coordinates.is_empty() || group.is_some() || is_arg(op) {
            return Err(decline(
                "range-source reductions with coordinates, group keys or argmax/argmin are not lowered for the go target",
                "go_reduction_source_unsupported",
            ));
        }
        match normalize_receiver_type(codegen.types.get(source_ty), codegen.types) {
            Type::Range(element, _) => (*element, None, false),
            _ => {
                return Err(decline(
                    "reduction sources other than tensors, matrices or ranges are not lowered for the go target",
                    "go_reduction_source_unsupported",
                ));
            }
        }
    } else {
        if group.is_some() && is_arg(op) {
            return Err(decline(
                "grouped argmax/argmin reductions are not lowered for the go target",
                "go_reduction_grouped_arg_unsupported",
            ));
        }
        match normalize_receiver_type(codegen.types.get(source_ty), codegen.types) {
            Type::Tensor(element, shape) => (*element, Some(*shape), false),
            Type::Matrix(element, shape) => (*element, Some(*shape), true),
            _ => {
                return Err(decline(
                    "reduction sources other than tensors, matrices or ranges are not lowered for the go target",
                    "go_reduction_source_unsupported",
                ));
            }
        }
    };
    Ok((
        result_ty,
        element,
        shape.map_or(1, |shape| source_rank(codegen, shape)),
        matrix_source,
        range_source,
    ))
}

/// Unwrap an optional result type to the Go type of its payload.
fn shapes_term_for_option(
    codegen: &GoCodegen<'_>,
    result_ty: radix_types::TypeId,
) -> Result<String, CodegenError> {
    match codegen.types.get(result_ty) {
        Type::Option(inner) => types::type_to_go(codegen, *inner),
        _ => types::type_to_go(codegen, result_ty),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_prologue(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    op: Op,
    source: &HirExpression,
    extents: &[String],
    rank: usize,
    range_source: bool,
) -> Result<(), CodegenError> {
    let Names {
        src,
        acc,
        score,
        seen,
        win,
        result_extents,
        bucket_count,
        ..
    } = n;
    if shapes.failable {
        writer.write(&format!("func() ({}, error) {{ ", shapes.result));
    } else {
        writer.write(&format!("func() {} {{ ", shapes.result));
    }
    if !range_source {
        writer.write(&format!("{src} := "));
        generate_expr(codegen, source, writer)?;
        writer.write("; ");
    }
    if !extents.is_empty() {
        writer.write(&format!(
            "{result_extents} := []int{{{}}}; ",
            extents.join(", ")
        ));
    }
    writer.write(&format!("{bucket_count} := 1; "));
    for axis in 0..extents.len() {
        writer.write(&format!("{bucket_count} *= {result_extents}[{axis}]; "));
    }
    if is_arg(op) {
        writer.write(&format!(
            "{score} := make([]{}, {bucket_count}); _ = {score}; ",
            shapes.term
        ));
        writer.write(&format!(
            "{win} := make([][]int, {bucket_count}); for i := range {win} {{ {win}[i] = make([]int, {rank}) }}; "
        ));
    } else {
        writer.write(&format!(
            "{acc} := make([]{}, {bucket_count}); ",
            shapes.acc
        ));
        match op {
            Op::Param(_) => return Err(parameter_refusal()),
            Op::Sum if shapes.big_term => {
                // A `*big.Int` slot's zero must be a fresh zero value, never
                // the nil `make` leaves behind: an empty range folds the
                // operator's identity, and a nil `inf` would print as
                // `<nil>` instead of `0`.
                let zero = codegen.rt_helper(&INF_I)?;
                writer.write(&format!(
                    "for i := range {acc} {{ {acc}[i] = {zero}(0) }}; "
                ));
            }
            Op::Product if shapes.integer.is_some() => {
                let one = codegen.rt_helper(&EXACT_I)?;
                writer.write(&format!("for i := range {acc} {{ {acc}[i] = {one}(1) }}; "));
            }
            Op::Product if shapes.big_term => {
                let one = codegen.rt_helper(&INF_I)?;
                writer.write(&format!("for i := range {acc} {{ {acc}[i] = {one}(1) }}; "));
            }
            Op::Product => writer.write(&format!("for i := range {acc} {{ {acc}[i] = 1 }}; ")),
            Op::All => writer.write(&format!("for i := range {acc} {{ {acc}[i] = true }}; ")),
            _ => {}
        }
    }
    if is_pick(op) {
        writer.write(&format!(
            "{seen} := make([]bool, {bucket_count}); _ = {seen}; "
        ));
    }
    Ok(())
}

/// Inputs of the row-major walk's body.
struct Walk<'a> {
    op: Op,
    rank: usize,
    matrix_source: bool,
    range_source: bool,
    coordinates: &'a [(radix_hir::DefId, radix_lexer::Symbol)],
    binding: Option<(radix_hir::DefId, radix_lexer::Symbol)>,
    /// Binder-conversion prelude with its raw element binder; empty for an
    /// unconverted binder. Runs per element before the filter reads the
    /// converted authored binder.
    prelude: &'a [HirStatement],
    raw_binding: Option<(radix_hir::DefId, radix_lexer::Symbol)>,
    filter: Option<&'a HirExpression>,
    mutable: bool,
    /// Group key expressions; empty for an ungrouped reduction.
    keys: &'a [&'a HirExpression],
    /// Result extent of each group key, parallel to `keys`.
    extents: &'a [String],
    buckets: &'a str,
    term: Option<&'a HirExpression>,
    term_block: Option<&'a radix_hir::HirBlock>,
    float_term: bool,
}

fn write_walk(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
) -> Result<(), CodegenError> {
    let Names {
        src,
        pos,
        elem,
        dims,
        rest,
        ..
    } = n;
    let int_go = &shapes.int;
    let dimensions = if walk.matrix_source {
        format!("{dims} := []int{{{src}.Rows, {src}.Cols}}; _ = {dims}; ")
    } else {
        format!("{dims} := {src}.Magnitudines(); _ = {dims}; ")
    };
    writer.write(&dimensions);
    writer.write(&format!(
        "for {pos}, {elem} := range {src}.Planata() {{ _ = {elem}; "
    ));
    writer.write(&format!("{rest} := {pos}; _ = {rest}; "));
    let mut axis_names = Vec::with_capacity(walk.rank);
    for axis in 0..walk.rank {
        axis_names.push(match walk.coordinates.get(axis) {
            Some((def_id, _)) => codegen.resolve_def(*def_id).to_owned(),
            None => codegen.temp_name('i', codegen.next_site_key()),
        });
    }
    for (axis, name) in axis_names.iter().enumerate().rev() {
        writer.write(&format!(
            "{name} := {int_go}({rest} % {dims}[{axis}]); _ = {name}; {rest} /= {dims}[{axis}]; "
        ));
    }
    write_walk_item(codegen, writer, n, shapes, walk, elem, &axis_names)?;
    writer.write("}; ");
    Ok(())
}

/// Walk a range's runtime values, then use the same per-element binder,
/// term closure and fold as the shaped-source walker.
fn write_range_walk(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        descending,
        implied_start,
        ..
    } = &source.kind
    else {
        return Err(refusal());
    };
    let cursor = codegen.temp_name('c', codegen.next_site_key());
    let source_ty = source.ty.ok_or_else(refusal)?;
    let Type::Range(element, _) =
        normalize_receiver_type(codegen.types.get(source_ty), codegen.types)
    else {
        return Err(refusal());
    };
    let go_element = types::type_to_go(codegen, *element)?;
    let item = if super::inf::is_inf_type(codegen, *element) || go_element == "int" {
        cursor.clone()
    } else {
        format!("{go_element}({cursor})")
    };
    let def_id = walk.raw_binding.map_or(
        walk.binding.map_or(radix_hir::DefId(0), |(id, _)| id),
        |(id, _)| id,
    );
    super::control::generate_counted_range_loop(
        codegen,
        super::control::CountedRangeLoop {
            def_id,
            start,
            end,
            step: step.as_deref(),
            kind: *kind,
            implied_start: *implied_start,
            descending: *descending,
            cursor_name: Some(&cursor),
            mutable: false,
        },
        writer,
        |writer| {
            writer.write("{ ");
            writer.write(&format!("_ = {cursor}; "));
            write_walk_item(codegen, writer, n, shapes, walk, &item, &[])?;
            writer.write("; }");
            Ok(())
        },
    )?;
    writer.write("; ");
    Ok(())
}

/// Fold a lockstep reduction: the primary range and every authored `et`
/// companion walk one shared machine index, each binder holding its own
/// source's element at that position, and the term folds once per position.
/// The shared `itera` lockstep walk binds every binder, traps companion
/// length mismatches at runtime, and owns the shapes its machine loop cannot
/// carry (written ranges only, machine-width members, no inf or tensors);
/// the fold itself is the single-source walk's.
fn write_lockstep_range_walk(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    lockstep: &[radix_hir::HirReductionLockstep],
    walk_coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
) -> Result<(), CodegenError> {
    let Some(binding) = walk.binding else {
        return Err(refusal());
    };
    // The shared walk reads owned sources; the heads here are small written
    // range expressions, so the primary and companions clone into one slice.
    let mut sources = Vec::with_capacity(1 + lockstep.len());
    sources.push(source.clone());
    let mut bindings = Vec::with_capacity(1 + lockstep.len());
    bindings.push(binding);
    for joined in lockstep {
        sources.push(joined.source.clone());
        bindings.push(joined.binding);
    }
    super::control::generate_lockstep_walk_inner(
        codegen,
        &sources,
        walk_coordinates,
        &bindings,
        writer,
        shapes.failable.then_some(Some(shapes.result_ty)),
        |writer, prelude| {
            // The shared walk writes only the `for` header: the body opens
            // its own brace scope around the binder prelude and the fold.
            writer.write("{ ");
            writer.write(prelude);
            writer.write("; ");
            if let Some(filter) = walk.filter {
                if shapes.failable {
                    crate::failable_hoist::hoist_nested_failable_calls(
                        codegen,
                        filter,
                        false,
                        writer,
                        Some(shapes.result_ty),
                    )?;
                }
                writer.write("if !(");
                generate_expr(codegen, filter, writer)?;
                writer.write(") { continue; }; ");
            }
            // The primary binder holds the raw member at the shared position:
            // the term reads it by name, and a `first` pick or a term-less
            // fold stores it directly. Arg extrema refuse range sources
            // before the walk, so the fold never names axes here.
            let elem = codegen.resolve_def(binding.0);
            write_element_fold(codegen, writer, n, shapes, walk, &elem, &[])?;
            writer.write(" }");
            Ok(())
        },
    )?;
    writer.write("; ");
    Ok(())
}

/// Evaluate one source element and apply the reduction's existing bucket fold.
fn write_walk_item(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
    elem: &str,
    axis_names: &[String],
) -> Result<(), CodegenError> {
    if !walk.prelude.is_empty() {
        // The raw binder carries the element the prelude converts from; the
        // prelude's locals then bind the authored names the filter and term
        // read. A half-shaped prelude without its raw binder is refused by
        // name instead of emitting a walk that silently reads the raw value.
        let Some((raw_id, _)) = walk.raw_binding else {
            return Err(decline(
                "reduction binder conversion prelude without its raw binder",
                "go_reduction_binder_conversion_unsupported",
            ));
        };
        let raw = codegen.resolve_def(raw_id);
        writer.write(&format!("{raw} := {elem}; _ = {raw}; "));
        for stmt in walk.prelude {
            crate::stmt::generate_stmt(codegen, stmt, writer, None)?;
        }
    } else if let Some((def_id, _)) = walk.binding
        && (walk.mutable || codegen.is_used(def_id))
    {
        let name = codegen.resolve_def(def_id);
        writer.write(&format!("{name} := {elem}; _ = {name}; "));
    }
    if let Some(filter) = walk.filter {
        if shapes.failable {
            crate::failable_hoist::hoist_nested_failable_calls(
                codegen,
                filter,
                false,
                writer,
                Some(shapes.result_ty),
            )?;
        }
        writer.write("if !(");
        generate_expr(codegen, filter, writer)?;
        writer.write(") { continue; }; ");
    }
    // `elem` stays the raw member: a conversion prelude binds the authored
    // binder for the term and filter above, while a `first` pick and a
    // term-less fold store the raw member itself.
    write_element_fold(codegen, writer, n, shapes, walk, elem, axis_names)
}

/// Evaluate the term for one live position and fold it into the bucket: the
/// shared tail of the single-source and lockstep range walks. `elem` names the
/// value the fold stores when the head has no term (`first`, term-less folds).
#[allow(clippy::too_many_arguments)]
fn write_element_fold(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
    elem: &str,
    axis_names: &[String],
) -> Result<(), CodegenError> {
    let Names {
        acc,
        score,
        seen,
        win,
        value,
        key,
        ..
    } = n;
    let op = walk.op;
    write_term_value(codegen, writer, shapes, walk, elem, value)?;
    write_walk_group_keys(codegen, writer, key, walk)?;
    let slot = format!("{acc}[{key}]");
    if let Some(integer) = shapes.integer {
        if walk.range_source && walk.term_block.is_none() && walk.term.is_some() {
            let helper = codegen.rt_helper(if op == Op::Sum {
                &EXACT_ADD
            } else {
                &EXACT_MUL
            })?;
            writer.write(&format!("{slot} = {helper}({slot}, {value}) "));
            return Ok(());
        }
        return write_integer_fold(codegen, writer, op, &slot, integer.term, value);
    }
    let fold_value = if shapes.acc == shapes.term
        || (shapes.big_term && walk.range_source && walk.term_block.is_none())
    {
        value.clone()
    } else {
        format!("{}({value})", shapes.acc)
    };
    if shapes.big_term {
        return write_inf_fold(codegen, writer, n, walk, shapes, &slot, &fold_value);
    }
    match op {
        Op::Param(_) => return Err(parameter_refusal()),
        Op::Sum => writer.write(&format!("{slot} += {fold_value} ")),
        Op::Product => writer.write(&format!("{slot} *= {fold_value} ")),
        Op::Count => writer.write(&format!("if {value} {{ {slot}++ }} ")),
        Op::All => writer.write(&format!("if !{value} {{ {slot} = false }} ")),
        Op::Any => writer.write(&format!("if {value} {{ {slot} = true }} ")),
        // First live element: the predicate ran for every element; once seen,
        // later live elements never store.
        Op::First => {
            let picked = if shapes.acc.starts_with('*') {
                elem.to_owned()
            } else {
                format!("{}({elem})", shapes.acc)
            };
            writer.write(&format!(
                "if !{seen}[{key}] && {value} {{ {slot} = {picked}; {seen}[{key}] = true }} "
            ));
        }
        Op::Max | Op::Min | Op::ArgMax | Op::ArgMin => {
            let cmp = if matches!(op, Op::Max | Op::ArgMax) {
                ">"
            } else {
                "<"
            };
            let best = if is_arg(op) { score } else { acc };
            let nan = if walk.float_term {
                format!(" || ({best}[{key}] != {best}[{key}] && {value} == {value})")
            } else {
                String::new()
            };
            writer.write(&format!(
                "if !{seen}[{key}] || {value} {cmp} {best}[{key}]{nan} {{ {best}[{key}] = {value}; "
            ));
            if is_arg(op) {
                writer.write(&format!(
                    "{win}[{key}] = []int{{{}}}; ",
                    axis_names.join(", ")
                ));
            }
            writer.write(&format!("{seen}[{key}] = true }} "));
        }
    }
    Ok(())
}

/// Evaluate the term inside the active iteration and its failure frame.
fn write_term_value(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    shapes: &Shapes,
    walk: &Walk<'_>,
    elem: &str,
    value: &str,
) -> Result<(), CodegenError> {
    let op = walk.op;
    if shapes.failable && walk.term_block.is_none() {
        if let Some(term) = walk.term {
            crate::failable_hoist::hoist_nested_failable_calls(
                codegen,
                term,
                false,
                writer,
                Some(shapes.result_ty),
            )?;
        }
    }
    if shapes.failable
        && let (Some(block), Some(term)) = (walk.term_block, walk.term)
    {
        let term_ty = term.ty.ok_or_else(refusal)?;
        let err = codegen.temp_name('r', codegen.next_site_key());
        writer.write(&format!(
            "{value}, {err} := func() ({}, error) {{ ",
            shapes.term
        ));
        let saved = if super::inf::big_int_width(codegen, term_ty).is_some() {
            codegen.install_wide_reduction_return(Some(term_ty))
        } else {
            codegen.replace_current_return_ty(Some(term_ty))
        };
        let emitted = (|| {
            for stmt in &block.statements {
                crate::stmt::generate_stmt(codegen, stmt, writer, Some(term_ty))?;
            }
            if let Some(tail) = block.expr.as_deref() {
                crate::failable_hoist::hoist_nested_failable_calls(
                    codegen,
                    tail,
                    false,
                    writer,
                    Some(term_ty),
                )?;
                writer.write("return ");
                generate_expr(codegen, tail, writer)?;
                writer.write(", nil; ");
            }
            Ok(())
        })();
        codegen.replace_current_return_ty(saved);
        emitted?;
        writer.write("}(); ");
        crate::stmt::write_error_propagation_check(codegen, Some(shapes.result_ty), writer, &err)?;
    } else {
        writer.write(&format!("{value} := "));
        match (walk.term_block, walk.term) {
            (Some(block), Some(term)) => {
                let term_ty = term.ty.ok_or_else(refusal)?;
                writer.write(&format!("func() {} ", shapes.term));
                crate::stmt::write_value_block(codegen, block, term_ty, writer)?;
                writer.write("()");
            }
            (None, Some(term))
                if walk.range_source
                    && shapes.big_term
                    && !super::inf::uses_big_int(codegen, term)
                    && !super::inf::is_inf_expr(codegen, term) =>
            {
                super::inf::write_wide_tree(codegen, term, writer)?;
            }
            (None, Some(term)) if walk.range_source && shapes.integer.is_some() => {
                super::exact::generate_exact_operand(codegen, term, writer)?;
            }
            (None, Some(term)) => generate_expr(codegen, term, writer)?,
            (None, None) if op == Op::First || (op == Op::Count && walk.range_source) => {
                writer.write("true")
            }
            _ => writer.write(elem),
        }
        writer.write("; ");
    }
    Ok(())
}

/// Fold one big-integer term into its bucket. Go arithmetic and
/// comparisons are invalid on `*big.Int`, so every fold goes through the
/// runtime's exact helpers: `rt.InfAdd`, `rt.InfMul` and `rt.InfCmp`. The
/// accumulator slots carry fresh zero values from the prologue, never nil.
fn write_inf_fold(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    walk: &Walk<'_>,
    shapes: &Shapes,
    slot: &str,
    fold_value: &str,
) -> Result<(), CodegenError> {
    let Names { acc, seen, key, .. } = n;
    match walk.op {
        Op::Sum | Op::Product => {
            let op = codegen.rt_helper(if walk.op == Op::Sum {
                &INF_ADD
            } else {
                &INF_MUL
            })?;
            writer.write(&format!("{slot} = "));
            let value = format!("{op}({slot}, {fold_value})");
            if let Some(width) = shapes.wide_fold {
                super::inf::write_checked_width(codegen, width, writer, |writer| {
                    writer.write(&value);
                    Ok(())
                })?;
            } else {
                writer.write(&value);
            }
            writer.write(" ");
        }
        Op::Max | Op::Min => {
            let cmp = codegen.rt_helper(&INF_CMP)?;
            let cmp_op = if matches!(walk.op, Op::Max) { ">" } else { "<" };
            writer.write(&format!(
                "if !{seen}[{key}] || {cmp}({fold_value}, {acc}[{key}]) {cmp_op} 0 {{ {acc}[{key}] = {fold_value}; {seen}[{key}] = true }} "
            ));
        }
        // Count, all and any fold machine `bool` terms, and first and
        // argmax/argmin are refused for range sources; an `inf` term in one
        // of them never reaches here, so fail closed rather than emit Go
        // arithmetic on a `*big.Int`.
        _ => {
            return Err(super::inf_not_yet(
                "a count, all, any, first or arg reduction over unbounded integer terms",
            ));
        }
    }
    Ok(())
}

/// Temporaries for the fixed-block kernel reduction.
struct KernelWalkNames {
    data: String,
    blocks: String,
    block: String,
    start: String,
    end: String,
    launch_err: String,
    partial_acc: String,
    partial_score: String,
    partial_seen: String,
    partial_win: String,
    bucket: String,
}

impl KernelWalkNames {
    fn new(codegen: &GoCodegen<'_>) -> Self {
        let name = || codegen.temp_name('b', codegen.next_site_key());
        Self {
            data: name(),
            blocks: name(),
            block: name(),
            start: name(),
            end: name(),
            launch_err: name(),
            partial_acc: name(),
            partial_score: name(),
            partial_seen: name(),
            partial_win: name(),
            bucket: name(),
        }
    }
}

/// Run one source-order fold per fixed 1,024-lane block, then combine block slots
/// in order on the caller goroutine.
#[allow(clippy::too_many_lines)]
fn write_kernel_walk(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
) -> Result<(), CodegenError> {
    let names = KernelWalkNames::new(codegen);
    let KernelWalkNames {
        data,
        blocks,
        block,
        start,
        end,
        launch_err,
        partial_acc,
        partial_score,
        partial_seen,
        partial_win,
        ..
    } = &names;
    let Names { src, .. } = n;
    let slots = format!("{blocks} * {}", walk.buckets);
    writer.write(&format!(
        "{data} := {src}.Planata(); {blocks} := len({data}) / 1024; if len({data}) % 1024 != 0 {{ {blocks}++ }}; "
    ));
    let dimensions = if walk.matrix_source {
        format!(
            "{} := []int{{{}.Rows, {}.Cols}}; _ = {}; ",
            n.dims, src, src, n.dims
        )
    } else {
        format!("{} := {}.Magnitudines(); _ = {}; ", n.dims, src, n.dims)
    };
    writer.write(&dimensions);
    if is_arg(walk.op) {
        writer.write(&format!(
            "{partial_score} := make([]{}, {slots}); {partial_seen} := make([]bool, {slots}); {partial_win} := make([][]int, {slots}); ",
            shapes.term
        ));
    } else {
        writer.write(&format!(
            "{partial_acc} := make([]{}, {slots}); ",
            shapes.acc
        ));
        if walk.op == Op::Product && shapes.integer.is_some() {
            let one = codegen.rt_helper(&EXACT_I)?;
            writer.write(&format!(
                "for i := range {partial_acc} {{ {partial_acc}[i] = {one}(1) }}; "
            ));
        } else if matches!(walk.op, Op::Product | Op::All) {
            let identity = if walk.op == Op::Product { "1" } else { "true" };
            writer.write(&format!(
                "for i := range {partial_acc} {{ {partial_acc}[i] = {identity} }}; "
            ));
        }
        if is_pick(walk.op) {
            writer.write(&format!("{partial_seen} := make([]bool, {slots}); "));
        }
    }
    writer.write(&format!(
        "{launch_err} := rt.KernelLaunch({blocks}, faberGeneratedWorkerCount, func(chunk, lo, hi int) *rt.LaneFault {{ for {block} := lo; {block} < hi; {block}++ {{ {start} := {block} * 1024; {end} := {start} + 1024; if {end} > len({data}) {{ {end} = len({data}) }}; for {}, {} := range {data}[{start}:{end}] {{ {} += {start}; ",
        n.pos, n.elem, n.pos
    ));
    writer.write(&format!("_ = {}; ", n.elem));
    write_kernel_walk_item(codegen, writer, n, shapes, walk, &names)?;
    writer.write("} }; return nil }); if ");
    writer.write(launch_err);
    writer.writeln(" != nil { panic(");
    writer.write(launch_err);
    writer.writeln(") };");
    write_kernel_combine(codegen, writer, n, shapes, walk, &names)?;
    Ok(())
}

/// Fold one lane into its block's private slot.
#[allow(clippy::too_many_lines)]
fn write_kernel_walk_item(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
    names: &KernelWalkNames,
) -> Result<(), CodegenError> {
    let Names {
        pos,
        elem,
        dims,
        rest,
        value,
        key,
        ..
    } = n;
    let KernelWalkNames {
        data: _,
        block,
        partial_acc,
        partial_score,
        partial_seen,
        partial_win,
        ..
    } = names;
    let op = walk.op;
    writer.write(&format!("{rest} := {pos}; _ = {rest}; "));
    let mut axis_names = Vec::with_capacity(walk.rank);
    for axis in 0..walk.rank {
        axis_names.push(match walk.coordinates.get(axis) {
            Some((def_id, _)) => codegen.resolve_def(*def_id).to_owned(),
            None => codegen.temp_name('i', codegen.next_site_key()),
        });
    }
    for (axis, name) in axis_names.iter().enumerate().rev() {
        writer.write(&format!(
            "{name} := {}({rest} % {dims}[{axis}]); _ = {name}; {rest} /= {dims}[{axis}]; ",
            shapes.int
        ));
    }
    if let Some((def_id, _)) = walk.binding
        && (walk.mutable || codegen.is_used(def_id))
    {
        let name = codegen.resolve_def(def_id);
        writer.write(&format!("{name} := {elem}; _ = {name}; "));
    }
    writer.write(&format!("{value} := "));
    match (walk.term_block, walk.term) {
        (Some(block), Some(term)) => {
            let term_ty = term.ty.ok_or_else(refusal)?;
            writer.write(&format!("func() {} ", shapes.term));
            crate::stmt::write_value_block(codegen, block, term_ty, writer)?;
            writer.write("()");
        }
        (None, Some(term)) => generate_expr(codegen, term, writer)?,
        (None, None) if op == Op::First || (op == Op::Count && walk.range_source) => {
            writer.write("true")
        }
        _ => writer.write(elem),
    }
    writer.write("; ");
    write_walk_group_keys(codegen, writer, key, walk)?;
    let index = format!("{block} * {} + {key}", walk.buckets);
    let (partial, best) = if is_arg(op) {
        (partial_score, partial_score)
    } else {
        (partial_acc, partial_acc)
    };
    let slot = format!("{partial}[{index}]");
    if let Some(integer) = shapes.integer {
        return write_integer_fold(codegen, writer, op, &slot, integer.term, value);
    }
    let fold_value = if shapes.acc == shapes.term {
        value.clone()
    } else {
        format!("{}({value})", shapes.acc)
    };
    match op {
        Op::Param(_) => return Err(parameter_refusal()),
        Op::Sum | Op::Product if shapes.acc == "float32" || shapes.acc == "float64" => {
            let symbol = if op == Op::Sum { "+" } else { "*" };
            writer.write(&format!(
                "{slot} = {}({}({slot}) {symbol} {}({fold_value})) ",
                shapes.acc, shapes.acc, shapes.acc
            ));
        }
        Op::Sum => writer.write(&format!("{slot} += {fold_value} ")),
        Op::Product => writer.write(&format!("{slot} *= {fold_value} ")),
        Op::Count => writer.write(&format!("if {value} {{ {slot}++ }} ")),
        Op::All => writer.write(&format!("if !{value} {{ {slot} = false }} ")),
        Op::Any => writer.write(&format!("if {value} {{ {slot} = true }} ")),
        Op::First => writer.write(&format!(
            "if !{partial_seen}[{index}] && {value} {{ {slot} = {}({elem}); {partial_seen}[{index}] = true }} ",
            shapes.acc
        )),
        Op::Max | Op::Min | Op::ArgMax | Op::ArgMin => {
            let cmp = if matches!(op, Op::Max | Op::ArgMax) { ">" } else { "<" };
            let seen = format!("{partial_seen}[{index}]");
            let nan = if walk.float_term {
                format!(" || ({best}[{index}] != {best}[{index}] && {value} == {value})")
            } else {
                String::new()
            };
            writer.write(&format!(
                "if !{seen} || {value} {cmp} {best}[{index}]{nan} {{ {best}[{index}] = {value}; "
            ));
            if is_arg(op) {
                writer.write(&format!(
                    "{partial_win}[{index}] = []int{{{}}}; ",
                    axis_names.join(", ")
                ));
            }
            writer.write(&format!("{seen} = true }} "));
        }
    }
    Ok(())
}

fn write_integer_fold(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    op: Op,
    slot: &str,
    term: super::exact::IntShape,
    value: &str,
) -> Result<(), CodegenError> {
    let helper = codegen.rt_helper(if op == Op::Sum {
        &EXACT_ADD
    } else {
        &EXACT_MUL
    })?;
    writer.write(&format!("{slot} = {helper}({slot}, "));
    write_integer_term(codegen, term, value, writer)?;
    writer.write(") ");
    Ok(())
}

fn write_integer_term(
    codegen: &GoCodegen<'_>,
    shape: super::exact::IntShape,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (helper, carrier) = if shape.signed() {
        (&EXACT_I, "int64")
    } else {
        (&EXACT_U, "uint64")
    };
    writer.write(&format!(
        "{}({carrier}({value}))",
        codegen.rt_helper(helper)?
    ));
    Ok(())
}

pub(crate) fn write_exact_snapshot(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = expr
        .ty
        .and_then(|ty| super::exact::shape_of_type_id(codegen, ty))
        .ok_or_else(refusal)?;
    write_integer_result(codegen, shape, value, writer)
}

fn write_integer_result(
    codegen: &GoCodegen<'_>,
    shape: super::exact::IntShape,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let site = super::exact::carrier_exit_site();
    writer.write(shape.go_type());
    match shape.policy {
        super::exact::Policy::Trapping => {
            let store = codegen.rt_store_helper(&EXACT_STORE, &site)?;
            writer.write(&format!(
                "({store}[{}]({value}, \"assignment\"))",
                shape.sized_go_type()
            ));
        }
        super::exact::Policy::Wrapping => {
            let wrap = codegen.rt_store_helper(&EXACT_WRAP, &site)?;
            writer.write(&format!("({wrap}({value}))"));
        }
        super::exact::Policy::Saturating if shape.signed() => {
            let clamp = codegen.rt_store_helper(&EXACT_CLAMP_I, &site)?;
            let (lo, hi) = shape.signed_bounds();
            writer.write(&format!("({clamp}({value}, {lo}, {hi}))"));
        }
        super::exact::Policy::Saturating => {
            let clamp = codegen.rt_store_helper(&EXACT_CLAMP_U, &site)?;
            writer.write(&format!("({clamp}({value}, {}))", shape.unsigned_max()));
        }
    }
    Ok(())
}

/// Combine private block slots in source order on the host goroutine.
fn write_kernel_combine(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    walk: &Walk<'_>,
    names: &KernelWalkNames,
) -> Result<(), CodegenError> {
    let KernelWalkNames {
        blocks,
        partial_acc,
        partial_score,
        partial_seen,
        partial_win,
        bucket,
        ..
    } = names;
    let block = n.pos.as_str();
    writer.write(&format!(
        "for {block} := 0; {block} < {blocks}; {block}++ {{ for {bucket} := 0; {bucket} < {}; {bucket}++ {{ ",
        walk.buckets
    ));
    let index = format!("{block} * {} + {bucket}", walk.buckets);
    let result = format!("{}[{bucket}]", n.acc);
    let partial = if is_arg(walk.op) {
        partial_score
    } else {
        partial_acc
    };
    let part = format!("{partial}[{index}]");
    if shapes.integer.is_some() {
        let helper = codegen.rt_helper(if walk.op == Op::Sum {
            &EXACT_ADD
        } else {
            &EXACT_MUL
        })?;
        writer.write(&format!("{result} = {helper}({result}, {part}) "));
    } else {
        match walk.op {
        Op::Param(_) => return Err(parameter_refusal()),
        Op::Sum | Op::Product if shapes.acc == "float32" || shapes.acc == "float64" => {
            let symbol = if walk.op == Op::Sum { "+" } else { "*" };
            writer.write(&format!(
                "{result} = {}({}({result}) {symbol} {}({part})) ",
                shapes.acc, shapes.acc, shapes.acc
            ));
        }
        Op::Sum | Op::Product | Op::Count => {
            let symbol = if walk.op == Op::Product { "*=" } else { "+=" };
            writer.write(&format!("{result} {symbol} {part} "));
        }
        Op::All => writer.write(&format!("{result} = {result} && {part} ")),
        Op::Any => writer.write(&format!("{result} = {result} || {part} ")),
        Op::First => writer.write(&format!(
            "if !{}[{bucket}] && {partial_seen}[{index}] {{ {result} = {part}; {}[{bucket}] = true }} ",
            n.seen, n.seen
        )),
        Op::Max | Op::Min | Op::ArgMax | Op::ArgMin => {
            let cmp = if matches!(walk.op, Op::Max | Op::ArgMax) { ">" } else { "<" };
            let best = if is_arg(walk.op) { &n.score } else { &n.acc };
            let part_best = format!("{partial}[{index}]");
            let nan = if walk.float_term {
                format!(" || ({best}[{bucket}] != {best}[{bucket}] && {part_best} == {part_best})")
            } else {
                String::new()
            };
            writer.write(&format!(
                "if {partial_seen}[{index}] && (!{}[{bucket}] || {part_best} {cmp} {best}[{bucket}]{nan}) {{ {best}[{bucket}] = {part_best}; ",
                n.seen
            ));
            if is_arg(walk.op) {
                writer.write(&format!("{}[{bucket}] = {partial_win}[{index}]; ", n.win));
            }
            writer.write(&format!("{}[{bucket}] = true }} ", n.seen));
        }
        }
    }
    writer.write("} }; ");
    Ok(())
}

/// Bind the reduction bucket, folding composite keys in row-major order.
fn write_walk_group_keys(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    key: &str,
    walk: &Walk<'_>,
) -> Result<(), CodegenError> {
    match walk.keys {
        [] => writer.write(&format!("{key} := 0; ")),
        [group] => write_group_key(codegen, writer, key, group, &walk.extents[0])?,
        keys => {
            let mut names = Vec::with_capacity(keys.len());
            for (axis, (group, extent)) in keys.iter().zip(walk.extents).enumerate() {
                let name = format!("{key}_{axis}");
                write_group_key(codegen, writer, &name, group, extent)?;
                names.push(name);
            }
            let mut flat = names[0].clone();
            for (axis, (name, extent)) in names.iter().zip(walk.extents).enumerate().skip(1) {
                // Row-major: ((k0 * D1 + k1) * D2 + k2). The running fold is a
                // sum from the second step on, so it needs its own parentheses.
                let head = if axis == 1 { flat } else { format!("({flat})") };
                flat = format!("{head} * {extent} + {name}");
            }
            writer.write(&format!("{key} := {flat}; "));
        }
    }
    Ok(())
}

/// One group key: evaluated as an `int` and trapped when outside `0..extent`.
fn write_group_key(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    name: &str,
    group: &HirExpression,
    extent: &str,
) -> Result<(), CodegenError> {
    writer.write(&format!("{name} := int("));
    generate_expr(codegen, group, writer)?;
    writer.write(&format!(
        "); if {name} < 0 || {name} >= {extent} {{ {} }}; ",
        crate::trap_form::fail(codegen, "tensor set invalid index")
    ));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_epilogue(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    n: &Names,
    shapes: &Shapes,
    op: Op,
    grouped: bool,
    exact_result: bool,
    identity: Option<&HirExpression>,
    optional: bool,
    rank: usize,
    extents: &[String],
    buckets: &str,
) -> Result<(), CodegenError> {
    let Names {
        acc,
        seen,
        win,
        key,
        ..
    } = n;
    let ok = if shapes.failable { ", nil" } else { "" };
    if grouped {
        if matches!(op, Op::Max | Op::Min)
            && let Some(identity) = identity
        {
            writer.write(&format!(
                "for {key} := 0; {key} < {buckets}; {key}++ {{ if !{seen}[{key}] {{ {acc}[{key}] = {}(",
                shapes.acc
            ));
            generate_expr(codegen, identity, writer)?;
            writer.write(") } }; ");
        }
        let values = if let Some(integer) = shapes.integer {
            let values = n.value.as_str();
            writer.write(&format!(
                "{values} := make([]{}, {buckets}); for {key} := range {values} {{ {values}[{key}] = ",
                shapes.acc_result
            ));
            write_integer_result(codegen, integer.result, &format!("{acc}[{key}]"), writer)?;
            writer.write(" }; ");
            values
        } else {
            acc.as_str()
        };
        writer.write(&format!(
            "return {}{{}}.Strue({values}, []int{{{}}}){ok} }}()",
            shapes.result,
            extents.join(", ")
        ));
        return Ok(());
    }
    if let Some(integer) = shapes.integer {
        if exact_result {
            writer.write(&format!("return {acc}[0]{ok} }}()"));
            return Ok(());
        }
        let value = n.value.as_str();
        writer.write(&format!("{value} := "));
        write_integer_result(codegen, integer.result, &format!("{acc}[0]"), writer)?;
        if optional {
            writer.write(&format!("; return &{value}{ok} }}()"));
        } else {
            writer.write(&format!("; return {value}{ok} }}()"));
        }
        return Ok(());
    }
    let value = if is_arg(op) {
        if rank == 1 {
            // The window holds Go `int` coordinates; the result is the
            // declared index type (`i32`, `u8`, ...), so convert.
            if shapes.acc == shapes.int {
                format!("{win}[0][0]")
            } else {
                format!("{}({win}[0][0])", shapes.acc)
            }
        } else {
            let coords = (0..rank)
                .map(|axis| format!("{win}[0][{axis}]"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("[]any{{{coords}}}")
        }
    } else if matches!(op, Op::Count) && !optional && shapes.result != shapes.int {
        // The tally runs in Go `int`; the declared result may be a sized type.
        format!("{}({acc}[0])", shapes.result)
    } else if shapes.acc != shapes.acc_result {
        format!("{}({acc}[0])", shapes.acc_result)
    } else {
        format!("{acc}[0]")
    };
    if is_pick(op) && (identity.is_some() || optional) {
        writer.write(&format!("if !{seen}[0] {{ "));
        match identity {
            Some(identity) => {
                writer.write(&format!("v := {}(", shapes.acc));
                generate_expr(codegen, identity, writer)?;
                writer.write(&format!(
                    "); return {}v{ok} ",
                    if optional { "&" } else { "" }
                ));
            }
            None => writer.write(&format!("return nil{ok} ")),
        }
        writer.write("}; ");
    }
    if optional {
        writer.write(&format!("v := {value}; return &v{ok} }}()"));
    } else {
        writer.write(&format!("return {value}{ok} }}()"));
    }
    Ok(())
}

#[cfg(test)]
#[path = "reduction_test.rs"]
mod tests;

/// Emit a carried fold as an inline walk in a value closure.
pub(super) fn generate_carried_reduce(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = || radix_codegen_shared::carried_reduce_target_unsupported_named("go");
    let HirExpressionKind::CarriedReduce {
        init,
        carry,
        state_ty: Some(state_ty),
        levels,
        nest,
    } = &expr.kind
    else {
        return Err(unsupported());
    };
    // The value closure cannot return an error to an enclosing Go failure
    // frame. Refuse these until the fold can propagate that channel.
    if codegen.in_failable_context()
        && !codegen.unhandled_call_panics()
        && [init.as_ref(), nest.as_ref()].iter().any(|part| {
            crate::failable_hoist::expression_has_failable_call(codegen, part)
                || crate::failable_hoist::expression_has_failable_conversion(codegen, part)
                || contains_throw(part)
        })
    {
        return Err(unsupported());
    }
    let mut bodies = Vec::new();
    if !carried_bodies(nest, *levels, &mut bodies) {
        return Err(unsupported());
    }
    let name = codegen.resolve_def(carry.0);
    let stop = format!("__carry_stop_{}", codegen.next_site_key());
    writer.write("func() ");
    writer.write(&types::type_to_go(codegen, *state_ty)?);
    writer.write(" { var ");
    writer.write(name);
    writer.write(" ");
    writer.write(&types::type_to_go(codegen, *state_ty)?);
    writer.write(" = ");
    generate_expr_for_go_type(codegen, init, *state_ty, writer)?;
    // The extra scope lets stop leave the whole nest without jumping over
    // declarations. Go also requires every declared label to be referenced.
    writer.writeln("; {");
    writer.writeln(&format!("if false {{ goto {stop} }}"));
    let saved = codegen.carried_step.replace(Some(crate::CarriedStep {
        carry: carry.0,
        ty: *state_ty,
        bodies,
        active_loop: None,
        next: None,
        stop: stop.clone(),
    }));
    let result = crate::stmt::write_expr_stmt(codegen, nest, writer, None);
    codegen.carried_step.replace(saved);
    result?;
    writer.writeln("}");
    writer.writeln(&format!("{stop}:"));
    writer.write("return ");
    writer.write(name);
    writer.write(" }()");
    Ok(())
}

/// Find each innermost loop body, including field-walk specializations.
fn carried_bodies(
    expr: &HirExpression,
    levels: usize,
    out: &mut Vec<(radix_hir::HirId, radix_diagnostics::Span)>,
) -> bool {
    if levels == 0 {
        return false;
    }
    let descend = |body: &radix_hir::HirBlock, out: &mut Vec<_>| {
        if levels == 1 {
            out.push((expr.id, body.span));
            true
        } else if let Some(HirStatement {
            kind: HirStatementKind::Expr(next),
            ..
        }) = body.statements.last()
        {
            carried_bodies(next, levels - 1, out)
        } else if let Some(next) = body.expr.as_deref() {
            carried_bodies(next, levels - 1, out)
        } else {
            false
        }
    };
    match &expr.kind {
        HirExpressionKind::For { body, .. }
        | HirExpressionKind::ForLockstep { body, .. }
        | HirExpressionKind::ForRange { body, .. } => descend(body, out),
        HirExpressionKind::ForFields {
            steps,
            authored_body,
            ..
        } => {
            if steps.is_empty() {
                descend(authored_body, out)
            } else {
                steps.iter().all(|step| descend(&step.body, out))
            }
        }
        _ => false,
    }
}

fn contains_throw(expr: &HirExpression) -> bool {
    use radix_hir::visit::HirVisitor;
    struct Finder(bool);
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Throw(_)) {
                self.0 = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder(false);
    finder.visit_expr(expr);
    finder.0
}
