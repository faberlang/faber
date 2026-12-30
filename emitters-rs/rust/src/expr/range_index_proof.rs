//! Scoped range-loop index facts for statically shaped tensor reads.
//!
//! A plain `for range 0 ‥ N let i` walk proves more than the binder's interval:
//! when the start is non-negative, the walk has no step, and the end is a
//! literal or an immutable size parameter, the binder indexes its axis inside
//! `[0, end)` (or `[0, end]` for an inclusive range). A read `x[[i, j]]` whose
//! every axis carries such a fact is in bounds for the admitted region shape,
//! so it can use the dense read's unchecked `at` instead of `at_checked`.
//!
//! The row-major base of a read is computed once per iteration of the innermost
//! range body, before the body's statements: the prefix (every axis but the
//! last) is invariant across that body, while the last index is the walked
//! coordinate. [`push_body_read_bases`] pre-scans the body for those reads and
//! binds one `let` per `(root, prefix)`; [`read_base_name`] lets the read
//! rewrite find the binding. A read with an unproven axis, or one emitted on a
//! path whose body was not pre-scanned, keeps `at_checked`.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{self, HirVisitor};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId, HirLiteral, HirRangeKind};
use radix_syntax::GenericParamKind;
use radix_types::TypeTable;

use super::read_region::{RegionAccess, RegionDim};
use super::{CodegenError, ExprEmitter};

/// The upper bound a range fact proves: a literal or an immutable size
/// parameter, expressed as an exclusive upper bound so `0 ‥ N` and `0 ‥= N-1`
/// both compare against an axis extent `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeEnd {
    Literal(i64),
    Size(DefId),
}

/// One scoped range fact: the binder and the exclusive upper bound its walk
/// cannot reach (the normalized end term).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RangeIndexFact {
    pub(crate) binder: DefId,
    pub(crate) end: RangeEnd,
}

/// The fact a plain `itera ab` range installs for its body, or `None` when the
/// walk is not unstepped, the binder is mutable, the start is not proven
/// non-negative, or the end is not cheap to compare with a region axis.
pub(super) fn range_fact(
    emitter: &ExprEmitter<'_, '_>,
    mode: super::HirForMode,
    iter: &HirExpression,
    binding: DefId,
    mutable_binder: bool,
) -> Option<RangeIndexFact> {
    if mode != super::HirForMode::Range {
        return None;
    }
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &iter.kind
    else {
        return None;
    };
    if mutable_binder || emitter.codegen.local_requires_mutable_binding(binding) {
        return None;
    }
    // An explicit `step 1` is the unstepped walk; any other step, or a step the
    // proof cannot read, skips indices and proves no contiguous axis.
    if step
        .as_deref()
        .is_some_and(|step| !matches!(step.kind, HirExpressionKind::Literal(HirLiteral::Int(1))))
    {
        return None;
    }
    if !start_non_negative(emitter, start) {
        return None;
    }
    let end = range_end(emitter, end, *kind)?;
    // A descending walk starts above its end too, so the fact's upper bound is
    // only the end when the start cannot lie past it. `0 ‥ N` and `i + 1 ‥ C`
    // both pass; an unconstrained start keeps the checked read.
    if !start_at_or_before_end(emitter, start, end) {
        return None;
    }
    Some(RangeIndexFact {
        binder: binding,
        end,
    })
}

/// Whether `start` proves non-negative: the interval prover's lower bound, or
/// an outer fact binder plus a non-negative literal (`i + 1 ‥ C`).
fn start_non_negative(emitter: &ExprEmitter<'_, '_>, start: &HirExpression) -> bool {
    super::exact_int::with_prove_env(emitter.codegen, |env| {
        super::exact_int_range::prove_with(Some(env), start, emitter.types)
            .is_some_and(|proof| proof.interval.lo >= 0)
    }) || outer_binder_plus_non_negative(emitter, start)
}

/// Whether the walk cannot start past its normalized end: `start <= end` keeps
/// the walked values inside the end's bound even when the emitter picks the
/// descending direction.
fn start_at_or_before_end(
    emitter: &ExprEmitter<'_, '_>,
    start: &HirExpression,
    end: RangeEnd,
) -> bool {
    let end_lo = match end {
        RangeEnd::Literal(value) => value,
        // A size parameter is non-negative, so only a zero start is proven
        // below every possible extent.
        RangeEnd::Size(_) => 0,
    };
    let proven = super::exact_int::with_prove_env(emitter.codegen, |env| {
        super::exact_int_range::prove_with(Some(env), start, emitter.types)
            .is_some_and(|proof| proof.interval.hi <= i128::from(end_lo))
    });
    proven || outer_binder_reaches_end(emitter, start, end)
}

/// `i + 1 ‥ C` with the outer fact `i < C`: the start's greatest value is `C`,
/// the end itself, so the walk is empty rather than descending past it.
fn outer_binder_reaches_end(
    emitter: &ExprEmitter<'_, '_>,
    start: &HirExpression,
    end: RangeEnd,
) -> bool {
    let HirExpressionKind::Binary(radix_hir::HirBinOp::Add, left, right) = &start.kind else {
        return false;
    };
    let (binder, literal) = match (&left.kind, &right.kind) {
        (HirExpressionKind::Path(def), HirExpressionKind::Literal(HirLiteral::Int(value)))
        | (HirExpressionKind::Literal(HirLiteral::Int(value)), HirExpressionKind::Path(def)) => {
            (*def, *value)
        }
        _ => return false,
    };
    literal <= 1
        && emitter
            .codegen
            .range_index_fact(binder)
            .is_some_and(|fact| fact.end == end)
}

fn outer_binder_plus_non_negative(emitter: &ExprEmitter<'_, '_>, start: &HirExpression) -> bool {
    let HirExpressionKind::Binary(radix_hir::HirBinOp::Add, left, right) = &start.kind else {
        return false;
    };
    let non_negative = |expr: &HirExpression| {
        matches!(
            expr.kind,
            HirExpressionKind::Literal(HirLiteral::Int(value)) if value > 0
        )
    };
    let fact_binder = |expr: &HirExpression| matches!(&expr.kind, HirExpressionKind::Path(def) if emitter.codegen.range_index_fact(*def).is_some());
    (fact_binder(left) && non_negative(right)) || (non_negative(left) && fact_binder(right))
}

/// The exclusive upper bound of a range's walked indices: the exclusive end
/// itself, or an inclusive literal end plus one. An inclusive size end would
/// need a run-time `+ 1` on the axis, so it proves nothing here.
fn range_end(
    emitter: &ExprEmitter<'_, '_>,
    end: &HirExpression,
    kind: HirRangeKind,
) -> Option<RangeEnd> {
    match (&end.kind, kind) {
        (HirExpressionKind::Literal(HirLiteral::Int(value)), HirRangeKind::Exclusive) => {
            i64::try_from(*value).ok().map(RangeEnd::Literal)
        }
        (HirExpressionKind::Literal(HirLiteral::Int(value)), HirRangeKind::Inclusive) => {
            i64::try_from(*value)
                .ok()
                .and_then(|value| value.checked_add(1))
                .map(RangeEnd::Literal)
        }
        (HirExpressionKind::Path(def), HirRangeKind::Exclusive)
            if size_parameter(emitter, *def) =>
        {
            Some(RangeEnd::Size(*def))
        }
        _ => None,
    }
}

fn size_parameter(emitter: &ExprEmitter<'_, '_>, def: DefId) -> bool {
    emitter
        .codegen
        .function_for_type_param(def)
        .is_some_and(|function| {
            function
                .type_params
                .iter()
                .any(|param| param.def_id == def && param.kind == GenericParamKind::Size)
        })
}

/// Whether one axis index is proven inside `[0, dim)`: the interval prover for
/// a literal extent, or a range fact whose end term is that size parameter.
pub(super) fn axis_proven(
    codegen: &crate::module::RustCodegen<'_>,
    types: &TypeTable,
    index: &HirExpression,
    dim: RegionDim,
) -> bool {
    if let Some(extent) = dim.literal() {
        return super::exact_int::with_prove_env(codegen, |env| {
            super::exact_int_range::prove_with(Some(env), index, types).is_some_and(|proof| {
                proof.interval.lo >= 0 && proof.interval.hi <= i128::from(extent - 1)
            })
        });
    }
    let RegionDim::Size(size_def) = dim else {
        return false;
    };
    let HirExpressionKind::Path(def) = &index.kind else {
        return false;
    };
    codegen
        .range_index_fact(*def)
        .is_some_and(|fact| fact.end == RangeEnd::Size(size_def))
}

/// One pre-scanned read: the region root, the invariant prefix, and the
/// generated base binding.
struct BaseRead {
    root: DefId,
    key: Vec<HirId>,
    prefix: Vec<HirExpression>,
    dims: Vec<RegionDim>,
    name: String,
}

/// Emit the row-major base bindings for the reads directly in `block`, then
/// install them for the duration of the body. Nested range bodies are skipped:
/// their own pre-scan runs when they are emitted.
pub(super) fn push_view_read_bases(
    emitter: &mut ExprEmitter<'_, '_>,
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
) -> Result<bool, CodegenError> {
    let mut scanner = BaseScanner {
        codegen: emitter.codegen,
        types: emitter.types,
        reads: Vec::new(),
        seen: FxHashSet::default(),
    };
    view.visit_with(&mut scanner);
    if scanner.reads.is_empty() {
        return Ok(false);
    }
    // The loop's body starts here: the preceding text is the iterator
    // expression, so the bindings need their own scope before the user body.
    emitter.writer.write("{ ");
    let mut bases = FxHashMap::default();
    for read in scanner.reads {
        emitter.writer.write("let ");
        emitter.writer.write(&read.name);
        emitter.writer.write(": usize = ");
        write_base_offset(emitter, &read.prefix, &read.dims)?;
        emitter.writer.write("; ");
        bases.insert((read.root, read.key), read.name);
    }
    emitter.codegen.push_read_base_scope(bases);
    Ok(true)
}

pub(super) fn pop_body_read_bases(emitter: &mut ExprEmitter<'_, '_>) {
    emitter.codegen.pop_read_base_scope();
    emitter.writer.write(" }");
}

/// The base binding for `root` and the read's invariant prefix, when this body
/// pre-scanned it.
pub(super) fn read_base_name(
    emitter: &ExprEmitter<'_, '_>,
    root: DefId,
    indices: &[&HirExpression],
) -> Option<String> {
    let (_, prefix) = indices.split_last()?;
    let key: Vec<HirId> = prefix.iter().map(|index| index.id).collect();
    emitter.codegen.read_base_name(root, &key)
}

/// `((i0 as usize) * d1 * d2) + ((i1 as usize) * d2)`, the row-major offset of
/// the zero-filled suffix; `0usize` for an empty prefix.
fn write_base_offset(
    emitter: &mut ExprEmitter<'_, '_>,
    prefix: &[HirExpression],
    dims: &[RegionDim],
) -> Result<(), CodegenError> {
    if prefix.is_empty() {
        emitter.writer.write("0usize");
        return Ok(());
    }
    for (axis, index) in prefix.iter().enumerate() {
        if axis > 0 {
            emitter.writer.write(" + ");
        }
        emitter.writer.write("((");
        emitter.expr(index)?;
        emitter.writer.write(") as usize)");
        for dim in dims.iter().skip(axis + 1) {
            emitter.writer.write(" * ");
            emitter
                .writer
                .write(&super::read_region::render_dim_usize(emitter.codegen, *dim));
        }
    }
    Ok(())
}

struct BaseScanner<'a, 'cg> {
    codegen: &'a crate::module::RustCodegen<'cg>,
    types: &'a TypeTable,
    reads: Vec<BaseRead>,
    seen: FxHashSet<(DefId, Vec<HirId>)>,
}

impl BaseScanner<'_, '_> {
    fn record(&mut self, object: &HirExpression, index: &HirExpression) {
        let HirExpressionKind::Path(def) = &object.kind else {
            return;
        };
        if self.codegen.alias_bind_has_projected_source(*def) {
            return;
        }
        let root = self.codegen.alias_bind_root(*def);
        let Some((_, dims, access)) = self.codegen.read_region_binding(root) else {
            return;
        };
        if access != RegionAccess::Dense {
            return;
        }
        let Some(indices) = super::read_region::flat_indices(index, dims.len(), self.types) else {
            return;
        };
        if !indices
            .iter()
            .zip(&dims)
            .all(|(index, dim)| axis_proven(self.codegen, self.types, index, *dim))
        {
            return;
        }
        let Some((_, prefix)) = indices.split_last() else {
            return;
        };
        let key: Vec<HirId> = prefix.iter().map(|index| index.id).collect();
        if !self.seen.insert((root, key.clone())) {
            return;
        }
        self.reads.push(BaseRead {
            root,
            key,
            prefix: prefix.iter().map(|index| (*index).clone()).collect(),
            dims,
            name: self.codegen.temp_name('b', index.id.0),
        });
    }
}

impl HirVisitor for BaseScanner<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // The innermost body is the one being pre-scanned. A nested range
            // walk gets its own scan; do not hoist its prefix into this body.
            HirExpressionKind::For { iter, .. } => {
                self.visit_expr(iter);
            }
            HirExpressionKind::Index(object, index) => {
                self.record(object, index);
                self.visit_expr(index);
            }
            _ => visit::walk_expr(self, expr),
        }
    }
}
