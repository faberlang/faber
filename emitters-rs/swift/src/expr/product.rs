//! Scoped product-entry capture planner for range-head-sugar loops.
//!
//! Ordinary and lockstep loops share one capture plan modeled on MIR's
//! comma-product rules (`crates/radix-mir-lower/src/lower/control/range_loop.rs`):
//! eligible root and continuation entries are evaluated once in authored order
//! before the first outer admission check, and every explicit range step is
//! validated immediately after capture with exit code 70.
//!
//! Entries are stored in a scoped stack of frames on [`SwiftCodegen`], keyed by
//! source-expression [`HirId`]. Frames are pushed around recursive emission of
//! the product and popped on both success and error so captured entries never
//! leak to sibling loops.

use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirRangeKind,
    HirStatementKind,
    visit::{HirVisitor, walk_expr},
};
use radix_lexer::Symbol;
use radix_types::{Type, TypeId};

use super::call::failable_generator_call;
use super::collection::{matrix_type_parts, tensor_element_type};
use super::control::{
    inf_range, intervallum_element_swift, is_intervallum_type, map_loop_stores_into_same_map,
};
use super::lockstep::{self, Held, Source, Wide};
use crate::SwiftCodegen;

/// A captured written range whose bounds and optional step were already
/// evaluated and validated in authored order.
#[derive(Debug, Clone)]
pub(crate) struct HeldRange {
    pub(super) from: String,
    pub(super) to: String,
    pub(super) step: Option<String>,
    pub(super) is_exact_step: bool,
    pub(super) kind: HirRangeKind,
    pub(super) descending: bool,
    pub(super) target_swift: Option<String>,
    pub(super) wide: Wide,
    pub(super) binder_swift: Option<String>,
}

impl HeldRange {
    /// View this captured range through lockstep's held descriptor without
    /// re-evaluating operands or repeating the step check.
    pub(super) fn to_lockstep_held(&self) -> Held {
        let held_ty = self.wide.held();
        let from_ty = self.target_swift.as_deref().unwrap_or(held_ty);
        let from = if from_ty == held_ty {
            self.from.clone()
        } else {
            format!("{held_ty}({})", self.from)
        };
        let to = if from_ty == held_ty {
            self.to.clone()
        } else {
            format!("{held_ty}({})", self.to)
        };
        let (step, oversized_step) = match &self.step {
            Some(by) if self.is_exact_step => (
                format!("(UInt(exactly: {by}) ?? UInt.max)"),
                Some(format!("UInt(exactly: {by}) == nil")),
            ),
            Some(by) => (format!("UInt({by})"), None),
            None => ("1".to_owned(), None),
        };
        Held {
            from,
            to,
            step,
            oversized_step,
            endpoint: lockstep::Endpoint::Written(self.kind == HirRangeKind::Inclusive),
            wide: self.wide,
            binder_swift: self.binder_swift.clone(),
            descending: self.descending,
            implied_expr: None,
        }
    }
}

/// One hoisted source entry stored in a product capture frame.
#[derive(Debug, Clone)]
pub(crate) enum HeldEntry {
    Collection {
        temp: String,
    },
    Range(HeldRange),
    StoredRange {
        temp: String,
        wide: Wide,
        binder_swift: Option<String>,
    },
}

/// One lexical frame of hoisted source entries keyed by source `HirId`.
#[derive(Debug, Clone, Default)]
pub(crate) struct ProductFrame {
    entries: FxHashMap<HirId, HeldEntry>,
}

impl ProductFrame {
    pub(crate) fn get(&self, source_id: HirId) -> Option<&HeldEntry> {
        self.entries.get(&source_id)
    }
}

enum PlannedKind<'a> {
    Collection,
    WrittenRange {
        start: &'a HirExpression,
        end: &'a HirExpression,
        step: Option<&'a HirExpression>,
        kind: HirRangeKind,
        descending: bool,
        target_swift: Option<String>,
        wide: Wide,
        binder_swift: Option<String>,
    },
    StoredRange {
        wide: Wide,
        binder_swift: Option<String>,
    },
}

struct PlannedEntry<'a> {
    source: &'a HirExpression,
    kind: PlannedKind<'a>,
}

/// An ordered list of root and committed continuation entries to capture
/// before entering the product's outermost loop.
pub(super) struct ProductPlan<'a> {
    entries: Vec<PlannedEntry<'a>>,
}

/// Plan a product-entry capture frame for an ordinary `For` expression from
/// its original HIR before `materialize_for_guards` rewrites the body.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_for_product<'a>(
    codegen: &SwiftCodegen<'_>,
    expr: &'a HirExpression,
    mode: HirForMode,
    coordinates: &[(DefId, Symbol)],
    has_filum: bool,
    binding: DefId,
    binding_ty: Option<TypeId>,
    iter: &'a HirExpression,
    body: &'a HirBlock,
) -> Option<ProductPlan<'a>> {
    if has_filum || codegen.product_entry(iter.id).is_some() {
        return None;
    }
    let previous: Vec<DefId> = std::iter::once(binding)
        .chain(coordinates.iter().map(|(id, _)| *id))
        .collect();
    match mode {
        HirForMode::Range => {
            let HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                descending,
                ..
            } = &iter.kind
            else {
                return None;
            };
            if radix_hir::unbounded_range_direction(end).is_some()
                || inf_range(codegen, start, end, step.as_deref(), binding_ty)
            {
                return None;
            }
            let (target_swift, wide, binder_swift) = classify_range_type(codegen, iter)?;
            let inner = collect_comma_range_captures(codegen, expr, body, previous);
            // Coordinate-free range-only ordinary nests remain per-iteration so
            // an empty outer range still skips inner evaluation and validation.
            if inner.is_empty()
                || (coordinates.is_empty()
                    && inner
                        .iter()
                        .all(|entry| matches!(entry.kind, PlannedKind::WrittenRange { .. })))
            {
                return None;
            }
            let mut entries = Vec::with_capacity(1 + inner.len());
            entries.push(PlannedEntry {
                source: iter,
                kind: PlannedKind::WrittenRange {
                    start,
                    end,
                    step: step.as_deref(),
                    kind: *kind,
                    descending: *descending,
                    target_swift,
                    wide,
                    binder_swift,
                },
            });
            entries.extend(inner);
            Some(ProductPlan { entries })
        }
        HirForMode::From | HirForMode::Ref => {
            if is_space_type(codegen, iter.ty)
                || (mode == HirForMode::From && failable_generator_call(codegen, iter).is_some())
                || (mode == HirForMode::From && matrix_type_parts(codegen, iter.ty).is_some())
                || (mode == HirForMode::From && is_enum_type_path(codegen, iter))
                || iter.ty.is_some_and(|ty| is_intervallum_type(codegen, ty))
                || (mode == HirForMode::Ref && tensor_element_type(codegen, iter.ty).is_some())
                || map_loop_stores_into_same_map(codegen, iter, body)
            {
                return None;
            }
            let inner = collect_comma_range_captures(codegen, expr, body, previous);
            if inner.is_empty() {
                return None;
            }
            let mut entries = Vec::with_capacity(1 + inner.len());
            entries.push(PlannedEntry {
                source: iter,
                kind: PlannedKind::Collection,
            });
            entries.extend(inner);
            Some(ProductPlan { entries })
        }
    }
}

/// Plan a product-entry capture frame for a `ForLockstep` expression from its
/// original HIR before `materialize_for_guards` rewrites the body.
pub(super) fn plan_lockstep_product<'a>(
    codegen: &SwiftCodegen<'_>,
    expr: &'a HirExpression,
    sources: &'a [HirExpression],
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    body: &'a HirBlock,
) -> Option<ProductPlan<'a>> {
    if sources.len() < 2 || sources.len() != bindings.len() || coordinates.len() > 1 {
        return None;
    }
    // A lockstep whose sources are already held (fully or as a partial prefix)
    // is a covered continuation and must consume its existing entries instead
    // of opening another capture frame.
    if sources
        .iter()
        .any(|source| codegen.product_entry(source.id).is_some())
    {
        return None;
    }
    // Defer un-emittable heads (tensors, unbounded/inf ranges) to the existing
    // preflight path so nothing is emitted and no trap helpers are marked.
    let classified = lockstep::classify_sources(codegen, sources, expr.id.0).ok()?;
    let previous: Vec<DefId> = bindings
        .iter()
        .chain(coordinates)
        .map(|(id, _)| *id)
        .collect();
    let inner = collect_comma_range_captures(codegen, expr, body, previous);
    if inner.is_empty() {
        return None;
    }
    let mut entries = Vec::with_capacity(sources.len() + inner.len());
    for (source, class) in sources.iter().zip(classified) {
        let kind = match class {
            Source::Written {
                start,
                end,
                step,
                kind,
                descending,
                wide,
                binder_swift,
            } => {
                if radix_hir::unbounded_range_direction(end).is_some() {
                    return None;
                }
                let target_swift = source
                    .ty
                    .and_then(|ty| intervallum_element_swift(codegen, ty));
                PlannedKind::WrittenRange {
                    start,
                    end,
                    step,
                    kind,
                    descending,
                    target_swift,
                    wide,
                    binder_swift,
                }
            }
            Source::Stored {
                wide, binder_swift, ..
            } => PlannedKind::StoredRange { wide, binder_swift },
            Source::List { .. } => PlannedKind::Collection,
        };
        entries.push(PlannedEntry { source, kind });
    }
    entries.extend(inner);
    Some(ProductPlan { entries })
}

/// Emit captured entries in authored order inside a lexical `do { ... }` scope,
/// push the frame onto `codegen` for the duration of `emit_loop`, and pop it
/// unconditionally on both success and error.
pub(super) fn with_product_frame(
    codegen: &SwiftCodegen<'_>,
    seed: u32,
    plan: &ProductPlan<'_>,
    writer: &mut CodeWriter,
    emit_loop: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    writer.writeln("do {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = (|| {
            let frame = emit_captures(codegen, seed, plan, writer)?;
            codegen.push_product_frame(frame);
            let emitted = emit_loop(writer);
            codegen.pop_product_frame();
            emitted
        })();
    });
    result?;
    writer.writeln("}");
    Ok(())
}

fn emit_captures(
    codegen: &SwiftCodegen<'_>,
    seed: u32,
    plan: &ProductPlan<'_>,
    writer: &mut CodeWriter,
) -> Result<ProductFrame, CodegenError> {
    let mut entries = FxHashMap::default();
    for (index, entry) in plan.entries.iter().enumerate() {
        let held = match &entry.kind {
            PlannedKind::Collection => {
                let temp = format!("_fabprod{seed}_c{index}");
                lockstep::emit_list_capture(codegen, entry.source, &temp, writer)?;
                HeldEntry::Collection { temp }
            }
            PlannedKind::WrittenRange {
                start,
                end,
                step,
                kind,
                descending,
                target_swift,
                wide,
                binder_swift,
            } => {
                let from_name = format!("_fabprod{seed}_from{index}");
                let to_name = format!("_fabprod{seed}_to{index}");
                let by_name = format!("_fabprod{seed}_by{index}");
                let target = target_swift.as_deref().or(Some(wide.held()));
                let (step_temp, is_exact_step) = lockstep::emit_written_range_capture(
                    codegen, start, end, *step, target, &from_name, &to_name, &by_name, writer,
                )?;
                HeldEntry::Range(HeldRange {
                    from: from_name,
                    to: to_name,
                    step: step_temp,
                    is_exact_step,
                    kind: *kind,
                    descending: *descending,
                    target_swift: target_swift.clone(),
                    wide: *wide,
                    binder_swift: binder_swift.clone(),
                })
            }
            PlannedKind::StoredRange { wide, binder_swift } => {
                let temp = format!("_fabprod{seed}_r{index}");
                lockstep::emit_stored_range_capture(codegen, entry.source, &temp, writer)?;
                HeldEntry::StoredRange {
                    temp,
                    wide: *wide,
                    binder_swift: binder_swift.clone(),
                }
            }
        };
        entries.insert(entry.source.id, held);
    }
    Ok(ProductFrame { entries })
}

/// Mirror `crates/radix-mir-lower/src/lower/control/range_loop.rs:collect_comma_range_captures`.
fn collect_comma_range_captures<'a>(
    codegen: &SwiftCodegen<'_>,
    expr: &'a HirExpression,
    body: &'a HirBlock,
    mut previous: Vec<DefId>,
) -> Vec<PlannedEntry<'a>> {
    let mut captures = Vec::new();
    let mut pending = Vec::new();
    let mut block = body;
    loop {
        let Some((statement, prelude)) = block.statements.split_last() else {
            break;
        };
        if block.end.is_some() || block.breakable.is_some() || block.expr.is_some() {
            break;
        }
        // Coordinate aliases and binder conversions remain in the per-iteration
        // prelude. Track their definitions without moving their effects.
        for statement in prelude {
            let HirStatementKind::Local(local) = &statement.kind else {
                return captures;
            };
            let source = local.init.as_ref().map(|init| match &init.kind {
                HirExpressionKind::Conversion { source, .. } => source.as_ref(),
                _ => init,
            });
            if local.mutable
                || local.is_await
                || local.await_store.is_some()
                || !matches!(
                    source.map(|init| &init.kind),
                    Some(HirExpressionKind::Path(def)) if previous.contains(def)
                )
            {
                return captures;
            }
            previous.push(local.def_id);
        }
        let HirStatementKind::Expr(inner) = &statement.kind else {
            break;
        };
        if inner.span != expr.span {
            break;
        }
        if let HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            body: inner_body,
            guard,
            filter,
            thread: None,
            ..
        } = &inner.kind
        {
            if sources.len() < 2 || sources.len() != bindings.len() {
                break;
            }
            // Capture independent sources in authored order, stopping before a
            // dependent or unsupported source rather than moving past it.
            let mut prefix = 0;
            for source in sources {
                if expr_has_mut_call(source)
                    || previous.iter().any(|id| expr_reads_def(source, *id))
                {
                    break;
                }
                let entry_kind = match &source.kind {
                    HirExpressionKind::Range {
                        start,
                        end,
                        step,
                        kind,
                        descending,
                        ..
                    } => {
                        if radix_hir::unbounded_range_direction(end).is_some()
                            || [Some(&**start), Some(&**end), step.as_deref()]
                                .into_iter()
                                .flatten()
                                .any(|part| super::inf::is_inf_expr(codegen, part))
                        {
                            break;
                        }
                        let Some((target_swift, wide, binder_swift)) =
                            classify_range_type(codegen, source)
                        else {
                            break;
                        };
                        PlannedKind::WrittenRange {
                            start,
                            end,
                            step: step.as_deref(),
                            kind: *kind,
                            descending: *descending,
                            target_swift,
                            wide,
                            binder_swift,
                        }
                    }
                    _ => {
                        if !is_capturable_collection(codegen, source)
                            || lockstep::is_tensor_source(codegen, source)
                        {
                            break;
                        }
                        PlannedKind::Collection
                    }
                };
                let is_range = matches!(entry_kind, PlannedKind::WrittenRange { .. });
                pending.push(PlannedEntry {
                    source,
                    kind: entry_kind,
                });
                if is_range {
                    captures.append(&mut pending);
                }
                prefix += 1;
            }
            if prefix != sources.len() {
                break;
            }
            previous.extend(bindings.iter().chain(coordinates).map(|(id, _)| *id));
            if guard.is_some() || filter.is_some() {
                break;
            }
            block = inner_body;
            continue;
        }
        if let HirExpressionKind::For {
            mode: mode @ (HirForMode::From | HirForMode::Ref),
            coordinates,
            filum: None,
            binding,
            iter,
            body: inner_body,
            guard,
            filter,
            ..
        } = &inner.kind
        {
            if expr_has_mut_call(iter)
                || previous.iter().any(|id| expr_reads_def(iter, *id))
                || !is_capturable_collection(codegen, iter)
                || (*mode == HirForMode::Ref && tensor_element_type(codegen, iter.ty).is_some())
            {
                break;
            }
            pending.push(PlannedEntry {
                source: iter,
                kind: PlannedKind::Collection,
            });
            previous.push(*binding);
            previous.extend(coordinates.iter().map(|(id, _)| *id));
            if guard.is_some() || filter.is_some() {
                break;
            }
            block = inner_body;
            continue;
        }
        let HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates,
            filum: None,
            binding,
            iter,
            body: inner_body,
            guard,
            filter,
            ..
        } = &inner.kind
        else {
            break;
        };
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &iter.kind
        else {
            break;
        };
        if expr_has_mut_call(iter)
            || previous.iter().any(|id| expr_reads_def(iter, *id))
            || radix_hir::unbounded_range_direction(end).is_some()
            || [Some(&**start), Some(&**end), step.as_deref()]
                .into_iter()
                .flatten()
                .any(|part| super::inf::is_inf_expr(codegen, part))
        {
            break;
        }
        let Some((target_swift, wide, binder_swift)) = classify_range_type(codegen, iter) else {
            break;
        };
        captures.append(&mut pending);
        captures.push(PlannedEntry {
            source: iter,
            kind: PlannedKind::WrittenRange {
                start,
                end,
                step: step.as_deref(),
                kind: *kind,
                descending: *descending,
                target_swift,
                wide,
                binder_swift,
            },
        });
        previous.push(*binding);
        previous.extend(coordinates.iter().map(|(id, _)| *id));
        if guard.is_some() || filter.is_some() {
            break;
        }
        block = inner_body;
    }
    captures
}

fn classify_range_type(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
) -> Option<(Option<String>, Wide, Option<String>)> {
    let target_swift = source
        .ty
        .and_then(|ty| intervallum_element_swift(codegen, ty));
    let (wide, binder_swift) = lockstep::wide_of(codegen, source.ty).ok()?;
    Some((target_swift, wide, binder_swift))
}

fn is_capturable_collection(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    let Some(mut ty) = source.ty else {
        return false;
    };
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    if let Type::Ref(_, inner) = codegen.types.get(ty) {
        ty = *inner;
        while let Type::Alias(_, inner) = codegen.types.get(ty) {
            ty = *inner;
        }
    }
    matches!(
        codegen.types.get(ty),
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Tensor(..)
    )
}

fn is_space_type(codegen: &SwiftCodegen<'_>, ty: Option<TypeId>) -> bool {
    let Some(mut ty) = ty else {
        return false;
    };
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    matches!(codegen.types.get(ty), Type::Space(_))
}

fn is_enum_type_path(codegen: &SwiftCodegen<'_>, iter: &HirExpression) -> bool {
    let Some(mut ty) = iter.ty else {
        return false;
    };
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    matches!(
        codegen.types.get(ty),
        Type::Enum(def)
            if matches!(iter.kind, HirExpressionKind::Path(path_def) if path_def == *def)
                && codegen.enum_item(*def).is_some_and(|item| {
                    item.type_params.is_empty()
                        && item.commune_fields.is_empty()
                        && item.variants.iter().all(|variant| variant.fields.is_empty())
                })
    )
}

/// Whether `expr` references `target` in any expression path.
fn expr_reads_def(expr: &HirExpression, target: DefId) -> bool {
    struct Finder {
        target: DefId,
        found: bool,
    }
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Path(def_id) if def_id == self.target) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        target,
        found: false,
    };
    walk_expr(&mut finder, expr);
    finder.found
}

/// Calls with mutable arguments can change values used by later entries, so
/// capturing them outside the enclosing walk changes their observable effects.
fn expr_has_mut_call(expr: &HirExpression) -> bool {
    struct Finder(bool);
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            let args = match &expr.kind {
                HirExpressionKind::Call(_, _, args, _)
                | HirExpressionKind::MethodCall(_, _, _, args, _) => Some(args),
                _ => None,
            };
            if args.is_some_and(|args| {
                args.iter()
                    .any(|arg| arg.marker == Some(radix_hir::HirArgMarker::Mut))
            }) {
                self.0 = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder(false);
    finder.visit_expr(expr);
    finder.0
}

#[cfg(test)]
#[path = "product_test.rs"]
mod product_test;
