//! Canonical HIR fingerprints used by checked Faber source re-emission.
//!
//! Takes one analyzed module with its own interner and type/index arenas and
//! returns ordered text segments. HIR is cloned for local shape normalization;
//! the input and its side tables are not mutated. Item kinds and annotations,
//! entry annotations, entry body, argument binding, and async posture participate.
//! Presentation-only annotation brace spelling is normalized to the canonical
//! bare form for empty markers and `@ faber deprecated` directives.
//!
//! Debug renderings avoid a second field-by-field HIR walker, but make Debug
//! spelling part of this internal comparison protocol. Spans and source anchors
//! are erased; symbols resolve to text, type/index handles expand by content,
//! and selected identity families are renumbered across the whole fingerprint.
//! IDs in the normalized clone still address the original analysis's arenas.
//! Only explicit shape and spelling normalizations are applied. Equality is the
//! result of this comparison policy, not a general proof of runtime equivalence
//! or equality of every analysis side table.
//!
//! Unknown arena entries, unresolved symbols, and recursive arena expansion use
//! sentinel text rather than diagnostics; this is not an analyzed-state validator.
//! `compile::revalidate_emitted_output` owns re-analysis and turns a difference
//! into a refusal to return output, alongside authored-form and syntax checks.
//! This module performs no I/O and emits no diagnostics itself. Its text is an
//! ephemeral comparison format, not a stable digest or serialized HIR artifact.

use crate::driver::AnalyzedModule;
use handroll::FxHashMap;
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_block_mut, walk_expr, walk_expr_mut, walk_stmt_mut,
};
use radix_hir::{
    HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirItemKind, HirLiteral,
    HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::{
    AppliedArg, GenericPolicyArg, IndexExpr, Primitive, RuntimeExtentId, SpaceAxisValue,
    SpacePredicateExpr, SpacePredicateProjectionStep, SpaceRef, Type, TypeId, TypeTable,
};
use std::fmt::Write as _;

/// Identity namespaces whose raw numbers differ between analyses.
/// Each family gets an independent first-occurrence counter, shared by all segments.
const RENUMBERED_IDS: &[&str] = &["DefId", "HirId", "InferVar", "IndexVar"];

/// Presentation anchors carried inside HIR for trivia placement. They record
/// where authored text sat, not what the program does, so they are erased.
const ERASED_IDS: &[&str] = &["HirSourceAnchorId"];

/// Text patterns treated as equivalent by the fingerprint after ID rewriting.
///
/// These substitutions are applied to the complete rendered text, not parsed
/// Debug tokens. Keep the list explicit: each entry broadens accepted equality.
const ALIAS_NORMALIZATIONS: &[(&str, &str)] = &[
    // Canonical re-emission spells the output operation as `nota` rather than `scribe`.
    ("Output(Write, ", "Output(Print, "),
    // After anchor IDs and spans are erased, structural block-end markers
    // carry only presentation information and need not agree with `None`.
    ("Some(HirBlockEnd { id: _, span: _ })", "None"),
];

/// One ordered comparison segment; its label is only for locating a mismatch.
#[derive(Debug, Clone)]
pub(crate) struct MeaningSegment {
    /// Human label such as `item 3 (Color)` or `entry`; not compared for equality.
    /// An unrecognized item name is shown as `?`.
    pub label: String,
    /// Comparison text with spans erased and recognized identities normalized.
    /// Not source code, an artifact format, or a persistent hash.
    pub text: String,
}

/// First differing ordered segment, with bounded UTF-8 excerpts for diagnostics.
#[derive(Debug, Clone)]
pub(crate) struct MeaningDifference {
    /// Segment label where the difference starts.
    pub segment: String,
    /// Excerpt of the input's canonical form, or `<missing>` for an extra output segment.
    pub expected: String,
    /// Excerpt of the output's canonical form, or `<missing>` for a dropped segment.
    pub actual: String,
}

/// Build comparison segments from coherent analyzed HIR and its owning arenas.
///
/// Returns items in HIR order, then entry annotations and entry state. Even a
/// module with no items or entry produces the last two segments. A single
/// canonicalizer preserves identity relationships across segment boundaries;
/// callers must not reorder or independently canonicalize pieces for comparison.
/// Analysis and recovery-error rejection must have happened before this call.
/// Empty entry state remains explicit in the last segment, so losing an entry
/// is distinguishable from having no entry on either side.
///
/// # Panics
///
/// The float-normalization visitor indexes expression types directly and can
/// panic if they do not belong to `analysis.types`. Alias chains inspected there
/// must terminate. Later textual arena expansion has its own unknown/recursive
/// sentinels; they do not make malformed analyzed input safe.
pub(crate) fn meaning_fingerprint(analysis: &AnalyzedModule) -> Vec<MeaningSegment> {
    let mut hir = analysis.hir.clone();
    HandledBodyFlattener.visit_program_mut(&mut hir);
    ClosureBodyCanonicalizer {
        types: &analysis.types,
    }
    .visit_program_mut(&mut hir);
    PassStatementCanonicalizer.visit_program_mut(&mut hir);
    ConversionAssignCanonicalizer {
        types: &analysis.types,
    }
    .visit_program_mut(&mut hir);
    IncDecCanonicalizer {
        types: &analysis.types,
    }
    .visit_program_mut(&mut hir);
    let mut string_concat = StringConcatTemplateCanonicalizer {
        types: &analysis.types,
        interner: &analysis.interner,
        base_symbol_index: analysis.interner.strings().len(),
        extra_strings: Vec::new(),
    };
    string_concat.visit_program_mut(&mut hir);
    let extra_strings = string_concat.extra_strings;
    FieldWalkAuthoredBodyCanonicalizer.visit_program_mut(&mut hir);
    MapAuthoredBodyOnly.visit_program_mut(&mut hir);
    BinaryFloatLiteralSpelling {
        types: &analysis.types,
    }
    .visit_program_mut(&mut hir);
    normalize_annotation_braces(&mut hir, &analysis.interner);
    normalize_nonselective_import_bindings(&mut hir);
    normalize_selective_import_bindings(&mut hir, &analysis.resolver);
    // The keyword head is represented as a `kernel`/`nucleum` annotation before stacked
    // annotations during re-analysis. Its source position is syntax, not declaration meaning;
    // normalize that marker to the trailing position while preserving all other annotation order.
    for item in &mut hir.items {
        let mut kernel_markers = Vec::new();
        item.annotations.retain(|annotation| {
            let family = analysis.interner.resolve(annotation.family);
            if matches!(family, "kernel" | "nucleum") {
                kernel_markers.push(annotation.clone());
                false
            } else {
                true
            }
        });
        item.annotations.extend(kernel_markers);
    }
    // Keep renumbering state across all items and the entry so a reference to
    // an earlier definition cannot be compared as a new independent identity.
    // Skip compiler-injected builtin item shells (`def_id.is_builtin()`): their
    // presence is gated by surface-spelling heuristics (`register_frame_types_if_needed`)
    // that can fire on one locale's library method name (e.g. `en` `Socket.send`
    // matching `meus` = `"send"`) and not on the target locale's projected name
    // (`la` `Nexus.mitte`), and `FaberCodegen` never emits them.
    let mut canon = Canonicalizer::new(analysis, &extra_strings);
    let mut segments = Vec::with_capacity(hir.items.len() + 2);
    for (index, item) in hir
        .items
        .iter()
        .filter(|item| !item.def_id.is_builtin())
        .enumerate()
    {
        let mut text = canon.canonicalize(&format!("{:?}", item.kind))
            + &canon.canonicalize(&format!("{:?}", item.annotations));
        if matches!(item.kind, HirItemKind::Space(_)) {
            text = sort_space_lookup_entries(&text);
        }
        segments.push(MeaningSegment {
            label: format!("item {index} ({})", item_name(&text)),
            text,
        });
    }
    segments.push(MeaningSegment {
        label: "entry annotations".to_owned(),
        text: canon.canonicalize(&format!("{:?}", hir.entry_annotations)),
    });
    let entry = format!(
        "{:?} args={:?} async={}",
        hir.entry, hir.entry_args_name, hir.entry_is_async
    );
    segments.push(MeaningSegment {
        label: "entry".to_owned(),
        text: canon.canonicalize(&entry),
    });
    segments
}

/// Sort a space declaration's lookup-map entries by their resolved name.
///
/// `axis_lookup` and `method_lookup` are hash maps whose Debug iteration
/// order follows bucket placement for analysis-local symbol handles, so the
/// same entries can print in opposite orders in the input and reanalysis
/// fingerprints. After ID canonicalization each entry reads
/// `Symbol("name"): DefId#n` with no nested braces or commas, so sorting the
/// entry texts orders them by name while keeping each definition number
/// attached to its own entry. Only space items reach this helper.
fn sort_space_lookup_entries(text: &str) -> String {
    let mut sorted = text.to_owned();
    for field in ["axis_lookup: {", "method_lookup: {"] {
        let Some(start) = sorted.find(field) else {
            continue;
        };
        let inner_start = start + field.len();
        let rest = &sorted[inner_start..];
        let mut depth = 1usize;
        let mut in_string = false;
        let mut escaped = false;
        let mut close = None;
        for (offset, ch) in rest.char_indices() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(offset);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else {
            continue;
        };
        let inner = &rest[..close];
        if inner.trim().is_empty() {
            continue;
        }
        let mut entries: Vec<&str> = inner.split(", ").collect();
        entries.sort_unstable();
        sorted = format!(
            "{}{}{}",
            &sorted[..inner_start],
            entries.join(", "),
            &sorted[inner_start + close..]
        );
    }
    sorted
}

/// Render a semantic space reference in a Debug-like shape with raw handles
/// preserved for the caller's canonicalizer, but with source positions erased.
///
/// [`SpaceRef::Refine`] carries a byte-range span distinguishing distinct
/// inline refinements in the source; those offsets shift under re-emission,
/// so the span itself does not participate in equality. Instead, the
/// normalized predicate recorded in `types` for that span is rendered
/// structurally (falling back to `<missing>` when absent) so a changed or
/// dropped refinement still diverges. Handles stay in the recognized
/// `DefId(n)` / `TypeId(n)` / `IndexId(n)` / `Symbol(n)` forms so
/// [`Canonicalizer::canonicalize_ids`] renumbers and expands them exactly as
/// it does for directly Debug-rendered types.
pub(super) fn space_ref_debug(space: &SpaceRef, types: &TypeTable) -> String {
    match space {
        SpaceRef::Named(def_id) => format!("Named(DefId({}))", def_id.0),
        SpaceRef::Apply { base, span } => {
            let witness = types.space_application(*span).map_or_else(
                || "<missing>".to_owned(),
                |w| {
                    let generic_args = w
                        .generic_args
                        .iter()
                        .map(applied_arg_debug)
                        .collect::<Vec<_>>()
                        .join(", ");
                    let value_args = w
                        .value_args
                        .iter()
                        .map(|arg| format!("(DefId({}), TypeId({}))", arg.def_id.0, arg.ty.0))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let dep_args = w
                        .dependent_value_args
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    let constant = w.constant_domain.as_ref().map_or_else(
                        || "None".to_owned(),
                        |domain| format!("Some({})", space_predicate_debug(&domain.predicate, types)),
                    );
                    format!(
                        "root: DefId({}), generic_args: [{generic_args}], value_args: [{value_args}], dependent: [{dep_args}], constant_predicate: {constant}",
                        w.root_def_id.0
                    )
                },
            );
            format!(
                "Apply {{ base: {}, witness: {witness} }}",
                space_ref_debug(base, types)
            )
        }
        SpaceRef::Binder {
            op, domain, body, ..
        } => {
            format!(
                "Binder {{ op: {op:?}, domain: {}, body: {} }}",
                space_ref_debug(domain, types),
                space_ref_debug(body, types)
            )
        }
        SpaceRef::Specialize { base, args } => {
            let args = args
                .iter()
                .map(applied_arg_debug)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Specialize {{ base: {}, args: [{}] }}",
                space_ref_debug(base, types),
                args
            )
        }
        SpaceRef::Refine { base, span } => {
            let predicate = types.space_refinement(*span).map_or_else(
                || "<missing>".to_owned(),
                |p| space_predicate_debug(p, types),
            );
            format!(
                "Refine {{ base: {}, predicate: {predicate} }}",
                space_ref_debug(base, types)
            )
        }
        SpaceRef::Mapping { domain, codomain } => {
            format!(
                "Mapping {{ domain: {}, codomain: {} }}",
                space_ref_debug(domain, types),
                space_ref_debug(codomain, types)
            )
        }
        SpaceRef::Relation { left, right } => format!(
            "Relation {{ left: {}, right: {} }}",
            space_ref_debug(left, types),
            space_ref_debug(right, types)
        ),
        SpaceRef::Binary { left, op, right } => {
            format!(
                "Binary {{ left: {}, op: {:?}, right: {} }}",
                space_ref_debug(left, types),
                op,
                space_ref_debug(right, types)
            )
        }
    }
}

/// Render a normalized space refinement predicate with raw handles preserved
/// for [`Canonicalizer::canonicalize_ids`].
fn space_predicate_debug(predicate: &SpacePredicateExpr, types: &TypeTable) -> String {
    match predicate {
        SpacePredicateExpr::Value(value) => {
            format!("Value({})", space_axis_value_debug(value, types))
        }
        SpacePredicateExpr::Axis(order) => format!("Axis({order})"),
        SpacePredicateExpr::Projection { axis, steps, ty } => {
            let steps = steps
                .iter()
                .map(|step| match step {
                    SpacePredicateProjectionStep::Axis { order, name } => {
                        format!("Axis {{ order: {order}, name: Symbol({}) }}", name.0)
                    }
                    SpacePredicateProjectionStep::Method { order, name } => {
                        format!("Method {{ order: {order}, name: Symbol({}) }}", name.0)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Projection {{ axis: {axis}, steps: [{steps}], ty: TypeId({}) }}",
                ty.0
            )
        }
        SpacePredicateExpr::Unary { op, operand } => {
            format!(
                "Unary {{ op: {op:?}, operand: {} }}",
                space_predicate_debug(operand, types)
            )
        }
        SpacePredicateExpr::Binary { op, lhs, rhs } => {
            format!(
                "Binary {{ op: {op:?}, lhs: {}, rhs: {} }}",
                space_predicate_debug(lhs, types),
                space_predicate_debug(rhs, types)
            )
        }
        SpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => format!(
            "InRange {{ value: {}, start: {}, end: {}, inclusive: {inclusive}, step: {step}, negated: {negated} }}",
            space_predicate_debug(value, types),
            space_predicate_debug(start, types),
            space_predicate_debug(end, types)
        ),
        SpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => {
            let elements = elements
                .iter()
                .map(|e| space_predicate_debug(e, types))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "InList {{ value: {}, elements: [{elements}], negated: {negated} }}",
                space_predicate_debug(value, types)
            )
        }
    }
}

/// Render a static space axis value with raw handles preserved for canonicalization.
fn space_axis_value_debug(value: &SpaceAxisValue, types: &TypeTable) -> String {
    match value {
        SpaceAxisValue::Int(n) => format!("Int({n})"),
        SpaceAxisValue::SizeExpr(index) => format!("SizeExpr(IndexId({}))", index.0),
        SpaceAxisValue::FloatBits(bits) => format!("FloatBits({bits})"),
        SpaceAxisValue::Bool(b) => format!("Bool({b})"),
        SpaceAxisValue::Text(symbol) => format!("Text(Symbol({}))", symbol.0),
        SpaceAxisValue::EnumVariant(def_id) => format!("EnumVariant(DefId({}))", def_id.0),
        SpaceAxisValue::Nil => "Nil".to_owned(),
        SpaceAxisValue::Point(point) => {
            let coords = point
                .coordinates
                .iter()
                .map(|coord| space_axis_value_debug(coord, types))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Point({}, [{coords}])",
                space_ref_debug(&point.space, types)
            )
        }
    }
}

/// Render one applied generic argument with raw handles for canonicalization.
fn applied_arg_debug(arg: &AppliedArg) -> String {
    match arg {
        AppliedArg::Type(ty) => format!("Type(TypeId({}))", ty.0),
        AppliedArg::Size(index) => format!("Size(IndexId({}))", index.0),
        AppliedArg::Policy(policy) => format!("Policy({})", generic_policy_arg_debug(*policy)),
    }
}

/// Render one generic policy argument with raw handles for canonicalization.
fn generic_policy_arg_debug(policy: GenericPolicyArg) -> String {
    match policy {
        GenericPolicyArg::Policy(symbol) => format!("Policy(Symbol({}))", symbol.0),
        GenericPolicyArg::Param(symbol) => format!("Param(Symbol({}))", symbol.0),
        GenericPolicyArg::Infer(_) => "Infer(_)".to_owned(),
    }
}

/// Reduce each non-selective import item to its effective local binding.
///
/// A module import's authored `name` plus `alias` pair (the retired
/// `name as alias` tail, the `* as alias` wildcard) and the canonical
/// `let <local>` form bind the same local name, so the fingerprint compares
/// the effective binding. Selective imports keep `name` (the exported member)
/// and `alias` distinct: which member is imported is meaning, not spelling.
fn normalize_nonselective_import_bindings(hir: &mut radix_hir::HirModule) {
    for item in &mut hir.items {
        if let HirItemKind::Import(import) = &mut item.kind
            && !import.selective
        {
            for imported in &mut import.items {
                if let Some(alias) = imported.alias.take() {
                    imported.name = alias;
                }
            }
        }
    }
}

/// Canonicalize selective import member spellings so cross-locale conversion
/// compares the imported library identity rather than its source-locale surface.
///
/// An explicit alias matching the canonical export name is semantically identical
/// to an unaliased import and collapses to `None`.
fn normalize_selective_import_bindings(
    hir: &mut radix_hir::HirModule,
    resolver: &crate::semantic::Resolver,
) {
    for item in &mut hir.items {
        if let HirItemKind::Import(import) = &mut item.kind
            && import.selective
        {
            for imported in &mut import.items {
                let canonical = resolver.imported_export_canonical_name(import.path, imported.name);
                imported.name = canonical;
                if imported.alias == Some(canonical) {
                    imported.alias = None;
                }
            }
        }
    }
}

/// Remove empty annotation brace spelling from the comparison clone.
/// Normalize presentation-only `brace_authored` bits across module, member, and entry annotations.
///
/// Empty marker annotations (`@ name` vs `@ name {}`) and `@ faber deprecated` directives
/// (positional `@ faber deprecated "1.0" "msg"` vs braced `{ since = "1.0", note = "msg" }`)
/// lower to identical semantic fields/raw arguments; their brace spelling is surface syntax
/// intentionally normalized by `Canonical`, `Compact`, and `Common`.
fn normalize_annotation_braces(hir: &mut radix_hir::HirModule, interner: &radix_lexer::Interner) {
    let normalize = |annotation: &mut radix_hir::HirAnnotation| {
        let is_empty = annotation.fields.is_empty() && annotation.raw_args.is_empty();
        let is_faber_deprecated = interner.resolve(annotation.family) == "faber"
            && annotation.raw_args.first().is_some_and(|tok| {
                matches!(
                    tok.kind,
                    radix_lexer::TokenKind::Ident(sym)
                        if radix_lexer::lookup_keyword_spec(interner.resolve(sym))
                            .is_some_and(|spec| spec.id == radix_lexer::KeywordId::Obsoletum)
                )
            });
        if is_empty || is_faber_deprecated {
            annotation.brace_authored = false;
        }
    };
    for annotation in hir.entry_annotations.iter_mut() {
        normalize(annotation);
    }
    for item in &mut hir.items {
        for annotation in &mut item.annotations {
            normalize(annotation);
        }
        match &mut item.kind {
            HirItemKind::Struct(structure) => {
                for field in &mut structure.fields {
                    for annotation in &mut field.annotations {
                        normalize(annotation);
                    }
                }
                for method in &mut structure.methods {
                    for annotation in &mut method.annotations {
                        normalize(annotation);
                    }
                }
            }
            HirItemKind::Interface(interface) => {
                for size in &mut interface.sizes {
                    for annotation in &mut size.annotations {
                        normalize(annotation);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Normalize single-return braced closure bodies `{ redde expr }` to their bare expression
/// `expr` so `Canonical` (braced) and `Compact` (`∴`) closure forms compare semantically equal.
///
/// Also aligns an optional closure expression's own `.ty` (`Option(Func)` vs `Func`), because
/// typechecking gives statement-bodied closures stored into an optional slot their concrete
/// `Func` type while expression-bodied closures keep the slot's `Option(Func)` type. The
/// enclosing binding's declared type is left untouched.
struct ClosureBodyCanonicalizer<'a> {
    types: &'a TypeTable,
}

impl ClosureBodyCanonicalizer<'_> {
    fn peel_to_func(&self, mut ty: TypeId) -> Option<TypeId> {
        for _ in 0..16 {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Func(_) => return Some(ty),
                _ => return None,
            }
        }
        None
    }

    fn normalize_closure_ty(&self, ty: TypeId) -> TypeId {
        let mut current = ty;
        for _ in 0..16 {
            current = self.types.peel_access_marker(current).1;
            match self.types.get(current) {
                Type::Alias(_, inner) => current = *inner,
                Type::Option(inner) => return self.peel_to_func(*inner).unwrap_or(ty),
                _ => return ty,
            }
        }
        ty
    }
}

impl HirVisitorMut for ClosureBodyCanonicalizer<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::Closure(_, _, _, body) = &mut expr.kind {
            if let HirExpressionKind::Block(block) = &mut body.kind
                && block.breakable.is_none()
                && block.expr.is_none()
                && block.statements.len() == 1
                && let HirStatementKind::Return(Some(inner)) = &mut block.statements[0].kind
            {
                let replacement = std::mem::replace(
                    inner,
                    HirExpression {
                        id: body.id,
                        kind: HirExpressionKind::Error,
                        ty: None,
                        span: body.span,
                    },
                );
                **body = replacement;
            }
            if let Some(ty) = expr.ty {
                expr.ty = Some(self.normalize_closure_ty(ty));
            }
        }
    }
}

/// Strip no-op `tacet`/`pass` statements from blocks so empty blocks `{}` (emitted by `Compact`)
/// and explicit `{ tacet }` / `{ pass }` blocks (emitted by `Canonical`) compare semantically equal.
struct PassStatementCanonicalizer;

impl HirVisitorMut for PassStatementCanonicalizer {
    fn visit_block_mut(&mut self, block: &mut HirBlock) {
        walk_block_mut(self, block);
        block
            .statements
            .retain(|stmt| !matches!(stmt.kind, HirStatementKind::Pass));
    }
}

/// Normalize redundant typed conversion stores (`x ← e ↦ T` vs `x ↤ e`, and
/// `sit T x ← e ↦ T` vs `sit T x ↤ e`) to one canonical HIR shape.
struct ConversionAssignCanonicalizer<'a> {
    types: &'a TypeTable,
}

impl HirVisitorMut for ConversionAssignCanonicalizer<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        walk_stmt_mut(self, stmt);
        let HirStatementKind::Local(local) = &mut stmt.kind else {
            return;
        };
        let (Some(local_ty), Some(init)) = (local.ty, local.init.as_mut()) else {
            return;
        };
        let peeled_local = self.types.peel_access_marker(local_ty).1;
        match &mut init.kind {
            HirExpressionKind::ConversionAssign {
                source,
                recovery,
                params,
                ..
            } => {
                let source = std::mem::replace(
                    source,
                    Box::new(HirExpression {
                        id: init.id,
                        kind: HirExpressionKind::Error,
                        ty: None,
                        span: init.span,
                    }),
                );
                let recovery = recovery.take();
                let params = std::mem::take(params);
                init.ty = Some(peeled_local);
                init.kind = HirExpressionKind::Conversion {
                    source,
                    target: HirConversionTarget::Type(peeled_local),
                    params,
                    recovery,
                    implicit: None,
                    route: None,
                };
            }
            HirExpressionKind::Conversion {
                implicit: None,
                target: HirConversionTarget::Type(conv_ty),
                route,
                ..
            } if self.types.equals(peeled_local, *conv_ty) => {
                init.ty = Some(peeled_local);
                *conv_ty = peeled_local;
                *route = None;
            }
            _ => {}
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::Assign(lhs, rhs) = &mut expr.kind
            && let HirExpressionKind::Conversion {
                implicit: None,
                source,
                target: HirConversionTarget::Type(conv_ty),
                params,
                recovery,
                ..
            } = &mut rhs.kind
            && lhs.ty.is_some_and(|lt| {
                self.types
                    .equals(self.types.peel_access_marker(lt).1, *conv_ty)
            })
        {
            let target = std::mem::replace(
                lhs,
                Box::new(HirExpression {
                    id: expr.id,
                    kind: HirExpressionKind::Error,
                    ty: None,
                    span: expr.span,
                }),
            );
            let source = std::mem::replace(
                source,
                Box::new(HirExpression {
                    id: expr.id,
                    kind: HirExpressionKind::Error,
                    ty: None,
                    span: expr.span,
                }),
            );
            let recovery = recovery.take();
            let params = std::mem::take(params);
            expr.kind = HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            };
        }
    }
}

/// Normalize statement-level `x ← x + 1` / `x ← x - 1` on simple pure integer places to
/// `HirStatementKind::IncDec` so `Compact` (`x ↑` / `x ↓`) compares equal to explicit assignment.
struct IncDecCanonicalizer<'a> {
    types: &'a TypeTable,
}

impl IncDecCanonicalizer<'_> {
    fn is_inc_dec_int_type(&self, mut ty: TypeId) -> bool {
        for _ in 0..16 {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Int | Primitive::Signed)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. } => return true,
                Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => return true,
                _ => return false,
            }
        }
        false
    }
}

impl HirVisitorMut for IncDecCanonicalizer<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        walk_stmt_mut(self, stmt);
        let HirStatementKind::Expr(expr) = &mut stmt.kind else {
            return;
        };
        let HirExpressionKind::Assign(place, value) = &mut expr.kind else {
            return;
        };
        if !is_simple_inc_dec_place(place)
            || !place.ty.is_some_and(|ty| self.is_inc_dec_int_type(ty))
        {
            return;
        }
        let op = {
            let inner = peel_implicit_int_wrappers(value);
            let HirExpressionKind::Binary(binop, lhs, rhs) = &inner.kind else {
                return;
            };
            match binop {
                radix_hir::HirBinOp::Add
                    if (same_simple_place(place, peel_implicit_int_wrappers(lhs))
                        && is_int_literal_one(rhs))
                        || (same_simple_place(place, peel_implicit_int_wrappers(rhs))
                            && is_int_literal_one(lhs)) =>
                {
                    radix_hir::HirIncDecOp::Inc
                }
                radix_hir::HirBinOp::Sub
                    if same_simple_place(place, peel_implicit_int_wrappers(lhs))
                        && is_int_literal_one(rhs) =>
                {
                    radix_hir::HirIncDecOp::Dec
                }
                _ => return,
            }
        };
        let target = std::mem::replace(
            place,
            Box::new(HirExpression {
                id: expr.id,
                kind: HirExpressionKind::Error,
                ty: None,
                span: expr.span,
            }),
        );
        stmt.kind = HirStatementKind::IncDec(radix_hir::HirIncDec {
            target: *target,
            op,
        });
    }
}

fn peel_implicit_int_wrappers(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => expr = source,
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            _ => return expr,
        }
    }
}

fn is_simple_inc_dec_place(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(base, _) => is_simple_inc_dec_place(base),
        _ => false,
    }
}

fn same_simple_place(a: &HirExpression, b: &HirExpression) -> bool {
    match (&a.kind, &b.kind) {
        (HirExpressionKind::Path(da), HirExpressionKind::Path(db)) => da == db,
        (HirExpressionKind::Field(ba, fa), HirExpressionKind::Field(bb, fb)) => {
            fa == fb && same_simple_place(ba, bb)
        }
        _ => false,
    }
}

fn is_int_literal_one(expr: &HirExpression) -> bool {
    matches!(
        peel_implicit_int_wrappers(expr).kind,
        HirExpressionKind::Literal(HirLiteral::Int(1))
    )
}

/// Normalize eligible string `+` concatenation chains (3+ operands with at least one
/// foldable string literal and at least one remaining argument) to `FormatCall` so
/// `Canonical`, `Compact`, and `Common` template rewrites compare semantically equal to authored
/// `+` chains.
struct StringConcatTemplateCanonicalizer<'a> {
    types: &'a TypeTable,
    interner: &'a radix_lexer::Interner,
    base_symbol_index: usize,
    extra_strings: Vec<String>,
}

impl StringConcatTemplateCanonicalizer<'_> {
    fn is_string_add(&self, expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Binary(radix_hir::HirBinOp::Add, _, _)
        ) && expr.ty.is_some_and(|ty| {
            let mut current = self.types.peel_access_marker(ty).1;
            for _ in 0..16 {
                match self.types.get(current) {
                    Type::Alias(_, inner) => current = *inner,
                    Type::Primitive(Primitive::String) => return true,
                    _ => return false,
                }
            }
            false
        })
    }

    fn take_string_add_operands(&self, expr: HirExpression, out: &mut Vec<HirExpression>) {
        if self.is_string_add(&expr)
            && let HirExpressionKind::Binary(radix_hir::HirBinOp::Add, lhs, rhs) = expr.kind
        {
            self.take_string_add_operands(*lhs, out);
            self.take_string_add_operands(*rhs, out);
        } else {
            out.push(expr);
        }
    }

    fn string_add_operand_count(&self, expr: &HirExpression) -> usize {
        if self.is_string_add(expr)
            && let HirExpressionKind::Binary(radix_hir::HirBinOp::Add, lhs, rhs) = &expr.kind
        {
            self.string_add_operand_count(lhs) + self.string_add_operand_count(rhs)
        } else {
            1
        }
    }

    fn can_fold_chain(&self, expr: &HirExpression) -> bool {
        if self.string_add_operand_count(expr) < 3 {
            return false;
        }
        let mut body = String::new();
        let mut folded_literals = 0usize;
        let mut arg_count = 0usize;
        self.inspect_chain(expr, &mut body, &mut folded_literals, &mut arg_count);
        folded_literals > 0 && arg_count > 0
    }

    fn inspect_chain(
        &self,
        expr: &HirExpression,
        body: &mut String,
        folded_literals: &mut usize,
        arg_count: &mut usize,
    ) {
        if self.is_string_add(expr)
            && let HirExpressionKind::Binary(radix_hir::HirBinOp::Add, lhs, rhs) = &expr.kind
        {
            self.inspect_chain(lhs, body, folded_literals, arg_count);
            self.inspect_chain(rhs, body, folded_literals, arg_count);
            return;
        }
        if let HirExpressionKind::Literal(HirLiteral::String(sym)) = &expr.kind {
            let decoded =
                radix_lexer::string_literal::decode_textus_literal(self.interner.resolve(*sym));
            let safe_after_hole = !body.ends_with('§')
                || !decoded.starts_with(|c: char| c == '{' || c.is_ascii_digit());
            if !decoded.contains('§') && safe_after_hole {
                body.push_str(&decoded);
                *folded_literals += 1;
                return;
            }
        }
        body.push('§');
        *arg_count += 1;
    }
}

impl HirVisitorMut for StringConcatTemplateCanonicalizer<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if self.is_string_add(expr) && self.can_fold_chain(expr) {
            let placeholder = HirExpression {
                id: expr.id,
                kind: HirExpressionKind::Error,
                ty: expr.ty,
                span: expr.span,
            };
            let owned = std::mem::replace(expr, placeholder);
            let mut operands = Vec::new();
            self.take_string_add_operands(owned, &mut operands);
            let mut body = String::new();
            let mut args = Vec::new();
            for mut operand in operands {
                if let HirExpressionKind::Literal(HirLiteral::String(sym)) = &operand.kind {
                    let decoded = radix_lexer::string_literal::decode_textus_literal(
                        self.interner.resolve(*sym),
                    );
                    let safe_after_hole = !body.ends_with('§')
                        || !decoded.starts_with(|c: char| c == '{' || c.is_ascii_digit());
                    if !decoded.contains('§') && safe_after_hole {
                        body.push_str(&decoded);
                        continue;
                    }
                }
                self.visit_expr_mut(&mut operand);
                body.push('§');
                args.push(operand);
            }
            let encoded = radix_lexer::string_literal::encode_textus_literal(&body);
            let sym_index = self.base_symbol_index + self.extra_strings.len();
            self.extra_strings.push(encoded);
            if let Ok(raw) = u32::try_from(sym_index) {
                expr.kind = HirExpressionKind::FormatCall(Symbol(raw), args);
            }
            return;
        }
        walk_expr_mut(self, expr);
    }
}

/// Remove a handled body's statement-free wrapper around a tail block.
///
/// Standalone handled blocks and attached handlers can lower the same body with
/// different wrapper shapes. Only the empty-statement, tail-is-block case is
/// flattened; handlers and surrounding expression facts remain in the clone.
struct HandledBodyFlattener;

impl HirVisitorMut for HandledBodyFlattener {
    /// Leave non-block tails intact; only statement-free block wrappers are interchangeable.
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Normalize children first so nested handled expressions are compared
        // under the same policy before this body's wrapper is removed.
        walk_expr_mut(self, expr);
        if let HirExpressionKind::Handled { body, .. } = &mut expr.kind
            && body.statements.is_empty()
            && let Some(tail) = body.expr.take()
        {
            match tail.kind {
                HirExpressionKind::Block(inner) => *body = inner,
                kind => body.expr = Some(Box::new(HirExpression { kind, ..*tail })),
            }
        }
    }
}

/// Compare maps by their authored syntax, not their specialized execution clones.
struct MapAuthoredBodyOnly;

impl HirVisitorMut for MapAuthoredBodyOnly {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let HirExpressionKind::MapFields { steps, .. } = &mut expr.kind {
            steps.clear();
        }
        walk_expr_mut(self, expr);
    }
}

/// A nonempty field walk's authored body stays untyped while its checked steps
/// canonicalize intrinsic method spellings.
///
/// On a cross-locale re-emission, an intrinsic method in `authored_body` keeps
/// the authored surface spelling (such as `append` vs `appende`), whereas the
/// checked steps hold the canonical intrinsic symbol. Project those canonical
/// method symbols from all steps onto `authored_body` by `Span` without
/// replacing `authored_body` with `steps[0]`, so every `match` arm in
/// `authored_body` remains part of the meaning fingerprint even when per-step
/// bodies are pruned.
struct FieldWalkAuthoredBodyCanonicalizer;

impl HirVisitorMut for FieldWalkAuthoredBodyCanonicalizer {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::ForFields {
            authored_body,
            steps,
            ..
        } = &mut expr.kind
            && !steps.is_empty()
        {
            let mut collector = FieldWalkMethodCollector::default();
            for step in steps {
                collector.visit_block(&step.body);
            }
            let mut projector = FieldWalkMethodProjector {
                methods: &collector.methods,
            };
            projector.visit_block_mut(authored_body);
        }
    }
}

#[derive(Default)]
struct FieldWalkMethodCollector {
    methods: FxHashMap<(u32, u32), Symbol>,
}

impl HirVisitor for FieldWalkMethodCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::MethodCall(_, name, ..) = &expr.kind {
            self.methods
                .entry((expr.span.start, expr.span.end))
                .or_insert(*name);
        }
        if let HirExpressionKind::ForFields { source, steps, .. } = &expr.kind {
            // Skip `authored_body` (which is untyped and retains authored
            // spellings) so checked `steps` win for nested field walks.
            self.visit_expr(source);
            for step in steps {
                self.visit_block(&step.body);
            }
        } else {
            walk_expr(self, expr);
        }
    }
}

struct FieldWalkMethodProjector<'a> {
    methods: &'a FxHashMap<(u32, u32), Symbol>,
}

impl HirVisitorMut for FieldWalkMethodProjector<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::MethodCall(_, name, ..) = &mut expr.kind
            && let Some(&resolved) = self.methods.get(&(expr.span.start, expr.span.end))
        {
            *name = resolved;
        }
    }
}

/// Binary-float literal spelling is not meaning.
///
/// Typecheck retypes an integer constant in a `fractus` slot to
/// `Float(value)`; the emitter spells it `2.0`, which re-parses as
/// `FloatText { value, text: "2.0" }`. For a binary float the `text` carries
/// nothing the `value` does not (only decimal widths scale from the digits),
/// so both shapes render as `Float(value)`. The value still compares, so a
/// different number is still a different program; decimal-typed literals keep
/// their text.
struct BinaryFloatLiteralSpelling<'a> {
    /// Original analysis arena: the cloned HIR retains its type handles.
    types: &'a TypeTable,
}

impl BinaryFloatLiteralSpelling<'_> {
    /// Follow aliases to the two binary-float carriers accepted for text erasure.
    /// IDs must be valid and aliases acyclic; decimal and other types return false.
    fn is_binary_float(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                    return true;
                }
                _ => return false,
            }
        }
    }
}

impl HirVisitorMut for BinaryFloatLiteralSpelling<'_> {
    /// Erase only proven binary-float text; a missing type leaves the literal unchanged.
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::Literal(HirLiteral::FloatText { value, .. }) = &expr.kind
            && expr.ty.is_some_and(|ty| self.is_binary_float(ty))
        {
            expr.kind = HirExpressionKind::Literal(HirLiteral::Float(*value));
        }
    }
}

/// Compare segment text in order, ignoring labels except when reporting a difference.
///
/// `None` means equal segment counts and byte-identical normalized text, including
/// two empty slices. It does not independently validate either fingerprint.
/// The first mismatch or missing segment wins; excerpts show surrounding text,
/// with ellipses for truncation and `<missing>` for a segment absent on one side.
pub(crate) fn first_meaning_difference(
    expected: &[MeaningSegment],
    actual: &[MeaningSegment],
) -> Option<MeaningDifference> {
    for (index, want) in expected.iter().enumerate() {
        let Some(got) = actual.get(index) else {
            return Some(MeaningDifference {
                segment: want.label.clone(),
                expected: excerpt(&want.text, 0),
                actual: "<missing>".to_owned(),
            });
        };
        if want.text != got.text {
            let at = first_divergent_byte(&want.text, &got.text);
            return Some(MeaningDifference {
                segment: want.label.clone(),
                expected: excerpt(&want.text, at),
                actual: excerpt(&got.text, at),
            });
        }
    }
    actual.get(expected.len()).map(|extra| MeaningDifference {
        segment: extra.label.clone(),
        expected: "<missing>".to_owned(),
        actual: excerpt(&extra.text, 0),
    })
}

/// Extract a best-effort declaration name from normalized Debug text, or `?`.
/// This is diagnostic decoration, not an identity or part of the equality test.
fn item_name(text: &str) -> &str {
    // Declarations render as `Kind(HirX { name: Symbol("Foo"), ... })`.
    text.split_once("name: Symbol(\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map_or("?", |(name, _)| name)
}

/// Locate the first unequal byte or shared-prefix end, backed up to a UTF-8
/// boundary in `left` so diagnostic excerpts do not start within a character.
fn first_divergent_byte(left: &str, right: &str) -> usize {
    let mut at = left
        .bytes()
        .zip(right.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| left.len().min(right.len()));
    while at > 0 && !left.is_char_boundary(at) {
        at -= 1;
    }
    at
}

/// Show up to 60 bytes before and 100 after a difference, extending the window
/// to UTF-8 boundaries. `at` must be within the text; omitted context gets ellipses.
fn excerpt(text: &str, at: usize) -> String {
    const BEFORE: usize = 60;
    const AFTER: usize = 100;
    let mut start = at.saturating_sub(BEFORE);
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (at + AFTER).min(text.len());
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }
    let prefix = if start > 0 { "…" } else { "" };
    let suffix = if end < text.len() { "…" } else { "" };
    format!("{prefix}{}{suffix}", &text[start..end])
}

/// Per-fingerprint state for resolving arena contents and preserving ID equality.
/// Debug names recognized by `try_rewrite` are a protocol, not Rust reflection.
struct Canonicalizer<'a> {
    /// Coherent owner of all symbol, type, and index handles being rendered.
    analysis: &'a AnalyzedModule,
    /// Synthetic interned strings appended by fingerprint canonicalizers beyond
    /// `analysis.interner.strings().len()`.
    extra_strings: &'a [String],
    /// Original identity to first-occurrence number, separately for each family.
    renumbered: FxHashMap<(&'static str, u64), usize>,
    /// Next available number in each identity family.
    counters: FxHashMap<&'static str, usize>,
    /// Completed expansions keyed by `(is_type, arena_index)`; false denotes an index.
    arena_text: FxHashMap<(bool, u32), String>,
    /// Active expansions; re-entry yields `<recursive>` rather than infinite descent.
    in_progress: Vec<(bool, u32)>,
}

impl<'a> Canonicalizer<'a> {
    /// Start fresh numbering and expansion caches for one complete module.
    fn new(analysis: &'a AnalyzedModule, extra_strings: &'a [String]) -> Self {
        Self {
            analysis,
            extra_strings,
            renumbered: FxHashMap::default(),
            counters: FxHashMap::default(),
            arena_text: FxHashMap::default(),
            in_progress: Vec::new(),
        }
    }

    /// Normalize recognized IDs first, then apply whole-text alias substitutions.
    ///
    /// Unlike ID rewriting, alias replacement does not track quoted payloads.
    /// A matching substring inside a literal is therefore replaced as well.
    fn canonicalize(&mut self, debug: &str) -> String {
        let mut out = self.canonicalize_ids(debug);
        for (alias, canonical) in ALIAS_NORMALIZATIONS {
            if out.contains(alias) {
                out = out.replace(alias, canonical);
            }
        }
        out
    }

    /// Scan Debug text at UTF-8 boundaries, rewriting only outside double-quoted
    /// strings. Backslash escape tracking keeps embedded quotes from ending a string.
    fn canonicalize_ids(&mut self, debug: &str) -> String {
        let mut out = String::with_capacity(debug.len());
        let mut index = 0;
        let mut in_string = false;
        let mut escaped = false;
        while let Some(ch) = debug[index..].chars().next() {
            if !in_string && let Some(consumed) = self.try_rewrite(debug, index, &mut out) {
                index += consumed;
                continue;
            }
            out.push(ch);
            index += ch.len_utf8();
            // ID-looking text inside a quoted payload is data, not an arena
            // reference. Only this ID-scanning step preserves it verbatim.
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
            } else if ch == '"' {
                in_string = true;
            }
        }
        out
    }

    /// Rewrite a recognized span or unsigned numeric handle at a word boundary.
    ///
    /// `index` must point to a nonempty suffix at a UTF-8 boundary outside a
    /// quoted string. Returns bytes consumed, or `None` for unmatched forms,
    /// unrecognized families, or numbers outside the accepted integer range.
    /// Unknown forms remain literal text rather than being silently erased.
    /// Span rewriting recognizes the Debug prefix and consumes through the next
    /// closing brace; it does not parse or validate the span's numeric fields.
    fn lookup_symbol_text(&self, value: u64) -> Option<&str> {
        let index = usize::try_from(value).ok()?;
        let base = self.analysis.interner.strings();
        if let Some(text) = base.get(index) {
            return Some(text.as_str());
        }
        self.extra_strings
            .get(index - base.len())
            .map(String::as_str)
    }

    fn try_rewrite(&mut self, debug: &str, index: usize, out: &mut String) -> Option<usize> {
        let rest = &debug[index..];
        let starts_word = index == 0 || {
            let prev = debug.as_bytes()[index - 1];
            !(prev.is_ascii_alphanumeric() || prev == b'_')
        };
        if !starts_word || !rest.as_bytes()[0].is_ascii_uppercase() {
            return None;
        }
        for (prefix, suffix) in [
            ("String(Symbol(", "))"),
            ("FormatCall(Symbol(", "), "),
            ("Embed(Symbol(", "))"),
        ] {
            if let Some(after) = rest.strip_prefix(prefix) {
                let digits_len = after.bytes().take_while(u8::is_ascii_digit).count();
                if digits_len > 0 && after[digits_len..].starts_with(suffix) {
                    let value: u64 = after[..digits_len].parse().ok()?;
                    out.push_str(prefix);
                    match self.lookup_symbol_text(value) {
                        Some(text) => {
                            let decoded = radix_lexer::string_literal::decode_textus_literal(text);
                            write!(out, "{decoded:?}").ok();
                        }
                        None => out.push_str("<unresolved>"),
                    }
                    out.push_str(suffix);
                    return Some(prefix.len() + digits_len + suffix.len());
                }
            }
        }
        if let Some(after) = rest.strip_prefix("Span { start: ") {
            let close = after.find('}')?;
            out.push('_');
            return Some("Span { start: ".len() + close + 1);
        }
        let open = rest.find('(')?;
        let head = &rest[..open];
        if !head.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return None;
        }
        let digits_len = rest[open + 1..]
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
        if digits_len == 0 || rest.as_bytes().get(open + 1 + digits_len) != Some(&b')') {
            return None;
        }
        let value: u64 = rest[open + 1..open + 1 + digits_len].parse().ok()?;
        let consumed = open + 2 + digits_len;
        match head {
            "Symbol" => {
                let strings = self.analysis.interner.strings();
                match usize::try_from(value).ok().and_then(|i| strings.get(i)) {
                    Some(text) => {
                        out.push_str("Symbol(");
                        write!(out, "{text:?}").ok();
                        out.push(')');
                    }
                    None => out.push_str("Symbol(<unresolved>)"),
                }
            }
            "TypeId" | "IndexId" => {
                let id = u32::try_from(value).ok()?;
                let is_type = head == "TypeId";
                let text = self.arena_text(is_type, id);
                out.push_str(if is_type { "Type(" } else { "Index(" });
                out.push_str(&text);
                out.push(')');
            }
            _ if ERASED_IDS.contains(&head) => out.push('_'),
            _ => {
                let family = RENUMBERED_IDS.iter().find(|family| **family == head)?;
                let next = self.counters.entry(family).or_default();
                let number = *self.renumbered.entry((family, value)).or_insert_with(|| {
                    let assigned = *next;
                    *next += 1;
                    assigned
                });
                out.push_str(family);
                out.push('#');
                out.push_str(&number.to_string());
            }
        }
        Some(consumed)
    }

    /// Expand a type (`is_type == true`) or index expression using its own arena.
    ///
    /// Completed expansions are memoized. Re-entering an active key yields
    /// `<recursive>`; an out-of-range key yields `<unknown>`. These sentinels
    /// participate in equality and do not themselves reject malformed input.
    /// Nested handle expansions share the caller's renumbering state; the cache
    /// must remain local to this fingerprint and its first-occurrence numbering.
    fn arena_text(&mut self, is_type: bool, id: u32) -> String {
        let key = (is_type, id);
        if let Some(text) = self.arena_text.get(&key) {
            return text.clone();
        }
        if self.in_progress.contains(&key) {
            return "<recursive>".to_owned();
        }
        let types = &self.analysis.types;
        let index = id as usize;
        let debug = if is_type && index < types.type_count() {
            match types.get(radix_types::TypeId(id)) {
                // Record fields are a hash map keyed by analysis-local symbol
                // handles; list them in a stable order after resolving names.
                radix_types::Type::Record(fields) => {
                    let mut entries: Vec<(&str, radix_types::TypeId)> = fields
                        .iter()
                        .map(|(name, ty)| {
                            let text = self
                                .analysis
                                .interner
                                .strings()
                                .get(name.0 as usize)
                                .map_or("<unresolved>", String::as_str);
                            (text, *ty)
                        })
                        .collect();
                    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
                    let rendered = entries
                        .iter()
                        .map(|(name, ty)| format!("{name:?}: {ty:?}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("Record {{{rendered}}}")
                }
                // Space references keep raw handles for canonicalization and replace
                // refinement source spans with their normalized predicates (see `space_ref_debug`).
                Type::Point(space) => format!("Point({})", space_ref_debug(space, types)),
                Type::Field {
                    domain,
                    element,
                    layout,
                } => {
                    format!(
                        "Field({}, {element:?}, {layout:?})",
                        space_ref_debug(domain, types)
                    )
                }
                Type::Space(def_id) => format!("Space(DefId({}))", def_id.0),
                ty => format!("{ty:?}"),
            }
        } else if !is_type && index < types.index_count() {
            format_index_expr_for_meaning(types.get_index(radix_types::IndexId(id)))
        } else {
            return "<unknown>".to_owned();
        };
        // Register before descending into referenced handles. Cache only a
        // completed expansion so cycles cannot masquerade as finished entries.
        self.in_progress.push(key);
        let text = self.canonicalize(&debug);
        self.in_progress.pop();
        self.arena_text.insert(key, text.clone());
        text
    }
}

/// Format an [`IndexExpr`] for meaning comparison.
///
/// `RuntimeExtentId` stores expression `HirId`s as bare `u32`s; wrap them in `HirId(...)` so
/// `Canonicalizer::try_rewrite` renumbers them consistently across analyses.
fn format_index_expr_for_meaning(expr: &IndexExpr) -> String {
    match expr {
        IndexExpr::Runtime(RuntimeExtentId::ScalarExpression { expression }) => {
            format!("Runtime(ScalarExpression {{ expression: HirId({expression}) }})")
        }
        IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { expression, axis }) => {
            format!("Runtime(ExpressionAxis {{ expression: HirId({expression}), axis: {axis} }})")
        }
        IndexExpr::Runtime(RuntimeExtentId::ExpressionFieldAxis {
            expression,
            fields,
            axis,
        }) => {
            format!(
                "Runtime(ExpressionFieldAxis {{ expression: HirId({expression}), fields: {fields:?}, axis: {axis} }})"
            )
        }
        _ => format!("{expr:?}"),
    }
}

#[cfg(test)]
#[path = "meaning_test.rs"]
mod tests;
