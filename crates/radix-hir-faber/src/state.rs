//! Internal state tables and lifecycle records for [`crate::FaberCodegen`].
//!
//! `FaberCodegen` separates its state by lifetime so every `generate` call replaces
//! per-module and per-presentation indexes wholesale while retaining caller-installed
//! import spellings and normalization policy:
//!
//! - [`ImportedSpellings`] and [`KernelHeadPolicy`] persist across `generate` calls.
//! - [`PresentationIndex`] is built purely from one [`HirPresentation`] and interner
//!   on installation, grouping expression witnesses, loop/reduction witnesses,
//!   binding witnesses, declaration witnesses, authored type forms, and trivia.
//! - [`ModuleDefIndex`] is built purely from one [`HirModule`] and installed import
//!   spellings during `generate`.
//! - [`RenderState`] holds the only render-time interior-mutable state: the enclosing
//!   function's parameter-ordinal map, the first-error-wins deferred error latch, and
//!   the lane-body expression ids protected from `↤` collapse.
//!
//! Parallel `HirId` and `DefId` boolean witness sets collapse into compact bitflag
//! maps ([`ExprWitnessFlags`], [`DefWitnessFlags`], [`ModuleDefFlags`]), and
//! expression-kind-exclusive payload witnesses share [`ExprSurfacePayload`].
//! No I/O, resolution, or semantic validation happens in these data structures.

use crate::trivia::TriviaIndex;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_hir::{
    DefId, HirAxisSugar, HirDefMark, HirDestructureBinding, HirDiscardBinding,
    HirEnumMemberPresentation, HirExprMark, HirExprPayload, HirFunctionModifierKind, HirId,
    HirLabeledCoordinate, HirPresentation, HirRangeCoordinate, HirTemplateHoles, HirTypeForm,
    HirTypeSite,
};
use radix_lexer::{Interner, Symbol};
use radix_types::TypeId;

use radix_diagnostics::{MIGRATION_NORMALIZE_KERNEL_HEADS, MigrationId};
use std::collections::BTreeSet;

/// Composable set of Tier-2 HIR structural normalizers applied during Faber re-emission.
///
/// Retained across `generate` calls as part of caller-installed emitter configuration.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct NormalizerSet {
    active: BTreeSet<MigrationId>,
}

impl NormalizerSet {
    /// Construct from an explicit set of registered migration IDs.
    pub(crate) fn from_ids(active: BTreeSet<MigrationId>) -> Self {
        Self { active }
    }

    /// Whether every kernel-marked function should re-emit with the `kernel` keyword head.
    pub(crate) fn normalizes_kernel_heads(&self) -> bool {
        self.active.contains(&MIGRATION_NORMALIZE_KERNEL_HEADS)
    }
}

/// Caller-installed qualified spellings for imported types, values, and union patterns.
///
/// Retained across `generate` calls so a configured emitter can format coherent input
/// against the same import contract without re-installing maps.
#[derive(Debug, Default, Clone)]
pub(crate) struct ImportedSpellings {
    /// `TypeId` → qualified source spelling (`base.Vector3`) for imported nominal types.
    pub(crate) types: FxHashMap<TypeId, String>,
    /// `DefId` → qualified source spelling for imported nominals in construction/value sites.
    pub(crate) defs: FxHashMap<DefId, String>,
    /// `DefId` → union-qualified spelling (`base.Kind.VARIANT`) for imported union variants.
    pub(crate) patterns: FxHashMap<DefId, String>,
}

/// Bitflag set of boolean presentation witnesses attached to a single [`HirId`].
///
/// Collapses parallel `FxHashSet<HirId>` tables into one bitmask per witnessed node.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExprWitnessFlags(u16);

impl ExprWitnessFlags {
    /// `Si` expression lowered from a `requirit`/`reice` guard statement.
    pub(crate) const GUARD_SI: Self = Self(1 << 0);
    /// `Discerne` expression lowered from an `elige` statement.
    pub(crate) const ELIGE_EXPR: Self = Self(1 << 1);
    /// Expression authored with a mathematical/operator glyph (`⊺`, `π`, `⌊⌋`, `√`, `⊔`, `sin`, ...).
    pub(crate) const GLYPH: Self = Self(1 << 2);
    /// `Coalesce` node or grouped-extremum fill authored as `coalesce each`.
    pub(crate) const COALESCE_EACH: Self = Self(1 << 3);
    /// Outer `MethodCall` lowered from an authored `∜` fourth-root glyph.
    pub(crate) const RADICAL_QUARTA: Self = Self(1 << 4);
    /// Expression desugared from a numeric twin method call (operator, assignment, or hoisted block).
    pub(crate) const NUMERIC_TWIN: Self = Self(1 << 5);
    /// Empty literal rewritten to typed zero; recovers the localized empty-literal keyword.
    pub(crate) const EMPTY_DENSE: Self = Self(1 << 6);
    /// Expression authored with an inferred constructor head `_`.
    pub(crate) const INFERRED_CONSTRUCTOR: Self = Self(1 << 7);
    /// Conversion-directed field initializer (`field ↤ expr [via ...] [⊥ ...]`).
    pub(crate) const FIELD_CONVERSION_ASSIGN: Self = Self(1 << 8);
    /// Construction field authored with `=`.
    pub(crate) const FIELD_EQUALS: Self = Self(1 << 9);
    /// Closure authored with a single `then` statement.
    pub(crate) const CLOSURE_THEN: Self = Self(1 << 10);
    /// `Discerne` (`match`) authored with a `ceterum` (`default`) fallback arm.
    pub(crate) const MATCH_DEFAULT: Self = Self(1 << 11);
    /// Math prefix whose operand was explicitly parenthesized.
    pub(crate) const PARENTHESIZED_CALL: Self = Self(1 << 12);
    /// Statement lowered from the deprecated `debug` output form; restores the
    /// `debug`/`vide` keyword over the shared stderr sink spelling.
    pub(crate) const DEPRECATED_DEBUG_OUTPUT: Self = Self(1 << 13);

    /// Record a flag bit in this mask.
    pub(crate) fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    /// Whether every bit in `flag` is set in this mask.
    pub(crate) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

/// Expression-kind-exclusive presentation payloads keyed by [`HirId`].
///
/// Each variant belongs to a disjoint `HirExpressionKind` (`Index`, `Literal`, or
/// `Scriptum`/`Verte`), so one expression node carries at most one payload variant.
#[derive(Debug, Clone)]
pub(crate) enum ExprSurfacePayload {
    /// Authored label of a by-label `iuncta` read (`Index` expression).
    TupleLabel(Symbol),
    /// Authored build-time embed path `insere "path"` (`Literal` expression).
    InsertPath(Symbol),
    /// Authored template text and labeled actuals (`Scriptum` / `Verte` `forma` capture).
    TemplateHoles(HirTemplateHoles),
    /// Authored non-plain integer literal spelling (`0x…`, `0b…`, `0o…`, `_`).
    IntLiteralText(Symbol),
    /// Authored pre-alias route spelling (`call 'ui:op'`).
    RouteText(Symbol),
}

/// Expression-surface presentation witnesses indexed by [`HirId`].
#[derive(Debug, Default)]
pub(crate) struct ExprSurfaceWitnesses {
    flags: FxHashMap<HirId, ExprWitnessFlags>,
    payloads: FxHashMap<HirId, ExprSurfacePayload>,
}

impl ExprSurfaceWitnesses {
    /// Record a boolean expression witness flag for `id`.
    pub(crate) fn insert_flag(&mut self, id: HirId, flag: ExprWitnessFlags) {
        self.flags.entry(id).or_default().insert(flag);
    }

    /// Whether `id` carries the given boolean expression witness flag.
    pub(crate) fn has_flag(&self, id: HirId, flag: ExprWitnessFlags) -> bool {
        self.flags.get(&id).is_some_and(|bits| bits.contains(flag))
    }

    /// Look up an authored by-label tuple read on an `Index` expression.
    pub(crate) fn tuple_label(&self, id: HirId) -> Option<Symbol> {
        match self.payloads.get(&id) {
            Some(ExprSurfacePayload::TupleLabel(label)) => Some(*label),
            _ => None,
        }
    }

    /// Look up an authored `insere "path"` embed on a folded `Literal` expression.
    pub(crate) fn insere_path(&self, id: HirId) -> Option<Symbol> {
        match self.payloads.get(&id) {
            Some(ExprSurfacePayload::InsertPath(path)) => Some(*path),
            _ => None,
        }
    }

    /// Look up authored template text and labeled actuals on a `Scriptum` or `forma` capture.
    pub(crate) fn template_holes(&self, id: HirId) -> Option<&HirTemplateHoles> {
        match self.payloads.get(&id) {
            Some(ExprSurfacePayload::TemplateHoles(holes)) => Some(holes),
            _ => None,
        }
    }

    /// Look up an authored non-plain integer literal spelling on a `Literal` expression.
    pub(crate) fn int_literal_text(&self, id: HirId) -> Option<Symbol> {
        match self.payloads.get(&id) {
            Some(ExprSurfacePayload::IntLiteralText(text)) => Some(*text),
            _ => None,
        }
    }

    /// Look up an authored pre-alias route spelling on a `Route` expression.
    pub(crate) fn route_text(&self, id: HirId) -> Option<Symbol> {
        match self.payloads.get(&id) {
            Some(ExprSurfacePayload::RouteText(text)) => Some(*text),
            _ => None,
        }
    }
}

/// Loop, scan, and axis-reduction presentation witnesses indexed by [`HirId`].
#[derive(Debug, Default)]
pub(crate) struct LoopWitnesses {
    /// Converted loop-head binders, keyed by loop and hidden binder.
    pub(crate) converted_binders: FxHashMap<(HirId, DefId), HirId>,
    /// Expanded axis-reduction calls (`t.sum(axis n)`, `t.mean(axis n)`, ...).
    pub(crate) axis_sugar: FxHashMap<HirId, HirAxisSugar>,
    /// Scan expression IDs mapped to the exact body local carrying a head conversion.
    pub(crate) scan_binder_conversions: FxHashMap<HirId, DefId>,
    /// Ordered reduction prelude witnesses, including duplicates for validation.
    pub(crate) reduction_preludes: FxHashMap<HirId, Vec<Vec<HirId>>>,
    /// Range `Itera` expression IDs mapped to their synthesized leading `apud` coordinate local.
    pub(crate) range_coordinates: FxHashMap<HirId, HirRangeCoordinate>,
    /// Labeled `apud` (`at [axis: pos]`) witnesses keyed by owning expression ID and slot.
    pub(crate) labeled_coordinates: FxHashMap<(HirId, u32), HirLabeledCoordinate>,
}

/// Statement and function-modifier binding witnesses from presentation.
#[derive(Debug, Default)]
pub(crate) struct BindingWitnesses {
    /// Initializer-expression IDs of authored discard bindings (`sit T ? ← e`).
    pub(crate) discards: FxHashMap<HirId, HirDiscardBinding>,
    /// Authored destructuring declarations keyed by the first statement ID of their run.
    pub(crate) destructures: FxHashMap<HirId, HirDestructureBinding>,
    /// Function modifier bindings (`errors e`, `options o`, `exit code`) by introduced local.
    pub(crate) function_modifiers: FxHashMap<DefId, HirFunctionModifierKind>,
}

/// Bitflag set of boolean presentation witnesses attached to a single [`DefId`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DefWitnessFlags(u8);

impl DefWitnessFlags {
    /// Definition whose awaited initializer used the `↢` spelling.
    pub(crate) const AWAIT_ASSIGNMENT: Self = Self(1 << 0);
    /// Local authored as a compile-time binding (`fixum T x = e`), printed with `=`.
    pub(crate) const COMPILE_TIME_LOCAL: Self = Self(1 << 1);
    /// Synthetic local originating in a yield-await statement.
    pub(crate) const YIELD_AWAIT: Self = Self(1 << 3);
    /// Function authored with the keyword `kernel` / `nucleum` declaration head.
    pub(crate) const KERNEL_HEAD: Self = Self(1 << 2);
    /// Field authored as an associated-size supply.
    pub(crate) const ASSOCIATED_SIZE: Self = Self(1 << 4);

    /// Record a flag bit in this mask.
    pub(crate) fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    /// Whether every bit in `flag` is set in this mask.
    pub(crate) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

/// Declaration and definition presentation witnesses indexed by [`DefId`].
#[derive(Debug, Default)]
pub(crate) struct DeclWitnesses {
    def_flags: FxHashMap<DefId, DefWitnessFlags>,
    /// Authored `ordo` enumerations by enum def ID.
    pub(crate) ordo_enums: FxHashMap<DefId, Vec<HirEnumMemberPresentation>>,
    /// Authored qualified variant spellings captured before lowering erased their path segments.
    pub(crate) authored_variant_spellings: FxHashMap<DefId, String>,
}

impl DeclWitnesses {
    /// Record a boolean definition witness flag for `def_id`.
    pub(crate) fn insert_flag(&mut self, def_id: DefId, flag: DefWitnessFlags) {
        self.def_flags.entry(def_id).or_default().insert(flag);
    }

    /// Whether `def_id` carries the given boolean definition witness flag.
    pub(crate) fn has_flag(&self, def_id: DefId, flag: DefWitnessFlags) -> bool {
        self.def_flags
            .get(&def_id)
            .is_some_and(|bits| bits.contains(flag))
    }
}

/// Complete per-call presentation index installed atomically from one [`HirPresentation`].
///
/// Replacing this struct in [`crate::FaberCodegen::install_presentation`] guarantees no
/// stale trivia or witness from an earlier `generate` call can survive.
#[derive(Debug, Default)]
pub(crate) struct PresentationIndex {
    /// Flattened trivia attachments for the presentation being generated.
    pub(crate) trivia: TriviaIndex,
    /// Expression-surface flags and kind-exclusive payloads.
    pub(crate) expr_surface: ExprSurfaceWitnesses,
    /// Loop, scan, and axis-reduction witnesses.
    pub(crate) loops: LoopWitnesses,
    /// Discard, destructure, and function-modifier binding witnesses.
    pub(crate) bindings: BindingWitnesses,
    /// Declaration flags, `ordo` members, and authored variant spellings.
    pub(crate) decls: DeclWitnesses,
    /// Authored type forms by occurrence site.
    pub(crate) authored_type_forms: FxHashMap<HirTypeSite, HirTypeForm>,
}

impl PresentationIndex {
    /// Build a fresh index from `presentation` using `interner` for variant-path spellings.
    ///
    /// Repeated keys overwrite earlier entries; empty destructuring runs are ignored because
    /// they cannot name a first statement.
    pub(crate) fn from_presentation(presentation: &HirPresentation, interner: &Interner) -> Self {
        let mut expr_surface = ExprSurfaceWitnesses::default();
        for &mark in &presentation.exprs.marks {
            let (id, flag) = match mark {
                HirExprMark::GuardIf(id) => (id, ExprWitnessFlags::GUARD_SI),
                HirExprMark::SwitchExpression(id) => (id, ExprWitnessFlags::ELIGE_EXPR),
                HirExprMark::Glyph(id) => (id, ExprWitnessFlags::GLYPH),
                HirExprMark::CoalesceEach(id) => (id, ExprWitnessFlags::COALESCE_EACH),
                HirExprMark::FourthRoot(id) => (id, ExprWitnessFlags::RADICAL_QUARTA),
                HirExprMark::NumericTwin(id) => (id, ExprWitnessFlags::NUMERIC_TWIN),
                HirExprMark::EmptyDense(id) => (id, ExprWitnessFlags::EMPTY_DENSE),
                HirExprMark::InferredConstructor(id) => {
                    (id, ExprWitnessFlags::INFERRED_CONSTRUCTOR)
                }
                HirExprMark::FieldEquals(id) => (id, ExprWitnessFlags::FIELD_EQUALS),
                HirExprMark::ClosureThen(id) => (id, ExprWitnessFlags::CLOSURE_THEN),
                // Also used for grouped operands of authored math prefixes.
                HirExprMark::ParenthesizedCall(id) => (id, ExprWitnessFlags::PARENTHESIZED_CALL),
                HirExprMark::FieldConversionAssign(id) => {
                    (id, ExprWitnessFlags::FIELD_CONVERSION_ASSIGN)
                }
                HirExprMark::MatchDefault(id) => (id, ExprWitnessFlags::MATCH_DEFAULT),
                HirExprMark::DeprecatedDebugOutput(id) => {
                    (id, ExprWitnessFlags::DEPRECATED_DEBUG_OUTPUT)
                }
            };
            expr_surface.insert_flag(id, flag);
        }
        for payload in &presentation.exprs.payloads {
            match payload {
                HirExprPayload::TupleLabel(access) => {
                    expr_surface
                        .payloads
                        .insert(access.expr_id, ExprSurfacePayload::TupleLabel(access.label));
                }
                HirExprPayload::Embed(insere) => {
                    expr_surface
                        .payloads
                        .insert(insere.expr, ExprSurfacePayload::InsertPath(insere.path));
                }
                HirExprPayload::TemplateHoles(holes) => {
                    expr_surface
                        .payloads
                        .insert(holes.expr, ExprSurfacePayload::TemplateHoles(holes.clone()));
                }
                HirExprPayload::IntLiteralText(lit) => {
                    expr_surface
                        .payloads
                        .insert(lit.expr, ExprSurfacePayload::IntLiteralText(lit.text));
                }
                HirExprPayload::RouteText(route) => {
                    expr_surface
                        .payloads
                        .insert(route.expr, ExprSurfacePayload::RouteText(route.text));
                }
            }
        }

        let mut reduction_preludes: FxHashMap<HirId, Vec<Vec<HirId>>> = FxHashMap::default();
        for witness in &presentation.reduction_preludes {
            reduction_preludes
                .entry(witness.reduction)
                .or_default()
                .push(witness.locals.clone());
        }
        let loops = LoopWitnesses {
            converted_binders: presentation
                .loops
                .converted_binders
                .iter()
                .map(|record| ((record.expr, record.binder), record.local_stmt))
                .collect(),
            reduction_preludes,
            axis_sugar: presentation
                .loops
                .axis_sugar
                .iter()
                .map(|sugar| (sugar.id, sugar.clone()))
                .collect(),
            scan_binder_conversions: presentation
                .loops
                .scan_binder_conversions
                .iter()
                .map(|binding| (binding.expr, binding.local))
                .collect(),
            range_coordinates: presentation
                .loops
                .range_coordinates
                .iter()
                .map(|witness| (witness.expr, *witness))
                .collect(),
            labeled_coordinates: presentation
                .loops
                .labeled_coordinates
                .iter()
                .map(|witness| ((witness.expr, witness.slot), *witness))
                .collect(),
        };

        let bindings = BindingWitnesses {
            discards: presentation
                .bindings
                .discards
                .iter()
                .map(|binding| (binding.expr_id, binding.clone()))
                .collect(),
            destructures: presentation
                .bindings
                .destructures
                .iter()
                .filter_map(|binding| Some((*binding.stmt_ids.first()?, binding.clone())))
                .collect(),
            function_modifiers: presentation
                .bindings
                .function_modifiers
                .iter()
                .map(|binding| (binding.local, binding.kind))
                .collect(),
        };

        let mut decls = DeclWitnesses {
            def_flags: FxHashMap::default(),
            ordo_enums: presentation
                .decls
                .ordo_enums
                .iter()
                .map(|ordo| (ordo.def_id, ordo.members.clone()))
                .collect(),
            authored_variant_spellings: presentation
                .decls
                .variant_paths
                .iter()
                .map(|path| {
                    let spelling = path
                        .path
                        .iter()
                        .map(|segment| interner.resolve(*segment))
                        .collect::<Vec<_>>()
                        .join(".");
                    (path.def_id, spelling)
                })
                .collect(),
        };
        for &mark in &presentation.decls.marks {
            let (def_id, flag) = match mark {
                HirDefMark::AwaitAssignment(def_id) => (def_id, DefWitnessFlags::AWAIT_ASSIGNMENT),
                HirDefMark::YieldAwait(def_id) => (def_id, DefWitnessFlags::YIELD_AWAIT),
                HirDefMark::CompileTimeLocal(def_id) => {
                    (def_id, DefWitnessFlags::COMPILE_TIME_LOCAL)
                }
                HirDefMark::KernelHead(def_id) => (def_id, DefWitnessFlags::KERNEL_HEAD),
                HirDefMark::AssociatedSize(def_id) => (def_id, DefWitnessFlags::ASSOCIATED_SIZE),
            };
            decls.insert_flag(def_id, flag);
        }

        let authored_type_forms = presentation
            .authored_types
            .iter()
            .map(|authored| (authored.site.clone(), authored.form.clone()))
            .collect();

        Self {
            trivia: TriviaIndex::from_presentation(presentation),
            expr_surface,
            loops,
            bindings,
            decls,
            authored_type_forms,
        }
    }
}

/// Bitflag roles derived from the current [`radix_hir::HirModule`] and installed imports.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModuleDefFlags(u8);

impl ModuleDefFlags {
    /// Struct/enum item of this unit; a `Path` to it in value position re-emits as `ego`.
    pub(crate) const SELF_DEF: Self = Self(1 << 0);
    /// Local or imported union variant; a `Call` to it re-emits via `write_finge_construction`.
    pub(crate) const VARIANT_DEF: Self = Self(1 << 1);
    /// Imported variant whose pattern spelling requires the three-part `ns.Union.VARIANT` form.
    pub(crate) const IMPORTED_VARIANT_UNION_PATH: Self = Self(1 << 2);
    /// Imported variant whose bare terminal name is unambiguous and unshadowed in this module,
    /// so an unwitnessed reference (authored bare, absent from `authored_variant_spellings`)
    /// re-emits bare instead of widening to `ns.VARIANT`.
    pub(crate) const BARE_IMPORTED_VARIANT_SAFE: Self = Self(1 << 3);

    /// Record a role bit in this mask.
    pub(crate) fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    /// Whether every bit in `flag` is set in this mask.
    pub(crate) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

/// Per-call module definition index recomputed at the start of each `generate` call.
#[derive(Debug, Default)]
pub(crate) struct ModuleDefIndex {
    flags: FxHashMap<DefId, ModuleDefFlags>,
    /// `(struct def, field name)` of this unit's static (`fixum`) fields.
    pub(crate) static_fields: FxHashSet<(DefId, Symbol)>,
    /// Local alias definitions and their resolved targets.
    pub(crate) aliases: FxHashMap<DefId, TypeId>,
    /// Ambiguous local variant `DefId` → union-qualified `Union.VARIANT` spelling.
    pub(crate) qualified_local_variants: FxHashMap<DefId, String>,
    /// Unaliased selective import `DefId` → target-locale projected surface name
    /// (installed only when renaming introduces no local name collision).
    pub(crate) selective_def_renames: FxHashMap<DefId, String>,
    /// Unaliased selective type import source symbol → target-locale projected surface name.
    pub(crate) selective_type_renames: FxHashMap<Symbol, String>,
    /// Canonical math prefix keys (`radix_lexer::MATH_PREFIX_KEYS`) whose output surface
    /// spelling is shadowed by a binding in this module.
    pub(crate) shadowed_math_keys: FxHashSet<&'static str>,
}

impl ModuleDefIndex {
    /// Mark a role flag on `def_id`.
    pub(crate) fn mark(&mut self, def_id: DefId, flag: ModuleDefFlags) {
        self.flags.entry(def_id).or_default().insert(flag);
    }

    /// Whether `def_id` is a local struct/enum item (value-position `ego` target).
    pub(crate) fn is_self(&self, def_id: DefId) -> bool {
        self.flags
            .get(&def_id)
            .is_some_and(|bits| bits.contains(ModuleDefFlags::SELF_DEF))
    }

    /// Whether `def_id` is a local or imported union variant.
    pub(crate) fn is_variant(&self, def_id: DefId) -> bool {
        self.flags
            .get(&def_id)
            .is_some_and(|bits| bits.contains(ModuleDefFlags::VARIANT_DEF))
    }

    /// Whether `def_id` is an imported variant requiring the three-part `ns.Union.VARIANT` pattern.
    pub(crate) fn needs_imported_variant_union_path(&self, def_id: DefId) -> bool {
        self.flags
            .get(&def_id)
            .is_some_and(|bits| bits.contains(ModuleDefFlags::IMPORTED_VARIANT_UNION_PATH))
    }

    /// Whether `def_id` is an imported variant whose bare terminal name is unambiguous and
    /// unshadowed in this module.
    pub(crate) fn is_bare_imported_variant_safe(&self, def_id: DefId) -> bool {
        self.flags
            .get(&def_id)
            .is_some_and(|bits| bits.contains(ModuleDefFlags::BARE_IMPORTED_VARIANT_SAFE))
    }
}

/// Scoped render-time state held behind a single `RefCell` on [`crate::FaberCodegen`].
///
/// Kept pure with explicit transitions so a bounded model check can prove:
/// 1. First-error-wins latching (`record_error` never replaces an existing error).
/// 2. Function parameter scope entry/exit never disturbs the recorded error.
/// 3. Presentation/generation reset clears stale state cleanly.
#[derive(Debug, Default)]
pub(crate) struct RenderState {
    /// Enclosing function's formal names, keyed by declaration-order ordinal.
    runtime_parameter_names: FxHashMap<u32, Symbol>,
    /// First type-rendering or slot-ordinal error; `None` means none recorded this call.
    type_emission_error: Option<CodegenError>,
    /// Expression ids inside threaded (lane) bodies whose explicit
    /// `← e ↦ T` form must not collapse to `↤`: lane-independence proof
    /// declines conversion-assign stores it cannot bound, while the
    /// explicit conversion it collapses from is admitted, so collapsing
    /// inside a lane body would emit text that fails re-validation.
    lane_protected_exprs: FxHashSet<HirId>,
}

impl RenderState {
    /// Clear the deferred error slot (used when installing a new presentation).
    pub(crate) fn clear_error(&mut self) {
        self.type_emission_error = None;
    }

    /// Replace the active function's parameter-ordinal map.
    pub(crate) fn set_parameter_names(&mut self, names: FxHashMap<u32, Symbol>) {
        self.runtime_parameter_names = names;
    }

    /// Insert one parameter ordinal mapping (used by focused unit tests).
    #[cfg(test)]
    pub(crate) fn insert_parameter_name(&mut self, ordinal: u32, name: Symbol) {
        self.runtime_parameter_names.insert(ordinal, name);
    }

    /// Clear the active function's parameter-ordinal map on exit or generation start.
    pub(crate) fn clear_parameter_names(&mut self) {
        self.runtime_parameter_names.clear();
    }

    /// Look up the source symbol of a formal parameter by zero-based declaration ordinal.
    pub(crate) fn parameter_name(&self, ordinal: u32) -> Option<Symbol> {
        self.runtime_parameter_names.get(&ordinal).copied()
    }

    /// Latch the first deferred rendering error; later errors are ignored.
    pub(crate) fn record_error(&mut self, error: CodegenError) {
        if self.type_emission_error.is_none() {
            self.type_emission_error = Some(error);
        }
    }

    /// Take and clear the latched rendering error, if any.
    pub(crate) fn take_error(&mut self) -> Option<CodegenError> {
        self.type_emission_error.take()
    }

    /// Replace the set of lane-body expression ids protected from `↤` collapse.
    pub(crate) fn set_lane_protected_exprs(&mut self, exprs: FxHashSet<HirId>) {
        self.lane_protected_exprs = exprs;
    }

    /// Whether `expr_id` sits inside a threaded body and must keep its
    /// explicit conversion spelling instead of collapsing to `↤`.
    pub(crate) fn is_lane_protected(&self, expr_id: HirId) -> bool {
        self.lane_protected_exprs.contains(&expr_id)
    }

    /// Inspect the latched rendering error without consuming it.
    #[cfg(test)]
    pub(crate) fn peek_error(&self) -> Option<&CodegenError> {
        self.type_emission_error.as_ref()
    }
}

#[cfg(test)]
#[path = "state_proof_test.rs"]
mod proof_tests;
