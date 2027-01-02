//! Assembly and per-module context for analyzed HIR-to-Faber source emission.
//!
//! `FaberCodegen` borrows the matching type arena and interner, accepts qualified import
//! spellings, and reads HIR plus its presentation sidecar through `generate`. The caller
//! must keep all IDs, symbols, and authored-form witnesses coherent with those arenas:
//! this leaf does not resolve names or repeat semantic analysis. `radix-module` dispatch
//! supplies analyzed input and normalizes presentation witnesses before calling the leaf.
//!
//! Generation installs presentation indexes, gathers names, then writes region, declarations,
//! entry, and program-end trivia in that order. Builtin declarations are not authored output;
//! test suite paths are reconstructed around consecutive test items, with retained hooks
//! restored at each opened suite. Rendering details live in `decl`, `expr`, `stmt`, and
//! `types`, with locale spelling supplied by `surface`.
//!
//! Recovery expressions and legacy context-dependent `Cede` nodes fail before rendering.
//! Authored-type errors are deferred during rendering but prevent returning any output.
//! These checks are not a full HIR/presentation validator. Effects are confined to generator
//! state and an in-memory writer: file writing, reparsing, and external tools belong to callers.

use crate::state::{
    ImportedSpellings, ModuleDefFlags, ModuleDefIndex, NormalizerSet, PresentationIndex,
    RenderState,
};
use crate::surface::KeywordSurface;
use crate::trivia::write_leading_trivia;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::{CodeWriter, CodegenError, FormatStyle};
use radix_diagnostics::DiagnosticArg;
use radix_diagnostics::MigrationId;
use radix_hir::visit::HirVisitor;
use radix_hir::{DefId, HirDeprecationTable, HirExpressionKind};
use radix_hir::{
    HirExpression, HirId, HirItem, HirItemKind, HirModule, HirPresentation, HirTypeSite,
};
use radix_lexer::{Interner, Symbol, TokenKind};
use radix_types::{TypeId, TypeTable};
use std::cell::RefCell;
use std::collections::BTreeSet;

/// Owned Faber source returned after the emitter's rejection checks succeed.
///
/// This carrier is text, not an analyzed module or proof that a second parse/typecheck has
/// succeeded. The caller chooses whether to write it, re-analyze it, or apply line wrapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaberOutput {
    /// Complete emitted text, with construct and trivia newlines supplied by the writers.
    ///
    /// An empty module with no renderable presentation may yield an empty string. This field
    /// adds no frontmatter or unconditional final newline beyond what rendering produced.
    pub code: String,
}

/// Stateful source re-emitter borrowing one module's analyzed type and symbol arenas.
///
/// Construct with [`Self::new`], optionally install import spellings or normalization policy,
/// then call [`Self::generate`] with matching HIR and presentation. Generation replaces the
/// per-call name and presentation indexes, but retains the borrowed arenas, imported spellings,
/// and normalization policy. Reuse is therefore only appropriate for coherent input against
/// those same facts; the generator does not remap IDs between modules.
///
/// Interior mutability supports runtime-name scopes and recording the first type-rendering
/// error through shared render methods. No rendered text escapes on a reported error.
pub struct FaberCodegen<'a> {
    /// Analyzed types; every `TypeId` in HIR, presentation, and import maps uses this arena.
    pub(crate) types: &'a TypeTable,
    /// Matching symbol arena for HIR and presentation; numeric symbol IDs are not portable.
    pub(crate) interner: &'a Interner,
    /// Caller-installed qualified spellings for imported types, values, and union patterns.
    /// Retained across [`Self::generate`] calls.
    pub(crate) imported: ImportedSpellings,
    /// Caller-installed identity provenance for imported library modules, exports, and nominals.
    /// Retained across [`Self::generate`] calls.
    pub(crate) imported_library: radix_types::ImportedLibraryMembers,
    /// Caller-installed set of Tier-2 HIR normalizers (for example `normalize-kernel-heads`).
    /// Retained across [`Self::generate`] calls.
    pub(crate) normalizers: NormalizerSet,
    /// Output surface style policy (`Preserve`, `Canonical`, `Compact`, or `Common`).
    /// Retained across [`Self::generate`] calls.
    pub(crate) format_style: FormatStyle,
    /// Optional wrap width in display columns, matching `--width` / `[format] width`.
    /// `None` leaves emission width-unlimited. Used by `Common` to brace inline
    /// `if … then` lines that would not fit this existing wrap width.
    pub(crate) format_width: Option<usize>,
    /// Per-call presentation witnesses and trivia; replaced wholesale on installation.
    pub(crate) presentation: PresentationIndex,
    /// Per-call module definition roles (self, static fields, local/imported variants).
    pub(crate) module_defs: ModuleDefIndex,
    /// Current unit bindings used to recover source names for runtime Figura leaves.
    /// Populated once per [`Self::generate`] call and read-only during rendering.
    pub(crate) runtime_value_names: FxHashMap<DefId, Symbol>,
    /// Render-time interior-mutable state: active function parameter names and first-error latch.
    pub(crate) render_state: RefCell<RenderState>,
    /// Optional per-module deprecation side table for `regio`, variants, and interface methods.
    pub(crate) deprecations: HirDeprecationTable,
}

impl std::fmt::Debug for FaberCodegen<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The borrowed fact pair (`types`, `interner`) is arena-large and not
        // `Debug`; the emission state below it is what a debug dump needs.
        f.debug_struct("FaberCodegen")
            .field("imported", &self.imported)
            .field("normalizers", &self.normalizers)
            .field("format_style", &self.format_style)
            .field("format_width", &self.format_width)
            .field("render_state", &self.render_state)
            .finish_non_exhaustive()
    }
}

impl<'a> FaberCodegen<'a> {
    /// Borrow a coherent type table and interner for subsequent emission.
    ///
    /// Starts with empty import/name/presentation indexes and kernel-head normalization off.
    /// The caller must later supply HIR and presentation from these same arenas; construction
    /// does not inspect or validate them. No files are read and neither borrowed arena is mutated.
    #[must_use]
    pub fn new(types: &'a TypeTable, interner: &'a Interner) -> Self {
        Self {
            types,
            interner,
            imported: ImportedSpellings::default(),
            imported_library: radix_types::ImportedLibraryMembers::default(),
            normalizers: NormalizerSet::default(),
            format_style: FormatStyle::Preserve,
            format_width: None,
            presentation: PresentationIndex::default(),
            module_defs: ModuleDefIndex::default(),
            runtime_value_names: FxHashMap::default(),
            render_state: RefCell::new(RenderState::default()),
            deprecations: HirDeprecationTable::default(),
        }
    }

    /// Install per-module deprecation facts (`regio`, enum/union variants, interface methods).
    #[must_use]
    pub fn with_deprecations(mut self, deprecations: &HirDeprecationTable) -> Self {
        self.deprecations = deprecations.clone();
        self
    }

    /// Install the import-contract spellings before [`Self::generate`].
    ///
    /// Clones and replaces all three maps; the caller retains its originals. Keys must use
    /// the same [`TypeId`] and [`DefId`] namespaces as the HIR and type arena. Values must be
    /// source spellings valid for the output reader: no escaping or resolution is performed.
    ///
    /// The maps respectively name imported nominal types, value/construction references, and
    /// union-qualified variant patterns (`base.Kind.VARIANT`). Pattern keys also identify
    /// imported variant constructors. Empty maps mean no imported spelling is available;
    /// local-name lookup or synthetic `def_N` fallbacks then apply where needed.
    #[allow(clippy::implicit_hasher)]
    #[must_use]
    pub fn with_imported_spellings(
        mut self,
        imported_type_spellings: &FxHashMap<TypeId, String>,
        imported_def_spellings: &FxHashMap<DefId, String>,
        imported_pattern_spellings: &FxHashMap<DefId, String>,
    ) -> Self {
        self.imported.types.clone_from(imported_type_spellings);
        self.imported.defs.clone_from(imported_def_spellings);
        self.imported
            .patterns
            .clone_from(imported_pattern_spellings);
        self
    }

    /// Install identity-aware provenance for imported library modules, exports,
    /// and nominal types so emission projects `[[library_members]]` spellings
    /// onto the target locale surface.
    #[must_use]
    pub fn with_imported_library_members(
        mut self,
        imported_library: &radix_types::ImportedLibraryMembers,
    ) -> Self {
        self.imported_library.clone_from(imported_library);
        self
    }

    /// Install the set of Tier-2 HIR structural normalizers to apply during re-emission
    /// (for example `MIGRATION_NORMALIZE_KERNEL_HEADS`).
    ///
    /// An empty set preserves all authored surface distinctions. This replaces the normalizer
    /// policy only; no HIR, annotations, or presentation are modified.
    #[must_use]
    pub fn with_normalizers(mut self, normalizers: BTreeSet<MigrationId>) -> Self {
        self.normalizers = NormalizerSet::from_ids(normalizers);
        self
    }

    /// Select the output surface style (`Preserve`, `Canonical`, `Compact`, or `Common`) for re-emission.
    ///
    /// Retained across [`Self::generate`] calls. `Preserve` (the default) retains authored
    /// syntax distinctions; `Canonical` emits whitespace-irrelevant explicit Faber; `Compact`
    /// emits maximum shorthand sugar; `Common` emits the idiomatic middle-ground style.
    #[must_use]
    pub fn with_format_style(mut self, style: FormatStyle) -> Self {
        self.format_style = style;
        self
    }

    /// Select the optional wrap width used when deciding whether a `Common`
    /// inline `if … then` line fits. `None` keeps emission width-unlimited.
    #[must_use]
    pub fn with_format_width(mut self, width: Option<usize>) -> Self {
        self.format_width = width.filter(|width| *width > 0);
        self
    }
}

/// An empty presentation: no owners, no attachments, and a structural program
/// end carrying no trivia.
///
/// Used by callers without presentation data, including hand-built HIR. All authored-form
/// collections are empty and the entry is treated as explicit, so an existing entry retains
/// its keyword wrapper. The zero-valued program-end anchor and default span are placeholders
/// local to this empty sidecar, not source identities. This cannot recover discarded comments,
/// authored type forms, or other syntax distinctions from HIR alone.
#[must_use]
pub fn empty_presentation() -> HirPresentation {
    HirPresentation::empty_explicit_entry()
}

impl FaberCodegen<'_> {
    /// Generate canonical Faber source from analyzed HIR and its presentation.
    ///
    /// `hir` and `presentation` must share identities with the borrowed type table and
    /// interner. Authored-form and import facts must describe this HIR, not an earlier or
    /// independently allocated tree. These coherence requirements are not exhaustively checked.
    /// Pass [`empty_presentation`] only when loss of authored surface facts is acceptable.
    ///
    /// Declaration order is retained, excluding builtin items; consecutive tests regain their
    /// suite wrappers. Leading trivia precedes annotations, entry trivia precedes its header,
    /// and program-end trivia is last. An implicit entry stays unwrapped unless entry metadata
    /// requires a header. Successful output is owned text, not a reparse/typecheck certificate.
    ///
    /// Mutates only generator-local indexes and error state. Pre-render rejection leaves the
    /// previous indexes installed; later calls reinstall presentation after passing those gates.
    ///
    /// # Errors
    ///
    /// Returns [`CodegenError`] for recovery expressions, legacy context-dependent `Cede`,
    /// malformed authored type forms (including witness mismatches), or a type-slot ordinal
    /// exceeding `u32::MAX`. Render-time type errors are recorded, then the first is returned
    /// instead of the buffered source. Other missing names may use synthetic fallback spellings;
    /// this is not a general validation pass for malformed or incompletely analyzed HIR.
    ///
    /// # Panics
    ///
    /// Arena lookups can panic for out-of-range symbols or type IDs. The caller must supply
    /// coherent analyzed facts; in-range IDs from unrelated arenas are not detected.
    pub fn generate(
        &mut self,
        hir: &HirModule,
        presentation: &HirPresentation,
        surface: &impl KeywordSurface,
    ) -> Result<FaberOutput, CodegenError> {
        radix_codegen_shared::reject_hir_errors(hir)?;
        reject_unsupported_legacy_hir(hir)?;
        self.install_presentation(presentation);

        let mut writer = CodeWriter::new();
        let names = self.collect_names(hir, presentation);
        self.runtime_value_names.clone_from(&names);
        self.render_state.borrow_mut().clear_parameter_names();
        self.render_state
            .borrow_mut()
            .set_lane_protected_exprs(lane_protected_exprs_in_program(hir, self.interner));
        self.module_defs = self.build_module_def_index(hir, &names, surface);

        let prev_group = self.write_module_items(presentation, hir, &names, surface, &mut writer);

        let prev_group =
            self.write_entry_block(hir, presentation, prev_group, &names, surface, &mut writer);

        self.write_program_end_trivia(prev_group.is_some(), &mut writer);

        if let Some(error) = self.render_state.borrow_mut().take_error() {
            return Err(error);
        }
        Ok(FaberOutput {
            code: writer.finish(),
        })
    }

    /// Build the per-call module definition index from `hir` and installed import spellings.
    fn build_module_def_index(
        &self,
        hir: &HirModule,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> ModuleDefIndex {
        let mut index = ModuleDefIndex::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(strukt) => {
                    index.mark(item.def_id, ModuleDefFlags::SELF_DEF);
                    for field in strukt.fields.iter().filter(|field| field.is_static()) {
                        index.static_fields.insert((item.def_id, field.name));
                    }
                }
                HirItemKind::TypeAlias(alias) => {
                    index.aliases.insert(item.def_id, alias.ty);
                }
                HirItemKind::Enum(enm) => {
                    index.mark(item.def_id, ModuleDefFlags::SELF_DEF);
                    for variant in &enm.variants {
                        index.mark(variant.def_id, ModuleDefFlags::VARIANT_DEF);
                    }
                }
                _ => {}
            }
        }
        // Imported union variants ride the pattern-spelling contract (its keys
        // are exactly the imported variant def ids). Without them a guard
        // `iace` payload targeting an imported variant re-emits as a bare
        // positional call — not re-parseable, not check-green source.
        for &def_id in self.imported.patterns.keys() {
            index.mark(def_id, ModuleDefFlags::VARIANT_DEF);
        }
        index.qualified_local_variants = self.ambiguous_local_variant_spellings(hir);
        for def_id in self.imported_variants_needing_union_path(hir) {
            index.mark(def_id, ModuleDefFlags::IMPORTED_VARIANT_UNION_PATH);
        }
        self.populate_selective_import_renames(&mut index, hir, names, surface);
        let bound_names = self.collect_bound_names(&index, hir, names);
        let bare_safe = self.bare_safe_imported_variants(&bound_names);
        let shadowed_math = self.shadowed_math_keys(&bound_names, surface);
        drop(bound_names);
        for def_id in bare_safe {
            index.mark(def_id, ModuleDefFlags::BARE_IMPORTED_VARIANT_SAFE);
        }
        index.shadowed_math_keys.extend(shadowed_math);
        index
    }

    /// Collect lexical binding names in scope (excluding dot-accessed struct/interface members)
    /// so emitter ambiguity checks can tell when a bare word or variant name would be shadowed.
    fn collect_bound_names<'b>(
        &'b self,
        index: &'b ModuleDefIndex,
        hir: &HirModule,
        names: &FxHashMap<DefId, Symbol>,
    ) -> handroll::FxHashSet<&'b str> {
        let mut member_only_defs: handroll::FxHashSet<DefId> = handroll::FxHashSet::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(strukt) => {
                    for field in &strukt.fields {
                        member_only_defs.insert(field.def_id);
                    }
                    for method in &strukt.methods {
                        member_only_defs.insert(method.def_id);
                    }
                }
                HirItemKind::Interface(iface) => {
                    for size in &iface.sizes {
                        member_only_defs.insert(size.def_id);
                    }
                    for method in &iface.methods {
                        member_only_defs.insert(method.def_id);
                    }
                }
                HirItemKind::Space(space) => {
                    for axis in &space.axes {
                        member_only_defs.insert(axis.def_id);
                    }
                    for method in &space.methods {
                        member_only_defs.insert(method.def_id);
                    }
                }
                _ => {}
            }
        }
        let mut bound_names: handroll::FxHashSet<&'b str> = names
            .iter()
            .filter(|(def_id, _)| !member_only_defs.contains(def_id))
            .map(|(_, sym)| self.interner.resolve(*sym))
            .collect();
        for renamed in index.selective_def_renames.values() {
            bound_names.insert(renamed.as_str());
        }
        for renamed in index.selective_type_renames.values() {
            bound_names.insert(renamed.as_str());
        }
        for spelling in self
            .imported
            .defs
            .values()
            .chain(self.imported.types.values())
        {
            if let Some(head) = spelling.split('.').next() {
                bound_names.insert(head);
            }
        }
        bound_names
    }

    /// Return imported variants whose bare terminal name (`VARIANT`) is unique across all
    /// imported variants and unshadowed by any lexical binding in this module.
    ///
    /// WHY: Lowering records only qualified variant paths (`ns.VARIANT`, `ns.Union.VARIANT`)
    /// in `presentation.decls.variant_paths`. When an author writes an unambiguous imported
    /// variant bare, `authored_variant_spellings` has no entry for it; re-emitting bare keeps
    /// the authored form and prevents `E0048` variant-path multiset divergence on revalidation.
    fn bare_safe_imported_variants(&self, bound_names: &handroll::FxHashSet<&str>) -> Vec<DefId> {
        let mut counts_by_bare: handroll::FxHashMap<&str, usize> = handroll::FxHashMap::default();
        let mut defs_by_bare: Vec<(DefId, &str)> = Vec::new();
        for (&def_id, pattern_spelling) in &self.imported.patterns {
            let source = self
                .imported
                .defs
                .get(&def_id)
                .map_or(pattern_spelling.as_str(), String::as_str);
            let Some(bare) = source.rsplit('.').next().filter(|s| !s.is_empty()) else {
                continue;
            };
            *counts_by_bare.entry(bare).or_default() += 1;
            defs_by_bare.push((def_id, bare));
        }
        defs_by_bare
            .into_iter()
            .filter(|(_, bare)| {
                counts_by_bare.get(bare).copied().unwrap_or(0) == 1 && !bound_names.contains(bare)
            })
            .map(|(def_id, _)| def_id)
            .collect()
    }

    /// Collect every math prefix word whose output surface spelling collides with a lexical
    /// binding in this module so `--compact` never emits a shadowed prefix word.
    fn shadowed_math_keys(
        &self,
        bound_names: &handroll::FxHashSet<&str>,
        surface: &impl KeywordSurface,
    ) -> Vec<&'static str> {
        let mut shadowed = Vec::new();
        for &canonical in &radix_lexer::MATH_PREFIX_KEYS {
            let localized = surface.intrinsic_surface(canonical);
            let word = localized.as_deref().unwrap_or(canonical);
            if bound_names.contains(word) {
                shadowed.push(canonical);
            }
        }
        shadowed
    }

    /// Compute collision-free target-locale renames for unaliased selective imports.
    ///
    /// When an unaliased selective import (`import from "norma:fs" let { digest_file }`)
    /// projects to a different spelling in `surface` (e.g. `dateiprüfsumme`) and no other
    /// local binding in the module already uses that spelling, rename both the import item
    /// and its local uses. On a name collision, leave local uses intact so `write_import_item`
    /// preserves them with an explicit `as` alias.
    fn populate_selective_import_renames(
        &self,
        index: &mut ModuleDefIndex,
        hir: &HirModule,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) {
        let mut used_names: handroll::FxHashSet<String> = names
            .values()
            .map(|sym| self.interner.resolve(*sym).to_owned())
            .collect();
        for item in &hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if !import.selective {
                continue;
            }
            for imported in &import.items {
                if imported.alias.is_some() {
                    continue;
                }
                let Some(entry) = self
                    .imported_library
                    .namespace_members
                    .get(&(import.path, imported.name))
                else {
                    continue;
                };
                let Some(projected) = surface.library_member_surface(
                    &entry.identity,
                    None,
                    entry.kind,
                    &entry.canonical,
                ) else {
                    continue;
                };
                if projected == self.interner.resolve(imported.name) {
                    continue;
                }
                if used_names.contains(&projected) {
                    continue;
                }
                used_names.insert(projected.clone());
                index
                    .selective_def_renames
                    .insert(imported.def_id, projected.clone());
                if entry.kind == crate::surface::InterfaceMemberKind::Type {
                    index
                        .selective_type_renames
                        .insert(imported.name, projected);
                }
            }
        }
    }

    /// Replace per-call presentation indexes and clear the deferred error before rendering.
    ///
    /// Collections become sets or keyed maps for shared render-method lookup. Repeated keys
    /// overwrite earlier entries; empty destructuring runs are ignored because they cannot
    /// name a first statement. Coherence and uniqueness belong to the presentation producer.
    /// The region and entry layout facts remain on the sidecar passed to assembly helpers.
    fn install_presentation(&mut self, presentation: &HirPresentation) {
        self.render_state.borrow_mut().clear_error();
        self.presentation = PresentationIndex::from_presentation(presentation, self.interner);
    }

    /// Emit the `regio` header, then the top-level items — re-opening the
    /// `describe` chain around each run of consecutive tests — and close every
    /// suite still open. Returns the grouping class of the final rendered slot.
    fn write_module_items(
        &self,
        presentation: &HirPresentation,
        hir: &HirModule,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> Option<TopLevelGroup> {
        let mut prev_group = self.write_region(presentation, surface, writer);
        let mut rendered_any = prev_group.is_some();
        // Test items are flattened by lowering: each carries its enclosing
        // `describe` chain as `suite_path`. Re-open that chain around runs of
        // consecutive tests so suite names survive re-emission.
        let mut open_suites: Vec<Symbol> = Vec::new();
        for item in &hir.items {
            if is_compiler_injected_item(item) {
                continue;
            }
            let path = item_suite_path(item);
            let keep = shared_prefix_len(&open_suites, path);
            if open_suites.len() > keep {
                Self::close_suites(&mut open_suites, keep, writer);
                prev_group = Some(TopLevelGroup::Standalone);
            }
            let opens_suite = keep < path.len();
            let curr_group = if opens_suite {
                TopLevelGroup::Standalone
            } else {
                item_top_level_group(item)
            };
            let file_start = !rendered_any && open_suites.is_empty();
            // An item that opens suites owns the leading trivia of the source
            // statement that opened them, so the trivia precedes the outermost
            // new `describe` header.
            self.write_top_level_separator_and_trivia(
                item,
                prev_group,
                curr_group,
                file_start,
                !opens_suite && item_has_rendered_annotations(item),
                writer,
            );
            rendered_any = true;
            if opens_suite {
                for suite in &path[keep..] {
                    writer.write(surface.keyword(TokenKind::Probandum));
                    writer.write(" ");
                    self.write_quoted_text(self.interner.resolve(*suite), writer);
                    writer.writeln(" {");
                    writer.indent();
                    open_suites.push(*suite);
                    let wrote_hooks = self.write_test_suite_hooks(
                        presentation,
                        &open_suites,
                        names,
                        surface,
                        writer,
                    );
                    if wrote_hooks {
                        writer.newline();
                    }
                }
            }
            if let HirItemKind::Function(function) = &item.kind
                && let Some(boundary) = function.test.as_ref().and_then(|test| test.case_body)
                && let Some(body) = function.body.as_ref()
                && let (Ok(start), Ok(end)) = (
                    usize::try_from(boundary.start),
                    usize::try_from(boundary.end),
                )
                && let Some(case_statements) = body.statements.get(start..end)
            {
                let mut authored_item = item.clone();
                if let HirItemKind::Function(authored_function) = &mut authored_item.kind
                    && let Some(authored_body) = &mut authored_function.body
                {
                    authored_body.statements = case_statements.to_vec();
                    self.generate_item(&authored_item, names, surface, writer);
                } else {
                    self.generate_item(item, names, surface, writer);
                }
            } else {
                self.generate_item(item, names, surface, writer);
            }
            prev_group = Some(item_top_level_group(item));
        }
        if !open_suites.is_empty() {
            Self::close_suites(&mut open_suites, 0, writer);
            prev_group = Some(TopLevelGroup::Standalone);
        }
        prev_group
    }

    /// Emit the program entry (`incipit`) block: the explicit keyword form when
    /// the source carried one, else the authored top-level statements in place.
    fn write_entry_block(
        &self,
        hir: &HirModule,
        presentation: &HirPresentation,
        prev_group: Option<TopLevelGroup>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> Option<TopLevelGroup> {
        let Some(entry) = &hir.entry else {
            return prev_group;
        };
        // Fidelity: an implicit entry (top-level statements with no
        // `incipit` keyword) re-emits in place. Wrapping it in an explicit
        // block changes the source form and can outlaw top-level-only
        // statements (template strings are TLA-only inside blocks).
        let explicit_entry = presentation.trivia.entry.is_explicit()
            || hir.entry_is_async
            || hir.entry_args_name.is_some()
            || entry.expr.is_some()
            || !hir.entry_annotations.is_empty();
        if explicit_entry {
            if prev_group.is_some() {
                writer.newline();
            }
            self.write_entry_trivia(
                prev_group.is_none(),
                !hir.entry_annotations.is_empty(),
                writer,
            );
            self.write_hir_annotations(&hir.entry_annotations, names, surface, None, writer);
            writer.write(surface.keyword(TokenKind::Incipit));
            if let Some(args) = hir.entry_args_name {
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Argumenta));
                writer.write(" ");
                writer.write(&self.symbol_to_string(args));
            }
            if hir.entry_is_async {
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Fiet));
            }
            // The entry block's tail expression is the authored `exitus`
            // value (lowering stores it there). It re-emits in the header,
            // never as a trailing body statement.
            if let Some(exit) = &entry.expr {
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Exitus));
                writer.write(" ");
                self.write_expr(exit, names, surface, writer);
            }
            let has_cli_annotation = hir.entry_annotations.iter().any(|ann| {
                radix_syntax::AnnotationFamily::from_symbol(ann.family, self.interner)
                    == Some(radix_syntax::AnnotationFamily::Cli)
            });
            let entry_end_trivia = entry
                .end
                .as_ref()
                .is_some_and(|end| self.presentation.trivia.for_anchor(&end.id).is_some());
            if self.format_style.is_canonical()
                && has_cli_annotation
                && !entry_end_trivia
                && self.empty_block_shape(entry, 0, false) == crate::stmt::EmptyBlockShape::Empty
            {
                writer.write(" {}");
            } else {
                self.write_braced_block_from(entry, 0, false, true, names, surface, writer);
            }
            writer.newline();
            Some(TopLevelGroup::Standalone)
        } else if !entry.statements.is_empty() || entry.expr.is_some() {
            if prev_group.is_some() {
                writer.newline();
            }
            self.write_block_with_file_start(entry, prev_group.is_none(), names, surface, writer);
            Some(TopLevelGroup::Standalone)
        } else {
            prev_group
        }
    }

    /// Whether `expr_id` sits inside a threaded (lane) body, where an explicit
    /// `← e ↦ T` conversion must not collapse to `↤` (see [`RenderState`]).
    pub(super) fn is_lane_protected(&self, expr_id: HirId) -> bool {
        self.render_state.borrow().is_lane_protected(expr_id)
    }

    /// Record the first deferred rendering error and return an internal `<error>` placeholder.
    ///
    /// Later errors do not replace the first. The placeholder keeps infallible text helpers
    /// composable, but `generate` discards their entire buffer when the error slot is occupied.
    pub(super) fn record_type_emission_error(&self, error: CodegenError) -> String {
        self.render_state.borrow_mut().record_error(error);
        "<error>".to_owned()
    }

    /// Render a type at its authored occurrence site, recording the first
    /// malformed-form error (surfaced at the end of [`Self::generate`]) rather
    /// than aborting the item that contains it.
    pub(super) fn render_type_at(
        &self,
        site: &HirTypeSite,
        ty: TypeId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        self.type_to_faber_at(site, ty, names, surface)
            .unwrap_or_else(|error| self.record_type_emission_error(error))
    }

    /// u32 ordinal for an enumerated type slot. A count beyond `u32::MAX`
    /// cannot render canonically, so it records the emission error (surfaces
    /// at the end of `generate`) and yields a placeholder ordinal instead of
    /// panicking mid-emission.
    pub(super) fn slot_ordinal(&self, index: usize, what: &str) -> u32 {
        u32::try_from(index).unwrap_or_else(|_| {
            self.record_type_emission_error(CodegenError {
                message: format!("{what} exceeds u32::MAX"),
                args: vec![DiagnosticArg::new("issue", "slot_ordinal_exceeds_u32")],
            });
            u32::MAX
        })
    }

    /// Emit the sidecar's optional `regio NAME` declaration and leading trivia first.
    ///
    /// Returns `Some(TopLevelGroup::Standalone)` when a region rendered, or `None` when absent.
    fn write_region(
        &self,
        presentation: &HirPresentation,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> Option<TopLevelGroup> {
        let region = presentation.trivia.region.as_ref()?;
        let has_annotations =
            !self.deprecations.module_policies.is_empty() || self.deprecations.module.is_some();
        if let Some(trivia) = region
            .anchor
            .as_ref()
            .and_then(|anchor| self.presentation.trivia.for_anchor(anchor))
        {
            self.write_slot_trivia(trivia, true, has_annotations, writer);
        }
        for policy in &self.deprecations.module_policies {
            self.write_hir_diagnostic_directive(policy, surface, writer);
        }
        if let Some(deprecation) = &self.deprecations.module {
            self.write_hir_deprecation(deprecation, surface, writer);
        }
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Regio));
        writer.write(" ");
        writer.writeln(&self.symbol_to_string(region.name));
        Some(TopLevelGroup::Standalone)
    }

    /// Emit the canonical vertical separator and leading trivia before a top-level item.
    ///
    /// Consecutive same-kind single-line items (`import`, `type`, `const`) stay tight unless
    /// the author left a blank line or the item carries a leading comment. Distinct kinds,
    /// braced items, and any comment following prior code always get one blank line above them.
    fn write_top_level_separator_and_trivia(
        &self,
        item: &HirItem,
        prev_group: Option<TopLevelGroup>,
        curr_group: TopLevelGroup,
        file_start: bool,
        annotation_follows: bool,
        writer: &mut CodeWriter,
    ) {
        if let Some(trivia) = self.presentation.trivia.for_hir(item.id) {
            if prev_group.is_some() {
                writer.newline();
            }
            self.write_slot_trivia(trivia, file_start, annotation_follows, writer);
            return;
        }
        let Some(prev) = prev_group else {
            return;
        };
        if same_tight_group(prev, curr_group) {
            if self.presentation.trivia.has_blank_line_before(item.id) {
                writer.newline();
            }
        } else {
            writer.newline();
        }
    }

    /// Write one top-level trivia slot with canonical boundary normalization.
    ///
    /// At `file_start`, leading newlines are dropped while at most one authored blank line
    /// after a file-header comment block survives (with annotation-line termination stripped
    /// first when an annotation follows). After prior code or at suite start, leading and
    /// trailing blank lines around comments are trimmed so the caller owns the single blank
    /// line above the comment and the comment stays attached to the construct below it.
    fn write_slot_trivia(
        &self,
        trivia: &[radix_hir::HirTrivia],
        file_start: bool,
        annotation_follows: bool,
        writer: &mut CodeWriter,
    ) {
        let trivia = if file_start {
            let trivia = crate::trivia::at_file_start(trivia);
            if annotation_follows {
                crate::trivia::without_following_annotation(trivia)
            } else {
                trivia
            }
        } else {
            crate::trivia::trim_boundary_newlines(trivia, true, true)
        };
        if !trivia.is_empty() {
            write_leading_trivia(trivia, self.interner, writer);
        }
    }

    /// Emit hooks belonging to a suite immediately after its opening brace.
    /// Returns whether any hook rendered.
    fn write_test_suite_hooks(
        &self,
        presentation: &HirPresentation,
        suite_path: &[Symbol],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        let mut wrote_any = false;
        for hook in presentation
            .test_hooks
            .iter()
            .filter(|hook| hook.suite_path.as_slice() == suite_path)
        {
            if wrote_any {
                writer.newline();
            }
            writer.write(surface.keyword(match hook.kind {
                radix_hir::HirTestHookKind::Setup => TokenKind::Praepara,
                radix_hir::HirTestHookKind::SetupAsync => TokenKind::Praeparabit,
                radix_hir::HirTestHookKind::Teardown => TokenKind::Postpara,
                radix_hir::HirTestHookKind::TeardownAsync => TokenKind::Postparabit,
            }));
            if hook.all {
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Omnia));
            }
            self.write_braced_block_from(&hook.body, 0, true, true, names, surface, writer);
            writer.newline();
            wrote_any = true;
        }
        wrote_any
    }

    /// Close open `describe` blocks down to `keep`, innermost first.
    fn close_suites(open: &mut Vec<Symbol>, keep: usize, writer: &mut CodeWriter) {
        while open.len() > keep {
            open.pop();
            writer.dedent();
            writer.writeln("}");
        }
    }

    /// Emit entry (`incipit`) leading trivia before the entry keyword.
    fn write_entry_trivia(&self, file_start: bool, has_annotations: bool, writer: &mut CodeWriter) {
        let Some(trivia) = self.presentation.trivia.entry_trivia() else {
            return;
        };
        self.write_slot_trivia(trivia, file_start, has_annotations, writer);
    }

    /// Emit program-end trivia before EOF.
    fn write_program_end_trivia(&self, follows_code: bool, writer: &mut CodeWriter) {
        let Some(trivia) = self.presentation.trivia.program_end_trivia() else {
            return;
        };
        if follows_code {
            writer.newline();
        }
        let trimmed = crate::trivia::trim_boundary_newlines(trivia, true, true);
        if !trimmed.is_empty() {
            write_leading_trivia(trimmed, self.interner, writer);
        }
    }
}

/// Vertical-grouping class for top-level declarations.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TopLevelGroup {
    Import,
    TypeAlias,
    Constant,
    /// Multi-line or braced declarations (`region`, `fn`, `class`, `union`,
    /// `enum`, `interface`, `schema`, `describe`, `test`, `main`) that never
    /// group tightly with neighboring declarations.
    Standalone,
}

fn item_top_level_group(item: &HirItem) -> TopLevelGroup {
    match &item.kind {
        HirItemKind::Import(_) => TopLevelGroup::Import,
        HirItemKind::TypeAlias(_) => TopLevelGroup::TypeAlias,
        HirItemKind::Constant(_) => TopLevelGroup::Constant,
        HirItemKind::Function(_)
        | HirItemKind::Struct(_)
        | HirItemKind::Enum(_)
        | HirItemKind::Interface(_)
        | HirItemKind::Schema(_)
        | HirItemKind::Space(_) => TopLevelGroup::Standalone,
    }
}

fn same_tight_group(prev: TopLevelGroup, next: TopLevelGroup) -> bool {
    prev != TopLevelGroup::Standalone && prev == next
}

/// Compiler-injected items (builtins allocated via `fresh_builtin_def_id`) must
/// not be re-emitted — they are not present in user source.
///
/// Builtin [`DefId`]s occupy the range `[1, USER_DEF_ID_BASE)`; user [`DefId`]s start
/// at `USER_DEF_ID_BASE`. The range check is structural and covers every
/// builtin allocated through the standard mechanism, regardless of its name.
fn is_compiler_injected_item(item: &HirItem) -> bool {
    item.def_id.is_builtin()
        || matches!(
            &item.kind,
            HirItemKind::Function(func) if func.field_walk_instance
        )
}

/// The `describe` chain lowering recorded for a test item (empty otherwise).
fn item_suite_path(item: &HirItem) -> &[Symbol] {
    match &item.kind {
        HirItemKind::Function(func) => func.test.as_ref().map_or(&[][..], |test| &test.suite_path),
        _ => &[],
    }
}

/// Number of suite names shared from the outermost suite inward, bounded by both paths.
/// Comparing symbols requires the two paths to use the same interner.
fn shared_prefix_len(open: &[Symbol], path: &[Symbol]) -> usize {
    open.iter().zip(path).take_while(|(a, b)| a == b).count()
}

/// Whether `generate_item` will re-emit the item's annotation sequence.
///
/// Item trivia drops its trailing annotation-line terminator when the shared
/// envelope carries annotations (see `trivia::without_following_annotation`).
fn item_has_rendered_annotations(item: &HirItem) -> bool {
    !item.annotations.is_empty()
}

/// Reject HIR programs containing legacy unsupported nodes before emission.
///
/// Generic `Cede` is rejected here. Source `cede` must lower to the
/// distinct `Yield` HIR node; await forms must lower to `ReturnAwait`, `Await`, or
/// await-local metadata. Re-emitting generic `Cede` would revive the old
/// context-dependent await/yield ambiguity.
fn reject_unsupported_legacy_hir(hir: &HirModule) -> Result<(), CodegenError> {
    if let Some((issue, message, span)) = find_unsupported_legacy_expr_in_program(hir) {
        // Error, not a refusal: retired legacy cede HIR must never reach codegen.
        return Err(CodegenError {
            message: format!("cannot emit {message} at span {}..{}", span.start, span.end),
            args: vec![DiagnosticArg::new("issue", issue)],
        });
    }
    Ok(())
}

/// Find the first unsupported legacy expression in shared HIR visitor order, or `None`.
fn find_unsupported_legacy_expr_in_program(
    hir: &HirModule,
) -> Option<(&'static str, &'static str, radix_lexer::Span)> {
    let mut finder = UnsupportedLegacyExprFinder::default();
    radix_hir::visit::HirVisitor::visit_program(&mut finder, hir);
    finder.found
}

/// Read-only rejection scan retaining one issue, description, and original byte span.
#[derive(Default)]
struct UnsupportedLegacyExprFinder {
    /// `None` until a legacy expression is found; subsequent expression visits stop recursing.
    found: Option<(&'static str, &'static str, radix_lexer::Span)>,
}

/// Collect ids of expressions inside threaded (lane) bodies and pure AIR functions.
///
/// Lane-independence proof admits an explicit `place ← value ↦ T` store in a
/// lane body but declines the conversion-assign spelling `place ↤ value`
/// (unproved conversion effect, apart from narrow exemptions). Likewise, AIR
/// purity (`E1583`) rejects `ConversionAssign` (`↤`) inside `@ radix` / `@ faber`
/// functions with `lane = "air"` while admitting `let T v ← s ↦ T ⊥ 0`.
/// The emitter's non-preserve collapse would therefore emit bodies that fail
/// re-validation, so [`FaberCodegen::generate`] marks every expression id under
/// a threaded `for`, lockstep walk, reduction, scan body, or AIR-lane
/// function/method and the collapse sites skip those ids. Marking is conservative:
/// a body under an ordered directive is protected too, which only keeps the
/// explicit spelling.
fn lane_protected_exprs_in_program(hir: &HirModule, interner: &Interner) -> FxHashSet<HirId> {
    let mut collector = LaneProtectedExprCollector {
        interner,
        depth: 0,
        protected: FxHashSet::default(),
    };
    radix_hir::visit::HirVisitor::visit_program(&mut collector, hir);
    collector.protected
}

/// Whether any annotation selects the pure AIR lane (`@ radix` or `@ faber` with `lane = "air"`).
fn has_air_lane_annotation(annotations: &[radix_hir::HirAnnotation], interner: &Interner) -> bool {
    annotations.iter().any(|ann| {
        if !radix_syntax::AnnotationFamily::from_symbol(ann.family, interner)
            .is_some_and(radix_syntax::AnnotationFamily::is_faber_or_radix)
        {
            return false;
        }
        let field_is_air = ann.fields.iter().any(|field| {
            radix_syntax::AnnotationFieldKey::from_symbol(field.name, interner)
                == Some(radix_syntax::AnnotationFieldKey::Lane)
                && matches!(
                    field.value,
                    radix_hir::HirAnnotationValue::String(sym)
                        if interner.resolve(sym) == "air"
                )
        });
        if field_is_air {
            return true;
        }
        matches!(
            ann.raw_args.as_slice(),
            [dir, val]
                if matches!(dir.kind, TokenKind::Ident(d) if interner.resolve(d) == "lane")
                    && matches!(val.kind, TokenKind::String(v) if interner.resolve(v) == "air")
        )
    })
}

/// Threaded-body and AIR-lane tracker for [`lane_protected_exprs_in_program`].
struct LaneProtectedExprCollector<'a> {
    /// Interner matching `hir`, used to recognize AIR-lane annotations.
    interner: &'a Interner,
    /// Nesting depth of protected bodies around the cursor.
    depth: usize,
    /// Every expression id visited at positive depth.
    protected: FxHashSet<HirId>,
}

impl LaneProtectedExprCollector<'_> {
    /// Visit `body` (and reduction `prelude` statements) at one deeper lane depth.
    fn visit_lane_body(&mut self, prelude: &[radix_hir::HirStatement], body: &radix_hir::HirBlock) {
        self.depth += 1;
        for stmt in prelude {
            self.visit_stmt(stmt);
        }
        self.visit_block(body);
        self.depth -= 1;
    }
}

impl radix_hir::visit::HirVisitor for LaneProtectedExprCollector<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if matches!(&item.kind, HirItemKind::Function(_))
            && has_air_lane_annotation(&item.annotations, self.interner)
        {
            self.depth += 1;
            radix_hir::visit::walk_item(self, item);
            self.depth -= 1;
            return;
        }
        radix_hir::visit::walk_item(self, item);
    }

    fn visit_method(&mut self, method: &radix_hir::HirMethod) {
        if has_air_lane_annotation(&method.annotations, self.interner) {
            self.depth += 1;
            radix_hir::visit::walk_method(self, method);
            self.depth -= 1;
            return;
        }
        radix_hir::visit::walk_method(self, method);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.depth > 0 {
            self.protected.insert(expr.id);
        }
        match &expr.kind {
            HirExpressionKind::For {
                filum: Some(_),
                iter,
                guard,
                filter,
                body,
                ..
            } => {
                self.visit_expr(iter);
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.visit_lane_body(&[], body);
            }
            HirExpressionKind::ForLockstep {
                thread: Some(_),
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.visit_lane_body(&[], body);
            }
            HirExpressionKind::Reduction {
                filum: Some(_),
                source,
                lockstep,
                group,
                filter,
                body,
                identity,
                prelude,
                ..
            } => {
                self.visit_expr(source);
                for extra in lockstep {
                    self.visit_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.depth += 1;
                for stmt in prelude {
                    self.visit_stmt(stmt);
                }
                if let Some(body) = body {
                    self.visit_block(body);
                }
                self.depth -= 1;
                if let Some(identity) = identity {
                    self.visit_expr(identity);
                }
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                self.visit_expr(source);
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                self.visit_lane_body(&[], body);
            }
            _ => radix_hir::visit::walk_expr(self, expr),
        }
    }
}

impl radix_hir::visit::HirVisitor for UnsupportedLegacyExprFinder {
    /// Keep the first failure so output rejection is stable in traversal order.
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        if self.found.is_some() {
            return;
        }
        match expr.kind {
            HirExpressionKind::LegacySuspend(_) => {
                self.found = Some((
                    "legacy_cede_reached_faber_codegen",
                    "legacy context-dependent cede HIR; source cede must lower to Yield and await forms must lower to distinct await operations",
                    expr.span,
                ));
            }
            _ => radix_hir::visit::walk_expr(self, expr),
        }
    }
}

#[cfg(test)]
#[path = "module_test.rs"]
mod tests;

#[cfg(test)]
#[path = "module_proof_test.rs"]
mod proof_tests;
