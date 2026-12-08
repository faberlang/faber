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
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_diagnostics::MigrationId;
use radix_hir::{DefId, HirDeprecationTable, HirExpressionKind};
use radix_hir::{HirItem, HirItemKind, HirModule, HirPresentation, HirTypeSite};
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
    pub(crate) imported_library: radix_semantic::scope::ImportedLibraryMembers,
    /// Caller-installed set of Tier-2 HIR normalizers (for example `normalize-kernel-heads`).
    /// Retained across [`Self::generate`] calls.
    pub(crate) normalizers: NormalizerSet,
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
            imported_library: radix_semantic::scope::ImportedLibraryMembers::default(),
            normalizers: NormalizerSet::default(),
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
        imported_library: &radix_semantic::scope::ImportedLibraryMembers,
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
        self.module_defs = self.build_module_def_index(hir, &names, surface);

        let rendered_any_item =
            self.write_module_items(presentation, hir, &names, surface, &mut writer);

        self.write_entry_trivia(
            !rendered_any_item,
            !hir.entry_annotations.is_empty(),
            &mut writer,
        );
        self.write_hir_annotations(&hir.entry_annotations, &names, surface, None, &mut writer);

        self.write_entry_block(hir, presentation, &names, surface, &mut writer);

        self.write_program_end_trivia(!rendered_any_item && hir.entry.is_none(), &mut writer);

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
        index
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
    /// suite still open. Returns whether any item rendered.
    fn write_module_items(
        &self,
        presentation: &HirPresentation,
        hir: &HirModule,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        let mut rendered_any_item = self.write_region(presentation, hir, surface, writer);
        // Test items are flattened by lowering: each carries its enclosing
        // `describe` chain as `suite_path`. Re-open that chain around runs of
        // consecutive tests so suite names survive re-emission.
        let mut open_suites: Vec<Symbol> = Vec::new();
        for (idx, item) in hir.items.iter().enumerate() {
            if is_compiler_injected_item(item) {
                continue;
            }
            let path = item_suite_path(item);
            let keep = shared_prefix_len(&open_suites, path);
            self.close_suites(&mut open_suites, keep, &hir.items[idx..], writer);
            // An item that opens suites owns the leading trivia of the source
            // statement that opened them, so the trivia precedes the outermost
            // new `describe` header.
            self.write_item_trivia(item, !rendered_any_item, writer);
            rendered_any_item = true;
            for suite in &path[keep..] {
                writer.write(surface.keyword(TokenKind::Probandum));
                writer.write(" ");
                self.write_quoted_text(self.interner.resolve(*suite), writer);
                writer.writeln(" {");
                writer.indent();
                open_suites.push(*suite);
                self.write_test_suite_hooks(presentation, &open_suites, names, surface, writer);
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
            // Constants share a separator only when the author left one. Other items
            // keep their canonical blank separator. When the following slot
            // carries leading trivia, the trivia run owns the boundary: this
            // separator would otherwise double the line break the run already
            // reproduces (boundary-newline normalization / idempotency). A
            // following item that leaves the open suites closes them first, so
            // no blank line precedes the closing brace.
            let rest = &hir.items[idx + 1..];
            let next_path = rest
                .iter()
                .find(|next| !is_compiler_injected_item(next))
                .map_or(&[][..], item_suite_path);
            let leaves_suite = shared_prefix_len(&open_suites, next_path) < open_suites.len();
            let next = rest.iter().find(|next| !is_compiler_injected_item(next));
            let grouped_constants = matches!(item.kind, HirItemKind::Constant(_))
                && next.is_some_and(|next| matches!(next.kind, HirItemKind::Constant(_)));
            if !leaves_suite && !self.following_slot_has_trivia(rest) {
                if grouped_constants {
                    if next
                        .is_some_and(|next| self.presentation.trivia.has_blank_line_before(next.id))
                    {
                        writer.newline();
                    }
                } else {
                    writer.newline();
                }
            }
        }
        self.close_suites(&mut open_suites, 0, &[], writer);
        rendered_any_item
    }

    /// Emit the program entry (`incipit`) block: the explicit keyword form when
    /// the source carried one, else the authored top-level statements in place.
    fn write_entry_block(
        &self,
        hir: &HirModule,
        presentation: &HirPresentation,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let Some(entry) = &hir.entry else {
            return;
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
            writer.writeln(" {");
            writer.indented(|writer| {
                self.write_stmts(&entry.statements, names, surface, writer);
                self.write_block_end_trivia(entry, writer);
            });
            writer.writeln("}");
        } else {
            self.write_block(entry, names, surface, writer);
        }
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
    /// Returns `false` without writing when no region is recorded. The next render slot's
    /// trivia controls whether a separate blank line is needed after the declaration.
    fn write_region(
        &self,
        presentation: &HirPresentation,
        hir: &HirModule,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        let Some(region) = &presentation.trivia.region else {
            return false;
        };
        if let Some(trivia) = region
            .anchor
            .as_ref()
            .and_then(|anchor| self.presentation.trivia.for_anchor(anchor))
        {
            write_leading_trivia(crate::trivia::at_file_start(trivia), self.interner, writer);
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
        if !self.following_slot_has_trivia(&hir.items) {
            writer.newline();
        }
        true
    }

    /// Emit item leading trivia before the item (and before its annotations).
    fn write_item_trivia(&self, item: &HirItem, file_start: bool, writer: &mut CodeWriter) {
        let Some(trivia) = self.presentation.trivia.for_hir(item.id) else {
            return;
        };
        self.write_slot_trivia(
            trivia,
            file_start,
            item_has_rendered_annotations(item),
            writer,
        );
    }

    /// Write one trivia slot with its boundary normalization.
    ///
    /// `file_start` drops every leading boundary newline (the first rendered
    /// slot has no preceding construct newline, so all of them are boundary and
    /// canonical output never begins with blank lines). `annotation_follows`
    /// drops the trailing line terminator the annotation re-emitter writes
    /// itself. Together these keep the emit idempotent.
    fn write_slot_trivia(
        &self,
        trivia: &[radix_hir::HirTrivia],
        file_start: bool,
        annotation_follows: bool,
        writer: &mut CodeWriter,
    ) {
        let trivia = if file_start {
            crate::trivia::at_file_start(trivia)
        } else {
            trivia
        };
        let trivia = if annotation_follows {
            crate::trivia::without_following_annotation(trivia)
        } else {
            trivia
        };
        write_leading_trivia(trivia, self.interner, writer);
    }

    /// Whether the next top-level slot carries leading trivia.
    ///
    /// The next slot is the next rendered item, or — after the last item — the
    /// entry's or the program-end's trivia. When it does, the canonical item
    /// separator newline is suppressed so the boundary newline is not emitted
    /// twice (the trivia run's first stored boundary newline is dropped and
    /// covers the item's own line terminator only).
    fn following_slot_has_trivia(&self, remaining: &[HirItem]) -> bool {
        if let Some(next) = remaining
            .iter()
            .find(|item| !is_compiler_injected_item(item))
        {
            return self.presentation.trivia.for_hir(next.id).is_some();
        }
        self.presentation.trivia.entry_trivia().is_some()
            || self.presentation.trivia.program_end_trivia().is_some()
    }

    /// Emit hooks belonging to a suite immediately after its opening brace.
    fn write_test_suite_hooks(
        &self,
        presentation: &HirPresentation,
        suite_path: &[Symbol],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        for hook in presentation
            .test_hooks
            .iter()
            .filter(|hook| hook.suite_path.as_slice() == suite_path)
        {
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
            writer.writeln(" {");
            writer.indented(|writer| {
                self.write_block(&hook.body, names, surface, writer);
                self.write_block_end_trivia(&hook.body, writer);
            });
            writer.writeln("}");
        }
    }

    /// Close open `describe` blocks down to `keep`, innermost first.
    ///
    /// `remaining` starts at the item about to render (empty at end of items)
    /// and decides whether the last closing brace owes a blank separator.
    fn close_suites(
        &self,
        open: &mut Vec<Symbol>,
        keep: usize,
        remaining: &[HirItem],
        writer: &mut CodeWriter,
    ) {
        while open.len() > keep {
            open.pop();
            writer.dedent();
            writer.writeln("}");
            if open.len() == keep && !self.following_slot_has_trivia(remaining) {
                writer.newline();
            }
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
    fn write_program_end_trivia(&self, file_start: bool, writer: &mut CodeWriter) {
        if let Some(trivia) = self.presentation.trivia.program_end_trivia() {
            self.write_slot_trivia(trivia, file_start, false, writer);
        }
    }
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
