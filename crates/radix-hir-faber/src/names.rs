//! Source-name recovery from resolved HIR identities for Faber re-emission.
//!
//! `collect_names` visits definitions in one module and returns a `DefId`-to-`Symbol` map.
//! Symbols must be resolved with the same interner as the HIR. Imported spellings arrive
//! separately on `FaberCodegen`; ambiguity helpers select local or imported variant IDs
//! needing qualification, while `pattern` and `expr` choose the final printed path.
//!
//! This is not name resolution or identifier sanitization. Missing names become synthetic
//! `def_N` spellings without a diagnostic, and builtin type identities are recognized only
//! after checking the builtin ID range. No filesystem access or external tools are involved.
//! Semantic analysis owns binding validity; `module` assembles these lookups before rendering.

use handroll::FxHashMap;
use radix_hir::visit::HirVisitor;
use radix_hir::{DefId, HirItemKind, HirModule, HirPresentation};
use radix_lexer::Symbol;

impl super::FaberCodegen<'_> {
    /// Conversation-family identity of a compiler-owned frame struct.
    ///
    /// Builtin frame structs project through the output locale, unlike user nominals.
    /// Returns `None` for a non-builtin ID, an absent name, or a name not recognized by
    /// `FrameFamily::from_latin`; a coincidentally named user struct never qualifies.
    pub(super) fn builtin_frame_family(
        &self,
        def_id: DefId,
        names: &FxHashMap<DefId, Symbol>,
    ) -> Option<crate::surface::FrameFamily> {
        if !def_id.is_builtin() {
            return None;
        }
        let sym = names.get(&def_id)?;
        crate::surface::FrameFamily::from_latin(self.interner.resolve(*sym))
    }

    /// Identity of a compiler-owned built-in fault-family union.
    ///
    /// The en pack re-spells two families, so fault type and variant paths must
    /// project through the output pack just like other localized builtin types.
    /// User definitions with a coincidentally matching name retain their spelling.
    pub(super) fn builtin_fault_family(
        &self,
        def_id: DefId,
        names: &FxHashMap<DefId, Symbol>,
    ) -> Option<crate::surface::TypeBindingKind> {
        if !def_id.is_builtin() {
            return None;
        }
        let sym = names.get(&def_id)?;
        let name = self.interner.resolve(*sym);
        radix_types::FaultFamilyKind::ALL
            .into_iter()
            .find(|kind| kind.latin() == name)
            .map(crate::surface::TypeBindingKind::FaultFamily)
    }

    /// Project a captured qualified fault-variant path through the output locale.
    ///
    /// Presentation paths contain canonical Latin heads after parsing. Only a
    /// head backed by a builtin fault-family identity is rewritten; all other
    /// variant paths remain as authored.
    pub(super) fn localize_fault_variant_path(
        &self,
        spelling: &str,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl crate::surface::KeywordSurface,
    ) -> Option<String> {
        let (head, tail) = spelling.split_once('.')?;
        let (def_id, _) = names
            .iter()
            .find(|(def_id, sym)| def_id.is_builtin() && self.interner.resolve(**sym) == head)?;
        let binding = self.builtin_fault_family(*def_id, names)?;
        Some(format!("{}.{}", surface.type_surface(binding), tail))
    }

    /// Carrier identity of the compiler-owned `erratum` genus.
    ///
    /// WHY: `erratum` is a compiler-owned builtin genus, so its type head
    /// projects through the target pack (`error` in en, `erratum` in la).
    /// Re-emitting the Latin definition name would produce a spelling the
    /// target pack rejects (`PARSE040 wrong_locale_type`). The `is_builtin()`
    /// guard keeps a user genus that happens to be named `erratum` on its own
    /// spelling.
    pub(super) fn builtin_erratum_carrier(
        &self,
        def_id: DefId,
        names: &FxHashMap<DefId, Symbol>,
    ) -> Option<crate::surface::TypeBindingKind> {
        if !def_id.is_builtin() {
            return None;
        }
        let sym = names.get(&def_id)?;
        (self.interner.resolve(*sym) == "erratum")
            .then_some(crate::surface::TypeBindingKind::Erratum)
    }

    /// Return the printable spelling for an already-resolved definition.
    ///
    /// A collected symbol is copied through this generator's interner. A missing entry
    /// returns `def_N`, where `N` is the numeric ID, without a diagnostic. That fallback
    /// exposes incomplete name data; it is not evidence that the output will re-resolve.
    pub(super) fn name_for_def(&self, def_id: DefId, names: &FxHashMap<DefId, Symbol>) -> String {
        names.get(&def_id).map_or_else(
            || missing_def_spelling(def_id),
            |sym| self.symbol_to_string(*sym),
        )
    }

    /// Resolve the emitted spelling for a local or imported union/enum variant reference.
    ///
    /// Precedence:
    /// 1. Authored qualified path witness (`authored_variant_spellings`), projecting builtin
    ///    fault-family heads through `surface`.
    /// 2. Ambiguous local variant qualifier (`Union.VARIANT`).
    /// 3. Unambiguous bare imported variant terminal name (`VARIANT`) when the source wrote
    ///    it bare (no qualified witness recorded) and it is safe in this module.
    /// 4. Required three-part imported union path (`ns.Union.VARIANT`) in pattern position.
    /// 5. Installed imported or local definition spelling (`name_for_def_imported`).
    pub(super) fn resolve_variant_spelling_for(
        &self,
        def_id: DefId,
        is_pattern: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl crate::surface::KeywordSurface,
    ) -> String {
        self.presentation
            .decls
            .authored_variant_spellings
            .get(&def_id)
            .and_then(|spelling| {
                self.localize_fault_variant_path(spelling, names, surface)
                    .or_else(|| Some(spelling.clone()))
            })
            .or_else(|| {
                self.module_defs
                    .qualified_local_variants
                    .get(&def_id)
                    .cloned()
            })
            .or_else(|| {
                self.module_defs
                    .is_bare_imported_variant_safe(def_id)
                    .then(|| {
                        self.bare_imported_variant_spelling(def_id)
                            .map(str::to_owned)
                    })
                    .flatten()
            })
            .or_else(|| {
                (is_pattern && self.module_defs.needs_imported_variant_union_path(def_id))
                    .then(|| {
                        self.imported
                            .patterns
                            .get(&def_id)
                            .cloned()
                            .unwrap_or_default()
                    })
                    .filter(|spelling| !spelling.is_empty())
            })
            .unwrap_or_else(|| self.name_for_def_imported(def_id, names))
    }

    /// Bare terminal variant name (`VARIANT`) extracted from the target-projected imported
    /// spelling for `def_id`.
    fn bare_imported_variant_spelling(&self, def_id: DefId) -> Option<&str> {
        let spelling = self
            .imported
            .defs
            .get(&def_id)
            .or_else(|| self.imported.patterns.get(&def_id))?;
        spelling.rsplit('.').next().filter(|s| !s.is_empty())
    }

    /// Spelling for a resolved reference that may be imported: imported
    /// nominals and union variants carry their qualified source spelling
    /// (`base.Vector3`, `manifestum.Cognita`) from the import contract, since
    /// their `DefId` may have no local name-table entry. An installed imported spelling
    /// wins even if the local map has an entry; otherwise `name_for_def` supplies the name
    /// or synthetic fallback. No lookup is performed outside these in-memory maps.
    pub(super) fn name_for_def_imported(
        &self,
        def_id: DefId,
        names: &FxHashMap<DefId, Symbol>,
    ) -> String {
        if let Some(renamed) = self.module_defs.selective_def_renames.get(&def_id) {
            return renamed.clone();
        }
        self.imported
            .defs
            .get(&def_id)
            .cloned()
            .unwrap_or_else(|| self.name_for_def(def_id, names))
    }

    /// Project a top-level exported member of `namespace` (module binding or
    /// selective import path) into `surface`'s `[[library_members]]` spelling.
    pub(super) fn project_namespace_member(
        &self,
        namespace: Symbol,
        member: Symbol,
        surface: &impl crate::surface::KeywordSurface,
    ) -> Option<String> {
        let entry = self
            .imported_library
            .namespace_members
            .get(&(namespace, member))?;
        surface.library_member_surface(&entry.identity, None, entry.kind, &entry.canonical)
    }

    /// Project `receiver.member` when `receiver` is a `Path` to an imported module binding.
    pub(super) fn project_module_receiver_member(
        &self,
        receiver: &radix_hir::HirExpression,
        member: Symbol,
        surface: &impl crate::surface::KeywordSurface,
    ) -> Option<String> {
        let radix_hir::HirExpressionKind::Path(def_id) = &receiver.kind else {
            return None;
        };
        let &namespace = self.imported_library.module_bindings.get(def_id)?;
        self.project_namespace_member(namespace, member, surface)
    }

    /// Project a method call on an imported library struct/interface/enum receiver.
    pub(super) fn project_nominal_method(
        &self,
        receiver: &radix_hir::HirExpression,
        member: Symbol,
        surface: &impl crate::surface::KeywordSurface,
    ) -> Option<String> {
        let mut ty = receiver.ty?;
        let def_id = loop {
            match self.types.get(ty) {
                radix_types::Type::Ref(_, inner)
                | radix_types::Type::Option(inner)
                | radix_types::Type::Alias(_, inner) => ty = *inner,
                radix_types::Type::Applied(base, _) => ty = *base,
                radix_types::Type::Struct(def_id)
                | radix_types::Type::Interface(def_id)
                | radix_types::Type::Enum(def_id) => break *def_id,
                _ => return None,
            }
        };
        let (identity, owner_canonical) = self.imported_library.nominal_owners.get(&def_id)?;
        surface.library_member_surface(
            identity,
            Some(owner_canonical),
            crate::surface::InterfaceMemberKind::Method,
            self.interner.resolve(member),
        )
    }

    /// Project a top-level imported nominal type name through `surface`.
    pub(super) fn project_nominal_type(
        &self,
        def_id: DefId,
        surface: &impl crate::surface::KeywordSurface,
    ) -> Option<String> {
        let (identity, canonical) = self.imported_library.nominal_owners.get(&def_id)?;
        surface.library_member_surface(
            identity,
            None,
            crate::surface::InterfaceMemberKind::Type,
            canonical,
        )
    }

    /// Render an authored named or imported-alias type path, projecting the
    /// imported library member segment into `surface` when applicable.
    pub(super) fn render_imported_type_path(
        &self,
        def_id: Option<DefId>,
        path: &[Symbol],
        surface: &impl crate::surface::KeywordSurface,
    ) -> String {
        if let [first, rest @ .., last] = path {
            let projected = def_id
                .and_then(|id| self.project_nominal_type(id, surface))
                .or_else(|| self.project_namespace_member(*first, *last, surface));
            if let Some(projected) = projected {
                let mut segments = Vec::with_capacity(path.len());
                segments.push(self.interner.resolve(*first).to_owned());
                for segment in rest {
                    segments.push(self.interner.resolve(*segment).to_owned());
                }
                segments.push(projected);
                return segments.join(".");
            }
        } else if let [only] = path
            && let Some(renamed) = self.module_defs.selective_type_renames.get(only)
        {
            return renamed.clone();
        }
        path.iter()
            .map(|segment| self.interner.resolve(*segment))
            .collect::<Vec<_>>()
            .join(".")
    }

    /// Prefer the collected binding symbol, returning `fallback` when the definition is absent.
    ///
    /// Both symbols must belong to the module's interner. This chooses an identity without
    /// resolving text or checking whether the fallback is a legal binding name.
    pub(super) fn resolved_binding_symbol(
        def_id: DefId,
        fallback: Symbol,
        names: &FxHashMap<DefId, Symbol>,
    ) -> Symbol {
        names.get(&def_id).copied().unwrap_or(fallback)
    }

    /// Copy an interned source spelling into an owned string, without renaming or escaping.
    ///
    /// The symbol must belong to this generator's interner.
    pub(super) fn symbol_to_string(&self, sym: Symbol) -> String {
        self.interner.resolve(sym).to_owned()
    }

    /// Collect definition-to-symbol mappings exposed by HIR's visitor for one module.
    ///
    /// The collection pass keeps emission deterministic and cheap: expression,
    /// type, pattern, and declaration writers can print resolved references
    /// without walking surrounding HIR to rediscover names. Folded constants'
    /// authored initializers and presentation hook bodies are also visited
    /// because they can contain locals absent from the semantic body tree.
    /// Repeated IDs overwrite earlier entries; uniqueness is an upstream
    /// obligation, not checked here. An empty module and presentation yield an
    /// empty map.
    pub(super) fn collect_names(
        &self,
        hir: &HirModule,
        presentation: &HirPresentation,
    ) -> FxHashMap<DefId, Symbol> {
        let mut collector = FaberNameCollector {
            names: FxHashMap::default(),
        };
        collector.visit_program(hir);
        for hook in &presentation.test_hooks {
            collector.visit_block(&hook.body);
        }
        for (&instance_def_id, &template_def_id) in &self.types.field_walk_instance_templates {
            if let Some(&template_sym) = collector.names.get(&template_def_id) {
                collector.names.insert(instance_def_id, template_sym);
            }
        }
        for coord in &presentation.loops.labeled_coordinates {
            collector
                .names
                .entry(coord.label_local)
                .or_insert(coord.label);
        }
        for candidate in &presentation.loops.group_key_candidates {
            collector
                .names
                .entry(candidate.def_id)
                .or_insert(candidate.name);
        }
        collector.names
    }

    /// Union-qualified spellings (`Union.VARIANT`) for local variants whose
    /// bare name cannot re-resolve: the same variant name declared in two
    /// local unions. Only top-level enum items contribute counts; an empty result means
    /// no local name was repeated there. This does not check collisions with imports.
    pub(super) fn ambiguous_local_variant_spellings(
        &self,
        hir: &HirModule,
    ) -> FxHashMap<DefId, String> {
        let mut counts: handroll::FxHashMap<Symbol, usize> = handroll::FxHashMap::default();
        for item in &hir.items {
            if let HirItemKind::Enum(enm) = &item.kind {
                for variant in &enm.variants {
                    *counts.entry(variant.name).or_default() += 1;
                }
            }
        }

        let mut qualified = FxHashMap::default();
        for item in &hir.items {
            let HirItemKind::Enum(enm) = &item.kind else {
                continue;
            };
            let union_name = self.symbol_to_string(enm.name);
            for variant in &enm.variants {
                if counts.get(&variant.name).is_some_and(|n| *n > 1) {
                    let variant_name = self.symbol_to_string(variant.name);
                    qualified.insert(variant.def_id, format!("{union_name}.{variant_name}"));
                }
            }
        }
        qualified
    }

    /// Imported variant def ids that must take the three-part pattern spelling
    /// (`ns.Union.VARIANT`): the bare variant name is declared by two imported
    /// namespaces, or collides with a local union variant. Every other
    /// imported variant can use the shorter spelling chosen by its caller. Only imported
    /// spelling strings with at least three dot-separated parts participate; the first part
    /// is treated as the namespace and the last as the variant. The import contract must
    /// supply that layout: this helper neither parses nor validates qualified identifiers.
    pub(super) fn imported_variants_needing_union_path(
        &self,
        hir: &HirModule,
    ) -> handroll::FxHashSet<DefId> {
        // Count distinct namespaces, not definitions: two unions in the same namespace
        // do not by themselves trigger this particular qualification rule.
        let mut namespaces_by_variant: handroll::FxHashMap<&str, handroll::FxHashSet<&str>> =
            handroll::FxHashMap::default();
        let mut defs_by_spelling: Vec<(DefId, &str)> = Vec::new();
        for (def_id, spelling) in &self.imported.patterns {
            let parts: Vec<&str> = spelling.split('.').collect();
            if parts.len() < 3 {
                continue;
            }
            let namespace = parts[0];
            let variant = parts[parts.len() - 1];
            namespaces_by_variant
                .entry(variant)
                .or_default()
                .insert(namespace);
            defs_by_spelling.push((*def_id, variant));
        }
        let local_variant_names: handroll::FxHashSet<&str> = hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Enum(enm) => Some(&enm.variants),
                _ => None,
            })
            .flatten()
            .map(|variant| self.interner.resolve(variant.name))
            .collect();

        defs_by_spelling
            .into_iter()
            .filter(|(_, variant)| {
                namespaces_by_variant
                    .get(variant)
                    .is_some_and(|namespaces| namespaces.len() > 1)
                    || local_variant_names.contains(variant)
            })
            .map(|(def_id, _)| def_id)
            .collect()
    }
}

/// Make missing name data visible without borrowing an unrelated source spelling.
fn missing_def_spelling(def_id: DefId) -> String {
    format!("def_{}", def_id.0)
}

/// Visitor-local name map; shared HIR walkers own recursion and definition coverage.
struct FaberNameCollector {
    /// Definitions seen so far; later visits to the same ID replace the symbol.
    names: FxHashMap<DefId, Symbol>,
}

impl HirVisitor for FaberNameCollector {
    /// Record names at declaration sites rather than guessing them from reference expressions.
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.insert(def_id, name);
    }

    /// Include locals in the authored initializer before walking the folded constant.
    ///
    /// Re-emission uses that initializer, so names confined to it still need map entries.
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        if let HirItemKind::Constant(konst) = &item.kind
            && let Some(authored) = konst
                .statica
                .as_ref()
                .and_then(|statica| statica.authored.as_deref())
        {
            self.visit_expr(authored);
        }
        radix_hir::visit::walk_item(self, item);
    }
}
