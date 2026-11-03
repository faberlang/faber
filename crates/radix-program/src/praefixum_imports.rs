//! Classify cross-module effects for package compile-time evaluation, without executing bodies.
//!
//! The semantic `function_effect` walk handles one module's recognized HIR effect graph and calls
//! `ImportedEffects` for foreign uses. `PackageImportEffects` resolves those uses against coherent
//! analyzed nodes, local import edges, installed export maps, and optional owned library analyses.
//! IDs and symbols stay module-local: recursive walks change the referring module and its arenas
//! together. The shared memo keys every answer and active recursion guard by module plus `DefId`.
//!
//! Missing or unsupported references fail closed as `ImportedCallee::Unavailable`. Namespace calls
//! select top-level functions, namespace values recognize constants, and methods resolve through a
//! sibling's exported receiver identity. Library methods and selective-import namespace lookups
//! are unsupported here. `Pure` classifies recognized effects, not termination, dynamic-call
//! completeness, constant availability, or successful lowering/execution. Cycle guards prevent
//! recursive effect inspection from diverging; evaluation has separate cycle and budget checks.
//!
//! No libraries are loaded, files accessed, bodies executed, or diagnostics emitted here. Library
//! analyses must be supplied explicitly and remain stable for the memo's lifetime. Owned library
//! storage avoids borrowing a cache that the linked evaluator may already hold mutably. The
//! consumer in `mir/praefixum_link` translates answers into compile-time admission diagnostics.

use crate::LibraryImportBinding;
use crate::analyze::{AnalyzedProgramNode, ModuleGraph, ModuleId};
use radix_module::driver::AnalyzedModule;
use radix_module::hir::{DefId, HirItemKind, LibraryIdentity, LibraryProvider};
use radix_module::semantic::passes::praefixum::{
    ImportedCallee, ImportedEffects, ImportedReference, ImportedReferenceKind, function_effect,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The canonical `(provider package, module path)` identity of one library.
type LibraryKey = (String, Vec<String>);

/// Analyzed library modules the resolver may walk, keyed by
/// `(provider package, module path)`.
///
/// Owned by the resolver: the deferral hook runs the MIR callback with the
/// library cache mutably borrowed for the same call, so the answers cannot
/// borrow the cache. Each value must be a coherent analyzed module under the canonical provider and
/// module-path key, not an importer's alias. An empty table makes every library lookup unavailable;
/// constructing this map does not resolve or read library files. Provider kind is not part of the
/// key: builtin and package providers with the same package string share this lookup namespace.
pub type LibraryBodies = BTreeMap<(String, Vec<String>), AnalyzedModule>;

/// Per-module, per-definition answers plus the cycle guard for one program
/// walk. The module half is a sibling `ModuleId` or a canonical library identity. Completed
/// effects and unavailable answers are cached too; the supplied analyses must not change.
#[derive(Default)]
struct ImportMemo {
    /// Completed classifications in the defining module's identity space.
    done: HashMap<(Home, DefId), ImportedCallee>,
    /// Active cross-module judgments; a back edge gives a provisional `Pure`, not a final result.
    in_progress: HashSet<(Home, DefId)>,
    /// Times the guard answered for a function still being judged.
    cycle_hits: u32,
    /// Active cross-module function judgments; only depth zero can finalize a cyclic pure result.
    depth: u32,
}

/// The module a function is defined in: a package sibling or a library.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Home {
    /// Package-local graph identity, used to select that node's arenas and import edges.
    Package(ModuleId),
    /// Canonical provider/module identity, independent of any importer's alias.
    Library(LibraryKey),
}

/// Import-effect answers over the analyzed nodes of a package, for the
/// references of one module (`from`).
///
/// `nodes`, graph edges, resolver-installed interfaces, and namespace export maps must come
/// from the same analysis. References passed through `ImportedEffects` must use `from`'s
/// `DefIds` and interner. Queries mutate only a private memo; absence yields `Unavailable`, not
/// a diagnostic or a file lookup. `Pure` is an effect classification, not a guarantee of
/// termination or evaluability on a particular MIR route. A fresh resolver is required when the
/// analyzed program changes.
///
/// An `Effect` answer owns a chain beginning at the target function; the semantic walk composes
/// the referring import spelling onto that chain. Constants return `Pure` by declaration presence
/// alone, without walking their initializers. Use the linked evaluator to establish their values.
pub struct PackageImportEffects<'a> {
    /// Package analyses and their per-import installed export interfaces.
    nodes: &'a BTreeMap<ModuleId, AnalyzedProgramNode>,
    /// Local binding-to-module edges in the same namespace as `nodes`.
    imports: &'a ModuleGraph,
    /// Library bodies this resolver may walk. Empty unless the caller
    /// supplies them through [`Self::with_library_bodies`]; a library
    /// reference with no body supplied stays `Unavailable`.
    libraries: LibraryBodies,
    /// Referring package module for public trait queries; recursive scopes may select another home.
    from: ModuleId,
    /// Results valid only for the fixed package and library analyses held by this resolver.
    memo: ImportMemo,
}

impl<'a> PackageImportEffects<'a> {
    /// Start an effect resolver for `from` with no library bodies or memoized answers.
    ///
    /// `from` should identify a node in `nodes`, and local edges must address nodes in that
    /// same map. Missing nodes or edges are tolerated and make the affected lookup unavailable.
    /// Construction does not validate graph consistency or perform an effect walk. Library
    /// analyses are not inferred from expanded imports; use `with_library_bodies` before
    /// querying if needed.
    #[must_use]
    pub fn new(
        nodes: &'a BTreeMap<ModuleId, AnalyzedProgramNode>,
        imports: &'a ModuleGraph,
        from: ModuleId,
    ) -> Self {
        Self {
            nodes,
            imports,
            libraries: LibraryBodies::new(),
            from,
            memo: ImportMemo::default(),
        }
    }

    /// Supply the analyzed library modules the resolver may walk for library
    /// references. A reference whose library or member is absent stays
    /// `Unavailable`.
    ///
    /// Replaces, rather than extends, the owned table and does not clear existing memoized answers.
    /// Install it before querying the resolver so cached answers cannot describe a previous table.
    #[must_use]
    pub fn with_library_bodies(mut self, libraries: LibraryBodies) -> Self {
        self.libraries = libraries;
        self
    }
}

impl ImportedEffects for PackageImportEffects<'_> {
    /// Classify a reference expressed in `from`'s definition and symbol namespaces.
    ///
    /// Missing nodes, bindings, members, and unsupported reference forms return `Unavailable`.
    /// This does not validate `reference.span` or use it for effect-cache identity.
    ///
    /// # Panics
    /// Can panic if a referenced symbol or inspected type ID is outside its owning arena. These
    /// are analysis-coherence requirements, not recoverable import lookup failures.
    fn callee(&mut self, reference: &ImportedReference) -> ImportedCallee {
        Scope {
            nodes: self.nodes,
            imports: self.imports,
            libraries: &self.libraries,
            from: Home::Package(self.from.clone()),
            memo: &mut self.memo,
        }
        .callee(reference)
    }
}

/// The resolver for one module's references, sharing the program-wide memo.
///
/// Switching `from` changes which interner interprets the next reference. The memo remains shared
/// so a call back into an active package or library function sees the same recursion guard.
struct Scope<'s> {
    nodes: &'s BTreeMap<ModuleId, AnalyzedProgramNode>,
    imports: &'s ModuleGraph,
    libraries: &'s LibraryBodies,
    from: Home,
    memo: &'s mut ImportMemo,
}

impl<'s> Scope<'s> {
    /// The sibling module and member name a namespace reference names, when the module's own
    /// imports name it and its installed namespace interface exports the member. The export
    /// lookup is a presence gate; returned HIR lookup uses that same member spelling, not a
    /// remapped `DefId` from the importer. `None` leaves other resolution routes to the caller.
    fn sibling(
        &self,
        module_id: &ModuleId,
        reference: &ImportedReference,
    ) -> Option<(&'s ModuleId, &'s AnalyzedProgramNode, String)> {
        let nodes: &'s BTreeMap<ModuleId, AnalyzedProgramNode> = self.nodes;
        let node = nodes.get(module_id)?;
        let binding = namespace_binding(node, reference.namespace)?;
        let (_, target_id) = self
            .imports
            .local_edges(module_id)
            .iter()
            .find(|(edge, _)| *edge == binding)?;
        let target = nodes.get(target_id)?;
        let member = node.analysis.interner.resolve(reference.member).to_owned();
        node.namespace_exports.get(&binding)?.get(&member)?;
        Some((target_id, target, member))
    }

    /// Answer one reference made by a package module, preferring its local namespace edge.
    ///
    /// Method receivers use a separate identity lookup, not namespace-binding lookup. Namespace
    /// failure may try an expanded library binding; neither route guesses purity for an unknown
    /// member. Local function bodies are classified by the semantic walk, including bodyless ones.
    fn package(&mut self, module_id: &ModuleId, reference: &ImportedReference) -> ImportedCallee {
        if reference.kind == ImportedReferenceKind::Method {
            return self.method(module_id, reference);
        }
        if let Some((target_id, target, member)) = self.sibling(module_id, reference) {
            return match reference.kind {
                ImportedReferenceKind::Value => {
                    if has_top_level_constant(&target.analysis, &member) {
                        ImportedCallee::Pure
                    } else {
                        ImportedCallee::Unavailable
                    }
                }
                ImportedReferenceKind::Call => {
                    match top_level_function(&target.analysis, &member) {
                        Some(def_id) => self.function(&Home::Package(target_id.clone()), def_id),
                        None => ImportedCallee::Unavailable,
                    }
                }
                // Handled before the namespace lookup: a method receiver
                // is a struct definition, never an import binding.
                ImportedReferenceKind::Method => ImportedCallee::Unavailable,
            };
        }
        let nodes: &'s BTreeMap<ModuleId, AnalyzedProgramNode> = self.nodes;
        let Some(node) = nodes.get(module_id) else {
            return ImportedCallee::Unavailable;
        };
        let Some(binding) = namespace_binding(node, reference.namespace) else {
            return ImportedCallee::Unavailable;
        };
        // A binding with no local edge is a library edge of this node.
        let Some(import) = node
            .expanded_library_imports
            .iter()
            .find(|import| import.binding == binding)
        else {
            return ImportedCallee::Unavailable;
        };
        let member = node.analysis.interner.resolve(reference.member).to_owned();
        self.library_member(edge_key(import), &member, reference.kind)
    }

    /// Answer a method reference: the receiver's genus is declared in a
    /// sibling module, and the import whose file interface exports the
    /// receiver's `DefId` names that module. The method is looked up by name
    /// on the genus there and judged like a function of that module. Only local graph edges are
    /// considered: no library receiver-home lookup is implemented.
    fn method(&mut self, module_id: &ModuleId, reference: &ImportedReference) -> ImportedCallee {
        let Some(node) = self.nodes.get(module_id) else {
            return ImportedCallee::Unavailable;
        };
        let Some(symbol) = node.analysis.resolver.get_symbol(reference.namespace) else {
            return ImportedCallee::Unavailable;
        };
        let genus = node.analysis.interner.resolve(symbol.name).to_owned();
        let Some((home_id, home)) = self.receiver_home(module_id, reference.namespace) else {
            return ImportedCallee::Unavailable;
        };
        let method = node.analysis.interner.resolve(reference.member).to_owned();
        let Some(def_id) = genus_method(&home.analysis, &genus, &method) else {
            return ImportedCallee::Unavailable;
        };
        self.function(&Home::Package(home_id.clone()), def_id)
    }

    /// The local edge of `module_id` whose installed file interface exports
    /// the nominal `receiver`. Ownership is by the receiver's identity, never
    /// by export spelling: a homonym genus in another sibling does not
    /// compete, and a receiver no edge exports has no home.
    fn receiver_home(
        &self,
        module_id: &ModuleId,
        receiver: DefId,
    ) -> Option<(&'s ModuleId, &'s AnalyzedProgramNode)> {
        let node = self.nodes.get(module_id)?;
        let resolver = &node.analysis.resolver;
        let (_, target_id) = self
            .imports
            .local_edges(module_id)
            .iter()
            .find(|(binding, _)| {
                resolver
                    .file_interface_namespace(binding, &node.analysis.interner)
                    .is_some_and(|namespace| {
                        resolver
                            .imported_file_type_exports(namespace)
                            .iter()
                            .any(|export| export.def_id == receiver)
                    })
            })?;
        Some((target_id, self.nodes.get(target_id)?))
    }

    /// Answer one reference made by a library module through its installed library registry.
    ///
    /// Library-to-package edges and foreign methods are not resolved. A supplied body table must
    /// include transitive library dependencies too; missing ones remain unavailable.
    fn library(&mut self, key: &LibraryKey, reference: &ImportedReference) -> ImportedCallee {
        let libraries: &'s LibraryBodies = self.libraries;
        let Some(analysis) = libraries.get(key) else {
            return ImportedCallee::Unavailable;
        };
        let Some(binding) = analysis.libraries.bindings.get(&reference.namespace) else {
            return ImportedCallee::Unavailable;
        };
        let member = analysis.interner.resolve(reference.member).to_owned();
        self.library_member(identity_key(&binding.identity), &member, reference.kind)
    }

    /// Resolve a library binding and member by name and judge it as the
    /// library module's own function or constant. `member` is spelled in the
    /// referring module's interner and is now owned text, not a symbol from the target's arena.
    /// Library calls require a body before effect inspection; library constants need only a
    /// matching declaration. This path does not consult the package node's namespace-export map.
    fn library_member(
        &mut self,
        key: LibraryKey,
        member: &str,
        kind: ImportedReferenceKind,
    ) -> ImportedCallee {
        let libraries: &'s LibraryBodies = self.libraries;
        let Some(analysis) = libraries.get(&key) else {
            return ImportedCallee::Unavailable;
        };
        match kind {
            ImportedReferenceKind::Value => {
                if has_top_level_constant(analysis, member) {
                    ImportedCallee::Pure
                } else {
                    ImportedCallee::Unavailable
                }
            }
            ImportedReferenceKind::Call => {
                let Some(def_id) = top_level_function(analysis, member) else {
                    return ImportedCallee::Unavailable;
                };
                // A bodyless (interface/externa) declaration cannot run.
                if !function_has_body(analysis, def_id) {
                    return ImportedCallee::Unavailable;
                }
                self.function(&Home::Library(key), def_id)
            }
            ImportedReferenceKind::Method => ImportedCallee::Unavailable,
        }
    }

    /// Inspect one already-resolved function in its defining module, memoized with a cycle guard.
    ///
    /// Re-entering an active function provisionally returns `Pure` so the remaining cycle members
    /// can report effects. A nested pure result that observed such a back edge is not cached: an
    /// outer member may still find an effect after that edge. At depth zero the answer can be
    /// finalized. `function_effect` supplies the recognized-graph traversal and owned effect chain.
    fn function(&mut self, home: &Home, def_id: DefId) -> ImportedCallee {
        let key = ((*home).clone(), def_id);
        if let Some(known) = self.memo.done.get(&key) {
            return known.clone();
        }
        if self.memo.in_progress.contains(&key) {
            // Recursion alone is not an effect. Returning Unavailable here would refuse pure
            // recursive functions; the active frames still inspect their own effects on unwind.
            self.memo.cycle_hits += 1;
            return ImportedCallee::Pure;
        }
        let nodes: &'s BTreeMap<ModuleId, AnalyzedProgramNode> = self.nodes;
        let libraries: &'s LibraryBodies = self.libraries;
        let module = match home {
            Home::Package(module_id) => nodes.get(module_id).map(|node| &node.analysis),
            Home::Library(key) => libraries.get(key),
        };
        let Some(module) = module else {
            return ImportedCallee::Unavailable;
        };
        self.memo.in_progress.insert(key.clone());
        self.memo.depth += 1;
        let hits_before = self.memo.cycle_hits;
        let found = {
            let mut inner = Scope {
                nodes,
                imports: self.imports,
                libraries,
                from: (*home).clone(),
                memo: &mut *self.memo,
            };
            function_effect(
                &module.hir,
                &module.types,
                &module.interner,
                def_id,
                &mut inner,
            )
        };
        self.memo.depth -= 1;
        self.memo.in_progress.remove(&key);
        // A `Pure` computed while a cycle member was still being judged is
        // provisional: it is final only at the outermost frame.
        let provisional = found == ImportedCallee::Pure
            && self.memo.cycle_hits != hits_before
            && self.memo.depth > 0;
        if !provisional {
            self.memo.done.insert(key, found.clone());
        }
        found
    }
}

impl ImportedEffects for Scope<'_> {
    fn callee(&mut self, reference: &ImportedReference) -> ImportedCallee {
        match self.from.clone() {
            Home::Package(module_id) => self.package(&module_id, reference),
            Home::Library(key) => self.library(&key, reference),
        }
    }
}

/// The local binding name of the import binding `namespace`, when the
/// module's HIR imports it. Prefer the alias over the original name to match graph edge keys;
/// selective imports introduce members rather than a namespace and deliberately yield no binding.
fn namespace_binding(node: &AnalyzedProgramNode, namespace: DefId) -> Option<String> {
    node.analysis.hir.items.iter().find_map(|item| {
        let HirItemKind::Import(import) = &item.kind else {
            return None;
        };
        if import.selective {
            return None;
        }
        import
            .items
            .iter()
            .find(|entry| entry.def_id == namespace)
            .map(|entry| {
                node.analysis
                    .interner
                    .resolve(entry.alias.unwrap_or(entry.name))
                    .to_owned()
            })
    })
}

/// The canonical `(provider package, module path)` key of a library edge.
fn edge_key(import: &LibraryImportBinding) -> LibraryKey {
    (
        import.module.package.clone(),
        import.module.module_path.clone(),
    )
}

/// The canonical `(provider package, module path)` key of a library identity.
fn identity_key(identity: &LibraryIdentity) -> LibraryKey {
    let package = match &identity.provider {
        LibraryProvider::Builtin(package) | LibraryProvider::Package(package) => package.clone(),
    };
    (package, identity.module_path.clone())
}

/// The definition of the method `method` on the genus `genus` declared in
/// `analysis`'s HIR.
fn genus_method(analysis: &AnalyzedModule, genus: &str, method: &str) -> Option<DefId> {
    analysis.hir.items.iter().find_map(|item| {
        let HirItemKind::Struct(strukt) = &item.kind else {
            return None;
        };
        if analysis.interner.resolve(strukt.name) != genus {
            return None;
        }
        strukt
            .methods
            .iter()
            .find(|candidate| analysis.interner.resolve(candidate.func.name) == method)
            .map(|candidate| candidate.def_id)
    })
}

/// Find a declaration by its defining module's spelling; this alone does not prove it has a body.
fn top_level_function(analysis: &AnalyzedModule, name: &str) -> Option<DefId> {
    analysis.hir.items.iter().find_map(|item| {
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        (analysis.interner.resolve(function.name) == name).then_some(item.def_id)
    })
}

/// Library calls need an executable HIR body, not merely a signature in an installed interface.
fn function_has_body(analysis: &AnalyzedModule, def_id: DefId) -> bool {
    analysis.hir.items.iter().any(|item| {
        item.def_id == def_id
            && matches!(&item.kind, HirItemKind::Function(function) if function.body.is_some())
    })
}

/// Constants are pure value references here; evaluation and value availability are separate checks.
fn has_top_level_constant(analysis: &AnalyzedModule, name: &str) -> bool {
    analysis.hir.items.iter().any(|item| {
        matches!(&item.kind, HirItemKind::Constant(konst)
            if analysis.interner.resolve(konst.name) == name)
    })
}

#[cfg(all(test, feature = "package-mir"))]
#[path = "praefixum_imports_test.rs"]
mod praefixum_imports_test;
