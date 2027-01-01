//! Definition linking and HIR call/member rewriting before package MIR lowering.
//!
//! This is the identity bridge between independently analyzed modules, not a native-object linker.
//! `local_namespace_call_targets` builds a `PackageMirLinks` plan from package nodes, namespace
//! export tables, and cached library interfaces/analyses. `rewrite_unit_namespace_calls` and
//! `rewrite_analysis_namespace_calls` apply that plan to caller HIR. Import discovery and semantic
//! analysis remain in `analyze.rs`, `import_graph.rs`, and `library.rs`; MIR construction, arena
//! merging, and validation remain in the lowering phases.
//!
//! Source definitions are keyed by `(source path, source DefId)` because independent analyses can
//! reuse numeric IDs. Call and const targets use `(caller path, import-item DefId, member name)`;
//! method targets use the caller's imported nominal identity. Synthetic values identify linked
//! sources, not MIR functions or vector positions. All linked top-level functions and consts get
//! source identities, including private dependencies; allocating an identity does not establish
//! reachability. Export sets recognize namespaces for diagnostics, while the separate function and
//! const tables determine supported rewrites.
//!
//! HIR, symbols, types, and resolver facts must come from the same analysis, and paths must match
//! the package/cache keys exactly. Synthetic allocation starts at `PACKAGE_MIR_SYNTHETIC_DEF_BASE`
//! and is shared by functions, methods, and consts. The counter is returned for later allocations;
//! staying below `radix_types::PROVIDER_DEF_ID_BASE` is assumed, not checked here. Neither reserved
//! band exhaustion nor integer overflow is converted into a diagnostic.
//!
//! The plan also carries source-arena const/default expressions, parameter metadata, device routes,
//! and the library closure. Keep it with the source analyses: `lower.rs` transplants those
//! expressions into caller arenas. Rewrites preserve call result types and explicit type arguments;
//! available imported signatures restore synthetic callee types so lowering retains error edges.
//! Successful rewriting is not a validation token or proof that every import was linked. The
//! driver in `driver.rs` checks kernel imports and plans concrete instances before rewriting;
//! `lower.rs`, `sources.rs`, and `remap.rs` then lower/remap/merge and validate the result.
//!
//! Interpreted consumers collect diagnostics for unlinkable libraries and unsupported namespace
//! calls; external-target linking leaves external providers unresolved. Missing local link entries
//! and unsupported import resolutions are skipped. Library queries can read/analyze source and
//! populate the supplied cache. Rewrites mutate HIR and may extend its type table and interner;
//! errors do not roll back those mutations. Diagnostics are returned, not rendered. No output files
//! are written or processes launched here.

use super::{
    AnalyzedProgram, AnalyzedProgramNode, BTreeMap, BTreeSet, DataMemberLink, DefId, Diagnostic,
    HashMap, HashSet, HirBlock, HirCallArg, HirCatch, HirConst, HirExpression, HirExpressionKind,
    HirItemKind, HirMatchArm, HirObjectField, HirOptionalChainKind, HirStatement, HirStatementKind,
    ImportResolution, Interner, LibraryImportBinding, LibraryInterfaceCache, LibraryLinkTarget,
    LibraryResolver, MethodCallTargets, NamespaceCallTargets, NamespaceDataMemberTargets,
    NamespaceExports, PACKAGE_MIR_SYNTHETIC_DEF_BASE, PackageMirConsumer, PackageMirLinks, Path,
    PathBuf, Primitive, Resolver, SourceRewrites, Symbol, Type, TypeId, TypeTable,
    library_cached_analysis, library_cached_file_interface, resolve_import,
};
use radix_module::hir::visit::{
    HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_program_mut,
};

/// Restore caller-owned function types on direct calls to synthetic namespace targets.
///
/// Synthetic definitions are allocated after analysis, so the MIR lowerer's `function_errors` map
/// does not contain them. Its callee-type fallback needs the complete function signature, including
/// the error type, to emit a try-call rather than an ordinary call with no edge to the handler.
/// Only matching call callees are changed; a missing map entry leaves the existing type untouched.
/// This pass neither changes the call's result type nor substitutes its generic type arguments.
struct SyntheticCalleeTypePass<'a> {
    /// Synthetic definition to function type in the analysis being rewritten.
    method_types: &'a HashMap<radix_module::hir::DefId, radix_types::TypeId>,
}

impl HirVisitorMut for SyntheticCalleeTypePass<'_> {
    fn visit_expr_mut(&mut self, expr: &mut radix_module::hir::HirExpression) {
        if let HirExpressionKind::Call(callee, ..) = &mut expr.kind
            && let HirExpressionKind::Path(def_id) = callee.kind
            && let Some(function_ty) = self.method_types.get(&def_id).copied()
        {
            callee.ty = Some(function_ty);
        }
        walk_expr_mut(self, expr);
    }
}

/// Link paths of selectively imported functions to the namespace's synthetic targets.
///
/// A bare selective import has no namespace receiver. Rewriting every expression path lets the
/// imported function act as either a direct callee or a first-class value; the replacement keeps
/// the analyzed interface function type so failable-call edges and function-value signatures are
/// preserved.
struct SelectiveMemberCallRewriter<'a> {
    /// Caller import-item definition to package synthetic function definition.
    synthetic: &'a HashMap<DefId, DefId>,
}

impl HirVisitorMut for SelectiveMemberCallRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut radix_module::hir::HirExpression) {
        if let HirExpressionKind::Path(def_id) = &mut expr.kind
            && let Some(target) = self.synthetic.get(def_id).copied()
        {
            *def_id = target;
        }
        walk_expr_mut(self, expr);
    }
}

/// Build selective-function import-item to synthetic-target mappings for this caller.
///
/// Lookup uses the declared imported name, not the local alias. Consts, types, and members without
/// a function target are absent. The consuming rewriter updates both calls and function values.
fn selective_member_targets(
    unit_path: &Path,
    analysis: &radix_module::driver::AnalyzedModule,
    targets: &NamespaceCallTargets,
) -> HashMap<DefId, DefId> {
    let mut members = HashMap::new();
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if !import.selective {
            continue;
        }
        for member in &import.items {
            let name = analysis.interner.resolve(member.name).to_owned();
            if let Some(target) = targets.get(&(unit_path.to_path_buf(), member.def_id, name)) {
                members.insert(member.def_id, *target);
            }
        }
    }
    members
}

/// Link bare paths of selectively imported consts to the namespace's synthetic const definitions.
///
/// A selective read has no namespace receiver, so the ordinary data-member walk cannot recognize
/// it. `data_member_targets` records the exported const under the member's import-item definition;
/// changing that path lets `lower.rs` materialize the transplanted initializer through its ordinary
/// top-level const lowering. The existing expression type and source location remain intact.
struct SelectiveMemberConstRewriter<'a> {
    /// Caller import-item definition to package synthetic const definition.
    synthetic: &'a HashMap<DefId, DefId>,
}

impl HirVisitorMut for SelectiveMemberConstRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut radix_module::hir::HirExpression) {
        if let HirExpressionKind::Path(def_id) = &mut expr.kind
            && let Some(target) = self.synthetic.get(def_id).copied()
        {
            *def_id = target;
        }
        walk_expr_mut(self, expr);
    }
}

/// Build selective-const import-item to synthetic-target mappings for this caller.
///
/// Lookup uses the declared imported name, not the local alias. Function members are absent because
/// they link through `NamespaceCallTargets`; an empty map means no selective const can be linked.
/// Applying this map therefore leaves function-value references untouched.
fn selective_member_const_targets(
    unit_path: &Path,
    analysis: &radix_module::driver::AnalyzedModule,
    data_member_targets: &NamespaceDataMemberTargets,
) -> HashMap<DefId, DefId> {
    let mut members = HashMap::new();
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if !import.selective {
            continue;
        }
        for member in &import.items {
            let name = analysis.interner.resolve(member.name).to_owned();
            if let Some(target) =
                data_member_targets.get(&(unit_path.to_path_buf(), member.def_id, name))
            {
                members.insert(member.def_id, *target);
            }
        }
    }
    members
}

/// Recover unresolved `Handled` catch-binding types after namespace-call rewriting.
///
/// A shadowed import can leave a catch binding absent or typed as `ignotum` before its body's calls
/// acquire synthetic targets. This pass sets only such bindings, and only when the synthetic
/// namespace calls found by `CapeFailableCollector` provide at least one error type and all agree
/// on the same `TypeId`. Already concrete bindings and ambiguous bodies remain unchanged for later
/// lowering/validation to handle. This is a syntactic collection, not an error-flow analysis, and
/// it changes the catch's `binding_ty`, not every use of the binding in the handler.
struct SyntheticCapeBindingPass<'a> {
    /// Synthetic namespace signatures whose error types can supply a missing binding type.
    method_types: &'a HashMap<radix_module::hir::DefId, radix_types::TypeId>,
    /// Caller arena owning both the recovered signatures and catch-binding types.
    types: &'a TypeTable,
}

impl HirVisitorMut for SyntheticCapeBindingPass<'_> {
    fn visit_expr_mut(&mut self, expr: &mut radix_module::hir::HirExpression) {
        if let HirExpressionKind::Handled { body, catch } = &mut expr.kind {
            let unresolved = matches!(
                catch.binding_ty.map(|ty| self.types.get(ty)),
                Some(Type::Primitive(Primitive::Unknown)) | None
            );
            if unresolved {
                let mut collector = CapeFailableCollector {
                    method_types: self.method_types,
                    types: self.types,
                    agreed: None,
                    has_failable: false,
                    ambiguous: false,
                };
                collector.visit_block(body);
                // Exact agreement is the only evidence this repair uses. Choosing one of several
                // error types would hide ambiguity instead of leaving it to lowering/validation.
                if collector.has_failable
                    && !collector.ambiguous
                    && let Some(error_ty) = collector.agreed
                {
                    catch.binding_ty = Some(error_ty);
                }
            }
        }
        walk_expr_mut(self, expr);
    }
}

/// Accumulate error-type agreement among mapped synthetic calls in a handled body's HIR subtree.
///
/// The ordinary visitor also enters nested handlers and closures; this collector does not model
/// which errors escape those boundaries. Non-synthetic and non-failable calls contribute nothing.
/// Only a direct `Type::Func` signature's `err` field is examined: aliases, async return wrappers,
/// and call-site generic substitutions are outside this recovery.
struct CapeFailableCollector<'a> {
    /// Synthetic definition to function type; only entries here participate in recovery.
    method_types: &'a HashMap<radix_module::hir::DefId, radix_types::TypeId>,
    /// Arena in which error-type identity is compared without unification or substitution.
    types: &'a TypeTable,
    /// First error type seen, or `None` before any mapped failable call.
    agreed: Option<TypeId>,
    /// Distinguishes no evidence from agreement on an error type.
    has_failable: bool,
    /// Sticky flag set once a later error type differs from the first.
    ambiguous: bool,
}

impl HirVisitor for CapeFailableCollector<'_> {
    fn visit_expr(&mut self, expr: &radix_module::hir::HirExpression) {
        if let HirExpressionKind::Call(callee, ..) = &expr.kind
            && let Some(error_ty) = self.synthetic_callee_error_ty(callee)
        {
            self.has_failable = true;
            match self.agreed {
                None => self.agreed = Some(error_ty),
                Some(existing) if existing != error_ty => self.ambiguous = true,
                _ => {}
            }
        }
        walk_expr(self, expr);
    }
}

impl CapeFailableCollector<'_> {
    /// Return the mapped function's error type, without substituting call-site type arguments.
    ///
    /// `None` means a non-path callee, an unmapped definition, a non-function type, or a function
    /// without an error result. The map's type IDs must belong to `types`.
    fn synthetic_callee_error_ty(
        &self,
        callee: &radix_module::hir::HirExpression,
    ) -> Option<TypeId> {
        let HirExpressionKind::Path(def_id) = callee.kind else {
            return None;
        };
        let function_ty = self.method_types.get(&def_id).copied()?;
        let Type::Func(sig) = self.types.get(function_ty) else {
            return None;
        };
        sig.err
    }
}

/// Intern recoverable namespace function signatures in the caller's type table.
///
/// The caller's resolver supplies imported signatures already remapped into its arenas; `targets`
/// joins caller-path/import-item/member keys to synthetic definitions. Includes generic signatures
/// without substituting call-site type arguments. Missing export metadata or target entries are
/// omitted without diagnostics, so an empty map means no recoverable namespace signatures. The
/// recovered error type enables the lowerer's failable-call fallback after rewriting.
fn synthetic_namespace_function_types(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    targets: &NamespaceCallTargets,
) -> HashMap<radix_module::hir::DefId, radix_types::TypeId> {
    let mut method_types = HashMap::new();
    for import in analysis
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) => Some(import),
            _ => None,
        })
    {
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            let mut exports = analysis.resolver.namespace_file_function_exports(binding);
            // Resolver exports come from a hash map. Interning in their returned order would make
            // caller type IDs, and therefore emitted MIR metadata, depend on the hash seed.
            exports.sort_by(|(left, _), (right, _)| {
                analysis
                    .interner
                    .resolve(*left)
                    .cmp(analysis.interner.resolve(*right))
            });
            if exports.is_empty() {
                continue;
            }
            for (verb, sig) in exports {
                let verb_name = analysis.interner.resolve(verb);
                let Some(synthetic) = targets
                    .get(&(
                        unit_path.to_path_buf(),
                        import_item.def_id,
                        verb_name.to_owned(),
                    ))
                    .copied()
                else {
                    continue;
                };
                let function_ty = analysis.types.function(sig.clone());
                method_types.insert(synthetic, function_ty);
            }
        }
    }
    method_types
}

/// Intern caller-owned signatures for linked methods, keyed by caller nominal and method name.
///
/// Imported struct metadata supplies canonical and consumer-locale method names and signatures
/// already remapped into `analysis.types`. Signature lookup accepts either name for each requested
/// key; it does not add aliases to the method-target table. Missing receivers or method signatures
/// are omitted; `LibraryMethodCallRewriter` diagnoses a linked call lacking a recovered type rather
/// than installing a callee that would lose its failable-call error edge.
fn synthetic_method_function_types(
    analysis: &mut radix_module::driver::AnalyzedModule,
    methods: &HashMap<(DefId, String), DefId>,
) -> HashMap<(DefId, String), radix_types::TypeId> {
    let mut function_types = HashMap::new();
    // Index resolver metadata once so stable target lookup need not rescan all imported structs.
    let mut methods_by_receiver: HashMap<DefId, Vec<_>> = HashMap::new();
    for (def_id, _fields, struct_methods, _type_params) in analysis.resolver.imported_file_structs()
    {
        methods_by_receiver.insert(def_id, struct_methods);
    }
    // Each iteration interns a function type into the caller's table, so the
    // visit order fixes the emitted type ids: never walk the std `HashMap`
    // (per-process random order) directly.
    for (receiver_def, method_name) in ordered_method_keys(methods) {
        let Some(struct_methods) = methods_by_receiver.get(receiver_def) else {
            continue;
        };
        let Some(method) = struct_methods.iter().find(|m| {
            analysis.interner.resolve(m.name) == method_name
                || analysis.interner.resolve(m.surface_name) == method_name
        }) else {
            continue;
        };
        let function_ty = analysis.types.function(method.sig.clone());
        function_types.insert((*receiver_def, method_name.clone()), function_ty);
    }
    function_types
}

/// Borrow method-target keys in numeric receiver-definition, then lexicographic name order.
///
/// Values do not participate in ordering. Empty input yields an empty vector. Callers that intern
/// types while traversing the result avoid making arena IDs depend on the map's random hash seed.
pub(super) fn ordered_method_keys(
    methods: &HashMap<(DefId, String), DefId>,
) -> Vec<&(DefId, String)> {
    let mut keys: Vec<&(DefId, String)> = methods.keys().collect();
    keys.sort_by(|a, b| (a.0.0, &a.1).cmp(&(b.0.0, &b.1)));
    keys
}

/// Mutable link construction state, published as `PackageMirLinks` only without diagnostics.
///
/// `source_rewrites` is the allocation authority: repeated imports of a source definition reuse its
/// synthetic ID even when their caller-side namespace keys differ. An empty export set still
/// identifies a namespace; absence means this planner did not register the binding. The vectors may
/// contain repeated const/device rows from different import items; only `libraries` is explicitly
/// deduplicated by source path. None of these collections is a reachability result.
struct PackageMirLinkAccumulator {
    /// Exported function targets keyed by caller path, import definition, and member name.
    targets: NamespaceCallTargets,
    /// Exported const targets, separate from callable targets to avoid treating data as functions.
    data_member_targets: NamespaceDataMemberTargets,
    /// Source-arena const declarations, including private dependencies, for later transplantation.
    data_members: Vec<DataMemberLink>,
    /// Known exported names per caller/import, including names that are not callable.
    namespaces: NamespaceExports,
    /// Source path/definition pairs to synthetic IDs, including module-private functions and
    /// consts.
    source_rewrites: SourceRewrites,
    /// Parameter omission/default metadata keyed by synthetic function definition. Absence means
    /// no metadata was registered, not that the function takes no arguments.
    imported_function_params: HashMap<DefId, ImportedFunctionParams>,
    /// Next unused package synthetic ID, shared by functions, methods, and consts. Allocation does
    /// not check the upper reserved-band boundary or arithmetic overflow.
    next_synthetic: u32,
    /// Collected refusals; any entry prevents publishing the partial link tables.
    diagnostics: Vec<Diagnostic>,
    /// Caller namespace to the library source that owns its exports.
    namespace_sources: HashMap<(PathBuf, DefId), PathBuf>,
    /// Discovery-ordered library closure, with at most one entry per interface path.
    libraries: Vec<LibraryLinkTarget>,
    /// Per-caller imported nominal/method pairs to synthetic method definitions.
    method_targets: MethodCallTargets,
    /// Device contracts joined to synthetic template sources for package generic instantiation.
    /// Absence means no device contract was found in the corresponding function export.
    imported_device_routes: Vec<(DefId, radix_mir_lower::lower::ImportedDeviceRoute)>,
}

impl Default for PackageMirLinkAccumulator {
    fn default() -> Self {
        Self {
            targets: HashMap::new(),
            data_member_targets: HashMap::new(),
            data_members: Vec::new(),
            namespaces: HashMap::new(),
            source_rewrites: HashMap::new(),
            imported_function_params: HashMap::new(),
            next_synthetic: PACKAGE_MIR_SYNTHETIC_DEF_BASE,
            diagnostics: Vec::new(),
            namespace_sources: HashMap::new(),
            libraries: Vec::new(),
            method_targets: HashMap::new(),
            imported_device_routes: Vec::new(),
        }
    }
}

/// Owned import description that outlives a library-cache borrow during closure expansion.
struct LibraryImportSite {
    /// Exact package or library source path used to scope caller definitions and diagnostics.
    caller_path: PathBuf,
    /// Import specifier as written, used for library resolution and diagnostic arguments.
    import_path: String,
    /// Import visibility forwarded to the cached library binding.
    visibility: radix_module::syntax::Visibility,
    /// Declared bindings in HIR order; an empty site performs no linking.
    items: Vec<LibraryImportSiteItem>,
}

/// Caller-side import identity with an owned spelling, independent of the caller's interner.
struct LibraryImportSiteItem {
    /// Import-item definition in the caller, not a source-library definition.
    def_id: DefId,
    /// Alias when present, otherwise the declared name.
    binding: String,
}

/// Build package-local link tables, optionally including the interpreted library closure.
///
/// `package` must carry coherent analyzed HIR and namespace export tables. `loaded_links == None`
/// selects ordinary import resolution; `Some` supplies caller-path/binding-to-module edges and
/// bypasses that resolution, even for bindings absent from the supplied table. Interpreted
/// consumers additionally expand nested libraries and register cross-module struct methods.
/// External-target consumers link siblings/self-imports but leave external libraries
/// provider-backed. The resulting `air_calls` map starts empty; concrete-instance planning in
/// `air_specialize.rs` populates it later. No source body is lowered or pruned here.
///
/// Returns owned link metadata without changing `package`. Cache misses may read/analyze library
/// source and populate `library_cache`; the cache must use the same import/locale context as
/// analysis. An empty package yields empty tables with the synthetic allocator at its base.
///
/// # Errors
/// Returns collected interpreted import-resolution refusals, unsupported-library diagnostics, and
/// unresolved-companion diagnostics. Partial tables are discarded, but cache changes remain.
/// Missing local modules, missing loaded edges, and `Unsupported` resolutions are skipped rather
/// than diagnosed here. Method-target cache failures are also skipped.
///
/// # Panics
/// Synthetic-ID increments can panic on `u32` overflow when overflow checking is enabled. The
/// earlier reserved-band boundary is not checked, so callers must not rely on exhaustion failing
/// closed.
pub(super) fn local_namespace_call_targets(
    package: &AnalyzedProgram,
    consumer: PackageMirConsumer,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
) -> Result<PackageMirLinks, Vec<Diagnostic>> {
    let mut links = PackageMirLinkAccumulator::default();
    link_package_unit_imports(
        &mut links,
        package,
        consumer,
        library_resolver,
        library_cache,
        loaded_links,
    );

    if consumer == PackageMirConsumer::Interpreted || !links.libraries.is_empty() {
        link_nested_library_imports(&mut links, library_resolver, library_cache);
        link_reexported_library_calls(&mut links, library_resolver, library_cache);
        // Method lookup must see the complete library closure: both the receiver's defining
        // module and callers discovered through nested imports need source identities.
        link_library_method_targets(&mut links, package, library_resolver, library_cache);
    }

    if !links.diagnostics.is_empty() {
        return Err(links.diagnostics);
    }

    Ok(PackageMirLinks {
        calls: links.targets,
        air_calls: HashMap::new(),
        data_member_targets: links.data_member_targets,
        data_members: links.data_members,
        namespaces: links.namespaces,
        sources: links.source_rewrites,
        imported_function_params: links.imported_function_params,
        next_synthetic: links.next_synthetic,
        libraries: links.libraries,
        carried_console_libraries: carried_console_libraries(package, loaded_links),
        method_targets: links.method_targets,
        imported_device_routes: links.imported_device_routes,
    })
}

#[cfg(test)]
pub(crate) fn link_and_rewrite_for_synthetic_compare(
    package: &mut AnalyzedProgram,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<HashMap<String, DefId>, Vec<Diagnostic>> {
    let resolver = package.library_resolver.clone();
    let links = local_namespace_call_targets(
        package,
        PackageMirConsumer::Interpreted,
        &resolver,
        library_cache,
        None,
    )?;
    let by_member: HashMap<String, DefId> = links
        .calls
        .iter()
        .map(|((_, _, member), synth)| (member.clone(), *synth))
        .collect();
    for node in package.nodes.values_mut() {
        rewrite_unit_namespace_calls(
            node,
            &links.calls,
            &links.data_member_targets,
            &links.namespaces,
            &links.method_targets,
        )?;
    }
    Ok(by_member)
}

/// Find the carried library closure from compiler-owned console edges. Keep authored
/// package roots as roots even if a carried dependency also refers to one.
fn carried_console_libraries(
    package: &AnalyzedProgram,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
) -> HashSet<PathBuf> {
    use radix_module::semantic::deprecated_io::CONSOLE;
    let Some(edges) = loaded_links else {
        return HashSet::new();
    };
    let roots: HashSet<_> = package
        .roots
        .iter()
        .filter_map(|id| package.nodes.get(id).map(|node| &node.path))
        .collect();
    let mut pending = edges
        .values()
        .filter_map(|bindings| bindings.get(CONSOLE))
        .collect::<Vec<_>>();
    let mut libraries = HashSet::new();
    while let Some(path) = pending.pop() {
        if !roots.contains(path)
            && libraries.insert(path.clone())
            && let Some(bindings) = edges.get(path)
        {
            pending.extend(bindings.values());
        }
    }
    libraries
}

/// Register direct package imports, retaining the distinction between local bodies and providers.
///
/// A resolved library path already present among package nodes is linked as a sibling for either
/// consumer. Other libraries and resolution errors participate only for interpreted consumers. With
/// explicit loaded edges, only the edge table is consulted for each import item.
fn link_package_unit_imports(
    links: &mut PackageMirLinkAccumulator,
    package: &AnalyzedProgram,
    consumer: PackageMirConsumer,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
) {
    let units_by_path = package
        .nodes
        .values()
        .map(|unit| (unit.path.clone(), unit))
        .collect::<BTreeMap<_, _>>();
    // Sibling-route product identity: the package root directory name, the
    // same derivation the package-identity computation applies.
    let sibling_product = package
        .spec
        .package_root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();

    for unit in package.nodes.values() {
        use radix_module::semantic::deprecated_io::CONSOLE;
        if let Some(site) = deprecated_console_site(&unit.path, &unit.analysis) {
            let provider = unit
                .expanded_library_imports
                .iter()
                .find(|import| import.binding == CONSOLE)
                .map(|import| &import.module);
            let sibling = if let Some(edges) = loaded_links {
                edges
                    .get(&unit.path)
                    .and_then(|bindings| bindings.get(CONSOLE))
                    .and_then(|path| units_by_path.get(path))
            } else {
                provider.and_then(|module| {
                    units_by_path.get(&crate::paths::normalize_path(&module.interface_path))
                })
            };
            if let Some(sibling) = sibling {
                link_sibling_import_item(
                    links,
                    &unit.path,
                    site.items[0].def_id,
                    sibling,
                    &sibling.export_names.iter().cloned().collect(),
                    &sibling_product,
                );
            } else if let Some(module) = provider.filter(|_| loaded_links.is_none()) {
                // The compiler-owned dependency has no external-target import to
                // delegate to. Link its body even for MIR inspection consumers.
                link_library_import_site(links, &site, module, library_resolver, library_cache);
            } else {
                links.diagnostics.push(
                    crate::package_diagnostic_error(
                        "missing linked Norma console for deprecated I/O",
                    )
                    .with_file(unit.path.display().to_string())
                    .with_arg("issue", "deprecated_io_console_dependency")
                    .with_arg("specifier", CONSOLE),
                );
            }
        }

        for item in &unit.analysis.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if let Some(loaded_links) = loaded_links {
                // Loaded packages carry authoritative binding-to-module edges. Do not rediscover
                // them from the filesystem or independently reconstruct an external library
                // closure.
                link_loaded_import_items(
                    links,
                    unit,
                    import,
                    loaded_links,
                    &units_by_path,
                    &sibling_product,
                );
                continue;
            }
            let import_path = unit.analysis.interner.resolve(import.path);
            let resolution =
                resolve_import(&package.spec, library_resolver, &unit.path, import_path);
            match resolution {
                ImportResolution::Local(target_path)
                | ImportResolution::Template {
                    path: target_path, ..
                } => {
                    let Some(sibling) = units_by_path.get(&target_path).copied() else {
                        continue;
                    };
                    link_sibling_import_items(links, unit, import, sibling, &sibling_product);
                }
                ImportResolution::Library(module) => {
                    // A `provider:module` specifier that resolves to a file
                    // already in this package is a self-import, not an
                    // external library. Keep the sibling-unit link so package
                    // tests execute the in-tree bodies instead of leaving
                    // members as package providers.
                    if let Some(sibling) = units_by_path
                        .get(&crate::paths::normalize_path(&module.interface_path))
                        .copied()
                    {
                        link_sibling_import_items(links, unit, import, sibling, &sibling_product);
                        continue;
                    }
                    // External-target lowering owns provider calls. Resolving a library import
                    // here must not imply that its source bodies will be linked for that route.
                    // The self-import case above is different: its bodies are package-owned.
                    if consumer != PackageMirConsumer::Interpreted {
                        continue;
                    }
                    link_library_import_module(
                        links,
                        unit,
                        import,
                        import_path,
                        &module,
                        library_resolver,
                        library_cache,
                    );
                }
                ImportResolution::Error(diag) => {
                    // The interpreted route needs source bodies and fails closed on resolution
                    // errors. External-target provider admission belongs to its later consumer.
                    if consumer == PackageMirConsumer::Interpreted {
                        links.diagnostics.push(diag);
                    }
                }
                ImportResolution::Unsupported => {}
            }
        }
    }
}

/// Link import bindings through explicit loaded-package edges without filesystem resolution.
///
/// Missing caller maps, bindings, and target nodes are ignored; paths are matched exactly, without
/// normalization or a filesystem fallback. Export sets come from the caller's namespace table,
/// indexed by the item's alias or declared name. All target functions and consts receive source
/// identities, but only exported names become caller targets. Unlike ordinary sibling linking,
/// this path records no parameter metadata or device routes.
fn link_loaded_import_items(
    links: &mut PackageMirLinkAccumulator,
    unit: &AnalyzedProgramNode,
    import: &radix_module::hir::HirImport,
    loaded_links: &BTreeMap<PathBuf, BTreeMap<String, PathBuf>>,
    units_by_path: &BTreeMap<PathBuf, &AnalyzedProgramNode>,
    product: &str,
) {
    let Some(unit_links) = loaded_links.get(&unit.path) else {
        return;
    };
    for import_item in &import.items {
        let binding = if import.selective {
            unit.analysis.interner.resolve(import.path)
        } else {
            unit.analysis
                .interner
                .resolve(import_item.alias.unwrap_or(import_item.name))
        };
        let Some(target_path) = unit_links.get(binding) else {
            continue;
        };
        let Some(sibling) = units_by_path.get(target_path).copied() else {
            continue;
        };
        let exports = unit
            .namespace_exports
            .get(binding)
            .cloned()
            .unwrap_or_default()
            .into_keys()
            .collect::<BTreeSet<_>>();
        link_sibling_import_item(
            links,
            &unit.path,
            import_item.def_id,
            sibling,
            &exports,
            product,
        );
    }
}

/// Copy a package import's names out of its interner before querying the mutable library cache.
///
/// The delegated site linker records refusals in `links.diagnostics` and leaves partial state
/// private to the accumulator.
fn link_library_import_module(
    links: &mut PackageMirLinkAccumulator,
    unit: &AnalyzedProgramNode,
    import: &radix_module::hir::HirImport,
    import_path: &str,
    module: &crate::library::ResolvedLibraryModule,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) {
    let site = LibraryImportSite {
        caller_path: unit.path.clone(),
        import_path: import_path.to_owned(),
        visibility: import.visibility,
        items: import
            .items
            .iter()
            .map(|item| LibraryImportSiteItem {
                def_id: item.def_id,
                binding: unit
                    .analysis
                    .interner
                    .resolve(item.alias.unwrap_or(item.name))
                    .to_owned(),
            })
            .collect(),
    };
    link_library_import_site(links, &site, module, library_resolver, library_cache);
}

/// Derive the caller-visible export set for each sibling import item and register its sources.
///
/// A selective import's export surface is stored under its import-path spelling rather than the
/// bound member name. Missing namespace metadata is treated as an empty export set.
fn link_sibling_import_items(
    links: &mut PackageMirLinkAccumulator,
    unit: &AnalyzedProgramNode,
    import: &radix_module::hir::HirImport,
    sibling: &AnalyzedProgramNode,
    product: &str,
) {
    for import_item in &import.items {
        // Derive the caller's exports under the item's effective binding; each
        // target is keyed by `(unit, import item def, member)`. A selective
        // import binds no namespace, so its surface is keyed by the import
        // path (`import_binding` in analyze.rs), not by the member's name.
        let binding = if import.selective {
            unit.analysis.interner.resolve(import.path)
        } else {
            unit.analysis
                .interner
                .resolve(import_item.alias.unwrap_or(import_item.name))
        };
        let exports = unit
            .namespace_exports
            .get(binding)
            .cloned()
            .unwrap_or_default()
            .into_keys()
            .collect::<BTreeSet<_>>();
        link_sibling_import_item(
            links,
            &unit.path,
            import_item.def_id,
            sibling,
            &exports,
            product,
        );
    }
}

/// Share one sibling's source identities across imports while exposing only `exports` to this
/// caller.
///
/// Records all top-level functions, their parameter metadata, and all const declarations, including
/// private dependencies. Device-bearing function exports also carry the supplied package product
/// name and sibling module segments as their external identity. Repeated imports reuse synthetic
/// IDs but may append duplicate const or device-route rows.
fn link_sibling_import_item(
    links: &mut PackageMirLinkAccumulator,
    caller_path: &Path,
    import_def_id: DefId,
    sibling: &AnalyzedProgramNode,
    exports: &BTreeSet<String>,
    product: &str,
) {
    links
        .namespaces
        .insert((caller_path.to_path_buf(), import_def_id), exports.clone());
    // Device-bearing siblings need the same route-to-template association as libraries so a
    // caller's generic instantiation can register a device entry. Private helper functions also
    // need source IDs because exported bodies may call them, even without a caller-visible target.
    for function in top_level_functions(sibling) {
        let synthetic = *links
            .source_rewrites
            .entry((sibling.path.clone(), function.def_id))
            .or_insert_with(|| {
                let def_id = DefId(links.next_synthetic);
                links.next_synthetic += 1;
                def_id
            });
        links
            .imported_function_params
            .entry(synthetic)
            .or_insert_with(|| ImportedFunctionParams {
                source_path: sibling.path.clone(),
                params: function.params.clone(),
            });
        if let Some(contract) =
            sibling
                .file_interface
                .exports
                .get(&function.name)
                .and_then(|export| match &export.kind {
                    radix_module::file_interface::FileExportKind::Function(callable) => {
                        callable.device.clone()
                    }
                    _ => None,
                })
        {
            links.imported_device_routes.push((
                synthetic,
                radix_mir_lower::lower::ImportedDeviceRoute {
                    identity: radix_mir::MirExternalFunctionIdentity::new(
                        product.to_owned(),
                        sibling.module_segments.clone(),
                        function.name.clone(),
                    ),
                    contract,
                },
            ));
        }
        if exports.contains(&function.name) {
            links.targets.insert(
                (caller_path.to_path_buf(), import_def_id, function.name),
                synthetic,
            );
        }
    }
    for member in top_level_consts(sibling) {
        let exported = exports.contains(&member.name);
        link_const_member(
            links,
            caller_path,
            import_def_id,
            &sibling.path,
            &member,
            exported,
        );
    }
}

/// Register a resolved library's functions, consts, and device routes for every binding at a site.
///
/// An empty item list is a no-op. Interface or analysis failures become an unsupported-library
/// diagnostic rather than exposing a partial link as success. All source functions and consts are
/// allocated, but only interface exports become caller targets. The library is appended to the
/// lowering closure once per interface path; caller-specific namespace edges are never deduplicated
/// away. Cached reads/analysis may occur even if a later step records a diagnostic.
fn link_library_import_site(
    links: &mut PackageMirLinkAccumulator,
    site: &LibraryImportSite,
    module: &crate::library::ResolvedLibraryModule,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) {
    let Some(first_item) = site.items.first() else {
        return;
    };
    let import = LibraryImportBinding {
        binding: first_item.binding.clone(),
        selective: false,
        visibility: site.visibility,
        import_span: radix_module::lexer::Span::default(),
        module: module.clone(),
    };
    let Ok(interface) = library_cached_file_interface(&import, library_resolver, library_cache)
    else {
        push_library_import_not_yet(
            &mut links.diagnostics,
            &site.caller_path,
            &site.import_path,
            PackageMirConsumer::Interpreted,
        );
        return;
    };
    // One cached analysis feeds both the function and const tables; a second
    // query would be a pure cache hit with the same fail-closed branch.
    let Ok(analysis) = library_cached_analysis(&import, library_resolver, library_cache) else {
        push_library_import_not_yet(
            &mut links.diagnostics,
            &site.caller_path,
            &site.import_path,
            PackageMirConsumer::Interpreted,
        );
        return;
    };
    let functions = collect_library_functions(links, site, analysis);
    let consts = collect_library_consts(analysis);
    let exports = interface.exports.keys().cloned().collect::<BTreeSet<_>>();
    let library_path = module.interface_path.clone();

    for item in &site.items {
        links.namespace_sources.insert(
            (site.caller_path.clone(), item.def_id),
            library_path.clone(),
        );
        links
            .namespaces
            .insert((site.caller_path.clone(), item.def_id), exports.clone());
        // Allocate every function source, not only public call targets. Private
        // functions can be reached from an exported function in the same module.
        // Join device contracts while both the source interface and synthetic template ID are
        // available. The resulting identity is independent of the importing caller and can follow
        // the template into package instantiation.
        for function in &functions {
            let synthetic = *links
                .source_rewrites
                .entry((library_path.clone(), function.def_id))
                .or_insert_with(|| {
                    let def_id = DefId(links.next_synthetic);
                    links.next_synthetic += 1;
                    def_id
                });
            // Preserve the distinction between a missing declaration and a real zero-parameter
            // function. Generated companions have no HIR item, while an explicitly declared
            // function with no parameters still needs metadata so function-value lowering can
            // recognize its linked definition.
            if function.has_hir_item {
                links
                    .imported_function_params
                    .entry(synthetic)
                    .or_insert_with(|| ImportedFunctionParams {
                        source_path: library_path.clone(),
                        params: function.params.clone(),
                    });
            }
            if let Some(contract) =
                interface
                    .exports
                    .get(&function.name)
                    .and_then(|export| match &export.kind {
                        radix_module::file_interface::FileExportKind::Function(callable) => {
                            callable.device.clone()
                        }
                        _ => None,
                    })
            {
                links.imported_device_routes.push((
                    synthetic,
                    radix_mir_lower::lower::ImportedDeviceRoute {
                        identity: radix_mir::MirExternalFunctionIdentity::new(
                            module.package.clone(),
                            module.module_path.clone(),
                            function.name.clone(),
                        ),
                        contract,
                    },
                ));
            }
            if exports.contains(&function.name) {
                links.targets.insert(
                    (site.caller_path.clone(), item.def_id, function.name.clone()),
                    synthetic,
                );
            }
        }
        // Exported initializers and bodies can reference private consts. Carry their declarations
        // for transplantation without making them namespace member targets.
        for member in &consts {
            let exported = exports.contains(&member.name);
            link_const_member(
                links,
                &site.caller_path,
                item.def_id,
                &library_path,
                member,
                exported,
            );
        }
    }

    if links
        .libraries
        .iter()
        .all(|target| target.path != module.interface_path)
    {
        links.libraries.push(LibraryLinkTarget {
            path: module.interface_path.clone(),
            import,
        });
    }
}

/// Snapshot declared top-level functions and resolvable reverse-AD companions from a library.
///
/// Declared functions retain parameter omission/default metadata in their source arenas. Generated
/// companions have no HIR parameter list and use an empty metadata vector. An unresolvable
/// companion is omitted and adds a diagnostic; other functions are still collected.
fn collect_library_functions(
    links: &mut PackageMirLinkAccumulator,
    site: &LibraryImportSite,
    analysis: &radix_module::driver::AnalyzedModule,
) -> Vec<TopLevelFunction> {
    let mut functions = analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            Some(TopLevelFunction {
                name: analysis.interner.resolve(function.name).to_owned(),
                def_id: item.def_id,
                has_hir_item: true,
                params: function
                    .params
                    .iter()
                    .map(|param| ImportedParamMeta {
                        ty: param.ty,
                        optional: param.optional,
                        default: param.default.clone(),
                    })
                    .collect(),
            })
        })
        .collect::<Vec<_>>();
    // Compiler-generated companions have no HIR item, but their source
    // DefId is the identity carried by their generated MIR function.
    // A declared companion with no resolvable symbol fails closed
    // here (stable `package_mir_companion_unresolved` identity)
    // instead of silently vanishing from the link and surfacing later
    // as an unstable runner-internal error.
    for (primal_def_id, backward) in analysis.radix_lanes.iter_backward() {
        let name = analysis
            .interner
            .resolve(backward.companion_name)
            .to_owned();
        if !companion_resolves(analysis, primal_def_id, backward) {
            push_companion_unresolved(
                &mut links.diagnostics,
                &site.caller_path,
                &site.import_path,
                &name,
                PackageMirConsumer::Interpreted,
            );
            continue;
        }
        functions.push(TopLevelFunction {
            name,
            def_id: backward.companion_def_id,
            has_hir_item: false,
            params: Vec::new(),
        });
    }
    functions
}

/// Clone every declared top-level library const in HIR order, without filtering visibility.
///
/// These declarations still require the library's type table and interner for transplantation.
fn collect_library_consts(analysis: &radix_module::driver::AnalyzedModule) -> Vec<TopLevelConst> {
    analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Constant(konst) = &item.kind else {
                return None;
            };
            Some(TopLevelConst {
                name: analysis.interner.resolve(konst.name).to_owned(),
                def_id: item.def_id,
                konst: konst.clone(),
            })
        })
        .collect::<Vec<_>>()
}

/// Check the symbol and primal prerequisites for linking a reverse-AD companion.
///
/// Requires a typed resolver symbol for the companion and a top-level HIR function for the primal,
/// with a return type and at least one parameter the shared `companion_abi::gradient_slot` plan
/// gives a slot (a tensor after access/alias peeling, or a record whose floating leaves plan a
/// `gradient_type`). A failed prerequisite returns false so collection can emit a named refusal
/// instead of installing a target whose generated body would be missing. This checks presence of a
/// symbol type, not that it is a particular function signature or a generated MIR body,
/// and a refused or unplanned record slot counts as absent.
fn companion_resolves(
    analysis: &radix_module::driver::AnalyzedModule,
    primal_def_id: DefId,
    backward: &radix_module::semantic::RadixBackward,
) -> bool {
    let Some(symbol) = analysis.resolver.get_symbol(backward.companion_def_id) else {
        return false;
    };
    if symbol.ty.is_none() {
        return false;
    }
    let Some(function) = analysis
        .hir
        .items
        .iter()
        .find_map(|item| (item.def_id == primal_def_id).then_some(&item.kind))
    else {
        return false;
    };
    let HirItemKind::Function(function) = function else {
        return false;
    };
    if function.ret_ty.is_none() {
        return false;
    }
    function.params.iter().any(|param| {
        radix_module::semantic::companion_abi::gradient_slot_type_existing(
            param.ty,
            &analysis.types,
            &analysis.interner,
        )
        .is_ok_and(|slot| slot.is_some())
    })
}

/// Expand interpreted library imports breadth-first, appending newly discovered library sources.
///
/// Interface paths deduplicate the work queue so cycles terminate, while every import site still
/// installs caller-specific targets. Cache/resolve failures add unsupported-library diagnostics and
/// traversal continues through the remaining sites.
fn link_nested_library_imports(
    links: &mut PackageMirLinkAccumulator,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) {
    // Breadth-first closure over resolved module identity. `link_library_import_site`
    // always installs the caller-specific namespace edge, while `libraries`
    // deduplicates lowering and makes import cycles finite.
    let mut library_index = 0;
    while library_index < links.libraries.len() {
        let library = links.libraries[library_index].import.clone();
        library_index += 1;
        let Ok(sites) = nested_library_import_sites(&library, library_resolver, library_cache)
        else {
            push_library_import_not_yet(
                &mut links.diagnostics,
                &library.module.interface_path,
                &library.module.package,
                PackageMirConsumer::Interpreted,
            );
            continue;
        };
        for site in sites {
            match library_resolver.resolve_from_library(&library.module, &site.import_path) {
                Ok(Some(module)) => {
                    link_library_import_site(
                        links,
                        &site,
                        &module,
                        library_resolver,
                        library_cache,
                    );
                }
                Ok(None) | Err(_) => push_library_import_not_yet(
                    &mut links.diagnostics,
                    &site.caller_path,
                    &site.import_path,
                    PackageMirConsumer::Interpreted,
                ),
            }
        }
    }
}

/// Map qualified re-export names to the already-linked child function bodies.
fn link_reexported_library_calls(
    links: &mut PackageMirLinkAccumulator,
    resolver: &LibraryResolver,
    cache: &mut LibraryInterfaceCache,
) {
    let imports: Vec<_> = links
        .libraries
        .iter()
        .map(|library| library.import.clone())
        .collect();
    // Each round follows one public edge, so nested re-exports also resolve. Restrict the
    // parent to the actual imported module; identical spellings in unrelated libraries do not
    // confer authority to call their functions.
    for _ in 0..imports.len() {
        let mut changed = false;
        for import in &imports {
            let Ok(sites) = nested_library_import_sites(import, resolver, cache) else {
                continue;
            };
            let callers: Vec<_> = links
                .namespace_sources
                .iter()
                .filter(|(_, source)| **source == import.module.interface_path)
                .map(|(key, _)| key.clone())
                .collect();
            for site in sites {
                if site.visibility != radix_module::syntax::Visibility::Public
                    || site.items.is_empty()
                {
                    continue;
                }
                for item in site.items {
                    let child_targets: Vec<_> = links
                        .targets
                        .iter()
                        .filter(|((path, def, _), _)| {
                            *path == site.caller_path && *def == item.def_id
                        })
                        .map(|((_, _, name), target)| (name.clone(), *target))
                        .collect();
                    for (path, def) in &callers {
                        for (name, target) in &child_targets {
                            let qualified = format!("{}.{}", item.binding, name);
                            if links
                                .namespaces
                                .get(&(path.clone(), *def))
                                .is_some_and(|exports| exports.contains(&qualified))
                            {
                                changed |= links
                                    .targets
                                    .insert((path.clone(), *def, qualified), *target)
                                    .is_none();
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// The compatibility import exists only as a caller-local link site.
fn deprecated_console_site(
    path: &Path,
    analysis: &radix_module::driver::AnalyzedModule,
) -> Option<LibraryImportSite> {
    use radix_module::semantic::deprecated_io::CONSOLE;
    let def_id = analysis
        .resolver
        .deprecated_io_console(&analysis.interner)?;
    Some(LibraryImportSite {
        caller_path: path.to_path_buf(),
        import_path: CONSOLE.to_owned(),
        visibility: radix_module::syntax::Visibility::Private,
        items: vec![LibraryImportSiteItem {
            def_id,
            binding: CONSOLE.to_owned(),
        }],
    })
}

/// Snapshot a cached library's HIR imports in declaration order, owning all relevant spellings.
///
/// Returns an empty vector when there are no imports and propagates a cache/analysis diagnostic on
/// failure. Every import kind is included here; the caller asks `LibraryResolver` to resolve each
/// specifier and rejects any that cannot be resolved as a library.
fn nested_library_import_sites(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<Vec<LibraryImportSite>, Diagnostic> {
    let analysis = library_cached_analysis(import, library_resolver, library_cache)?;
    let mut sites: Vec<_> = analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Import(nested) = &item.kind else {
                return None;
            };
            Some(LibraryImportSite {
                caller_path: import.module.interface_path.clone(),
                import_path: analysis.interner.resolve(nested.path).to_owned(),
                visibility: nested.visibility,
                items: nested
                    .items
                    .iter()
                    .map(|item| LibraryImportSiteItem {
                        def_id: item.def_id,
                        binding: analysis
                            .interner
                            .resolve(item.alias.unwrap_or(item.name))
                            .to_owned(),
                    })
                    .collect(),
            })
        })
        .collect();
    sites.extend(deprecated_console_site(
        &import.module.interface_path,
        analysis,
    ));
    Ok(sites)
}

/// Register cross-module struct-method targets using each caller's imported nominal identities.
///
/// Source methods are taken from HIR structs whose names occur as struct exports in their file
/// interfaces; this collection does not separately filter method visibility. A caller must carry
/// the matching imported struct identity in its resolver. Sources lacking interface identity,
/// unmatched nominals, and failed cache queries are skipped. Same-module calls need no link here.
///
/// Each source-path/method-definition pair shares one synthetic ID across callers. Keys remain
/// caller-specific because imported nominal definitions belong to the caller's analysis. This runs
/// after library closure discovery so nested library callers are included as well as package nodes.
fn link_library_method_targets(
    links: &mut PackageMirLinkAccumulator,
    package: &AnalyzedProgram,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) {
    // Phase 1: extract source-module struct → method tables. Local sibling
    // units are already in `package`; library units come from the cache. The
    // cache borrows are released after each extraction so the caller pass
    // below can re-borrow each library analysis independently.
    /// Owned source-method catalogue, separated from cache borrows used for caller lookup.
    struct SourceStruct {
        /// Source key for synthetic method allocation.
        source_path: PathBuf,
        /// Interface identity used for imported nominal lookup; `None` makes this source
        /// ineligible.
        identity: Option<radix_module::file_interface::InterfaceLibraryIdentity>,
        /// Struct export name, source method name, source method definition, and optional/default
        /// parameter metadata (when at least one parameter is optional or defaulted), in discovery
        /// order.
        methods: Vec<(String, String, DefId, Option<Vec<ImportedParamMeta>>)>,
    }
    let collect_methods =
        |interface: &radix_module::file_interface::FileInterface,
         analysis: &radix_module::driver::AnalyzedModule| {
            let mut methods = Vec::new();
            for export in interface.exports.values() {
                let radix_module::file_interface::FileExportKind::Struct(struct_export) =
                    &export.kind
                else {
                    continue;
                };
                // Interface exports carry names and signatures, not the source method DefIds
                // needed to find bodies after lowering. Join them to their declaring HIR struct.
                let Some((strukt_def_id, strukt)) = analysis.hir.items.iter().find_map(|item| {
                    let HirItemKind::Struct(strukt) = &item.kind else {
                        return None;
                    };
                    (analysis.interner.resolve(strukt.name) == struct_export.name)
                        .then_some((item.def_id, strukt))
                }) else {
                    continue;
                };
                let self_ty = analysis.types.find_struct(strukt_def_id);
                for method in &strukt.methods {
                    // Only carry metadata for methods that actually declare an optional or
                    // defaulted parameter so plain-method imports keep empty param maps and
                    // existing host MIR cache eligibility.
                    // Reserve slot 0 for the receiver to match `function_param_map` and rewritten
                    // `Call(Path(method), [self, ...])` call sites. `self_ty` is the bare nominal
                    // `Type::Struct`, and `imported_function_params_for_caller` remaps any
                    // `Type::Param` / `IndexExpr::Param` symbols into the caller's interner.
                    let optional_params = self_ty
                        .filter(|_| {
                            method
                                .func
                                .params
                                .iter()
                                .any(|param| param.optional || param.default.is_some())
                        })
                        .map(|self_ty| {
                            std::iter::once(ImportedParamMeta {
                                ty: self_ty,
                                optional: false,
                                default: None,
                            })
                            .chain(method.func.params.iter().map(|param| ImportedParamMeta {
                                ty: param.ty,
                                optional: param.optional,
                                default: param.default.clone(),
                            }))
                            .collect::<Vec<_>>()
                        });
                    methods.push((
                        struct_export.name.clone(),
                        analysis.interner.resolve(method.func.name).to_owned(),
                        method.def_id,
                        optional_params,
                    ));
                }
            }
            methods
        };
    let mut sources: Vec<SourceStruct> = Vec::new();
    for unit in package.nodes.values() {
        sources.push(SourceStruct {
            source_path: unit.path.clone(),
            identity: unit.file_interface.identity.clone(),
            methods: collect_methods(&unit.file_interface, &unit.analysis),
        });
    }
    for library in &links.libraries {
        let Ok(interface) =
            library_cached_file_interface(&library.import, library_resolver, library_cache)
        else {
            continue;
        };
        let Ok(analysis) =
            library_cached_analysis(&library.import, library_resolver, library_cache)
        else {
            continue;
        };
        sources.push(SourceStruct {
            source_path: library.path.clone(),
            identity: interface.identity.clone(),
            methods: collect_methods(&interface, analysis),
        });
    }

    // Caller-specific nominal IDs cannot be copied from the source analysis. Match each caller
    // through the interface identity and struct name, then register its own nominal/method keys.
    // Linked libraries are callers too, not just providers of source bodies.
    let register_caller = |links: &mut PackageMirLinkAccumulator,
                           caller_path: &Path,
                           resolver: &radix_module::semantic::Resolver,
                           interner: &Interner| {
        for source in &sources {
            if source.source_path == caller_path {
                continue;
            }
            let Some(identity) = source.identity.as_ref() else {
                continue;
            };
            for (struct_name, method_name, method_def_id, optional_params) in &source.methods {
                let Some(entry_nominal_def) = resolver.imported_nominal_def_id_by_name(
                    radix_module::file_interface::InterfaceNominalKind::Struct,
                    Some(identity),
                    struct_name,
                    interner,
                ) else {
                    continue;
                };
                let synthetic = *links
                    .source_rewrites
                    .entry((source.source_path.clone(), *method_def_id))
                    .or_insert_with(|| {
                        let def_id = DefId(links.next_synthetic);
                        links.next_synthetic += 1;
                        def_id
                    });
                if let Some(params) = optional_params {
                    links
                        .imported_function_params
                        .entry(synthetic)
                        .or_insert_with(|| ImportedFunctionParams {
                            source_path: source.source_path.clone(),
                            params: params.clone(),
                        });
                }
                links
                    .method_targets
                    .entry(caller_path.to_path_buf())
                    .or_default()
                    .insert((entry_nominal_def, method_name.clone()), synthetic);
            }
        }
    };

    for unit in package.nodes.values() {
        register_caller(
            links,
            &unit.path,
            &unit.analysis.resolver,
            &unit.analysis.interner,
        );
    }
    // The linked-library caller loop needs `&mut links` for synthetic
    // allocation while iterating the closure, so the target list is cloned
    // first (LibraryImportBinding is Clone).
    let library_targets: Vec<(PathBuf, LibraryImportBinding)> = links
        .libraries
        .iter()
        .map(|target| (target.path.clone(), target.import.clone()))
        .collect();
    for (path, import) in &library_targets {
        if let Ok(analysis) = library_cached_analysis(import, library_resolver, library_cache) {
            register_caller(links, path, &analysis.resolver, &analysis.interner);
        }
    }
}

/// A valid library import package MIR has not implemented yet: append its diagnostic only for an interpreted consumer.
///
/// Adds `PKG001` with issue `package_mir_library_imports_unsupported_not_yet`, the displayed caller file,
/// and the original `import` argument. External-target consumers leave `diagnostics` unchanged; the
/// helper does not print or terminate execution.
pub(super) fn push_library_import_not_yet(
    diagnostics: &mut Vec<Diagnostic>,
    unit_path: &Path,
    import_path: &str,
    consumer: PackageMirConsumer,
) {
    if consumer != PackageMirConsumer::Interpreted {
        return;
    }
    diagnostics.push(
        crate::package_diagnostic_error(format!(
            "package MIR does not yet support library imports such as `{import_path}`; use compiled package execution for this surface"
        ))
        .with_file(unit_path.display().to_string())
        .with_arg("issue", "package_mir_library_imports_unsupported_not_yet")
        .with_arg("import", import_path),
    );
}

/// Append an unresolved reverse-AD companion diagnostic only for an interpreted consumer.
///
/// Used when `companion_resolves` rejects either the companion symbol or its primal's generation
/// prerequisites. Adds `PKG001` with issue `package_mir_companion_unresolved`, caller file,
/// `import`, and `companion` arguments. External-target consumers leave the diagnostic vector
/// unchanged.
pub(super) fn push_companion_unresolved(
    diagnostics: &mut Vec<Diagnostic>,
    unit_path: &Path,
    import_path: &str,
    companion_name: &str,
    consumer: PackageMirConsumer,
) {
    if consumer != PackageMirConsumer::Interpreted {
        return;
    }
    diagnostics.push(
        crate::package_diagnostic_error(format!(
            "companion `{companion_name}` declared by library `{import_path}` has no resolvable symbol in the analysis; package MIR cannot link it"
        ))
        .with_file(unit_path.display().to_string())
        .with_arg("issue", "package_mir_companion_unresolved")
        .with_arg("import", import_path)
        .with_arg("companion", companion_name),
    );
}

/// Source function identity and argument-omission metadata before synthetic ID allocation.
///
/// This is not a callable signature: defaults still belong to the defining analysis. An empty
/// `params` vector is a known zero-parameter ABI when `has_hir_item` is true; generated companions
/// have no HIR metadata and are distinguished by the flag.
pub(super) struct TopLevelFunction {
    /// Source-interner spelling copied into an owned name for export matching.
    name: String,
    /// Definition in the source analysis; meaningful across modules only with its source path.
    def_id: DefId,
    /// Whether this function has a source HIR declaration. Generated companions do not.
    has_hir_item: bool,
    /// Source-order parameter metadata; empty for zero-parameter declarations or generated
    /// companions.
    params: Vec<ImportedParamMeta>,
}

/// Snapshot all declared top-level functions in HIR order, including module-private functions.
///
/// Names are resolved with the source interner and defaults are cloned without arena remapping. No
/// methods or generated companions are included. An empty result means no function items.
pub(super) fn top_level_functions(unit: &AnalyzedProgramNode) -> Vec<TopLevelFunction> {
    unit.analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            let name = unit.analysis.interner.resolve(function.name).to_owned();
            Some(TopLevelFunction {
                name,
                def_id: item.def_id,
                has_hir_item: true,
                params: function
                    .params
                    .iter()
                    .map(|param| ImportedParamMeta {
                        ty: param.ty,
                        optional: param.optional,
                        default: param.default.clone(),
                    })
                    .collect(),
            })
        })
        .collect()
}

/// Source-side metadata used to fill omitted arguments after a function is package-linked.
///
/// Default expressions must be transplanted into the caller's arenas before being passed to MIR
/// lowering. This is not a signature: it carries neither parameter types nor binding definitions
/// and is not sufficient to validate call arity or named-argument binding.
#[derive(Clone)]
pub(super) struct ImportedParamMeta {
    /// Parameter type in the defining module's type table.
    pub ty: TypeId,
    /// Whether callers may omit this argument, including optional markers and explicit defaults.
    pub optional: bool,
    /// Analyzed default in the defining module's arenas, or `None` when no default was declared.
    pub default: Option<HirExpression>,
}

/// Defining-module context for a linked function's parameter omission/default metadata.
///
/// Stored under a synthetic function ID. `lower.rs` locates the source analysis by `source_path`
/// and imports default expressions into each caller before supplying them to argument lowering.
#[derive(Clone)]
pub(super) struct ImportedFunctionParams {
    /// Exact package-node or linked-library path owning the metadata's types, symbols, and
    /// definitions.
    pub source_path: PathBuf,
    /// One entry per source parameter in declaration order; an empty vector is a known empty
    /// parameter list for declarations. Generated companions have no entry in the library map.
    pub params: Vec<ImportedParamMeta>,
}

/// Cloned top-level const paired with its source name and definition for later link allocation.
pub(super) struct TopLevelConst {
    /// Owned source spelling used to test export membership.
    name: String,
    /// Definition in the source analysis, not yet a package synthetic definition.
    def_id: DefId,
    /// Declaration whose initializer, type IDs, and symbols still belong to the source analysis.
    konst: HirConst,
}

/// Snapshot all declared top-level consts in HIR order, including module-private dependencies.
///
/// Names are owned strings, but cloned declarations still use the source analysis's arenas. No
/// synthetic IDs are allocated here. An empty result means the module has no constant items.
pub(super) fn top_level_consts(unit: &AnalyzedProgramNode) -> Vec<TopLevelConst> {
    unit.analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Constant(konst) = &item.kind else {
                return None;
            };
            let name = unit.analysis.interner.resolve(konst.name).to_owned();
            Some(TopLevelConst {
                name,
                def_id: item.def_id,
                konst: konst.clone(),
            })
        })
        .collect()
}

/// Link a source const for later initializer transplantation into caller HIR.
///
/// Uses the same path-qualified allocation authority as functions, so repeated imports reuse the
/// synthetic definition. Each invocation still appends a cloned source-arena declaration, including
/// for private consts needed by exported initializers or bodies. `exported` controls only the
/// caller's member lookup entry; false does not suppress source allocation or declaration carriage.
/// No initializer is evaluated or remapped here.
fn link_const_member(
    links: &mut PackageMirLinkAccumulator,
    caller_path: &Path,
    import_def_id: DefId,
    source_path: &Path,
    member: &TopLevelConst,
    exported: bool,
) {
    let synthetic = *links
        .source_rewrites
        .entry((source_path.to_path_buf(), member.def_id))
        .or_insert_with(|| {
            let def_id = DefId(links.next_synthetic);
            links.next_synthetic += 1;
            def_id
        });
    if exported {
        links.data_member_targets.insert(
            (
                caller_path.to_path_buf(),
                import_def_id,
                member.name.clone(),
            ),
            synthetic,
        );
    }
    links.data_members.push(DataMemberLink {
        synthetic,
        source_path: source_path.to_path_buf(),
        konst: member.konst.clone(),
    });
}

/// Rewrite one package node using its path and coherent analyzed state as the lookup context.
///
/// The tables must come from linking this package, not another analysis with coincident numeric
/// IDs, and `unit.path` must be the exact caller key used during linking. Mutates the node's
/// analysis exactly as `rewrite_analysis_namespace_calls` does; no source files or supplied link
/// tables are changed.
///
/// # Errors
/// Returns linked-method signature or namespace-call diagnostics. Earlier mutations are retained;
/// callers must not proceed to lowering after an error.
pub(super) fn rewrite_unit_namespace_calls(
    unit: &mut AnalyzedProgramNode,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    method_targets: &MethodCallTargets,
) -> Result<(), Vec<Diagnostic>> {
    rewrite_analysis_namespace_calls(
        &unit.path,
        &mut unit.analysis,
        targets,
        data_member_targets,
        namespaces,
        method_targets,
    )
}

/// Make a caller's linked imports explicit in HIR before MIR lowering.
///
/// `unit_path` must exactly match the caller path used to build all four link tables. HIR,
/// resolver, interner, and types must belong to the same analysis. Locale expansion adds consumer
/// spellings to local copies of the namespace tables; the supplied tables themselves are not
/// changed.
///
/// Rewrites enum variants first, then imported struct methods, shadowed namespace aliases, ordinary
/// namespace calls/const reads, and selective imports. Ordinary namespace traversal covers entry,
/// top-level function, and struct-method bodies, not declaration-level const initializers,
/// parameter defaults, field initializers, or annotations. The supporting visitor passes instead
/// use the traversal in `radix_module::hir::visit`, so their expression coverage is broader.
/// Finally, available namespace signatures restore synthetic callee types and can recover
/// unresolved catch bindings. Result types and explicit call-site type arguments survive
/// successful call rewrites.
///
/// Success means these passes reported no refusal, not that every call has a link or that MIR is
/// valid. Unknown receivers/targets can remain for subsequent lowering. This mutates HIR, interns
/// locale spellings, and interns recovered function types; it performs no I/O. Resolver and other
/// analysis side tables are not recomputed: the rewritten HIR is an input to execution lowering,
/// not a fresh semantic analysis or presentation-preservation proof.
///
/// # Errors
/// Returns package diagnostics for a linked struct method with no recoverable signature or a
/// recognized namespace call that has no supported function target. Method diagnostics stop before
/// the ordinary namespace walk. Namespace diagnostics stop before final type recovery. Neither
/// failure path rolls back earlier changes, so the caller must discard or stop using partial HIR.
pub(super) fn rewrite_analysis_namespace_calls(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    method_targets: &MethodCallTargets,
) -> Result<(), Vec<Diagnostic>> {
    // Alias expansion must precede both lookup and diagnostics. Otherwise a spelling accepted by
    // the consumer's analysis could miss its target or be reported as an unexported member.
    // Only key spellings change here; the linked source identity remains the same.
    let targets = expand_locale_namespace_targets(unit_path, analysis, targets);
    let data_member_targets =
        expand_locale_namespace_targets(unit_path, analysis, data_member_targets);
    let namespaces = expand_locale_namespace_exports(unit_path, analysis, namespaces);
    let targets = &targets;
    let data_member_targets = &data_member_targets;
    let namespaces = &namespaces;

    // Sink-into is intentionally retained as its own HIR operation so lowering can make a
    // failing write panic rather than expose the method's recoverable error. Carry the same
    // linked method targets ordinary calls use into the analyzed package identity record.
    // Package analysis stamps identities for package units only, so a linked library unit's
    // cached analysis arrives without a record and its `?.method()` lowering would otherwise
    // see no targets. An installed default record is inert for every other consumer: its
    // empty imports and module_segments gate all remaining reads.
    if method_targets
        .get(unit_path)
        .is_some_and(|methods| !methods.is_empty())
    {
        analysis
            .package_import_identities
            .get_or_insert_with(Default::default)
            .method_targets = method_targets.get(unit_path).cloned().unwrap_or_default();
    }

    // Imported enum variants already have caller-side nominal identities. Resolve their value
    // paths before the general member walk so they use variant construction, not const linking.
    rewrite_namespace_variant_members(analysis);
    // Imported spaces likewise already have caller-side nominal identities: a qualified
    // `alias.Space` receiver denotes that space domain, not a nested namespace member.
    // Resolve it to the caller's space path before the general member walk so domain
    // queries (`alias.Space.capacity()`, `ordinal(p)`), iteration, and indexing lower
    // exactly like their same-file forms instead of failing as nested namespace calls.
    rewrite_namespace_space_members(analysis);
    // Imported struct methods are definitions in another analysis, not in the caller's own method
    // table. Explicit synthetic callees let lowering resolve those bodies after package merging.
    if let Some(methods) = method_targets.get(unit_path)
        && !methods.is_empty()
    {
        // Recover signatures before replacing methods: an untyped synthetic callee would lose the
        // error continuation of a failable call, leaving its handler blocks unreachable.
        let method_function_types = synthetic_method_function_types(analysis, methods);
        let mut rewriter = LibraryMethodCallRewriter {
            types: &analysis.types,
            interner: &analysis.interner,
            methods,
            method_function_types: &method_function_types,
            diagnostics: Vec::new(),
        };
        radix_module::hir::visit::walk_program_mut(&mut rewriter, &mut analysis.hir);
        if !rewriter.diagnostics.is_empty() {
            return Err(rewriter
                .diagnostics
                .into_iter()
                .map(|message| {
                    crate::package_diagnostic_error(message)
                        .with_file(unit_path.display().to_string())
                })
                .collect());
        }
    }
    let mut diagnostics = Vec::new();
    // The compiler-owned tensor catalog applies only to the unit's own `tensor` import
    // bindings; every other receiver keeps the namespace-member diagnostics below.
    let tensor_bindings = tensor_namespace_bindings(&analysis.hir, &analysis.interner);
    let tensor_bindings = &tensor_bindings;
    // A shadowed import alias can leave a namespace receiver keyed by a local definition. Repair
    // those identities before the ordinary walk, which only recognizes import-item definitions.
    rewrite_shadowed_alias_namespace_calls(unit_path, analysis, targets, &mut diagnostics);
    if let Some(entry) = &mut analysis.hir.entry {
        rewrite_block(
            unit_path,
            entry,
            &analysis.interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            &mut diagnostics,
        );
    }
    for item in &mut analysis.hir.items {
        match &mut item.kind {
            HirItemKind::Function(function) => {
                if let Some(body) = &mut function.body {
                    rewrite_block(
                        unit_path,
                        body,
                        &analysis.interner,
                        targets,
                        data_member_targets,
                        namespaces,
                        tensor_bindings,
                        &mut diagnostics,
                    );
                }
            }
            HirItemKind::Struct(strukt) => {
                // The explicit body walk below handles functions, not struct items as a whole.
                // Include methods so a call inside an imported method implementation can itself
                // reach other linked modules.
                for method in &mut strukt.methods {
                    if let Some(body) = &mut method.func.body {
                        rewrite_block(
                            unit_path,
                            body,
                            &analysis.interner,
                            targets,
                            data_member_targets,
                            namespaces,
                            tensor_bindings,
                            &mut diagnostics,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    let selective_members = selective_member_targets(unit_path, analysis, targets);
    if !selective_members.is_empty() {
        walk_program_mut(
            &mut SelectiveMemberCallRewriter {
                synthetic: &selective_members,
            },
            &mut analysis.hir,
        );
    }

    let selective_consts = selective_member_const_targets(unit_path, analysis, data_member_targets);
    if !selective_consts.is_empty() {
        walk_program_mut(
            &mut SelectiveMemberConstRewriter {
                synthetic: &selective_consts,
            },
            &mut analysis.hir,
        );
    }

    // Do not run type recovery on a rejected rewrite. On success, restore available synthetic
    // namespace signatures so the lowerer's callee-type fallback preserves failable-call edges.
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    let method_types = synthetic_namespace_function_types(unit_path, analysis, targets);
    if !method_types.is_empty() {
        walk_program_mut(
            &mut SyntheticCalleeTypePass {
                method_types: &method_types,
            },
            &mut analysis.hir,
        );
        // The callee type recovery makes failable synthetic calls lower as
        // try-calls; a cape whose binding was typed before the rewrite can
        // still carry the unresolved `ignotum` sink — recover it from the
        // body's failable synthetic callees.
        walk_program_mut(
            &mut SyntheticCapeBindingPass {
                method_types: &method_types,
                types: &analysis.types,
            },
            &mut analysis.hir,
        );
    }

    Ok(())
}

/// Rewrite statement payloads in order, then the block's optional tail expression.
///
/// Uses the caller path/interner and link tables under `rewrite_expr`'s contract. Empty blocks are
/// unchanged. Refusals append to `diagnostics` without stopping or rolling back the block walk;
/// this helper does not run the whole-analysis callee/catch type recovery passes.
pub(super) fn rewrite_block(
    unit_path: &Path,
    block: &mut HirBlock,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for stmt in &mut block.statements {
        rewrite_stmt(
            unit_path,
            stmt,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        );
    }
    if let Some(expr) = &mut block.expr {
        rewrite_expr(
            unit_path,
            expr,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        );
    }
}

/// Rewrite a statement's expressions and nested guard bodies without changing its binding shape.
///
/// Uses the same caller context as `rewrite_expr` and appends diagnostics to the supplied sink.
/// Locals without initializers and control-only statements need no traversal. This operates on HIR
/// structure, not runtime control flow: later statements are still visited after a return.
pub(super) fn rewrite_stmt(
    unit_path: &Path,
    stmt: &mut HirStatement,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match &mut stmt.kind {
        HirStatementKind::Local(local) => {
            if let Some(init) = &mut local.init {
                rewrite_expr(
                    unit_path,
                    init,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirStatementKind::Expr(expr)
        | HirStatementKind::Return(Some(expr))
        | HirStatementKind::ReturnThread(Some(expr))
        | HirStatementKind::ReduceNext(expr) => {
            rewrite_expr(
                unit_path,
                expr,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirStatementKind::IncDec(inc_dec) => rewrite_expr(
            unit_path,
            &mut inc_dec.target,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
        HirStatementKind::Guard(custodi) => {
            for clause in &mut custodi.clauses {
                rewrite_expr(
                    unit_path,
                    &mut clause.cond,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
                rewrite_block(
                    unit_path,
                    &mut clause.body,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirStatementKind::Return(None)
        | HirStatementKind::ReturnThread(None)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop
        | HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Pass => {}
    }
}

/// Construct the direct-call kind for a linked namespace function.
///
/// Explicit call-site type arguments must survive so same-module generic lowering can instantiate
/// the linked source. Empty `type_args` remain empty for inference. Unlike an instance method, a
/// namespace receiver supplies identity only and must not become an extra runtime argument.
/// Argument/type-argument vectors are consumed with `mem::take`; the new callee reuses the
/// receiver's HIR ID and span and starts untyped pending `SyntheticCalleeTypePass`. The enclosing
/// call's conversion slot is initialized to `None`.
fn synthetic_namespace_call_kind(
    receiver: &HirExpression,
    target_def: DefId,
    type_args: &mut Vec<radix_types::TypeId>,
    args: &mut Vec<HirCallArg>,
) -> HirExpressionKind {
    let callee = HirExpression {
        id: receiver.id,
        kind: HirExpressionKind::Path(target_def),
        ty: None,
        span: receiver.span,
    };
    HirExpressionKind::Call(
        Box::new(callee),
        std::mem::take(type_args),
        std::mem::take(args),
        None,
    )
}

/// Rewrite both per-iteration conditions with the caller's namespace bindings.
fn rewrite_loop_guards(
    unit_path: &Path,
    guard: Option<&mut HirExpression>,
    filter: Option<&mut HirExpression>,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if let Some(guard) = guard {
        rewrite_expr(
            unit_path,
            guard,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        );
    }
    if let Some(filter) = filter {
        rewrite_expr(
            unit_path,
            filter,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        );
    }
}

/// Recursively rewrite supported namespace calls and const reads within one HIR expression.
///
/// `unit_path`, receiver definitions, member symbols, and `interner` must refer to the caller used
/// to build the tables. A call target replaces `Call(Field(...), ...)` or `MethodCall(...)` with a
/// direct synthetic path call, forwarding type arguments and arguments without a namespace
/// receiver. A const target replaces a field read with a synthetic path while retaining its
/// analyzed type. The enclosing expression's ID, result type, and span are preserved.
///
/// A registered namespace without a callable target adds a diagnostic, unless the call is a
/// compiler-owned tensor intrinsic on a tensor binding, which stays for MIR lower; an
/// unrecognized receiver remains for other lowering. A function target takes precedence over
/// namespace diagnostics; const reads without a target are simply left unchanged. Recursive
/// payloads continue to be visited even when diagnostics accumulate. This is a structural walk,
/// not an evaluator or a control-flow analysis; every represented branch/body is considered
/// regardless of runtime reachability.
///
/// This helper neither expands locale aliases nor rewrites selective imports, nominal methods, or
/// variants, and freshly built namespace callees have no type until whole-analysis recovery runs.
pub(super) fn rewrite_expr(
    unit_path: &Path,
    expr: &mut HirExpression,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match &mut expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            rewrite_expr(
                unit_path,
                lhs,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                rhs,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        }
        | HirExpressionKind::ShapedConversionAssign(
            radix_module::hir::HirShapedConversionAssign {
                target,
                source,
                recovery,
                ..
            },
        ) => {
            rewrite_expr(
                unit_path,
                target,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(recovery) = recovery {
                rewrite_expr(
                    unit_path,
                    recovery,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::LegacySuspend(inner)
        | HirExpressionKind::ReturnAwait(inner)
        | HirExpressionKind::Await(inner)
        | HirExpressionKind::Yield(inner)
        | HirExpressionKind::Panic(inner)
        | HirExpressionKind::Throw(inner)
        | HirExpressionKind::Comptime(inner)
        | HirExpressionKind::Format { value: inner, .. }
        | HirExpressionKind::Marked { expr: inner, .. } => rewrite_expr(
            unit_path,
            inner,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
        HirExpressionKind::Call(callee, type_args, args, _) => {
            rewrite_call_args(
                unit_path,
                args,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let HirExpressionKind::Field(receiver, method) = &callee.kind {
                // Classify the intact field callee before the generic field-read rewrite. Calls
                // use function targets; exported consts must not be mistaken for callable bodies.
                if let Some(target_def) =
                    namespace_call_target(unit_path, receiver, *method, interner, targets)
                {
                    expr.kind =
                        synthetic_namespace_call_kind(receiver, target_def, type_args, args);
                    // Arguments were already visited. The namespace receiver is only an identity,
                    // so no remaining callee expression needs recursive rewriting here.
                    return;
                }
                // Ruled tensor namespace intrinsics (`concat`, `creata`, …) are not file exports;
                // leave the call shape for MIR lower instead of diagnosing a missing export.
                if leaves_compiler_owned_tensor_namespace_method(
                    unit_path,
                    receiver,
                    *method,
                    interner,
                    namespaces,
                    tensor_bindings,
                ) {
                    return;
                }
                if let Some(message) =
                    namespace_call_diagnostic(unit_path, receiver, *method, interner, namespaces)
                {
                    diagnostics.push(message);
                    return;
                }
            }
            rewrite_expr(
                unit_path,
                callee,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            rewrite_expr(
                unit_path,
                call,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            for selected_argument in selected_arguments {
                rewrite_expr(
                    unit_path,
                    selected_argument,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
            rewrite_expr(
                unit_path,
                receiver,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_call_args(
                unit_path,
                args,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(target_def) =
                namespace_call_target(unit_path, receiver, *method, interner, targets)
            {
                expr.kind = synthetic_namespace_call_kind(receiver, target_def, type_args, args);
            } else if leaves_compiler_owned_tensor_namespace_method(
                unit_path,
                receiver,
                *method,
                interner,
                namespaces,
                tensor_bindings,
            ) {
                // Keep MethodCall so mir-lower can emit TensorConcat / creata / structa.
            } else if let Some(message) =
                namespace_call_diagnostic(unit_path, receiver, *method, interner, namespaces)
            {
                diagnostics.push(message);
            }
        }
        HirExpressionKind::Field(object, field) => {
            // A namespace const or function is a value reference, not a call. Const initializers
            // are transplanted before lowering; function paths resolve through the linked source
            // definition when MIR assembles the package.
            if let Some(target_def) = namespace_data_member_target(
                unit_path,
                object,
                *field,
                interner,
                data_member_targets,
            ) {
                expr.kind = HirExpressionKind::Path(target_def);
                return;
            }
            if let Some(target_def) =
                namespace_call_target(unit_path, object, *field, interner, targets)
            {
                expr.kind = HirExpressionKind::Path(target_def);
                return;
            }
            rewrite_expr(
                unit_path,
                object,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Index(object, index) => {
            rewrite_expr(
                unit_path,
                object,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                index,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            rewrite_expr(
                unit_path,
                object,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_optional_chain(
                unit_path,
                chain,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::NonNull(object, chain) => {
            rewrite_expr(
                unit_path,
                object,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_non_null_chain(
                unit_path,
                chain,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Block(block) => {
            rewrite_block(
                unit_path,
                block,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            rewrite_expr(
                unit_path,
                cond,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_block(
                unit_path,
                then_block,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(cape) = then_catch {
                rewrite_cape(
                    unit_path,
                    cape,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            if let Some(block) = else_block {
                rewrite_block(
                    unit_path,
                    block,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for scrutinee in scrutinees {
                rewrite_expr(
                    unit_path,
                    scrutinee,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            for arm in arms {
                rewrite_casu_arm(
                    unit_path,
                    arm,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::PolicyDispatch { arms, .. } => {
            for arm in arms {
                rewrite_expr(
                    unit_path,
                    &mut arm.body,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::PolicyTest { .. } => {}
        HirExpressionKind::For {
            iter: iterable,
            body: block,
            guard,
            filter,
            ..
        } => {
            rewrite_expr(
                unit_path,
                iterable,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_loop_guards(
                unit_path,
                guard.as_mut().map(|g| g.cond.as_mut()),
                filter.as_deref_mut(),
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_block(
                unit_path,
                block,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::ForLockstep {
            sources,
            body,
            guard,
            filter,
            ..
        } => {
            for source in sources {
                rewrite_expr(
                    unit_path,
                    source,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            rewrite_loop_guards(
                unit_path,
                guard.as_mut().map(|g| g.cond.as_mut()),
                filter.as_deref_mut(),
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_block(
                unit_path,
                body,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::ForFields {
            source,
            authored_body,
            steps,
            guard,
            filter,
            ..
        } => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_loop_guards(
                unit_path,
                guard.as_mut().map(|g| g.cond.as_mut()),
                filter.as_deref_mut(),
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_block(
                unit_path,
                authored_body,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            for step in steps {
                rewrite_block(
                    unit_path,
                    &mut step.body,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        // A field map's source, authored body, and checked step bodies can
        // each contain a linked call, exactly like the walk above.
        HirExpressionKind::MapFields {
            source,
            additional,
            authored_body,
            steps,
            ..
        } => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            for (source, _, _) in additional {
                rewrite_expr(
                    unit_path,
                    source,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            rewrite_block(
                unit_path,
                authored_body,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            for step in steps {
                rewrite_block(
                    unit_path,
                    &mut step.body,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        // Every Cartesian range extent can contain a linked call, just like the loop body. This
        // traversal adds no equal-length policy: range products are not lockstep iteration.
        HirExpressionKind::ForRange { ranges, body, .. } => {
            for range in ranges {
                rewrite_expr(
                    unit_path,
                    range,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            rewrite_block(
                unit_path,
                body,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Reduction {
            source,
            group,
            body,
            identity,
            ..
        } => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(group) = group {
                rewrite_expr(
                    unit_path,
                    group,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            if let Some(body) = body {
                rewrite_block(
                    unit_path,
                    body,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            if let Some(identity) = identity {
                rewrite_expr(
                    unit_path,
                    identity,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::CarriedReduction { init, walk, .. } => {
            rewrite_expr(
                unit_path,
                init,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                walk,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::CarriedReduce { init, nest, .. } => {
            rewrite_expr(
                unit_path,
                init,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                nest,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Scan {
            source,
            group,
            body,
            ..
        } => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(group) = group {
                rewrite_expr(
                    unit_path,
                    group,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
            rewrite_block(
                unit_path,
                body,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Sort { source, body, .. } => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(body) = body {
                rewrite_block(
                    unit_path,
                    body,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::SortKeys { source, range, .. } => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(range) = range {
                rewrite_expr(
                    unit_path,
                    &mut range.expr,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::ShapedCompare(compare) => {
            let (left, right) = compare.operands.both_mut();
            rewrite_expr(
                unit_path,
                left,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                right,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            rewrite_expr(
                unit_path,
                start,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                end,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(step) = step {
                rewrite_expr(
                    unit_path,
                    step,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Array(elements) => {
            for element in elements {
                match element {
                    radix_module::hir::HirArrayElement::Expr(expr)
                    | radix_module::hir::HirArrayElement::Spread(expr) => {
                        rewrite_expr(
                            unit_path,
                            expr,
                            interner,
                            targets,
                            data_member_targets,
                            namespaces,
                            tensor_bindings,
                            diagnostics,
                        );
                    }
                    radix_module::hir::HirArrayElement::Infer(_) => {}
                }
            }
        }
        HirExpressionKind::Struct(_, fields) => {
            for (_, value) in fields {
                rewrite_expr(
                    unit_path,
                    value,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Tuple(items, _) | HirExpressionKind::FormatCall(_, items) => {
            for item in items {
                rewrite_expr(
                    unit_path,
                    item,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Assert(cond, message) => {
            rewrite_expr(
                unit_path,
                cond,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(message) = message {
                rewrite_expr(
                    unit_path,
                    message,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Handled { body, catch } => {
            rewrite_block(
                unit_path,
                body,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_cape(
                unit_path,
                catch,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        // Error capture changes runtime control flow, not the namespace identities inside its body.
        HirExpressionKind::Trap(body) => rewrite_block(
            unit_path,
            body,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
        HirExpressionKind::CallDefault { body, default, .. } => {
            rewrite_block(
                unit_path,
                body,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            rewrite_expr(
                unit_path,
                default,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::Closure(_, _, _, body) => rewrite_expr(
            unit_path,
            body,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(entries) = entries {
                for entry in entries {
                    rewrite_object_field(
                        unit_path,
                        entry,
                        interner,
                        targets,
                        data_member_targets,
                        namespaces,
                        tensor_bindings,
                        diagnostics,
                    );
                }
            }
        }
        HirExpressionKind::Conversion {
            source, recovery, ..
        }
        | HirExpressionKind::ShapedConversion(radix_module::hir::HirShapedConversion {
            source,
            recovery,
            ..
        }) => {
            rewrite_expr(
                unit_path,
                source,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
            if let Some(recovery) = recovery {
                rewrite_expr(
                    unit_path,
                    recovery,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Route { opener, .. } => {
            if let Some(opener) = opener {
                rewrite_expr(
                    unit_path,
                    opener,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Deref(inner)
        | HirExpressionKind::Widen { operand: inner, .. }
        | HirExpressionKind::TypeCheck { expr: inner, .. } => {
            rewrite_expr(
                unit_path,
                inner,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        HirExpressionKind::CopyInto { target, value } => {
            for part in [target, value] {
                rewrite_expr(
                    unit_path,
                    part,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::SinkInto { sink, item } => {
            for part in [sink, item] {
                rewrite_expr(
                    unit_path,
                    part,
                    interner,
                    targets,
                    data_member_targets,
                    namespaces,
                    tensor_bindings,
                    diagnostics,
                );
            }
        }
        HirExpressionKind::PointConstruct { fields, .. } => {
            for field in fields {
                match &mut field.key {
                    radix_module::hir::HirObjectKey::Computed(expr)
                    | radix_module::hir::HirObjectKey::Spread(expr) => {
                        rewrite_expr(
                            unit_path,
                            expr,
                            interner,
                            targets,
                            data_member_targets,
                            namespaces,
                            tensor_bindings,
                            diagnostics,
                        );
                    }
                    radix_module::hir::HirObjectKey::Ident(_)
                    | radix_module::hir::HirObjectKey::String(_) => {}
                }
                if let Some(value) = &mut field.value {
                    rewrite_expr(
                        unit_path,
                        value,
                        interner,
                        targets,
                        data_member_targets,
                        namespaces,
                        tensor_bindings,
                        diagnostics,
                    );
                }
            }
        }
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Embed(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::ReadLine
        | HirExpressionKind::SpaceSpecialize { .. }
        | HirExpressionKind::Error => {}
    }
}

/// Clone a target table and add caller-locale aliases for this unit's imported export names.
///
/// Starts from a clone and adds or updates only this caller's surface-name keys. Definitions absent
/// from the resolver are skipped. Resolving canonical names can intern new symbols, so entries are
/// processed in stable import-definition/name order. Values support function and const target
/// tables.
fn expand_locale_namespace_targets<V: Clone>(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    table: &HashMap<(PathBuf, DefId, String), V>,
) -> HashMap<(PathBuf, DefId, String), V> {
    let mut expanded = table.clone();
    // Interning into the unit interner below is order-sensitive: walk the
    // std `HashMap` in key order, never in its per-process seeded order.
    let mut entries: Vec<_> = table.iter().filter(|(key, _)| key.0 == unit_path).collect();
    entries.sort_by(|a, b| (a.0.1.0, &a.0.2).cmp(&(b.0.1.0, &b.0.2)));
    for ((path, def, name), value) in entries {
        let Some(symbol) = analysis.resolver.get_symbol(*def) else {
            continue;
        };
        let canonical = analysis.interner.intern(name);
        let surface = analysis
            .resolver
            .imported_export_surface_name(symbol.name, canonical);
        let surface_name = analysis.interner.resolve(surface).to_owned();
        if &surface_name != name {
            // A translated re-export must not replace a direct member with the same spelling.
            expanded
                .entry((path.clone(), *def, surface_name))
                .or_insert_with(|| value.clone());
        }
    }
    expanded
}

/// Add caller-locale export spellings to a cloned namespace-recognition table.
///
/// Both canonical and surface names must be recognized by diagnostics, just as they are by target
/// lookup. Definitions missing from the resolver are skipped; names and unrelated callers remain
/// intact. Sorting import definitions keeps any interner growth independent of hash iteration.
fn expand_locale_namespace_exports(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    namespaces: &NamespaceExports,
) -> NamespaceExports {
    let mut expanded = namespaces.clone();
    // Interning into the unit interner below is order-sensitive: walk the
    // std `HashMap` in key order, never in its per-process seeded order.
    let mut entries: Vec<_> = namespaces
        .iter()
        .filter(|(key, _)| key.0 == unit_path)
        .collect();
    entries.sort_by_key(|(key, _)| key.1.0);
    for ((path, def), names) in entries {
        let Some(symbol) = analysis.resolver.get_symbol(*def) else {
            continue;
        };
        let extra = names
            .iter()
            .filter_map(|name| {
                let canonical = analysis.interner.intern(name);
                let surface = analysis
                    .resolver
                    .imported_export_surface_name(symbol.name, canonical);
                let surface_name = analysis.interner.resolve(surface).to_owned();
                (surface_name != *name).then_some(surface_name)
            })
            .collect::<BTreeSet<_>>();
        if !extra.is_empty() {
            expanded
                .entry((path.clone(), *def))
                .or_default()
                .extend(extra);
        }
    }
    expanded
}

/// Look up a synthetic function for a direct namespace receiver and member symbol.
///
/// Requires the caller's interner and exact link-table path. Only `Path(import_def)` receivers are
/// eligible. `None` means a different receiver shape or no exact caller/import/member key; it does
/// not itself diagnose an unsupported call or prove that the receiver is not a namespace.
pub(super) fn namespace_call_target(
    unit_path: &Path,
    receiver: &HirExpression,
    method: Symbol,
    interner: &Interner,
    targets: &NamespaceCallTargets,
) -> Option<DefId> {
    let HirExpressionKind::Path(namespace_def) = &receiver.kind else {
        return None;
    };
    let method_name = interner.resolve(method).to_owned();
    targets
        .get(&(unit_path.to_path_buf(), *namespace_def, method_name))
        .copied()
}

/// Look up the synthetic const for a direct namespace member read.
///
/// `receiver` must be `Path(import_def)` and `member` must belong to the caller's `interner`.
/// `None` means another receiver shape or no exact caller-path/import/member entry. This performs
/// no mutation or diagnostic emission and does not accept callable targets.
pub(super) fn namespace_data_member_target(
    unit_path: &Path,
    receiver: &HirExpression,
    member: Symbol,
    interner: &Interner,
    targets: &NamespaceDataMemberTargets,
) -> Option<DefId> {
    let HirExpressionKind::Path(namespace_def) = &receiver.kind else {
        return None;
    };
    let member_name = interner.resolve(member).to_owned();
    targets
        .get(&(unit_path.to_path_buf(), *namespace_def, member_name))
        .copied()
}

/// Whether this call is a compiler-owned `tensor` namespace intrinsic, not a linked export.
///
/// Semantic analysis admits catalog rows such as `concat` / `creata` / `structa` on the `tensor`
/// binding even when `norma:tensor` does not export them. Package MIR must leave those MethodCall
/// shapes intact so `radix-mir-lower` can emit the ruled intrinsics; diagnosing
/// `namespace_member_not_exported` would refuse programs that already typecheck. The bypass is
/// therefore keyed on both halves of that recognition: the receiver path must be a namespace
/// registered for this caller under `(unit_path, namespace_def)` in the exports map, and it must
/// be one of the unit's tensor import bindings (`tensor_namespace_bindings`). Any other receiver
/// keeps the ordinary `namespace_call_diagnostic` classification instead of swallowing it.
fn leaves_compiler_owned_tensor_namespace_method(
    unit_path: &Path,
    receiver: &HirExpression,
    method: Symbol,
    interner: &Interner,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
) -> bool {
    let HirExpressionKind::Path(namespace_def) = &receiver.kind else {
        return false;
    };
    if !tensor_bindings.contains(namespace_def) {
        return false;
    }
    if !namespaces.contains_key(&(unit_path.to_path_buf(), *namespace_def)) {
        return false;
    }
    let method_name = interner.resolve(method);
    radix_module::intrinsics::lookup_namespace_method_by_name("tensor", method_name).is_some()
}

/// Collect the import bindings that own the compiler-owned `tensor` namespace catalog.
///
/// The import path, not the caller's binding spelling, identifies the bridge.
fn tensor_namespace_bindings(
    hir: &radix_module::hir::HirModule,
    interner: &Interner,
) -> HashSet<DefId> {
    let mut bindings = HashSet::new();
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let bridge = !import.selective
            && import.target.is_none()
            && matches!(
                interner.resolve(import.path),
                "norma:tensor" | "faber:tensor"
            );
        for import_item in &import.items {
            if bridge {
                bindings.insert(import_item.def_id);
            }
        }
    }
    bindings
}

/// Describe a recognized namespace call that failed function-target lookup.
///
/// Call only after `namespace_call_target` returned `None`: an exported name is classified as a
/// non-function here without independently consulting the call table. Reasons distinguish
/// `non_function_namespace_member`, `namespace_member_not_exported`, and `nested_namespace_call`.
/// The returned `PKG001` diagnostic includes the caller file, `reason`, and `member` arguments;
/// it does not add a source-expression span or an `issue` argument. `None` means the receiver is
/// not a path/field chain or its root has no namespace export entry. Even an empty registered
/// export set is sufficient to recognize a namespace and report failure.
pub(super) fn namespace_call_diagnostic(
    unit_path: &Path,
    receiver: &HirExpression,
    method: radix_module::lexer::Symbol,
    interner: &Interner,
    namespaces: &NamespaceExports,
) -> Option<Diagnostic> {
    let (namespace_def, mut fields) = namespace_receiver_path(receiver, interner)?;
    let exports = namespaces.get(&(unit_path.to_path_buf(), namespace_def))?;
    let method_name = interner.resolve(method).to_owned();
    let diagnostic = |message: String, reason: &'static str, member: &str| {
        crate::package_diagnostic_error(message)
            .with_file(unit_path.display().to_string())
            .with_arg("reason", reason)
            .with_arg("member", member)
    };
    // A valid namespace call package MIR has not implemented yet.
    let not_yet = diagnostic;
    if fields.is_empty() {
        if exports.contains(&method_name) {
            return Some(not_yet(
                format!(
                    "package MIR does not yet support non-function namespace member `{method_name}`"
                ),
                "non_function_namespace_member",
                &method_name,
            ));
        }
        return Some(diagnostic(
            format!("namespace does not export `{method_name}`"),
            "namespace_member_not_exported",
            &method_name,
        ));
    }
    fields.push(method_name);
    let qualified = fields.join(".");
    Some(not_yet(
        format!("package MIR does not yet support nested namespace call `{qualified}`"),
        "nested_namespace_call",
        &qualified,
    ))
}

/// Decompose a path-rooted field chain into its root definition and ordered field spellings.
///
/// A bare path yields an empty vector. `None` means any non-path/non-field receiver occurs in the
/// chain. Symbols must belong to `interner`; this only recognizes shape, not namespace membership.
pub(super) fn namespace_receiver_path(
    expr: &HirExpression,
    interner: &Interner,
) -> Option<(DefId, Vec<String>)> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some((*def_id, Vec::new())),
        HirExpressionKind::Field(object, field) => {
            let (def_id, mut fields) = namespace_receiver_path(object, interner)?;
            fields.push(interner.resolve(*field).to_owned());
            Some((def_id, fields))
        }
        _ => None,
    }
}

/// Replace namespace enum-variant value reads with the resolver's caller-side variant paths.
///
/// Imported file-interface metadata supplies the variant definitions. Only fields whose receiver is
/// a path and whose namespace/member pair resolves as a variant change. The expression retains its
/// analyzed enum type so lowering can construct the aggregate using caller nominal metadata;
/// unresolved fields are left for the other member passes or later lowering.
fn rewrite_namespace_variant_members(analysis: &mut radix_module::driver::AnalyzedModule) {
    /// Use imported variant identities rather than allocating source-function/const identities.
    struct VariantMemberRewriter<'a> {
        /// Resolver from the same analysis as the HIR being visited.
        resolver: &'a Resolver,
    }

    impl HirVisitorMut for VariantMemberRewriter<'_> {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::Field(object, field) = &expr.kind
                && let HirExpressionKind::Path(namespace_def) = &object.kind
                && let Some(namespace) = self
                    .resolver
                    .get_symbol(*namespace_def)
                    .map(|symbol| symbol.name)
                && let Some((variant_def, _ty)) =
                    self.resolver.namespace_file_variant(namespace, *field)
            {
                // Variants already belong to the caller's imported nominal metadata, unlike
                // linked function/const sources. Preserve the analyzed enum type so `lower_path`
                // can build the caller's aggregate rather than trying to import a source value.
                expr.kind = HirExpressionKind::Path(variant_def);
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut rewriter = VariantMemberRewriter {
        resolver: &analysis.resolver,
    };
    rewriter.visit_program_mut(&mut analysis.hir);
}

/// Replace qualified imported-space references with the resolver's caller-side space paths.
///
/// Imported file-interface metadata supplies the space definition, mirroring
/// `space_iteration_source_type` in semantic analysis: a `Field(Path(namespace), member)`
/// whose member resolves through `namespace_file_type_def` to a `Space` symbol denotes that
/// domain. Only such fields change; other namespace members are left for the ordinary
/// namespace-call and const passes. The expression retains its analyzed type (a `Space`
/// type where analysis stamped one) so domain-query and iteration lowering see the same
/// receiver shape as a same-file space reference.
fn rewrite_namespace_space_members(analysis: &mut radix_module::driver::AnalyzedModule) {
    /// Use imported space identities rather than allocating source identities.
    struct SpaceMemberRewriter<'a> {
        /// Resolver from the same analysis as the HIR being visited.
        resolver: &'a Resolver,
    }

    impl HirVisitorMut for SpaceMemberRewriter<'_> {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            // A bare selective-import (or co-located test section) space binding denotes
            // its nominal space through the selective-import index. Resolve the path so
            // domain queries on it lower like same-file receivers instead of being
            // classified as namespace calls on the import binding.
            if let HirExpressionKind::Path(def) = &expr.kind
                && let Some(space_def) = self.resolver.bare_space_def_id(*def)
                && space_def != *def
            {
                expr.kind = HirExpressionKind::Path(space_def);
            }
            if let HirExpressionKind::Field(object, field) = &expr.kind
                && let HirExpressionKind::Path(namespace_def) = &object.kind
                && let Some(namespace) = self
                    .resolver
                    .get_symbol(*namespace_def)
                    .map(|symbol| symbol.name)
                && let Some(space_def) = self.resolver.namespace_file_type_def(namespace, *field)
                && self
                    .resolver
                    .get_symbol(space_def)
                    .is_some_and(|symbol| symbol.kind == radix_module::semantic::SymbolKind::Space)
            {
                // The qualified form already resolved during analysis; the bare path is the
                // same domain reference the same-file spelling produces.
                expr.kind = HirExpressionKind::Path(space_def);
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut rewriter = SpaceMemberRewriter {
        resolver: &analysis.resolver,
    };
    rewriter.visit_program_mut(&mut analysis.hir);
}

/// Recover synthetic call targets when a namespace alias is represented by a local definition.
///
/// All borrowed semantic tables must describe the HIR being visited. The import/name indexes are
/// prepared by `rewrite_shadowed_alias_namespace_calls`; this is not a general name-based overload
/// search. Only HIR-synthetic receivers are protected by the intrinsic/local-method guard; the
/// resolver-symbol branch accepts module/local symbols by binding spelling without that guard.
/// Rewrites retain the call result type and leave new callee types for the later
/// namespace-signature recovery pass.
pub(super) struct ShadowedAliasRewriter<'a> {
    /// Caller path scoping every target lookup and any caller-owned diagnostics.
    pub(super) unit_path: &'a Path,
    /// Caller symbol table, used when the receiver is not a HIR-synthetic binding.
    pub(super) resolver: &'a Resolver,
    /// Caller interner owning method symbols and binding names.
    pub(super) interner: &'a Interner,
    /// Linked namespace functions keyed by caller path, import definition, and member spelling.
    pub(super) targets: &'a NamespaceCallTargets,
    /// Effective import binding spelling to its caller-side import-item definition.
    pub(super) imports: &'a HashMap<String, DefId>,
    /// HIR definition to binding symbol, including params, locals, patterns, handlers, and loops.
    /// HIR-synthetic definitions need this index because resolver lookup may not provide a symbol.
    pub(super) local_names: &'a HashMap<DefId, Symbol>,
    /// Caller type arena used to distinguish genuine methods from shadowed namespace references.
    pub(super) types: &'a TypeTable,
    /// `(owner definition, method symbol)` pairs collected for this module's struct and interface
    /// declarations. The current guard consults struct and applied-struct receivers; these names
    /// are compared as symbols in the caller interner, not normalized by spelling.
    pub(super) genus_methods: &'a HashSet<(DefId, Symbol)>,
    /// Borrowed diagnostic sink; the current visitor and lookup do not append to it.
    pub(super) diagnostics: &'a mut Vec<Diagnostic>,
}
impl ShadowedAliasRewriter<'_> {
    /// Return a shadowed alias's linked function target, leaving directly keyed calls to the main
    /// walk.
    ///
    /// Requires a path receiver. HIR-synthetic receivers use `local_names` and must not resolve a
    /// genuine method on their type. Other receivers require a resolver `Module` or `Local` symbol
    /// whose spelling matches an import binding. `arg_count` is used only for intrinsic-method
    /// recognition, not target arity checking. `None` also covers missing names, types of symbol
    /// other than module/local, or absent link entries; this lookup emits no diagnostic.
    pub(super) fn import_target(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arg_count: usize,
    ) -> Option<DefId> {
        let HirExpressionKind::Path(def) = &receiver.kind else {
            return None;
        };
        // The main rewrite already handles directly-keyed receivers.
        if namespace_call_target(
            self.unit_path,
            receiver,
            method,
            self.interner,
            self.targets,
        )
        .is_some()
        {
            return None;
        }
        // Match the receiver's own binding name, never all imports exporting the same method.
        // Otherwise an ordinary local method call could be captured by an unrelated namespace.
        // HIR-synthetic bindings need the HIR name index rather than resolver-symbol lookup.
        if def.is_hir_synthetic() {
            let binding_name = self.local_names.get(def).copied()?;
            let local_name = self.interner.resolve(binding_name).to_owned();
            let import_def = self.imports.get(&local_name).copied()?;
            // Guard: a genuine method call on the receiver's own type is not
            // a namespace reference and must not be rewritten, even when the
            // receiver's name shadows an import binding and the module exports
            // the same method name.
            if self.method_resolves_on_receiver_type(receiver, method, arg_count) {
                return None;
            }
            let method_name = self.interner.resolve(method).to_owned();
            return self
                .targets
                .get(&(self.unit_path.to_path_buf(), import_def, method_name))
                .copied();
        }
        // Only Module symbols (import namespaces) — or locals that shadow
        // one (the name-based resolution below then matches the import
        // binding, mirroring the analysis's namespace-member intent).
        let symbol = self.resolver.get_symbol(*def)?;
        if !matches!(
            symbol.kind,
            radix_module::semantic::SymbolKind::Module | radix_module::semantic::SymbolKind::Local
        ) {
            return None;
        }
        if matches!(symbol.kind, radix_module::semantic::SymbolKind::Local)
            && self.method_resolves_on_receiver_type(receiver, method, arg_count)
        {
            return None;
        }
        let name = self.interner.resolve(symbol.name).to_owned();
        let import_def = self.imports.get(&name).copied()?;
        let import_receiver = HirExpression {
            id: receiver.id,
            kind: HirExpressionKind::Path(import_def),
            ty: None,
            span: receiver.span,
        };
        namespace_call_target(
            self.unit_path,
            &import_receiver,
            method,
            self.interner,
            self.targets,
        )
    }

    /// Protect local receivers with a recognized intrinsic or local struct method.
    ///
    /// Peels one alias layer, checks the intrinsic registry with the argument count, then checks a
    /// struct or applied-struct owner in `genus_methods`. Missing types and other shapes return
    /// false; this is a guard for the rewrite, not full method resolution or recursive type
    /// normalization.
    fn method_resolves_on_receiver_type(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arg_count: usize,
    ) -> bool {
        let Some(ty) = receiver.ty else {
            return false;
        };
        let method_name = self.interner.resolve(method).to_owned();
        let normalized = match self.types.get(ty) {
            Type::Alias(_, inner) => self.types.get(*inner),
            other => other,
        };
        if radix_module::intrinsics::lookup_method_for_type(normalized, &method_name, arg_count)
            .is_some()
        {
            return true;
        }
        let struct_def = match normalized {
            Type::Struct(def_id) => Some(*def_id),
            Type::Applied(base, _) => match self.types.get(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        };
        struct_def.is_some_and(|def| self.genus_methods.contains(&(def, method)))
    }
}
impl HirVisitorMut for ShadowedAliasRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        match &mut expr.kind {
            HirExpressionKind::Call(callee, _, args, _) => {
                if let HirExpressionKind::Field(receiver, method) = &callee.kind
                    && let Some(synthetic) = self.import_target(receiver, *method, args.len())
                {
                    **callee = HirExpression {
                        id: receiver.id,
                        kind: HirExpressionKind::Path(synthetic),
                        ty: None,
                        span: receiver.span,
                    };
                }
            }
            HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
                if let Some(synthetic) = self.import_target(receiver, *method, args.len()) {
                    let call_args = std::mem::take(args);
                    let callee = HirExpression {
                        id: receiver.id,
                        kind: HirExpressionKind::Path(synthetic),
                        ty: None,
                        span: receiver.span,
                    };
                    *expr = HirExpression {
                        id: expr.id,
                        kind: HirExpressionKind::Call(
                            Box::new(callee),
                            std::mem::take(type_args),
                            call_args,
                            None,
                        ),
                        ty: expr.ty,
                        span: expr.span,
                    };
                }
            }
            _ => {}
        }
        walk_expr_mut(self, expr);
    }
}

/// Recover namespace calls whose receiver path carries a shadowing local's definition.
///
/// The ordinary namespace walk only keys import-item definitions. Build import binding names,
/// HIR-introduced definition names, and local nominal method names so `ShadowedAliasRewriter` can
/// recover the receiver's own import without sweeping unrelated namespaces. No imports means no
/// work. This mutates HIR but the current rewriter does not append to the supplied diagnostic sink.
fn rewrite_shadowed_alias_namespace_calls(
    unit_path: &Path,
    analysis: &mut radix_module::driver::AnalyzedModule,
    targets: &NamespaceCallTargets,
    diagnostics: &mut Vec<Diagnostic>,
) {
    // Import binding name → import item def id.
    let mut imports: HashMap<String, DefId> = HashMap::new();
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        for import_item in &import.items {
            let binding = analysis
                .interner
                .resolve(import_item.alias.unwrap_or(import_item.name))
                .to_owned();
            imports.insert(binding, import_item.def_id);
        }
    }
    if imports.is_empty() {
        return;
    }
    // HIR lowering introduces bindings that resolver-symbol lookup does not cover. The definition
    // visitor recovers their names without trying to infer a binding from uses of the receiver.
    let mut local_names: HashMap<DefId, Symbol> = HashMap::new();
    {
        let mut collector = LocalNameCollector {
            names: &mut local_names,
        };
        collector.visit_program(&analysis.hir);
    }
    // Keep owner identity as well as the method name: a method on an unrelated local struct must
    // not protect a shadowing receiver whose own type has no such method. Interface declarations
    // are collected too, but the current guard only extracts struct owners from receiver types.
    let mut genus_methods: HashSet<(DefId, Symbol)> = HashSet::new();
    for item in &analysis.hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    genus_methods.insert((item.def_id, method.func.name));
                }
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    genus_methods.insert((item.def_id, method.name));
                }
            }
            _ => {}
        }
    }
    let mut rewriter = ShadowedAliasRewriter {
        unit_path,
        resolver: &analysis.resolver,
        interner: &analysis.interner,
        targets,
        imports: &imports,
        local_names: &local_names,
        types: &analysis.types,
        genus_methods: &genus_methods,
        diagnostics,
    };
    rewriter.visit_program_mut(&mut analysis.hir);
}

/// Collect every `DefId → Symbol` definition introduction in a program.
///
/// The HIR visitor's `visit_def` fires for items, parameters, locals, patterns, imports, methods,
/// fields, handlers, and loop bindings — exactly the bindings a synthetic method-call receiver can
/// carry.
struct LocalNameCollector<'a> {
    /// Definition/name index in the visited analysis; repeated definitions overwrite earlier
    /// entries.
    names: &'a mut HashMap<DefId, Symbol>,
}
impl radix_module::hir::visit::HirVisitor for LocalNameCollector<'_> {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.insert(def_id, name);
    }
}

/// Rewrite method calls on linked source structs into typed synthetic-path calls.
///
/// `receiver.method(args)` where `receiver`'s type is a linked library nominal becomes
/// `Path(synthetic)(receiver, args)`: the receiver becomes the first positional argument (the
/// source method's lowered function takes it as its first parameter). The synthetic definition was
/// allocated by `link_library_method_targets` for that source method, so the merged program can
/// resolve the call through the shared source key. Both library and sibling-package structs can
/// participate. Unlinked methods remain unchanged; linked methods lacking signatures are refused.
struct LibraryMethodCallRewriter<'a> {
    /// Caller arena used to peel receiver wrappers and identify imported nominal structs.
    types: &'a radix_module::semantic::TypeTable,
    /// Caller interner owning method-name symbols.
    interner: &'a Interner,
    /// Caller nominal struct definition and method spelling to synthetic source definition.
    methods: &'a HashMap<(DefId, String), DefId>,
    /// Recovered function types in `types`, including their error result. A linked method missing
    /// from this map produces a diagnostic instead of an untyped synthetic callee.
    method_function_types: &'a HashMap<(DefId, String), radix_types::TypeId>,
    /// Signature-recovery refusals converted to file-scoped package diagnostics by the caller.
    diagnostics: Vec<String>,
}

impl LibraryMethodCallRewriter<'_> {
    /// Resolve a receiver's struct identity, or return `None` if it has no type or no struct
    /// payload.
    fn receiver_struct_def(&self, receiver: &HirExpression) -> Option<DefId> {
        self.receiver_struct_def_from_ty(receiver.ty?)
    }

    /// Peel access/nullability and alias, reference, or applied wrappers to find a struct
    /// definition.
    ///
    /// `ty` belongs to the caller arena. Other terminal types return `None`. Recursion assumes
    /// valid, acyclic wrapper types; it performs no cycle detection.
    fn receiver_struct_def_from_ty(&self, ty: radix_types::TypeId) -> Option<DefId> {
        // Typecheck peels access markers and nullability before method lookup.
        // The package-MIR rewrite must too: `mut t.get()` / `t ∪ nihil` on a
        // linked library nominal otherwise stays MethodCall and fail-closes as
        // "method call before runtime/provider MIR lowering".
        let payload = self.types.peel_access_marker(ty).1;
        let payload = self.types.nullable_inner(payload).unwrap_or(payload);
        match self.types.get(payload) {
            Type::Struct(def_id) => Some(*def_id),
            // Namespace-qualified imported nominal types can retain an alias
            // or applied wrapper in converted HIR; peel those wrappers before
            // looking up the source method target.
            Type::Alias(_, inner) | Type::Ref(_, inner) => self.receiver_struct_def_from_ty(*inner),
            Type::Applied(base, _) => self.receiver_struct_def_from_ty(*base),
            _ => None,
        }
    }

    /// Build the synthetic call pieces for either HIR method-call shape: the canonical
    /// `MethodCall(receiver, method, …)` form or the converted `Call(Field(receiver, method), …)`
    /// form. The latter is also used for method calls whose receiver is itself a projection.
    ///
    /// On success consumes both vectors, prepends a cloned receiver as an unnamed, non-spread
    /// argument without an access marker, and returns a callee with the recovered function type.
    /// `None` leaves the vectors unchanged: unlinked receivers/methods are ignored, while linked
    /// methods missing a signature append a diagnostic. Receiver/type IDs use the caller's arenas.
    fn synthetic_call_parts(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        type_args: &mut Vec<radix_types::TypeId>,
        args: &mut Vec<HirCallArg>,
    ) -> Option<(HirExpression, Vec<radix_types::TypeId>, Vec<HirCallArg>)> {
        let struct_def = self.receiver_struct_def(receiver)?;
        let method_name = self.interner.resolve(method).to_owned();
        let synthetic = self
            .methods
            .get(&(struct_def, method_name.clone()))
            .copied()?;
        // A known link without a signature is not safe to rewrite: an untyped callee would erase
        // the distinction between ordinary calls and calls with an error continuation.
        let Some(function_ty) = self
            .method_function_types
            .get(&(struct_def, method_name.clone()))
            .copied()
        else {
            self.diagnostics.push(format!(
                "cannot recover function type for linked library method call `{struct_def:?}.{method_name}`; refusing an untyped synthetic callee"
            ));
            return None;
        };
        // The old receiver disappears with the method-call node. Putting it only in the argument
        // vector preserves one evaluation and exposes the source method's receiver parameter.
        let mut call_args = std::mem::take(args);
        let mut new_args = Vec::with_capacity(call_args.len() + 1);
        new_args.push(HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: receiver.clone(),
            span: receiver.span,
        });
        new_args.append(&mut call_args);
        let callee = HirExpression {
            id: receiver.id,
            kind: HirExpressionKind::Path(synthetic),
            ty: Some(function_ty),
            span: receiver.span,
        };
        Some((callee, std::mem::take(type_args), new_args))
    }
}

/// Replace a rewritten method call in place with its synthetic direct-call form, keeping the
/// original expression's id, type and span. The direct-call conversion slot becomes `None`; the
/// supplied callee already carries its recovered caller-owned function type.
fn replace_with_synthetic_call(
    expr: &mut HirExpression,
    callee: HirExpression,
    type_args: Vec<radix_types::TypeId>,
    args: Vec<HirCallArg>,
) {
    *expr = HirExpression {
        id: expr.id,
        kind: HirExpressionKind::Call(Box::new(callee), type_args, args, None),
        ty: expr.ty,
        span: expr.span,
    };
}

impl HirVisitorMut for LibraryMethodCallRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Recurse through the replacement, not the discarded method node. A receiver moved into
        // the first argument can itself contain linked calls/projections and must still be visited.
        match &mut expr.kind {
            HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
                if let Some((callee, type_args, args)) =
                    self.synthetic_call_parts(receiver, *method, type_args, args)
                {
                    replace_with_synthetic_call(expr, callee, type_args, args);
                }
            }
            HirExpressionKind::Call(callee, type_args, args, _) => {
                let (receiver, method) =
                    if let HirExpressionKind::Field(receiver, method) = &callee.kind {
                        (receiver, *method)
                    } else {
                        walk_expr_mut(self, expr);
                        return;
                    };
                if let Some((new_callee, type_args, args)) =
                    self.synthetic_call_parts(receiver, method, type_args, args)
                {
                    replace_with_synthetic_call(expr, new_callee, type_args, args);
                }
            }
            _ => {}
        }
        walk_expr_mut(self, expr);
    }
}

/// Rewrite argument expressions in slice order, retaining names, spread flags, markers, and spans.
///
/// Uses `rewrite_expr`'s caller context and appends to the shared diagnostic sink. An empty slice
/// is a no-op; this does not insert omitted defaults or change argument binding/order.
pub(super) fn rewrite_call_args(
    unit_path: &Path,
    args: &mut [HirCallArg],
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for arg in args {
        rewrite_expr(
            unit_path,
            &mut arg.expr,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        );
    }
}

/// Rewrite a handler's body under the caller context used by `rewrite_block`.
///
/// Binding definition, name, and type are unchanged here. Catch-type recovery is a separate
/// whole-analysis pass; diagnostics from nested namespace calls append to the supplied sink.
pub(super) fn rewrite_cape(
    unit_path: &Path,
    cape: &mut HirCatch,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    rewrite_block(
        unit_path,
        &mut cape.body,
        interner,
        targets,
        data_member_targets,
        namespaces,
        tensor_bindings,
        diagnostics,
    );
}

/// Rewrite a match arm's body using `rewrite_expr` without changing its pattern or bindings.
///
/// Caller paths, symbols, and tables must match the arm's analysis. Namespace refusals append to
/// the shared diagnostic sink; this traversal does not test whether the arm can execute.
pub(super) fn rewrite_casu_arm(
    unit_path: &Path,
    arm: &mut HirMatchArm,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    rewrite_expr(
        unit_path,
        &mut arm.body,
        interner,
        targets,
        data_member_targets,
        namespaces,
        tensor_bindings,
        diagnostics,
    );
}

/// Rewrite computed/spread keys and an optional field value, preserving literal/identifier keys.
///
/// Uses `rewrite_expr`'s caller context and accumulates diagnostics. Key expressions are visited
/// before values; `value == None` means there is no separate value expression to traverse.
pub(super) fn rewrite_object_field(
    unit_path: &Path,
    field: &mut HirObjectField,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match &mut field.key {
        radix_module::hir::HirObjectKey::Computed(key)
        | radix_module::hir::HirObjectKey::Spread(key) => {
            rewrite_expr(
                unit_path,
                key,
                interner,
                targets,
                data_member_targets,
                namespaces,
                tensor_bindings,
                diagnostics,
            );
        }
        radix_module::hir::HirObjectKey::Ident(_) | radix_module::hir::HirObjectKey::String(_) => {}
    }
    if let Some(value) = &mut field.value {
        rewrite_expr(
            unit_path,
            value,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        );
    }
}

/// Rewrite index or call payload expressions inside an optional-chain link.
///
/// A member-only link contains no expression to rewrite. The enclosing receiver is handled by
/// `rewrite_expr`; this helper preserves the link kind and does not turn the link's call itself
/// into a direct namespace call. Nested payload refusals append to the supplied diagnostic sink.
pub(super) fn rewrite_optional_chain(
    unit_path: &Path,
    chain: &mut HirOptionalChainKind,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match chain {
        HirOptionalChainKind::Member(_) => {}
        HirOptionalChainKind::Index(index) => rewrite_expr(
            unit_path,
            index,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
        HirOptionalChainKind::Call(args) => rewrite_call_args(
            unit_path,
            args,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
    }
}

/// Rewrite index or call payload expressions inside a non-null operation.
///
/// Value-only/member-only forms have no expression payload. Uses the same caller context and
/// diagnostic policy as `rewrite_expr`, which already visits the enclosing receiver. The link kind
/// and non-null assertion remain unchanged; only calls nested in its payloads can be linked here.
pub(super) fn rewrite_non_null_chain(
    unit_path: &Path,
    chain: &mut radix_module::hir::HirNonNullKind,
    interner: &Interner,
    targets: &NamespaceCallTargets,
    data_member_targets: &NamespaceDataMemberTargets,
    namespaces: &NamespaceExports,
    tensor_bindings: &HashSet<DefId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match chain {
        radix_module::hir::HirNonNullKind::Value | radix_module::hir::HirNonNullKind::Member(_) => {
        }
        radix_module::hir::HirNonNullKind::Index(index) => rewrite_expr(
            unit_path,
            index,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
        radix_module::hir::HirNonNullKind::Call(args) => rewrite_call_args(
            unit_path,
            args,
            interner,
            targets,
            data_member_targets,
            namespaces,
            tensor_bindings,
            diagnostics,
        ),
    }
}

#[cfg(test)]
#[path = "link_test.rs"]
mod link_tests;

#[cfg(test)]
#[path = "nary_range_link_test.rs"]
mod nary_range_link_tests;
