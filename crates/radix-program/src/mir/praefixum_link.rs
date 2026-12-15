//! Linked MIR evaluation for deferred `comptime` initializers that reach imports.
//!
//! Package analysis supplies an analyzed module, its local import graph, and already evaluated
//! dependency nodes. Analysis and target qualification call `evaluate_deferred_module` only for
//! modules still holding deferred sites, after semantic admission. It asks the module driver to
//! check imported effects, build each scratch evaluation function, and install successful values
//! back into the analysis. This module clones and links the local closure per requested site,
//! then delegates execution to `radix_module::driver::run_linked_function` on the Cranelift JIT. Literal reconstruction and dependent-constant refolding remain
//! module-driver responsibilities, not package-linker rewrites.
//!
//! Original package nodes remain unchanged; the supplied analysis and library cache may change.
//! Library lookup/linking can load analysis through that cache. The shared evaluator runs the
//! linked MIR in this process; it has no step budget or purity sandbox, so imported-effect
//! admission must precede execution. Link failures become semantic errors at
//! the site span; module-level failures return diagnostics and must stop code generation.
//! Per-site cloning avoids work for modules with no deferred sites; sharing a link across sites
//! would require evidence that repeated closure construction is a significant cost.

use super::{
    AnalyzedProgramNode, BTreeMap, Config, DefId, Diagnostic, LibraryInterfaceCache,
    LibraryResolver, ModuleId, Path, TestPackageScope, driver::link_package_functions,
};
use crate::analyze::{AnalyzedProgram, ModuleGraph};
use crate::discovery::PackageSpec;
use radix_mir_values::Value;
use radix_module::driver::{AnalyzedModule, run_linked_function};
use radix_module::file_interface::FileInterface;
use radix_module::lexer::Span;
use radix_module::semantic::{SemanticError, SemanticErrorKind};

/// The package facts a deferred evaluation links against: analyzed nodes, local import edges,
/// and the build configuration from the same analysis run.
///
/// This borrowed view does not own evaluation order. The package caller must finish dependencies
/// before exposing them here; the module driver orders sites within the current module.
pub(crate) struct DeferredLink<'a> {
    /// Package identity/layout retained when constructing a scratch analyzed program.
    pub(crate) spec: &'a PackageSpec,
    /// Local import edges used both for effect lookup and for closure membership.
    pub(crate) imports: &'a ModuleGraph,
    /// Module templates and evaluated dependency analyses, keyed in the graph's module namespace.
    pub(crate) nodes: &'a BTreeMap<ModuleId, AnalyzedProgramNode>,
    /// Lowering policy for the linked evaluation; must match the supplied analyses.
    pub(crate) config: &'a Config,
    /// Explicit library lookup policy shared with package analysis; no resolver is guessed here.
    pub(crate) library_resolver: &'a LibraryResolver,
}

/// Evaluate every deferred `comptime` site of `module` over the linked import
/// closure and install the values into `analysis`.
///
/// `link.nodes` must already hold `module` (its node is the template the import
/// effects resolve against) and the evaluated nodes of every module it
/// imports. `source` is the text the site spans index into; a loaded unit has
/// none and passes an empty string. `anchor_path` labels diagnostics and names the scratch unit
/// for linking. Successful sites may already be installed when another site fails; this is not
/// a transactional update. The caller must discard error-bearing analysis before code generation.
/// Semantic admission, including cycle diagnostics, is a precondition: the module driver skips
/// evaluation when it cannot obtain an acyclic site order, without returning that existing error.
/// Successful evaluation refolds dependent constants; it does not republish package interfaces.
/// The analysis caller performs that publication for subsequent importers.
///
/// # Errors
/// Returns driver diagnostics for forbidden/unavailable imports, failed evaluation, unsupported
/// literal reconstruction, or refolding failures. Runtime results must be reconstructible at the
/// original initializer's type; a linked value alone is not proof that it can be installed.
pub(crate) fn evaluate_deferred_module(
    link: &DeferredLink<'_>,
    module: &ModuleId,
    analysis: &mut AnalyzedModule,
    anchor_path: &Path,
    source: &str,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    let mut effects = crate::praefixum_imports::PackageImportEffects::new(
        link.nodes,
        link.imports,
        module.clone(),
    );
    radix_module::driver::evaluate_deferred(
        analysis,
        &anchor_path.display().to_string(),
        source,
        &mut effects,
        &mut |scratch, synthetic, span| {
            run_deferred_site(
                link.spec,
                link.imports,
                link.nodes,
                module,
                scratch,
                anchor_path,
                synthetic,
                span,
                link.config,
                link.library_resolver,
                library_cache,
            )
        },
    )
}

/// Evaluate one deferred site on a clone of `module`'s local import closure.
///
/// `scratch` is the module clone `evaluate_deferred` built for this site: it
/// holds the synthetic evaluation function under `synthetic` and no entry.
/// The closure's nodes are cloned from the package's `nodes`; `module`'s own
/// metadata (segments, exports) comes from its node when present, and its
/// node is rebuilt around the scratch with the default file interface. This is an internal link
/// path: it does not rerun the public test wrapper's existing-diagnostic or execution-contract
/// gates. Callers must have admitted the site and its imported effects first.
///
/// Linking failures map to `praefixum_unsupported` with the first diagnostic as `detail`, matching
/// the local lowering path. Returned values are not translated back into original nominal or
/// symbol namespaces here; the module driver's literal builder must accept or reject them.
/// Primitive text values own their contents, unlike nominal identities and field-symbol keys.
///
/// # Errors
///
/// A `SemanticError` carrying `praefixum_unsupported` when the closure cannot
/// link; JIT refusals surface through `run_linked_function` as unsupported-operation or
/// missing-result issues. This helper returns a value but does not install it.
///
/// # Panics
/// Panics if a successful linker callback omits the requested synthetic function from its
/// identity map. The linker is responsible for returning that map entry on success.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_deferred_site(
    spec: &PackageSpec,
    imports: &ModuleGraph,
    nodes: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    module: &ModuleId,
    mut scratch: AnalyzedModule,
    anchor_path: &Path,
    synthetic: DefId,
    span: Span,
    config: &Config,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<Value, SemanticError> {
    // Evaluate only the synthetic initializer. A cloned module's ordinary entry or CLI dispatch
    // would add unrelated roots and could execute code outside the requested site.
    scratch.hir.entry = None;
    scratch.cli_program = None;

    let template = nodes.get(module);
    let closure = imports.local_closure(std::iter::once(module));
    let mut closure_nodes = nodes
        .iter()
        .filter(|(id, _)| closure.contains(*id))
        .map(|(id, node)| (id.clone(), node.clone()))
        .collect::<BTreeMap<_, _>>();
    closure_nodes.insert(
        module.clone(),
        AnalyzedProgramNode {
            path: anchor_path.to_path_buf(),
            module_segments: template.map_or_else(Vec::new, |node| node.module_segments.clone()),
            is_entry: true,
            analysis: scratch,
            file_interface: FileInterface::default(),
            export_names: template.map_or_else(Vec::new, |node| node.export_names.clone()),
            namespace_exports: template
                .map_or_else(BTreeMap::new, |node| node.namespace_exports.clone()),
            portable_hir_import_digests: None,
            expanded_library_imports: template
                .map_or_else(Vec::new, |node| node.expanded_library_imports.clone()),
            locale_pack: template.and_then(|node| node.locale_pack.clone()),
        },
    );

    // Ignore external imports unused by the isolated scratch. Keep every referenced
    // binding: transitive dependencies must still be resolved and checked by the linker.
    for node in closure_nodes.values_mut() {
        use radix_module::hir::visit::{HirVisitor, walk_expr};
        struct Used(std::collections::HashSet<DefId>);
        impl HirVisitor for Used {
            fn visit_expr(&mut self, expr: &radix_module::hir::HirExpression) {
                if let radix_module::hir::HirExpressionKind::Path(id) = expr.kind {
                    self.0.insert(id);
                }
                walk_expr(self, expr);
            }
        }
        let mut used = Used(std::collections::HashSet::new());
        used.visit_program(&node.analysis.hir);
        let interner = &node.analysis.interner;
        node.analysis.hir.items.retain(|item| match &item.kind {
            radix_module::hir::HirItemKind::Import(import) => {
                !interner.resolve(import.path).contains(':')
                    || import
                        .items
                        .iter()
                        .any(|item| used.0.contains(&item.def_id))
            }
            _ => true,
        });
    }

    // Use this module as the sole root and remapping anchor. Keeping the graph's edges while
    // cloning only its local closure preserves import identities without pulling unrelated
    // package modules or the original entry's planning state into compile-time execution.
    let program = AnalyzedProgram {
        spec: spec.clone(),
        entry: Some(module.clone()),
        roots: vec![module.clone()],
        nodes: closure_nodes,
        imports: imports.clone(),
        entry_frontmatter: None,
        diagnostics: Vec::new(),
        library_resolver: library_resolver.clone(),
        routes: crate::route_table::RouteTable::default(),
        device_mode: config.device_mode,
        keep_authored_constants: config.keep_authored_constants,
        locale_pack: config.locale_pack.clone(),
        carried_links: None,
    };
    // Keep the original scratch identity as the lookup key: the linker's synthetic DefId and
    // final MirFunctionId are package-local and need not equal the evaluation function's DefId.
    let function_key = (anchor_path.to_path_buf(), synthetic);
    let scope = TestPackageScope {
        remap_anchor: anchor_path.to_path_buf(),
        functions: vec![function_key.clone()],
    };
    link_package_functions(
        program,
        &scope,
        config,
        library_cache,
        |validated, function_ids| run_linked_function(validated, function_ids[&function_key], span),
    )
    .map_err(|diagnostics| link_failure(&diagnostics, span))?
}

/// Preserve the local evaluator's unsupported-operation category for failures before execution.
/// Only the first diagnostic's message survives as detail; an empty vector uses a generic
/// message. The site span, not the underlying linked unit's span, owns this semantic error.
fn link_failure(diagnostics: &[Diagnostic], span: Span) -> SemanticError {
    let detail = diagnostics.first().map_or_else(
        || "package link failed".to_owned(),
        |diagnostic| diagnostic.message.clone(),
    );
    SemanticError::from_id(
        radix_module::diagnostics::DiagnosticId::ComptimeUnsupported,
        SemanticErrorKind::PraefixumInvalid,
        span,
    )
    .with_arg("detail", detail)
}
