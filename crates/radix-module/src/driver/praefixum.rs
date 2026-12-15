//! Build-time evaluation and installation of `praefixum` constant initializers.
//!
//! The semantic `praefixum` pass owns purity, standalone-body checks, and dependency ordering.
//! This phase consumes that analyzed HIR with its matching type arena, interner, and side tables.
//! Sites include module constants, struct field defaults, and constants nested in executable
//! bodies.
//! In dependency order, `praefixum_run` lowers each site's reachable code to validated MIR and runs
//! it on the Cranelift JIT; `praefixum_literal` reconstructs the result as typed HIR for ordinary backend consumption.
//!
//! Successful installation removes presentation and resolved-use records owned by the discarded
//! body. Only module constants retain an authored-body copy. Source-preserving target routes in
//! `qualify` skip evaluation, so local bodies need no authored copy for Faber re-emission.
//! After all sites succeed, static folding runs again to update constants that read their values.
//!
//! Import-reaching sites cannot execute locally. Deferral leaves the entire module untouched for
//! package linking; otherwise those sites fail while independent sites may still evaluate. The
//! public deferred entry point asks the package layer for imported effects and linked execution.
//! Without the `mir-clif` feature (no JIT to run on), local evaluation is a no-op; downstream emission must reject
//! unevaluated bodies rather than treating them as literals.
//!
//! `AnalyzedModule` retains ownership of its HIR, type arena, interner, and diagnostic list.
//! Reconstruction allocates fresh live HIR IDs and can extend the arenas; no linked value may
//! bring foreign nominal or field-symbol identities into those namespaces without translation.
//! Evaluation errors are returned separately from the module's existing diagnostics.
//!
//! Evaluation and reconstruction failures become `SEM064` diagnostics at site spans. Updates are
//! not transactional: successful replacements can remain after another site fails, and that unit
//! must not reach code generation. An invalid dependency order is assumed already diagnosed by
//! semantic analysis and returns success without further work. This module does not directly read
//! files or launch processes; callbacks own their effects. The fixed local execution budget and
//! host effects are described in `praefixum_run`.

use crate::diagnostics::Diagnostic;
use crate::driver::AnalyzedModule;

/// Without the Cranelift JIT, this entry point succeeds without inspecting or changing the unit.
/// Analysis and Faber re-emission can retain bodies; executable emission must still reject an
/// unevaluated `praefixum` rather than treating successful qualification as an evaluated value.
#[cfg(not(feature = "mir-clif"))]
pub(crate) fn evaluate(
    _unit: &mut AnalyzedModule,
    _name: &str,
    _body: &str,
    _defer_imported: bool,
) -> Result<(), Vec<Diagnostic>> {
    Ok(())
}

/// Local evaluation coordinator; semantic analysis owns admission and site ordering.
#[cfg(feature = "mir-clif")]
pub(crate) use evaluation::evaluate;
/// Package-facing evaluator with explicit import-effect and linked-run callbacks.
#[cfg(feature = "mir-clif")]
pub use evaluation::evaluate_deferred;
/// Shared bounded MIR execution adapter for local and package-linked evaluation.
#[cfg(feature = "mir-clif")]
pub use run::run_linked_function;

#[cfg(feature = "mir-clif")]
mod evaluation {
    use super::{AnalyzedModule, Diagnostic};
    use crate::diagnostics::DiagnosticConvert;
    use crate::semantic::passes::comptime::{
        ImportedCallee, ImportedEffects, ImportedReference, PraefixumSite, imported_references,
    };
    use crate::semantic::{self, SemanticError, SemanticErrorKind};
    use radix_hir::visit::{HirVisitorMut, walk_local_mut};
    use radix_hir::{DefId, HirExpression, HirItemKind, HirLocal};
    use radix_lexer::Span;
    use radix_mir_values::Value;

    /// Evaluate the analyzed module's sites in dependency order and install typed literals.
    ///
    /// The caller supplies a coherent, successfully analyzed module and its diagnostic source
    /// context (`name` and peeled `body`). No sites is a successful no-op. Cycles are assumed
    /// already diagnosed upstream. Successful sites remain installed even if another fails.
    /// This entry point neither reads nor clears `unit.diagnostics`. With an empty site order
    /// it returns immediately; after a nonempty successful pass it refolds ordinary statics.
    ///
    /// # Errors
    ///
    /// Returns site evaluation/reconstruction diagnostics, or refolding diagnostics if all
    /// sites evaluated successfully. The unit must not reach code generation on failure.
    ///
    /// A site that reaches an import never runs here. With `defer_imported`
    /// the whole module is left unevaluated for the package layer; without
    /// it each such site is refused and the rest evaluate.
    pub(crate) fn evaluate(
        unit: &mut AnalyzedModule,
        name: &str,
        body: &str,
        defer_imported: bool,
    ) -> Result<(), Vec<Diagnostic>> {
        let Ok(order) = semantic::passes::comptime::evaluation_order(&unit.hir, &unit.types) else {
            // Analysis already reported the cycle.
            return Ok(());
        };
        if order.is_empty() {
            return Ok(());
        }
        let reached: Vec<Option<ImportedReference>> = order
            .iter()
            .map(|site| first_import_reached(unit, site.def_id))
            .collect();
        // Deferral is module-wide: evaluating a subset here would make the linked package
        // pass consume a mixture of pending bodies and already-installed results.
        if defer_imported && reached.iter().any(Option::is_some) {
            return Ok(());
        }
        let mut errors = Vec::new();
        let mut scalars = Vec::new();
        let mut reconstruction_errors = Vec::new();
        for (site, import) in order.iter().zip(&reached) {
            let outcome = match import {
                Some(reference) => Err(invalid(radix_diagnostics::DiagnosticId::ComptimeImportUnavailable, site.span)
                    .with_arg("callee", spell_import(unit, reference))),
                None => evaluate_site(unit, site.def_id, site.span, &mut scalars, &mut reconstruction_errors),
            };
            if let Err(error) = outcome {
                errors.push(error.with_arg("name", unit.interner.resolve(site.name)));
            }
        }
        finish(
            unit,
            name,
            body,
            errors,
            &order.iter().map(|site| site.def_id).collect::<Vec<_>>(),
            &scalars,
            reconstruction_errors,
        )
    }

    /// The deferred counterpart of local evaluation: the package layer evaluates
    /// the sites of a module that analysis left unevaluated because they
    /// reach an import.
    ///
    /// Each site, in evaluation order, first sends its import references
    /// (calls, methods, and data members of an import namespace) to `imports`: an
    /// `Effect` is `praefixum_forbidden` with the call chain, an
    /// `Unavailable` is `praefixum_import_unavailable`. A site that passes
    /// goes to `run` as a scratch clone of the unit, filtered and holding the
    /// synthetic evaluation function exactly as the local path builds it, with
    /// the definition id of that function and the site's span. The returned
    /// value is installed by the literal builder the local path uses. After
    /// the last site `statica::fold` runs.
    ///
    /// The scratch owns cloned HIR, types, and interner; the real unit keeps its initializer
    /// until a compatible result is built. Other handles follow `AnalyzedModule`'s `Clone`
    /// behavior and need not be deeply copied. The callback must return values compatible with
    /// the original module's types and symbols; any needed identity translation is the
    /// callback's responsibility, not the literal builder's. The caller must have completed
    /// semantic admission, including cycle detection. `name` and peeled `body` supply diagnostic
    /// context; loaded modules may pass an empty body.
    ///
    /// Successful replacements are not rolled back on error. Callback effects are not
    /// sandboxed, and callback panics propagate. The module's existing diagnostics are not
    /// consumed or included in the returned evaluation diagnostics.
    ///
    /// # Errors
    ///
    /// Returns diagnostics for site effect admission, scratch construction, callback failure,
    /// or reconstruction. If all sites succeed, returns any subsequent static-folding
    /// diagnostics instead, even when no sites remain. An invalid dependency order returns
    /// success without work because its cycle diagnostic must already exist upstream; success
    /// here alone is not semantic admission. Any error must prevent code generation.
    ///
    /// # Panics
    ///
    /// Import-query and execution callback panics propagate. Invalid arena references or
    /// exhaustion of synthetic HIR ID space with overflow checks enabled can also panic.
    pub fn evaluate_deferred(
        unit: &mut AnalyzedModule,
        name: &str,
        body: &str,
        imports: &mut dyn ImportedEffects,
        run: &mut dyn FnMut(AnalyzedModule, DefId, Span) -> Result<Value, SemanticError>,
    ) -> Result<(), Vec<Diagnostic>> {
        let Ok(order) = semantic::passes::comptime::evaluation_order(&unit.hir, &unit.types) else {
            // Analysis already reported the cycle.
            return Ok(());
        };
        let mut errors = Vec::new();
        let mut scalars = Vec::new();
        let mut reconstruction_errors = Vec::new();
        for site in &order {
            if let Err(error) =
                evaluate_deferred_site(unit, site, imports, run, &mut scalars, &mut reconstruction_errors)
            {
                errors.push(error.with_arg("name", unit.interner.resolve(site.name)));
            }
        }
        finish(
            unit,
            name,
            body,
            errors,
            &order.iter().map(|site| site.def_id).collect::<Vec<_>>(),
            &scalars,
            reconstruction_errors,
        )
    }

    /// Check imported effects before cloning or running so forbidden code never executes.
    /// The scratch contains prior successful replacements from dependency-order evaluation.
    fn evaluate_deferred_site(
        unit: &mut AnalyzedModule,
        site: &PraefixumSite,
        imports: &mut dyn ImportedEffects,
        run: &mut dyn FnMut(AnalyzedModule, DefId, Span) -> Result<Value, SemanticError>,
        scalars: &mut Vec<(DefId, f64)>,
        reconstruction_errors: &mut Vec<SemanticError>,
    ) -> Result<(), SemanticError> {
        let references = imported_references(&unit.hir, &unit.types, site.def_id);
        for reference in &references {
            match imports.callee(reference) {
                ImportedCallee::Pure => {}
                ImportedCallee::Effect { effect, chain } => {
                    let mut hops = vec![
                        unit.interner.resolve(site.name).to_owned(),
                        spell_import(unit, &reference),
                    ];
                    hops.extend(chain.into_iter().skip(1));
                    return Err(invalid(radix_diagnostics::DiagnosticId::ComptimeForbidden, reference.span)
                        .with_arg("effect", effect)
                        .with_arg("chain", hops.join(" → ")));
                }
                ImportedCallee::Unavailable => {
                    return Err(invalid(radix_diagnostics::DiagnosticId::ComptimeImportUnavailable, site.span)
                        .with_arg("callee", spell_import(unit, &reference)));
                }
            }
        }
        let value = if references.is_empty() {
            super::run::run_site(unit, site.def_id, site.span)?
        } else {
            let mut scratch = unit.clone();
            scratch.hir.items = super::run::evaluation_items(&mut scratch, site.def_id, site.span)?;
            scratch.hir.entry = None;
            run(scratch, super::run::EVALUATION_DEF_ID, site.span)?
        };
        install_recorded(unit, site.def_id, site.span, &value, scalars, reconstruction_errors)
    }

    /// Refold dependent constants only if all evaluations succeeded, then convert errors.
    /// Refolding error-bearing, partially replaced HIR would obscure the original failures.
    fn finish(
        unit: &mut AnalyzedModule,
        name: &str,
        body: &str,
        mut errors: Vec<SemanticError>,
        evaluated: &[DefId],
        scalars: &[(DefId, f64)],
        reconstruction_errors: Vec<SemanticError>,
    ) -> Result<(), Vec<Diagnostic>> {
        if errors.is_empty() {
            let hir = &mut unit.hir;
            errors.extend(semantic::passes::statics::post_eval_float_store::check(
                hir,
                &unit.presentation,
                &unit.types,
                &unit.interner,
                evaluated,
                scalars,
            ));
            if errors.is_empty() {
                errors.extend(reconstruction_errors);
            }
            if errors.is_empty() {
                errors.extend(semantic::passes::statics::fold_after_comptime(
                    hir,
                    &unit.types,
                    &mut unit.interner,
                ));
            }
        }
        if errors.is_empty() {
            return Ok(());
        }
        Err(errors
            .iter()
            .map(|error| Diagnostic::from_semantic_error(name, body, error))
            .collect())
    }

    /// The first import reference of a site that would need another
    /// module's code: a call, a method of a genus declared elsewhere, or a
    /// data member of an import namespace.
    fn first_import_reached(unit: &AnalyzedModule, site: DefId) -> Option<ImportedReference> {
        imported_references(&unit.hir, &unit.types, site)
            .into_iter()
            .next()
    }

    /// Spell an import reference with its namespace alias when available.
    /// Falls back to the member alone for selective imports or absent namespace bindings.
    fn spell_import(unit: &AnalyzedModule, reference: &ImportedReference) -> String {
        let binding = unit.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Import(import) if !import.selective => import
                .items
                .iter()
                .find(|bound| bound.def_id == reference.namespace)
                .map(|bound| bound.alias.unwrap_or(bound.name)),
            _ => None,
        });
        let member = unit.interner.resolve(reference.member);
        match binding {
            Some(binding) => format!("{}.{member}", unit.interner.resolve(binding)),
            None => member.to_owned(),
        }
    }

    /// Construct the shared semantic error category with a central-registry [`DiagnosticId`].
    pub(crate) fn invalid(id: radix_diagnostics::DiagnosticId, span: Span) -> SemanticError {
        SemanticError::from_id(id, SemanticErrorKind::PraefixumInvalid, span)
    }

    /// Run `f` on the initializer slot of a site: a top-level constant, a
    /// genus field default, or a block-level constant anywhere in a body.
    ///
    /// `def_id` belongs to this module. Returns `None` if no matching initializer exists,
    /// including a matched field with no default; otherwise returns the callback's result.
    /// Definition uniqueness ensures the `FnOnce` callback runs at most once.
    pub(crate) fn with_initializer_mut<R>(
        unit: &mut AnalyzedModule,
        def_id: DefId,
        f: impl FnOnce(&mut HirExpression) -> R,
    ) -> Option<R> {
        for item in &mut unit.hir.items {
            match &mut item.kind {
                HirItemKind::Constant(konst) if item.def_id == def_id => return Some(f(&mut konst.value)),
                HirItemKind::Struct(strukt) => {
                    if let Some(field) = strukt
                        .fields
                        .iter_mut()
                        .find(|field| field.def_id == def_id)
                    {
                        return field.init.as_mut().map(f);
                    }
                }
                _ => {}
            }
        }
        let mut finder = LocalFinder { def_id, f: Some(f), out: None };
        finder.visit_program_mut(&mut unit.hir);
        finder.out
    }

    /// Finds a block-level constant by definition id.
    struct LocalFinder<F, R> {
        /// Module-local binding identity sought by the visitor.
        def_id: DefId,
        /// Taken when invoked, preventing a second call during recursive traversal.
        f: Option<F>,
        /// Callback result; `None` means no initializer was visited.
        out: Option<R>,
    }

    impl<F: FnOnce(&mut HirExpression) -> R, R> HirVisitorMut for LocalFinder<F, R> {
        fn visit_local_mut(&mut self, local: &mut HirLocal) {
            // Recurse through other locals to reach nested sites, but do not descend into
            // the matched initializer: its replacement is the entire operation.
            if local.def_id != self.def_id {
                walk_local_mut(self, local);
            } else if let (Some(init), Some(f)) = (local.init.as_mut(), self.f.take()) {
                self.out = Some(f(init));
            }
        }
    }

    /// Run against the temporary evaluation view, then install only a successful result.
    fn evaluate_site(
        unit: &mut AnalyzedModule,
        def_id: DefId,
        span: Span,
        scalars: &mut Vec<(DefId, f64)>,
        reconstruction_errors: &mut Vec<SemanticError>,
    ) -> Result<(), SemanticError> {
        let value = super::run::run_site(unit, def_id, span)?;
        install_recorded(unit, def_id, span, &value, scalars, reconstruction_errors)
    }

    // Keep the original scalar even when NaN cannot be reconstructed. Only
    // that reconstruction failure is deferred: if no policy store diagnoses it,
    // finish still returns the original error and never emits this HIR.
    fn install_recorded(
        unit: &mut AnalyzedModule,
        def_id: DefId,
        span: Span,
        value: &Value,
        scalars: &mut Vec<(DefId, f64)>,
        reconstruction_errors: &mut Vec<SemanticError>,
    ) -> Result<(), SemanticError> {
        let result = install_value(unit, def_id, span, value);
        if let Value::Float(v) = value {
            if result.is_ok() || v.is_nan() {
                scalars.push((def_id, *v));
            }
            if v.is_nan()
                && let Err(error) = result
            {
                if error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ComptimeResultNotLiteral) {
                    reconstruction_errors.push(error);
                    return Ok(());
                }
                return Err(error);
            }
        }
        result
    }

    /// Reconstruct `value` at the initializer's analyzed type, then replace that initializer.
    ///
    /// Missing type, unsupported value shape, or missing site returns a semantic error. Literal
    /// construction can intern symbols/types even when reconstruction fails, but replacement
    /// waits until the whole literal exists. On success, dead presentation and local-use facts
    /// are pruned; a module constant's `statica` metadata alone retains the authored body.
    fn install_value(unit: &mut AnalyzedModule, def_id: DefId, span: Span, value: &Value) -> Result<(), SemanticError> {
        let literal = {
            let declared = with_initializer_mut(unit, def_id, |init| init.ty)
                .flatten()
                .ok_or_else(|| invalid(radix_diagnostics::DiagnosticId::ComptimeResultNotLiteral, span))?;
            let rounded;
            let value = if let Value::Float(number) = value {
                match semantic::passes::statics::check_float_domain(&unit.types, declared, *number) {
                    Some(Ok(number)) => {
                        rounded = Value::Float(number);
                        &rounded
                    }
                    Some(Err(slot)) => {
                        return Err(SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
                            crate::semantic::SemanticErrorKind::TypeMismatch,
                            span,
                        )
                        .with_arg("value", number.to_string())
                        .with_arg("slot", slot));
                    }
                    None => value,
                }
            } else {
                value
            };
            let mut builder = super::literal::LiteralBuilder::new(unit, span);
            builder.build(value, declared)?
        };
        let Some(authored) = with_initializer_mut(unit, def_id, |init| std::mem::replace(init, literal)) else {
            return Err(invalid(radix_diagnostics::DiagnosticId::ComptimeUnsupported, span));
        };
        // The authored body left the live HIR: drop presentation and
        // resolution records its dead Defs/Hirs/anchors own, or FHIR
        // validation dangles on them at load.
        // Module constants retain their authored body for Faber re-emission; range origin travels with each node.
        unit.prune_removed_expression(&authored);
        // Faber re-emission prints the authored body, not the value.
        for item in &mut unit.hir.items {
            if let HirItemKind::Constant(konst) = &mut item.kind
                && item.def_id == def_id
                && let Some(statica) = konst.statica.as_mut()
            {
                statica.authored = Some(Box::new(authored));
                break;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "mir-clif")]
#[path = "praefixum_run.rs"]
mod run;

#[cfg(feature = "mir-clif")]
#[path = "praefixum_literal.rs"]
mod literal;

#[cfg(feature = "mir-clif")]
#[path = "praefixum_value.rs"]
mod value;

#[cfg(feature = "mir-clif")]
#[path = "praefixum_isolate.rs"]
mod isolate;

#[cfg(test)]
#[path = "praefixum_test.rs"]
mod tests;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "praefixum_deferred_test.rs"]
mod deferred;

#[cfg(test)]
#[path = "praefixum_module_constant_test.rs"]
mod module_constant_tests;

#[cfg(test)]
#[path = "praefixum_local_test.rs"]
mod local_tests;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "post_eval_float_store_test.rs"]
mod post_eval_float_store_test;
