//! Collection, same-module inference, and verification of callable discipline marks
//! (`generis` / `static`).
//!
//! This pass reads typed HIR without mutating it:
//! - `infer` scans every same-module callable's static falsifiers and local call edges and
//!   computes a greatest fixed-point `CallableDisciplineReport`. Imported callables and
//!   interface methods contribute only their explicit signature flags.
//! - `verify` enforces authored `static` (`generis`) marks while reading settled `is_static`
//!   facts for unlabeled same-module callees (never downgrading authored marks or overriding
//!   imported/interface signatures):
//!   - Mutually exclusive signature pairs (`capture static` -> `StaticCaptureForbidden`,
//!     `static async` -> `StaticAsyncForbidden`) are refused on authored definitions.
//!   - Inside an authored `static` body, forming a `capture` closure emits
//!     `StaticCaptureForbidden`, heap/unbounded allocation and growth sites emit
//!     `StaticAllocationForbidden` with a `family` argument, and calling a non-static
//!     same-module or imported callable emits `StaticCallForbidden`.

mod alloc;
mod calls;
mod facts;
pub(crate) mod fixed_point;

mod signatures;
mod walk;

pub use fixed_point::{CallableDiscipline, CallableDisciplineReport, CallableKey, Discipline};
#[cfg(test)]
pub(super) use signatures::{AuthoredDiscipline, StaticSignatureConflicts, collect};

use self::signatures::{
    AuthoredCallables, AuthoredDiscipline as DisciplineMark, CallableContracts,
};
use super::kernel_legality::{self, ModuleFacts};
use crate::{Resolver, SemanticError, SemanticErrorKind, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::HirVisitor;
use radix_hir::{DefId, HirFunction, HirId, HirItemKind, HirModule};
use radix_lexer::{Interner, Span};

/// Deferred discipline check recorded when typecheck admits an unlabeled closure or
/// same-module function into an expected `pure`/`static` function type, or a fold term
/// calls a same-module helper whose discipline has not settled yet.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CallableCoercionObligation {
    pub key: CallableKey,
    pub require_pure: bool,
    pub require_static: bool,
    pub span: Span,
    pub issue: DiagnosticId,
}

/// Discharge deferred higher-order `{is_pure, is_static}` coercions against the settled
/// module discipline report, including fold-term call obligations.
///
/// Returns diagnostics for callables whose settled flags do not satisfy the expected
/// function type, plus the set of coerced closures that require `pure` verification
/// (for outer-capture mutation checks in `callable_purity`).
#[must_use]
pub(crate) fn verify_coercions(
    obligations: &[CallableCoercionObligation],
    report: &CallableDisciplineReport,
) -> (Vec<SemanticError>, FxHashSet<HirId>) {
    let mut diagnostics = Vec::new();
    let mut coerced_pure_closures = FxHashSet::default();
    for obligation in obligations {
        let settled = report.get(&obligation.key).map_or(
            Discipline {
                is_pure: false,
                is_static: false,
            },
            |entry| entry.settled,
        );
        if (obligation.require_pure && !settled.is_pure)
            || (obligation.require_static && !settled.is_static)
        {
            let mut diagnostic = SemanticError::from_id(
                obligation.issue,
                SemanticErrorKind::TypeMismatch,
                obligation.span,
            );
            if obligation.issue == DiagnosticId::ReductionBodyContext {
                diagnostic = diagnostic.with_arg("reason", "host_callable");
            }
            diagnostics.push(diagnostic);
        } else if obligation.require_pure
            && let CallableKey::Closure(hir_id) = obligation.key
        {
            coerced_pure_closures.insert(hir_id);
        }
    }
    (diagnostics, coerced_pure_closures)
}

/// Collect `DefId`s of same-module functions and struct methods whose settled discipline is `static`.
///
/// Covers both explicitly authored `static` (`generis`) declarations and unlabeled same-module
/// callables inferred `static` by fixed-point analysis. Does not read cross-module bodies.
#[must_use]
pub fn settled_static_defs(hir: &HirModule, report: &CallableDisciplineReport) -> FxHashSet<DefId> {
    let mut defs = FxHashSet::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(_) => {
                if report
                    .get(&CallableKey::Function(item.def_id))
                    .is_some_and(|entry| entry.settled.is_static)
                {
                    defs.insert(item.def_id);
                }
            }
            HirItemKind::Struct(struct_item) => {
                for method in &struct_item.methods {
                    if report
                        .get(&CallableKey::Method(item.def_id, method.func.name))
                        .is_some_and(|entry| entry.settled.is_static)
                    {
                        defs.insert(method.def_id);
                    }
                }
            }
            HirItemKind::Interface(_)
            | HirItemKind::Enum(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_) => {}
        }
    }
    defs
}

/// Collect `HirId`s of closures in the current module whose settled discipline is `static`.
///
/// Covers both explicitly authored `static` (`generis`) closures and unlabeled non-capturing
/// closures inferred `static` by fixed-point analysis.
#[must_use]
pub fn settled_static_closures(report: &CallableDisciplineReport) -> FxHashSet<HirId> {
    report
        .iter()
        .filter_map(|(key, entry)| match key {
            CallableKey::Closure(id) if entry.settled.is_static => Some(*id),
            CallableKey::Function(_)
            | CallableKey::Method(_, _)
            | CallableKey::InterfaceMethod(_, _)
            | CallableKey::Closure(_) => None,
        })
        .collect()
}

/// Infer settled same-module callable discipline flags via fixed-point analysis.
#[must_use]
pub(crate) fn infer(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> CallableDisciplineReport {
    let authored = signatures::collect(hir, resolver);
    let module_facts = kernel_legality::collect_facts(hir, interner);
    let contracts = signatures::collect_contracts(hir, resolver);
    let scanned = facts::scan(
        hir,
        resolver,
        types,
        interner,
        &module_facts,
        &contracts,
        &authored,
    );
    fixed_point::settle(&scanned)
}

/// Verify authored `static` (`generis`) marks across functions, methods, interfaces, and closures.
#[must_use]
pub(crate) fn verify(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    report: &CallableDisciplineReport,
) -> Vec<SemanticError> {
    let authored = signatures::collect(hir, resolver);
    let facts = kernel_legality::collect_facts(hir, interner);
    let mut contracts = signatures::collect_contracts(hir, resolver);
    signatures::apply_settled(&mut contracts, hir, report);

    let mut verifier = StaticVerifier {
        resolver,
        types,
        interner,
        facts: &facts,
        authored: &authored,
        contracts,
        binding_types: FxHashMap::default(),
        diagnostics: Vec::new(),
        in_static: false,
        current_return_ty: None,
    };

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                verifier.check_function(func, item.def_id, item.span, None);
            }
            HirItemKind::Struct(struct_item) => {
                for method in &struct_item.methods {
                    verifier.check_function(
                        &method.func,
                        method.def_id,
                        method.span,
                        Some(item.def_id),
                    );
                }
            }
            HirItemKind::Interface(iface) => {
                for method in &iface.methods {
                    if let Some(&discipline) = authored.declarations.get(&method.def_id) {
                        verifier.report_signature_conflicts(discipline, method.span);
                    }
                }
            }
            HirItemKind::Enum(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_) => {}
        }
    }

    if let Some(entry) = &hir.entry {
        verifier.binding_types.clear();
        verifier.in_static = false;
        verifier.current_return_ty = None;
        verifier.visit_block(entry);
    }

    verifier.diagnostics
}

struct StaticVerifier<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    facts: &'a ModuleFacts,
    authored: &'a AuthoredCallables,
    contracts: CallableContracts,
    binding_types: FxHashMap<DefId, TypeId>,
    diagnostics: Vec<SemanticError>,
    in_static: bool,
    current_return_ty: Option<TypeId>,
}

impl StaticVerifier<'_> {
    fn report(&mut self, id: DiagnosticId, span: Span) {
        self.diagnostics.push(SemanticError::from_id(
            id,
            SemanticErrorKind::TypeMismatch,
            span,
        ));
    }

    fn report_allocation(&mut self, family: &'static str, span: Span) {
        self.diagnostics.push(
            SemanticError::from_id(
                DiagnosticId::StaticAllocationForbidden,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("family", family),
        );
    }

    fn report_signature_conflicts(&mut self, discipline: DisciplineMark, span: Span) {
        let conflicts = discipline.static_signature_conflicts();
        if conflicts.capture {
            self.report(DiagnosticId::StaticCaptureForbidden, span);
        }
        if conflicts.asynchronous {
            self.report(DiagnosticId::StaticAsyncForbidden, span);
        }
    }

    fn check_function(
        &mut self,
        func: &HirFunction,
        def_id: DefId,
        span: Span,
        receiver_struct: Option<DefId>,
    ) {
        let discipline = self
            .authored
            .declarations
            .get(&def_id)
            .copied()
            .unwrap_or_else(|| func.into());
        self.report_signature_conflicts(discipline, span);

        let Some(body) = &func.body else {
            return;
        };
        let prev_static = self.in_static;
        let prev_return_ty = self.current_return_ty;
        self.binding_types.clear();
        if let Some(struct_def) = receiver_struct
            && let Some(symbol) = self.resolver.get_symbol(struct_def)
            && let Some(ty) = symbol.ty
        {
            self.binding_types.insert(struct_def, ty);
        }
        for param in &func.params {
            self.binding_types.insert(param.def_id, param.ty);
        }
        self.in_static = discipline.is_static;
        self.current_return_ty = func.ret_ty;
        self.visit_block(body);
        self.in_static = prev_static;
        self.current_return_ty = prev_return_ty;
    }
}
