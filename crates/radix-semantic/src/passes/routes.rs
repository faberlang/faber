//! Per-file `@ ad '<route>'` handler validation and portable route exports.
//!
//! `check` reads parsed top-level statements and their function/class/interface annotations,
//! accumulating placement, handler-shape, route-spelling, reservation, and duplicate diagnostics.
//! It does not recursively search statement bodies. Within the inspected declarations, accepted
//! handlers have a body, no generic parameters, at most one opener parameter, and neither kernel
//! nor external posture. Visibility is not a restriction: the route, rather than a normal item
//! export, exposes the handler. The semantic coordinator calls validation independently of the
//! lint switch; it is not merely an advisory annotation check.
//!
//! `route_exports` separately reads analyzed HIR plus its matching type table, interner, resolver,
//! and optional library identity. Callers must first establish legality and successful analysis;
//! collection snapshots opener/reply types into a route-keyed, sorted map for file interfaces.
//! Package-wide duplicates and host-route precedence belong to `radix-program`, not this pass.
//!
//! Validation returns all errors found within its traversal, even after earlier semantic errors.
//! Snapshot failure returns no partial map; collection does not repeat the AST checks. Neither
//! operation mutates its input, performs I/O, or resolves a route against a live host. Annotation
//! lowering in `lower::annotation` supplies the HIR route facts consumed by export collection.

use crate::file_interface::{
    FileInterfaceResult, InterfaceLibraryIdentity, RouteExport, RouteHandlerKind,
    snapshot_interface_type_with_identity,
};
use crate::{Resolver, SemanticError, SemanticErrorKind, TypeTable};
use radix_hir::{HirItemKind, HirModule};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{
    Annotation, AnnotationKind, ClassMemberKind, FuncDecl, Program, Stmt, StmtKind,
};
use radix_types::{Primitive, Type};
use std::collections::BTreeMap;

/// Exact builtin route names that user handlers may not claim, even outside `runtime`.
///
/// These are in-process runtime services, not a list of host-provided routes. Runtime dispatch
/// and product route planning carry corresponding reservation checks.
pub const BUILTIN_AD_ROUTES: &[&str] = &["runtime:echo", "processus:exi"];

/// Case-sensitive prefix reserved with either a `:` or `/` separator.
///
/// Reservation applies to every name under this prefix, not just `BUILTIN_AD_ROUTES`.
pub const RESERVED_AD_ROUTE_PREFIX: &str = "runtime";

/// Test route spelling without checking reservations or handler legality.
///
/// The first `:` or `/` must have nonempty text on both sides. Every character must be printable
/// non-whitespace ASCII other than either quote character. Additional separators are accepted
/// as part of the suffix; case is preserved and no normalization is performed. This is not URI
/// parsing: it accepts either separator form and does not decode escapes or identify a provider.
#[must_use]
pub fn ad_route_shape_is_valid(route: &str) -> bool {
    let Some(split) = route.find([':', '/']) else {
        return false;
    };
    let (prefix, name) = (&route[..split], &route[split + 1..]);
    !prefix.is_empty()
        && !name.is_empty()
        && route
            .chars()
            .all(|c| c.is_ascii_graphic() && c != '\'' && c != '"')
}

/// Test exact builtin names and the runtime prefix, independently of route-shape validity.
///
/// Comparisons are case-sensitive. Even a bare `runtime` or an empty suffix under that prefix
/// returns `true`; callers needing a well-formed route must also use `ad_route_shape_is_valid`.
#[must_use]
pub fn ad_route_is_reserved(route: &str) -> bool {
    BUILTIN_AD_ROUTES.contains(&route)
        || route
            .split([':', '/'])
            .next()
            .is_some_and(|prefix| prefix == RESERVED_AD_ROUTE_PREFIX)
}

/// Construct a placement/shape diagnostic with a central-registry diagnostic ID.
fn invalid(span: Span, id: radix_diagnostics::DiagnosticId) -> SemanticError {
    SemanticError::from_id(id, SemanticErrorKind::AnnotationInvalid, span)
}

/// Preserve annotation order and spans while selecting parsed route symbols.
fn ad_annotations(annotations: &[Annotation]) -> impl Iterator<Item = (&Annotation, Symbol)> {
    annotations
        .iter()
        .filter_map(|annotation| match &annotation.kind {
            AnnotationKind::Route(ad) => Some((annotation, ad.route)),
            _ => None,
        })
}

/// Recognize the canonical annotation family in either named annotation representation.
fn annotation_named(annotation: &Annotation, interner: &Interner, family: &str) -> bool {
    match &annotation.kind {
        AnnotationKind::Statement(stmt) => interner.resolve(stmt.name.name) == family,
        AnnotationKind::Braced(braced) => interner.resolve(braced.name.name) == family,
        _ => false,
    }
}

/// Validate route handlers on the top-level statements of one parsed file.
///
/// `interner` must own the program's symbols. Class members and interface methods are inspected
/// for misplaced annotations, but nested statement bodies are not traversed. `Ok(())` means no
/// violations were found in that traversal; it is not a typecheck or a portable-signature proof.
/// The program is unchanged, and the temporary duplicate-route map is discarded.
///
/// # Errors
///
/// Returns accumulated `AnnotationInvalid` errors for placement, multiplicity, generic/kernel/
/// external/bodyless posture, arity, malformed spelling, or reservation, and `DefinitionDuplicate`
/// errors for repeated valid, unreserved routes. Diagnostics carry stable `issue` arguments.
/// Handler-shape errors can coexist with duplicate errors. Among first routes on top-level
/// functions, only malformed or reserved spellings are excluded from duplicate tracking.
/// An empty program succeeds.
///
/// # Panics
///
/// Panics if a symbol accessed during validation is out of bounds in `interner`. Symbols from
/// another interner that happen to be in range are not detected.
pub fn check(program: &Program, interner: &Interner) -> Result<(), Vec<SemanticError>> {
    let mut errors = Vec::new();
    // route → first handler name, for the in-file duplicate rule.
    let mut served: BTreeMap<String, String> = BTreeMap::new();
    for stmt in &program.statements {
        check_stmt(stmt, interner, &mut served, &mut errors);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Inspect only the declaration and member annotation locations represented by this statement.
fn check_stmt(
    stmt: &Stmt,
    interner: &Interner,
    served: &mut BTreeMap<String, String>,
    errors: &mut Vec<SemanticError>,
) {
    match &stmt.kind {
        StmtKind::Func(func) => check_handler(stmt, func, interner, served, errors),
        StmtKind::Class(class) => {
            reject_misplaced(&stmt.annotations, errors);
            for member in &class.members {
                reject_misplaced(&member.annotations, errors);
                if let ClassMemberKind::Method(method) = &member.kind {
                    reject_misplaced(&method.annotations, errors);
                }
            }
        }
        StmtKind::Interface(iface) => {
            reject_misplaced(&stmt.annotations, errors);
            for method in &iface.methods {
                reject_misplaced(&method.annotations, errors);
            }
        }
        _ => reject_misplaced(&stmt.annotations, errors),
    }
}

/// Report each route annotation at a location that cannot declare a top-level handler.
fn reject_misplaced(annotations: &[Annotation], errors: &mut Vec<SemanticError>) {
    for (annotation, _) in ad_annotations(annotations) {
        errors.push(invalid(
            annotation.span,
            radix_diagnostics::DiagnosticId::AnswerHandlerNotTopLevelFunction,
        ));
    }
}

/// Merge statement/function annotation locations, then validate the first declared route.
///
/// Extra route annotations each receive a multiplicity error; only the first route participates
/// in spelling and duplicate checks. Other handler errors do not stop route uniqueness tracking.
fn check_handler(
    stmt: &Stmt,
    func: &FuncDecl,
    interner: &Interner,
    served: &mut BTreeMap<String, String>,
    errors: &mut Vec<SemanticError>,
) {
    // Both AST annotation locations are inspected because parsers/callers can populate either;
    // their merged order also determines which route owns the primary diagnostic span.
    let all = || stmt.annotations.iter().chain(func.annotations.iter());
    let ads: Vec<(&Annotation, Symbol)> = ad_annotations(&stmt.annotations)
        .chain(ad_annotations(&func.annotations))
        .collect();
    let Some(&(first, route_sym)) = ads.first() else {
        return;
    };
    let span = first.span;
    for (extra, _) in ads.iter().skip(1) {
        errors.push(invalid(
            extra.span,
            radix_diagnostics::DiagnosticId::AnswerHandlerMultipleRoutes,
        ));
    }
    if !func.type_params.is_empty() {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerGeneric,
        ));
    }
    if all().any(|a| matches!(a.kind, AnnotationKind::Kernel(_))) {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerKernel,
        ));
    }
    if all().any(|a| annotation_named(a, interner, "externa")) {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerExtern,
        ));
    } else if func.body.is_none() {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerBodyless,
        ));
    }
    if func.params.len() > 1 {
        errors.push(
            invalid(span, radix_diagnostics::DiagnosticId::AnswerHandlerArity)
                .with_arg("count", func.params.len().to_string()),
        );
    }

    // A route with no usable identity cannot participate in the duplicate table; other
    // handler-shape errors above still allow this first route to reserve its in-file name.
    let route = interner.resolve(route_sym);
    if !ad_route_shape_is_valid(route) {
        errors.push(
            invalid(span, radix_diagnostics::DiagnosticId::AnswerRouteShape)
                .with_arg("route", route),
        );
        return;
    }
    if ad_route_is_reserved(route) {
        errors.push(
            invalid(span, radix_diagnostics::DiagnosticId::AnswerRouteReserved)
                .with_arg("route", route),
        );
        return;
    }
    let handler = interner.resolve(func.name.name).to_owned();
    if let Some(first_handler) = served.get(route) {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::AdRouteDuplicate,
                SemanticErrorKind::DefinitionDuplicate,
                span,
            )
            .with_arg("route", route)
            .with_arg("first", first_handler.clone())
            .with_arg("second", handler),
        );
        return;
    }
    served.insert(route.to_owned(), handler);
}

/// Snapshot routes served by the top-level functions of an analyzed module.
///
/// `hir`, `types`, `interner`, and `resolver` must come from the same successful analysis. The
/// caller must establish handler legality, including uniqueness, with `check`; this collector
/// does not revalidate it. Without that precondition, only the first route annotation and opener
/// are read, and a later function with the same route replaces the earlier map entry.
///
/// Returns an owned map sorted by exact route spelling, including private handlers. An empty
/// map means no top-level function had a route annotation. `opener: None` means no parameter;
/// `reply: None` means no return type or a directly stored `vacuum` return. Async/generator flags
/// select the handler kind, while presence of an error type sets `failable` without snapshotting
/// that error type. `identity` supplies the snapshotting module's nominal-identity fallback;
/// `None` leaves only identities recoverable from the resolver. Inputs are not mutated.
///
/// # Errors
///
/// Returns `crate::file_interface::FileInterfaceError` if an opener or reply type cannot be
/// represented portably. No partial route map is returned. The error channel's type is not
/// snapshotted, so `failable` alone does not establish its portable representation.
///
/// # Panics
///
/// Panics if an accessed type or symbol ID is out of bounds in its matching arena. Recursive
/// type snapshotting also assumes terminating type/index structures.
pub fn route_exports(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<BTreeMap<String, RouteExport>> {
    let mut routes = BTreeMap::new();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let Some((annotation, route)) = item.annotations.iter().find_map(|annotation| {
            annotation
                .ad_route(interner)
                .map(|route| (annotation, route))
        }) else {
            continue;
        };
        let snapshot =
            |ty| snapshot_interface_type_with_identity(ty, types, interner, resolver, identity);
        let opener = func
            .params
            .first()
            .map(|param| snapshot(param.ty))
            .transpose()?;
        // Reply absence is based on the declared HIR slot, not inferred body output. Only a
        // directly stored vacuum is elided here; alias handling belongs to the snapshot helper.
        let reply = func
            .ret_ty
            .filter(|ty| !matches!(types.get(*ty), Type::Primitive(Primitive::Void)))
            .map(snapshot)
            .transpose()?;
        let kind = match (func.is_async, func.is_generator) {
            (false, false) => RouteHandlerKind::Sync,
            (true, false) => RouteHandlerKind::Async,
            (false, true) => RouteHandlerKind::Cursor,
            (true, true) => RouteHandlerKind::AsyncCursor,
        };
        let route = interner.resolve(route).to_owned();
        routes.insert(
            route.clone(),
            RouteExport {
                route,
                handler: interner.resolve(func.name).to_owned(),
                opener,
                reply,
                kind,
                failable: func.err_ty.is_some(),
                span: annotation.span,
            },
        );
    }
    Ok(routes)
}

#[cfg(test)]
#[path = "routes_test.rs"]
mod tests;
