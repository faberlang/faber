//! Static conversation payloads for route calls, views, and assignment checks.
//!
//! Before body checking, `collect_ad_route_types` combines resolver-provided imported handlers
//! with local HIR function annotations in `TypeChecker::ad_routes`; local entries win. Route
//! symbols, definition identities, and payload types must use the checker's matching interner,
//! resolver, and type table. Handler legality and route exports belong to `passes::routes`,
//! not this table: collection takes the first parameter and declared return type without
//! revalidating the handler's shape.
//!
//! Known routes produce the checking-only `sermo<O, R>` type: the opener is the parameter type
//! (or `nihil`), and each reply is the declared result/yield type (or `vacuum`). Unknown routes
//! retain bare `sermo`, whose opener is checked against `valor`. The helpers enforce opener
//! presence, exact view/materialization payloads, and typed-conversation assignment constraints;
//! `call.rs`, `convert.rs`, and `infer.rs` own the surrounding checks. A typed outbound `meus`
//! view is marked closed to further handler sends; `call.rs` enforces that restriction.
//!
//! Checks append named diagnostics and return recovery types or explicit decline values rather
//! than stopping traversal. They may intern types, type the opener in place, and record an
//! inferred view payload in a call's type arguments. `finalize.rs` erases conversation arguments
//! and the closed-view marker from the types it canonicalizes; the payload recorded on a view
//! call remains available to consumers. These are static facts, not a route lookup against a
//! running host: this module performs no file, process, or conversation I/O.

use super::TypeChecker;
use crate::builtins::frame_types;
use crate::{Primitive, SemanticErrorKind, Type, TypeId};
use frame_types::SermoShape;
use radix_hir::{HirExpression, HirItemKind, HirModule};
use radix_lexer::Symbol;

/// The written opener is not assignable to the handler's parameter type.
pub(super) const ISSUE_AD_ROUTE_OPENER_TYPE_MISMATCH: &str = "ad_route_opener_type_mismatch";
/// The handler takes an opener but the call site supplies none.
pub(super) const ISSUE_AD_ROUTE_OPENER_MISSING: &str = "ad_route_opener_missing";
/// The call supplies an opener to a handler that takes none.
pub(super) const ISSUE_AD_ROUTE_OPENER_UNEXPECTED: &str = "ad_route_opener_unexpected";
/// `sermo<O, R> ↦ T` with `T` neither `R` nor `lista<R>`.
pub(super) const ISSUE_SERMO_REPLY_TYPE_MISMATCH: &str = "sermo_reply_type_mismatch";
/// A written `s.tuus<T>()` / `s.meus<T>()` payload that is not the
/// conversation's `R` / `O`.
pub(super) const ISSUE_SERMO_VIEW_TYPE_MISMATCH: &str = "sermo_view_type_mismatch";
/// `meus.sink` toward a Faber handler: handlers cannot read later frames.
pub(super) const ISSUE_AD_HANDLER_SEND_CLOSED: &str = "answer_handler_send_closed";
/// A bare `sermo` flowing into a `sermo<O, R>` slot.
pub(super) const ISSUE_SERMO_TYPED_FROM_UNTYPED: &str = "sermo_typed_from_untyped";
/// Two typed conversations whose `O`/`R` arguments disagree.
pub(super) const ISSUE_SERMO_TYPE_ARGUMENTS_MISMATCH: &str = "sermo_type_arguments_mismatch";

/// Caller-visible payload types of a statically known Faber route handler.
///
/// Both IDs belong to the type table accompanying the route registry. This is a signature
/// snapshot, not proof of handler legality or of runtime route availability. It carries neither
/// an alternate-exit type nor the number of replies a handler may produce.
#[derive(Debug, Clone, Copy)]
pub struct AdRouteTypes {
    /// Handler's first parameter type, or the table's `nihil` type for no parameter.
    /// The call checker treats that sentinel as requiring the opener to be omitted.
    pub opener: TypeId,
    /// Declared normal result or yielded-item type, or `vacuum` for no return annotation.
    /// This describes one reply payload, not a cursor or promissum wrapper.
    pub reply: TypeId,
}

/// Which side of a typed conversation a view method reads: `tuus` carries
/// the reply payload `R`, `meus` the opener payload `O`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SermoView {
    /// `s.tuus<T>()`: each item frame back, typed `R`.
    Tuus,
    /// `s.meus<T>()`: what the caller sends, typed `O`.
    Meus,
}

impl TypeChecker<'_> {
    /// Record the conversation types of every route this module can see:
    /// imported handlers first, then this module's own (which win).
    ///
    /// Called by `check_program` before any body is checked, so forward route calls see
    /// signatures too. Imported types must already have been restored into this type table.
    /// Without an interner, only imported entries are recorded. This does not clear existing
    /// entries or diagnose duplicates; handler validation is a separate pass.
    pub(super) fn collect_ad_route_types(&mut self, hir: &HirModule) {
        for route in self.resolver.imported_ad_routes() {
            self.ad_routes.insert(
                route.route,
                AdRouteTypes {
                    opener: route.opener,
                    reply: route.reply,
                },
            );
        }
        let Some(interner) = self.interner else {
            return;
        };
        let nihil = self.types.primitive(Primitive::None);
        let vacuum = self.types.primitive(Primitive::Void);
        for item in &hir.items {
            let HirItemKind::Function(func) = &item.kind else {
                continue;
            };
            let Some(route) = item
                .annotations
                .iter()
                .find_map(|annotation| annotation.ad_route(interner))
            else {
                continue;
            };
            // A handler without a parameter still opens with `nihil`, and a
            // handler without a return still replies with `vacuum`, so every
            // route entry carries both argument types.
            let opener = func.params.first().map_or(nihil, |param| param.ty);
            let reply = func.ret_ty.unwrap_or(vacuum);
            self.ad_routes.insert(route, AdRouteTypes { opener, reply });
        }
    }

    /// Type `ad '<route>' (opener)`.
    ///
    /// A route with a known handler gets `sermo<O, R>` after the opener is
    /// checked against `O`. An unknown route keeps bare `sermo`, and its
    /// opener (when written) is checked against `valor` under the stream
    /// opener issue. When the `sermo` builtin itself is not registered the
    /// call reports a missing annotation and types as `ignotum`.
    ///
    /// `None` means no opener was written, not an expression whose value is `nihil`.
    /// Even an unexpected opener is checked for its own diagnostics. Opener errors do not
    /// suppress construction of the known route's typed conversation, allowing later checks
    /// to use its signature. The route symbol and all HIR IDs must belong to this analysis.
    pub(super) fn check_ad_expr(
        &mut self,
        route: Symbol,
        opener: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let Some(sermo_def) = frame_types::sermo_def_id(self.resolver) else {
            if let Some(opener) = opener {
                self.check_expr(opener);
            }
            self.missing_type_annotation("sermo_type_not_registered", span);
            return self.types.primitive(Primitive::Unknown);
        };
        let Some(route_types) = self.ad_routes.get(&route).copied() else {
            if let Some(opener) = opener {
                let value = self.types.primitive(Primitive::Value);
                let opener_ty = self.check_expr_with_expected(opener, Some(value));
                self.unify_assign_issue(
                    opener_ty,
                    value,
                    opener.span,
                    super::expr::ISSUE_STREAM_AD_OPENER_TYPE_MISMATCH,
                );
            }
            return frame_types::sermo_type_id(self.types, sermo_def);
        };
        let takes_opener = !matches!(
            self.types.get(route_types.opener),
            Type::Primitive(Primitive::None)
        );
        match (opener, takes_opener) {
            (Some(opener), true) => {
                let opener_ty = self.check_expr_with_expected(opener, Some(route_types.opener));
                self.unify_assign_issue(
                    opener_ty,
                    route_types.opener,
                    opener.span,
                    ISSUE_AD_ROUTE_OPENER_TYPE_MISMATCH,
                );
            }
            (Some(opener), false) => {
                self.check_expr(opener);
                self.ad_route_error(ISSUE_AD_ROUTE_OPENER_UNEXPECTED, route, opener.span);
            }
            (None, true) => self.ad_route_error(ISSUE_AD_ROUTE_OPENER_MISSING, route, span),
            (None, false) => {}
        }
        frame_types::sermo_typed_type_id(
            self.types,
            sermo_def,
            route_types.opener,
            route_types.reply,
        )
    }

    /// Emit a route diagnostic: the issue plus the route's spelling as a
    /// named argument, so tests assert identity rather than message text.
    fn ad_route_error(&mut self, issue: &'static str, route: Symbol, span: radix_lexer::Span) {
        let id =
            super::diagnostic_ids::resolve_typecheck_id(SemanticErrorKind::TypeMismatch, issue);
        let mut error = crate::SemanticError::from_id(id, SemanticErrorKind::TypeMismatch, span);
        if let Some(interner) = self.interner {
            error = error.with_arg("route", interner.resolve(route));
        }
        self.errors.push(error);
    }

    /// Whether `ty` is the typecheck-only closed `meus<T, marker>` view (two
    /// applied args) that a `meus` toward a Faber handler yields.
    ///
    /// This recognizes the registered base and arity only, not the marker's value. Callers
    /// rely on the checked view constructor to supply the marker. Missing registration or
    /// any other outer type returns `false` without a diagnostic.
    pub(super) fn is_closed_meus(&self, ty: TypeId) -> bool {
        let Some(meus_def) = frame_types::meus_def_id(self.resolver) else {
            return false;
        };
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Applied(base, args)
                if args.len() == 2
                    && matches!(self.types.get(*base), Type::Struct(def) if *def == meus_def)
        )
    }

    /// Write an inferred `s.tuus()` / `s.meus()` payload onto the HIR call,
    /// so backends that read the call's type arguments see the same `T` a
    /// written `s.tuus<T>()` would carry.
    ///
    /// Invoke after method checking has canonicalized `name` and established `receiver.ty`
    /// and `view_ty`. An existing argument list is never changed. Missing registration,
    /// receiver type, interner, or recognized payload leaves the empty list unchanged.
    pub(super) fn record_inferred_sermo_view_type_arg(
        &mut self,
        receiver: &HirExpression,
        name: Symbol,
        type_args: &mut Vec<TypeId>,
        view_ty: TypeId,
    ) {
        if !type_args.is_empty() {
            return;
        }
        let Some(interner) = self.interner else {
            return;
        };
        if !matches!(interner.resolve(name), "tuus" | "meus") {
            return;
        }
        let Some(receiver_ty) = receiver.ty else {
            return;
        };
        if !matches!(
            self.sermo_shape(receiver_ty),
            Some(SermoShape::Typed { .. })
        ) {
            return;
        }
        if let Type::Applied(_, args) = self.types.get(self.resolve_inferred_type(view_ty))
            && let Some(radix_types::AppliedArg::Type(payload)) = args.first()
        {
            type_args.push(*payload);
        }
    }

    /// Classify an inference-resolved outer type as a bare or typed conversation.
    ///
    /// `None` means missing builtin registration or an unrecognized shape, not a diagnostic.
    /// Outer aliases and substitutions are resolved first, but access markers and applied
    /// alias bodies are not normalized by this probe.
    pub(super) fn sermo_shape(&self, ty: TypeId) -> Option<SermoShape> {
        let sermo_def = frame_types::sermo_def_id(self.resolver)?;
        frame_types::sermo_shape(self.types, sermo_def, self.resolve_inferred_type(ty))
    }

    /// Check the additional payload constraint on `sermo<O, R> ↦ T`.
    ///
    /// `Some(true)` accepts exactly `R` or the unbounded `lista<R>` carrier after inference
    /// resolution; it does not prove the surrounding materialization route is supported.
    /// `Some(false)` records a reply-type diagnostic. `None` declines bare conversations and
    /// non-conversations, leaving ordinary materialization policy to `convert.rs`.
    pub(super) fn check_typed_sermo_materialize(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) -> Option<bool> {
        let Some(SermoShape::Typed { reply, .. }) = self.sermo_shape(source_ty) else {
            return None;
        };
        let target = self.resolve_inferred_type(target);
        let reply = self.resolve_inferred_type(reply);
        let matches = self.types.equals(target, reply)
            || matches!(self.types.get(target), Type::Array(element) if self.types.equals(*element, reply));
        if !matches {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SERMO_REPLY_TYPE_MISMATCH,
                span,
            );
        }
        Some(matches)
    }

    /// Payload type of `s.tuus<T>()` / `s.meus<T>()` on a typed conversation:
    /// the explicit `T` must be the conversation's `R` / `O`, and an omitted
    /// `T` is inferred. Returns the expected payload without mutating the argument list.
    /// `Some(error_type)` records a mismatched explicit payload; `None` declines a bare or
    /// non-conversation receiver, or more than one explicit argument, for the caller to handle.
    pub(super) fn typed_sermo_view_payload(
        &mut self,
        receiver_ty: TypeId,
        view: SermoView,
        explicit_type_args: &[TypeId],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Some(SermoShape::Typed { opener, reply }) = self.sermo_shape(receiver_ty) else {
            return None;
        };
        let expected = match view {
            SermoView::Tuus => reply,
            SermoView::Meus => opener,
        };
        match explicit_type_args {
            [] => Some(expected),
            [written] => {
                let written_resolved = self.resolve_inferred_type(*written);
                let expected_resolved = self.resolve_inferred_type(expected);
                if !self.types.equals(written_resolved, expected_resolved) {
                    self.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_SERMO_VIEW_TYPE_MISMATCH,
                        span,
                    );
                    return Some(self.error_type);
                }
                Some(expected)
            }
            _ => None,
        }
    }

    /// Named errors for conversation assignability: bare `sermo` does not
    /// flow into `sermo<O, R>`, and two typed conversations must agree.
    /// Typed-to-bare falls through to ordinary struct acceptance. Returns
    /// `Some(error_type)` when a diagnostic was emitted; `None` means this precheck found no
    /// refusal, not that general assignment has succeeded. Payload agreement resolves inference
    /// and uses type equality, not directional assignability or store narrowing.
    pub(super) fn sermo_assign_precheck(
        &mut self,
        from: TypeId,
        to: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Some(SermoShape::Typed {
            opener: to_opener,
            reply: to_reply,
        }) = self.sermo_shape(to)
        else {
            return None;
        };
        match self.sermo_shape(from)? {
            SermoShape::Bare => {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_SERMO_TYPED_FROM_UNTYPED,
                    span,
                );
                Some(self.error_type)
            }
            SermoShape::Typed { opener, reply } => {
                let agree = self.types.equals(
                    self.resolve_inferred_type(opener),
                    self.resolve_inferred_type(to_opener),
                ) && self.types.equals(
                    self.resolve_inferred_type(reply),
                    self.resolve_inferred_type(to_reply),
                );
                if agree {
                    return None;
                }
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_SERMO_TYPE_ARGUMENTS_MISMATCH,
                    span,
                );
                Some(self.error_type)
            }
        }
    }
}
