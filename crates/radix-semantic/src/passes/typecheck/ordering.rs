//! Ordering-contract registration, conformance queries, and ordering-glyph HIR adaptation.
//!
//! Local interfaces arrive from `collect.rs` after method collection; imported roles and
//! signatures arrive from the resolver through `collect_imported_file_interfaces`.
//! A local marked contract must have one type parameter and one non-failable
//! `compare(T) -> numerus` method. Imported role metadata is trusted here without that
//! shape check. The first ordering definition is retained in `TypeTable`; a different
//! claimant emits a diagnostic. Closing/sinking role registration delegates elsewhere.
//!
//! All definition/type/HIR IDs and symbols must belong to this analysis. Conformance
//! queries combine `radix_types::ordering::ordering_kind` with collected implementation
//! clauses and current generic bounds. Built-in classification itself needs no marked
//! contract; nominal and generic witnesses do. Selective import binding IDs are also
//! recorded in the type table for consumers that omit compiler-supplied contracts.
//!
//! `ops.rs` calls glyph checking only for the four ordering operators and after operand
//! typechecking. A conforming struct or bounded parameter is rewritten in place from
//! `a OP b` to `a.compare(b) OP 0`; a conforming tuple remains a binary node for consumer
//! lowering. Rewrites require the collected interface method symbol and an allocator
//! seeded above existing HIR IDs by `check_program`, with enough `u32` space remaining.
//! Original operand nodes survive as receiver and argument; new wrapper/zero nodes are
//! typed `numerus`. The enclosing comparison is still typed by the caller.
//!
//! Registration and mismatches append diagnostics rather than aborting traversal.
//! `None` from glyph checking delegates to scalar rules; a handled mismatch still
//! returns `bivalens`. Missing interner/method metadata can skip registration or a
//! rewrite as described at the helper. This module mutates HIR and semantic tables but
//! performs no I/O. HIR consumers and MIR lowering interpret the resulting method calls
//! or tuple ordering after successful semantic analysis; execution is not performed here.

use radix_hir::{
    DefId, HirAnnotation, HirBinOp, HirCallArg, HirExpression, HirExpressionKind, HirId,
    HirInterface, HirLiteral,
};
use radix_lexer::Symbol;
use radix_types::ordering::{OrderingKind, ordering_kind};
use radix_types::{ContractRef, Type, TypeId};

use super::TypeChecker;
use crate::radix_contract::{ORDERING_METHOD, RadixContractRole, contract_error, role_from_hir};

/// `@ radix contract "ordering"` on an implendum whose shape is not
/// `Name<T> { compare(T other) → numerus }`.
const ISSUE_ORDERING_CONTRACT_SHAPE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::RadixContractOrderingShape;

/// A second implendum claims the ordering role in one unit.
const ISSUE_ORDERING_CONTRACT_DUPLICATE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::RadixContractDuplicate;

impl TypeChecker<'_> {
    /// Register a marked local interface after its methods have been collected.
    ///
    /// `def_id`, annotation symbols, and signature types must share this checker's
    /// namespaces. Closing/sinking roles delegate to their own registration modules.
    /// Ordering claims require `ordering_contract_shape_ok`; malformed or duplicate
    /// claims append a contract diagnostic and leave the existing ordering owner intact.
    /// Unmarked/other roles, or an absent interner, are no-ops here. Unknown-role/site
    /// validation is owned by other semantic checks, not this method.
    pub(super) fn register_local_contract_role(
        &mut self,
        def_id: DefId,
        annotations: &[HirAnnotation],
        interface: &HirInterface,
        span: radix_lexer::Span,
    ) {
        let Some(interner) = self.interner else {
            return;
        };
        let role = role_from_hir(annotations, interner);
        if role == Some(RadixContractRole::Closing) {
            self.register_local_closing_contract(def_id, interface, span);
            return;
        }
        if role == Some(RadixContractRole::Sinking) {
            self.register_local_sinking_contract(def_id, interface, span);
            return;
        }
        if role != Some(RadixContractRole::Ordering) {
            return;
        }
        if !self.ordering_contract_shape_ok(interface) {
            self.errors
                .push(contract_error(span, ISSUE_ORDERING_CONTRACT_SHAPE));
            return;
        }
        self.claim_ordering_contract(def_id, span);
    }

    /// Register resolver-supplied roles for an imported interface definition.
    ///
    /// Also delegates closing/sinking registration. Missing/unrecognized role metadata
    /// does not claim ordering. Ordering signatures are not shape-validated here; import
    /// metadata is trusted. Repeated registration of the same definition is harmless;
    /// another owner emits a duplicate diagnostic with a default span because the local
    /// HIR does not provide the imported declaration's source location.
    pub(super) fn register_imported_contract_role(&mut self, def_id: DefId) {
        self.register_imported_closing_contract(def_id);
        self.register_imported_sinking_contract(def_id);
        let role = self
            .resolver
            .imported_contract_role(def_id)
            .and_then(RadixContractRole::parse);
        if role == Some(RadixContractRole::Ordering) {
            self.claim_ordering_contract(def_id, radix_lexer::Span::default());
        }
    }

    /// Record selective binding IDs that denote the known ordering or sinking contract.
    ///
    /// Call after imported roles are registered. The resolver must expose each binding's
    /// consumer-local type; only a direct `Type::Interface` match is recorded. Missing
    /// metadata or other types are skipped, and no diagnostic is emitted. The type-table
    /// sets let output consumers omit compiler-supplied contract imports; repeated calls
    /// are idempotent.
    pub(super) fn record_ordering_contract_bindings(&mut self, import: &radix_hir::HirImport) {
        for item in &import.items {
            let Some(ty) = self.resolver.selective_import_type(item.def_id) else {
                continue;
            };
            let Type::Interface(def) = self.types.get(ty) else {
                continue;
            };
            let def = *def;
            if Some(def) == self.types.ordering_contract {
                self.types.ordering_contract_bindings.insert(item.def_id);
            } else if Some(def) == self.types.sinking_contract {
                self.types.sinking_contract_bindings.insert(item.def_id);
            }
        }
    }

    /// Claim the analysis's single ordering definition without replacing another owner.
    /// Repeating the same ID is accepted. A different ID appends a duplicate diagnostic
    /// at the supplied span, retaining the first claim for deterministic later queries.
    fn claim_ordering_contract(&mut self, def_id: DefId, span: radix_lexer::Span) {
        match self.types.ordering_contract {
            Some(existing) if existing != def_id => {
                self.errors
                    .push(contract_error(span, ISSUE_ORDERING_CONTRACT_DUPLICATE));
            }
            _ => self.types.ordering_contract = Some(def_id),
        }
    }

    /// Test the local one-parameter, one-method `compare(T) -> numerus` signature.
    /// Checks the interned method name, direct parameter reference, bare return primitive,
    /// and absence of a declared error type. Missing interner/return type fails. This
    /// predicate does not validate method bodies or additional method metadata.
    fn ordering_contract_shape_ok(&self, interface: &HirInterface) -> bool {
        let ([param], [method]) = (
            interface.type_params.as_slice(),
            interface.methods.as_slice(),
        ) else {
            return false;
        };
        let names_compare = self
            .interner
            .is_some_and(|interner| interner.resolve(method.name) == ORDERING_METHOD);
        let takes_t = matches!(
            method.params.as_slice(),
            [other] if matches!(self.types.get(other.ty), Type::Param(sym) if *sym == param.name)
        );
        let returns_number = method.ret_ty.is_some_and(|ret| {
            matches!(
                self.types.get(ret),
                Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed)
            )
        });
        // `err_ty.is_none()`: `compare` may not declare a failure channel —
        // the ordering glyphs are total, so a failable `compare` is a
        // misshapen contract, not a partial order.
        names_compare && takes_t && returns_number && method.err_ty.is_none()
    }

    /// Classify ordering from built-in carriers and collected nominal/generic witnesses.
    ///
    /// Resolves the outer type first, then delegates to `ordering_kind`. Structs need a
    /// collected implementation of the registered contract with exactly `Self` as its
    /// argument. Parameters need the corresponding self-bound in `current_generic_bounds`.
    /// Built-ins and eligible nonempty tuples can classify even without a registered
    /// contract; only those nominal callbacks require one. `None` means the shared
    /// classifier or a callback does not admit the type. This query does not validate a
    /// `compare` body or imply backend support; outer inference resolution may compress
    /// substitutions even though the receiver is shared.
    pub(super) fn ordering_kind_of(&self, ty: TypeId) -> Option<OrderingKind> {
        let ty = self.resolve_inferred_type(ty);
        let contract = self.types.ordering_contract;
        let genus_conforms = |def: DefId| {
            let Some(contract) = contract else {
                return false;
            };
            self.contracts
                .implemented_contracts
                .get(&def)
                .is_some_and(|declared| {
                    declared.iter().any(|declared| {
                        declared.contract == contract
                            && matches!(declared.args.as_slice(),
                            [arg] if matches!(self.types.get(self.resolve_inferred_type(*arg)),
                                Type::Struct(inner) if *inner == def))
                    })
                })
        };
        let param_conforms = |sym: Symbol| {
            let Some(contract) = contract else {
                return false;
            };
            self.fn_scope.generic_bounds.bounds.get(&sym).is_some_and(|bounds| {
                bounds.iter().any(|bound| {
                    bound.contract == contract
                        && matches!(bound.args.as_slice(),
                            [arg] if matches!(self.types.get(*arg), Type::Param(inner) if *inner == sym))
                })
            })
        };
        ordering_kind(self.types, ty, &genus_conforms, &param_conforms)
    }

    /// Supply compiler-known closing conformance or a built-in ordering witness.
    ///
    /// Closing has first refusal via `builtin_satisfies_closing`. For ordering, `required`
    /// must name the registered contract with one argument equal to the resolved witness.
    /// Built-in scalar kinds or a classified tuple then satisfy it; a top-level struct or
    /// parameter returns `false` so the ordinary nominal-bound checker can handle it.
    /// A tuple's elements may themselves use collected nominal/generic witnesses.
    /// Missing roles, wrong arity, unequal arguments, and unsupported carriers return
    /// `false` without diagnostics; `false` is not a final conformance rejection.
    pub(super) fn builtin_satisfies_contract(
        &self,
        witness: TypeId,
        required: &ContractRef,
    ) -> bool {
        if self.builtin_satisfies_closing(witness, required) {
            return true;
        }
        if self.types.ordering_contract != Some(required.contract) {
            return false;
        }
        let [arg] = required.args.as_slice() else {
            return false;
        };
        let witness = self.resolve_inferred_type(witness);
        if !self.types.equals(witness, self.resolve_inferred_type(*arg)) {
            return false;
        }
        matches!(
            self.ordering_kind_of(witness),
            Some(
                OrderingKind::Integer
                    | OrderingKind::Float
                    | OrderingKind::Text
                    | OrderingKind::Instant
                    | OrderingKind::Tuple(_)
            )
        )
    }

    /// Check the contract/tuple path for `≺`, `≻`, `≼`, or `≽` on checked operands.
    ///
    /// Only the left classification chooses this path. `None` delegates unsupported
    /// left carriers and built-in scalars to `ops.rs`, without comparing the right type.
    /// A selected pair must have equal resolved types after access-marker peeling;
    /// otherwise a mismatch is reported at `rhs` and `Some(bivalens)` is retained.
    /// Struct/parameter pairs attempt an in-place `compare` rewrite; tuples stay binary.
    /// `Some` can coexist with diagnostics or a skipped rewrite when method metadata is
    /// missing, so it is a dispatch decision, not a certificate of successful analysis.
    pub(super) fn check_contract_ordering(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let kind = self.ordering_kind_of(lhs_ty)?;
        if !matches!(
            kind,
            OrderingKind::Class(_) | OrderingKind::Param | OrderingKind::Tuple(_)
        ) {
            return None;
        }
        let lhs_resolved = self.resolve_inferred_type(lhs_ty);
        let rhs_resolved = self.resolve_inferred_type(rhs_ty);
        let lhs_peeled = self.types.peel_access_marker(lhs_resolved).1;
        let rhs_peeled = self.types.peel_access_marker(rhs_resolved).1;
        if !self.types.equals(lhs_peeled, rhs_peeled) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::OrderingOperandsDiffer,
                rhs.span,
            );
            return Some(self.bool_type());
        }
        if matches!(kind, OrderingKind::Class(_) | OrderingKind::Param) {
            self.rewrite_glyph_to_compare(op, lhs, rhs);
        }
        Some(self.bool_type())
    }

    /// Move checked operands into `a.compare(b) OP 0` without rechecking the method call.
    ///
    /// Requires an ordering operator and previously established conformance/signature
    /// facts. Missing method metadata is a silent no-op. Otherwise new wrapper/zero IDs
    /// come from `fresh_hir_id`; original nodes (including IDs/types/spans) move into the
    /// receiver and sole argument. New expressions are typed `numerus`; the zero uses
    /// the left operand span and the call argument retains the right operand span.
    /// The parent binary node/operator is untouched. `check_program` must have seeded
    /// the allocator with enough remaining ID space.
    ///
    /// # Panics
    ///
    /// Debug builds assert that `op` is one of the four ordering variants, after the
    /// rewrite. ID allocation also has `fresh_hir_id`'s overflow precondition.
    fn rewrite_glyph_to_compare(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) {
        let Some(compare) = self.ordering_method_symbol() else {
            return;
        };
        let number = self.number_type();
        let span = lhs.span;
        let placeholder = |id: HirId| HirExpression {
            id,
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(number),
            span,
        };
        // Move rather than clone: the original expressions keep their identities in
        // their new roles, and later HIR walks must not see duplicate operand IDs.
        let call_id = self.fresh_hir_id();
        let receiver = std::mem::replace(lhs, placeholder(call_id));
        let zero_id = self.fresh_hir_id();
        let other = std::mem::replace(rhs, placeholder(zero_id));
        let arg_span = other.span;
        lhs.kind = HirExpressionKind::MethodCall(
            Box::new(receiver),
            compare,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: other,
                span: arg_span,
            }],
            None,
        );
        debug_assert!(matches!(
            op,
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
        ));
        // The four ordering glyphs are the only callers; the assert above
        // stops a future caller from silently comparing a non-ordering result
        // against zero.
    }

    /// Fetch the first collected method symbol of the registered ordering interface.
    /// The local shape check guarantees it is the sole `compare` method; imported
    /// metadata must provide that invariant. `None` means no role, no method table, or
    /// an empty table, and makes glyph rewriting a no-op rather than guessing a symbol.
    fn ordering_method_symbol(&self) -> Option<Symbol> {
        let contract = self.types.ordering_contract?;
        let methods = self.contracts.interfaces.get(&contract)?;
        methods.keys().copied().next()
    }

    /// Allocate one synthetic expression identity in the current module's HIR namespace.
    ///
    /// `check_program` seeds the counter above the module maximum before body traversal;
    /// callers outside that path must establish equivalent disjointness. Advances the
    /// counter without scanning HIR, recording a side-table entry, or checking exhaustion.
    /// The counter and its increment must fit `u32`; release overflow must not be relied
    /// on because it could reuse existing IDs.
    ///
    /// # Panics
    ///
    /// Panics on counter overflow when overflow checks are enabled.
    pub(super) fn fresh_hir_id(&mut self) -> HirId {
        let id = HirId(self.ids.next_hir_id);
        self.ids.next_hir_id += 1;
        id
    }
}
