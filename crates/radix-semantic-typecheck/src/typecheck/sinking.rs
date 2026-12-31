//! Recognition and registration of the compiler's sinking contract.
//!
//! `ordering.rs` dispatches a locally marked HIR interface here during declaration collection,
//! or supplies an imported definition whose resolver metadata names the sinking role. Local
//! recognition requires one type parameter and exactly `sink(T) → vacuum ⇥ E` and
//! `flush() → vacuum ⇥ E`, in either order. Imported claims trust the exported role metadata;
//! this module does not recheck their method shapes. All IDs must belong to the checker's
//! resolver and type table, and method symbols to its interner.
//!
//! The first valid identity is stored in `TypeTable::sinking_contract`. Repeated claims of that
//! identity are harmless; a different claimant reports a named duplicate and leaves the first
//! intact. A bad local shape reports without changing the slot. An absent claim leaves the slot
//! as it was, normally `None`; ordinary struct/parameter sink checks then have no contract to
//! consult, though built-in collection and directional-view sink paths remain independent.
//!
//! `call.rs` owns sink operands and conformance lookup; import-binding bookkeeping lives in
//! `ordering.rs`, and role spellings in `radix_contract.rs`. Registration only mutates the type
//! table and diagnostic list: it does not rewrite HIR, perform writes, or launch tools.

use radix_hir::{DefId, HirInterface, HirInterfaceMethod};
use radix_lexer::Span;
use radix_types::{Primitive, Type};

use super::TypeChecker;
use crate::radix_contract::{
    RadixContractRole, SINKING_FLUSH_METHOD, SINKING_METHOD, contract_error,
};

/// `@ radix contract "sinking"` on an implendum whose shape is not
/// `Name<T> { sink(T) → vacuum ⇥ E; flush() → vacuum ⇥ E }`.
const ISSUE_SINKING_CONTRACT_SHAPE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::RadixContractSinkingShape;

/// A second implendum claims the sinking role in one unit.
const ISSUE_SINKING_CONTRACT_DUPLICATE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::RadixContractDuplicate;

impl TypeChecker<'_> {
    /// Validate and claim a local interface already selected by its sinking annotation.
    ///
    /// The caller supplies its definition identity and annotation/declaration span; this
    /// function does not inspect annotations. Missing method-name interning fails the shape
    /// check. A shape or duplicate diagnostic is appended without replacing an earlier claim.
    pub(super) fn register_local_sinking_contract(
        &mut self,
        def_id: DefId,
        interface: &HirInterface,
        span: Span,
    ) {
        if !self.sinking_contract_shape_ok(interface) {
            self.errors
                .push(contract_error(span, ISSUE_SINKING_CONTRACT_SHAPE));
            return;
        }
        self.claim_sinking_contract(def_id, span);
    }

    /// Claim an imported interface only when its resolver metadata names the sinking role.
    ///
    /// Missing or different role metadata is a no-op. The imported interface's shape is
    /// trusted here rather than reconstructed; the caller must supply coherent import facts.
    ///
    /// The import carries no local source span, so a duplicate claim from
    /// this path reports at the default (empty) span rather than a real one.
    pub(super) fn register_imported_sinking_contract(&mut self, def_id: DefId) {
        if self
            .resolver
            .imported_contract_role(def_id)
            .and_then(RadixContractRole::parse)
            == Some(RadixContractRole::Sinking)
        {
            if self.interner.is_some_and(|interner| {
                self.resolver
                    .is_deprecated_io_only_interface(def_id, interner)
            }) {
                self.contracts.deprecated_io_sinking_contract = Some(def_id);
                return;
            }
            self.claim_sinking_contract(def_id, Span::default());
        }
    }

    /// Claim the sinking role for `def_id`, or report a duplicate when a
    /// different implendum already holds it. Re-registering the same def
    /// (for example once as a local item and once through its import) is
    /// idempotent, never a duplicate.
    fn claim_sinking_contract(&mut self, def_id: DefId, span: Span) {
        match self.types.sinking_contract {
            Some(existing) if existing != def_id => {
                self.errors
                    .push(contract_error(span, ISSUE_SINKING_CONTRACT_DUPLICATE));
            }
            _ => self.types.sinking_contract = Some(def_id),
        }
    }

    /// Test the required method count, names, parameter types, and return-channel shapes.
    ///
    /// The two methods may appear in either order; `sink` must take the interface's own
    /// bare `Type::Param`, and each method may choose its own error identity. This is not
    /// full interface validation: parameter modes, method generics, and bodies are not
    /// inspected, and aliases are not expanded when matching `T` or `vacuum`.
    fn sinking_contract_shape_ok(&self, interface: &HirInterface) -> bool {
        let ([param], methods) = (
            interface.type_params.as_slice(),
            interface.methods.as_slice(),
        ) else {
            return false;
        };
        let is_sink = |method: &HirInterfaceMethod| {
            self.interner
                .is_some_and(|interner| interner.resolve(method.name) == SINKING_METHOD)
                && matches!(
                    method.params.as_slice(),
                    [item] if matches!(self.types.get(item.ty), Type::Param(sym) if *sym == param.name)
                )
                && self.returns_vacuum_with_err(method)
        };
        let is_flush = |method: &HirInterfaceMethod| {
            self.interner
                .is_some_and(|interner| interner.resolve(method.name) == SINKING_FLUSH_METHOD)
                && method.params.is_empty()
                && self.returns_vacuum_with_err(method)
        };
        let [first, second] = methods else {
            return false;
        };
        (is_sink(first) && is_flush(second)) || (is_flush(first) && is_sink(second))
    }

    /// `→ vacuum ⇥ E`: the error identity is the contract's own choice, so
    /// only its presence is required, not a particular type.
    fn returns_vacuum_with_err(&self, method: &HirInterfaceMethod) -> bool {
        method
            .ret_ty
            .is_some_and(|ret| matches!(self.types.get(ret), Type::Primitive(Primitive::Void)))
            && method.err_ty.is_some()
    }
}
