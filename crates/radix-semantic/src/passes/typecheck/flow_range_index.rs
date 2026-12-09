//! Record whole-access interval proofs for HIR bracket projections.
//!
//! The expression checker supplies checked operands and an `Index` expression's module-local
//! `HirId`. This module reads current range facts, binding types, and resolved tensor shapes,
//! then adds qualifying IDs to `ShapeObligationTable::proven_indexes`. HIR-to-MIR place lowering
//! in `radix-mir-lower/src/lower/place.rs` carries membership as `MirProjection::ProvenIndex`;
//! it does not reconstruct the proof. The key is the whole bracket node, never its index child
//! or the receiver binding. Failable method admission belongs to `flow_range_access`. Recorded
//! membership is not retracted here: rewrites must not reuse an ID for an access with different
//! operands or evaluation-time facts.
//!
//! A scalar list/text index must prove `0 ≼ i <` its named source's current live length. A
//! tensor coordinate must satisfy both inequalities against its own axis, with exact rank
//! agreement and no spread/inferred components. Every component must pass; there is no partial
//! or flattened proof. Literal list/text indices and all-literal tensor accesses are excluded
//! here, leaving static-index checking to the existing access/tensor checks.
//!
//! Facts are queried after operand effects. Assignment-target checking suppresses nested read
//! proofs; `record_store_index_proof` is called after the right-hand side, when the store's facts
//! are known. Unknown types, shapes, ranges, maps, windows, vectors, and matrices record nothing.
//! This is an additional proof query, not type validation: failure is silent and retains normal
//! bounds checking. It mutates the proof table, suppression depth, and index canonicalization
//! state as needed, but emits no diagnostics and performs no file or process I/O.

use handroll::FxHashSet;
use radix_hir::{DefId, HirArrayElement, HirExpression, HirExpressionKind, HirId};

use super::flow_range::{BoundKey, IntRange};
use super::{IndexId, Type, TypeChecker};

impl TypeChecker<'_> {
    /// Insert this checked read's `HirId` only if recording is enabled and every bound holds.
    /// Operands and access ID must belong to this module, with operand effects already checked.
    /// Repeated insertion is harmless; failure does not remove an earlier table entry.
    /// Suppression applies to the whole subtree being checked, so an index nested inside a
    /// store target cannot retain a read proof from the target's earlier typing context.
    pub(super) fn record_index_proof(
        &mut self,
        access: HirId,
        object: &HirExpression,
        index: &HirExpression,
    ) {
        if self.access_state.index_proof_suppressed == 0 && self.index_access_proven(object, index)
        {
            self.shape_obligations.proven_indexes.insert(access);
        }
    }

    /// Prove only the outer bracket of a checked store target after its right-hand side.
    /// Other target shapes are a no-op. Unlike read recording, this does not consult suppression
    /// depth: the assignment checker explicitly chooses the final store evaluation point.
    /// Nested brackets or fields in the target receive no separate proof from this routine;
    /// proving the outer bracket does not certify how its receiver was obtained.
    pub(super) fn record_store_index_proof(&mut self, target: &HirExpression) {
        if let HirExpressionKind::Index(object, index) = &target.kind
            && self.index_access_proven(object, index)
        {
            self.shape_obligations.proven_indexes.insert(target.id);
        }
    }

    /// Run target checking with read-proof recording suppressed, returning the closure result.
    ///
    /// Nesting is supported by a depth counter. A target's embedded index is evaluated at the
    /// store, so facts seen while merely typing the target must not certify that read.
    /// The closure must return normally for the depth to be restored; this is not unwind-safe.
    ///
    /// # Panics
    ///
    /// Propagates a panic from `check` without restoring the suppression depth. With overflow
    /// checks enabled, also panics if the nested suppression counter overflows.
    pub(super) fn without_index_proofs<R>(&mut self, check: impl FnOnce(&mut Self) -> R) -> R {
        self.access_state.index_proof_suppressed += 1;
        let result = check(self);
        self.access_state.index_proof_suppressed -= 1;
        result
    }

    /// Require an integer component with both `0 ≼ component` and `component < bound`.
    /// Missing/incomparable endpoints fail rather than borrowing another axis's proof.
    /// The caller supplies a valid current bound in this checker's identity space. This query
    /// does not check rank or receiver type; tensor method checking also uses it per component.
    pub(super) fn component_proven(&self, component: &HirExpression, bound: &BoundKey) -> bool {
        if !self.is_integer_expr(component) {
            return false;
        }
        // The shared containment reader owns literal, window-end and ranged-cell
        // evidence; a contained verdict here is the interval search's answer
        // before it runs. Anything else falls through unchanged.
        if matches!(
            super::tensor_index::index_containment(self, component, bound),
            super::tensor_index::Containment::Contained(_)
        ) {
            return true;
        }
        let range: IntRange = self.range_of_expr(component);
        range.proves_at_least(&BoundKey::Const(0), false)
            && self.range_proves_at_most(&range, bound, true, &mut FxHashSet::default())
    }

    /// Follow current upper facts through immutable bindings, combining strictness at every edge.
    /// `Binding` keys have no mutable form; the visited set fails closed on contradictory cycles.
    pub(super) fn range_proves_at_most(
        &self,
        range: &IntRange,
        bound: &BoundKey,
        strict: bool,
        visited: &mut FxHashSet<DefId>,
    ) -> bool {
        if self.flow.range_flow.proves_at_most(range, bound, strict) {
            return true;
        }
        let Some(endpoint) = &range.hi else {
            return false;
        };
        let intermediate = match &endpoint.key {
            BoundKey::Binding(intermediate) => *intermediate,
            BoundKey::Axis(super::flow_range::AxisIdentity::Param(name)) => {
                let Some(def_id) = self.fn_scope.size_params.def_for_name(*name) else {
                    return false;
                };
                def_id
            }
            _ => return false,
        };
        if !visited.insert(intermediate) {
            return false;
        }
        self.flow.range_flow.get(intermediate).is_some_and(|next| {
            self.range_proves_at_most(next, bound, strict && !endpoint.strict, visited)
        })
    }

    /// Dispatch after peeling access markers and references from the receiver's value type.
    /// Collection length proofs still require a direct, recognized binding source; knowing a
    /// reference's element type alone does not supply a live-length identity.
    fn index_access_proven(&mut self, object: &HirExpression, index: &HirExpression) -> bool {
        let Some(object_ty) = self.value_type(object) else {
            return false;
        };
        let mut ty = self.resolve_inferred_type(object_ty);
        ty = self.types.peel_access_marker(ty).1;
        while let Type::Ref(_, inner) = self.types.get(ty).clone() {
            ty = self.resolve_inferred_type(inner);
            ty = self.types.peel_access_marker(ty).1;
        }
        match self.types.get(ty).clone() {
            Type::Tensor(_, shape) => self.tensor_access_proven(shape, index),
            _ if self.has_live_length(ty) && !self.is_range_valued(index) => {
                let Some(source) = self.length_source(object) else {
                    return false;
                };
                let bound = self.flow.range_flow.live_length(source);
                super::integer_range::const_int_value(index).is_none()
                    && self.component_proven(index, &bound)
            }
            _ => false,
        }
    }

    /// Whether a kernel slice binding's element access has the whole-access
    /// interval proof lowering trusts.
    pub(super) fn kernel_slice_access_proven(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
    ) -> bool {
        self.index_access_proven(object, index)
    }

    /// Whether the index is a window or other non-scalar value.
    fn is_range_valued(&self, index: &HirExpression) -> bool {
        matches!(index.kind, HirExpressionKind::Range { .. }) || !self.is_integer_expr(index)
    }

    /// Match scalar or plain coordinate-list syntax to the resolved axis list, without flattening.
    /// Unknown axes, empty coordinates, rank mismatch, and non-expression elements fail closed.
    /// Mixed literal/dynamic coordinates are allowed, but every literal still needs its own
    /// axis proof. A finite flattened scalar can prove a one-axis access; this routine never
    /// treats one scalar interval as evidence for several tensor dimensions.
    fn tensor_access_proven(&mut self, shape: IndexId, index: &HirExpression) -> bool {
        let Some(axes) = self.axis_bounds(shape) else {
            return false;
        };
        let components: Vec<&HirExpression> = match &index.kind {
            HirExpressionKind::Array(elements) => {
                let mut components = Vec::with_capacity(elements.len());
                for element in elements {
                    let HirArrayElement::Expr(component) = element else {
                        return false;
                    };
                    components.push(component);
                }
                components
            }
            _ => vec![index],
        };
        if components.is_empty() || components.len() != axes.len() {
            return false;
        }
        // An all-literal access is the constant-index case the checker's
        // static range proof and the device literal-coordinate analysis
        // already own; it records nothing here.
        if components
            .iter()
            .all(|component| super::integer_range::const_int_value(component).is_some())
        {
            return false;
        }
        components.iter().zip(&axes).all(|(component, axis)| {
            !matches!(component.kind, HirExpressionKind::Range { .. })
                && axis
                    .as_ref()
                    .is_some_and(|bound| self.component_proven(component, bound))
        })
    }
}
