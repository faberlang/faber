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

use handroll::FxHashMap;
use radix_hir::{DefId, HirArrayElement, HirExpression, HirExpressionKind, HirId};

use super::flow_range::{BoundKey, IntRange};
use super::{IndexId, Type, TypeChecker};

/// Per-binding search state while following symbolic upper bounds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CeilingVisit {
    /// Currently on the active path under a strict requirement; re-entry is a cycle.
    ActiveStrict,
    /// Exhausted under a strict requirement; a later path that carries strictness may revisit.
    DoneStrict,
    /// Active or exhausted under a non-strict requirement; no revisit can succeed.
    Relaxed,
}

impl TypeChecker<'_> {
    /// Insert this checked read's `HirId` only if recording is enabled and every bound holds.
    /// Operands and access ID must belong to this module, with operand effects already checked.
    /// Repeated insertion is harmless; failure does not remove an earlier table entry.
    /// Suppression applies while the target is typed. Nested index reads in a store
    /// target are recorded later, at the store, by `record_store_index_proof`.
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

    /// Prove the outer bracket of a checked store target after its right-hand side,
    /// and prove nested index reads in its receiver and index operand.
    /// Other target shapes are a no-op. Unlike read recording, this does not consult suppression
    /// depth: the assignment checker explicitly chooses the store evaluation point.
    /// The outermost bracket is the store, not a read. An unproven nested index is left
    /// out of the proof table so ordinary bounds checking still applies.
    pub(super) fn record_store_index_proof(&mut self, target: &HirExpression) {
        match &target.kind {
            HirExpressionKind::Index(object, index) => {
                self.record_nested_index_reads(object);
                self.record_nested_index_reads(index);
            }
            HirExpressionKind::Field(object, _) => self.record_nested_index_reads(object),
            _ => {}
        }
        if let HirExpressionKind::Index(object, index) = &target.kind
            && self.index_access_proven(object, index)
        {
            self.shape_obligations.proven_indexes.insert(target.id);
        }
    }

    /// Record proof tags for structural index reads in a store target after the right-hand side.
    fn record_nested_index_reads(&mut self, place: &HirExpression) {
        match &place.kind {
            HirExpressionKind::Index(object, index) => {
                if self.index_access_proven(object, index) {
                    self.shape_obligations.proven_indexes.insert(place.id);
                }
                self.record_nested_index_reads(object);
                self.record_nested_index_reads(index);
            }
            HirExpressionKind::Field(object, _) | HirExpressionKind::Unary(_, object) => {
                self.record_nested_index_reads(object);
            }
            HirExpressionKind::Binary(_, left, right) => {
                self.record_nested_index_reads(left);
                self.record_nested_index_reads(right);
            }
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    if let HirArrayElement::Expr(expr) = element {
                        self.record_nested_index_reads(expr);
                    }
                }
            }
            // Calls and control flow may have different local evaluation facts.
            _ => {}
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
            && self.range_proves_at_most(&range, bound, true)
    }

    /// Follow current upper facts through immutable bindings, combining strictness at every edge.
    /// `Binding` keys have no mutable form; active cycles fail closed, while a binding that
    /// failed a strict query may be revisited once a later path relaxes the requirement.
    pub(super) fn range_proves_at_most(
        &self,
        range: &IntRange,
        bound: &BoundKey,
        strict: bool,
    ) -> bool {
        self.range_proves_at_most_walk(range, bound, strict, &mut FxHashMap::default())
    }

    fn range_proves_at_most_walk(
        &self,
        range: &IntRange,
        bound: &BoundKey,
        strict: bool,
        visited: &mut FxHashMap<DefId, CeilingVisit>,
    ) -> bool {
        if self.flow.range_flow.proves_at_most(range, bound, strict) {
            return true;
        }
        if let BoundKey::Axis(super::flow_range::AxisIdentity::Param(name)) = bound
            && let Some(param_def) = self.fn_scope.size_params.def_for_name(*name)
            && let Some(param_range) = self.flow.range_flow.get(param_def)
            && let Some(param_lo) = param_range.lo.as_ref().and_then(|ep| match ep.key {
                BoundKey::Const(value) => {
                    if ep.strict {
                        value.checked_add(1)
                    } else {
                        Some(value)
                    }
                }
                _ => None,
            })
        {
            let proven_by_param_lo = range.ceilings().any(|ep| {
                let BoundKey::Const(c_val) = ep.key else {
                    return false;
                };
                let Some(c_eff) = (if ep.strict {
                    c_val.checked_sub(1)
                } else {
                    Some(c_val)
                }) else {
                    return false;
                };
                if strict {
                    c_eff < param_lo
                } else {
                    c_eff <= param_lo
                }
            });
            if proven_by_param_lo {
                return true;
            }
        }
        for endpoint in range.ceilings() {
            let intermediate = match &endpoint.key {
                BoundKey::Binding(intermediate) => *intermediate,
                BoundKey::Axis(super::flow_range::AxisIdentity::Param(name)) => {
                    let Some(def_id) = self.fn_scope.size_params.def_for_name(*name) else {
                        continue;
                    };
                    def_id
                }
                _ => continue,
            };
            let Some(next) = self.flow.range_flow.get(intermediate) else {
                continue;
            };
            let next_strict = strict && !endpoint.strict;
            let enter = match (visited.get(&intermediate).copied(), next_strict) {
                (None, true) => CeilingVisit::ActiveStrict,
                (None | Some(CeilingVisit::DoneStrict), false) => CeilingVisit::Relaxed,
                _ => continue,
            };
            visited.insert(intermediate, enter);
            if self.range_proves_at_most_walk(next, bound, next_strict, visited) {
                return true;
            }
            if enter == CeilingVisit::ActiveStrict {
                visited.insert(intermediate, CeilingVisit::DoneStrict);
            }
        }
        false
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
