//! Type-test dispatch for nominal-union members and collected interface implementors.
//!
//! MIR has member-specific methods and field projections, not union-level ones. This module
//! consumes analyzed receiver types plus `context.rs` method-target and interface-implementor maps,
//! and emits narrowing temporaries and explicit CFG arms. `runtime.rs` calls the method path;
//! `place.rs` and assignment lowering in `lower.rs` call the union field paths. Semantic checking
//! owns common member signatures/types; this file does not recompute the overlap. This is dispatch
//! over structural `Type::Union` alternatives or an interface's implementors, not enum-variant
//! matching; pattern dispatch lives in `discerne.rs`. No vtable is built here.
//!
//! The member set must be nonempty and cover the receiver's possible runtime types. All but the
//! last member are tested; the last is the default arm, relying on that coverage instead of adding
//! an unreachable mismatch edge. Interface dispatch uses the collected implementor set, including
//! registered imports, not dynamic implementor discovery. That collected set must be complete for
//! values reaching this function; missing an implementor would invalidate the untested default arm.
//! Dispatch enters on an open builder frontier; type/symbol/definition IDs must match its arenas
//! and context maps. Receiver and argument HIR are lowered before the type tests, but existing
//! places are reused, not snapshotted against later mutation. Target lookup precedes method-call
//! evaluation, so a missing target declines the route without emitting a partial evaluation.
//! Successful arms carry non-vacuum results through shared temporary storage rather than
//! block-local value IDs.
//!
//! Field writes update the narrowed value and then write it back to the receiver place, preserving
//! stores when narrowing copies a value. Entry points return specialization probes so callers
//! distinguish an unhandled receiver from a selected route with no usable result. Another route may be tried
//! only for outer `None`; a selected failure uses `Some(Err(_))` and must be propagated without
//! reevaluating its HIR inputs.
//! Failure or divergence may retain partial MIR and diagnostics; there is no rollback. All effects
//! here are construction of MIR and builder state, with no I/O or method execution. `lower.rs`
//! later assembles and validates the resulting CFG.

#[allow(clippy::wildcard_imports)]
// Shared builder operations and HIR/MIR vocabulary are defined by the parent lowering module.
use super::*;
use radix_hir::HirCallArg;

/// A dispatch alternative pairing its semantic receiver type with its nominal method owner.
///
/// Both IDs belong to the builder's analyzed context; the type may retain generic arguments while
/// the definition identifies the struct used to look up a method target.
#[derive(Clone, Copy)]
struct DispatchMember {
    /// Type assigned to the narrowed receiver temporary and used by its runtime type test.
    ty: TypeId,
    /// Struct definition whose member method implements this alternative.
    def_id: DefId,
}

impl FunctionBuilder<'_> {
    /// Collect an ordered union of at least two receivers recognized as nominal structs.
    ///
    /// Peels receiver aliases and at most one access marker before recognizing the union. Each
    /// member uses the same peeling through `method_receiver_struct_def`; an applied member's base
    /// must directly name a struct. `None` means non-union, a degenerate list, or an unrecognized
    /// member; no diagnostic is recorded. Success retains the original member IDs and union order.
    fn nominal_union_dispatch_members(&self, ty: TypeId) -> Option<Vec<DispatchMember>> {
        let payload = self.method_receiver_payload_id(ty);
        let Type::Union(members) = self.normalized_type(payload) else {
            return None;
        };
        if members.len() < 2 {
            return None;
        }
        members
            .iter()
            .map(|member| {
                let def_id = self.method_receiver_struct_def(*member)?;
                Some(DispatchMember { ty: *member, def_id })
            })
            .collect()
    }

    /// Read the collected nominal implementors of an interface receiver, preserving vector order.
    ///
    /// Access markers, aliases at the receiver boundary, and an applied interface base are handled
    /// before lookup. `None` means non-interface input or a missing map entry. Existing entries are
    /// copied without an emptiness check; `context.rs` populates them by adding implementors, and
    /// callers rely on that construction rule. Registered imported implementors participate too;
    /// imported generic implementors are skipped during context collection. This lookup does not
    /// discover new implementations or specialize interface type arguments.
    fn interface_dispatch_members(&self, ty: TypeId) -> Option<Vec<DispatchMember>> {
        let mut payload = self.normalized_type(self.method_receiver_payload_id(ty));
        if let Type::Applied(base, _) = payload {
            payload = self.normalized_type(*base);
        }
        let Type::Interface(contract) = payload else {
            return None;
        };
        let implementors = self
            .context
            .frozen
            .dispatch
            .interface_implementors
            .get(contract)?;
        Some(
            implementors
                .iter()
                .map(|(def_id, ty)| DispatchMember { ty: *ty, def_id: *def_id })
                .collect(),
        )
    }

    /// Construct a type-test chain, invoking `arm` once per member during MIR construction.
    ///
    /// Members must be nonempty, ordered consistently with caller-owned targets, and exhaustive
    /// for `receiver_place`. The last member has no runtime test, even for a one-member interface
    /// list. Each callback receives a narrowed temporary and must produce an operand assignable to
    /// `result_ty` on its open path. Runtime execution chooses only one arm; the callback itself runs
    /// for every constructed alternative. Non-vacuum results use one shared temporary; vacuum
    /// returns a unit constant. The join is selected only when an arm reaches it; otherwise it is
    /// sealed unreachable. Narrowing assigns the original place to a member-typed temporary; the
    /// type test and exhaustive-default invariant justify that assignment, not a runtime conversion
    /// emitted by this helper.
    ///
    /// `None` propagates a callback's absence of an operand without rolling back construction;
    /// its cause may be a diagnosed failure or a control transfer that has no normal value.
    ///
    /// # Panics
    /// With overflow checks enabled, an empty member list panics when computing the last index;
    /// emptiness is a caller invariant, not a diagnosed unsupported case.
    fn lower_union_dispatch(
        &mut self,
        receiver_place: &MirPlace,
        members: &[DispatchMember],
        result_ty: MirType,
        span: Span,
        mut arm: impl FnMut(&mut Self, MirPlace, DispatchMember) -> Option<MirOperand>,
    ) -> Option<MirOperand> {
        // A place, rather than a block-local value ID, carries each arm's result through the join.
        let destination = (!self.is_vacuum(result_ty)).then(|| MirPlace::temp(self.push_temp(result_ty, span)));
        let join_id = self.fresh_block(span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let last = members.len() - 1;
        let mut reaches_join = false;
        for (index, member) in members.iter().copied().enumerate() {
            // Exhaustive analyzed membership makes the final alternative the default. Testing it
            // again would require a mismatch path for a value the caller promises cannot occur.
            let else_id = if index < last {
                let condition = self.runtime_call_value(
                    MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: true, ty: MirType::semantic(member.ty) }),
                    vec![MirOperand::Place(receiver_place.clone())],
                    bool_ty,
                    span,
                );
                let then_id = self.fresh_block(span);
                let else_id = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                    span,
                );
                self.switch_to(then_id);
                Some(else_id)
            } else {
                None
            };
            let member_ty = MirType::semantic(member.ty);
            let narrowed = MirPlace::temp(self.push_temp(member_ty, span));
            self.assign(narrowed.clone(), MirOperand::Place(receiver_place.clone()), member_ty, span);
            let value = arm(self, narrowed, member)?;
            if let Some(destination) = destination.clone() {
                self.assign(destination, value, result_ty, span);
            }
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
            if let Some(else_id) = else_id {
                self.switch_to(else_id);
            }
        }
        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
        Some(destination.map_or(MirOperand::Constant(MirConstant::Unit), MirOperand::Place))
    }

    /// Evaluate a receiver once and give the dispatch chain an addressable operand.
    ///
    /// Existing places/temporaries are retained; other operands are materialized at `receiver_ty`.
    /// This is addressability, not a snapshot: later argument effects may still change retained
    /// storage. The caller supplies its analyzed type. `None` means child lowering failed; its MIR
    /// and errors remain on the builder. This is for reads/calls, not assignment-target resolution.
    fn union_receiver_place(&mut self, receiver: &HirExpression, receiver_ty: TypeId) -> Option<MirPlace> {
        let value = self.lower_expr_value(receiver)?;
        Some(self.materialize_operand_place(value, MirType::semantic(receiver_ty), receiver.span))
    }

    /// Dispatch a method call through a nominal union or collected interface implementor set.
    ///
    /// All method targets must exist before the receiver and arguments are evaluated. The receiver
    /// is lowered once, then call arguments once in their normal order; each arm reuses those
    /// operands with its narrowed receiver prepended. The member owner, rather than a union-wide
    /// method name, selects the definition. No explicit generic arguments are passed by this path;
    /// any specialization must be recoverable by ordinary definition-call lowering.
    /// Argument names/defaults/spreads must already be resolved to the positional layout expected
    /// by `lower_hir_call_args`. `conversion` is an optional analyzed error conversion passed to
    /// each definition call for propagation to a declared error channel; `None` leaves conversion
    /// selection to ordinary call lowering.
    ///
    /// # Errors
    /// Outer `None` means this route could not select members/targets (including absent receiver
    /// type), so the caller may try other routes. `Some(Err(_))` means the route was selected but
    /// receiver, argument, result-type, or arm lowering produced no usable result; do not retry
    /// another route. `Some(Ok(value))` is the shared result, or unit for vacuum. Child errors and partial MIR
    /// are retained; lookup failures before selection do not themselves add a diagnostic. Methods
    /// use ordinary definition-call error routing inside each arm, so a failable method can add
    /// normal/error CFG edges before its successful result rejoins the dispatch chain.
    pub(super) fn lower_union_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let receiver_ty = receiver.ty?;
        let members = self
            .nominal_union_dispatch_members(receiver_ty)
            .or_else(|| self.interface_dispatch_members(receiver_ty))?;
        let mut targets = Vec::with_capacity(members.len());
        for member in &members {
            targets.push(
                self.context
                    .frozen
                    .dispatch
                    .method_targets
                    .get(&(member.def_id, method))
                    .copied()?,
            );
        }
        let receiver_place = self.union_receiver_place(receiver, receiver_ty);
        let Some(receiver_place) = receiver_place else {
            return Some(Err(LoweringFailure));
        };
        let Some(lowered_args) = self.lower_hir_call_args(args) else {
            return Some(Err(LoweringFailure));
        };
        let Some(result_ty) = self.expr_ty(expr) else {
            return Some(Err(LoweringFailure));
        };
        // Target order must track member order because the callback consumes one target per arm.
        let mut next_target = targets.into_iter();
        Some(
            self.lower_union_dispatch(&receiver_place, &members, result_ty, expr.span, |builder, narrowed, _| {
                let target = next_target.next()?;
                let mut call_args = Vec::with_capacity(lowered_args.len() + 1);
                call_args.push(MirOperand::Place(narrowed));
                call_args.extend(lowered_args.iter().cloned());
                builder.lower_definition_call(target.def_id, Vec::new(), call_args, conversion, 1, expr)
            })
            .ok_or(LoweringFailure),
        )
    }

    /// Read a common field by narrowing a nominal union receiver in each dispatch arm.
    ///
    /// The caller supplies the analyzed field expression/result type; common field existence and
    /// type agreement are not checked here. The receiver is evaluated once and the selected field
    /// is copied to the chain's result temporary.
    ///
    /// # Errors
    /// Outer `None` requests another route for an absent receiver type or unrecognized union.
    /// `Some(Err(_))` is failure or child divergence after selection; `Some(Ok(value))` reads the
    /// joined result. Child diagnostics and partial construction remain. This route reads
    /// the field into joined storage; it does not expose a writable field place that outlives the
    /// narrowing arm.
    pub(super) fn lower_union_field_read(
        &mut self,
        object: &HirExpression,
        name: Symbol,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let object_ty = object.ty?;
        let members = self.nominal_union_dispatch_members(object_ty)?;
        let Some(receiver_place) = self.union_receiver_place(object, object_ty) else {
            return Some(Err(LoweringFailure));
        };
        let Some(result_ty) = self.expr_ty(expr) else {
            return Some(Err(LoweringFailure));
        };
        Some(
            self.lower_union_dispatch(&receiver_place, &members, result_ty, expr.span, |_, mut narrowed, _| {
                narrowed.projections.push(MirProjection::Field(name));
                Some(MirOperand::Place(narrowed))
            })
            .ok_or(LoweringFailure),
        )
    }

    /// Write a common field through a nominal union and copy the modified member back.
    ///
    /// The analyzed LHS must be a field projection with member-compatible type and writable object.
    /// Assignment-place resolution precedes one RHS evaluation; all arms reuse that operand. The
    /// place helper rejects decoded tensor-record targets needing deferred writebacks, since this
    /// path cannot flush them. The explicit union writeback preserves value-copy representations.
    ///
    /// # Errors
    /// Outer `None` means non-field input, absent receiver type, or an unrecognized nominal union.
    /// `Some(Err(_))` means selected-route failure or child divergence, with partial MIR/errors
    /// retained. `Some(Ok(Unit))` is an effect-only result rather than the stored field value.
    pub(super) fn lower_union_field_assign(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        span: Span,
    ) -> LoweringProbe<MirOperand> {
        let HirExpressionKind::Field(object, name) = &lhs.kind else {
            return None;
        };
        let object_ty = object.ty?;
        let members = self.nominal_union_dispatch_members(object_ty)?;
        let Some((receiver_place, _)) = self.lower_assignment_place_with_fallback(object, MirType::semantic(object_ty))
        else {
            return Some(Err(LoweringFailure));
        };
        let Some(field_ty) = self.expr_ty(lhs) else {
            return Some(Err(LoweringFailure));
        };
        let Some(value) = self.lower_expr_value(rhs) else {
            return Some(Err(LoweringFailure));
        };
        let union_ty = MirType::semantic(object_ty);
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        // Field stores are effects, not value-producing calls; a vacuum dispatch avoids allocating
        // a result slot that no arm needs while retaining the shared continuation.
        let name = *name;
        let writeback = receiver_place.clone();
        Some(
            self.lower_union_dispatch(&receiver_place, &members, vacuum, span, |builder, narrowed, _| {
                let mut field = narrowed.clone();
                field.projections.push(MirProjection::Field(name));
                builder.assign(field, value.clone(), field_ty, span);
                // Narrowing may copy the member; storing just its field need not mutate the union.
                // Preserve the whole narrowed value, including every field the RHS did not target.
                builder.assign(writeback.clone(), MirOperand::Place(narrowed), union_ty, span);
                Some(MirOperand::Constant(MirConstant::Unit))
            })
            .ok_or(LoweringFailure),
        )
    }
}
