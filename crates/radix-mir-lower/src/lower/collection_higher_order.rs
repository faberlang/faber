//! Explicit MIR loops for higher-order collection operations and keyed sorting.
//!
//! `runtime.rs` dispatches recognized method intrinsics here; `expr.rs` supplies
//! sort expressions. Owns predicate/search loops, filter/map, seeded reduce and
//! prefix scan, extension, and key/replacement mapping for sort and regex calls.
//! `callable.rs` owns callback functions and capture environments; the runtime
//! intrinsic implementations own append, conversion, regex, and sort execution.
//!
//! Inputs are analyzed HIR whose definition, type, and symbol IDs match the builder's
//! arenas and context. Enter on an open control-flow frontier. Collection callbacks
//! may be closure expressions or callable values, must have the required arity, and
//! must have no declared alternate exit; `callable.rs` checks this shape, not
//! argument/result assignability. An explicit callback return annotation takes
//! precedence over a supplied fallback.
//! Ordinary loops accept array families; filter/map also snapshot sets into arrays.
//! Most carrier checks peel aliases only, not access markers; reduce, sort and byte-buffer
//! extension have their own peeling rules below. Required array/key carriers must
//! already be interned by analysis: these helpers do not extend the type arena.
//!
//! Lowering appends blocks, locals, temps, synthetic functions, and capture-environment
//! facts. Length is read once before each generated loop and held in a temp that is
//! usable across blocks. Array places themselves remain live, not element snapshots;
//! caching the length does not guard against callback mutation of the source. Result
//! and accumulator places likewise carry state across edges, avoiding block-local
//! MIR value IDs. Generated loops select their continuation before returning an
//! operand; in-place operations return `Unit`. Queue-draining accessors transfer
//! functions and companion metadata to `lower.rs` for assembly and validation.
//!
//! Missing types, unsupported shapes, and callback failures generally record
//! `MirError` and return `None`; a closed frontier can also return `None`.
//! Partial builder mutations are not rolled back. Even `Some(operand)` does not
//! certify successful emission: statement helpers can queue diagnostics while
//! returning storage operands, so callers must inspect the builder's errors before
//! publishing MIR. Nested callbacks also share the context's pending tensor-policy
//! queue. This module constructs execution, never runs callbacks, reads files, or
//! launches processes. Validation in `radix-mir` precedes execution by MIR consumers.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;

/// Find selector returns without treating nested collection callback returns as keys.
struct SortKeyType {
    ty: Option<TypeId>,
    nested_bodies: Vec<*const HirBlock>,
}

impl HirVisitor for SortKeyType {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        // Return value expressions can themselves contain selector returns;
        // the type checker visits those before recording the enclosing return.
        radix_hir::visit::walk_stmt(self, stmt);
        if let HirStatementKind::Return(Some(value)) = &stmt.kind {
            // Inferred-return checking starts with the first selector return;
            // later returns must not simply replace that type.
            if self.ty.is_none() {
                self.ty = value.ty;
            }
        }
    }

    fn visit_block(&mut self, block: &HirBlock) {
        if !self.nested_bodies.contains(&(block as *const HirBlock)) {
            radix_hir::visit::walk_block(self, block);
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(expr.kind, HirExpressionKind::Closure(..)) {
            return;
        }
        let body = match &expr.kind {
            HirExpressionKind::Reduction { body, .. } | HirExpressionKind::Sort { body, .. } => body.as_ref(),
            HirExpressionKind::Scan { body, .. } => Some(body),
            _ => None,
        };
        if let Some(body) = body {
            self.nested_bodies.push(body as *const HirBlock);
        }
        radix_hir::visit::walk_expr(self, expr);
        if body.is_some() {
            self.nested_bodies.pop();
        }
    }
}

impl FunctionBuilder<'_> {
    /// Build a filtered array or set using a one-parameter boolean closure.
    ///
    /// Callback construction/capture precedes receiver lowering. An empty source
    /// produces an empty result. Array iteration preserves order; set snapshot
    /// order is not a language-level ordering guarantee.
    ///
    /// # Errors
    ///
    /// Returns `None` for invalid callbacks, missing types/carriers, unsupported
    /// receiver/result shapes, or a closed frontier; diagnostics remain queued.
    pub(super) fn lower_filtrata(
        &mut self,
        receiver: &HirExpression,
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let predicate = self.lower_closure_function(closure, bivalens)?;
        self.lower_collection_transform(receiver, predicate, TransformKind::Filter, expr)
    }

    /// `omnia` — left-to-right universal predicate fold over a `lista`.
    ///
    /// The initial accumulator is true, so an empty source satisfies the
    /// vacuous-truth law. A false predicate result settles the fold early.
    /// Requires a typed array-family receiver and a one-parameter boolean
    /// closure; captures are constructed before the receiver is lowered.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing type facts, unsupported receiver/callback
    /// shapes, child failure, or a closed frontier; diagnostics are retained.
    pub(super) fn lower_omnia(
        &mut self,
        receiver: &HirExpression,
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let predicate = self.lower_closure_function(closure, bivalens)?;
        self.lower_collection_predicate(receiver, predicate, TransformKind::All, expr)
    }

    /// `quilibet` — left-to-right existential predicate fold over a `lista`.
    ///
    /// The initial accumulator is false, so an empty source fails the fold.
    /// A true predicate result settles the fold early. Requires a typed
    /// array-family receiver and one-parameter boolean closure; callback
    /// construction precedes receiver lowering.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing type facts, unsupported receiver/callback
    /// shapes, child failure, or a closed frontier; diagnostics are retained.
    pub(super) fn lower_quilibet(
        &mut self,
        receiver: &HirExpression,
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let predicate = self.lower_closure_function(closure, bivalens)?;
        self.lower_collection_predicate(receiver, predicate, TransformKind::Any, expr)
    }

    /// `reperta` (en `find`) — left-to-right search over a `lista`.
    ///
    /// The result starts `nihil`; the first element whose predicate holds
    /// settles the fold early. Non-optional items are wrapped in `Some`;
    /// optional items are stored directly to avoid nesting the option. Thus a
    /// matched nil item and no match use the same nil result representation.
    /// Requires a typed array-family receiver and one-parameter boolean closure;
    /// callback construction precedes receiver lowering.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing type facts, unsupported receiver/callback
    /// shapes, child failure, or a closed frontier; diagnostics are retained.
    pub(super) fn lower_reperta(
        &mut self,
        receiver: &HirExpression,
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let predicate = self.lower_closure_function(closure, bivalens)?;
        self.lower_collection_predicate(receiver, predicate, TransformKind::Find, expr)
    }

    /// `biseca` (en `bisect`) — lower- or upper-bound insertion index over a sorted list.
    ///
    /// The receiver is evaluated once, then the search value once. The loop keeps
    /// `low < high`, compares the midpoint element with the value through the
    /// ordering contract, and moves one bound. `via superior` moves the lower bound
    /// on equality; the default `via inferior` moves the upper bound, so equal
    /// elements keep their first position.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing types or carriers, an unsupported direction, a
    /// child failure, or a closed frontier; diagnostics remain queued.
    pub(super) fn lower_biseca(
        &mut self,
        receiver: &HirExpression,
        generic_args: &[TypeId],
        value: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver_ty = receiver.ty?;
        if !matches!(
            self.normalized_type(receiver_ty),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.errors
                .push(MirError::not_yet(receiver.span, "bisect before array MIR lowering"));
            return None;
        }
        let upper = self.resolve_list_bisect_upper(generic_args, expr.id, expr.span)?;
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let collection_ty = MirType::semantic(receiver_ty);
        let collection = self.lower_expr_value(receiver)?;
        let collection = self.materialize_operand_place(collection, collection_ty, receiver.span);
        let value_ty = self.expr_ty(value)?;
        let value_span = value.span;
        let value = self.lower_expr_value(value)?;
        let value_place = self.materialize_operand_place(value, value_ty, value_span);

        let low = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: low, name: None, ty: numerus, mutable: true, span: expr.span });
        self.assign(
            MirPlace::local(low),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            expr.span,
        );
        let high = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: high, name: None, ty: numerus, mutable: true, span: expr.span });
        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collection.clone())],
            numerus,
            expr.span,
        );
        self.assign(MirPlace::local(high), length, numerus, expr.span);
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(expr.span);
        let body_id = self.fresh_block(expr.span);
        let after_id = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(cond_id);
        let continues = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(low)),
            MirOperand::Place(MirPlace::local(high)),
            bivalens,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: continues, then_block: body_id, else_block: after_id },
            expr.span,
        );

        self.switch_to(body_id);
        let sum = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(low)),
            MirOperand::Place(MirPlace::local(high)),
            numerus,
            expr.span,
        );
        let mid = self.binary_temp(
            MirBinOp::Div,
            sum,
            MirOperand::Constant(MirConstant::Int(2)),
            numerus,
            expr.span,
        );
        let mut item_place = collection;
        item_place
            .projections
            .push(MirProjection::Index(mid.clone()));
        let ordering = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Compare),
            vec![MirOperand::Place(item_place), MirOperand::Place(value_place)],
            numerus,
            expr.span,
        );
        let move_low = self.binary_temp(
            if upper { MirBinOp::LtEq } else { MirBinOp::Lt },
            ordering,
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            expr.span,
        );
        let low_id = self.fresh_block(expr.span);
        let high_id = self.fresh_block(expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: move_low, then_block: low_id, else_block: high_id },
            expr.span,
        );

        self.switch_to(low_id);
        let next_low = self.binary_temp(
            MirBinOp::Add,
            mid.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            expr.span,
        );
        self.assign(MirPlace::local(low), next_low, numerus, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(high_id);
        self.assign(MirPlace::local(high), mid, numerus, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(after_id);
        Some(MirOperand::Place(MirPlace::local(low)))
    }

    /// `positio` (en `position`) — left-to-right index search over a `lista`.
    ///
    /// The result starts `nihil`; the first element whose predicate holds settles
    /// the loop with `Some(index)`. Requires a typed array-family receiver and a
    /// one-parameter boolean closure; callback construction precedes receiver
    /// lowering.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing type facts, unsupported receiver/callback
    /// shapes, child failure, or a closed frontier; diagnostics are retained.
    pub(super) fn lower_positio(
        &mut self,
        receiver: &HirExpression,
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let predicate = self.lower_closure_function(closure, bivalens)?;
        self.lower_collection_predicate(receiver, predicate, TransformKind::Position, expr)
    }

    /// Build an array or set from one callback result per source element.
    ///
    /// Receiver and whole-call `expr` must carry types from this builder's arena.
    /// Array, bounded/ranged array, and set receivers are recognized, but only a
    /// plain array or set result can be constructed. Bounded/ranged result types
    /// pass element lookup and are rejected later by the transform emitter.
    /// The result element type supplies the one-parameter closure's fallback
    /// return type; an explicit annotation is not coerced or checked here.
    /// Array order is retained; set results use set insertion semantics. An empty
    /// source yields an empty result without invoking the callback at runtime,
    /// though callback construction/capture still precedes receiver evaluation.
    /// Success returns result storage, with generated functions and capture
    /// descriptors retained in the builder for separate transfer and validation.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing receiver/result types, unsupported collection
    /// shapes, unavailable set snapshot carriers, invalid callback syntax/signature,
    /// child failure, or a closed frontier. Errors remain in the builder.
    pub fn lower_mappata(
        &mut self,
        receiver: &HirExpression,
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(MirError::missing_type(receiver.span, "mappata receiver"));
            return None;
        };
        if self.collection_element_ty(receiver_ty).is_none() {
            self.errors.push(MirError::not_yet(
                receiver.span,
                "mappata receiver is not a supported collection type",
            ));
            return None;
        }
        let Some(result_ty) = expr.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "mappata result"));
            return None;
        };
        let Some(result_element_ty) = self.collection_element_ty(result_ty) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "mappata result is not a supported collection type",
            ));
            return None;
        };
        let mapper = self.lower_closure_function(closure, result_element_ty)?;
        self.lower_collection_transform(receiver, mapper, TransformKind::Map, expr)
    }

    /// Fold an array-family receiver left to right from an explicit seed.
    ///
    /// The two-parameter reducer receives accumulator then element and returns the
    /// next accumulator. The expression's type supplies its fallback return type.
    /// After callback construction, evaluate receiver before `initial`. A fresh
    /// accumulator slot prevents rewriting the seed's local/field storage. Empty
    /// input returns the seed value without a callback invocation.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing types, non-array receivers, invalid reducer
    /// syntax/signature, child failure, or a closed frontier; diagnostics remain.
    pub(super) fn lower_reducta(
        &mut self,
        receiver: &HirExpression,
        reducer: &HirExpression,
        initial: &radix_hir::HirCallArg,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(MirError::missing_type(receiver.span, "collection reduce receiver"));
            return None;
        };
        if !matches!(
            self.normalized_type(self.method_receiver_payload_id(receiver_ty)),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.errors
                .push(MirError::not_yet(receiver.span, "collection reduce before array MIR lowering"));
            return None;
        }
        let result_ty = self.expr_ty(expr)?;
        let reducer = self.lower_reducer_function(reducer, result_ty)?;
        self.lower_collection_reduce(
            receiver,
            self.method_receiver_payload_id(receiver_ty),
            reducer,
            initial,
            result_ty,
            expr,
        )
    }

    /// `cumulata` — serial prefix scan over an array receiver.
    ///
    /// Uses a two-parameter reducer and a private seeded accumulator as in
    /// `reducta`, but appends the updated accumulator after every step. The
    /// seed itself is not appended, so empty input yields an empty result.
    /// The result collection's element type supplies the reducer's fallback
    /// return type. Receiver evaluation precedes seed evaluation, after
    /// callback construction.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing receiver/result/element types, non-array
    /// receivers, invalid callbacks, child failure, or a closed frontier.
    pub(super) fn lower_cumulata(
        &mut self,
        receiver: &HirExpression,
        reducer: &HirExpression,
        initial: &radix_hir::HirCallArg,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(MirError::missing_type(receiver.span, "collection cumulata receiver"));
            return None;
        };
        if !matches!(
            self.normalized_type(receiver_ty),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.errors.push(MirError::not_yet(
                receiver.span,
                "collection cumulata before array MIR lowering",
            ));
            return None;
        }
        let result_ty = self.expr_ty(expr)?;
        let Some(accumulator_ty) = self.collection_element_ty(result_ty.semantic_id()) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "collection cumulata result before array MIR lowering",
            ));
            return None;
        };
        let reducer = self.lower_reducer_function(reducer, accumulator_ty)?;
        self.lower_collection_cumulata(receiver, receiver_ty, reducer, initial, result_ty, accumulator_ty, expr)
    }

    /// `extende` (en `extend`) — append every element of `source` to
    /// `receiver`, in order, in place.
    ///
    /// The source length is read once before the loop, so `xs.extend(xs)`
    /// appends the original elements exactly once. Each step uses `Append`.
    /// Evaluates receiver before source and returns constant `Unit` after the
    /// loop. Array and byte-buffer families pass the initial type check;
    /// bounded byte sources are converted to the receiver's plain array type
    /// before indexing. Element compatibility is an upstream analysis duty.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing types, unsupported operand families, bounded
    /// bytes with a non-array target, child failure, or a closed frontier.
    pub(super) fn lower_extende(
        &mut self,
        receiver: &HirExpression,
        source: &radix_hir::HirCallArg,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (Some(receiver_ty), Some(source_ty)) = (receiver.ty, source.expr.ty) else {
            self.errors
                .push(MirError::missing_type(expr.span, "collection extend operands"));
            return None;
        };
        let is_array = |lowerer: &Self, ty| {
            matches!(
                lowerer.normalized_type(lowerer.types.peel_access_marker(ty).1),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::BoundedBytes { .. }
                    | Type::Primitive(Primitive::Bytes)
            )
        };
        if !is_array(self, receiver_ty) || !is_array(self, source_ty) {
            self.errors
                .push(MirError::not_yet(expr.span, "collection extend before array MIR lowering"));
            return None;
        }
        let result_ty = self.expr_ty(expr)?;
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        let target = self.lower_expr_value(receiver)?;
        let mut source_value = self.lower_marked_call_arg(source)?;
        let mut source_ty = self.types.peel_access_marker(source_ty).1;
        if matches!(self.normalized_type(source_ty), Type::BoundedBytes { .. }) {
            // A bounded byte buffer carries no per-element MIR place, so it
            // widens to the receiver's `list<b8>` first, the copy `↦ list<b8>`
            // performs. The checker admits this source only beside a `b8`
            // receiver, so the receiver's own type is that target.
            let list_ty = self.types.peel_access_marker(receiver_ty).1;
            if !matches!(self.normalized_type(list_ty), Type::Array(_)) {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "collection extend of a bounded byte buffer into a non-list receiver",
                ));
                return None;
            }
            let list_mir_ty = MirType::semantic(list_ty);
            source_value = self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: MirType::semantic(source_ty),
                    target_ty: list_mir_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![source_value],
                list_mir_ty,
                source.expr.span,
            );
            source_ty = list_ty;
        }
        let source_place = self.materialize_operand_place(source_value, MirType::semantic(source_ty), source.expr.span);

        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: numerus, mutable: true, span: expr.span });
        self.assign(
            MirPlace::local(index),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            expr.span,
        );
        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(source_place.clone())],
            numerus,
            expr.span,
        );
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(expr.span);
        let body_id = self.fresh_block(expr.span);
        let after_id = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(cond_id);
        let continues = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            length,
            bivalens,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: continues, then_block: body_id, else_block: after_id },
            expr.span,
        );

        self.switch_to(body_id);
        let mut item_place = source_place;
        item_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(index))));
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![target, MirOperand::Place(item_place)],
            result_ty,
            expr.span,
        );
        if !self.current_is_open() {
            return None;
        }
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            expr.span,
        );
        self.assign(MirPlace::local(index), next, numerus, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(after_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Generate the short-circuit loop shared by all/any/find/position.
    ///
    /// Only `All`, `Any`, `Find`, or `Position` is valid. A mutable local holds the initial or
    /// decisive result across CFG edges, and the decisive block jumps straight to
    /// the continuation. The receiver is materialized once and its length cached;
    /// looping does not re-evaluate source syntax. `Filter`/`Map` misuse returns
    /// `None` without a diagnostic after partial construction. Other failures can
    /// also leave partial blocks and diagnostics; there is no rollback.
    fn lower_collection_predicate(
        &mut self,
        receiver: &HirExpression,
        callback: MirCallee,
        kind: TransformKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(MirError::missing_type(receiver.span, "collection predicate receiver"));
            return None;
        };
        if !matches!(
            self.normalized_type(receiver_ty),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.errors.push(MirError::not_yet(
                receiver.span,
                "collection predicate before array MIR lowering",
            ));
            return None;
        }
        let item_is_optional = match self.normalized_type(receiver_ty) {
            Type::Array(element) | Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                matches!(self.normalized_type(*element), Type::Option(_))
            }
            _ => false,
        };
        let result_ty = self.expr_ty(expr)?;
        let collection_ty = MirType::semantic(receiver_ty);
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        let collection = self.lower_expr_value(receiver)?;
        let collection = self.materialize_operand_place(collection, collection_ty, receiver.span);

        let result = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: result,
            name: None,
            ty: result_ty,
            mutable: true,
            span: expr.span,
        });
        let initial = if matches!(kind, TransformKind::Find | TransformKind::Position) {
            self.assign_temp(MirValueKind::Option(MirOptionOp::None), result_ty, expr.span)
        } else {
            MirOperand::Constant(MirConstant::Bool(matches!(kind, TransformKind::All)))
        };
        self.assign(MirPlace::local(result), initial, result_ty, expr.span);

        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: numerus, mutable: true, span: expr.span });
        self.assign(
            MirPlace::local(index),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            expr.span,
        );

        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collection.clone())],
            numerus,
            expr.span,
        );
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(expr.span);
        let body_id = self.fresh_block(expr.span);
        let decisive_id = self.fresh_block(expr.span);
        let increment_id = self.fresh_block(expr.span);
        let after_id = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(cond_id);
        let continues = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            length,
            bivalens,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: continues, then_block: body_id, else_block: after_id },
            expr.span,
        );

        self.switch_to(body_id);
        let mut item_place = collection;
        item_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(index))));
        let item = MirOperand::Place(item_place);
        let predicate = self.call_callback_callee(callback, vec![item.clone()], bivalens, expr.span)?;
        if !self.current_is_open() {
            return None;
        }

        let (then_block, else_block) = match kind {
            TransformKind::All => (increment_id, decisive_id),
            TransformKind::Any | TransformKind::Find | TransformKind::Position => (decisive_id, increment_id),
            TransformKind::Filter | TransformKind::Map => {
                return None;
            }
        };
        self.terminate_current(
            MirTerminatorKind::Branch { condition: predicate, then_block, else_block },
            expr.span,
        );

        self.switch_to(decisive_id);
        // Optional elements already have the result's flattened option carrier;
        // wrapping them again would invent an unsupported nested option value.
        let decisive_value = if matches!(kind, TransformKind::Find) {
            if item_is_optional {
                item
            } else {
                self.assign_temp(MirValueKind::Option(MirOptionOp::Some(item)), result_ty, expr.span)
            }
        } else if matches!(kind, TransformKind::Position) {
            let index_value = MirOperand::Place(MirPlace::local(index));
            self.assign_temp(MirValueKind::Option(MirOptionOp::Some(index_value)), result_ty, expr.span)
        } else {
            MirOperand::Constant(MirConstant::Bool(matches!(kind, TransformKind::Any)))
        };
        self.assign(MirPlace::local(result), decisive_value, result_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(after_id), expr.span);

        self.switch_to(increment_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            expr.span,
        );
        self.assign(MirPlace::local(index), next, numerus, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(after_id);
        Some(MirOperand::Place(MirPlace::local(result)))
    }

    /// Materialize a filter/map source, snapshotting sets for indexed iteration.
    ///
    /// Array families use their existing place. Sets require a pre-interned array
    /// of their element type and a conversion; the output kind still comes from
    /// `expr`'s result type. Invalid carriers/shapes are diagnosed and return `None`.
    fn lower_collection_transform(
        &mut self,
        receiver: &HirExpression,
        callback: MirCallee,
        kind: TransformKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(MirError::missing_type(receiver.span, "collection transform receiver"));
            return None;
        };
        let set_element = match self.normalized_type(receiver_ty) {
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => None,
            Type::Set(item) => Some(*item),
            _ => {
                self.errors.push(MirError::not_yet(
                    receiver.span,
                    "collection transform before array MIR lowering",
                ));
                return None;
            }
        };
        let collection_ty = MirType::semantic(receiver_ty);
        let result_ty = self.expr_ty(expr)?;
        let collection = self.lower_expr_value(receiver)?;
        let collection = self.materialize_operand_place(collection, collection_ty, receiver.span);
        // Sets have no indexed projection, so snapshot into `lista<T>` through
        // the ordinary set-to-array conversion. Callback visitation follows the
        // snapshot's order; no ordering guarantee is added for the source set.
        let collection = match set_element {
            Some(element) => {
                let Some(array) = self.types.find_array(element) else {
                    self.errors
                        .push(MirError::missing_type(receiver.span, "copia transform snapshot list"));
                    return None;
                };
                let array_ty = MirType::semantic(array);
                let snapshot = self.runtime_call_value(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: collection_ty,
                        target_ty: array_ty,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![MirOperand::Place(collection)],
                    array_ty,
                    receiver.span,
                );
                if !self.current_is_open() {
                    return None;
                }
                self.materialize_operand_place(snapshot, array_ty, receiver.span)
            }
            None => collection,
        };
        self.lower_transform_over(&collection, callback, kind, result_ty, expr.span)
    }

    /// Loop over an indexed array place to build an array or set result.
    ///
    /// `collection` must be a typed place in this function whose elements match
    /// the callback parameter. This helper reuses the supplied array storage;
    /// any source snapshot must already have been made by its caller. Length is
    /// cached once, with no size or element-stability check around callback calls.
    /// `kind` must be filter or map and `callback` must be non-failable with
    /// the corresponding return type. Filter calls a boolean predicate and
    /// appends the source item only on success; map appends every callback
    /// result at the result element type. Result storage is separate from the
    /// source; set results rely on `Append` for uniqueness. Other kinds or
    /// result shapes are diagnosed. All empty sources return an empty result.
    /// `None` retains any blocks and diagnostics already constructed.
    fn lower_transform_over(
        &mut self,
        collection: &MirPlace,
        callback: MirCallee,
        kind: TransformKind,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let (result_element_ty, result_aggregate) = match self.normalized_type(result_ty.semantic_id()) {
            Type::Array(item) => (MirType::semantic(*item), MirAggregateKind::Array),
            Type::Set(item) => (MirType::semantic(*item), MirAggregateKind::Set),
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "collection transform result before array MIR lowering"));
                return None;
            }
        };
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));

        let result = self.construct_temp(result_aggregate, MirAggregateFields::Ordered(Vec::new()), result_ty, span);
        let result = self.materialize_operand_place(result, result_ty, span);

        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: numerus, mutable: true, span });
        self.assign(MirPlace::local(index), MirOperand::Constant(MirConstant::Int(0)), numerus, span);

        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collection.clone())],
            numerus,
            span,
        );
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(span);
        let body_id = self.fresh_block(span);
        let append_id = self.fresh_block(span);
        let increment_id = self.fresh_block(span);
        let after_id = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        self.switch_to(cond_id);
        let continues =
            self.binary_temp(MirBinOp::Lt, MirOperand::Place(MirPlace::local(index)), length, bivalens, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: continues, then_block: body_id, else_block: after_id },
            span,
        );

        self.switch_to(body_id);
        let mut item_place = collection.clone();
        item_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(index))));
        let item = MirOperand::Place(item_place);
        let callback_return = match kind {
            TransformKind::Filter => bivalens,
            TransformKind::Map => result_element_ty,
            TransformKind::All | TransformKind::Any | TransformKind::Find | TransformKind::Position => {
                self.errors
                    .push(MirError::unsupported(span, "predicate fold lowered as a collection transform"));
                return None;
            }
        };
        // The call result is a temp, so the append block may read it across the
        // branch. `item` remains an indexed place, not a pre-callback value copy.
        let mapped = self.call_callback_callee(callback, vec![item.clone()], callback_return, span)?;
        if !self.current_is_open() {
            return None;
        }

        match kind {
            TransformKind::Filter => {
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: mapped, then_block: append_id, else_block: increment_id },
                    span,
                );
                self.switch_to(append_id);
                self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Append),
                    vec![MirOperand::Place(result.clone()), item],
                    vacuum,
                    span,
                );
            }
            TransformKind::Map => {
                self.terminate_current(MirTerminatorKind::Goto(append_id), span);
                self.switch_to(append_id);
                self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Append),
                    vec![MirOperand::Place(result.clone()), mapped],
                    vacuum,
                    span,
                );
            }
            TransformKind::All | TransformKind::Any | TransformKind::Find | TransformKind::Position => {
                self.errors
                    .push(MirError::unsupported(span, "predicate fold lowered as a collection transform"));
                return None;
            }
        }
        if !self.current_is_open() {
            return None;
        }
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), span);

        self.switch_to(increment_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            span,
        );
        self.assign(MirPlace::local(index), next, numerus, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        self.switch_to(after_id);
        Some(MirOperand::Place(result))
    }

    /// Map a replacement closure over regex matches, then assemble the text.
    ///
    /// Evaluates regex, text, then callback captures. `RegexFindAll` determines
    /// the match sequence; the ordinary map loop calls the one-parameter
    /// callback once per match and collects its text results. `RegexReplaceEach`
    /// assembles these replacements without re-scanning the generated text.
    /// No matches yield an empty replacement list, with no callback invocation.
    ///
    /// # Errors
    ///
    /// Returns `None` for absent pre-interned match/text array carriers, missing
    /// result type, invalid callbacks, child failure, or a closed frontier.
    pub(super) fn lower_regex_replace_closure(
        &mut self,
        receiver: &HirExpression,
        text: &HirExpression,
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let found = self.types.primitive(Primitive::Match);
        let textus = self.types.primitive(Primitive::String);
        // WHY: typecheck interns both carriers when it admits the closure form,
        // so they exist in the read-only type table here.
        let (Some(matches_ty), Some(texts_ty)) = (self.types.find_array(found), self.types.find_array(textus)) else {
            self.errors
                .push(MirError::missing_type(expr.span, "regex replace closure carriers"));
            return None;
        };
        let matches_ty = MirType::semantic(matches_ty);
        let texts_ty = MirType::semantic(texts_ty);
        let result_ty = self.expr_ty(expr)?;
        let regex = self.lower_expr_value(receiver)?;
        let text = self.lower_expr_value(text)?;
        let callback = self.lower_closure_function(closure, MirType::semantic(textus))?;
        // Find all matches before invoking user code so replacements align with
        // the match list rather than discovering matches in replacement text.
        let found_all = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::RegexFindAll),
            vec![regex.clone(), text.clone()],
            matches_ty,
            expr.span,
        );
        let found_all = self.materialize_operand_place(found_all, matches_ty, expr.span);
        let replacements = self.lower_transform_over(&found_all, callback, TransformKind::Map, texts_ty, expr.span)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::RegexReplaceEach),
            vec![regex, text, replacements],
            result_ty,
            expr.span,
        ))
    }

    /// Lower in-place keyed `ordina` by mapping keys, sorting, and storing back.
    ///
    /// The receiver must expose an array-family payload after access-marker
    /// peeling. Callback typing supplies the key and a pre-interned key array;
    /// callback construction precedes receiver-place lowering. `SortByKeys`
    /// returns the stable reordered array, which is assigned to the receiver
    /// place. The expression returns `Unit`, not the sorted array. Non-mutating
    /// sorting belongs to `lower_sort_expr`.
    ///
    /// # Errors
    ///
    /// Missing receiver typing returns `None` without a diagnostic here. Other
    /// missing carriers, unsupported receivers, invalid callbacks, failed place
    /// lowering, or a closed frontier also return `None`, retaining diagnostics.
    pub(super) fn lower_sort_by_key(
        &mut self,
        receiver: &HirExpression,
        generic_args: &[TypeId],
        closure: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let descending = self.resolve_list_sort_descending(generic_args, expr.id, expr.span)?;
        // WHY: a local bound by `← copy` (or `own`/`ref`/`mut`) carries its
        // access marker on the type; the carrier is the payload under it.
        let receiver_ty = self.method_receiver_payload_id(receiver.ty?);
        if !matches!(
            self.normalized_type(receiver_ty),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.errors.push(MirError::not_yet(
                receiver.span,
                "ordina key receiver before array MIR lowering",
            ));
            return None;
        }
        let key_ty = if let Some(Type::Func(sig)) = closure.ty.map(|ty| self.normalized_type(ty)) {
            sig.ret
        } else {
            self.errors
                .push(MirError::missing_type(closure.span, "ordina key selector"));
            return None;
        };
        // WHY: typecheck interns `lista<key>` when it admits the selector, so
        // the key carrier exists in the read-only type table here.
        let Some(key_lista_ty) = self.types.find_array(key_ty) else {
            self.errors
                .push(MirError::missing_type(closure.span, "ordina key lista"));
            return None;
        };
        let key_lista_ty = MirType::semantic(key_lista_ty);
        let key_fn = self.lower_closure_function(closure, MirType::semantic(key_ty))?;
        let collection_ty = MirType::semantic(receiver_ty);
        let (place, ty) = self.lower_assignment_place_with_fallback(receiver, collection_ty)?;
        let sorted = if descending {
            let reversed = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Reverse),
                vec![MirOperand::Place(place.clone())],
                ty,
                expr.span,
            );
            let terms = self.materialize_operand_place(reversed, ty, expr.span);
            let keys = self.lower_transform_over(&terms, key_fn, TransformKind::Map, key_lista_ty, expr.span)?;
            let asc = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::SortByKeys),
                vec![MirOperand::Place(terms), keys],
                ty,
                expr.span,
            );
            self.runtime_call_value(MirIntrinsic::Collection(MirCollectionOp::Reverse), vec![asc], ty, expr.span)
        } else {
            let keys = self.lower_transform_over(&place, key_fn, TransformKind::Map, key_lista_ty, expr.span)?;
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::SortByKeys),
                vec![MirOperand::Place(place.clone()), keys],
                ty,
                expr.span,
            )
        };
        self.assign(place, sorted, ty, expr.span);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Lower a non-mutating sort expression, optionally with a key-selector body.
    ///
    /// Arrays supply terms directly, sets convert to the result list type, and
    /// maps/ledgers snapshot values or keys according to `source_mode`. The
    /// mode has no effect for non-map sources. Reference wrappers are peeled
    /// for source classification. Runtime sort/reverse operations produce the
    /// resulting list; no assignment back to the source is emitted here.
    ///
    /// A selector is synthesized only when both `binding` and `body` are
    /// present; any other pair uses ordinary sorting. The selector's key type
    /// comes from visiting return statements, not a new typecheck. A descending
    /// sort reverses terms before key evaluation and reverses the sorted result
    /// afterward, preserving equal-key source order through stable ascending
    /// sort. Consequently its selector visits terms in reverse source order.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing type/key facts or pre-interned carriers,
    /// unsupported source/result shapes, callback failure, or a closed frontier.
    /// Partial CFG and metadata are retained for the caller's error handling.
    pub(super) fn lower_sort_expr(
        &mut self,
        direction: radix_hir::HirSortDirection,
        source_mode: radix_hir::HirSortSource,
        source: &HirExpression,
        binding: Option<&(DefId, Symbol)>,
        body: Option<&HirBlock>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if matches!(direction, radix_hir::HirSortDirection::Param(_)) {
            self.errors
                .push(MirError::not_yet(expr.span, "parameterized sort direction"));
            return None;
        }
        let Some(source_ty) = source.ty else {
            self.errors
                .push(MirError::missing_type(source.span, "sort expression source"));
            return None;
        };
        let list_ty = self.expr_ty(expr)?;
        let span = expr.span;
        let mut payload = source_ty;
        while let Type::Ref(_, inner) = self.normalized_type(payload) {
            payload = *inner;
        }
        let (is_set, is_map) = match self.normalized_type(payload) {
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => (false, false),
            Type::Set(_) => (true, false),
            Type::Map(_, _) | Type::Ledger(_, _) => (false, true),
            _ => {
                self.errors.push(MirError::not_yet(
                    source.span,
                    "sort expression source before collection MIR lowering",
                ));
                return None;
            }
        };
        let source_value = self.lower_expr_value(source)?;
        let source_mir_ty = MirType::semantic(payload);
        let terms = if is_set {
            let converted = self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: source_mir_ty,
                    target_ty: list_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![source_value],
                list_ty,
                span,
            );
            self.materialize_operand_place(converted, list_ty, span)
        } else if is_map {
            let map = self.materialize_operand_place(source_value, source_mir_ty, span);
            let op = match source_mode {
                radix_hir::HirSortSource::Values => MirCollectionOp::Values,
                radix_hir::HirSortSource::Keys => MirCollectionOp::Keys,
            };
            let snapshot =
                self.runtime_call_value(MirIntrinsic::Collection(op), vec![MirOperand::Place(map)], list_ty, span);
            self.materialize_operand_place(snapshot, list_ty, span)
        } else {
            self.materialize_operand_place(source_value, source_mir_ty, span)
        };
        if !self.current_is_open() {
            return None;
        }
        let descending = matches!(direction, radix_hir::HirSortDirection::Descending);
        let terms = if descending {
            let reversed = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Reverse),
                vec![MirOperand::Place(terms)],
                list_ty,
                span,
            );
            self.materialize_operand_place(reversed, list_ty, span)
        } else {
            terms
        };
        let sorted = match (binding, body) {
            (Some(binding), Some(body)) => {
                // The analyzed block must already have compatible key returns.
                let mut key = SortKeyType { ty: None, nested_bodies: Vec::new() };
                key.visit_block(body);
                let Some(key_ty) = key.ty else {
                    self.errors
                        .push(MirError::missing_type(body.span, "sort expression key"));
                    return None;
                };
                let Type::Array(element) = self.normalized_type(list_ty.semantic_id()) else {
                    self.errors
                        .push(MirError::not_yet(span, "sort expression result before list MIR lowering"));
                    return None;
                };
                let element = *element;
                let Some(key_lista_ty) = self.types.find_array(key_ty) else {
                    self.errors
                        .push(MirError::missing_type(span, "sort expression key lista"));
                    return None;
                };
                let key_lista_ty = MirType::semantic(key_lista_ty);
                let selector = radix_types::FuncSig {
                    type_params: Vec::new(),
                    params: vec![radix_types::ParamType {
                        ty: element,
                        mode: radix_types::SemanticParamMode::Owned,
                        optional: false,
                        sponte: false,
                    }],
                    ret: key_ty,
                    err: None,
                    is_async: false,
                    is_generator: false,
                    is_capturing: true,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                };
                let closure = HirExpression {
                    id: expr.id,
                    kind: HirExpressionKind::Closure(
                        vec![radix_hir::HirParam {
                            def_id: binding.0,
                            name: binding.1,
                            ty: element,
                            mode: HirParamMode::Owned,
                            optional: false,
                            sponte: false,
                            default: None,
                            span: body.span,
                        }],
                        Some(key_ty),
                        None,
                        Box::new(HirExpression {
                            id: expr.id,
                            kind: HirExpressionKind::Block(body.clone()),
                            ty: Some(key_ty),
                            span: body.span,
                        }),
                    ),
                    ty: self.types.find_equal(&Type::Func(selector)),
                    span: body.span,
                };
                let key_fn = self.lower_closure_function(&closure, MirType::semantic(key_ty))?;
                let keys = self.lower_transform_over(&terms, key_fn, TransformKind::Map, key_lista_ty, span)?;
                self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::SortByKeys),
                    vec![MirOperand::Place(terms), keys],
                    list_ty,
                    span,
                )
            }
            _ => self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Sort),
                vec![MirOperand::Place(terms)],
                list_ty,
                span,
            ),
        };
        if !self.current_is_open() {
            return None;
        }
        if !descending {
            return Some(sorted);
        }
        let sorted = self.materialize_operand_place(sorted, list_ty, span);
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Reverse),
            vec![MirOperand::Place(sorted)],
            list_ty,
            span,
        ))
    }

    /// Emit the seeded fold loop after receiver and callback type checks.
    ///
    /// `receiver_ty` must describe an array family; `reducer` consumes accumulator
    /// then element and returns `result_ty`. A fresh temp isolates accumulator
    /// assignments from seed storage, and the continuation exposes that place.
    /// The length is cached before iteration; empty input leaves the seed intact.
    fn lower_collection_reduce(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        reducer: MirCallee,
        initial: &radix_hir::HirCallArg,
        result_ty: MirType,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let collection_ty = MirType::semantic(receiver_ty);
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        let collection = self.lower_expr_value(receiver)?;
        let collection = self.materialize_operand_place(collection, collection_ty, receiver.span);
        // WHY: the fold rewrites the accumulator every step, so it must be a
        // fresh cell. `materialize_operand_place` would return the initial's
        // own place (a caller local or field) and the fold would overwrite it.
        let accumulator = self.lower_marked_call_arg(initial)?;
        let accumulator_temp = self.push_temp(result_ty, initial.expr.span);
        self.assign(MirPlace::temp(accumulator_temp), accumulator, result_ty, initial.expr.span);
        let accumulator = MirPlace::temp(accumulator_temp);

        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: numerus, mutable: true, span: expr.span });
        self.assign(
            MirPlace::local(index),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            expr.span,
        );

        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collection.clone())],
            numerus,
            expr.span,
        );
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(expr.span);
        let body_id = self.fresh_block(expr.span);
        let increment_id = self.fresh_block(expr.span);
        let after_id = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(cond_id);
        let continues = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            length,
            bivalens,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: continues, then_block: body_id, else_block: after_id },
            expr.span,
        );

        self.switch_to(body_id);
        let mut item_place = collection.clone();
        item_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(index))));
        let next_accumulator = self.call_callback_callee(
            reducer,
            vec![MirOperand::Place(accumulator.clone()), MirOperand::Place(item_place)],
            result_ty,
            expr.span,
        )?;
        self.assign(accumulator.clone(), next_accumulator, result_ty, expr.span);
        if !self.current_is_open() {
            return None;
        }
        self.terminate_current(MirTerminatorKind::Goto(increment_id), expr.span);

        self.switch_to(increment_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            expr.span,
        );
        self.assign(MirPlace::local(index), next, numerus, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(after_id);
        Some(MirOperand::Place(accumulator))
    }

    /// Emit a seeded scan that appends only post-reduction accumulator values.
    ///
    /// `result_ty` describes the result array and `accumulator_ty` its element.
    /// The caller has checked the array receiver and two-argument reducer. Separate
    /// accumulator/result places preserve state across blocks; empty input leaves
    /// the newly constructed result empty rather than returning the seed.
    fn lower_collection_cumulata(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        reducer: MirCallee,
        initial: &radix_hir::HirCallArg,
        result_ty: MirType,
        accumulator_ty: MirType,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let collection_ty = MirType::semantic(receiver_ty);
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));

        let collection = self.lower_expr_value(receiver)?;
        let collection = self.materialize_operand_place(collection, collection_ty, receiver.span);
        // WHY: each scan step rewrites the accumulator, so it must be a
        // fresh cell. Materializing the initial value could return a caller
        // local or field and let the scan overwrite it.
        let accumulator = self.lower_marked_call_arg(initial)?;
        let accumulator_temp = self.push_temp(accumulator_ty, initial.expr.span);
        self.assign(MirPlace::temp(accumulator_temp), accumulator, accumulator_ty, initial.expr.span);
        let accumulator = MirPlace::temp(accumulator_temp);
        let result = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            result_ty,
            expr.span,
        );
        let result = self.materialize_operand_place(result, result_ty, expr.span);

        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: numerus, mutable: true, span: expr.span });
        self.assign(
            MirPlace::local(index),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            expr.span,
        );

        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collection.clone())],
            numerus,
            expr.span,
        );
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(expr.span);
        let body_id = self.fresh_block(expr.span);
        let append_id = self.fresh_block(expr.span);
        let increment_id = self.fresh_block(expr.span);
        let after_id = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(cond_id);
        let continues = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            length,
            bivalens,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: continues, then_block: body_id, else_block: after_id },
            expr.span,
        );

        self.switch_to(body_id);
        let mut item_place = collection.clone();
        item_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(index))));
        let next_accumulator = self.call_callback_callee(
            reducer,
            vec![MirOperand::Place(accumulator.clone()), MirOperand::Place(item_place)],
            accumulator_ty,
            expr.span,
        )?;
        self.assign(accumulator.clone(), next_accumulator, accumulator_ty, expr.span);
        if !self.current_is_open() {
            return None;
        }
        self.terminate_current(MirTerminatorKind::Goto(append_id), expr.span);

        self.switch_to(append_id);
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![MirOperand::Place(result.clone()), MirOperand::Place(accumulator)],
            vacuum,
            expr.span,
        );
        if !self.current_is_open() {
            return None;
        }
        self.terminate_current(MirTerminatorKind::Goto(increment_id), expr.span);

        self.switch_to(increment_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            expr.span,
        );
        self.assign(MirPlace::local(index), next, numerus, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(after_id);
        Some(MirOperand::Place(result))
    }

    /// Return an array-family or set element type after normalizing outer aliases.
    ///
    /// `ty` must be valid in this builder's arena. The stored element ID is returned
    /// unchanged, even if it is itself an alias, and receives no layout ID. `None`
    /// means an unsupported outer type, not a missing entry to be synthesized. This
    /// lookup does not peel access markers, construct an array carrier, or record
    /// a diagnostic. Recognition here does not imply that every operation supports
    /// constructing or mutating that collection family.
    pub(super) fn collection_element_ty(&self, ty: TypeId) -> Option<MirType> {
        match self.normalized_type(ty) {
            Type::Array(item)
            | Type::BoundedArray { element: item, .. }
            | Type::RangedArray { element: item, .. }
            | Type::Set(item) => Some(MirType::semantic(*item)),
            _ => None,
        }
    }

    /// Drain synthetic functions in accumulated order, leaving an empty queue.
    ///
    /// Includes nested synthetics already transferred by closure lowering, with
    /// each enclosing callback preceding its nested functions. Preserve their
    /// assigned IDs and transfer companion environment/device metadata before
    /// whole-program validation. The caller must reserve their ID range after
    /// the parent function; draining does not rebase IDs or move the parent.
    /// Empty means no pending functions, and repeated drains are empty; this
    /// operation does not validate or clear diagnostics. Call only after
    /// synthetic-function lowering is complete: allocating more synthetics from
    /// this builder after a drain would reuse queue-based IDs.
    pub fn take_synthetic_functions(&mut self) -> Vec<MirFunction> {
        std::mem::take(&mut self.synthetics.functions)
    }

    /// Drain capture-environment descriptors, leaving an empty queue.
    ///
    /// Descriptors reference their synthetic functions, hidden environment locals,
    /// and parent capture places; move them with the matching functions. An empty
    /// vector means no descriptors are pending, not that all functions are capture
    /// free. A failed builder can contain partial descriptors; draining does not
    /// establish validity or discard diagnostics.
    pub(super) fn take_closure_environments(&mut self) -> Vec<MirClosureEnvironment> {
        std::mem::take(&mut self.closures.environments)
    }
}

/// Select whether the shared loop settles a predicate or constructs a collection.
///
/// Predicate lowering accepts only all/any/find; transform lowering accepts only
/// filter/map. Keeping those subsets explicit prevents treating a boolean fold
/// as a collection append operation.
#[derive(Debug, Clone, Copy)]
enum TransformKind {
    /// Start true and stop at the first false callback result.
    All,
    /// Start false and stop at the first true callback result.
    Any,
    /// Start nil and stop at the first matching source item.
    Find,
    /// Start nil and stop at the first matching source index.
    Position,
    /// Retain source items whose boolean callback succeeds.
    Filter,
    /// Append one callback result per source item.
    Map,
}

#[cfg(test)]
#[path = "collection_higher_order_test.rs"]
mod sort_key_probe_tests;
