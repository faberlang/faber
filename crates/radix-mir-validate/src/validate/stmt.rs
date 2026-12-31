//! Declaration, statement, terminator, and control-flow checks for MIR programs.
//!
//! The shared `Validator` supplies a borrowed program and validation context;
//! these methods append diagnostics without rewriting MIR or declaration facts.
//! Function IDs are program-scoped; block, local, and temporary lookups are built
//! per function before executable uses. All blocks are checked even when
//! unreachable. Each block starts with an empty value-ID map: only assignments
//! already visited in that block can supply `MirOperand::Value` operands. This is
//! not definite-initialization analysis of locals or temporaries.
//!
//! `value`, `type_checks`, `aggregate`, and `intrinsic` supply expression, place,
//! type, and operation-specific checks. This file owns their ordering, including
//! the adjacency requirement for tensor shape checks. CFG validation requires
//! `bb0`, checks disconnected successor targets, including conversion-failure edges, and
//! requires an exit path from every entry-reachable block. It does not prove that
//! execution terminates on every path. Errors remain in memory for
//! the public entry points in `validator`; there are no file or process effects.

use super::error::{ARENA_FUNCTION_MODIFIER_INVALID, MirValidationError};
use super::{
    DuplicateFunctionFinder, FunctionScope, FunctionShape, GenericTypeBindings, Validator,
};
use crate::generic::{MirPolicyBindings, MirShapeBindings};
use crate::visit::{block_successors, terminator_successors};
use crate::{
    MirBlock, MirBlockId, MirCallee, MirFunction, MirFunctionId, MirIntrinsic, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_types::{IndexExpr, Primitive, Type};

impl Validator<'_, '_> {
    /// A `ref` return of byte-list storage keeps its reference wrapper so the backends carry
    /// the two-word borrowed carrier, while a `ref` parameter of the same storage is a payload
    /// place in `MirParamMode::Ref`. Returning that parameter forwards the same carrier, so the
    /// payload is accepted for the reference return; a `pages` return likewise accepts its
    /// payload place.
    fn returned_reference_value_feeds_return(
        &self,
        value_ty: crate::MirType,
        scope: &FunctionScope<'_, '_>,
    ) -> bool {
        let types = self.context.types.as_table();
        match types.get(scope.function.return_ty.semantic_id()) {
            Type::Ref(_, inner)
                if self.is_pages_type(crate::MirType::semantic(*inner))
                    && self.assignable(value_ty, crate::MirType::semantic(*inner)) =>
            {
                true
            }
            Type::Ref(radix_types::SemanticMutability::Immutable, inner)
                if super::value::immutable_byte_list_value(
                    types,
                    scope.function.return_ty.semantic_id(),
                )
                .is_some()
                    && self.assignable(value_ty, crate::MirType::semantic(*inner)) =>
            {
                true
            }
            _ => false,
        }
    }

    /// Report duplicate function IDs, then check every function in storage order.
    /// An empty program is valid; duplicate IDs remain errors even though the
    /// lookup map necessarily retains only one function for each ID.
    pub(crate) fn validate_program(&mut self) {
        for (id, span) in DuplicateFunctionFinder::find(self.program) {
            self.error(span, format!("duplicate MIR function id f{}", id.0));
        }
        // Share one call-resolution map across function scopes; cloning it per
        // function would turn collection into quadratic hash-map copying.
        let functions_by_id = self
            .program
            .functions
            .iter()
            .map(|function| (function.id, function))
            .collect::<FxHashMap<_, _>>();

        for function in &self.program.functions {
            self.validate_function(function, &functions_by_id);
        }
    }

    /// Check declared types and identifier collisions before walking bodies.
    /// Parameter/local overlap is allowed when semantic types agree; duplicate
    /// parameters, local declarations, temporaries, and blocks are diagnosed.
    /// Collection errors do not suppress body or CFG checks.
    pub(crate) fn validate_function(
        &mut self,
        function: &MirFunction,
        functions_by_id: &FxHashMap<MirFunctionId, &MirFunction>,
    ) {
        // Collect all declarations before executable uses, so forward references
        // see the whole function. Keep checking after collisions: these lookup
        // maps support diagnostic recovery, not a proof of declaration uniqueness.
        self.validate_mir_type(function.return_ty, function.span);
        if let Some(error_ty) = function.error_ty {
            self.validate_mir_type(error_ty, function.span);
        }
        if function.is_arena {
            if function.is_async {
                self.errors.push(MirValidationError::with_issue(
                    function.span,
                    ARENA_FUNCTION_MODIFIER_INVALID,
                    format!("arena MIR function f{} cannot be async", function.id.0),
                ));
            }
            if function.is_generator {
                self.errors.push(MirValidationError::with_issue(
                    function.span,
                    ARENA_FUNCTION_MODIFIER_INVALID,
                    format!(
                        "arena MIR function f{} cannot be a generator",
                        function.id.0
                    ),
                ));
            }
            if function.shader_stage.is_some() {
                self.errors.push(MirValidationError::with_issue(
                    function.span,
                    ARENA_FUNCTION_MODIFIER_INVALID,
                    format!("arena MIR function f{} cannot be a kernel", function.id.0),
                ));
            }
        }
        for param in &function.params {
            self.validate_mir_type(param.ty, param.span);
        }
        for local in &function.locals {
            self.validate_mir_type(local.ty, local.span);
        }
        for temp in &function.temps {
            self.validate_mir_type(temp.ty, temp.span);
        }
        let shape = FunctionShape::collect(function);
        self.report_duplicate_local_ids(&shape.duplicate_param_locals);
        self.report_duplicate_local_ids(&shape.duplicate_locals);
        for (id, span) in &shape.conflicting_locals {
            self.error(
                *span,
                format!("duplicate MIR local id _{} has conflicting type", id.0),
            );
        }
        for (id, span) in &shape.duplicate_temps {
            self.error(*span, format!("duplicate MIR temp id %{}", id.0));
        }
        for (id, span) in &shape.duplicate_blocks {
            self.error(*span, format!("duplicate MIR block id bb{}", id.0));
        }
        let mut scope = FunctionScope {
            function,
            functions_by_id,
            locals: shape.locals,
            temps: shape.temps,
            blocks: shape.blocks,
            values: FxHashMap::default(),
        };

        for block in &function.blocks {
            self.validate_block(&mut scope, block);
        }

        self.validate_cfg(function, &scope);
    }

    /// Check one block in statement order, then its terminator.
    /// Clearing the value map deliberately forbids value-ID uses across blocks;
    /// `previous` carries only the immediately preceding statement, if any.
    pub(crate) fn validate_block(&mut self, scope: &mut FunctionScope<'_, '_>, block: &MirBlock) {
        scope.values.clear();
        let mut previous = None;
        for stmt in &block.statements {
            self.validate_stmt(scope, stmt, previous);
            previous = Some(stmt);
        }
        self.validate_terminator(scope, &block.terminator, previous);
    }

    /// Validate a statement against declarations and earlier block-local values.
    /// `previous` is `None` at block entry. Shape-check evidence is accepted only
    /// from that adjacent statement, not from an arbitrary earlier check. An
    /// assignment publishes its value ID after checking the value, even on error,
    /// so later checks can continue; this map is not a proof of a valid producer.
    /// Calls share generic and shape witnesses between arguments and result
    /// destinations. An unresolved definition signature skips signature-dependent
    /// checks, but arguments and any supplied destination are still validated.
    pub(crate) fn validate_stmt(
        &mut self,
        scope: &mut FunctionScope<'_, '_>,
        stmt: &MirStatement,
        previous: Option<&MirStatement>,
    ) {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                let place_ty = self.validate_place(scope, place, stmt.span);
                self.validate_value(scope, value);
                if let Some(place_ty) = place_ty {
                    // A recorded runtime relation may justify a tensor store
                    // whose extents cannot be equated statically. Keep the
                    // evidence local to the store and tied to this value ID.
                    let recorded_store_relation = previous.is_some_and(|statement| {
                        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                            return false;
                        };
                        matches!(&call.intrinsic, crate::MirIntrinsic::TensorShapeCheck(check)
                            if !check.relations.is_empty() && call.args.contains(&crate::MirOperand::Value(value.id)))
                    });
                    if !(self.assignable(value.ty, place_ty)
                        || (recorded_store_relation
                            && self.return_shape_relation_assignable(value.ty, place_ty)))
                    {
                        self.error(value.span, "assigned value type does not match destination");
                    }
                }
                // Publish only after checking operands: a new value ID cannot
                // justify a reference to itself inside its defining computation.
                scope.values.insert(value.id, value.ty);
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                let sig = self.validate_callee(scope, callee, stmt.span, false);
                if let Some(sig) = &sig
                    && sig.error_ty.is_some()
                {
                    self.error(stmt.span, "ordinary call callee is failable; use try_call");
                }
                // One call is one instantiation: a destination must not choose
                // generic witnesses that contradict those supplied by arguments.
                let mut generic_bindings = GenericTypeBindings::default();
                let mut shape_bindings = MirShapeBindings::default();
                let mut policy_bindings = MirPolicyBindings::default();
                let arg_types = self.validate_call_args(
                    scope,
                    sig.as_ref(),
                    args,
                    preceding_tensor_shape_check(previous, args),
                    stmt.span,
                    &mut generic_bindings,
                    &mut shape_bindings,
                    &mut policy_bindings,
                );
                if !self.call_destination_matches_shape_check(
                    scope,
                    destination.as_ref(),
                    sig.as_ref(),
                    &arg_types,
                    preceding_tensor_shape_check(previous, args),
                ) {
                    self.validate_optional_destination_with_shapes(
                        scope,
                        destination.as_ref(),
                        sig.as_ref().map(|sig| sig.return_ty),
                        stmt.span,
                        &mut generic_bindings,
                        &mut shape_bindings,
                        &mut policy_bindings,
                    );
                }
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let MirIntrinsic::Convert(conversion) = &call.intrinsic
                    && let Some(target) = conversion.recovery_block
                {
                    self.require_block(scope, target, stmt.span);
                }
                self.validate_runtime_call(scope, destination.as_ref(), call, stmt.span);
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                let destination_ty = self.validate_place(scope, destination, stmt.span);
                self.validate_aggregate(scope, aggregate, stmt.span);
                if let Some(destination_ty) = destination_ty {
                    self.require_assignable(
                        aggregate.ty,
                        destination_ty,
                        stmt.span,
                        "construct destination type does not match aggregate type",
                    );
                }
            }
        }
    }

    /// Check all successor IDs before the terminator-specific operand contract.
    /// No-value returns are allowed for unit-like results, generators, and async
    /// functions.
    /// `previous` makes a final shape check available to `TryCall` argument checks.
    /// Tensor returns can use `return_shape_relation_assignable` without an
    /// adjacent runtime-check requirement here. Switches require a valid operand,
    /// nonempty cases, and distinct case constants; this check does not compare
    /// case types with the switched operand's type.
    pub(crate) fn validate_terminator(
        &mut self,
        scope: &mut FunctionScope<'_, '_>,
        terminator: &MirTerminator,
        previous: Option<&MirStatement>,
    ) {
        for target in terminator_successors(&terminator.kind) {
            self.require_block(scope, target, terminator.span);
        }

        match &terminator.kind {
            MirTerminatorKind::Return(None) => {
                if !self.is_unit_return(scope.function.return_ty)
                    && !scope.function.is_generator
                    && !scope.function.is_async
                {
                    self.error(
                        terminator.span,
                        "no-value return in value-returning function",
                    );
                }
            }
            MirTerminatorKind::Return(Some(value)) => {
                if let Some(value_ty) = self.validate_operand(scope, value, terminator.span)
                    && !self.assignable(value_ty, scope.function.return_ty)
                    && !self.return_shape_relation_assignable(value_ty, scope.function.return_ty)
                    && !self.returned_reference_value_feeds_return(value_ty, scope)
                {
                    self.error(terminator.span, "return type mismatch");
                }
            }
            MirTerminatorKind::ReturnError(value) => {
                let Some(error_ty) = scope.function.error_ty else {
                    self.error(
                        terminator.span,
                        "return_error in function without alternate-exit type",
                    );
                    self.validate_operand(scope, value, terminator.span);
                    return;
                };
                if let Some(value_ty) = self.validate_operand(scope, value, terminator.span) {
                    self.require_assignable(
                        value_ty,
                        error_ty,
                        terminator.span,
                        "return_error type mismatch",
                    );
                }
            }
            MirTerminatorKind::TryCall { .. } => {
                self.validate_try_call(scope, previous, terminator);
            }
            MirTerminatorKind::Goto(_) | MirTerminatorKind::Unreachable => {}
            MirTerminatorKind::Branch { condition, .. } => {
                if let Some(condition_ty) = self.validate_operand(scope, condition, terminator.span)
                {
                    self.require_exact(
                        condition_ty,
                        self.primitive(Primitive::Bool),
                        terminator.span,
                        "branch condition is not bivalens",
                    );
                }
            }
            MirTerminatorKind::Switch { value, cases, .. } => {
                self.validate_operand(scope, value, terminator.span);
                if cases.is_empty() {
                    self.error(terminator.span, "switch has no cases");
                }
                for (i, case) in cases.iter().enumerate() {
                    if matches!(case.value, crate::MirConstant::Rational { .. }) {
                        self.constant_ty(&case.value, terminator.span);
                    }
                    if cases[..i].iter().any(|prev| prev.value == case.value) {
                        self.error(terminator.span, "duplicate switch case value");
                    }
                }
            }
        }
    }

    /// Check normal and alternate destinations using one set of generic bindings.
    /// Unknown definition signatures are deferred, but other unresolved callees
    /// are errors. A zero-argument array-valued cursor settle is a runtime calling
    /// convention without a signature; its error place is checked only as a place.
    /// Non-`TryCall` input is ignored; the terminator dispatcher owns this call.
    fn validate_try_call(
        &mut self,
        scope: &mut FunctionScope<'_, '_>,
        previous: Option<&MirStatement>,
        terminator: &MirTerminator,
    ) {
        let MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ok_block,
            ..
        } = &terminator.kind
        else {
            return;
        };
        let cursor_settle = self.is_cursor_settle_callee(scope, callee, args);
        let sig = self.validate_callee(scope, callee, terminator.span, cursor_settle);
        if sig
            .as_ref()
            .is_some_and(|sig| self.is_numquam(sig.return_ty))
        {
            if destination.is_some() {
                self.error(terminator.span, "bottom success has a call destination");
            }
            if !scope.function.blocks.iter().any(|block| {
                block.id == *ok_block
                    && block.statements.is_empty()
                    && matches!(block.terminator.kind, MirTerminatorKind::Unreachable)
            }) {
                self.error(terminator.span, "bottom success edge must be unreachable");
            }
        }
        let mut generic_bindings = GenericTypeBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        let mut policy_bindings = MirPolicyBindings::default();
        let arg_types = self.validate_call_args(
            scope,
            sig.as_ref(),
            args,
            preceding_tensor_shape_check(previous, args),
            terminator.span,
            &mut generic_bindings,
            &mut shape_bindings,
            &mut policy_bindings,
        );
        if !self.call_destination_matches_shape_check(
            scope,
            destination.as_ref(),
            sig.as_ref(),
            &arg_types,
            preceding_tensor_shape_check(previous, args),
        ) {
            self.validate_optional_destination_with_shapes(
                scope,
                destination.as_ref(),
                sig.as_ref().map(|sig| sig.return_ty),
                terminator.span,
                &mut generic_bindings,
                &mut shape_bindings,
                &mut policy_bindings,
            );
        }
        let error_place_ty = self.validate_place(scope, error_place, terminator.span);
        // Linked definition identities can be unresolved until whole-program
        // validation sees their function bodies. As with ordinary calls, this
        // check permits a Definition with no signature; successful validation
        // here does not prove that downstream call resolution will succeed.
        if sig.is_none() && !cursor_settle && !matches!(callee, MirCallee::Definition { .. }) {
            self.error(
                terminator.span,
                "try_call callee does not have a known failable signature",
            );
        }
        // The cursor-settle shape has no signature to compare against; its
        // error place only needs to be a valid place (checked above).
        if cursor_settle {
            return;
        }
        match (sig.as_ref().and_then(|sig| sig.error_ty), error_place_ty) {
            (Some(error_ty), Some(place_ty)) => {
                self.bind_generic_type_witness(
                    error_ty,
                    place_ty,
                    &mut generic_bindings,
                    &mut shape_bindings,
                    &mut policy_bindings,
                    terminator.span,
                    "try_call error place type mismatch",
                );
                if let Some(error_ty) = self.instantiate_generic_type(
                    error_ty,
                    &generic_bindings,
                    &shape_bindings,
                    &policy_bindings,
                    terminator.span,
                ) {
                    self.require_assignable(
                        error_ty,
                        place_ty,
                        terminator.span,
                        "try_call error place type mismatch",
                    );
                }
            }
            (None, _) if sig.is_some() => {
                self.error(terminator.span, "try_call callee is not known failable");
            }
            _ => {}
        }
    }

    /// Permit a tensor relation with assignable elements and equal rank when
    /// every unequal dimension pair contains at least one nonliteral term.
    /// `Unspecified` contributes zero dimensions. Distinct literal extents fail.
    /// This predicate does not inspect runtime obligations or distinguish affine
    /// witnesses; callers must not treat it as evidence that a check was recorded.
    pub(crate) fn return_shape_relation_assignable(
        &self,
        from: crate::MirType,
        to: crate::MirType,
    ) -> bool {
        let types = self.context.types.as_table();
        let (Type::Tensor(from_element, from_shape), Type::Tensor(to_element, to_shape)) =
            (types.get(from.semantic_id()), types.get(to.semantic_id()))
        else {
            return false;
        };
        if !types.is_assignable(*from_element, *to_element) {
            return false;
        }
        let dimensions = |shape| match types.get_index(shape) {
            IndexExpr::Tuple(items) => items.clone(),
            IndexExpr::Unspecified => Vec::new(),
            _ => vec![shape],
        };
        let from_dimensions = dimensions(*from_shape);
        let to_dimensions = dimensions(*to_shape);
        from_dimensions.len() == to_dimensions.len()
            && from_dimensions
                .iter()
                .zip(to_dimensions.iter())
                .all(|(from, to)| {
                    // Runtime-dependent extents are left to runtime relations;
                    // only an unequal pair of literal dimensions is refused here.
                    types.index_equals(*from, *to)
                        || (!matches!(types.get_index(*from), IndexExpr::Literal(_))
                            || !matches!(types.get_index(*to), IndexExpr::Literal(_)))
                })
    }

    /// Check entry existence, disconnected successor targets, and exit reachability.
    /// Per-block validation has already diagnosed missing successor IDs. Isolated
    /// unreferenced blocks and conversion recovery blocks reached by explicit failure edges are allowed. Reverse reachability proves that some path reaches `Return`,
    /// `ReturnError`, or `Unreachable`, not that every possible path does so.
    pub(crate) fn validate_cfg(&mut self, function: &MirFunction, scope: &FunctionScope<'_, '_>) {
        let entry = MirBlockId(0);

        // Entry is defined by ID, not by the first element in the block vector.
        if !scope.blocks.contains(&entry) {
            self.error(function.span, "function has no entry block bb0");
            return;
        }

        // Use explicit edges: block storage order has no fallthrough meaning.
        let block_map: FxHashMap<MirBlockId, &MirBlock> =
            function.blocks.iter().map(|b| (b.id, b)).collect();

        // Unreferenced blocks can arise when lowering seals an unused join as
        // Unreachable. Only diagnose blocks reached by an explicit normal or
        // conversion-failure edge but not reachable from entry.
        let mut successor_targets = FxHashSet::default();
        for block in &function.blocks {
            successor_targets.extend(block_successors(block));
        }

        let mut reachable = FxHashSet::default();
        let mut stack = vec![entry];
        reachable.insert(entry);
        while let Some(current) = stack.pop() {
            if let Some(block) = block_map.get(&current) {
                for succ in block_successors(block) {
                    if reachable.insert(succ) {
                        stack.push(succ);
                    }
                }
            }
        }

        let mut predecessors: FxHashMap<MirBlockId, Vec<MirBlockId>> = FxHashMap::default();
        for block in &function.blocks {
            for succ in block_successors(block) {
                predecessors.entry(succ).or_default().push(block.id);
            }
        }

        for block in &function.blocks {
            if successor_targets.contains(&block.id) && !reachable.contains(&block.id) {
                self.error(
                    block.span,
                    format!("block bb{} is not reachable from entry", block.id.0),
                );
            }
        }

        // Reverse reachability from exit seeds rejects closed cycles, while
        // allowing loops with an exit. A stack is sufficient because only set
        // membership matters, not distance. Despite the diagnostic's wording,
        // this is an existential path check, not an every-path termination proof.
        let reaches_terminator = blocks_reaching_terminator(function, &predecessors);

        for block in &function.blocks {
            if reachable.contains(&block.id) && !reaches_terminator.contains(&block.id) {
                self.error(
                    block.span,
                    format!(
                        "block bb{} does not reach a terminator \
                         (Return/ReturnError/Unreachable) on every path",
                        block.id.0,
                    ),
                );
            }
        }
    }
}

/// Return all blocks with some path to a normal exit, alternate exit, or trap.
/// The predecessor map must describe this function's explicit successor edges.
/// Cycles are visited once; a cycle with an exit is accepted even if it can loop
/// forever. An empty seed set produces an empty result.
fn blocks_reaching_terminator(
    function: &MirFunction,
    predecessors: &FxHashMap<MirBlockId, Vec<MirBlockId>>,
) -> FxHashSet<MirBlockId> {
    let mut reaches_terminator = FxHashSet::default();
    let mut stack: Vec<MirBlockId> = Vec::new();
    for block in &function.blocks {
        match &block.terminator.kind {
            MirTerminatorKind::Return(_)
            | MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::Unreachable => {
                reaches_terminator.insert(block.id);
                stack.push(block.id);
            }
            _ => {}
        }
    }
    while let Some(current) = stack.pop() {
        if let Some(preds) = predecessors.get(&current) {
            for pred in preds {
                if reaches_terminator.insert(*pred) {
                    stack.push(*pred);
                }
            }
        }
    }
    reaches_terminator
}

/// Borrow an adjacent tensor check whose argument prefix matches this call.
/// Extra check operands are allowed after the call arguments. `None` means the
/// previous statement is absent, is not a tensor check, or names other operands;
/// relation contents are interpreted by the call-checking helpers in `value`.
fn preceding_tensor_shape_check<'a>(
    previous: Option<&'a MirStatement>,
    arguments: &[crate::MirOperand],
) -> Option<&'a crate::MirRuntimeCall> {
    let Some(MirStatementKind::RuntimeCall { call, .. }) =
        previous.map(|statement| &statement.kind)
    else {
        return None;
    };
    if !matches!(&call.intrinsic, crate::MirIntrinsic::TensorShapeCheck(_))
        || call.args.get(..arguments.len())? != arguments
    {
        return None;
    }
    Some(call)
}
