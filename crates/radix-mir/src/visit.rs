//! Read-only traversal of MIR storage and enumeration of explicit control-flow edges.
//!
//! The node model in [`crate::nodes`] owns functions, blocks, and operands; this module
//! owns their recursive traversal order. Walks borrow those nodes without consulting a
//! type table, interner, layout table, or validation context. IDs remain opaque leaves:
//! value references do not revisit definitions, and callees do not revisit functions.
//!
//! Default visitors scan every stored function and block, including unreachable blocks.
//! Within a function, declarations precede blocks; block statements precede their terminator.
//! This is structural order, not execution order: statement destinations precede inputs,
//! and both coalesce alternatives are visited. Terminator targets are not recursively followed.
//! CFG analyses use [`terminator_successors`] with their own reachability and visited sets.
//!
//! Override a `visit_*` hook to observe or prune a node. Call its matching `walk_*` or
//! `try_walk_*` function to resume default descent without invoking that same hook again.
//! The fallible and infallible walkers are separate implementations intended to retain
//! matching child coverage and order; representation changes must update both.
//!
//! Traversal neither validates MIR nor establishes a proof for execution; that boundary
//! belongs to [`crate::validate`]. These walkers do not resolve IDs or reject malformed
//! relationships. Fallible walks return the first callback error without undoing earlier
//! callback effects. The walkers themselves only borrow data; successor enumeration
//! constructs a vector. Diagnostics, other state, I/O, and panics in callbacks belong to
//! the visitor implementation, not this traversal layer.

use super::nodes::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBlock, MirBlockId, MirCallee,
    MirFunction, MirIntrinsic, MirLocal, MirOperand, MirOptionChainLink, MirOptionOp, MirParam,
    MirPlace, MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp,
    MirTerminator, MirTerminatorKind, MirValue, MirValueKind,
};

/// Read-only hooks for inspecting MIR in structural storage order.
///
/// Defaults descend through owned children; declaration hooks are no-ops. Override the
/// narrowest hook needed, then call its matching `walk_*` function to include children.
/// Omitting that call prunes the subtree. Calling the same `visit_*` method instead
/// would re-enter the override, not the default implementation.
///
/// The visitor may accumulate its own state, but cannot rewrite nodes through these
/// shared references. Traversal does not track reachability, distinguish read places
/// from write destinations, or resolve referenced IDs. Inspect the containing statement
/// or terminator when a pass needs that context. There is no error return channel;
/// implementations that accumulate diagnostics must retain them in visitor state.
pub trait MirVisitor: Sized {
    /// Visit each stored function in vector order, without filtering for reachability.
    /// An empty program invokes no function hooks.
    fn visit_program(&mut self, program: &MirProgram) {
        walk_program(self, program);
    }

    /// Visit parameters, declared locals, temporaries, then blocks, each in vector
    /// order. Signature types and metadata have no separate hooks; inspect them here.
    fn visit_function(&mut self, function: &MirFunction) {
        walk_function(self, function);
    }

    /// Observe a parameter declaration; the default is a no-op, including for its
    /// type, local ID, mode, and name. The function walker preserves parameter order.
    fn visit_param(&mut self, _param: &MirParam) {}

    /// Observe a declared local; the default is a no-op. Parameters have their own
    /// hook and are not synthesized as local declarations by the function walker.
    fn visit_local(&mut self, _local: &MirLocal) {}

    /// Observe a temporary declaration; the default is a no-op. The function walker
    /// uses vector order, not an ordering inferred from temporary IDs or uses.
    fn visit_temp(&mut self, _temp: &MirTemp) {}

    /// Visit statements in vector order, then the terminator exactly once.
    /// An empty statement vector still visits the terminator, not its target blocks.
    fn visit_block(&mut self, block: &MirBlock) {
        walk_block(self, block);
    }

    /// Visit a statement's destination, if present, before its value, callee, or
    /// aggregate inputs. This structural order is not a runtime evaluation schedule;
    /// see [`walk_stmt`] for the child order of each statement form.
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        walk_stmt(self, stmt);
    }

    /// Visit a terminator's operands and destination places, not successor blocks
    /// or switch-case constants. See [`walk_terminator`] for `TryCall` child order.
    fn visit_terminator(&mut self, terminator: &MirTerminator) {
        walk_terminator(self, terminator);
    }

    /// Visit a computed value's input operands or nested option operation.
    /// Binary inputs are visited left before right; the result ID and type are metadata.
    fn visit_value(&mut self, value: &MirValue) {
        walk_value(self, value);
    }

    /// Visit an operand, descending only into a place operand's projections.
    /// Temp IDs, value IDs, and constants are leaves; definitions are not followed.
    fn visit_operand(&mut self, operand: &MirOperand) {
        walk_operand(self, operand);
    }

    /// Visit `Index` and `ProvenIndex` operands in projection-vector order.
    /// The base ID and non-index selectors are leaves, even for a destination place.
    fn visit_place(&mut self, place: &MirPlace) {
        walk_place(self, place);
    }

    /// Visit a closure environment or value-callee operand. Direct function and
    /// definition callees are leaves; their signatures and bodies are not followed.
    fn visit_callee(&mut self, callee: &MirCallee) {
        walk_callee(self, callee);
    }

    /// Visit arguments, then a conversion's optional recovery operand and stored
    /// struct-default field operands. Missing recovery and empty defaults add no visits.
    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        walk_runtime_call(self, call);
    }

    /// Visit aggregate operands in field-vector order, including spreads and each
    /// keyed entry's key before its value. Field names and aggregate types are leaves.
    fn visit_aggregate(&mut self, aggregate: &MirAggregate) {
        walk_aggregate(self, aggregate);
    }

    /// Visit an option operation's stored inputs, including both coalesce
    /// alternatives. `None` has no children; traversal does not model lazy execution.
    fn visit_option_op(&mut self, op: &MirOptionOp) {
        walk_option_op(self, op);
    }

    /// Visit a chain link's index, or its callee followed by arguments in vector
    /// order. Field and variant-field links contain selectors only and are leaves.
    fn visit_option_chain_link(&mut self, link: &MirOptionChainLink) {
        walk_option_chain_link(self, link);
    }
}

/// Read-only hooks with the same default child coverage and order as [`MirVisitor`].
///
/// Override a hook and call its matching `try_walk_*` function to retain descent;
/// returning without that call prunes the subtree. A fully default visitor accepts
/// every traversable shape: it performs no validation or type resolution.
///
/// The default walkers propagate the first callback error unchanged, skipping all
/// later children and leaving earlier callback effects intact. `Ok(())` means only
/// that every invoked hook succeeded, not that MIR is valid or a target supports it.
/// Overrides must propagate errors themselves if they want the same stop policy.
/// Analyses collecting multiple diagnostics can instead use [`MirVisitor`] and an
/// error collection in visitor state.
pub trait FallibleMirVisitor: Sized {
    /// Implementation-defined failure returned by a hook and propagated unchanged
    /// by default walkers; there is no traversal-owned diagnostic or error wrapper.
    type Error;

    /// Visit each stored function in vector order, without filtering for reachability.
    /// An empty program invokes no function hooks.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_program(&mut self, program: &MirProgram) -> Result<(), Self::Error> {
        try_walk_program(self, program)
    }

    /// Visit parameters, declared locals, temporaries, then blocks, each in vector
    /// order. Signature types and metadata have no separate hooks; inspect them here.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_function(&mut self, function: &MirFunction) -> Result<(), Self::Error> {
        try_walk_function(self, function)
    }

    /// Observe a parameter declaration; the default is a no-op, including for its
    /// type, local ID, mode, and name. The function walker preserves parameter order.
    ///
    /// # Errors
    /// Returns the implementor's error; the default leaf never fails.
    fn visit_param(&mut self, _param: &MirParam) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Observe a declared local; the default is a no-op. Parameters have their own
    /// hook and are not synthesized as local declarations by the function walker.
    ///
    /// # Errors
    /// Returns the implementor's error; the default leaf never fails.
    fn visit_local(&mut self, _local: &MirLocal) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Observe a temporary declaration; the default is a no-op. The function walker
    /// uses vector order, not an ordering inferred from temporary IDs or uses.
    ///
    /// # Errors
    /// Returns the implementor's error; the default leaf never fails.
    fn visit_temp(&mut self, _temp: &MirTemp) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Visit statements in vector order, then the terminator exactly once.
    /// An empty statement vector still visits the terminator, not its target blocks.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_block(&mut self, block: &MirBlock) -> Result<(), Self::Error> {
        try_walk_block(self, block)
    }

    /// Visit a statement's destination, if present, before its value, callee, or
    /// aggregate inputs. This structural order is not a runtime evaluation schedule;
    /// see [`walk_stmt`] for the child order of each statement form.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_stmt(&mut self, stmt: &MirStatement) -> Result<(), Self::Error> {
        try_walk_stmt(self, stmt)
    }

    /// Visit a terminator's operands and destination places, not successor blocks
    /// or switch-case constants. See [`walk_terminator`] for `TryCall` child order.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_terminator(&mut self, terminator: &MirTerminator) -> Result<(), Self::Error> {
        try_walk_terminator(self, terminator)
    }

    /// Visit a computed value's input operands or nested option operation.
    /// Binary inputs are visited left before right; the result ID and type are metadata.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_value(&mut self, value: &MirValue) -> Result<(), Self::Error> {
        try_walk_value(self, value)
    }

    /// Visit an operand, descending only into a place operand's projections.
    /// Temp IDs, value IDs, and constants are leaves; definitions are not followed.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_operand(&mut self, operand: &MirOperand) -> Result<(), Self::Error> {
        try_walk_operand(self, operand)
    }

    /// Visit `Index` and `ProvenIndex` operands in projection-vector order.
    /// The base ID and non-index selectors are leaves, even for a destination place.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_place(&mut self, place: &MirPlace) -> Result<(), Self::Error> {
        try_walk_place(self, place)
    }

    /// Visit a closure environment or value-callee operand. Direct function and
    /// definition callees are leaves; their signatures and bodies are not followed.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_callee(&mut self, callee: &MirCallee) -> Result<(), Self::Error> {
        try_walk_callee(self, callee)
    }

    /// Visit arguments, then a conversion's optional recovery operand and stored
    /// struct-default field operands. Missing recovery and empty defaults add no visits.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) -> Result<(), Self::Error> {
        try_walk_runtime_call(self, call)
    }

    /// Visit aggregate operands in field-vector order, including spreads and each
    /// keyed entry's key before its value. Field names and aggregate types are leaves.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_aggregate(&mut self, aggregate: &MirAggregate) -> Result<(), Self::Error> {
        try_walk_aggregate(self, aggregate)
    }

    /// Visit an option operation's stored inputs, including both coalesce
    /// alternatives. `None` has no children; traversal does not model lazy execution.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_option_op(&mut self, op: &MirOptionOp) -> Result<(), Self::Error> {
        try_walk_option_op(self, op)
    }

    /// Visit a chain link's index, or its callee followed by arguments in vector
    /// order. Field and variant-field links contain selectors only and are leaves.
    ///
    /// # Errors
    /// Propagates the first child hook's [`Self::Error`] unchanged, without rolling
    /// back earlier hook effects. If there are no children, the default returns `Ok(())`.
    fn visit_option_chain_link(&mut self, link: &MirOptionChainLink) -> Result<(), Self::Error> {
        try_walk_option_chain_link(self, link)
    }
}

/// Visit each function in program-vector order, including unreachable functions.
///
/// Calls `visit_function`, not `visit_program`; an empty function vector does nothing.
pub fn walk_program<V: MirVisitor>(visitor: &mut V, program: &MirProgram) {
    for function in &program.functions {
        visitor.visit_function(function);
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_program`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_program<V: FallibleMirVisitor>(
    visitor: &mut V,
    program: &MirProgram,
) -> Result<(), V::Error> {
    for function in &program.functions {
        visitor.visit_function(function)?;
    }
    Ok(())
}

/// Visit parameters, declared locals, temporaries, then blocks, each in vector order.
///
/// Calls the respective child hooks, not `visit_function`. Empty declaration vectors
/// are skipped; all stored blocks are visited regardless of reachability. Return and
/// error types, source identity, and other function metadata have no child hooks.
pub fn walk_function<V: MirVisitor>(visitor: &mut V, function: &MirFunction) {
    for param in &function.params {
        visitor.visit_param(param);
    }
    for local in &function.locals {
        visitor.visit_local(local);
    }
    for temp in &function.temps {
        visitor.visit_temp(temp);
    }
    for block in &function.blocks {
        visitor.visit_block(block);
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_function`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_function<V: FallibleMirVisitor>(
    visitor: &mut V,
    function: &MirFunction,
) -> Result<(), V::Error> {
    for param in &function.params {
        visitor.visit_param(param)?;
    }
    for local in &function.locals {
        visitor.visit_local(local)?;
    }
    for temp in &function.temps {
        visitor.visit_temp(temp)?;
    }
    for block in &function.blocks {
        visitor.visit_block(block)?;
    }
    Ok(())
}

/// Visit a block's statements in vector order, then its terminator, even if empty.
///
/// Does not call `visit_block` or follow control-flow edges. The block ID and span
/// have no child hooks; a CFG walk must resolve successor IDs separately.
pub fn walk_block<V: MirVisitor>(visitor: &mut V, block: &MirBlock) {
    for stmt in &block.statements {
        visitor.visit_stmt(stmt);
    }
    visitor.visit_terminator(&block.terminator);
}

/// Fallibly visit the same children, in the same order, as [`walk_block`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_block<V: FallibleMirVisitor>(
    visitor: &mut V,
    block: &MirBlock,
) -> Result<(), V::Error> {
    for stmt in &block.statements {
        visitor.visit_stmt(stmt)?;
    }
    visitor.visit_terminator(&block.terminator)
}

/// Visit a statement's owned children, without calling `visit_stmt` on the root.
///
/// Assignments visit destination then value; ordinary calls visit an optional
/// destination, callee, then arguments; runtime calls visit an optional destination
/// then the runtime-call hook; constructors visit destination then aggregate. A missing
/// call destination means no destination hook, not an absent call or absent inputs.
/// Places have no read/write flag: this walk alone is not a use-count analysis.
pub fn walk_stmt<V: MirVisitor>(visitor: &mut V, stmt: &MirStatement) {
    match &stmt.kind {
        MirStatementKind::Assign { place, value } => {
            visitor.visit_place(place);
            visitor.visit_value(value);
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            if let Some(destination) = destination {
                visitor.visit_place(destination);
            }
            visitor.visit_callee(callee);
            for arg in args {
                visitor.visit_operand(arg);
            }
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(destination) = destination {
                visitor.visit_place(destination);
            }
            visitor.visit_runtime_call(call);
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            visitor.visit_place(destination);
            visitor.visit_aggregate(aggregate);
        }
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_stmt`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_stmt<V: FallibleMirVisitor>(
    visitor: &mut V,
    stmt: &MirStatement,
) -> Result<(), V::Error> {
    match &stmt.kind {
        MirStatementKind::Assign { place, value } => {
            visitor.visit_place(place)?;
            visitor.visit_value(value)
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            if let Some(destination) = destination {
                visitor.visit_place(destination)?;
            }
            visitor.visit_callee(callee)?;
            for arg in args {
                visitor.visit_operand(arg)?;
            }
            Ok(())
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(destination) = destination {
                visitor.visit_place(destination)?;
            }
            visitor.visit_runtime_call(call)
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            visitor.visit_place(destination)?;
            visitor.visit_aggregate(aggregate)
        }
    }
}

/// Visit terminator operands and places, without calling its root hook or following edges.
///
/// `TryCall` visits its optional success destination, callee, arguments, then required
/// error place. Branches visit their condition; switches visit only the discriminant,
/// not case constants. Normal and error returns visit their result when present.
/// A resultless return, `ReturnThread`, `Goto`, or `Unreachable` has no children here;
/// treating a form as a leaf does not imply the validator accepts it.
pub fn walk_terminator<V: MirVisitor>(visitor: &mut V, terminator: &MirTerminator) {
    match &terminator.kind {
        MirTerminatorKind::Return(Some(value))
        | MirTerminatorKind::ReturnError(value)
        | MirTerminatorKind::Switch { value, .. } => {
            visitor.visit_operand(value);
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            if let Some(destination) = destination {
                visitor.visit_place(destination);
            }
            visitor.visit_callee(callee);
            for arg in args {
                visitor.visit_operand(arg);
            }
            visitor.visit_place(error_place);
        }
        MirTerminatorKind::Branch { condition, .. } => {
            visitor.visit_operand(condition);
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_terminator`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_terminator<V: FallibleMirVisitor>(
    visitor: &mut V,
    terminator: &MirTerminator,
) -> Result<(), V::Error> {
    match &terminator.kind {
        MirTerminatorKind::Return(Some(value)) | MirTerminatorKind::ReturnError(value) => {
            visitor.visit_operand(value)
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            if let Some(destination) = destination {
                visitor.visit_place(destination)?;
            }
            visitor.visit_callee(callee)?;
            for arg in args {
                visitor.visit_operand(arg)?;
            }
            visitor.visit_place(error_place)
        }
        MirTerminatorKind::Branch { condition, .. } => visitor.visit_operand(condition),
        MirTerminatorKind::Switch { value, .. } => visitor.visit_operand(value),
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => Ok(()),
    }
}

/// Visit a computation's inputs without revisiting its result ID or calling `visit_value`.
///
/// Operand and unary values visit their operand; closures visit the environment;
/// tensor-extent reads visit the tensor; binary values visit left then right; option
/// values delegate to `visit_option_op`. Result types and operation metadata are leaves.
pub fn walk_value<V: MirVisitor>(visitor: &mut V, value: &MirValue) {
    match &value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            visitor.visit_operand(operand);
        }
        MirValueKind::Closure(closure) => visitor.visit_operand(&closure.environment),
        MirValueKind::TensorExtent { tensor, .. } => visitor.visit_operand(tensor),
        MirValueKind::Binary { lhs, rhs, .. } => {
            visitor.visit_operand(lhs);
            visitor.visit_operand(rhs);
        }
        MirValueKind::Option(op) => visitor.visit_option_op(op),
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_value`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_value<V: FallibleMirVisitor>(
    visitor: &mut V,
    value: &MirValue,
) -> Result<(), V::Error> {
    match &value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            visitor.visit_operand(operand)
        }
        MirValueKind::Closure(closure) => visitor.visit_operand(&closure.environment),
        MirValueKind::TensorExtent { tensor, .. } => visitor.visit_operand(tensor),
        MirValueKind::Binary { lhs, rhs, .. } => {
            visitor.visit_operand(lhs)?;
            visitor.visit_operand(rhs)
        }
        MirValueKind::Option(op) => visitor.visit_option_op(op),
    }
}

/// Descend into a place operand only, without calling `visit_operand` on the root.
///
/// Temp IDs, value references, and constants are leaves. In particular, a value-ID use
/// does not revisit its defining assignment, and a constant's payload is not traversed.
pub fn walk_operand<V: MirVisitor>(visitor: &mut V, operand: &MirOperand) {
    if let MirOperand::Place(place) = operand {
        visitor.visit_place(place);
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_operand`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_operand<V: FallibleMirVisitor>(
    visitor: &mut V,
    operand: &MirOperand,
) -> Result<(), V::Error> {
    if let MirOperand::Place(place) = operand {
        visitor.visit_place(place)?;
    }
    Ok(())
}

/// Visit index operands in projection-vector order, without calling the root place hook.
///
/// Both `Index` and `ProvenIndex` carry an operand: a proof of index validity does not
/// remove that dependency. The base ID and all non-index projections have no children.
/// Nested place operands recurse structurally, not through the storage they designate.
pub fn walk_place<V: MirVisitor>(visitor: &mut V, place: &MirPlace) {
    for projection in &place.projections {
        if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection {
            visitor.visit_operand(index);
        }
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_place`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_place<V: FallibleMirVisitor>(
    visitor: &mut V,
    place: &MirPlace,
) -> Result<(), V::Error> {
    for projection in &place.projections {
        if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection {
            visitor.visit_operand(index)?;
        }
    }
    Ok(())
}

/// Visit a closure environment or value-callee operand without calling `visit_callee`.
///
/// Direct function and definition callees contain identity only and are leaves here;
/// no lookup, signature traversal, or call-graph recursion takes place.
pub fn walk_callee<V: MirVisitor>(visitor: &mut V, callee: &MirCallee) {
    match callee {
        MirCallee::Closure(closure) => visitor.visit_operand(&closure.environment),
        MirCallee::Value(value) => visitor.visit_operand(value),
        MirCallee::Function(_) | MirCallee::Definition { .. } => {}
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_callee`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_callee<V: FallibleMirVisitor>(
    visitor: &mut V,
    callee: &MirCallee,
) -> Result<(), V::Error> {
    match callee {
        MirCallee::Closure(closure) => visitor.visit_operand(&closure.environment)?,
        MirCallee::Value(value) => visitor.visit_operand(value)?,
        MirCallee::Function(_) | MirCallee::Definition { .. } => {}
    }
    Ok(())
}

/// Visit arguments, then conversion recovery and struct-default operands, if any.
///
/// Does not call `visit_runtime_call` on the root. Arguments retain vector order;
/// conversion defaults retain outer-vector order then field-vector order. `None`
/// recovery and empty default vectors contribute no hooks. Other intrinsic metadata,
/// conversion parameters, store-site facts, and types are not traversed.
pub fn walk_runtime_call<V: MirVisitor>(visitor: &mut V, call: &MirRuntimeCall) {
    for arg in &call.args {
        visitor.visit_operand(arg);
    }
    // Conversion-owned fallbacks live outside `args`, but still expose dependencies
    // to read analyses and capability probes even when execution will not select them.
    if let MirIntrinsic::Convert(conversion) = &call.intrinsic {
        if let Some(recovery) = &conversion.recovery {
            visitor.visit_operand(recovery);
        }
        for defaults in &conversion.struct_defaults {
            for field in &defaults.fields {
                visitor.visit_operand(&field.value);
            }
        }
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_runtime_call`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_runtime_call<V: FallibleMirVisitor>(
    visitor: &mut V,
    call: &MirRuntimeCall,
) -> Result<(), V::Error> {
    for arg in &call.args {
        visitor.visit_operand(arg)?;
    }
    if let MirIntrinsic::Convert(conversion) = &call.intrinsic {
        if let Some(recovery) = &conversion.recovery {
            visitor.visit_operand(recovery)?;
        }
        for defaults in &conversion.struct_defaults {
            for field in &defaults.fields {
                visitor.visit_operand(&field.value)?;
            }
        }
    }
    Ok(())
}

/// Visit aggregate field operands without calling `visit_aggregate` on the root.
///
/// Ordered fields visit ordinary and spread operands alike; named fields visit values
/// only; keyed fields visit each key before its value. All retain field-vector order,
/// and an empty vector produces no hooks. Names, kind, and type are not traversed.
pub fn walk_aggregate<V: MirVisitor>(visitor: &mut V, aggregate: &MirAggregate) {
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(value) | MirAggregateItem::Spread(value) => {
                        visitor.visit_operand(value);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                visitor.visit_operand(&item.value);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                visitor.visit_operand(&item.key);
                visitor.visit_operand(&item.value);
            }
        }
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_aggregate`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_aggregate<V: FallibleMirVisitor>(
    visitor: &mut V,
    aggregate: &MirAggregate,
) -> Result<(), V::Error> {
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(value) | MirAggregateItem::Spread(value) => {
                        visitor.visit_operand(value)?;
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                visitor.visit_operand(&item.value)?;
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                visitor.visit_operand(&item.key)?;
                visitor.visit_operand(&item.value)?;
            }
        }
    }
    Ok(())
}

/// Visit an option operation's stored inputs without calling its root hook.
///
/// `None` has no children; single-input operations visit that operand. Coalescing
/// visits value then fallback regardless of runtime selection. Chaining visits base
/// then link. The walk neither unwraps a value nor executes or checks the operation.
pub fn walk_option_op<V: MirVisitor>(visitor: &mut V, op: &MirOptionOp) {
    match op {
        MirOptionOp::None => {}
        MirOptionOp::Some(value)
        | MirOptionOp::IsNil(value)
        | MirOptionOp::IsNotNil(value)
        | MirOptionOp::Unwrap { value, .. } => visitor.visit_operand(value),
        MirOptionOp::Coalesce { value, fallback } => {
            // This is a dependency scan, not a lazy evaluation of the option: neither
            // alternative may disappear merely because a visitor sees the other first.
            visitor.visit_operand(value);
            visitor.visit_operand(fallback);
        }
        MirOptionOp::Chain { base, link } => {
            visitor.visit_operand(base);
            visitor.visit_option_chain_link(link);
        }
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_option_op`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_option_op<V: FallibleMirVisitor>(
    visitor: &mut V,
    op: &MirOptionOp,
) -> Result<(), V::Error> {
    match op {
        MirOptionOp::None => Ok(()),
        MirOptionOp::Some(value)
        | MirOptionOp::IsNil(value)
        | MirOptionOp::IsNotNil(value)
        | MirOptionOp::Unwrap { value, .. } => visitor.visit_operand(value),
        MirOptionOp::Coalesce { value, fallback } => {
            visitor.visit_operand(value)?;
            visitor.visit_operand(fallback)
        }
        MirOptionOp::Chain { base, link } => {
            visitor.visit_operand(base)?;
            visitor.visit_option_chain_link(link)
        }
    }
}

/// Visit a chain link's index or callee and arguments, without calling its root hook.
///
/// Call links visit the callee before arguments in vector order. Field and variant-field
/// links contain selectors only and contribute no hooks; referenced fields are not resolved.
pub fn walk_option_chain_link<V: MirVisitor>(visitor: &mut V, link: &MirOptionChainLink) {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
        MirOptionChainLink::Index(index) => visitor.visit_operand(index),
        MirOptionChainLink::Call { callee, args } => {
            visitor.visit_callee(callee);
            for arg in args {
                visitor.visit_operand(arg);
            }
        }
    }
}

/// Fallibly visit the same children, in the same order, as [`walk_option_chain_link`].
///
/// Calls child hooks rather than the root hook; see the infallible walker for leaf,
/// optional-field, and ordering rules. Successful earlier hooks are not rolled back.
///
/// # Errors
///
/// Returns the first child hook's `V::Error` unchanged and skips later children.
/// The walker introduces no errors of its own; no children means `Ok(())`.
pub fn try_walk_option_chain_link<V: FallibleMirVisitor>(
    visitor: &mut V,
    link: &MirOptionChainLink,
) -> Result<(), V::Error> {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => Ok(()),
        MirOptionChainLink::Index(index) => visitor.visit_operand(index),
        MirOptionChainLink::Call { callee, args } => {
            visitor.visit_callee(callee)?;
            for arg in args {
                visitor.visit_operand(arg)?;
            }
            Ok(())
        }
    }
}

/// Copy the explicit CFG successors of one block, including conversion failure edges.
///
/// Runtime conversion statements with `recovery_block` contribute exceptional successors before
/// the block terminator's ordinary successors. This is the canonical block-level CFG view used by
/// validation and graph analyses; execution still selects a conversion failure edge only when the
/// conversion fails.
#[must_use]
pub fn block_successors(block: &MirBlock) -> Vec<MirBlockId> {
    let mut successors = Vec::new();
    for statement in &block.statements {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
            && let MirIntrinsic::Convert(conversion) = &call.intrinsic
            && let Some(target) = conversion.recovery_block
        {
            successors.push(target);
        }
    }
    successors.extend(terminator_successors(&block.terminator.kind));
    successors
}

/// Copy a terminator's explicit CFG successor IDs into a new vector.
///
/// `Goto` contributes its target; `TryCall` contributes success then error; a branch
/// contributes its true target then its false target; a switch contributes cases in vector
/// order then default. Conversion failure successors live on their statement and are included
/// by [`block_successors`].
/// Even a switch without cases has its default successor. Returns (including alternate
/// error and thread returns) and `Unreachable` produce an empty vector.
///
/// IDs belong to the containing function, not to block-vector positions. Targets are
/// neither resolved nor checked for existence. Repeated IDs are retained, and constant
/// branch conditions or switch discriminants do not prune edges. This lists one node's
/// syntactic edges, not reachable blocks: callers own lookup, deduplication, and loop
/// handling. Use [`crate::validate`] to establish CFG validity before relying on it.
#[must_use]
pub fn terminator_successors(kind: &MirTerminatorKind) -> Vec<MirBlockId> {
    match kind {
        MirTerminatorKind::TryCall {
            ok_block,
            error_block,
            ..
        } => vec![*ok_block, *error_block],
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::Switch { cases, default, .. } => {
            let mut successors = cases.iter().map(|case| case.target).collect::<Vec<_>>();
            successors.push(*default);
            successors
        }
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Unreachable => Vec::new(),
    }
}
