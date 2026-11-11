//! Eligibility scopes and device blocks: markers, scope exits, error cleanup, and
//! post-statement delivery.

use super::{
    DeviceBlockContext, EligibilityScopeContext, FunctionBuilder, HirBlock, MirBlockId, MirIntrinsic, MirOperand,
    MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType, Primitive,
    Span,
};

impl FunctionBuilder<'_> {
    /// Record permission to select proved device variants within an authored host region.
    ///
    /// This is independent of fault delivery and of whether the function is failable.
    /// Device-form lowering and unmarked blocks return `false` without changing state.
    /// Otherwise emit `Enter`, save the breakable depth and monotonic capture order,
    /// and return `true`. The caller must pass that flag to `close_eligibility_scope`
    /// after visiting the region, even if its current path has terminated.
    pub(super) fn open_eligibility_scope(&mut self, block: &HirBlock, span: Span) -> bool {
        if self.is_device_lowering()
            || !block
                .breakable
                .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region)
        {
            return false;
        }
        self.emit_eligibility_marker(radix_mir::MirEligibilityScopeOp::Enter, span);
        self.eligibility_scopes
            .push(EligibilityScopeContext { breakables_len: self.breakables.len(), capture_depth: self.capture_depth });
        true
    }

    /// Balance one successful eligibility open, restoring only the lexical stack.
    /// `opened == false` is a no-op. An open fallthrough also emits `Exit`; sealed
    /// paths rely on their edge cleanup. The flag must belong to the matching open,
    /// since the stack pop itself does not verify scope identity.
    pub(super) fn close_eligibility_scope(&mut self, opened: bool, span: Span) {
        if opened {
            self.eligibility_scopes.pop();
            if self.current_is_open() {
                self.emit_eligibility_marker(radix_mir::MirEligibilityScopeOp::Exit, span);
            }
        }
    }

    /// Emit a zero-argument, unit-result permission marker on the current frontier.
    /// This represents runtime state changes only; it does not alter lexical stacks
    /// or select a device backend during lowering. A sealed frontier records an error.
    pub(super) fn emit_eligibility_marker(&mut self, op: radix_mir::MirEligibilityScopeOp, span: Span) {
        let unit = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        self.runtime_call_to_place(None, MirIntrinsic::EligibilityScope(op), Vec::new(), unit, span);
    }

    /// Emit `count` permission exits for one edge, retaining lexical records for siblings.
    /// Zero is a no-op; callers derive the count from active contexts rather than
    /// assuming resource, handler, or device-region depths share this namespace.
    pub(super) fn emit_eligibility_exits(&mut self, count: usize, span: Span) {
        for _ in 0..count {
            self.emit_eligibility_marker(radix_mir::MirEligibilityScopeOp::Exit, span);
        }
    }

    /// Restore permission for scopes left by a break, continue, or captured-term edge.
    ///
    /// `breakables_len` is the destination breakable stack depth, including the target
    /// context, not a block ID or resource depth. Exit the innermost suffix opened at
    /// or inside that depth; zero exits all active permission scopes. The caller must
    /// provide an open frontier and emit the control edge afterward. Lexical records
    /// remain intact, and a depth beyond all active scopes emits nothing.
    pub(in crate::lower) fn emit_eligibility_exits_to(&mut self, breakables_len: usize, span: Span) {
        let count = self
            .eligibility_scopes
            .iter()
            .rev()
            .take_while(|scope| scope.breakables_len >= breakables_len)
            .count();
        self.emit_eligibility_exits(count, span);
    }

    /// Count permission scopes crossed by an error edge to a known handler or trap.
    /// Compare monotonic capture order, not handler/trap stack lengths: a permission
    /// scope opened before the target capture remains active within that capture's
    /// continuation. Unknown targets need no capture cleanup and return zero.
    /// Lexical contexts remain intact while sibling CFG arms are lowered.
    pub(super) fn eligibility_capture_exits(&self, target: MirBlockId) -> usize {
        let depth = self
            .handlers
            .iter()
            .find(|handler| handler.error_block == target)
            .map(|handler| handler.depth)
            .or_else(|| {
                self.traps
                    .iter()
                    .find(|trap| trap.join_block == target)
                    .map(|trap| trap.depth)
            });
        depth.map_or(0, |depth| {
            self.eligibility_scopes
                .iter()
                .rev()
                .take_while(|scope| scope.capture_depth >= depth)
                .count()
        })
    }

    /// Attach permission restoration to a terminator before it seals the current block.
    ///
    /// Called by `terminate_current` with an open frontier. Returns retain their
    /// payloads but first emit exits for all active scopes; gotos emit only the
    /// exits crossing a known capture boundary. Other ordinary edges are unchanged.
    /// A `TryCall` gets a fresh cleanup block on its error edge only, leaving normal
    /// execution inside the region. Break/continue cleanup is supplied separately by
    /// their callers because those targets are not capture boundaries.
    ///
    /// This mutates statements/blocks and may rewrite the returned error target,
    /// but never pops lexical permission records. It neither releases resources
    /// nor emits device fault-delivery markers; those have separate ownership.
    pub(in crate::lower) fn with_eligibility_error_cleanup(
        &mut self,
        mut kind: MirTerminatorKind,
        span: Span,
    ) -> MirTerminatorKind {
        match &mut kind {
            MirTerminatorKind::Return(_) | MirTerminatorKind::ReturnError(_) => {
                self.emit_eligibility_exits(self.eligibility_scopes.len(), span);
            }
            MirTerminatorKind::Goto(target) => {
                self.emit_eligibility_exits(self.eligibility_capture_exits(*target), span);
            }
            MirTerminatorKind::TryCall { error_block, .. } => {
                let count = self.eligibility_capture_exits(*error_block);
                if count > 0 {
                    let target = *error_block;
                    // Exits belong only to the failing edge. Emitting them before TryCall would
                    // also revoke permission on its normal continuation.
                    let cleanup = self.fresh_block(span);
                    let unit = MirType::semantic(self.types.primitive(Primitive::Vacuum));
                    let block = self.block_mut(cleanup);
                    block.statements.extend((0..count).map(|_| MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::EligibilityScope(radix_mir::MirEligibilityScopeOp::Exit),
                                args: Vec::new(),
                                return_ty: unit,
                            },
                        },
                        span,
                    }));
                    // A raw terminator prevents recursively cleaning this
                    // already restored edge a second time.
                    block.terminator = Some(MirTerminator { kind: MirTerminatorKind::Goto(target), span });
                    *error_block = cleanup;
                }
            }
            _ => {}
        }
        kind
    }

    /// Emit one device fault-delivery marker as a destination-less unit runtime call.
    /// `args` must match `op` (entry carries an error place; exits/delivery carry none).
    /// Requires an open frontier. This does not update `device_blocks` or check the
    /// fault-delivery option: its caller owns those decisions; append errors accumulate.
    pub(in crate::lower) fn emit_device_marker(
        &mut self,
        op: radix_mir::MirDeviceBlockOp,
        args: Vec<MirOperand>,
        span: Span,
    ) {
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        self.runtime_call_to_place(None, MirIntrinsic::DeviceBlock(op), args, vacuum, span);
    }

    /// When fault delivery is enabled, enter a handled region and remember loop depth.
    /// `omnia` controls deferred delivery; `error_place` receives runtime faults.
    pub(super) fn open_device_block(&mut self, omnia: bool, handler: MirBlockId, error_place: MirPlace, span: Span) {
        if !self.context.fault_delivery {
            return;
        }
        self.emit_device_marker(
            radix_mir::MirDeviceBlockOp::Enter { omnia, handler },
            vec![MirOperand::Place(error_place)],
            span,
        );
        self.device_blocks
            .push(DeviceBlockContext { breakables_len: self.breakables.len(), omnia });
    }

    /// Pop one device-region context, emitting normal exit only on an open path.
    /// Terminated paths must already have emitted their own exit markers.
    pub(super) fn close_device_block(&mut self, span: Span) {
        if self.device_blocks.pop().is_some() && self.current_is_open() {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: false }, Vec::new(), span);
        }
    }

    /// Mark an error-selected handler entry when fault delivery is enabled.
    pub(super) fn emit_device_handler_exit(&mut self, span: Span) {
        if self.context.fault_delivery {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: true }, Vec::new(), span);
        }
    }

    /// Emit innermost-first exits for regions left by a break/continue/return edge.
    /// `breakables_len` is the target context depth; zero leaves every tracked region.
    /// The lexical stack is not popped, because sibling paths still need its contexts.
    pub(in crate::lower) fn emit_device_exits_to(&mut self, breakables_len: usize, span: Span) {
        let leaving = self
            .device_blocks
            .iter()
            .rev()
            .take_while(|block| block.breakables_len >= breakables_len)
            .count();
        for _ in 0..leaving {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: false }, Vec::new(), span);
        }
    }

    /// Emit a nonsynchronizing delivery check on an open innermost `omnia` path.
    /// No enclosing deferred region or a sealed current block makes this a no-op.
    pub(in crate::lower) fn deliver_after_statement(&mut self, span: Span) {
        if self.device_blocks.last().is_some_and(|block| block.omnia) && self.current_is_open() {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Deliver { sync: false }, Vec::new(), span);
        }
    }
}
