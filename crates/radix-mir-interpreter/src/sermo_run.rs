//! Interpreter execution methods over the `sermo` carriers (see `radix_mir_values::sermo`).

use super::{CallOutcome, Host, MirBlockId, MirFunctionId, Runner, RunnerError, Value, write_slot};
use crate::cursor::{GeneratorCursor, GeneratorStep};
use crate::sermo::*;
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir_values::MissingFieldPolicy;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::Type;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

impl<H: Host + ?Sized> Runner<'_, H> {
    /// `tuus.accipe()`: the next inbound content frame, or `none` at the terminal, including
    /// error/cancel terminals. Those terminals remain in the conversation; this receive API does
    /// not itself turn them into conversion failures. Frame metadata and underlying
    /// routing/generator failures propagate as runner errors.
    pub(crate) fn sermo_receive(
        &mut self,
        frame: DefId,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        Ok(self
            .sermo_frame_next(frame, sermo, span)?
            .unwrap_or(Value::Nil))
    }

    /// Receive one content item wrapped using the context's `frame` struct metadata. `None` means
    /// inbound terminal, not a nil payload. The item is consumed before wrapping, so malformed
    /// frame metadata can return an error after advancing the stream.
    pub(crate) fn sermo_frame_next(
        &mut self,
        frame: DefId,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let Some(data) = self.sermo_next(sermo, span)? else {
            return Ok(None);
        };
        self.sermo_frame(frame, sermo, data, span).map(Some)
    }

    /// A received content frame: every declared `scrinium` field is present.
    ///
    /// WHY: the runner models a conversation's id and route and nothing per frame. `call` is the
    /// route, `parent_id` the conversation id, `status` is `item`. The runner has no frame id,
    /// clock, source label or trace, so `id`, `created_ms`, `from` and `trace` are `none` (their
    /// `sponte` absence), not invented values. `frame` must identify the declared frame struct in
    /// the same context; the status enum must have its item variant at position one. Missing
    /// struct/status metadata, a nonenum status or unknown field names return an internal error
    /// rather than constructing placeholder fields. Only fields in the supplied schema are built;
    /// omitted standard fields are not detected here.
    pub(crate) fn sermo_frame(
        &self,
        frame: DefId,
        sermo: &Rc<RefCell<SermoValue>>,
        data: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        const STATUS_ITEM: usize = 1;
        let declared = self
            .context
            .struct_fields
            .get(&frame)
            .ok_or_else(|| RunnerError::internal(span, "scrinium fields missing"))?;
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let conversation = conversation.borrow();
        let mut data = Some(data);
        let mut fields = FxHashMap::default();
        for (&symbol, ty) in declared {
            let value = match self.interner.resolve(symbol) {
                "id" | "created_ms" | "from" | "trace" => Value::Nil,
                "parent_id" => Value::Str(conversation.id.to_string().into()),
                "call" => Value::Str(conversation.route.clone().into()),
                "data" => data.take().unwrap_or(Value::Nil),
                "status" => {
                    let Type::Enum(status) = self.types.get(ty.semantic_id()) else {
                        return Err(RunnerError::internal(
                            span,
                            "scrinium status is not an enum",
                        ));
                    };
                    let variant = self.status_variant_at(*status, STATUS_ITEM, span)?;
                    Value::EnumVariant(variant, Rc::new(RefCell::new(FxHashMap::default())))
                }
                _ => return Err(RunnerError::internal(span, "unknown scrinium field")),
            };
            fields.insert(symbol, value);
        }
        Ok(Value::Struct(frame, Rc::new(RefCell::new(fields))))
    }

    /// Allocate a whole-view conversation and resolve its static handler, if any. Starts only a
    /// zero-parameter static handler immediately; other routing is deferred. IDs are runner-local
    /// and opening takes one router slot. Resolution/startup errors propagate; dropping a partially
    /// opened record returns its slot through the normal final-reference path.
    pub(crate) fn sermo_open(&mut self, route: String, span: Span) -> Result<Value, RunnerError> {
        let handler = match self.context.ad_routes.get(&route) {
            Some(def) => Some(self.resolve_definition(*def, span)?),
            None => None,
        };
        self.next_conversation_id += 1;
        self.conversation_slots.take();
        let sermo = Rc::new(RefCell::new(SermoValue {
            view: SermoView::Whole,
            conversation: Rc::new(RefCell::new(Conversation {
                id: self.next_conversation_id,
                route,
                opener: Value::Nil,
                handler,
                tier: None,
                queue: VecDeque::new(),
                producer_terminal: None,
                task: None,
                incoming_terminal: None,
                meus_closed: false,
                outgoing: VecDeque::new(),
                slots: Rc::clone(&self.conversation_slots),
                released: false,
                closed: false,
                close_error: None,
                resource_lease: None,
            })),
        }));
        // A zero-parameter static handler has all its inputs at open. Opener-taking handlers must
        // wait for setup; other routes remain deferred until consumption requests an answer.
        if let Some(handler) = handler
            && self.function_by_id(handler, span)?.params.is_empty()
        {
            self.sermo_start(&sermo, span)?;
        }
        Ok(Value::Conversation(sermo))
    }

    /// Retain the opener and start a static handler if this route has one. Other tiers remain lazy.
    /// Callers must set the opener before consuming and must not use this as a restart API: an
    /// already selected tier is not executed again. Startup errors propagate.
    pub(crate) fn sermo_set_opener(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        opener: Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let handler = {
            let mut conversation = conversation.borrow_mut();
            conversation.opener = opener;
            conversation.handler
        };
        if handler.is_some() {
            self.sermo_start(sermo, span)?;
        }
        Ok(())
    }

    /// Select and start the answering tier once: static table, built-ins, host, then error
    /// terminal. A selected tier is a no-op on later calls. `tier` is the sole startup guard:
    /// releasing or closing an unstarted conversation does not select a tier. Flushes deferred
    /// device work before crossing the effect boundary, deep-copies the opener and records
    /// terminal/task/lease state together. Runner failures propagate; handler alternate exits and
    /// host error replies are terminal data. Deep copy follows `Value::deep_copy`: supported
    /// containers are copied, but opaque handles retain identity.
    fn sermo_start(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<(), RunnerError> {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let (route, opener, handler, outgoing) = {
            let mut conversation = conversation.borrow_mut();
            if conversation.tier.is_some() {
                return Ok(());
            }
            let outgoing = if conversation.route == ECHO_ROUTE {
                conversation.outgoing.drain(..).collect()
            } else {
                Vec::new()
            };
            (
                conversation.route.clone(),
                conversation.opener.deep_copy(),
                conversation.handler,
                outgoing,
            )
        };
        let cleanup_opener = opener.clone();
        // The `ad` effect boundary is a delivery point for deferred device work.
        self.flush_dispatcher()?;
        let (tier, items, terminal, task) = if let Some(handler) = handler {
            let (items, terminal, task) = self.start_static_handler(handler, opener, span)?;
            (SermoTier::Static, items, terminal, task)
        } else if route == ECHO_ROUTE {
            let mut items = Vec::with_capacity(1 + outgoing.len());
            items.push(opener);
            items.extend(outgoing);
            (SermoTier::Builtin, items, Some(SermoTerminal::Done), None)
        } else if let Some(reply) = self.host.sermo_route(&route, &opener, span) {
            match reply {
                Ok(items) => {
                    let cleanup = db_resource_cleanup(
                        &route,
                        &cleanup_opener,
                        items.first().and_then(|value| match value {
                            Value::Int(identity) => Some(*identity),
                            _ => None,
                        }),
                    );
                    let mut conversation = conversation.borrow_mut();
                    conversation.tier = Some(SermoTier::Host);
                    conversation.queue.extend(items);
                    conversation.producer_terminal = Some(SermoTerminal::Done);
                    conversation.resource_lease = cleanup;
                    conversation.release_if_complete();
                    return Ok(());
                }
                Err(data) => (
                    SermoTier::Host,
                    Vec::new(),
                    Some(SermoTerminal::Error(data)),
                    None,
                ),
            }
        } else {
            (
                SermoTier::Unrouted,
                Vec::new(),
                Some(SermoTerminal::Error(Value::Str(
                    format!("unsupported ad route {route}").into(),
                ))),
                None,
            )
        };
        let mut conversation = conversation.borrow_mut();
        conversation.tier = Some(tier);
        conversation.queue.extend(items);
        conversation.producer_terminal = terminal;
        conversation.task = task;
        conversation.resource_lease = db_resource_cleanup(
            &route,
            &cleanup_opener,
            conversation.queue.front().and_then(|value| match value {
                Value::Int(identity) => Some(*identity),
                _ => None,
            }),
        );
        conversation.release_if_complete();
        Ok(())
    }

    /// Run a tier-1 handler: a plain handler to completion, a cursor handler as a suspended
    /// generator. Returns queued items, the producer terminal (when already known) and the live
    /// task (`None` for a completed handler). Accepts zero or one opener parameter, dynamically
    /// extracting the latter with the `Valor` missing-field policy. Extraction failures become text
    /// error terminals; too many parameters, kernel refusal/dispatch failures and execution faults
    /// return `RunnerError`. A normal unit result queues no content, and other results/alternate
    /// exits cross as deep copies.
    #[allow(clippy::type_complexity)]
    fn start_static_handler(
        &mut self,
        handler: MirFunctionId,
        opener: Value,
        span: Span,
    ) -> Result<(Vec<Value>, Option<SermoTerminal>, Option<GeneratorCursor>), RunnerError> {
        self.refuse_kernel_execution(handler, span)?;
        let function = self.function_by_id(handler, span)?;
        let is_generator = function.is_generator;
        let params = function
            .params
            .iter()
            .map(|param| (param.local, param.ty.semantic_id()))
            .collect::<Vec<_>>();
        let mut locals = Vec::with_capacity(params.len());
        if let [(local, ty)] = params.as_slice() {
            match self.extract_dynamic_value_for_type(
                opener,
                *ty,
                &[],
                span,
                MissingFieldPolicy::Zero,
            ) {
                Ok(argument) => locals.push((*local, argument)),
                Err(error) => {
                    return Ok((
                        Vec::new(),
                        Some(SermoTerminal::Error(Value::Str(error.message.into()))),
                        None,
                    ));
                }
            }
        } else if !params.is_empty() {
            return Err(RunnerError::internal(
                span,
                "ad handler takes at most one opener",
            ));
        }

        let evaluated = locals
            .iter()
            .map(|(_, value)| value.clone())
            .collect::<Vec<_>>();
        let dispatched = self.dispatches_kernel(handler, &evaluated, span)?;
        if dispatched {
            if let Some(CallOutcome::Err(error)) =
                self.run_kernel_prelaunch(handler, &evaluated, span)?
            {
                return Ok((
                    Vec::new(),
                    Some(SermoTerminal::Error(error.deep_copy())),
                    None,
                ));
            }
            let mut args = locals
                .into_iter()
                .map(|(_, value)| value)
                .collect::<Vec<_>>();
            return match self.dispatch_kernel_call(handler, &mut args, span)? {
                Value::Unit => Ok((Vec::new(), Some(SermoTerminal::Done), None)),
                reply => Ok((vec![reply.deep_copy()], Some(SermoTerminal::Done), None)),
            };
        }
        if is_generator {
            let mut frame = self.new_frame(handler, MirBlockId(0));
            frame.is_generator = true;
            frame.eligibility = crate::eligibility::EligibilityPermission::default();
            for (local, value) in locals {
                write_slot(&mut frame.locals, local.0 as usize, value, span, "local")?;
            }
            return Ok((
                Vec::new(),
                None,
                Some(GeneratorCursor::new(Box::new(frame))),
            ));
        }
        match self.call_with_locals(handler, locals)? {
            CallOutcome::Ok(Value::Unit) => Ok((Vec::new(), Some(SermoTerminal::Done), None)),
            CallOutcome::Ok(reply) => {
                Ok((vec![reply.deep_copy()], Some(SermoTerminal::Done), None))
            }
            CallOutcome::Err(error) => Ok((
                Vec::new(),
                Some(SermoTerminal::Error(error.deep_copy())),
                None,
            )),
        }
    }

    /// Run a noncursor handler synchronously with its parameter locals already bound. Entry is
    /// block zero; supplied local IDs must belong to that function. Stops at the saved caller depth
    /// and removes remaining callee frames after a failure. Internal execution errors return `Err`;
    /// a handler alternate exit remains `CallOutcome::Err`, distinct from that channel. A missing
    /// normal return payload becomes unit.
    pub(crate) fn call_with_locals(
        &mut self,
        function: MirFunctionId,
        locals: Vec<(radix_mir::MirLocalId, Value)>,
    ) -> Result<CallOutcome, RunnerError> {
        let depth = self.frames.len();
        self.return_value = None;
        self.return_error = None;
        let mut frame = self.new_frame(function, MirBlockId(0));
        for (local, value) in locals {
            write_slot(
                &mut frame.locals,
                local.0 as usize,
                value,
                Span::default(),
                "local",
            )?;
        }
        self.resume_frame(frame);
        self.run_until_depth(depth);
        let error = self.errors.pop();
        while self.frames.len() > depth {
            self.pop_frame();
        }
        if let Some(error) = error {
            return Err(error);
        }
        if let Some(error) = self.return_error.take() {
            return Ok(CallOutcome::Err(error));
        }
        Ok(CallOutcome::Ok(
            self.return_value.take().unwrap_or(Value::Unit),
        ))
    }

    /// Next inbound content item, or `None` once the inbound terminal is reached. Resumes a live
    /// cursor handler only when the queue is empty. Error/cancel terminals are recorded in
    /// `incoming_terminal` and return `None` rather than a conversion error; actual
    /// routing/execution faults propagate. No mutable conversation borrow is held while running a
    /// generator, because resumed MIR may itself manipulate conversation state.
    pub(crate) fn sermo_next(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        self.sermo_start(sermo, span)?;
        let conversation = Rc::clone(&sermo.borrow().conversation);
        loop {
            let task = {
                let mut state = conversation.borrow_mut();
                if state.incoming_terminal.is_some() {
                    return Ok(None);
                }
                if let Some(item) = state.queue.pop_front() {
                    return Ok(Some(item));
                }
                if let Some(terminal) = state.producer_terminal.take() {
                    state.finish_inbound(terminal);
                    return Ok(None);
                }
                state.task.clone()
            };
            let Some(task) = task else {
                conversation
                    .borrow_mut()
                    .finish_inbound(SermoTerminal::Done);
                return Ok(None);
            };
            // Resume outside the state borrow: handler execution can re-enter the interpreter. Copy
            // yielded payloads before crossing to the consumer; opaque handles retain their
            // identity.
            let terminal = match self.generator_resume(&task, span)? {
                GeneratorStep::Yield(item) => return Ok(Some(item.deep_copy())),
                GeneratorStep::Return => SermoTerminal::Done,
                GeneratorStep::Raise(error) => SermoTerminal::Error(error.deep_copy()),
            };
            let mut state = conversation.borrow_mut();
            state.task = None;
            state.producer_terminal = Some(terminal);
            state.release_if_complete();
        }
    }

    /// Materialize the whole inbound stream (`↦ T`): every content item until the terminal. Normal
    /// completion can return an empty vector. An `error` or `cancel` terminal fails conversion and
    /// discards the locally collected items; an unrouted error is unsupported. Leaf faults retain
    /// kind/path facts, and recognized database facts gain `db_` argument prefixes.
    /// Routing/generator faults propagate directly rather than being recast as conversion errors.
    pub(crate) fn sermo_items(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let mut items = Vec::new();
        while let Some(item) = self.sermo_next(sermo, span)? {
            items.push(item);
        }
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let conversation = conversation.borrow();
        match (&conversation.incoming_terminal, conversation.tier) {
            (Some(SermoTerminal::Done) | None, _) => Ok(items),
            (Some(SermoTerminal::Error(_)), Some(SermoTier::Unrouted)) => {
                Err(RunnerError::not_yet(
                    span,
                    &format!(
                        "channel route {} before runner provider runtime",
                        conversation.route
                    ),
                ))
            }
            // WHY: a leaf failure crosses as its kind and path facts, never as platform text; the
            // message is those two facts joined. The issue identity stays the stable conversion
            // issue: it must not vary with the kind or the path.
            (Some(SermoTerminal::Error(data)), _) => {
                let mut error =
                    RunnerError::conversion(span, trap_text::SERMO_REPLY_CONVERSION_FAILED);
                match leaf_error_facts(data) {
                    Some((kind, path)) => {
                        error.message = fault_message(&kind, &path);
                        error.args.push(("fault_kind".to_owned(), kind));
                        error.args.push(("fault_path".to_owned(), path));
                    }
                    None => error.message = error_text(data),
                }
                if let Some(facts) = database_error_facts(data) {
                    for (key, value) in facts {
                        error.args.push((format!("db_{key}"), value));
                    }
                }
                Err(error)
            }
            (Some(SermoTerminal::Cancel), _) => Err(RunnerError::conversion(
                span,
                trap_text::SERMO_REPLY_CONVERSION_FAILED,
            )),
        }
    }

    /// Single-value materialization (`↦ valor` and scalars): the first content item, or `nihil`
    /// when the stream carried none. This drains the entire stream before choosing the first item,
    /// so later effects and terminal errors are still observed; it is not a one-item receive or
    /// early-cancellation operation.
    pub(crate) fn sermo_first_item(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        Ok(self
            .sermo_items(sermo, span)?
            .into_iter()
            .next()
            .unwrap_or(Value::Nil))
    }

    /// Enqueue an outbound frame on the shared conversation while the send half is open;
    /// error with `SERMO_SEND_HALF_CLOSED` after outbound finish. For `runtime:echo`, queued
    /// frames follow the opener in FIFO order on receive.
    #[allow(clippy::unused_self)] // a Runner method like its sermo_* siblings
    pub(crate) fn sermo_send(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        item: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let mut state = conversation.borrow_mut();
        if state.meus_closed {
            return Err(RunnerError::internal(
                span,
                trap_text::SERMO_SEND_HALF_CLOSED,
            ));
        }
        let copied = item.deep_copy();
        if state.route == ECHO_ROUTE && state.tier.is_some() && state.incoming_terminal.is_none() {
            state.queue.push_back(copied);
        } else {
            state.outgoing.push_back(copied);
        }
        Ok(Value::Unit)
    }

    /// Return unit for flush while outbound direction is open; error after outbound finish.
    /// Outbound frames are queued eagerly by `sermo_send`, so flushing an open direction is an
    /// identity operation. Flush neither starts routing nor changes the view/terminal state.
    pub(crate) fn sermo_flush(
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if sermo.borrow().conversation.borrow().meus_closed {
            return Err(RunnerError::internal(
                span,
                "channel flush after closed send half",
            ));
        }
        Ok(Value::Unit)
    }

    /// `fini` on a view. Outbound: close the direction. Inbound: a live cursor handler is
    /// cancelled; otherwise use the pending producer terminal (defaulting to done). Inbound/whole
    /// finish starts lazy routing, discards all unread items and releases the slot; it does not
    /// deliver those items to a consumer. Repeated inbound finish returns the recorded terminal.
    /// Outbound finish does not start/release routing. Startup errors propagate.
    pub(crate) fn sermo_finish(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<SermoTerminal, RunnerError> {
        let (view, conversation) = {
            let handle = sermo.borrow();
            (handle.view, Rc::clone(&handle.conversation))
        };
        if view == SermoView::Outbound {
            conversation.borrow_mut().meus_closed = true;
            return Ok(SermoTerminal::Done);
        }
        self.sermo_start(sermo, span)?;
        let mut state = conversation.borrow_mut();
        if let Some(terminal) = &state.incoming_terminal {
            return Ok(terminal.clone());
        }
        let terminal = if state.task.as_ref().is_some_and(GeneratorCursor::is_live) {
            SermoTerminal::Cancel
        } else {
            state
                .producer_terminal
                .take()
                .unwrap_or(SermoTerminal::Done)
        };
        state.finish_inbound(terminal.clone());
        Ok(terminal)
    }

    /// Explicitly close the shared conversation without starting an unstarted route. Unstarted/live
    /// handlers are cancelled, unread frames are dropped and routing is released. Returns `true`
    /// only for the first close, regardless of which view invokes it. A repeated close returns
    /// `false` but still clears the previous error mailbox.
    ///
    /// Error-terminal text is retained for `sermo_take_close_error`. Resource cleanup runs once
    /// outside the conversation borrow; a cleanup failure overwrites terminal error text in the
    /// same mailbox. The lease is removed, so resource-ID recovery subsequently fails.
    #[allow(clippy::unused_self)] // a Runner method like its sermo_* siblings
    pub(crate) fn sermo_close(&mut self, sermo: &Rc<RefCell<SermoValue>>) -> bool {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let mut state = conversation.borrow_mut();
        state.close_error = None;
        if state.closed {
            return false;
        }
        state.closed = true;
        if state.incoming_terminal.is_none() {
            let producer_live = state.task.as_ref().is_some_and(GeneratorCursor::is_live);
            let terminal = if state.tier.is_none() || producer_live {
                SermoTerminal::Cancel
            } else {
                state
                    .producer_terminal
                    .take()
                    .unwrap_or(SermoTerminal::Done)
            };
            state.finish_inbound(terminal);
        }
        if let Some(SermoTerminal::Error(data)) = &state.incoming_terminal {
            state.close_error = Some(error_text(data));
        }
        state.release();
        // Cleanup can call into the database runtime; do not retain a mutable conversation borrow
        // across that effect. Taking the lease first prevents aliases from running it twice.
        let cleanup = state.take_resource_lease();
        drop(state);
        let cleanup_error =
            cleanup.and_then(|lease| lease.cleanup.and_then(|cleanup| cleanup().err()));
        if let Some(error) = cleanup_error {
            conversation.borrow_mut().close_error = Some(error);
        }
        true
    }

    /// Whether the shared close/resource mailbox has an unconsumed message. A resource-ID failure
    /// also sets this mailbox; taking either error clears the result.
    pub(crate) fn sermo_close_failed(sermo: &Rc<RefCell<SermoValue>>) -> bool {
        sermo.borrow().conversation.borrow().close_error.is_some()
    }

    /// Consume the shared close/resource error text, returning an empty string when absent. Absence
    /// and a present empty message are indistinguishable after taking; inspect the failed flag
    /// first when that distinction matters.
    pub(crate) fn sermo_take_close_error(sermo: &Rc<RefCell<SermoValue>>) -> String {
        sermo
            .borrow()
            .conversation
            .borrow_mut()
            .close_error
            .take()
            .unwrap_or_default()
    }

    /// Replace the shared close/resource error mailbox after resource-ID extraction fails.
    pub(crate) fn sermo_set_resource_error(sermo: &Rc<RefCell<SermoValue>>, message: String) {
        sermo.borrow().conversation.borrow_mut().close_error = Some(message);
    }

    /// Test the same unconsumed error mailbox used by close, without clearing it.
    pub(crate) fn sermo_resource_failed(sermo: &Rc<RefCell<SermoValue>>) -> bool {
        sermo.borrow().conversation.borrow().close_error.is_some()
    }

    /// Consume the shared resource/close error text; an absent message returns an empty string.
    pub(crate) fn sermo_take_resource_error(sermo: &Rc<RefCell<SermoValue>>) -> String {
        sermo
            .borrow()
            .conversation
            .borrow_mut()
            .close_error
            .take()
            .unwrap_or_default()
    }

    /// Recover a typed resource identifier from a retained database channel. Does not start
    /// routing: a successful resource reply must already have installed a lease. `expected_kind`
    /// must exactly match its retained resource family. Returns an internal error for a missing
    /// lease, kind mismatch or absent cleanup authority. Explicit close removes the lease entirely,
    /// even if cleanup fails; a router-slot release alone leaves it usable.
    pub(crate) fn sermo_resource_id(
        sermo: &Rc<RefCell<SermoValue>>,
        expected_kind: &str,
        span: Span,
    ) -> Result<i64, RunnerError> {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let state = conversation.borrow();
        let Some(lease) = state.resource_lease.as_ref() else {
            return Err(RunnerError::internal(
                span,
                "conversation has no resource lease",
            ));
        };
        if lease.kind != expected_kind {
            return Err(RunnerError::internal(
                span,
                "conversation resource kind mismatch",
            ));
        }
        if lease.cleanup.is_none() {
            return Err(RunnerError::internal(
                span,
                "Closed: conversation resource lease is already closed",
            ));
        }
        Ok(lease.id)
    }
}
