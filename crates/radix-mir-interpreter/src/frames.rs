//! Frames and storage: pushing, resuming, parking, recycling and closing frames, run
//! statistics, and releasing storage slots.

use super::{
    Frame, FxHashMap, Host, MirBlockId, MirFunctionId, MirPlaceBase, Rc, Runner, RunnerError,
    RunnerStats, Span, Value, eligibility, stats, write_slot,
};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Start a fresh frame and enter its statistics scope; callers handle argument binding and
    /// call-depth admission before using this helper for nested calls.
    pub(crate) fn push_frame(&mut self, function_id: MirFunctionId, entry_block: MirBlockId) {
        let frame = self.new_frame(function_id, entry_block);
        self.resume_frame(frame);
    }

    /// Push a built (or parked generator) frame onto the runner stack.
    pub(crate) fn resume_frame(&mut self, frame: Frame) {
        if !frame.resumed {
            self.count_designated_entry(frame.function);
        }
        if let Some(stats) = self.stats.as_mut() {
            stats.enter_function(frame.function, !frame.resumed);
        }
        self.frames.push(frame);
    }

    /// Allocate function-sized slots, leaving non-parameters unwritten and seeding parameters
    /// with unit. This creates storage only: no arguments, generator policy, or effects are run.
    pub(crate) fn new_frame(&self, function_id: MirFunctionId, entry_block: MirBlockId) -> Frame {
        self.new_frame_from(function_id, entry_block, Vec::new(), Vec::new())
    }

    /// Start a frame using empty buffers returned by completed frames when available.
    pub(crate) fn new_frame_from_pool(
        &mut self,
        function_id: MirFunctionId,
        entry_block: MirBlockId,
    ) -> Frame {
        // recycle_frame pushes locals then temps, so pop in reverse to preserve each
        // allocation's intended slot layout and avoid a resize/reallocation on reuse.
        let temps = self.slot_pool.pop().unwrap_or_default();
        let locals = self.slot_pool.pop().unwrap_or_default();
        self.new_frame_from(function_id, entry_block, locals, temps)
    }

    /// [`Self::new_frame`] over recycled (empty) slot buffers, so a call
    /// reuses the allocations of a frame that already returned.
    pub(crate) fn new_frame_from(
        &self,
        function_id: MirFunctionId,
        entry_block: MirBlockId,
        mut locals: Vec<Option<Value>>,
        mut temps: Vec<Option<Value>>,
    ) -> Frame {
        // PERF: the frame keeps the shared slot table, so later operand and
        // store paths skip the per-function hash lookup. An id missing from
        // the index (index and program are incoherent) degrades to the shared
        // empty layout, as the former `if let Some(slots)` did.
        let slots = self
            .prepared
            .slot_types
            .get(&function_id)
            .cloned()
            .unwrap_or_else(|| Rc::clone(&self.empty_slots));
        if Rc::strong_count(&slots) > 1 {
            locals.resize(slots.locals.len(), None);
            for param in slots.param_locals.iter().copied() {
                if let Some(slot) = locals.get_mut(param.0 as usize) {
                    *slot = Some(Value::Unit);
                }
            }
            temps.resize(slots.temps.len(), None);
        }
        let independent = self
            .program
            .indexed_function(&self.prepared.function_index, function_id)
            .is_some_and(|function| function.is_async || function.is_generator);
        let inherited = !independent && self.eligibility_active();
        Frame {
            eligibility: eligibility::EligibilityPermission::new(inherited),
            function: function_id,
            slots,
            locals,
            aliases: FxHashMap::default(),
            mut_writebacks: Vec::new(),
            temps,
            values: FxHashMap::default(),
            records_values: self.prepared.value_reading_functions.contains(&function_id),
            block: entry_block,
            resume_at: 0,
            resumed: false,
            is_generator: false,
            recovery_block: None,
            blocks: Vec::new(),
        }
    }

    /// Finish the top frame: release storage in lexical cleanup order, then leave its statistics
    /// scope. The returned frame has empty slots and can be recycled; `None` means no active frame.
    pub(crate) fn pop_frame(&mut self) -> Option<Frame> {
        let mut frame = self.frames.pop();
        if let Some(frame) = frame.as_mut() {
            frame.release_storage_reverse();
        }
        if let Some(frame) = frame.as_ref()
            && let Some(stats) = self.stats.as_mut()
        {
            stats.leave_function(frame.function);
        }
        frame
    }

    /// Pop a frame that is being parked, not finished: a generator suspended
    /// at its `cede` keeps its whole state (locals, temps, caches) for its
    /// next resumption. The teardown release must not run here — it takes
    /// every slot, and the resumed generator would read uninitialized locals.
    /// Abandoned cursors still release: the parked frame
    /// drops with the cursor's last reference and its slots drop with it.
    pub(crate) fn park_frame(&mut self) -> Option<Frame> {
        let frame = self.frames.pop();
        if let Some(frame) = frame.as_ref()
            && let Some(stats) = self.stats.as_mut()
        {
            stats.leave_function(frame.function);
        }
        frame
    }

    /// Keep a returned frame's slot buffers for the next call.
    pub(crate) fn recycle_frame(&mut self, frame: Frame) {
        const SLOT_POOL_LIMIT: usize = 64;
        if self.slot_pool.len() + 2 > SLOT_POOL_LIMIT {
            return;
        }
        let Frame {
            mut locals,
            mut temps,
            ..
        } = frame;
        locals.clear();
        temps.clear();
        self.slot_pool.push(locals);
        self.slot_pool.push(temps);
    }

    /// Tear down active frames innermost first after success or a recorded failure.
    /// Suspended generator frames owned by surviving cursors are not on this stack.
    pub(crate) fn close_all_frames(&mut self) {
        while self.pop_frame().is_some() {}
    }

    /// Tear down active frames and retain their emptied slot buffers for reuse.
    pub(crate) fn close_all_frames_and_recycle(&mut self) {
        while let Some(frame) = self.pop_frame() {
            self.recycle_frame(frame);
        }
    }

    /// Consume the optional collector once, yielding a final snapshot or `None` if unmetered.
    pub(crate) fn take_stats(&mut self) -> Option<RunnerStats> {
        self.stats.take().map(stats::StatsCollector::finish)
    }

    /// End one unprojected storage lifetime and replace its slot with unit. Cached value-ID
    /// copies sharing that storage must disappear first so they cannot keep a resource lease
    /// alive beyond lexical cleanup. A missing frame/undeclared slot returns an internal error.
    pub(crate) fn release_storage_slot(
        &mut self,
        base: &MirPlaceBase,
        span: Span,
    ) -> Result<(), RunnerError> {
        let (value, cache_keys) = {
            let frame = self
                .frames
                .last_mut()
                .ok_or_else(|| RunnerError::internal(span, "release storage without a frame"))?;
            let value = match &base {
                MirPlaceBase::Local(local) => frame.locals.get_mut(local.0 as usize),
                MirPlaceBase::Temp(temp) => frame.temps.get_mut(temp.0 as usize),
            }
            .and_then(Option::take);
            let cache_keys = value.as_ref().map_or_else(Vec::new, |value| {
                frame
                    .values
                    .iter()
                    .filter_map(|(id, candidate)| value.shares_storage(candidate).then_some(*id))
                    .collect::<Vec<_>>()
            });
            (value, cache_keys)
        };

        {
            let frame = self
                .frames
                .last_mut()
                .ok_or_else(|| RunnerError::internal(span, "release storage without a frame"))?;
            for id in cache_keys {
                frame.values.remove(&id);
            }
        }
        if let Some(value) = value {
            value.release_storage();
        }
        let frame = self
            .frames
            .last_mut()
            .ok_or_else(|| RunnerError::internal(span, "release storage without a frame"))?;
        match base {
            MirPlaceBase::Local(local) => write_slot(
                &mut frame.locals,
                local.0 as usize,
                Value::Unit,
                span,
                "local",
            )?,
            MirPlaceBase::Temp(temp) => {
                write_slot(&mut frame.temps, temp.0 as usize, Value::Unit, span, "temp")?;
            }
        }
        Ok(())
    }
}
