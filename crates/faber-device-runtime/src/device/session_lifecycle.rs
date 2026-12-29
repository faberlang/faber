use super::*;

impl SessionKernelDispatcher {
    /// Keep the admitted session and its compiled/resident resources open when a
    /// run finishes; a reusable session owner sets this before its first request.
    /// The one-shot route leaves it off and tears down at program end.
    #[allow(dead_code)]
    pub fn set_retain_session(&mut self, retain: bool) {
        self.retain_session = retain;
    }

    /// Whether a fatal error or teardown closed the owned session.
    #[allow(dead_code)]
    pub fn session_is_closed(&self) -> bool {
        self.session.is_closed()
    }

    /// Remember which source-level call a physical launch belongs to, when one is tagged.
    pub(super) fn remember_launch(&mut self, launch: LaunchId) {
        if let Some(call) = self.call_ordinal {
            self.call_by_launch.insert(launch, call);
        }
    }

    /// Retire the source-call tag of every launch the session has already committed.
    ///
    /// A completed read or sync leaves no work of those launches pending, and a runtime reports
    /// its launch ids only while that work is outstanding, so a retired tag can no longer reach
    /// the runtime-error attribution. Delivered fault records keep their own call tag, so the
    /// fault arena is unaffected. Without retirement a retained session grows host memory with
    /// its total launch count, not with the work still in flight.
    pub(super) fn retire_committed_launches(&mut self) {
        self.call_by_launch.clear();
    }

    /// Number of retained launch-to-call tags (tests only).
    #[cfg(test)]
    pub fn retained_call_count(&self) -> usize {
        self.call_by_launch.len()
    }

    /// Construct a `FirstFallback` avoidable classification for cross-module receipt tests.
    #[cfg(feature = "test-device")]
    pub fn test_first_fallback_avoidable(
        reason: radix_device_core::runtime::SpanFallback,
    ) -> super::span_plan::Avoidable {
        super::span_plan::Avoidable::FirstFallback(reason)
    }

    /// Forget the recorded call of every launch a successful sync settled: a settled launch
    /// can no longer report a fault, so a long-running session does not retain one mapping per
    /// launch ever made. A failed sync keeps the map, because its launches stay pending.
    pub(super) fn retire_settled_launches(&mut self) {
        self.call_by_launch.clear();
    }

    /// Translate runtime errors before retiring launch attribution at a confirmed drain.
    pub(super) fn settled_result<T>(
        &mut self,
        result: HostResult<T>,
        span: Span,
    ) -> Result<T, RunnerError> {
        let retired = result.is_ok() || self.session.is_closed();
        let result = result.map_err(|error| session_error(span, &error, &self.call_by_launch));
        if retired {
            self.retire_settled_launches();
        }
        result
    }

    /// Apply the MIR function's declared return contract once, after single-unit or sequence
    /// dispatch. A one-field tuple must not collapse to its sole fresh output.
    pub(super) fn shape_function_result(
        &self,
        function: MirFunctionId,
        result: Option<Value>,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let Some(shape) = self.return_shapes.get(&function).copied() else {
            return Ok(result);
        };
        match shape {
            FunctionReturnShape::Value => {
                if matches!(result, Some(Value::Tuple(_))) {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "function {}: non-tuple return has a tuple-shaped dispatched result",
                            function.0
                        ),
                    ));
                }
                Ok(result)
            }
            FunctionReturnShape::Tuple { arity } | FunctionReturnShape::OptionalTuple { arity } => {
                let invalid = || {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "function {}: declared {arity}-element tuple return does not match dispatched result",
                            function.0
                        ),
                    )
                };
                match (arity, result) {
                    (0, None) => Ok(Some(Value::Tuple(Vec::new()))),
                    // An optional tuple result's `none` (an empty whole-grid reduction)
                    // is a legal dispatched result; the shape contract covers the payload.
                    (_, Some(Value::Nil))
                        if matches!(shape, FunctionReturnShape::OptionalTuple { .. }) =>
                    {
                        Ok(Some(Value::Nil))
                    }
                    (expected, Some(Value::Tuple(elements))) if expected == elements.len() => {
                        Ok(Some(Value::Tuple(elements)))
                    }
                    (_, Some(Value::Tuple(_))) => Err(invalid()),
                    (1, Some(value)) => Ok(Some(Value::Tuple(vec![value]))),
                    _ => Err(invalid()),
                }
            }
        }
    }
}

impl KernelDispatcher for SessionKernelDispatcher {
    fn host_wrote(&mut self, token: DeviceToken) {
        if self.metal_fusion.is_some()
            && let Err(error) = self.drain_metal_fusion()
        {
            self.deferred
                .get_or_insert_with(|| device_error(Span::default(), &error));
        }
        if let Some((_, Residency::Resident(state))) = self.residency.get_resolved(token.0) {
            self.session.invalidate_upload_facts(state.handle);
        }
    }

    /// Claim an ordinary function only when its mapped image unit exists and is not refused.
    /// The mapping may name a separate inferred entry or the function itself.
    ///
    /// Explicit kernels need no claim. This performs no I/O and inspects no evaluated arguments;
    /// runner eligibility permission and image admission remain separate obligations.
    fn claims_dispatch(&mut self, function: MirFunctionId) -> bool {
        self.inferred_entries.get(&function).is_some_and(|variant| {
            self.kernels.contains_key(variant) && !self.refused.contains_key(variant)
        })
    }

    fn prelaunch_check(&self, function: MirFunctionId) -> Option<MirFunctionId> {
        self.prelaunch_checks.get(&function).copied().or_else(|| {
            self.inferred_entries
                .get(&function)
                .and_then(|variant| self.prelaunch_checks.get(variant).copied())
        })
    }

    /// Tag subsequently enqueued records with the runner's dynamic handled-block identity.
    ///
    /// `None` means no owner, not a default block. Deferred producers preserve their original
    /// tag even if another call changes it before the producer launches.
    fn set_launch_owner(&mut self, owner: Option<u64>) {
        if self.metal_fusion.is_some()
            && self.faults.owner() != owner
            && let Err(error) = self.drain_metal_fusion()
        {
            self.deferred
                .get_or_insert_with(|| device_error(Span::default(), &error));
        }
        self.faults.set_owner(owner);
    }

    /// Tag subsequent faultable launches with the runner's source-level call ordinal.
    ///
    /// The tag is one-shot: the runner clears it after the dispatch returns, and each queued
    /// record keeps the ordinal it was enqueued with.
    fn set_call_ordinal(&mut self, ordinal: Option<u64>) {
        self.call_ordinal = ordinal;
        self.faults.set_call(ordinal);
    }

    /// Take the first recoverable fault already surfaced by a read or flush, without device I/O.
    ///
    /// `Ok(None)` means none is retained. This clears the retained fault, unlike the inherent
    /// `deliver_faults`, which inspects device records. This override does not return `Err`;
    /// fatal faults have already failed their delivery point.
    fn deliver_faults(&mut self) -> Result<Option<DeviceFault>, RunnerError> {
        Ok(self.recoverable.take())
    }

    /// Report physical launch expansion to the trace only when more than one launch was counted.
    ///
    /// `None` covers zero and one, including an unissued deferred producer or a single fused
    /// launch. Settlement of a prior non-fused producer is excluded when ordinary dispatch
    /// resets the counter for the new call.
    fn last_call_stages(&mut self) -> Option<u32> {
        (self.call_launches > 1).then_some(self.call_launches)
    }

    /// Route one evaluated call to its concrete device function and ordered units.
    ///
    /// Function IDs and arguments must belong to this image; inferred IDs are remapped once.
    /// A previous producer either fuses with this call or launches first to preserve order.
    /// Ordinary dispatch then sweeps dead backings and checks refusals/omissions. `None`
    /// denotes no fresh result; scalar/tensor/tuple forms follow `finish_dispatch`.
    ///
    /// # Errors
    ///
    /// Returns `E_DEVICE_UNSUPPORTED` for absent/refused kernels or unsupported device facts,
    /// `E_INVALID_ARGS` for checked argument/shape/alias failures, or the session/fatal-fault
    /// issue code. Earlier device work and shared tensor mutations are not rolled back.
    fn dispatch(
        &mut self,
        function: MirFunctionId,
        args: &mut [Value],
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let result = (|| {
            self.session.record_cpu_logical_call();
            let function = self
                .inferred_entries
                .get(&function)
                .copied()
                .unwrap_or(function);
            self.call_launches = 0;
            // Release dropped host backings before any call can reuse or pin them.
            self.sweep();
            if self
                .try_fast_fusion_call(function, args)
                .map_err(|error| device_error(span, &error))?
            {
                return Ok(None);
            }
            if let Some(refusal) = self.refused.get(&function) {
                let mut error = device_refusal(span, refusal.class, refusal.reason.clone());
                if let Some(facts) = self.refusal_facts.get(&function) {
                    error.args.push(("kernel".to_owned(), facts.kernel.clone()));
                    error.args.push(("reason".to_owned(), facts.reason.clone()));
                }
                // A kernel KIR does not take is unavailable on a device that launches only through
                // KIR: exit 69.
                if self.launches_only_through_kir() && refusal.class != DeviceRefusalClass::Internal
                {
                    error
                        .args
                        .push(("refusal".to_owned(), "kir_only".to_owned()));
                    error.args.push((
                        "device_class".to_owned(),
                        self.session.class().spelling().to_owned(),
                    ));
                }
                return Err(error);
            }
            let Some(bindings) = self.kernels.get(&function).map(Arc::clone) else {
                let message = self
                    .omitted
                    .get(&function)
                    .cloned()
                    .unwrap_or_else(|| format!("no device kernel for function {}", function.0));
                return Err(missing_fact(span, E_DEVICE_UNSUPPORTED, message));
            };
            // One binding is the ordinary single-kernel call; several are the
            // ordered unit sequence of a decomposed function.
            let mut direct = false;
            let result = if bindings.len() == 1 {
                if let Some(mut unit_args) =
                    self.single_unit_args(function, &bindings[0].unit, args, span)?
                {
                    self.dispatch_unit_with_sources(
                        function,
                        &bindings[0],
                        &mut unit_args,
                        false,
                        span,
                    )?
                } else {
                    direct = true;
                    self.dispatch_unit(function, &bindings[0], args, span)?
                }
            } else {
                self.dispatch_sequence(function, &bindings, args, span)?
            };
            let result = self.shape_function_result(function, result, span)?;
            if direct && result.is_none() {
                self.capture_fast_fusion_call(function, args, &bindings[0].unit.entry);
            }
            Ok(result)
        })();
        if result.is_err()
            && let Err(error) = self.drain_metal_fusion()
        {
            return Err(device_error(span, &error));
        }
        result
    }

    /// Settle a held producer, then read a registered token's physical backing-element range.
    ///
    /// The residency slot supplies a token from this session and records successful range
    /// coverage itself. A nonempty read is also a fault delivery point; an empty range or
    /// dropped backing performs no transfer and leaves queued faults for a later flush.
    ///
    /// # Errors
    ///
    /// Returns pending-launch, unknown-token, read/decode, or fatal-fault errors. The first
    /// download/delivery error is also retained for `flush`, since host accessors may lack an
    /// immediate error channel. A failure settling the producer returns before that retention.
    fn make_host_current(
        &mut self,
        token: DeviceToken,
        range: ElementRange,
    ) -> Result<(), RunnerError> {
        // The download is the committing read; the fault arena read after it
        // adds no submit. A download that read nothing leaves delivery to the
        // next flush.
        static HOST_PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let profiling = crate::device::metal_schedule::fused_enabled()
            && *HOST_PROFILE.get_or_init(|| {
                std::env::var_os("FABER_TEST_HOST_PROFILE").is_some_and(|value| value == "1")
            });
        let started = profiling.then(std::time::Instant::now);
        let waited_before = profiling.then(|| self.session.blocking_wait_ns());
        let download = self.download(token, range);
        if let (Ok(true), Some(started), Some(waited_before)) = (&download, started, waited_before)
        {
            eprintln!(
                "host_profile_read download_ns={} blocking_wait_ns={}",
                started.elapsed().as_nanos(),
                self.session
                    .blocking_wait_ns()
                    .saturating_sub(waited_before)
            );
        }
        let result = download.and_then(|read| {
            if read {
                self.deliver_faults_as_error()
            } else {
                Ok(())
            }
        });
        if let Err(error) = &result {
            self.deferred.get_or_insert_with(|| error.clone());
        }
        result
    }

    /// Settle the producer, synchronize the session, deliver faults, and recycle scalar slots.
    ///
    /// Sync and fault delivery are attempted even if settlement fails. Recoverable faults
    /// remain for trait retrieval; a successful flush does not download every resident tensor.
    /// Scalar chunks stay allocated for reuse, rather than forcing per-flush releases.
    ///
    /// # Errors
    ///
    /// A retained host-read error takes precedence and is consumed. Otherwise the first error
    /// in settlement, synchronization, then fault delivery order is returned. Recycling still
    /// runs on failure; the session's failure policy governs whether further work is possible.
    fn flush(&mut self) -> Result<(), RunnerError> {
        let synced = self.session.sync();
        self.settlement_proven = synced.is_ok();
        let synced = self.settled_result(synced, Span::default());
        // The sync committed and waited; the arena read rides it.
        let faulted = self.deliver_faults_as_error();
        // The committed launches can no longer be blamed for a runtime error.
        if synced.is_ok() {
            self.retire_committed_launches();
        }
        // The sync drained every queued launch, so the slots can be handed
        // out again; the chunks persist, removing the per-flush
        // synchronizing release of each scalar buffer.
        self.scalar_arena.recycle();
        // A deferred read error (kept because the host accessor that caused
        // it had no error channel) outranks the flush's own results.
        match self.deferred.take() {
            Some(error) => Err(error),
            None => synced.and(faulted),
        }
    }

    /// Flush, release non-tensor arenas/scratch, and tear down all remaining session handles.
    ///
    /// Cleanup is attempted even when flushing fails. This ends execution: retained tensor
    /// markers do not grant further access to buffers after teardown.
    ///
    /// # Errors
    ///
    /// Returns the flush error in preference to a final teardown error. Individual explicit
    /// scratch/arena release results are ignored; teardown attempts remaining live handles.
    fn finish(&mut self) -> Result<(), RunnerError> {
        // Flush first, so queued launches finish before their buffers,
        // arenas and the module are released underneath them.
        let flushed = self.flush();
        if self.retain_session {
            // A reusable owner keeps the module, buffers, and residency alive
            // for its next request. Dead host backings are swept at that
            // request's first dispatch, and a fatal error still closes the
            // session through the runtime's failure policy.
            return flushed;
        }
        // The session owns compiled modules until teardown (and can share a
        // module cache entry), so drop only our handles and plans here.
        self.metal_plans.clear();
        if let Some(arena) = self.faults.take_arena() {
            self.session.release(arena).ok();
        }
        for handle in std::mem::take(&mut self.partials).into_values() {
            self.session.release(handle).ok();
        }
        for (handle, _) in std::mem::take(&mut self.scan_prefixes).into_values() {
            self.session.release(handle).ok();
        }
        for (handle, _) in std::mem::take(&mut self.kir_scratch).into_values() {
            self.session.release(handle).ok();
        }
        for handle in self.scalar_arena.take_chunks() {
            self.session.release(handle).ok();
        }
        self.residency.clear();
        // The scratch maps and arena chunks have no host tensor, so the
        // sweep never frees them; they are released here, explicitly, and
        // teardown attempts remaining handles in reverse creation order, including the module.
        let torn = self
            .session
            .teardown()
            .map_err(|e| device_error(Span::default(), &e));
        flushed.and(torn)
    }
}

/// Bytes per async readback piece of a chunked download.
const DOWNLOAD_CHUNK_BYTES: u64 = 1 << 20;

impl SessionKernelDispatcher {
    /// Sync, deliver the queued faults and keep any error as the deferred
    /// first error (a full arena forces this mid-step).
    pub(super) fn sync_and_defer_faults(&mut self) {
        let synced = self.session.sync();
        self.settlement_proven = synced.is_ok();
        let synced = self.settled_result(synced, Span::default());
        // Deliver even when the sync failed: delivery consumes the queue and resets the arena's
        // bump pointer before it reads, so a failed sync cannot leave the arena full for the next
        // launch to bind a record past its end. The sync error stays the first error.
        let delivered = self.deliver_faults_as_error();
        // A successful sync committed every queued launch, retiring their call tags.
        if synced.is_ok() {
            self.retire_committed_launches();
        }
        let result = synced.and(delivered);
        if let Err(error) = result {
            self.deferred.get_or_insert(error);
        }
    }

    /// Read a large range through [`DeviceSession::read_chunked`], applying
    /// every piece to the backing as it completes, then commit with
    /// [`DeviceSession::sync`] so the download stays the read that observes
    /// queued device work.
    ///
    /// Typed storage takes each piece's little-endian bytes directly; other
    /// scalar/vector storage decodes each piece element-wise. The transfer
    /// receipt counts one download, the whole byte length, and the staged peak
    /// of one piece, as the blocking path does for the whole range. Record rows
    /// require a matching typed backing or fail with `E_DEVICE_UNSUPPORTED`
    /// before any device I/O.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn download_chunked(
        &mut self,
        handle: SessionHandle,
        start: usize,
        read_bytes: u64,
        kind: ElementKind,
        data: &DenseCell,
        span: Span,
        read_started: std::time::Instant,
    ) -> Result<(), RunnerError> {
        let typed = backing_is_typed_for(kind, data);
        if !typed && kind.record_size().is_some() {
            return Err(not_yet(
                span,
                "record tensor readback needs a record-typed host backing of the same row width",
            ));
        }
        let width = kind.width();
        let width_bytes = width as u64;
        // Never split an element, including a record wider than the target chunk.
        let chunk_bytes = (DOWNLOAD_CHUNK_BYTES / width_bytes).max(1) * width_bytes;
        let offset_bytes = (start * width) as u64;
        let mut write_failed = false;
        let mut decode_refusal = None;
        let backing_before = data.backing_bytes();
        let mut staged_peak_bytes = 0usize;
        let mut downloaded_elements = 0u64;
        let result = {
            let mut sink = |piece_offset: u64, bytes: &[u8]| {
                let piece_start = start
                    + usize::try_from(piece_offset.saturating_sub(offset_bytes)).unwrap_or(0)
                        / width;
                let mut staged = bytes.len();
                if typed {
                    let piece_end = piece_start + bytes.len() / width;
                    if !data.write_le_bytes(piece_start..piece_end, bytes) {
                        write_failed = true;
                    }
                    downloaded_elements = downloaded_elements
                        .saturating_add(u64::try_from(piece_end - piece_start).unwrap_or(u64::MAX));
                } else {
                    let values = match kind.decode(bytes) {
                        Ok(values) => values,
                        Err(refusal) => {
                            decode_refusal = Some(refusal);
                            return;
                        }
                    };
                    downloaded_elements = downloaded_elements
                        .saturating_add(u64::try_from(values.len()).unwrap_or(u64::MAX));
                    staged = staged.saturating_add(
                        values
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Value>()),
                    );
                    if let Some(lanes) = kind.lanes {
                        staged = staged.saturating_add(
                            values
                                .len()
                                .saturating_mul(usize::from(lanes))
                                .saturating_mul(std::mem::size_of::<Value>()),
                        );
                    }
                    for (index, value) in values.iter().enumerate() {
                        data.set(piece_start + index, value);
                    }
                }
                staged_peak_bytes = staged_peak_bytes.max(staged);
            };
            let read =
                self.session
                    .read_chunked(handle, offset_bytes, read_bytes, chunk_bytes, &mut sink);
            self.settled_result(read, span)
        };
        self.transfer_timing.read_api_ns = self
            .transfer_timing
            .read_api_ns
            .saturating_add(u64::try_from(read_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        result?;
        if let Some(refusal) = decode_refusal {
            return Err(not_yet(span, refusal.message));
        }
        if write_failed {
            return Err(not_yet(
                span,
                "typed tensor readback could not write host backing",
            ));
        }
        self.peak_host_transfer_staging_bytes =
            self.peak_host_transfer_staging_bytes.max(staged_peak_bytes);
        self.transfers.downloads += 1;
        if typed {
            self.transfers.typed_downloads += 1;
        }
        self.transfers.downloaded_elements += downloaded_elements;
        self.transfers.downloaded_bytes += read_bytes;
        self.account_twin_materialization(data, backing_before);
        let synced = self.session.sync();
        self.settled_result(synced, span)
    }
}

// Aborted runs still need resource cleanup even though no caller remains to receive errors.
// This does not replace `finish`: it neither settles an unissued producer nor delivers faults.
impl Drop for SessionKernelDispatcher {
    /// Attempt session teardown, ignoring errors; a closed, empty session is already finished.
    fn drop(&mut self) {
        self.session.teardown().ok();
    }
}
