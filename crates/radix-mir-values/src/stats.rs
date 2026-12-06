//! Opt-in wall-clock observations of interpreted MIR functions and runtime intrinsics.
//!
//! The runner in `lib.rs` pairs frame entry/exit and intrinsic dispatch with this collector; a
//! runner with statistics disabled has no collector. Program-local function IDs are named using the
//! matching validation context and interner. Rows aggregate by module/name, so identities with
//! identical names share a row. `finish` consumes the collector and returns owned,
//! deterministically sorted data; serialization and decisions based on it belong to callers.
//!
//! Function times include nested execution, while self time subtracts child function segments,
//! not intrinsic durations or host waits. Generator resumes contribute separate timed segments but
//! do not add another logical call; time spent parked is excluded. Intrinsics retain inclusive
//! dispatch time as a leaf approximation even when they invoke MIR, so function and intrinsic
//! totals overlap and must not be added as disjoint costs. Counters and nanosecond conversions
//! saturate instead of reporting overflow. Percentiles and maxima describe a bounded deterministic
//! sample, not an exhaustive profile or CPU-time measure.
//!
//! Metering disables the pre-decoded fast plan in `lib.rs`, keeping ordinary runtime calls at the
//! instrumented statement boundary. Rows cover recorded dispatches, not every represented MIR
//! operation: eligibility/device-block handling returns before that boundary, and a storage-release
//! failure can also return before recording. Kernel/host work without interpreted frames has no
//! separate function row.
//!
//! Collection reads the monotonic clock and mutates only runner-owned state. It emits no
//! diagnostics, files or processes. Function exits must match entries in stack order; a debug
//! assertion detects mismatched IDs, while finalization defensively closes segments left open by a
//! failed run.

use handroll::FxHashMap;
use radix_lexer::Interner;
use radix_mir::{
    MirDiagnosticKind, MirFunction, MirFunctionId, MirIntrinsic, MirSermoOp, MirValidationContext,
};
use std::time::{Duration, Instant};

/// Maximum retained activation-segment or intrinsic-duration samples per aggregate row. All
/// observations still contribute to the row's call and total-time counters.
pub const RESERVOIR_SIZE: usize = 256;

/// Sampling method label shared with diagnostic-statistics consumers. The CLI owns serialization;
/// this constant describes the bounded reservoir used here.
pub const RESERVOIR_METHOD: &str = "reservoir";
/// Whether reservoir-derived summaries claim to describe every observed duration. Always `false`,
/// including short runs that happen to retain all observations.
pub const RESERVOIR_EXACT: bool = false;

/// Aggregate observations for one interpreted module/name pair, not necessarily one function ID.
///
/// Times are saturating nanosecond totals. Percentiles use nearest rank over at most
/// `RESERVOIR_SIZE` retained segment durations. Resumed generators add time and samples but not
/// calls; those percentiles therefore describe execution segments, not whole generator lifetimes.
/// Host waiting and intrinsic execution within a segment remain in self time unless accounted for
/// by an interpreted child segment. Recursive invocations of the same name each contribute their
/// inclusive duration, so total time can exceed the outermost call's elapsed time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionStats {
    /// Package module path joined with `::`, or `root` when no nonempty package path is known.
    pub module: String,
    /// External source name when available; otherwise the runner's MIR function spelling.
    pub name: String,
    /// Logical calls observed, excluding resumed segments of an existing generator call; saturates
    /// at `u64::MAX`. A generator never resumed into execution contributes no activation here.
    pub calls: u64,
    /// Inclusive elapsed time across all observed activation segments, including child execution.
    pub total_ns: u64,
    /// Elapsed time after subtracting nested function segments, saturating at zero per segment.
    pub self_ns: u64,
    /// Median retained segment duration in nanoseconds; zero for no retained samples.
    pub p50_ns: u64,
    /// Nearest-rank 95th percentile retained segment duration; zero for no retained samples.
    pub p95_ns: u64,
    /// Largest retained segment duration, not necessarily the largest duration ever observed.
    pub max_ns: u64,
}

/// One observed compiler-runtime intrinsic.
///
/// Rows aggregate by the spelling returned by `intrinsic_name`, including operations that share a
/// category name. These labels describe diagnostic categories, not a unique intrinsic payload or
/// source-level call site. Only the sampled 95th percentile is exposed; there is no median or
/// maximum. `self_ns == total_ns` is an inclusive leaf approximation, not measured exclusion of
/// child calls. Counted failures remain observations, not evidence of successful dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntrinsicStats {
    /// Diagnostic operation/category spelling, independent of localized source syntax.
    pub name: String,
    /// Number of recorded dispatches, saturating at `u64::MAX`.
    pub calls: u64,
    /// Sum of inclusive elapsed dispatch durations in nanoseconds, saturating at `u64::MAX`.
    pub total_ns: u64,
    /// Inclusive leaf approximation: always equal to `total_ns`, including higher-order dispatch.
    pub self_ns: u64,
    /// Nearest-rank 95th percentile retained dispatch duration; zero for no retained samples.
    pub p95_ns: u64,
}

/// Owned snapshot of one collector's observations, including partial observations on failure.
/// Default is empty, not evidence that execution succeeded. Only observed rows are included.
/// Execution status is carried separately by `RunnerRunOutcome::result`; the snapshot itself has
/// no completeness or success flag, and callers may freely copy or edit its owned rows.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RunnerStats {
    /// Observed module/name aggregates sorted lexicographically by module, then name.
    pub functions: Vec<FunctionStats>,
    /// Observed intrinsic aggregates sorted lexicographically by name.
    pub intrinsics: Vec<IntrinsicStats>,
}

/// Aggregation key independent of program-local numeric function IDs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FunctionKey {
    module: String,
    name: String,
}

/// Saturating exact counters plus a bounded sample of inclusive activation-segment durations.
#[derive(Debug, Clone)]
struct FunctionAccumulator {
    calls: u64,
    total_ns: u64,
    self_ns: u64,
    durations: Reservoir,
}

impl FunctionAccumulator {
    /// Start an unobserved row with zero totals and no retained durations.
    fn new() -> Self {
        Self {
            calls: 0,
            total_ns: 0,
            self_ns: 0,
            durations: Reservoir::default(),
        }
    }

    /// Record one activation segment. A resumed generator segment adds time and a duration sample
    /// but not another call.
    fn record(&mut self, duration_ns: u64, self_ns: u64, counts_call: bool) {
        if counts_call {
            self.calls = self.calls.saturating_add(1);
        }
        self.total_ns = self.total_ns.saturating_add(duration_ns);
        self.self_ns = self.self_ns.saturating_add(self_ns);
        self.durations.push(duration_ns);
    }

    /// Finalize the named function row from counters and the retained-duration summaries.
    fn into_stats(self, key: FunctionKey) -> FunctionStats {
        let (p50_ns, p95_ns, max_ns) = self.durations.percentiles();
        FunctionStats {
            module: key.module,
            name: key.name,
            calls: self.calls,
            total_ns: self.total_ns,
            self_ns: self.self_ns,
            p50_ns,
            p95_ns,
            max_ns,
        }
    }
}

/// Inclusive dispatch totals and retained duration samples for one intrinsic spelling.
#[derive(Debug, Clone)]
struct IntrinsicAccumulator {
    calls: u64,
    total_ns: u64,
    durations: Reservoir,
}

impl IntrinsicAccumulator {
    /// Start an unobserved row with zero totals and no retained durations.
    fn new() -> Self {
        Self {
            calls: 0,
            total_ns: 0,
            durations: Reservoir::default(),
        }
    }

    /// Count one dispatch, saturating counters independently of reservoir retention.
    fn record(&mut self, duration_ns: u64) {
        self.calls = self.calls.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(duration_ns);
        self.durations.push(duration_ns);
    }

    /// Finalize an intrinsic row, intentionally retaining inclusive time as its self-time estimate.
    fn into_stats(self, name: String) -> IntrinsicStats {
        let (_, p95_ns, _) = self.durations.percentiles();
        IntrinsicStats {
            name,
            calls: self.calls,
            total_ns: self.total_ns,
            // Nested function rows retain their own samples; subtracting them here would imply a
            // precision the intrinsic collector does not track, so keep inclusive dispatch time.
            self_ns: self.total_ns,
            p95_ns,
        }
    }
}

/// A deterministic fixed-size reservoir.
///
/// The replacement decision is the standard reservoir decision with a deterministic `SplitMix64`
/// draw derived from the observation number. This preserves the bounded-reservoir shape without
/// depending on process-global randomness. The same ordered duration trace yields the same sample;
/// real clock readings, even for identical program execution, need not repeat. Once `seen`
/// saturates, subsequent observations reuse the same replacement decision.
#[derive(Debug, Clone, Default)]
struct Reservoir {
    samples: Vec<u64>,
    seen: u64,
}

impl Reservoir {
    /// Retain all early observations, then deterministically replace only draws inside capacity.
    fn push(&mut self, duration_ns: u64) {
        self.seen = self.seen.saturating_add(1);
        if self.samples.len() < RESERVOIR_SIZE {
            self.samples.push(duration_ns);
            return;
        }

        // `seen` is the one-based observation count.  A standard reservoir draw for observation n
        // chooses an integer in [0, n), then replaces that slot only when it falls in the retained
        // range.
        let slot = splitmix64(self.seen) % self.seen;
        if slot < u64::try_from(RESERVOIR_SIZE).unwrap_or(u64::MAX) {
            let Ok(slot) = usize::try_from(slot) else {
                return;
            };
            self.samples[slot] = duration_ns;
        }
    }

    /// Return sampled median, 95th percentile and maximum without changing retention order. Empty
    /// reservoirs use `(0, 0, 0)`; sorting a clone keeps future replacement slots stable.
    fn percentiles(&self) -> (u64, u64, u64) {
        if self.samples.is_empty() {
            return (0, 0, 0);
        }
        let mut sorted = self.samples.clone();
        sorted.sort_unstable();
        (
            nearest_rank(&sorted, 50),
            nearest_rank(&sorted, 95),
            *sorted.last().unwrap_or(&0),
        )
    }
}

/// Nearest-rank percentile for a nonempty ascending slice, with the selected rank clamped to it.
/// The collector calls this only for 50 and 95; an empty slice would panic.
fn nearest_rank(sorted: &[u64], percentile: u64) -> u64 {
    let percentile = usize::try_from(percentile).unwrap_or(usize::MAX);
    let rank = sorted.len().saturating_mul(percentile).saturating_add(99) / 100;
    let rank = rank.max(1);
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// Derive a reproducible replacement draw from the observation count, without global RNG state.
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// One currently timed frame segment. `child_ns` accumulates inclusive child-function durations; it
/// intentionally does not subtract intrinsic time separately.
struct ActiveCall {
    function: MirFunctionId,
    counts_call: bool,
    started: Instant,
    child_ns: u64,
}

/// Internal opt-in collector owned by one `Runner`.
pub struct StatsCollector {
    function_names: FxHashMap<MirFunctionId, FunctionKey>,
    functions: FxHashMap<FunctionKey, FunctionAccumulator>,
    intrinsics: FxHashMap<String, IntrinsicAccumulator>,
    active_calls: Vec<ActiveCall>,
}

impl StatsCollector {
    /// Prepare function-name lookup using coherent program, type, external-identity and symbol
    /// data. No timing rows are created until execution is observed.
    pub fn new(
        program: &radix_mir::MirProgram,
        context: &MirValidationContext<'_>,
        interner: &Interner,
    ) -> Self {
        let names = radix_mir::names::MirNames::new(program, context.types.as_table(), interner);
        let function_names = program
            .functions
            .iter()
            .map(|function| {
                let key = function_key(function, &names, context);
                (function.id, key)
            })
            .collect();
        Self {
            function_names,
            functions: FxHashMap::default(),
            intrinsics: FxHashMap::default(),
            active_calls: Vec::new(),
        }
    }

    /// Open an activation segment; `counts_call` is `false` when a parked generator frame resumes,
    /// so one generator call counts once. Entries must later leave in stack order; parked generator
    /// time is excluded between segments.
    pub fn enter_function(&mut self, function: MirFunctionId, counts_call: bool) {
        self.active_calls.push(ActiveCall {
            function,
            counts_call,
            started: Instant::now(),
            child_ns: 0,
        });
    }

    /// Close the top segment, record inclusive/self time and charge its elapsed time to its parent.
    /// An empty stack is ignored. A mismatched function ID triggers a debug assertion; callers must
    /// preserve stack pairing rather than relying on finalization to repair an incorrect order.
    pub fn leave_function(&mut self, function: MirFunctionId) {
        let Some(active) = self.active_calls.pop() else {
            return;
        };
        debug_assert_eq!(active.function, function);
        let elapsed_ns = duration_ns(active.started.elapsed());
        let self_ns = elapsed_ns.saturating_sub(active.child_ns);
        let key = self.key_for_function(function);
        self.record_function(key, elapsed_ns, self_ns, active.counts_call);
        if let Some(parent) = self.active_calls.last_mut() {
            parent.child_ns = parent.child_ns.saturating_add(elapsed_ns);
        }
    }

    /// Stable key for an observed function, falling back to the root module for a function absent
    /// from the program's name table.
    fn key_for_function(&self, function: MirFunctionId) -> FunctionKey {
        self.function_names
            .get(&function)
            .cloned()
            .unwrap_or_else(|| FunctionKey {
                module: "root".to_owned(),
                name: format!("f{}", function.0),
            })
    }

    /// Merge a segment into its module/name row, creating the row on first observation.
    fn record_function(
        &mut self,
        key: FunctionKey,
        duration_ns: u64,
        self_ns: u64,
        counts_call: bool,
    ) {
        self.functions
            .entry(key)
            .or_insert_with(FunctionAccumulator::new)
            .record(duration_ns, self_ns, counts_call);
    }

    /// Capture the dispatch start before intrinsic evaluation, including nested MIR work.
    pub fn begin_intrinsic() -> Instant {
        Instant::now()
    }

    /// Record elapsed time since `started` under the diagnostic operation name. The caller must
    /// record both successful and failed dispatch results before propagating the result; this
    /// collector cannot observe a dispatch that exits without a matching recording call.
    pub fn record_intrinsic(&mut self, name: String, started: Instant) {
        self.intrinsics
            .entry(name)
            .or_insert_with(IntrinsicAccumulator::new)
            .record(duration_ns(started.elapsed()));
    }

    /// Record a synthetic duration for the focused collector tests.  Runtime production paths use
    /// `enter_function`/`leave_function`, so this helper does not alter the clock or execution
    /// boundary.
    #[cfg(any(test, feature = "test-support"))]
    pub fn record_function_sample(
        &mut self,
        function: MirFunctionId,
        duration_ns: u64,
        self_ns: u64,
    ) {
        let key = self.key_for_function(function);
        self.record_function(key, duration_ns, self_ns, true);
    }

    /// Inject a deterministic dispatch duration without reading the wall clock for collector tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn record_intrinsic_sample(&mut self, name: &str, duration_ns: u64) {
        self.intrinsics
            .entry(name.to_owned())
            .or_insert_with(IntrinsicAccumulator::new)
            .record(duration_ns);
    }

    /// Consume the collector, close remaining active segments and return only observed rows.
    /// Sorting removes hash iteration order from the snapshot; measured wall-clock times themselves
    /// are not reproducible. Unmatched entries are timed through this finalization point.
    pub fn finish(mut self) -> RunnerStats {
        // A normally completed run has an empty stack.  Close any frames left by a runtime failure
        // as a final defensive boundary, so every entry still has a paired sample even if a future
        // caller forgets runner cleanup.
        while let Some(active) = self.active_calls.last() {
            let function = active.function;
            self.leave_function(function);
        }
        let mut functions = self
            .functions
            .into_iter()
            .map(|(key, value)| value.into_stats(key))
            .collect::<Vec<_>>();
        functions.sort_by(|left, right| {
            left.module
                .cmp(&right.module)
                .then_with(|| left.name.cmp(&right.name))
        });
        let mut intrinsics = self
            .intrinsics
            .into_iter()
            .map(|(name, value)| value.into_stats(name))
            .collect::<Vec<_>>();
        intrinsics.sort_by(|left, right| left.name.cmp(&right.name));
        RunnerStats {
            functions,
            intrinsics,
        }
    }
}

/// Prefer carried package identity; fall back to the shared MIR spelling in module `root`. The
/// spelling is an aggregation label, not a guarantee of uniqueness across function IDs.
fn function_key(
    function: &MirFunction,
    names: &radix_mir::names::MirNames<'_>,
    context: &MirValidationContext<'_>,
) -> FunctionKey {
    if let Some(identity) = function
        .source
        .and_then(|source| context.external_function_identities.get(&source))
    {
        return FunctionKey {
            module: if identity.module_path.is_empty() {
                "root".to_owned()
            } else {
                identity.module_path.join("::")
            },
            name: identity.name.clone(),
        };
    }
    // `MirNames` owns the same O(F) spelling table used by emitters.  Source functions without
    // package identity and synthetic entry functions both use its stable spelling, under the root
    // module.
    FunctionKey {
        module: "root".to_owned(),
        name: names.function(function),
    }
}

/// Convert elapsed time to the public nanosecond carrier, saturating if it exceeds `u64`.
fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Human-readable intrinsic aggregation name. Categories such as conversion and provider share one
/// row across payloads; collection/gradient names derive from their debug variant spellings.
pub fn intrinsic_name(intrinsic: &MirIntrinsic) -> String {
    match intrinsic {
        MirIntrinsic::Diagnostic(kind) => format!("diagnostic.{}", diagnostic_name(*kind)),
        MirIntrinsic::Assert => "assert".to_owned(),
        MirIntrinsic::FormatString { .. } => "format_string".to_owned(),
        MirIntrinsic::FormatValue { .. } => "format_value".to_owned(),
        MirIntrinsic::Convert(_) => "convert".to_owned(),
        MirIntrinsic::Collection(op) => format!("collection.{}", debug_snake(op)),
        MirIntrinsic::CharClassification(predicate) => {
            format!("char_classification.{predicate:?}").to_lowercase()
        }
        MirIntrinsic::Atomic(op) => format!("atomic.{}", op.spelling()),
        MirIntrinsic::Complex(op) => format!("complex.{}", op.name()),
        MirIntrinsic::Panic => "panic".to_owned(),
        MirIntrinsic::Abort => "abort".to_owned(),
        MirIntrinsic::Provider(_) => "provider".to_owned(),
        MirIntrinsic::ChannelOpen => "sermo_open".to_owned(),
        MirIntrinsic::ChannelSetOpener => "sermo_set_opener".to_owned(),
        MirIntrinsic::Channel(op) => format!("sermo.{}", sermo_name(op)),
        MirIntrinsic::ReadLine => "read_line".to_owned(),
        MirIntrinsic::ReadAll => "read_all".to_owned(),
        MirIntrinsic::Suspend => "cede".to_owned(),
        MirIntrinsic::EligibilityScope(_) => "eligibility_scope".to_owned(),
        MirIntrinsic::DeviceBlock(_) => "device_block".to_owned(),
        MirIntrinsic::GpuBuiltin(_) => "gpu_builtin".to_owned(),
        MirIntrinsic::CursorStream(_) => "cursor_stream".to_owned(),
        MirIntrinsic::Gradient(op) => format!("gradient.{}", debug_snake(op)),
        MirIntrinsic::TypeCheck(_) => "type_check".to_owned(),
        MirIntrinsic::TensorShapeCheck(_) => "tensor_shape_check".to_owned(),
        MirIntrinsic::ScaledContraction(_) => "scaled_contraction".to_owned(),
        MirIntrinsic::TensorShapeSize(_) => "tensor_shape_size".to_owned(),
        MirIntrinsic::TensorEdgePolicy(_) => "tensor_limes".to_owned(),
        MirIntrinsic::ThreadReduce(_) => "filum_sum".to_owned(),
        MirIntrinsic::Scan(_) => "scan".to_owned(),
        MirIntrinsic::Duplicate => "duplicate".to_owned(),
        MirIntrinsic::Pow => "pow".to_owned(),
        MirIntrinsic::TensorLift(op) => format!("tensor_lift.{}", op.name()),
        MirIntrinsic::VectorOp(op) => format!("vector_op.{}", op.name()),
        MirIntrinsic::HostLaneLaunch(_) => "host_lane_launch".to_owned(),
        MirIntrinsic::ShapedCompare(compare) => format!("shaped_compare.{}", compare.op.name()),
        MirIntrinsic::TensorPermute(_) => "tensor_permute".to_owned(),
    }
}

/// Nonlocalized diagnostic-kind suffix used in intrinsic row keys.
fn diagnostic_name(kind: MirDiagnosticKind) -> &'static str {
    match kind {
        MirDiagnosticKind::Print => "nota",
        MirDiagnosticKind::Debug => "vide",
        MirDiagnosticKind::Warn => "mone",
        MirDiagnosticKind::Write => "scribe",
    }
}

/// Conversation operation suffix; payload type parameters do not create separate rows.
fn sermo_name(op: &MirSermoOp) -> &'static str {
    match op {
        MirSermoOp::ReleaseStorage => "release_storage",
        MirSermoOp::ResourceId => "resource_id",
        MirSermoOp::ResourceIdFailed => "resource_id_failed",
        MirSermoOp::ResourceIdError => "resource_id_error",
        MirSermoOp::SendView => "view_meus",
        MirSermoOp::ReceiveView => "view_tuus",
        MirSermoOp::Send => "send",
        MirSermoOp::Flush => "flush",
        MirSermoOp::Finish => "finish",
        MirSermoOp::Close => "close",
        MirSermoOp::CloseFailed => "close_failed",
        MirSermoOp::CloseError => "close_error",
        MirSermoOp::Receive { .. } => "receive",
        MirSermoOp::Cursor { .. } => "cursor",
        MirSermoOp::DrainCursor => "drain_cursor",
    }
}

/// Turn a debug variant spelling into an ASCII snake-style suffix, dropping other characters.
fn debug_snake<T: std::fmt::Debug>(value: &T) -> String {
    let raw = format!("{value:?}");
    let mut out = String::with_capacity(raw.len());
    for (index, ch) in raw.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if index > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_ascii_alphanumeric() {
            out.push(ch);
        }
    }
    out
}
