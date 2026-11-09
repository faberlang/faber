//! In-process execution of validated MIR, without emitting or loading target code.
//!
//! This file owns run configuration, diagnostic transport, prepared program indexes, call frames,
//! statement/terminator execution, place access, and scalar operator dispatch. HIR analysis lives
//! upstream in `radix-semantic`; `radix-mir-lower` produces MIR and `radix-mir` validates it.
//! `fast_plan` decodes selected statements without replacing the generic executor. Intrinsics live
//! in `runtime` and its siblings, runtime carriers in [`value`], and process capabilities behind
//! [`Host`] and [`serve_route`]. Product routing, artifact loading, diagnostic rendering, and
//! serialization of statistics belong to callers; this crate does not compile target code.
//! This file keeps the statement loop and value evaluation; other `Runner` execution methods
//! live in `frames`, `kernel_calls`, `calls`, `operand_facts`, `constants`, `extents`, `place`
//! and `operators`.
//!
//! Public execution APIs borrow a [`ValidatedMir`] together with a mutable host. The token's
//! program, type table, interner, field maps, closure environments, and display metadata must come
//! from the same lowering or image-loading context. An interner is required even for otherwise
//! numeric MIR. Function IDs are program-local; local/temp IDs index a function's declared storage.
//! Block lookup uses block IDs, not vector positions; execution starts at block zero. Entry APIs
//! resolve the explicit entry through `radix_mir::names::MirNames`, never an arbitrary first
//! function. Function APIs supply no arguments: parameter cells start as [`Value::Unit`]. Use
//! [`kernel_lanes`] for device-form execution with explicit arguments and invocation coordinates.
//!
//! Each run owns its frames and literal caches, while [`RunnerPrepared`] can share immutable
//! indexes within a thread. Reads clone carriers, which can retain shared container storage; stores
//! copy register-class vectors/matrices and narrow bare `f32` cells. Normal completion closes
//! frames in reverse storage order and finishes any dispatcher before returning an outcome.
//! Validation does not prove that every operation or host capability is supported: unsupported
//! operations and dynamic failures return structured [`RunnerError`] values rather than placeholder
//! results.
//!
//! [`run_entry`] and [`run_function`] have no step budget or deadline. Bounded variants apply a
//! default budget when passed `None`; a step counts a basic-block visit in the main execution loop,
//! not an instruction or a bound on time spent inside a host/intrinsic operation. Detached
//! conversion recovery regions do not consume visits themselves; their nested calls do. Deadlines
//! are cooperative, not preemption. Calls have a separate [`MAX_CALL_DEPTH`] guard. Ordinary run
//! wrappers refuse compute-stage roots and calls by default; [`RunnerKernelPolicy`] selects
//! sequential execution or dispatch. Unannotated dispatch also requires dynamic eligibility
//! permission and a dispatcher claim. Statistics APIs retain runtime errors beside their snapshots;
//! setup failures use the outer `Err`. [`evaluate_function`] preserves a returned value or
//! alternate-exit payload and has a separate root-admission path.
//!
//! Execution may print, read input, access files or networks, or launch processes through the
//! chosen host/routes/dispatcher; it is not a sandbox and does not roll back effects on failure.
//! Host abort and exit methods do not return, and these APIs do not catch host panics (`BufferHost`
//! uses panics for those methods). Only [`run_entry_with_process_exit`] translates a normal integer
//! entry return into a host exit. Callers manage shared leaf state with [`reset_execution_state`]
//! when needed.

#![allow(clippy::too_many_lines)]

/// Structural runner lowerability and runtime-ABI dispatch classification; not execution proof.
pub mod capability;
mod conversio;
mod cursor;
mod decimal;
/// Typed dense tensor backing storage and host/device byte representations.
pub mod dense;
mod device_block;
mod eligibility;
#[cfg(test)]
mod eligibility_test;
mod exact_int;
mod fast_plan;
#[cfg(test)]
mod fast_plan_test;
mod filum_grid;
#[cfg(test)]
#[path = "filum_grid_test.rs"]
mod filum_grid_tests;
mod float_sum;
mod host;
/// Exact arbitrary-precision integer carriers, operations, and resource ceilings.
pub mod inf;
/// Device dispatch, deferred-fault delivery, and tensor residency interfaces.
pub mod kernel_dispatch;
/// Execution of device-form MIR with explicit arguments and global invocation coordinates.
pub mod kernel_lanes;
/// Kernel-call snapshots and comparison of reference and dispatched results.
pub mod kernel_trace;
#[cfg(test)]
mod kernel_trace_test;
#[cfg(test)]
mod regex_literal_raw_test;
mod regex_program;
mod routes;
mod run_tier;
mod runtime;
mod scan;
/// Conversation routing, stream terminals, and reference-counted resource lifetimes.
pub mod sermo;
#[cfg(test)]
mod shape_size_test;
/// Per-thread deterministic shuffle configuration and random selection.
pub(crate) mod shuffle;
/// Opt-in execution measurements; artifact formatting is left to callers.
pub mod stats;
/// Typed implicit-store policy checks used by conversion execution.
pub mod store;
mod tensor_edge;
mod tensor_lift;
mod text_slice;
/// Runtime value carriers, sharing/copying rules, rendering, and numeric helpers.
pub mod value;

// `Runner` execution methods by concern.
mod calls;
mod constants;
mod extents;
mod frames;
mod kernel_calls;
mod operand_facts;
mod operators;
mod place;

/// Classification APIs owned by [`capability`]; a structural verdict does not execute MIR.
pub use capability::{RunnerDispatchStatus, classify_runner_lowerability, runner_dispatch_status};
/// Bounded behavioral classifier implemented in `run_tier`, using a trapping host.
pub use run_tier::{classify_run_tier, classify_run_tier_with_kernel_execution};

/// Host capability contract and buffered/process implementations, defined in `host.rs`.
pub use conversio::{DenseDecodeError, decode_dense_tensor};
pub use host::{BufferHost, Host, StdioHost};
/// Integer resource limits and their stable failure identity, defined in [`inf`].
pub use inf::{
    RUNNER_INF_BIT_CEILING, RUNNER_INF_MUL_WORK_CEILING, RUNNER_ISSUE_INF_SIZE_EXHAUSTED,
};
/// Reset shared native-leaf state between independent program executions.
///
/// Delegates to `faber_leaf::reset_execution_state`: resets entropy seeding, argument overrides
/// for this thread and the process, network/database handle registries, and prior machine samples.
/// Database cleanup can wait for session owners. This is not a reset of a live runner, host,
/// dispatcher, or the thread's shuffle generator, nor a rollback of files, environment, working
/// directory, or completed external effects. Resets are not atomic; callers must first quiesce
/// executions using shared leaf resources. Entry points do not call this automatically.
pub fn reset_execution_state() {
    faber_leaf::reset_execution_state();
}
/// Host conversation-route adapter implemented in `routes.rs`.
pub use routes::serve_route;
/// Runtime carriers and display context defined in [`value`].
pub use runtime::{recoverable_shape_expression_value, tensor_value_kind};
/// Configure this thread's shuffle generator; implementation lives in `shuffle.rs`.
pub use shuffle::configure_shuffle_seed;
/// Execution measurement carriers defined in [`stats`].
pub use stats::{FunctionStats, IntrinsicStats, RunnerStats};
pub use value::{FieldOrder, MapKey, Text, Value};

/// Sum floating-point and integer scalar values with the runner's exact binary64 accumulator.
///
/// Integer terms are first converted to binary64, as they are for collection `.sum()` when the
/// result is floating-point. Invalid element carriers and accumulator failures return a structured
/// runner error with a default source span, suitable for host adapters without MIR locations.
///
/// # Errors
///
/// Returns an error if any element is nonnumeric or the exact accumulator cannot produce a result.
pub fn exact_float_sum(values: impl IntoIterator<Item = Value>) -> Result<f64, RunnerError> {
    float_sum::sum_float_values(values, Span::default())
}

use fast_plan::{FastBlock, FastOp, FastOpKind, FastOperand, PlanSlot};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirBinOp, MirBlock, MirBlockId, MirCallee,
    MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirFunctionIndex,
    MirKernelShaderStage, MirLocalId, MirOperand, MirParamMode, MirPlace, MirPlaceBase, MirProgram,
    MirProjection, MirStatement, MirStatementKind, MirSwitchCase, MirTempId, MirTerminatorKind,
    MirType, MirUnOp, MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{IndexExpr, NumericWidth, Primitive, RuntimeExtentId, Type, TypeId, TypeTable};
use regex_program::RegexProgram;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;
use value::{
    GradientStorage, add_values, compare_values, decimal_numeric_binop, decimal_scale_factor,
    int_bitwise_binop, modular_word_bitnot, modular_word_bitwise_binop,
    modular_word_compare_values, modular_word_neg, modular_word_numeric_binop,
    modular_zero_divisor, numeric_binop, round_float, values_equal,
};

/// Human-readable unsupported prefix; consumers classify by code/arguments, not this text.
pub(crate) const RUNNER_UNSUPPORTED_PREFIX: &str = "faberscript unsupported";

/// Stable diagnostic code for operations outside the runner's supported execution surface.
pub(crate) const RUNNER_CODE_UNSUPPORTED: &str = "runner_unsupported";

/// Diagnostic class for runner failures, including runtime traps and malformed execution state.
pub(crate) const RUNNER_CODE_INTERNAL: &str = "runner_internal";

/// Stable diagnostic code for recoverable conversion failures: malformed
/// source text or a value outside the target width. The `cape`
/// classifier keys on this code, never on the rendered message.
pub(crate) const RUNNER_CODE_CONVERSION: &str = "runner_conversion";

/// Malformed input to the failable JSON parser follows its text alternate exit.
pub(crate) const RUNNER_JSON_PARSE_FAILED: &str = "runner_json_parse_failed";

/// A flat `lista` whose length does not fill the target tensor's shape
/// (`ys ↦ tensor<E, [..]>`, `tensor.construct`). It is a recoverable
/// conversion failure carrying the `expected` and `actual` element counts,
/// like every other `↦` failure: `⊥`, `fac … cape` and `⇥` see it.
pub(crate) const RUNNER_CONVERSION_LENGTH_MISMATCH: &str = "conversion_length_mismatch";
/// A statement of a conversion's recovery region left the frame (its failure
/// followed the alternate exit). The frame is already popped, so the
/// conversion statement reports `FrameReturned` instead of writing a result.
pub(crate) const RUNNER_RECOVERY_FRAME_RETURNED: &str = "runner_recovery_frame_returned";
/// Two live lists of an elementwise operator differ in length (hard error).
pub(crate) const RUNNER_LISTA_LENGTH_MISMATCH: &str = "runner_lista_elementwise_length_mismatch";
/// The same mismatch between two bounded lists is a recoverable runtime
/// failure, like a push at capacity.
pub(crate) const RUNNER_BOUNDED_LISTA_LENGTH_MISMATCH: &str =
    "runner_bounded_lista_elementwise_length_mismatch";

/// Stable diagnostic identity for refusing execution of a device-annotated
/// function. The runner's execution policy keys on MIR shader-stage metadata,
/// not on source names or rendered diagnostic text.
pub const RUNNER_KERNEL_REFUSED_ISSUE: &str = "runner_kernel_refused";

/// Whether the runner executes functions carrying the compute shader stage (`@ kernel`).
///
/// Default entry points select [`RunnerKernelPolicy::Refuse`]. `Execute` runs a compute-stage
/// function with sequential host interpretation, not a parallel device launch. `Dispatch` routes
/// calls through a supplied dispatcher. An unannotated synchronous call dispatches only while
/// eligibility permission is active and the dispatcher claims its evaluated arguments. Explicit
/// compute-stage identity comes from MIR metadata, never source spelling or diagnostic text. This
/// policy does not establish device support, supply lane builtins, or provide a dispatcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunnerKernelPolicy {
    /// A call to a compute-stage function stops the run with
    /// [`RUNNER_KERNEL_REFUSED_ISSUE`].
    #[default]
    Refuse,
    /// Interpret compute-stage calls sequentially on the host, without creating a lane grid.
    Execute,
    /// A nested call to a compute-stage function is handed to the run's
    /// [`kernel_dispatch::KernelDispatcher`] instead of being refused or
    /// executed locally. Device completion/fault delivery can be deferred by handled blocks.
    /// The caller must supply a dispatcher through a dispatcher-capable entry point, such as
    /// [`run_function_with_kernel_dispatcher`]. Selecting this policy does not dispatch the
    /// directly entered root; use a host root whose body calls the device function.
    Dispatch,
}

/// Stable diagnostic identity for a step-budget stop. The step count is a
/// message fact and never part of the identity: a caller that bounds an
/// execution keys on this, not on the rendered wording.
pub const RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED: &str = "runner_interpreter_step_budget_exhausted";

/// Stable diagnostic identity for a wall-clock deadline stop.
pub const RUNNER_ISSUE_WALL_CLOCK_TIMEOUT: &str = "runner_wall_clock_timeout_exceeded";

/// Maximum active-frame depth accepted by ordinary nested Faber calls, including the root.
///
/// `invoke_call` refuses a new local frame when this many frames are already active, reporting
/// [`RUNNER_ISSUE_CALL_DEPTH_EXCEEDED`]. It grows native stack on demand for admitted calls;
/// dispatched calls do not push local frames and do not consume this depth allowance.
pub const MAX_CALL_DEPTH: usize = 10_000;

/// Stable diagnostic identity for a call nested deeper than
/// [`MAX_CALL_DEPTH`].
pub const RUNNER_ISSUE_CALL_DEPTH_EXCEEDED: &str = "runner_call_depth_exceeded";

/// Native stack left, in bytes, below which a call grows the stack.
const NATIVE_STACK_RED_ZONE: usize = 256 * 1024;

/// Size, in bytes, of each native stack segment a call grows by.
const NATIVE_STACK_SEGMENT: usize = 8 * 1024 * 1024;

/// Issue stem for the unsupported family; identity comes from the structured
/// code + feature arg, never from parsing the prose message.
const RUNNER_ISSUE_UNSUPPORTED_STEM: &str = "runner_faberscript_unsupported";

/// Structured execution diagnostic surfaced to callers without rendering or emission.
///
/// Classify by `code`, `issue`, and named `args`, not `message` text. Constructors only build data:
/// they neither report a diagnostic nor terminate the host. Fields are public so adapters can add
/// facts, but changing identity fields can change recovery and exit-status classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerError {
    /// Human-readable detail; not a stable classification key or localized rendering contract.
    pub message: String,
    /// Issue identity, either explicitly supplied or derived by a constructor's slug rule.
    pub issue: String,
    /// Source byte range carried from MIR; a default span means no more precise range was supplied.
    pub span: Span,
    /// Diagnostic class, including unsupported, internal/trap, and recoverable conversion failures.
    pub code: &'static str,
    /// Named identity facts (for example `feature`, `identity`, or `detail`), in insertion order.
    /// Empty means no facts were attached; duplicate names are permitted and [`Self::arg`] reads
    /// the first. Some names, such as `fault_kind`, also affect failure routing or exit status.
    pub args: Vec<(String, String)>,
}

#[cfg(test)]
thread_local! {
    /// Test seam: how many `RunnerError::internal` values this thread has built.
    pub(crate) static INTERNAL_ERRORS_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Lowercase identifier fragment for a structured fact value.
fn runner_slug(value: &str) -> String {
    runner_issue(value).trim_start_matches("runner_").to_owned()
}

impl RunnerError {
    /// Describe an unsupported `feature` at `span`, retaining its original text as a named fact.
    ///
    /// The issue appends an ASCII-normalized feature slug to the unsupported issue stem; distinct
    /// feature spellings can normalize to the same slug, so retain the structured fact as well.
    #[must_use]
    pub fn unsupported(span: Span, feature: &str) -> Self {
        // WHY: identity derives from the structured code + `feature` arg, not
        // from the prose message; non-renderer tests assert `issue`, not prose.
        let message = format!("{RUNNER_UNSUPPORTED_PREFIX}: {feature}");
        let issue = format!("{RUNNER_ISSUE_UNSUPPORTED_STEM}_{}", runner_slug(feature));
        Self {
            message,
            issue,
            span,
            code: RUNNER_CODE_UNSUPPORTED,
            args: vec![("feature".to_owned(), feature.to_owned())],
        }
    }

    /// Build an internal/trap-class diagnostic with a `detail` fact containing the message.
    ///
    /// The issue is derived from the message's ASCII identifier fragments. Prefer
    /// [`Self::internal_with_issue`] when identity must remain independent of message wording.
    pub fn internal(span: Span, message: impl Into<String>) -> Self {
        // WHY: identity derives from the structured `detail` arg, not from
        // parsing the rendered prose message field.
        #[cfg(test)]
        INTERNAL_ERRORS_BUILT.with(|built| built.set(built.get() + 1));
        let message = message.into();
        let issue = format!("runner_{}", runner_slug(&message));
        Self {
            issue,
            span,
            code: RUNNER_CODE_INTERNAL,
            args: vec![("detail".to_owned(), message.clone())],
            message,
        }
    }

    /// Build an internal/trap-class diagnostic using an explicit issue identity and no facts.
    ///
    /// The issue is copied verbatim, without slug normalization; the caller chooses its stability.
    /// Additional facts can be appended to [`Self::args`] before returning the error.
    pub fn internal_with_issue(
        span: Span,
        message: impl Into<String>,
        issue: &'static str,
    ) -> Self {
        Self {
            message: message.into(),
            issue: issue.to_owned(),
            span,
            code: RUNNER_CODE_INTERNAL,
            args: Vec::new(),
        }
    }

    /// Recoverable conversion failure with a stable named issue, for a failure
    /// whose identity is a structured fact (the caller adds its `args`) rather
    /// than a slug of the message.
    pub(crate) fn conversion_with_issue(
        span: Span,
        message: impl Into<String>,
        issue: &'static str,
    ) -> Self {
        Self {
            message: message.into(),
            issue: issue.to_owned(),
            span,
            code: RUNNER_CODE_CONVERSION,
            args: Vec::new(),
        }
    }

    /// Recoverable conversion failure (`cape`-able): malformed source text or a
    /// value outside the target width.
    ///
    /// Carries `RUNNER_CODE_CONVERSION` so the caller classifies it from the
    /// structured code instead of the message wording.
    pub(crate) fn conversion(span: Span, message: impl Into<String>) -> Self {
        let message = message.into();
        let issue = format!("runner_{}", runner_slug(&message));
        Self {
            args: vec![("detail".to_owned(), message.clone())],
            issue,
            span,
            code: RUNNER_CODE_CONVERSION,
            message,
        }
    }

    /// Borrow the first fact named `name`; `None` means that no such key is attached.
    /// An attached empty string is `Some("")`, not absence.
    #[must_use]
    pub fn arg(&self, name: &str) -> Option<&str> {
        self.args
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    /// Process exit status of a run this error ends: the sysexits class of the
    /// failure (`radix_runtime_contract::trap`). A leaf failure takes the class
    /// of its `IoFault` variant (`fault_kind`; a leaf failure also carries the
    /// conversion code, so the variant is read first), any other conversion
    /// failure 65, and every other failure the program-logic class 70. The
    /// class never comes from the message wording.
    #[must_use]
    pub fn exit_status(&self) -> i32 {
        use radix_runtime_contract::trap::{TrapKind, exit_status, io_fault_kind};
        let kind = match self.arg("fault_kind") {
            Some(variant) => io_fault_kind(variant).unwrap_or(TrapKind::ProgramLogic),
            None if self.is_conversion_failure() => TrapKind::Conversion,
            None => TrapKind::ProgramLogic,
        };
        exit_status(kind)
    }

    /// Classify recoverable conversion failures solely by their structured diagnostic class.
    fn is_conversion_failure(&self) -> bool {
        // Malformed text and width overflow both use this channel; wording can change without
        // changing recovery behavior.
        self.code == RUNNER_CODE_CONVERSION
    }
}

/// Construct the named kernel-policy refusal without consulting source names.
fn kernel_refused(span: Span) -> RunnerError {
    RunnerError::internal_with_issue(
        span,
        "runner refuses execution of @ kernel function; this route does not run kernels, pass `--device cpu` to run them on the CPU",
        RUNNER_KERNEL_REFUSED_ISSUE,
    )
}

/// Normalize diagnostic detail to an ASCII issue suffix: lowercase alphanumerics separated by
/// underscores, prefixed with `runner`. Empty/non-ASCII-only detail can collapse to the prefix.
fn runner_issue(message: &str) -> String {
    let mut issue = String::from("runner");
    let mut separated = false;
    for ch in message.chars() {
        if ch.is_ascii_alphanumeric() {
            if !separated {
                issue.push('_');
            }
            issue.push(ch.to_ascii_lowercase());
            separated = true;
        } else if !issue.ends_with('_') {
            issue.push('_');
            separated = true;
        }
    }
    issue.trim_end_matches('_').to_string()
}

/// Only these shape-check issues may be diverted into a following failable call's text channel.
fn is_recoverable_shape_failure(error: &RunnerError) -> bool {
    matches!(
        error.issue.as_str(),
        "runner_tensor_shape_mismatch" | "runner_tensor_shape_invalid_extent"
    )
}

/// Recognize the lowering pattern in which a shape guard checks the following call's arguments.
/// The caller additionally requires this to be the block's final statement; unrelated guards must
/// fail in their own frame rather than stealing the call's alternate-exit edge.
fn shape_guard_precedes_try_call(
    statement: &radix_mir::MirStatement,
    terminator: &MirTerminatorKind,
) -> bool {
    let MirTerminatorKind::TryCall { args, .. } = terminator else {
        return false;
    };
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        return false;
    };
    matches!(
        &call.intrinsic,
        radix_mir::MirIntrinsic::TensorShapeCheck(_)
    ) && call.args.get(..args.len()) == Some(args.as_slice())
}

/// Whether the tensor-fill result is dropped: the statement posture of
/// `t.fill(v);`. The MIR lowering gives every value-returning call a temp
/// destination, so the posture is read off the temp's uses: a destination the
/// rest of the block never reads (and the terminator never consumes) is the
/// discarded fill, and the documented mutation statement applies. The scan is
/// conservative within the block: any later read keeps the bound fresh-result
/// posture. It is a same-block scan, not whole-function liveness: a read of the
/// temp from another block is not seen, and this treats the fill as dropped.
fn fill_result_is_dropped(
    statement: &radix_mir::MirStatement,
    block: &radix_mir::MirBlock,
    index: usize,
) -> bool {
    let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
        return false;
    };
    if !matches!(
        &call.intrinsic,
        radix_mir::MirIntrinsic::Collection(MirCollectionOp::TensorFill)
    ) {
        return false;
    }
    let Some(place) = destination else {
        return true;
    };
    // A named local or projected destination is a real binding.
    let MirPlaceBase::Temp(dest) = place.base else {
        return false;
    };
    if !place.projections.is_empty() {
        return false;
    }
    let mut reads = TempReads {
        temp: dest,
        found: false,
    };
    for later in block.statements.iter().skip(index + 1) {
        radix_mir::visit::walk_stmt(&mut reads, later);
    }
    radix_mir::visit::walk_terminator(&mut reads, &block.terminator);
    !reads.found
}

/// Finds any read of one temp. It rides the exhaustive MIR visitor rather than
/// re-listing every operand-bearing node: the hand-rolled predecessor skipped
/// `Option`/`Closure` values, so a bound fill stored into a nullable binding
/// (`Some(temp)`) was misread as a dropped statement and mutated its source.
struct TempReads {
    temp: MirTempId,
    found: bool,
}

impl radix_mir::visit::MirVisitor for TempReads {
    fn visit_operand(&mut self, operand: &MirOperand) {
        let reads_temp = match operand {
            MirOperand::Temp(id) => *id == self.temp,
            MirOperand::Place(place) => {
                matches!(place.base, MirPlaceBase::Temp(id) if id == self.temp)
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => false,
        };
        self.found |= reads_temp;
        radix_mir::visit::walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        // A plain destination write is not a read, but a projected write
        // (`temp[i] ← x`) mutates the temp's own storage.
        let writes_through = !place.projections.is_empty()
            && matches!(place.base, MirPlaceBase::Temp(id) if id == self.temp);
        self.found |= writes_through;
        radix_mir::visit::walk_place(self, place);
    }
}

/// A mutable parameter's direct reference to storage in a still-live caller frame.
#[derive(Debug, Clone)]
struct PlaceAlias {
    /// Frame containing the caller place. The caller remains on the stack for
    /// the lifetime of the callee frame, so this is a stable in-runner cell.
    frame: usize,
    /// Only the base is kept: an alias is created for a projection-free
    /// caller place, so there are no projections to replay.
    base: MirPlaceBase,
}

/// One active or suspended function invocation. Slots are function-local and can be rewritten;
/// cached value IDs support validated same-block reads, not a cross-block SSA guarantee.
struct Frame {
    /// Inherited dispatch permission plus lexical scope depth; async/generator calls start fresh.
    eligibility: eligibility::EligibilityPermission,
    function: MirFunctionId,
    /// PERF: the function's prepared slot table, shared by refcount so
    /// operand/store paths read layout facts without hashing the function id.
    slots: Rc<FunctionSlots>,
    /// Slot-indexed by `MirLocalId` (dense per function; `None` = never
    /// written). Gaps in sparse ID layouts also remain `None`; vectors avoid hashing on each read.
    locals: Vec<Option<Value>>,
    /// Mutable-reference parameter locals that borrow an unprojected caller place instead of owning
    /// a cloned scalar value.
    aliases: FxHashMap<MirLocalId, PlaceAlias>,
    /// Pending `mut` write-backs for projected caller places, applied when
    /// this frame returns normally. Unprojected mutable arguments use direct aliases instead;
    /// projected arguments need copy-in/copy-out because an alias stores only a base.
    /// Each entry is (caller frame index, caller place, callee local).
    mut_writebacks: Vec<(usize, MirPlace, MirLocalId)>,
    /// Slot-indexed by `MirTempId` (`None` = never written).
    temps: Vec<Option<Value>>,
    /// Statement results readable through `MirOperand::Value`. Filled by
    /// `Assign` only when `records_values` is set, and by the edge-callback
    /// argument slots.
    values: FxHashMap<MirValueId, Value>,
    /// `true` when the frame's function reads a `MirOperand::Value`; every
    /// other function skips the per-`Assign` value record.
    records_values: bool,
    /// Next block to visit, or the block containing a suspended generator's next statement.
    block: MirBlockId,
    /// First statement of `block` to run: nonzero only for a generator frame
    /// resumed after the yielding statement it was parked on.
    resume_at: usize,
    /// `true` once this generator frame has been parked at a `cede`, so its
    /// next push resumes the same call rather than starting a new one.
    resumed: bool,
    /// `true` while this frame runs a `@ cursor` generator whose `cede` parks
    /// the frame and hands the item to `Runner::yielded` rather than awaiting.
    is_generator: bool,
    /// Handled blocks open in this frame, innermost last (`fac … cape`,
    /// `fac omnia … cape`). Maintained by the device-block markers; empty for
    /// programs that never enter a handled-block marker.
    blocks: Vec<OpenBlock>,
}

impl Frame {
    /// Drop storage-bearing values in the same order MIR lexical cleanup uses:
    /// temps first, then locals, each in reverse declaration order. Database
    /// prepared writers must release before their owning transactions, or a
    /// transaction rollback can report `Busy` and leave the resource open.
    fn release_storage_reverse(&mut self) {
        // `MirOperand::Value` caches are implicit copies, not roots. Drop
        // them before the storage slots so they cannot prolong a lease after
        // its lexical owner is released.
        self.values.clear();
        for slot in self.temps.iter_mut().rev() {
            if let Some(value) = slot.take() {
                value.release_storage();
            }
        }
        for slot in self.locals.iter_mut().rev() {
            if let Some(value) = slot.take() {
                value.release_storage();
            }
        }
    }
}

/// One dynamically open handled block: the delivery target of a queued kernel error.
struct OpenBlock {
    /// Unique per dynamic entry, increasing; the owner tag of its launches.
    id: u64,
    /// Whether launches may defer error delivery until a later boundary.
    omnia: bool,
    /// Handler entry in the owning frame's function.
    handler: MirBlockId,
    /// Storage receiving the delivered error text before entering the handler.
    error_place: MirPlace,
    /// Lexical eligibility depth at entry, restored when fault delivery jumps to this handler.
    eligibility_depth: usize,
}

/// A language-level normal or alternate return, distinct from a runner/host failure.
enum CallOutcome {
    /// Normal result; `Value::Unit` represents a resultless return.
    Ok(Value),
    /// Payload returned on the callee's alternate-exit channel.
    Err(Value),
}

#[cfg(test)]
impl Frame {
    /// Test-frame seeding: grow the slot storage to hold `id` (hand-built
    /// fixtures may not declare every written slot).
    fn seed_local(&mut self, id: MirLocalId, value: Value) {
        let index = id.0 as usize;
        if self.locals.len() <= index {
            self.locals.resize(index + 1, None);
        }
        self.locals[index] = Some(value);
    }
}

/// Write one slot of a frame's slot-indexed storage. An id outside the
/// function's declared layout is an internal error (validation guarantees the
/// layout covers every written id).
#[inline]
pub(crate) fn write_slot(
    slots: &mut [Option<Value>],
    index: usize,
    value: Value,
    span: Span,
    kind: &str,
) -> Result<(), RunnerError> {
    match slots.get_mut(index) {
        Some(slot) => {
            *slot = Some(value);
            Ok(())
        }
        None => Err(RunnerError::internal(
            span,
            format!("write to undeclared {kind} slot {index}"),
        )),
    }
}

/// Per-function slot layout: the declared static type of every local and temp
/// id, indexed by the id (locals also cover `in`-parameter slots), plus the
/// parameter local ids a frame pre-seeds. Built once at construction so the
/// hot paths index a `Vec` instead of scanning the function's declarations
/// on each operand read. Missing entries represent holes or undeclared slots, not inferred types.
pub(crate) struct FunctionSlots {
    /// Local types, including parameter-only declarations; `None` marks an ID hole.
    locals: Vec<Option<TypeId>>,
    /// Temp types with the same hole convention as locals.
    temps: Vec<Option<TypeId>>,
    /// Parameter local IDs in declaration order; initial frames seed these cells with unit.
    param_locals: Vec<MirLocalId>,
    /// PERF: per local slot, whether this id is a parameter with no declared
    /// local. `operand_static_type` reads those as untyped (the pre-table
    /// lookup walked declared locals only), so the dense flag replaces the
    /// per-read `param_locals` scan plus `function.locals` search.
    param_only: Vec<bool>,
    /// `(local, mode)` of every parameter in declaration order, shared so a
    /// call reads it with a refcount bump instead of rebuilding a `Vec`.
    params: Rc<[(MirLocalId, MirParamMode)]>,
    /// Locals whose declared type is a bare `f32` (through aliases): a float
    /// stored there rounds to binary32. A `PolicyFloat` cell is not flagged;
    /// it keeps the bare float and its own store check.
    f32_locals: Vec<bool>,
    /// Temps whose declared type is a bare `f32`, like `f32_locals`.
    f32_temps: Vec<bool>,
}

impl FunctionSlots {
    /// PERF: all-empty layout for a function id the index missed.
    fn empty() -> Self {
        Self {
            locals: Vec::new(),
            temps: Vec::new(),
            param_locals: Vec::new(),
            param_only: Vec::new(),
            params: Rc::from(vec![]),
            f32_locals: Vec::new(),
            f32_temps: Vec::new(),
        }
    }

    /// Declared local type; `None` means an out-of-range ID or an undeclared hole.
    #[inline]
    pub(crate) fn local_ty(&self, id: MirLocalId) -> Option<TypeId> {
        self.locals.get(id.0 as usize).copied().flatten()
    }

    /// Declared temp type; `None` means an out-of-range ID or an undeclared hole.
    #[inline]
    pub(crate) fn temp_ty(&self, id: MirTempId) -> Option<TypeId> {
        self.temps.get(id.0 as usize).copied().flatten()
    }

    /// PERF: whether `id` is a parameter with no declared local, which
    /// `operand_static_type` reads as untyped; unknown IDs are not flagged.
    #[inline]
    fn local_param_only(&self, id: MirLocalId) -> bool {
        self.param_only.get(id.0 as usize).copied().unwrap_or(false)
    }

    /// Whether a local store must narrow a float carrier; unknown IDs are not flagged.
    #[inline]
    fn local_is_f32(&self, id: MirLocalId) -> bool {
        self.f32_locals.get(id.0 as usize).copied().unwrap_or(false)
    }

    /// Whether a temp store must narrow a float carrier; unknown IDs are not flagged.
    #[inline]
    fn temp_is_f32(&self, id: MirTempId) -> bool {
        self.f32_temps.get(id.0 as usize).copied().unwrap_or(false)
    }
}

/// `true` when `ty`, resolved through aliases, is the bare `f32` float type.
fn is_bare_f32(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32) => return true,
            _ => return false,
        }
    }
}

/// Precompute narrowing flags without conflating policy-float cells with bare `f32`.
fn f32_slot_flags(types: &TypeTable, slots: &[Option<TypeId>]) -> Vec<bool> {
    slots
        .iter()
        .map(|ty| ty.is_some_and(|ty| is_bare_f32(types, ty)))
        .collect()
}

/// Allocate through the largest declared ID (including sparse holes); no IDs require no slots.
fn slot_table_len(ids: impl Iterator<Item = u32>) -> usize {
    ids.map(|id| id as usize + 1).max().unwrap_or(0)
}

/// Build one coherent slot layout per function; local declarations override parameter types.
fn index_slot_types(
    program: &MirProgram,
    types: &TypeTable,
) -> FxHashMap<MirFunctionId, Rc<FunctionSlots>> {
    let mut table = FxHashMap::default();
    for function in &program.functions {
        let mut locals = vec![
            None;
            slot_table_len(
                function
                    .locals
                    .iter()
                    .map(|local| local.id.0)
                    .chain(function.params.iter().map(|param| param.local.0))
            )
        ];
        // Params first: a declared local wins the slot, matching the
        // locals-then-params lookup order this table replaces.
        let mut param_locals = Vec::with_capacity(function.params.len());
        let mut param_only = vec![false; locals.len()];
        for param in &function.params {
            locals[param.local.0 as usize] = Some(param.ty.semantic_id());
            param_locals.push(param.local);
            param_only[param.local.0 as usize] = true;
        }
        for local in &function.locals {
            locals[local.id.0 as usize] = Some(local.ty.semantic_id());
            // A declared local answers the static-type lookup even when the
            // slot is also a parameter.
            if let Some(flag) = param_only.get_mut(local.id.0 as usize) {
                *flag = false;
            }
        }
        let mut temps = vec![None; slot_table_len(function.temps.iter().map(|temp| temp.id.0))];
        for temp in &function.temps {
            temps[temp.id.0 as usize] = Some(temp.ty.semantic_id());
        }
        let f32_locals = f32_slot_flags(types, &locals);
        let f32_temps = f32_slot_flags(types, &temps);
        table.insert(
            function.id,
            Rc::new(FunctionSlots {
                locals,
                temps,
                param_locals,
                param_only,
                params: function
                    .params
                    .iter()
                    .map(|param| (param.local, param.mode))
                    .collect(),
                f32_locals,
                f32_temps,
            }),
        );
    }
    table
}

/// Whether statement execution may continue at the next statement of the original block.
enum StatementOutcome {
    /// The frame and block remain active and execution can continue.
    Continue,
    /// Recovery returned the frame, or device-fault routing redirected it to a handler. Abandon
    /// the original block's remaining statements and terminator; the frame need not be popped.
    FrameReturned,
}

/// Snapshot of a run that passed setup, with optional statistics and kernel tracing.
///
/// Setup checks the interner, requested function, and initial kernel-refusal policy; it does not
/// perform a whole-program capability scan. Setup failures use the execution API's outer `Err`.
/// After setup, recorded runtime errors remain beside the snapshot, allowing a caller to report
/// both. Host abort/exit and panics are not caught, so those paths produce no outcome. See the
/// crate-level execution contract for effects and limits.
#[derive(Debug, Clone, PartialEq)]
pub struct RunnerRunOutcome {
    /// `Ok(())` when no runner errors were recorded; otherwise errors in recorded order. This is
    /// not the function's returned value; a root alternate-exit payload is not exposed by this
    /// outcome. Use [`evaluate_function`] when the distinction between return channels matters.
    pub result: Result<(), Vec<RunnerError>>,
    /// Completed measurements; the default empty snapshot when collection was disabled.
    pub stats: RunnerStats,
    /// Conversation router counts read after active frames close. A surviving returned/shared
    /// handle can still retain a router slot at this snapshot.
    pub conversations: sermo::ConversationLedger,
    /// The entry's returned value, when the run completed a `Return` that
    /// carried one. A resultless `Return` stores `Some(Value::Unit)`, not `None`.
    /// `None` means no normal result remains (including an alternate return); this field alone
    /// does not establish success, so inspect [`Self::result`] as well.
    pub return_value: Option<Value>,
    /// The kernel calls captured by a traced run
    /// ([`run_function_with_kernel_trace`]); `None` when tracing was off.
    pub kernel_trace: Option<kernel_trace::KernelTrace>,
}

/// Interned raw pattern plus optional flags identify a compiled literal within one runner.
type RegexLiteralMap = FxHashMap<(Symbol, Option<Symbol>), Rc<RegexProgram>>;

/// The immutable whole-program indexes an interpreter reads: the block cache,
/// function and definition indexes, value and slot types, and the field
/// display indexes.
///
/// Construction scans the whole program and clones every block into the cache. Slot tables extend
/// through each function's largest declared local/temp IDs, including gaps. A caller launching the
/// same program repeatedly can build these indexes once and share them across runners; see
/// [`kernel_lanes::run_device_form_lanes_prepared`].
///
/// A prepared value is valid only for the `(program, context, types)` it was
/// built from; it holds `Rc` blocks, so it is per thread.
pub struct RunnerPrepared {
    /// Function-ID lookup valid only for the program used at construction.
    function_index: MirFunctionIndex,
    /// Source definition to function lookup, avoiding name resolution during calls.
    def_to_function: FxHashMap<DefId, MirFunctionId>,
    /// One owned clone per block; each loop visit only increments its reference count.
    block_cache: FxHashMap<(MirFunctionId, MirBlockId), Rc<CachedBlock>>,
    /// Value-id static types per function (`MirStatementKind::Assign`), for
    /// display-width resolution at diagnostics.
    value_types: FxHashMap<(MirFunctionId, MirValueId), MirType>,
    /// Functions whose body reads a `MirOperand::Value`; only their frames
    /// record `Assign` results.
    value_reading_functions: FxHashSet<MirFunctionId>,
    /// Declared local/temp slot types per function (O(1) id lookups). PERF:
    /// shared per frame, so operand and store paths read `frame.slots` without
    /// hashing the function id on every operation.
    slot_types: FxHashMap<MirFunctionId, Rc<FunctionSlots>>,
    /// Declared non-f64 float widths of struct fields, for width-aware display.
    field_float_widths: value::FieldFloatWidths,
    /// Struct and variant fields holding a `littera`, so display quotes them
    /// as chars and every other ascii-carried text as text.
    field_char_set: value::FieldCharSet,
    /// Declared raw-bits widths needed to retain leading hexadecimal zeroes during display.
    field_bits_widths: value::FieldBitsWidths,
    /// Struct and variant fields whose declared type holds a tuple, so display
    /// prints them as `iuncta [..]` at their element widths.
    field_tuple_parts: value::FieldTupleParts,
    /// PERF: width facts resolved once per semantic `TypeId`, indexed densely.
    /// `eval_binop`/`eval_value` ask for the effective, modular, or bits width
    /// of static types on every operation; the live `TypeTable` walk (alias
    /// chasing plus arena indexing) dominated arithmetic-heavy runs.
    width_facts: WidthFacts,
}

/// PERF: per-`TypeId` width facts, resolved once against the immutable type
/// table a program runs with. `TypeId` is a dense index into that table, so
/// each fact is one `Vec` read instead of a recursive `TypeTable` walk.
struct WidthFacts {
    /// The runner's `effective_width` (policy floats included), or `None`.
    effective: Vec<Option<NumericWidth>>,
    /// Alias-peeled modular-word width; `None` for every non-word type.
    modular: Vec<Option<NumericWidth>>,
    /// Direct `Type::Bits` width; `None` for other types (including aliases).
    bits: Vec<Option<radix_types::BitsWidth>>,
}

impl WidthFacts {
    /// Snapshot all addressable semantic types, keeping nonnumeric types as explicit misses.
    /// The table must remain unchanged while prepared indexes use these dense facts.
    fn build(types: &TypeTable) -> Self {
        let count = types.type_count();
        let mut effective = Vec::with_capacity(count);
        let mut modular = Vec::with_capacity(count);
        let mut bits = Vec::with_capacity(count);
        for index in 0..count {
            let Ok(type_index) = u32::try_from(index) else {
                // IDs cannot address arena entries beyond the u32 index space.
                effective.push(None);
                modular.push(None);
                bits.push(None);
                continue;
            };
            let ty = TypeId(type_index);
            effective.push(value::effective_width(types, ty));
            modular.push(modular_word_aliased(types, ty));
            bits.push(match types.get(ty) {
                Type::Bits(width) => Some(*width),
                _ => None,
            });
        }
        Self {
            effective,
            modular,
            bits,
        }
    }

    /// Cached `value::effective_width`; an out-of-range ID takes the live walk, which still
    /// requires that ID to belong to `types`. This fallback does not admit foreign metadata.
    #[inline]
    fn effective(&self, types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
        match self.effective.get(ty.0 as usize) {
            Some(fact) => *fact,
            None => value::effective_width(types, ty),
        }
    }

    /// Cached alias-peeled modular-word width, as `operand_modular_word_width` reads.
    #[inline]
    fn modular(&self, types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
        match self.modular.get(ty.0 as usize) {
            Some(fact) => *fact,
            None => modular_word_aliased(types, ty),
        }
    }

    /// Cached direct bits width, as `bits_width` reads.
    #[inline]
    fn bits(&self, types: &TypeTable, ty: TypeId) -> Option<radix_types::BitsWidth> {
        match self.bits.get(ty.0 as usize) {
            Some(fact) => *fact,
            None => match types.get(ty) {
                Type::Bits(width) => Some(*width),
                _ => None,
            },
        }
    }
}

/// PERF: alias-following `wrapping<W>` probe over the live table (the
/// `WidthFacts` builder and the out-of-range fallback). Aliases are well
/// founded by construction; a non-word leaf returns `None`.
fn modular_word_aliased(types: &TypeTable, mut ty: TypeId) -> Option<NumericWidth> {
    loop {
        match types.get(ty) {
            Type::ModularWord(width) => return Some(*width),
            Type::Alias(_, inner) => ty = *inner,
            _ => return None,
        }
    }
}

/// A cloned MIR block and optional per-statement execution plan from `fast_plan`.
/// `None` keeps the entire block generic; a present plan may interleave decoded and generic slots.
pub(crate) struct CachedBlock {
    /// Authoritative statements and terminator, also used for fallback and recovery execution.
    mir: MirBlock,
    /// Immutable decode decisions aligned with the statements in `mir`.
    fast: Option<Box<FastBlock>>,
}

impl RunnerPrepared {
    /// Index a coherent program and its companion metadata once for repeated execution.
    ///
    /// `context` and `types` must describe `program`'s IDs, fields, and declarations; callers using
    /// a validation token should pass its program, validation context, and context type table.
    /// Construction does not validate these relationships or admit execution. Type IDs must be
    /// valid in `types`, with well-founded aliases; mismatches are not promised a structured error.
    /// Blocks are cloned and decoded into optional statement plans; other indexes retain IDs/types,
    /// not mutable run state. Sparse slot IDs allocate through the largest ID, not just the number
    /// of declarations. Rebuild after any program/metadata change. No host calls, files, or
    /// processes are involved.
    ///
    /// # Panics
    ///
    /// Panics on an out-of-range type ID when consulting `types`. This constructor accepts bare
    /// MIR, so validation/coherence is a caller obligation rather than enforced by its signature.
    #[must_use]
    pub fn new(
        program: &MirProgram,
        context: &MirValidationContext<'_>,
        types: &TypeTable,
    ) -> Self {
        let mut def_to_function = FxHashMap::default();
        let mut block_cache = FxHashMap::default();
        let slot_types = index_slot_types(program, types);
        let width_facts = WidthFacts::build(types);
        for function in &program.functions {
            if let Some(def_id) = function.source {
                def_to_function.insert(def_id, function.id);
            }
            let slots = slot_types
                .get(&function.id)
                .map_or_else(|| Rc::new(FunctionSlots::empty()), std::rc::Rc::clone);
            for block in &function.blocks {
                let fast =
                    fast_plan::decode_fast_block(function, block, &slots, types, &width_facts);
                block_cache.insert(
                    (function.id, block.id),
                    Rc::new(CachedBlock {
                        mir: block.clone(),
                        fast,
                    }),
                );
            }
        }
        Self {
            function_index: program.function_index(),
            def_to_function,
            block_cache,
            value_types: index_value_types(program),
            value_reading_functions: index_value_reading_functions(program),
            slot_types,
            field_float_widths: index_field_float_widths(context, types),
            field_char_set: index_field_char_set(context, types),
            field_bits_widths: index_field_bits_widths(context, types),
            field_tuple_parts: index_field_tuple_parts(context, types),
            width_facts,
        }
    }
}

/// A runner's indexes: built for it alone, or shared with other runners.
enum PreparedRef<'a> {
    Owned(Box<RunnerPrepared>),
    Borrowed(&'a RunnerPrepared),
}

impl std::ops::Deref for PreparedRef<'_> {
    type Target = RunnerPrepared;

    #[inline]
    fn deref(&self) -> &RunnerPrepared {
        match self {
            Self::Owned(prepared) => prepared,
            Self::Borrowed(prepared) => prepared,
        }
    }
}

/// Mutable state of one interpreter execution over coherent borrowed program metadata.
///
/// Internal construction trusts validation and prepared-index coherence; public run APIs enforce
/// the token boundary. The host borrow is exclusive for the run, but values can share `Rc` storage
/// with returned values or a dispatcher. This object is thread-local, not a transferable executor.
pub(crate) struct Runner<'a, H: Host + ?Sized> {
    program: &'a MirProgram,
    prepared: PreparedRef<'a>,
    context: &'a MirValidationContext<'a>,
    types: &'a TypeTable,
    interner: &'a Interner,
    host: &'a mut H,
    frames: Vec<Frame>,
    /// PERF: fallback layout for a function id the slot index missed, shared
    /// by every such frame instead of rebuilding an empty table per call.
    empty_slots: Rc<FunctionSlots>,
    /// Emptied slot buffers of returned frames, reused by the next call.
    slot_pool: Vec<Vec<Option<Value>>>,
    /// Optional diagnostic meter. `None` is the unmetered fast path: no
    /// statistics clock reads, active-stack work, or row lookups occur.
    stats: Option<stats::StatsCollector>,
    errors: Vec<RunnerError>,
    /// Maximum permitted main-loop block visits; `None` means unlimited. This limit is fixed,
    /// not decremented: `steps_taken` counts the visits consumed across nested calls.
    step_limit: Option<u64>,
    /// Number of main-loop visits admitted so far; the next attempted visit tests the limit.
    steps_taken: u64,
    /// Cooperative wall-clock deadline for the test path. Checked every
    /// `DEADLINE_CHECK_INTERVAL` steps in `consume_step` so the common case
    /// pays no clock read; program execution (`*_unbounded`) leaves it `None`.
    deadline: Option<Instant>,
    /// Last normal return awaiting consumption by a caller/wrapper; `None` is no pending value.
    /// Nested calls take this slot before the outer invocation continues.
    return_value: Option<Value>,
    /// Pending alternate-return payload; successful normal return clears it, and vice versa.
    return_error: Option<Value>,
    /// Item handed over by `cede` in a generator frame (`Frame::is_generator`).
    /// While set, `run_until_depth` parks the generator frame after the
    /// yielding statement and stops; the pulling cursor takes the item.
    yielded: Option<Value>,
    /// Opaque gradient-handle storage: handle id → accumulated gradient
    /// tensor (`MirIntrinsic::Gradient` dispatch); in-process only.
    gradient_handles: FxHashMap<u64, GradientStorage>,
    /// Next gradient handle id (monotonic, never reused).
    next_gradient_handle: u64,
    /// Compiled regex literals, keyed by their interned pattern and flags.
    regex_literals: RefCell<RegexLiteralMap>,
    /// Decoded `textus` literals, keyed by interned source symbol.
    textus_literals: RefCell<FxHashMap<Symbol, String>>,
    /// Owned ASCII literals, keyed by interned source symbol.
    ascii_literals: RefCell<FxHashMap<Symbol, String>>,
    /// Whether a call to a compute-stage (`@ kernel`) function runs or stops
    /// the run. Defaults to [`RunnerKernelPolicy::Refuse`].
    kernel_policy: RunnerKernelPolicy,
    /// Receives compute-stage calls under [`RunnerKernelPolicy::Dispatch`].
    kernel_dispatcher: Option<kernel_dispatch::ResidencyHook>,
    /// Completed outermost kernel-call snapshots; `None` disables capture and downloads.
    kernel_trace: Option<kernel_trace::KernelTrace>,
    /// Nesting depth of locally executing trace-selected calls, including inferred candidates.
    /// A selected call inside another selected call contributes to the outer record, not its own.
    kernel_trace_depth: usize,
    /// Caller-supplied, program-local trace candidates; membership alone grants no dispatch right.
    inferred_trace_candidates: FxHashSet<MirFunctionId>,
    /// Next open-block ID (see `OpenBlock::id`).
    next_block_id: u64,
    /// A delivered kernel error whose owner block is open in a caller frame;
    /// it waits there for the caller's next delivery point.
    carried_fault: Option<kernel_dispatch::DeviceFault>,
    /// Last conversation ID handed out by `SermoOpen`, scoped to this runner.
    next_conversation_id: u64,
    /// Router slots held by open conversations; each conversation
    /// gives its slot back at its release point.
    conversation_slots: Rc<sermo::ConversationSlots>,
}

impl<'a, H: Host + ?Sized> Runner<'a, H> {
    /// Build a runner with O(1) lookup indexes for functions, defs, and blocks.
    ///
    /// The indexes are built for this runner alone; callers that start many
    /// runners on one program build a [`RunnerPrepared`] once and use
    /// `Runner::with_prepared`.
    pub(crate) fn new(
        program: &'a MirProgram,
        context: &'a MirValidationContext<'a>,
        types: &'a TypeTable,
        interner: &'a Interner,
        host: &'a mut H,
    ) -> Self {
        let prepared = PreparedRef::Owned(Box::new(RunnerPrepared::new(program, context, types)));
        Self::from_prepared(program, context, types, interner, host, prepared)
    }

    /// Build a runner over indexes prepared earlier for the same
    /// `(program, context, types)`.
    pub(crate) fn with_prepared(
        prepared: &'a RunnerPrepared,
        program: &'a MirProgram,
        context: &'a MirValidationContext<'a>,
        types: &'a TypeTable,
        interner: &'a Interner,
        host: &'a mut H,
    ) -> Self {
        Self::from_prepared(
            program,
            context,
            types,
            interner,
            host,
            PreparedRef::Borrowed(prepared),
        )
    }

    /// Initialize an unmetered, unbounded run with kernel refusal; wrappers opt into other policy.
    fn from_prepared(
        program: &'a MirProgram,
        context: &'a MirValidationContext<'a>,
        types: &'a TypeTable,
        interner: &'a Interner,
        host: &'a mut H,
        prepared: PreparedRef<'a>,
    ) -> Self {
        Self {
            prepared,
            program,
            context,
            types,
            interner,
            host,
            frames: Vec::new(),
            empty_slots: Rc::new(FunctionSlots::empty()),
            slot_pool: Vec::new(),
            stats: None,
            errors: Vec::new(),
            step_limit: None,
            steps_taken: 0,
            deadline: None,
            return_value: None,
            return_error: None,
            yielded: None,
            gradient_handles: FxHashMap::default(),
            next_gradient_handle: 0,
            regex_literals: RefCell::new(FxHashMap::default()),
            textus_literals: RefCell::new(FxHashMap::default()),
            ascii_literals: RefCell::new(FxHashMap::default()),
            kernel_policy: RunnerKernelPolicy::Refuse,
            kernel_dispatcher: None,
            kernel_trace: None,
            kernel_trace_depth: 0,
            inferred_trace_candidates: FxHashSet::default(),
            next_block_id: 1,
            carried_fault: None,
            next_conversation_id: 0,
            conversation_slots: Rc::default(),
        }
    }

    /// The output tokens of the function now running: its entry in the image's
    /// display-token table, or Latin when it has none (library-linked
    /// functions carry no entry).
    fn display_tokens(&self) -> &DisplayTokens {
        self.frames
            .last()
            .and_then(|frame| self.context.display_tokens.for_function(frame.function))
            .unwrap_or_else(|| value::FieldOrder::latin_tokens())
    }

    /// Display metadata (field orders and declared float widths) for value rendering.
    pub(crate) fn field_order(&self) -> value::FieldOrder<'_> {
        value::FieldOrder {
            structs: &self.context.struct_field_order,
            variants: &self.context.variant_field_order,
            float_widths: &self.prepared.field_float_widths,
            char_fields: &self.prepared.field_char_set,
            tuple_fields: &self.prepared.field_tuple_parts,
            tuple: None,
            bits_fields: &self.prepared.field_bits_widths,
            bits: None,
            interval: false,
            char_text: false,
            names: &self.context.display_names,
            tokens: self.display_tokens(),
            dynamic: false,
        }
    }
}

/// The element type of a collection or option wrapper, which a value of that
/// type renders through.
fn wrapped_element(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    match types.get(ty) {
        Type::Map(_, elem)
        | Type::Option(elem)
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::Vector(elem, _)
        | Type::Matrix(elem, _)
        | Type::Tensor(elem, _)
        | Type::Sparsa(elem, _)
        | Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => Some(*elem),
        _ => None,
    }
}

/// Find a scalar/element display width through at most eight wrapper levels below `depth`.
/// Missing, unsupported, or deeper shapes return `None`; this is display metadata, not inference.
fn element_display_width(ty: TypeId, types: &TypeTable, depth: u8) -> Option<NumericWidth> {
    if depth > 8 {
        return None;
    }
    match types.get(ty) {
        Type::SizedNumeric(_, width) if width.is_float() || width.is_decimal() => Some(*width),
        Type::PolicyFloat(_, width) => Some(*width),
        _ => element_display_width(wrapped_element(ty, types)?, types, depth + 1),
    }
}

/// Display shape of `ty` when it is (or holds, through collections and
/// options) a tuple: each element's width and nested shape come from the
/// declared tuple type. An interval has its own type and gets no shape.
fn tuple_parts(ty: TypeId, types: &TypeTable, depth: u8) -> Option<value::TupleParts> {
    if depth > 8 {
        return None;
    }
    match types.get(ty) {
        Type::Tuple(elements) => Some(value::TupleParts(
            elements
                .iter()
                .map(|element| value::TuplePart {
                    width: element_display_width(*element, types, 0),
                    bits: holds_bits(*element, types, 0),
                    tuple: tuple_parts(*element, types, depth + 1),
                })
                .collect(),
        )),
        _ => tuple_parts(wrapped_element(ty, types)?, types, depth + 1),
    }
}

/// Whether `ty` is (or holds, through collections and options) a dynamic
/// `valor`/`json` carrier: such a value displays as a JSON-shaped object even
/// when the runner's representation is a typed `genus` value.
fn dynamic_display_type(ty: TypeId, types: &TypeTable, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match types.get(ty) {
        Type::Primitive(Primitive::Valor | Primitive::Json) => true,
        Type::Map(_, elem)
        | Type::Option(elem)
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => dynamic_display_type(*elem, types, depth + 1),
        _ => false,
    }
}

/// Whether `ty` is (or holds, through collections and options) a `littera`:
/// such a value prints as a char literal inside a composite, where any other
/// ascii-carried text prints double-quoted.
fn holds_littera(ty: TypeId, types: &TypeTable, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match types.get(ty) {
        Type::Primitive(Primitive::Littera) => true,
        Type::Map(_, elem)
        | Type::Option(elem)
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::Vector(elem, _)
        | Type::Matrix(elem, _)
        | Type::Tensor(elem, _)
        | Type::Sparsa(elem, _)
        | Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => holds_littera(*elem, types, depth + 1),
        _ => false,
    }
}

/// Whether `ty` is (or holds, through collections and options) an
/// `intervallum`: such a value carries its interval as a tuple-shaped
/// `Value::Tuple` and prints as its construction literal (`2‥9`).
fn holds_interval(ty: TypeId, types: &TypeTable, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match types.get(ty) {
        Type::Intervallum(..) => true,
        Type::Map(_, elem)
        | Type::Option(elem)
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::Vector(elem, _)
        | Type::Matrix(elem, _)
        | Type::Tensor(elem, _)
        | Type::Sparsa(elem, _)
        | Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => holds_interval(*elem, types, depth + 1),
        _ => false,
    }
}

/// The raw-bits width of `ty` when it is (or holds, through collections and
/// options) a `bN`: such a value prints as hexadecimal at its full width.
fn holds_bits(ty: TypeId, types: &TypeTable, depth: u8) -> Option<radix_types::BitsWidth> {
    if depth > 8 {
        return None;
    }
    match types.get(ty) {
        Type::Bits(width) => Some(*width),
        // A bounded byte buffer is `list<b8, N>`: the b8 element is implied by
        // the carrier itself, so its values take the bit-token display.
        Type::BoundedOcteti { .. } => Some(radix_types::BitsWidth::B8),
        _ => holds_bits(wrapped_element(ty, types)?, types, depth + 1),
    }
}

/// Index raw-bits display widths by aggregate definition and field symbol.
fn index_field_bits_widths(
    context: &MirValidationContext<'_>,
    types: &TypeTable,
) -> value::FieldBitsWidths {
    let mut widths = FxHashMap::default();
    let owners = context
        .struct_fields
        .iter()
        .chain(context.variant_fields.iter());
    for (def, fields) in owners {
        for (name, ty) in fields {
            if let Some(width) = holds_bits(ty.semantic_id(), types, 0) {
                widths.insert((*def, *name), width);
            }
        }
    }
    widths
}

/// Index fields whose declared type needs character rather than text rendering.
fn index_field_char_set(
    context: &MirValidationContext<'_>,
    types: &TypeTable,
) -> value::FieldCharSet {
    let mut set = FxHashSet::default();
    let owners = context
        .struct_fields
        .iter()
        .chain(context.variant_fields.iter());
    for (def, fields) in owners {
        for (name, ty) in fields {
            if holds_littera(ty.semantic_id(), types, 0) {
                set.insert((*def, *name));
            }
        }
    }
    set
}

/// Index tuple element display shapes for struct and variant fields.
fn index_field_tuple_parts(
    context: &MirValidationContext<'_>,
    types: &TypeTable,
) -> value::FieldTupleParts {
    let mut parts = FxHashMap::default();
    let owners = context
        .struct_fields
        .iter()
        .chain(context.variant_fields.iter());
    for (def, fields) in owners {
        for (name, ty) in fields {
            if let Some(shape) = tuple_parts(ty.semantic_id(), types, 0) {
                parts.insert((*def, *name), shape);
            }
        }
    }
    parts
}

/// Index non-default float/decimal display widths; absent fields use renderer defaults.
fn index_field_float_widths(
    context: &MirValidationContext<'_>,
    types: &TypeTable,
) -> value::FieldFloatWidths {
    let mut widths = FxHashMap::default();
    let owners = context
        .struct_fields
        .iter()
        .chain(context.variant_fields.iter());
    for (def, fields) in owners {
        for (name, ty) in fields {
            if let Some(width) = element_display_width(ty.semantic_id(), types, 0)
                && width != NumericWidth::F64
            {
                widths.insert((*def, *name), width);
            }
        }
    }
    widths
}

/// Run the explicit entry (`incipit`) function with kernel refusal and no execution budget.
///
/// Requires the token's interner and an explicit entry. The entry is invoked without arguments;
/// ordinary return values are discarded, not translated to process exit codes. For effects and
/// caller obligations see [`run_function`]; use [`run_entry_with_process_exit`] for exit handling.
///
/// # Errors
///
/// Returns errors for a missing interner/explicit entry or the setup/runtime causes described
/// by [`run_function`], under this entry point's policy.
pub fn run_entry<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    host: &mut H,
) -> Result<(), Vec<RunnerError>> {
    run_entry_with_kernel_policy(validated, host, RunnerKernelPolicy::Refuse)
}

/// Run [`run_entry`]'s unbounded execution with an explicit kernel policy.
///
/// `Execute` permits sequential compute-stage bodies. This API installs no dispatcher, so choosing
/// `Dispatch` without using a dispatcher-capable API fails when a call actually needs dispatch.
///
/// # Errors
///
/// Returns errors for a missing interner/explicit entry or the setup/runtime causes described
/// by [`run_function`], under this entry point's policy.
pub fn run_entry_with_kernel_policy<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<RunnerError>> {
    let entry = explicit_entry_id(validated)?;
    run_function_with_kernel_policy(validated, entry, host, kernel_policy)
}

/// Run the explicit entry unbounded and pass a normal signed integer result to [`Host::exit`].
///
/// POSIX process statuses are restricted to 0..=255. A normal integer result outside that range
/// returns a program-logic [`RunnerError`] instead of truncating or wrapping it. Unit or other
/// result carriers return `Ok(())` without exiting; recorded execution errors return first.
/// The policy has no dispatcher installed; see [`run_entry_with_kernel_policy`].
///
/// # Errors
///
/// Returns missing-entry/interner and recorded setup/runtime errors as in [`run_entry`].
///
/// # Panics
///
/// A buffered host deliberately panics on exit/abort so its caller can observe the request;
/// this wrapper does not catch that panic. A process host may terminate the process instead.
pub fn run_entry_with_process_exit<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<RunnerError>> {
    let entry = explicit_entry_id(validated)?;
    let outcome = run_function_with_explicit_limits_and_stats(
        validated,
        entry,
        host,
        None,
        None,
        false,
        kernel_policy,
    )?;
    outcome.result?;
    if let Some(Value::Int(code)) = outcome.return_value {
        if !(0..=255).contains(&code) {
            return Err(vec![RunnerError::internal(
                Span::default(),
                "main exit code outside 0..255",
            )]);
        }
        let Ok(code) = i32::try_from(code) else {
            return Err(vec![RunnerError::internal(
                Span::default(),
                "main exit code outside i32",
            )]);
        };
        host.exit(code);
    }
    Ok(())
}

/// Run a program-local function without limits under an explicit kernel policy.
///
/// Uses [`run_function`]'s no-argument invocation and host-effect contract. No dispatcher is
/// installed; `Dispatch` requires a dispatcher-capable entry point for calls that need it.
///
/// # Errors
///
/// Returns the setup/runtime error causes described by [`run_function`], under the selected
/// kernel policy. Host nonreturning calls and panics are not converted to errors.
pub fn run_function_with_kernel_policy<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<RunnerError>> {
    run_function_with_explicit_limits(validated, function_id, host, None, None, kernel_policy)
}

/// Run the entry (`incipit`) function under explicit interpreter limits.
///
/// The bounded counterpart to [`run_entry`]: in-process classifiers that
/// execute sample programs use this to bound visits in the main interpreter loop.
/// `step_budget: None` applies [`DEFAULT_TEST_STEP_BUDGET`]; `Some(0)` permits no block visits.
/// `deadline: None` disables clock checks; a supplied absolute deadline is checked before the first
/// visit and every 1,024 visits thereafter. Host/intrinsic work is not preempted. Kernel calls are
/// refused, and ordinary results are discarded as in [`run_entry`].
///
/// # Errors
///
/// Returns a list of runner errors if the program cannot be executed, the step
/// budget is exhausted ([`RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED`]), or the
/// wall-clock deadline passes ([`RUNNER_ISSUE_WALL_CLOCK_TIMEOUT`]).
pub fn run_entry_with_limits<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    host: &mut H,
    step_budget: Option<u64>,
    deadline: Option<Instant>,
) -> Result<(), Vec<RunnerError>> {
    let entry = explicit_entry_id(validated)?;
    run_function_with_limits(validated, entry, host, step_budget, deadline)
}

/// Resolve the explicit entry function's id, or the refusal for a program that
/// has none. Entry wrappers share this so their pre-execution errors agree.
fn explicit_entry_id(validated: &ValidatedMir<'_>) -> Result<MirFunctionId, Vec<RunnerError>> {
    let context = validated.validation();
    let program = validated.program();
    let interner = context.interner.as_interner().ok_or_else(|| {
        vec![RunnerError::internal(
            Span::default(),
            "runner requires interner context",
        )]
    })?;
    let names = radix_mir::names::MirNames::new(program, context.types.as_table(), interner);
    names
        .explicit_entry_function()
        .map(|entry| entry.id)
        .ok_or_else(|| {
            vec![RunnerError::internal(
                Span::default(),
                radix_mir::names::NO_ENTRY_FUNCTION,
            )]
        })
}

/// Run the explicit entry function with the diagnostic meter armed.
///
/// The outer error is reserved for failures before execution starts.  Once the
/// entry frame is pushed, recorded runtime errors are returned in
/// [`RunnerRunOutcome::result`] together with the collected snapshot. No budget or deadline is
/// installed, compute-stage functions are refused, and normal return values are retained rather
/// than converted to process exits. Host nonreturning calls/panics still produce no snapshot.
///
/// # Errors
///
/// Returns pre-execution runner errors for a missing interner/explicit entry, or an entry
/// refused by the selected kernel policy. Recorded execution failures are in the outcome.
pub fn run_entry_with_stats<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    host: &mut H,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_entry_with_stats_and_kernel_policy(validated, host, RunnerKernelPolicy::Refuse)
}

/// Run [`run_entry_with_stats`] with an explicit kernel policy and no limits.
///
/// No dispatcher is installed; choose a dispatcher-capable API if calls must leave the interpreter.
/// Snapshot/error behavior and host effects are otherwise those of [`run_entry_with_stats`].
///
/// # Errors
///
/// Returns pre-execution runner errors for a missing interner/explicit entry, or an entry
/// refused by the selected kernel policy. Recorded execution failures are in the outcome.
pub fn run_entry_with_stats_and_kernel_policy<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    let entry = explicit_entry_id(validated)?;
    run_function_with_explicit_limits_and_stats(
        validated,
        entry,
        host,
        None,
        None,
        true,
        kernel_policy,
    )
}

/// Run a specific MIR function with the diagnostic meter armed.
///
/// The outer error is reserved for failures before execution starts.  Once the
/// function frame is pushed, recorded runtime errors are returned in
/// [`RunnerRunOutcome::result`] together with the collected snapshot. Invocation is argumentless,
/// unbounded, and kernel-refusing as in [`run_function`]; normal values remain in the outcome.
///
/// # Errors
///
/// Returns pre-execution runner errors when the validation context is missing
/// an interner, the function id is unknown, or the MIR is refused before start.
pub fn run_function_with_stats<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_with_explicit_limits_and_stats(
        validated,
        function_id,
        host,
        None,
        None,
        true,
        RunnerKernelPolicy::Refuse,
    )
}

/// Run a specific MIR function with the diagnostic meter armed and explicit
/// interpreter limits.  This is the stats-capable counterpart to
/// [`run_function_with_limits`]. `None` budget selects [`DEFAULT_TEST_STEP_BUDGET`]; `None`
/// deadline disables clock checks. Kernel refusal and argumentless invocation match
/// [`run_function_with_stats`]. Limit stops are runtime errors in [`RunnerRunOutcome::result`],
/// not outer setup errors; measurements collected before a stop remain available.
///
/// # Errors
///
/// Returns pre-execution runner errors when the validation context is missing
/// an interner, the function id is unknown, or the MIR is refused before start.
pub fn run_function_with_stats_and_limits<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: Option<u64>,
    deadline: Option<Instant>,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_with_stats_and_limits_and_kernel_policy(
        validated,
        function_id,
        host,
        step_budget,
        deadline,
        RunnerKernelPolicy::Refuse,
    )
}

/// [`run_function_with_stats_and_limits`] under an explicit
/// [`RunnerKernelPolicy`]. Budget/deadline defaults and runtime-error retention are unchanged.
/// No dispatcher is installed by this variant.
///
/// # Errors
///
/// Returns pre-execution runner errors when the validation context is missing
/// an interner, the function id is unknown, or the MIR is refused before start.
pub fn run_function_with_stats_and_limits_and_kernel_policy<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: Option<u64>,
    deadline: Option<Instant>,
    kernel_policy: RunnerKernelPolicy,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_with_explicit_limits_and_stats(
        validated,
        function_id,
        host,
        Some(step_budget.unwrap_or(DEFAULT_TEST_STEP_BUDGET)),
        deadline,
        true,
        kernel_policy,
    )
}

/// Run a specific MIR function with the diagnostic meter armed and a step
/// budget. `None` applies [`DEFAULT_TEST_STEP_BUDGET`]; `Some(0)` permits no block visits.
/// No deadline is installed. Runtime limit stops remain in [`RunnerRunOutcome::result`], as in
/// [`run_function_with_stats_and_limits`].
///
/// # Errors
///
/// Returns pre-execution runner errors when the validation context is missing
/// an interner, the function id is unknown, or the MIR is refused before start.
pub fn run_function_with_stats_and_step_budget<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: Option<u64>,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_with_stats_and_limits(validated, function_id, host, step_budget, None)
}

/// Interpret `function_id` from block zero without limits, refusing compute-stage functions.
///
/// The ID must belong to `validated`, whose context must contain an interner. This is a
/// no-argument API intended for an entry/test body: parameter slots are seeded with unit, not
/// caller-provided arguments, and no arity check rejects a parameterized root. Validation proves
/// MIR well-formedness, not runner/host support; no capability preflight is performed here.
/// Normal return values are discarded; [`run_function_with_stats`] retains them, and
/// [`evaluate_function`] distinguishes alternate returns. See the crate-level contract for the
/// current treatment of shared values, effects, and host nonreturning calls.
///
/// No step budget or wall-clock deadline is applied. Use [`run_function_with_limits`] for bounded
/// main-loop execution. Host output, input, filesystem, network, and process effects can occur and
/// are not rolled back. Shared native-leaf state is not reset automatically.
///
/// # Errors
///
/// Returns setup errors for a missing interner, an unknown function ID, or a refused root kernel.
/// Recorded runtime errors include unsupported operations, dynamic traps, host/dispatch errors,
/// and excessive call depth. Neither host abort/exit nor panics are caught by this API.
///
/// # Panics
///
/// A host may implement abort/exit by unwinding; [`BufferHost`] deliberately does so. An invalid
/// upstream `ProvenIndex` proof can also panic on list indexing. Such panics propagate unchanged.
pub fn run_function<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
) -> Result<(), Vec<RunnerError>> {
    run_function_unbounded(validated, function_id, host)
}

/// Explicitly select [`run_function`]'s unbounded, kernel-refusing execution.
///
/// This spelling makes the absence of a step budget/deadline visible at call sites. Bounded test
/// callers should use [`run_function_with_limits`]. Invocation, effects, and discarded return
/// values are otherwise identical to [`run_function`].
///
/// # Errors
///
/// Returns the setup/runtime error causes described by [`run_function`], under the selected
/// kernel policy. Host nonreturning calls and panics are not converted to errors.
pub fn run_function_unbounded<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
) -> Result<(), Vec<RunnerError>> {
    run_function_with_explicit_limits(
        validated,
        function_id,
        host,
        None,
        None,
        RunnerKernelPolicy::Refuse,
    )
}

/// Default step budget applied to test executions when the caller passes no
/// explicit budget (`None`). One step is one MIR basic-block visit in `run_until_depth`, shared by
/// nested calls. Exhaustion means the next visit would exceed this count, not that the program is
/// proven nonterminating. Unbounded APIs do not use this default; `Some(0)` is a zero-visit budget.
pub const DEFAULT_TEST_STEP_BUDGET: u64 = 100_000_000;

/// Run a specific MIR function with an optional deterministic step budget.
///
/// One step is one MIR basic-block visit. `None` applies [`DEFAULT_TEST_STEP_BUDGET`] — test paths
/// inherit the default guard. Exhaustion records [`RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED`] on an
/// attempted visit beyond the budget; completion on the final allowed visit succeeds. `Some(0)`
/// permits no visits. No deadline is applied; use [`run_function_with_limits`]. Invocation/effects
/// are those of [`run_function`].
///
/// # Errors
///
/// Returns a list of runner errors if the program cannot be executed or the
/// step budget is exhausted.
pub fn run_function_with_step_budget<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: Option<u64>,
) -> Result<(), Vec<RunnerError>> {
    run_function_with_limits(validated, function_id, host, step_budget, None)
}

/// Run a specific MIR function with the test-path limits: an optional step
/// budget (`None` applies [`DEFAULT_TEST_STEP_BUDGET`]) and an optional
/// wall-clock deadline. `None` deadline disables clock checks; a supplied absolute deadline is
/// checked before the first visit and every 1,024 visits thereafter. `Some(0)` budget permits no
/// visits; finishing on the last permitted visit succeeds. The counter is shared by nested calls.
///
/// Invocation/effects and kernel refusal match [`run_function`]. These are cooperative main-loop
/// limits, not a sandbox or cancellation of a blocking host call or a long-running intrinsic.
///
/// # Errors
///
/// Returns a list of runner errors if the program cannot be executed, the
/// step budget is exhausted, or the wall-clock deadline passes.
pub fn run_function_with_limits<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: Option<u64>,
    deadline: Option<Instant>,
) -> Result<(), Vec<RunnerError>> {
    run_function_with_limits_and_kernel_policy(
        validated,
        function_id,
        host,
        step_budget,
        deadline,
        RunnerKernelPolicy::Refuse,
    )
}

/// Run [`run_function_with_limits`] under an explicit kernel policy, with the same limit defaults.
///
/// No dispatcher is installed; use [`run_function_with_limits_and_kernel_dispatcher`] for dispatch.
/// Other invocation and host-effect obligations are those of [`run_function_with_limits`].
///
/// # Errors
///
/// Returns a list of runner errors if the program cannot be executed, the
/// step budget is exhausted, or the wall-clock deadline passes.
pub fn run_function_with_limits_and_kernel_policy<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: Option<u64>,
    deadline: Option<Instant>,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<RunnerError>> {
    run_function_with_explicit_limits(
        validated,
        function_id,
        host,
        Some(step_budget.unwrap_or(DEFAULT_TEST_STEP_BUDGET)),
        deadline,
        kernel_policy,
    )
}

/// Shared execution core. `step_limit: None` here means truly unlimited
/// (callers translate their own `None` into the default beforehand).
fn run_function_with_explicit_limits<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_limit: Option<u64>,
    deadline: Option<Instant>,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<RunnerError>> {
    let outcome = run_function_with_explicit_limits_and_stats(
        validated,
        function_id,
        host,
        step_limit,
        deadline,
        false,
        kernel_policy,
    )?;
    outcome.result
}

/// Run a specific MIR function under [`RunnerKernelPolicy::Dispatch`]: every
/// call to a compute-stage function is handed to `dispatcher`.
///
/// Calls to unannotated synchronous functions additionally need active eligibility permission and
/// a dispatcher claim on their evaluated arguments; this API does not enable eligibility itself.
/// The root body is entered directly without arguments as in [`run_function`]; select a host entry
/// that calls kernels, not a device-form root requiring invocation arguments. There is no budget
/// or deadline. The hook is cloned, not consumed: it must be borrowable during callbacks, and the
/// run calls its `finish` at program end, even after a recorded runtime error. Mutable arguments
/// are written back from dispatcher results; unhandled deferred faults become runner errors during
/// final delivery.
///
/// # Errors
///
/// Returns missing-interner/function setup errors or recorded runtime/dispatcher failures as in
/// [`run_function`]. A busy dispatcher borrow is a runner error rather than a borrow panic.
pub fn run_function_with_kernel_dispatcher<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    dispatcher: &kernel_dispatch::ResidencyHook,
) -> Result<(), Vec<RunnerError>> {
    run_function_dispatching(
        validated,
        function_id,
        host,
        None,
        None,
        false,
        RunnerKernelPolicy::Dispatch,
        Some(Rc::clone(dispatcher)),
        false,
        &[],
    )?
    .result
}

/// [`run_function_with_kernel_dispatcher`] with the opt-in diagnostic meter armed: the outcome
/// carries the host-side [`RunnerStats`] beside the result. Dispatched kernels have no separate
/// function measurement rows; the meter observes local host functions and intrinsics. No limits are
/// installed; invocation, dispatcher lifetime, and effects follow
/// [`run_function_with_kernel_dispatcher`]. Runtime errors remain in [`RunnerRunOutcome::result`].
///
/// # Errors
///
/// Returns outer setup errors for a missing interner or function. Recorded runtime/dispatcher
/// failures remain in [`RunnerRunOutcome::result`].
pub fn run_function_with_kernel_dispatcher_and_stats<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    dispatcher: &kernel_dispatch::ResidencyHook,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_dispatching(
        validated,
        function_id,
        host,
        None,
        None,
        true,
        RunnerKernelPolicy::Dispatch,
        Some(Rc::clone(dispatcher)),
        false,
        &[],
    )
}

/// [`run_function_with_kernel_dispatcher`] under the test-path limits of
/// [`run_function_with_limits`] (`None` step budget applies
/// [`DEFAULT_TEST_STEP_BUDGET`]; an optional wall-clock deadline), with the
/// diagnostic meter armed when `collect_stats` is set. The proba route of a
/// device session (`faber test --device cpu`) enters here.
///
/// `None` deadline disables clock checks; see [`run_function_with_limits`] for cooperative timing.
/// Dispatcher ownership and invocation follow [`run_function_with_kernel_dispatcher`]. Runtime
/// failures, including limit stops and final device faults, remain in [`RunnerRunOutcome::result`].
/// When `collect_stats` is false, the outcome has an empty default statistics snapshot.
///
/// # Errors
///
/// Returns outer setup errors for a missing interner or function. Recorded runtime/dispatcher
/// failures remain in [`RunnerRunOutcome::result`].
pub fn run_function_with_limits_and_kernel_dispatcher<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: Option<u64>,
    deadline: Option<Instant>,
    collect_stats: bool,
    dispatcher: &kernel_dispatch::ResidencyHook,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_dispatching(
        validated,
        function_id,
        host,
        Some(step_budget.unwrap_or(DEFAULT_TEST_STEP_BUDGET)),
        deadline,
        collect_stats,
        RunnerKernelPolicy::Dispatch,
        Some(Rc::clone(dispatcher)),
        false,
        &[],
    )
}

/// Adapt non-dispatching wrappers to the common lifecycle without installing a dispatcher.
/// `None` limits are literal here; public bounded wrappers have already supplied their default.
fn run_function_with_explicit_limits_and_stats<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_limit: Option<u64>,
    deadline: Option<Instant>,
    collect_stats: bool,
    kernel_policy: RunnerKernelPolicy,
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_dispatching(
        validated,
        function_id,
        host,
        step_limit,
        deadline,
        collect_stats,
        kernel_policy,
        None,
        false,
        &[],
    )
}

/// Run a function unbounded with kernel-call capture enabled and statistics disabled.
///
/// [`RunnerRunOutcome::kernel_trace`] is `Some`, possibly empty. It contains completed outermost
/// compute-stage or eligible candidate calls in call order, not the directly entered root or calls
/// nested inside another captured scope.
///
/// `inferred_candidates` contains program-local function IDs supplied by the caller's device
/// analysis so reference and device runs can select corresponding unannotated calls. A candidate
/// is traced only when called with active eligibility permission. Empty means only explicit
/// compute-stage calls; duplicates have no effect. Membership neither checks device support nor
/// changes dispatch admission, and unknown IDs that are never called have no effect.
///
/// `kernel_policy` is [`RunnerKernelPolicy::Execute`] for the reference run or
/// [`RunnerKernelPolicy::Dispatch`] (with `dispatcher`) for a device run. Local calls are recorded
/// after a normal return; a local alternate return or immediate call error adds no record. A
/// dispatched call is captured after the dispatcher produces its value, before later deferred-fault
/// delivery, so a partial trace need not imply successful device completion. Earlier records remain
/// when a later operation fails. Recording device-resident tensors can download their data and
/// change transfer counts; an untraced run performs no capture downloads.
/// `dispatcher: None` installs no hook (and a call needing dispatch then fails); a supplied hook
/// is cloned and finalized as in [`run_function_with_kernel_dispatcher`]. `Refuse` is also accepted
/// and still refuses compute-stage execution. Runtime failures remain beside the partial trace in
/// [`RunnerRunOutcome::result`]; host abort/exit or panics still escape without an outcome.
///
/// # Errors
///
/// Returns outer setup errors for a missing interner/function or an initial kernel-policy
/// refusal. Recorded runtime/dispatcher failures remain in [`RunnerRunOutcome::result`].
pub fn run_function_with_kernel_trace<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
    dispatcher: Option<&kernel_dispatch::ResidencyHook>,
    inferred_candidates: &[MirFunctionId],
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    run_function_dispatching(
        validated,
        function_id,
        host,
        None,
        None,
        false,
        kernel_policy,
        dispatcher.map(Rc::clone),
        true,
        inferred_candidates,
    )
}

/// Admit an argumentless root, configure one runner, and finalize frames/device work before
/// collecting snapshots. Only interner, function identity, and root refusal failures are outer
/// errors; subsequent recorded failures stay in the outcome. This is not a capability preflight.
#[allow(clippy::too_many_arguments)]
fn run_function_dispatching<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_limit: Option<u64>,
    deadline: Option<Instant>,
    collect_stats: bool,
    kernel_policy: RunnerKernelPolicy,
    dispatcher: Option<kernel_dispatch::ResidencyHook>,
    trace_kernels: bool,
    inferred_candidates: &[MirFunctionId],
) -> Result<RunnerRunOutcome, Vec<RunnerError>> {
    let context = validated.validation();
    let program = validated.program();
    let interner = context.interner.as_interner().ok_or_else(|| {
        vec![RunnerError::internal(
            Span::default(),
            "runner requires interner context",
        )]
    })?;
    let Some(function) = validated.function_by_id(function_id) else {
        return Err(vec![RunnerError::internal(
            Span::default(),
            format!("no MIR function with id {}", function_id.0),
        )]);
    };
    if kernel_policy == RunnerKernelPolicy::Refuse
        && function.shader_stage == Some(MirKernelShaderStage::Compute)
    {
        return Err(vec![kernel_refused(function.span)]);
    }
    let mut runner = Runner::new(program, context, context.types.as_table(), interner, host);
    runner.step_limit = step_limit;
    runner.deadline = deadline;
    runner.kernel_policy = kernel_policy;
    runner.kernel_dispatcher = dispatcher;
    if trace_kernels {
        runner.kernel_trace = Some(Vec::new());
        runner
            .inferred_trace_candidates
            .extend(inferred_candidates.iter().copied());
    }
    if collect_stats {
        runner.stats = Some(stats::StatsCollector::new(program, context, interner));
    }
    runner.push_frame(function_id, MirBlockId(0));
    runner.run_until_depth(0);
    runner.close_all_frames();
    // Program end is a delivery point: complete device work and surface a
    // deferred fault after any error already recorded (first in program order).
    // A fault a host read already surfaced is also kept as the dispatcher's
    // deferred error; it is the same fault, reported once.
    if let Err(error) = runner.finish_dispatcher()
        && !runner.errors.contains(&error)
    {
        runner.errors.push(error);
    }
    let result = if runner.errors.is_empty() {
        Ok(())
    } else {
        Err(std::mem::take(&mut runner.errors))
    };
    let stats = runner.take_stats().unwrap_or_default();
    let conversations = runner.conversation_slots.ledger();
    let return_value = runner.return_value.take();
    Ok(RunnerRunOutcome {
        result,
        stats,
        conversations,
        return_value,
        kernel_trace: runner.kernel_trace.take(),
    })
}

/// Why a build-time evaluation ([`evaluate_function`]) produced no value.
#[derive(Debug)]
pub enum EvaluationFailure {
    /// Setup/runtime diagnostics, such as a missing interner/function, unsupported operation,
    /// dynamic trap, or call-depth limit. Step-budget exhaustion is classified as `StepLimit`
    /// instead, taking precedence when that issue is present among recorded errors.
    Errors(Vec<RunnerError>),
    /// The function ended on its `⇥` channel with this error value.
    Raised(Value),
    /// No normal value remained, or the result was `Value::Unit`; unit is not an evaluable static.
    NoValue,
    /// A visit beyond the supplied block budget was attempted; completion on the last visit is
    /// valid.
    StepLimit,
}

/// Run a specific MIR function under a step budget and return its value.
///
/// Build-time evaluation of `praefixum` statics uses this to obtain a non-unit normal result.
/// `function_id` is program-local; its token must carry an interner. The root starts at block zero
/// without arguments; parameter cells are unit as in [`run_function`]. `step_budget` bounds visits
/// in the main loop, including nested calls: zero permits none, and completion on the last allowed
/// visit succeeds. No wall-clock deadline, statistics collector, or dispatcher is installed.
/// Nested compute-stage calls use the default refusal policy. Unlike the ordinary run wrappers,
/// this path does not check the root's shader stage before entering it; callers selecting a
/// build-time initializer must establish that the root is appropriate for host evaluation.
///
/// This is not a purity check or sandbox: host effects remain possible. A `mori` reaches
/// [`Host::abort`]; this function does not catch it. The module driver's `praefixum_run` adapter
/// catches the buffered host's abort panic when converting evaluation failures to diagnostics.
///
/// # Errors
///
/// Returns [`EvaluationFailure`] when execution fails, raises on its error
/// channel, or has no non-unit result. Step-limit errors take precedence over other recorded
/// errors; other diagnostics precede an alternate return. Host abort/exit and panics propagate.
///
/// # Panics
///
/// As with [`run_function`], host-requested unwinding and invalid proven list indexes are not
/// caught. In particular, [`BufferHost`] deliberately panics for abort/exit requests.
pub fn evaluate_function<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    step_budget: u64,
) -> Result<Value, EvaluationFailure> {
    let context = validated.validation();
    let program = validated.program();
    let interner = context.interner.as_interner().ok_or_else(|| {
        EvaluationFailure::Errors(vec![RunnerError::internal(
            Span::default(),
            "runner requires interner context",
        )])
    })?;
    if validated.function_by_id(function_id).is_none() {
        return Err(EvaluationFailure::Errors(vec![RunnerError::internal(
            Span::default(),
            format!("no MIR function with id {}", function_id.0),
        )]));
    }
    let mut runner = Runner::new(program, context, context.types.as_table(), interner, host);
    runner.step_limit = Some(step_budget);
    runner.push_frame(function_id, MirBlockId(0));
    runner.run_until_depth(0);
    runner.close_all_frames();
    if runner
        .errors
        .iter()
        .any(|error| error.issue == RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED)
    {
        // Completing on the last allowed block is valid; only an attempted
        // visit beyond the budget records this issue.
        return Err(EvaluationFailure::StepLimit);
    }
    if !runner.errors.is_empty() {
        return Err(EvaluationFailure::Errors(std::mem::take(
            &mut runner.errors,
        )));
    }
    if let Some(raised) = runner.return_error.take() {
        return Err(EvaluationFailure::Raised(raised));
    }
    match runner.return_value.take() {
        Some(Value::Unit) | None => Err(EvaluationFailure::NoValue),
        Some(value) => Ok(value),
    }
}

/// Gaussian Error Linear Unit using the tanh approximation:
/// 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
fn gelu_f64(x: f64) -> f64 {
    let alpha = (2.0 / std::f64::consts::PI).sqrt();
    let beta = 0.044_715;
    let cube = x * x * x;
    0.5 * x * (1.0 + (alpha * (x + beta * cube)).tanh())
}

/// Round binary32 to binary16 (nearest, ties to even) and widen back for float evaluation.
/// This preserves the half-precision result in a carrier that the host can operate on.
fn f16_round_f32(x: f32) -> f32 {
    half_to_f32(f32_to_f16_rn(x))
}

/// Compute the runner's deliberate IEEE binary32 rounding of its f64 value carrier.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // WHY: narrow-float operations require this exact IEEE binary64-to-binary32 rounding.
pub(crate) fn round_f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// The half-precision round trip applied to the runner's f64 value carrier
/// (round through f32/f16 and widen back to f64 — the IEEE conversion is
/// inherently a narrowing cast).
pub(crate) fn f16_round_f64(v: f64) -> f64 {
    f64::from(f16_round_f32(round_f64_to_f32(v)))
}

/// Round the runner's f64 carrier to bfloat16 using round-to-nearest-even.
pub(crate) fn bf16_round_f64(v: f64) -> f64 {
    let bits = round_f64_to_f32(v).to_bits();
    let rounded = if v.is_nan() {
        // Keep a quiet NaN instead of letting payload rounding carry into a non-NaN exponent.
        (bits >> 16) | 0x0040
    } else {
        bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16
    };
    f64::from(f32::from_bits(rounded << 16))
}

/// Encode binary16 with round-to-nearest, ties-to-even, including subnormals and infinities.
/// NaNs use a canonical positive quiet payload; bit-layout shifts and narrowing are intentional.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unnecessary_cast
)]
fn f32_to_f16_rn(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7e00;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        // Infinity or NaN.
        return if mantissa == 0 { sign | 0x7c00 } else { 0x7e00 };
    }
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        // Overflow to infinity (RN).
        return sign | 0x7c00;
    }
    if biased <= 0 {
        // Subnormal/zero: round the f32 mantissa into f16 subnormal bits.
        if biased < -10 {
            return sign;
        }
        let shift = 14 - biased;
        let half = mantissa | 0x80_0000;
        let rounded = half + (1 << (shift - 1)) - 1 + ((half >> shift) & 1);
        return sign | ((rounded >> shift) as u16);
    }
    let round_bits = mantissa & 0x1fff;
    let mut half_mantissa = (mantissa >> 13) as u16;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (half_mantissa & 1) == 1) {
        half_mantissa += 1;
        if half_mantissa == 0x400 {
            return sign | ((biased as u16 + 1) << 10);
        }
    }
    sign | ((biased as u16) << 10) | half_mantissa
}

/// f16 bits -> f32 (the standard sign/exponent/mantissa decode; the IEEE
/// bit-layout casts are intentional).
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::unnecessary_cast
)]
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    if exponent == 0 {
        if mantissa == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        // Subnormal.
        return (mantissa as f32) * 2f32.powi(-24) * if sign == 1 { -1.0 } else { 1.0 };
    }
    if exponent == 0x1f {
        // Preserve the sign of infinities and NaNs; the original NaN payload is not retained.
        let magnitude = if mantissa == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        };
        return if sign == 1 { -magnitude } else { magnitude };
    }
    let value = (1.0f32 + mantissa as f32 / 1024.0f32) * 2f32.powi(exponent as i32 - 15);
    if sign == 1 { -value } else { value }
}

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Resolve a program-local ID through the prepared index; a missing function is an internal
    /// execution-state error, never an invitation to select another function.
    fn function_by_id(&self, id: MirFunctionId, span: Span) -> Result<&MirFunction, RunnerError> {
        // Use the immutable function-id index captured at runner construction.
        self.program
            .indexed_function(&self.prepared.function_index, id)
            .ok_or_else(|| RunnerError::internal(span, format!("missing function f{}", id.0)))
    }

    /// Select the next block in the current frame; missing-frame state is recorded as an error.
    /// Target existence is trusted from validation and checked again by the next block lookup.
    fn set_active_block(&mut self, block: MirBlockId, span: Span) {
        match self.frames.last_mut() {
            Some(frame) => frame.block = block,
            None => self
                .errors
                .push(RunnerError::internal(span, "no active frame")),
        }
    }

    /// Resolve a switch to its target block, scanning cases in order.
    ///
    /// Comparison goes through [`constant_equals_value`]; an `inf` case constant past the parse
    /// ceiling is a resource fault rather than a non-match, so the run fails instead of silently
    /// falling through to the default block. A case reached after a match is never inspected.
    fn switch_target(
        &self,
        cases: &[MirSwitchCase],
        value: &Value,
        default: MirBlockId,
        span: Span,
    ) -> Result<MirBlockId, RunnerError> {
        for case in cases {
            if let MirConstant::Magnus(digits) = &case.value
                && let Some(error) = magnus_digits_exhausted(digits, span)
            {
                return Err(error);
            }
            if constant_equals_value(&case.value, value, self.interner) {
                return Ok(case.target);
            }
        }
        Ok(default)
    }

    /// Interval (in steps) between cooperative wall-clock deadline checks in
    /// `Runner::consume_step` — amortizes the clock read over many steps.
    const DEADLINE_CHECK_INTERVAL: u64 = 1024;

    /// Count one interpreter step (one MIR basic-block visit). Returns `false`
    /// when the step budget is exhausted or the wall-clock deadline passes; an
    /// error is recorded. The deadline is checked every
    /// `DEADLINE_CHECK_INTERVAL` steps so the common step pays no clock cost.
    fn consume_step(&mut self, span: Span) -> bool {
        if self.deadline.is_some()
            && self
                .steps_taken
                .is_multiple_of(Self::DEADLINE_CHECK_INTERVAL)
            && let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            self.errors.push(RunnerError::internal_with_issue(
                span,
                "wall-clock timeout exceeded",
                RUNNER_ISSUE_WALL_CLOCK_TIMEOUT,
            ));
            return false;
        }
        if let Some(limit) = self.step_limit
            && self.steps_taken >= limit
        {
            self.errors.push(RunnerError::internal_with_issue(
                span,
                format!("interpreter step budget exhausted after {limit} steps"),
                RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED,
            ));
            return false;
        }
        self.steps_taken += 1;
        true
    }

    /// Record an error and drop the active frame. `run_until_depth` observes
    /// the error list and stops; the frame drop keeps the depth guard exact.
    fn fail(&mut self, error: RunnerError) {
        self.errors.push(error);
        self.pop_frame();
    }

    /// Execute until the stack returns to `min_depth`, a generator yields, or execution fails.
    /// Each visit consumes one shared step, including a resumed generator's partial block. Nested
    /// ordinary calls re-enter this loop and communicate through the return slots. Statements that
    /// return a frame or redirect it to a handler must suppress the original block's terminator.
    /// A final argument shape guard can instead supply the following `TryCall`'s alternate payload
    /// without invoking its callee.
    fn run_until_depth(&mut self, min_depth: usize) {
        while self.frames.len() > min_depth {
            if !self.consume_step(Span::default()) {
                break;
            }
            let Some(frame) = self.frames.last_mut() else {
                break;
            };
            let (function_id, block_id) = (frame.function, frame.block);
            let resume_at = std::mem::take(&mut frame.resume_at);
            let block_data = match self.block_snapshot(function_id, block_id) {
                Ok(data) => data,
                Err(error) => {
                    self.fail(error);
                    continue;
                }
            };

            let mut frame_returned = false;
            let mut suspended = false;
            let mut try_call_shape_failure = None;
            // Prepared operations interleave with generic statements; a consumed slot belongs
            // to a fused pair whose operation already ran. Dispatcher delivery and statistics
            // need the generic per-statement boundary, so either disables the entire plan.
            // Resumed generators also stay generic to preserve their saved statement position.
            // Mutable aliases remain supported through the shared base readers and writers.
            let planned = resume_at == 0
                && self.kernel_dispatcher.is_none()
                && self.stats.is_none()
                && block_data.fast.is_some();
            // PERF: index loop over the statements; the iterator chain
            // (`enumerate().skip()`) paid a nested `next` call per statement.
            let mut index = resume_at;
            let statement_count = block_data.mir.statements.len();
            while index < statement_count {
                if planned
                    && let Some(fast) = block_data.fast.as_deref()
                    && let Some(slot) = fast.plan.get(index)
                {
                    match slot {
                        PlanSlot::Consumed => {
                            index += 1;
                            continue;
                        }
                        PlanSlot::Op(op) => {
                            let Some(statement) = block_data.mir.statements.get(index) else {
                                break;
                            };
                            if let Err(error) = self.run_fast_op(statement, op) {
                                self.fail(error);
                                break;
                            }
                            index += 1;
                            continue;
                        }
                        PlanSlot::Generic => {}
                    }
                }
                let Some(statement) = block_data.mir.statements.get(index) else {
                    break;
                };
                let shape_guard_for_try_call = index + 1 == statement_count
                    && shape_guard_precedes_try_call(statement, &block_data.mir.terminator.kind);
                let fill_result_dropped = fill_result_is_dropped(statement, &block_data.mir, index);
                let result = self.execute_statement_inner(
                    statement,
                    shape_guard_for_try_call,
                    fill_result_dropped,
                );
                match result {
                    Ok(StatementOutcome::Continue) => {
                        if self.yielded.is_some() {
                            // Preserve the next statement so pulling the cursor cannot replay a
                            // yield.
                            if let Some(frame) = self.frames.last_mut() {
                                frame.resume_at = index + 1;
                                frame.resumed = true;
                            }
                            suspended = true;
                            break;
                        }
                    }
                    Ok(StatementOutcome::FrameReturned) => {
                        frame_returned = true;
                        break;
                    }
                    Err(error)
                        if shape_guard_for_try_call && is_recoverable_shape_failure(&error) =>
                    {
                        try_call_shape_failure = Some(error);
                    }
                    Err(error) => {
                        self.fail(error);
                        break;
                    }
                }
                index += 1;
            }
            if !self.errors.is_empty() || suspended {
                break;
            }
            if frame_returned {
                continue;
            }

            let terminator = &block_data.mir.terminator;
            match &terminator.kind {
                MirTerminatorKind::Return(operand) => {
                    let value = match operand {
                        Some(operand) => match self.eval_operand(operand, terminator.span) {
                            Ok(value) => value,
                            Err(error) => {
                                self.fail(error);
                                continue;
                            }
                        },
                        None => Value::Unit,
                    };
                    self.return_error = None;
                    self.return_value = Some(value);
                    // Capture mut-parameter writeback values before the frame
                    // teardown clears its storage in reverse lexical order.
                    let pending_writebacks = self
                        .frames
                        .last_mut()
                        .map(|frame| std::mem::take(&mut frame.mut_writebacks))
                        .unwrap_or_default();
                    let mut writebacks = Vec::with_capacity(pending_writebacks.len());
                    let mut writeback_error = None;
                    for (caller, place, local) in pending_writebacks {
                        let Some(value) = self
                            .frames
                            .last()
                            .and_then(|frame| frame.locals.get(local.0 as usize))
                            .cloned()
                            .flatten()
                        else {
                            writeback_error = Some(RunnerError::internal(
                                terminator.span,
                                "mut write-back parameter cell is uninitialized",
                            ));
                            break;
                        };
                        writebacks.push((caller, place, value));
                    }
                    if let Some(error) = writeback_error {
                        self.fail(error);
                        continue;
                    }
                    let returned = self.pop_frame();
                    if let Some(frame) = returned {
                        for (caller, place, value) in writebacks {
                            if let Err(error) =
                                self.write_place_at(caller, &place, value, terminator.span)
                            {
                                self.fail(error);
                                break;
                            }
                        }
                        self.recycle_frame(frame);
                    }
                }
                MirTerminatorKind::ReturnThread => {
                    self.fail(RunnerError::unsupported(
                        terminator.span,
                        "return_thread terminator is not executable before lane lowering",
                    ));
                }
                MirTerminatorKind::ReturnError(operand) => {
                    let value = match self.eval_operand(operand, terminator.span) {
                        Ok(value) => value,
                        Err(error) => {
                            self.fail(error);
                            continue;
                        }
                    };
                    self.return_value = None;
                    self.return_error = Some(value);
                    self.pop_frame();
                }
                MirTerminatorKind::TryCall {
                    destination,
                    callee,
                    args,
                    ok_block,
                    error_place,
                    error_block,
                } => {
                    let call_result = if let Some(error) = try_call_shape_failure.take() {
                        match self.shape_failure_try_call_route_is_textus_compatible(
                            callee,
                            error_place,
                            terminator.span,
                        ) {
                            Ok(true) => Ok(CallOutcome::Err(Value::Str(error.message.into()))),
                            Ok(false) => {
                                self.fail(RunnerError::internal(
                                    terminator.span,
                                    "recoverable runtime shape failure requires a textus-compatible TryCall error place",
                                ));
                                continue;
                            }
                            Err(route_error) => {
                                self.fail(route_error);
                                continue;
                            }
                        }
                    } else {
                        self.invoke_call(callee, args, terminator.span)
                    };
                    match call_result {
                        Ok(CallOutcome::Ok(value)) => {
                            if let Some(destination) = destination
                                && let Err(error) =
                                    self.write_place(destination, value, terminator.span)
                            {
                                self.fail(error);
                                continue;
                            }
                            self.set_active_block(*ok_block, terminator.span);
                        }
                        Ok(CallOutcome::Err(error_value)) => {
                            if let Err(error) =
                                self.write_place(error_place, error_value, terminator.span)
                            {
                                self.fail(error);
                                continue;
                            }
                            self.set_active_block(*error_block, terminator.span);
                        }
                        Err(error) => {
                            self.fail(error);
                        }
                    }
                }
                MirTerminatorKind::Goto(target) => {
                    self.set_active_block(*target, terminator.span);
                }
                MirTerminatorKind::Branch {
                    condition,
                    then_block,
                    else_block,
                } => match self.eval_operand(condition, terminator.span) {
                    Ok(cond) => match cond.as_bool(terminator.span) {
                        Ok(taken) => {
                            self.set_active_block(
                                if taken { *then_block } else { *else_block },
                                terminator.span,
                            );
                        }
                        Err(error) => {
                            self.fail(error);
                        }
                    },
                    Err(error) => {
                        self.fail(error);
                    }
                },
                MirTerminatorKind::Switch {
                    value,
                    cases,
                    default,
                } => match self.eval_operand(value, terminator.span) {
                    Ok(switch_value) => {
                        match self.switch_target(cases, &switch_value, *default, terminator.span) {
                            Ok(target) => self.set_active_block(target, terminator.span),
                            Err(error) => {
                                self.fail(error);
                            }
                        }
                    }
                    Err(error) => {
                        self.fail(error);
                    }
                },
                MirTerminatorKind::Unreachable => {
                    self.fail(RunnerError::unsupported(
                        terminator.span,
                        &format!("terminator {:?}", terminator.kind),
                    ));
                }
            }
        }
    }

    /// Share a block snapshot independently of the mutable runner borrow, allowing statements to
    /// push/pop frames without cloning MIR on each visit. A missing ID is an internal error.
    fn block_snapshot(
        &self,
        function_id: MirFunctionId,
        block_id: MirBlockId,
    ) -> Result<Rc<CachedBlock>, RunnerError> {
        self.prepared
            .block_cache
            .get(&(function_id, block_id))
            .cloned()
            .ok_or_else(|| {
                RunnerError::internal(Span::default(), format!("missing block b{}", block_id.0))
            })
    }

    /// Test-only statement execution without a surrounding block or following `TryCall` edge.
    #[cfg(test)]
    fn execute_statement(
        &mut self,
        statement: &radix_mir::MirStatement,
    ) -> Result<StatementOutcome, RunnerError> {
        // Standalone statement execution has no surrounding block: the
        // posture scan runs against an empty block, so a temp destination
        // counts as dropped (nothing can read it later).
        let block = radix_mir::MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: radix_mir::MirTerminator {
                kind: MirTerminatorKind::Unreachable,
                span: Span::default(),
            },
            span: Span::default(),
        };
        self.execute_statement_inner(
            statement,
            false,
            fill_result_is_dropped(statement, &block, 0),
        )
    }

    /// Execute one prepared operation using the generic arithmetic helpers and base-slot stores.
    /// Decode has already selected supported operand/type shapes; reads still follow mutable
    /// aliases, and writes still narrow bare f32 cells and copy register-class storage. Tensor
    /// fusion avoids an intermediate coordinate list, not the intrinsic's coordinate validation.
    /// The main loop enables this only without dispatcher/statistics boundaries or generator
    /// resumption. Unexpected non-float identity-conversion inputs use the original statement.
    fn run_fast_op(&mut self, statement: &MirStatement, op: &FastOp) -> Result<(), RunnerError> {
        let frame_index = self
            .frames
            .len()
            .checked_sub(1)
            .ok_or_else(|| RunnerError::internal(Span::default(), "no active frame"))?;
        let records_values = self.frames[frame_index].records_values;
        {
            let computed: Option<Value> = match &op.kind {
                FastOpKind::Move { operand } => {
                    let value = self.read_fast_operand(frame_index, *operand, op.span)?;
                    let MirStatementKind::Assign {
                        value: mir_value, ..
                    } = &statement.kind
                    else {
                        return Err(RunnerError::internal(
                            op.span,
                            "fast move is not an assignment",
                        ));
                    };
                    let ty = mir_value.ty.semantic_id();
                    let value = self.normalize_decimal_value(value, ty, op.span)?;
                    Some(self.apply_declared_float_width(value, ty))
                }
                FastOpKind::Binop {
                    op: binop,
                    width,
                    lhs,
                    rhs,
                    result_float_width,
                } => {
                    let lhs = self.read_fast_operand(frame_index, *lhs, op.span)?;
                    let rhs = self.read_fast_operand(frame_index, *rhs, op.span)?;
                    let binop = *binop;
                    let width = *width;
                    let computed = match binop {
                        MirBinOp::Add => add_values(lhs, rhs, width, op.span)?,
                        MirBinOp::Sub => {
                            numeric_binop(lhs, rhs, binop, |a, b| a - b, width, op.span)?
                        }
                        MirBinOp::Mul => {
                            numeric_binop(lhs, rhs, binop, |a, b| a * b, width, op.span)?
                        }
                        MirBinOp::Div => {
                            numeric_binop(lhs, rhs, binop, |a, b| a / b, width, op.span)?
                        }
                        MirBinOp::Mod => numeric_binop(
                            lhs,
                            rhs,
                            binop,
                            exact_int::float_floor_rem,
                            width,
                            op.span,
                        )?,
                        MirBinOp::Eq => Value::Bool(values_equal(&lhs, &rhs)),
                        MirBinOp::NotEq => Value::Bool(!values_equal(&lhs, &rhs)),
                        MirBinOp::Lt | MirBinOp::Gt | MirBinOp::LtEq | MirBinOp::GtEq => {
                            compare_values(lhs, rhs, binop, op.span)?
                        }
                        _ => {
                            return Err(RunnerError::internal(
                                op.span,
                                "fast op decoded an unsupported operator",
                            ));
                        }
                    };
                    // `apply_declared_float_width`: float results round at the
                    // declared width (decode resolved it; other widths never round).
                    Some(match (computed, result_float_width) {
                        (Value::Float(value), Some(width)) => {
                            Value::Float(round_float(value, *width))
                        }
                        (computed, _) => computed,
                    })
                }
                FastOpKind::TensorGet {
                    tensor,
                    coords,
                    checked,
                } => {
                    let receiver = self.read_fast_operand(frame_index, *tensor, op.span)?;
                    let Value::Tensor(cell) = receiver else {
                        // Decode restricted the receiver's declared type to a
                        // tensor, so a foreign carrier is the intrinsic's
                        // mismatch error.
                        return Err(RunnerError::internal(
                            op.span,
                            format!("tensor receiver type mismatch: {receiver:?}"),
                        ));
                    };
                    // Validate each coordinate with the generic tensor_get
                    // index-cell rule before the optional-miss bounds check.
                    let mut cells = Vec::with_capacity(coords.len());
                    for coord in coords {
                        cells.push(self.read_fast_operand(frame_index, *coord, op.span)?);
                    }
                    Self::validate_tensor_index_cells(&cells, op.span)?;
                    Some(self.tensor_get_at_cells(&cell, &cells, *checked, op.span)?)
                }
                FastOpKind::IdentityConvert { operand } => {
                    let value = self.read_fast_operand(frame_index, *operand, op.span)?;
                    match value {
                        Value::Float(value) => Some(Value::Float(value)),
                        // The decode proved the shape, so a non-float carrier
                        // is a runtime surprise the generic conversion still
                        // owns (an optional miss, a wrong-carrier bug); the
                        // statement writes its own destination.
                        other => {
                            self.execute_fallback_statement(statement, other)?;
                            None
                        }
                    }
                }
            };
            // A fallback-owned statement stored its result itself.
            let Some(computed) = computed else {
                return Ok(());
            };
            if records_values && let Some(value_id) = op.value_id {
                let frame = &mut self.frames[frame_index];
                frame.values.insert(value_id, computed.clone());
            }
            let base = if op.dest_local {
                MirPlaceBase::Local(MirLocalId(op.dest))
            } else {
                MirPlaceBase::Temp(MirTempId(op.dest))
            };
            self.write_base_place(frame_index, &base, computed, op.span)?;
        }
        Ok(())
    }

    /// Run a fast op's original statement after a runtime surprise; the
    /// statement's own destination receives the converted value. `carried` is
    /// the surprising operand, dropped here (the statement re-evaluates it).
    fn execute_fallback_statement(
        &mut self,
        statement: &MirStatement,
        carried: Value,
    ) -> Result<(), RunnerError> {
        drop(carried);
        match self.execute_statement_inner(statement, false, false)? {
            StatementOutcome::Continue => Ok(()),
            StatementOutcome::FrameReturned => Err(RunnerError::internal_with_issue(
                statement.span,
                "fast fallback left the frame",
                RUNNER_RECOVERY_FRAME_RETURNED,
            )),
        }
    }

    /// Read one decoded operand with the generic path's errors and alias resolution. Temporaries
    /// clone their slots directly; locals follow caller aliases through the shared base reader.
    fn read_fast_operand(
        &self,
        frame_index: usize,
        operand: FastOperand,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match operand {
            FastOperand::Temp(id) => self
                .frames
                .get(frame_index)
                .and_then(|frame| frame.temps.get(id as usize))
                .and_then(|slot| slot.as_ref())
                .cloned()
                .ok_or_else(|| RunnerError::internal(span, format!("uninitialized temp t{id}"))),
            FastOperand::Local(id) => {
                // Locals can alias mutable-reference parameters; the base
                // reader resolves the alias chain exactly as the generic
                // operand path does.
                self.read_base_place(frame_index, &MirPlaceBase::Local(MirLocalId(id)), span)
            }
            FastOperand::Int(value) => Ok(Value::Int(value)),
            FastOperand::UInt(value) => Ok(Value::UInt(value)),
            FastOperand::Float(value) => Ok(Value::Float(value)),
            FastOperand::Bool(value) => Ok(Value::Bool(value)),
            FastOperand::Nil => Ok(Value::Nil),
            FastOperand::Unit => Ok(Value::Unit),
        }
    }

    /// Execute one generic statement in the active frame, preserving recovery/delivery boundaries.
    /// The two flags come from the containing block: the final shape guard may feed its `TryCall`,
    /// and a dropped tensor fill mutates instead of constructing a fresh result. `FrameReturned`
    /// means the original block lost control, through a popped frame or handler redirection; the
    /// caller must not run that block's remaining statements or terminator.
    fn execute_statement_inner(
        &mut self,
        statement: &radix_mir::MirStatement,
        shape_failure_belongs_to_try_call: bool,
        fill_result_dropped: bool,
    ) -> Result<StatementOutcome, RunnerError> {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                let evaluated = self.eval_value(value, statement.span)?;
                if matches!(
                    self.deliver_at_host_read(statement.span)?,
                    StatementOutcome::FrameReturned
                ) {
                    return Ok(StatementOutcome::FrameReturned);
                }
                self.write_place(place, evaluated, statement.span)?;
                Ok(StatementOutcome::Continue)
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let radix_mir::MirIntrinsic::EligibilityScope(op) = &call.intrinsic {
                    return self.execute_eligibility_scope(*op, statement.span);
                }
                if matches!(
                    call.intrinsic,
                    radix_mir::MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage)
                ) {
                    // This storage-cleanup fast path bypasses generic runtime-call dispatch;
                    // keep its effects visible in execution statistics as well.
                    let intrinsic_name = self
                        .stats
                        .as_ref()
                        .map(|_| stats::intrinsic_name(&call.intrinsic));
                    let intrinsic_started = self
                        .stats
                        .as_ref()
                        .map(|_| stats::StatsCollector::begin_intrinsic());
                    let base = match call.args.first() {
                        Some(MirOperand::Place(place)) if place.projections.is_empty() => {
                            place.base.clone()
                        }
                        Some(MirOperand::Temp(temp)) => MirPlaceBase::Temp(*temp),
                        _ => {
                            return Err(RunnerError::internal(
                                statement.span,
                                "release storage requires an unprojected local or temporary",
                            ));
                        }
                    };
                    self.release_storage_slot(&base, statement.span)?;
                    if let (Some(name), Some(started)) = (intrinsic_name, intrinsic_started)
                        && let Some(stats) = self.stats.as_mut()
                    {
                        stats.record_intrinsic(name, started);
                    }
                    if let Some(destination) = destination {
                        self.write_place(destination, Value::Unit, statement.span)?;
                    }
                    return Ok(StatementOutcome::Continue);
                }
                if let radix_mir::MirIntrinsic::DeviceBlock(op) = &call.intrinsic {
                    return self.execute_device_block(*op, call, statement.span);
                }
                // Keep this boundary around both production dispatch paths:
                // `Convert` is handled directly here, while every other
                // intrinsic goes through `eval_runtime_call`.  In particular,
                // do not instrument only that method's unreachable Convert
                // arm; conversion recovery must still be counted.
                let intrinsic_name = self
                    .stats
                    .as_ref()
                    .map(|_| stats::intrinsic_name(&call.intrinsic));
                let intrinsic_started = self
                    .stats
                    .as_ref()
                    .map(|_| stats::StatsCollector::begin_intrinsic());
                let result = match &call.intrinsic {
                    radix_mir::MirIntrinsic::Convert(conversion) => {
                        match self.eval_convert(conversion, &call.args, statement.span) {
                            Ok(value) => Ok(Some(value)),
                            Err(error) if error.issue == RUNNER_RECOVERY_FRAME_RETURNED => Ok(None),
                            Err(error) if error.is_conversion_failure() => {
                                self.propagate_runtime_failure(error).map(|_| None)
                            }
                            Err(error) => Err(error),
                        }
                    }
                    // WHY: the fill statement (dropped result) is the
                    // in-place mutation posture — the bound form builds a
                    // fresh tensor instead of touching the source. The call's destination
                    // alone cannot distinguish them because lowering inserts result temps.
                    radix_mir::MirIntrinsic::Collection(MirCollectionOp::TensorFill)
                        if fill_result_dropped =>
                    {
                        self.tensor_fill_in_place(&call.args, statement.span)
                            .map(|_| Some(Value::Unit))
                    }
                    _ => match self.eval_runtime_call(call, statement.span) {
                        Ok(value) => Ok(Some(value)),
                        Err(error)
                            if shape_failure_belongs_to_try_call
                                && is_recoverable_shape_failure(&error) =>
                        {
                            Err(error)
                        }
                        Err(error)
                            if matches!(
                                error.issue.as_str(),
                                "runner_collection_push_capacity"
                                    | RUNNER_JSON_PARSE_FAILED
                                    | RUNNER_CONVERSION_LENGTH_MISMATCH
                                    | "runner_tensor_shape_mismatch"
                                    | "runner_tensor_shape_invalid_extent"
                            ) =>
                        {
                            self.propagate_runtime_failure(error).map(|_| None)
                        }
                        Err(error) if error.is_conversion_failure() => {
                            self.propagate_runtime_failure(error).map(|_| None)
                        }
                        Err(error) => Err(error),
                    },
                };
                if let (Some(name), Some(started)) = (intrinsic_name, intrinsic_started)
                    && let Some(stats) = self.stats.as_mut()
                {
                    stats.record_intrinsic(name, started);
                }
                let Some(result) = result? else {
                    return Ok(StatementOutcome::FrameReturned);
                };
                if matches!(
                    self.deliver_at_host_read(statement.span)?,
                    StatementOutcome::FrameReturned
                ) {
                    return Ok(StatementOutcome::FrameReturned);
                }
                if let Some(destination) = destination {
                    self.write_place(destination, result, statement.span)?;
                }
                Ok(StatementOutcome::Continue)
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => match self.invoke_call(callee, args, statement.span)? {
                CallOutcome::Ok(result) => {
                    if let Some(destination) = destination {
                        self.write_place(destination, result, statement.span)?;
                    }
                    Ok(StatementOutcome::Continue)
                }
                CallOutcome::Err(_) => Err(RunnerError::internal(
                    statement.span,
                    "uncaught alternate return from call",
                )),
            },
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                let value = self.eval_construct(aggregate, statement.span)?;
                self.write_place(destination, value, statement.span)?;
                Ok(StatementOutcome::Continue)
            }
        }
    }

    /// Compute one typed MIR value, normalize decimal/float representation, and cache its ID only
    /// when this function actually reads value operands. This does not write the destination;
    /// statement execution performs host-read fault delivery before committing that store.
    fn eval_value(&mut self, value: &MirValue, span: Span) -> Result<Value, RunnerError> {
        let computed = match &value.kind {
            MirValueKind::Closure(closure) => Value::Closure(
                closure.function,
                closure.environment_id,
                Box::new(self.eval_operand(&closure.environment, span)?),
            ),
            MirValueKind::Operand(operand) => self.eval_operand(operand, span)?,
            MirValueKind::Unary { op, operand } => self.eval_unop(*op, operand, value.ty, span)?,
            MirValueKind::Binary { op, lhs, rhs } => {
                self.eval_binop(*op, lhs, rhs, value.ty, span)?
            }
            MirValueKind::Option(op) => self.eval_option_value(op, span)?,
            MirValueKind::TensorExtent { tensor, axis } => {
                self.eval_tensor_extent(tensor, *axis, span)?
            }
        };
        let computed = self.normalize_decimal_value(computed, value.ty.semantic_id(), span)?;
        // Float operators share an f64 carrier, but a value's declared width can require rounding
        // before its cached value-ID result and destination store become observable.
        let computed = self.apply_declared_float_width(computed, value.ty.semantic_id());
        if let Some(frame) = self.frames.last_mut()
            && frame.records_values
        {
            frame.values.insert(value.id, computed.clone());
        }
        Ok(computed)
    }

    /// Read a constant or a current-frame storage/value slot. Cloning a carrier is not a deep
    /// copy of container storage; uninitialized slots and failed projections return errors.
    #[inline]
    fn eval_operand(&mut self, operand: &MirOperand, span: Span) -> Result<Value, RunnerError> {
        match operand {
            MirOperand::Constant(constant) => self.eval_constant(constant, span),
            MirOperand::Place(place) => self.read_place(place, span),
            MirOperand::Temp(temp) => self.read_temp(*temp, span),
            MirOperand::Value(value_id) => self.read_value(*value_id, span),
        }
    }

    /// Evaluate a conversion fallback only after failure, preserving its effects and sequencing.
    /// A non-temp or already-initialized temp is an ordinary operand. Otherwise, lowering must
    /// have supplied an off-main-flow region whose tail writes that temp. Execute its statements
    /// through the normal executor, follow `Goto`/`Branch`, and stop at a `Goto` into main flow or
    /// another terminator kind before reading the temp. Missing regions/values are errors.
    /// This region walker does not call `consume_step`; nested calls still use the main loop.
    fn eval_recovery(&mut self, recovery: &MirOperand, span: Span) -> Result<Value, RunnerError> {
        let MirOperand::Temp(destination) = recovery else {
            return self.eval_operand(recovery, span);
        };
        let Some(frame) = self.frames.last() else {
            return Err(RunnerError::internal(
                span,
                "recovery evaluation outside a frame",
            ));
        };
        let function_id = frame.function;
        if frame
            .temps
            .get(destination.0 as usize)
            .is_some_and(Option::is_some)
        {
            // A temp the main flow already computed is a pure recovery operand.
            return self.eval_operand(recovery, span);
        }
        let function = self.function_by_id(function_id, span)?;
        let main_reachable = reachable_block_ids(function);
        let Some(entry) = recovery_region_entry(function, *destination, &main_reachable) else {
            return Err(RunnerError::internal(
                span,
                "conversion recovery region missing",
            ));
        };
        let mut current = entry;
        loop {
            let block = self.block_snapshot(function_id, current)?;
            for statement in &block.mir.statements {
                // Recovery can pop this frame or redirect it to a handler. Either way the
                // detached region has lost control and must not execute its next statement.
                if matches!(
                    self.execute_statement_inner(statement, false, false)?,
                    StatementOutcome::FrameReturned
                ) {
                    return Err(RunnerError::internal_with_issue(
                        span,
                        "conversion recovery region left the frame",
                        RUNNER_RECOVERY_FRAME_RETURNED,
                    ));
                }
            }
            let next = match &block.mir.terminator.kind {
                MirTerminatorKind::Goto(target) => {
                    (!main_reachable.contains(target)).then_some(*target)
                }
                MirTerminatorKind::Branch {
                    condition,
                    then_block,
                    else_block,
                } => {
                    let condition = self.eval_operand(condition, span)?;
                    let taken = condition.as_bool(span)?;
                    Some(if taken { *then_block } else { *else_block })
                }
                _ => None,
            };
            let Some(next) = next else {
                break;
            };
            current = next;
        }
        self.eval_operand(recovery, span)
    }
}

/// The `kind`/`path` facts a leaf-failure diagnostic carries, when it has
/// them. The path defaults to empty so a record is always two entries.
fn fault_record_args(error: &RunnerError) -> Option<(String, String)> {
    let kind = error.arg("fault_kind")?;
    Some((
        kind.to_owned(),
        error.arg("fault_path").unwrap_or_default().to_owned(),
    ))
}

/// Extract required database kind/operation facts plus any optional details. Missing either
/// required key yields `None`, leaving the failure on its ordinary text path.
fn database_fault_args(error: &RunnerError) -> Option<Vec<(String, String)>> {
    let kind = error.arg("db_kind")?;
    let operation = error.arg("db_operation")?;
    let mut facts = vec![
        ("kind".to_owned(), kind.to_owned()),
        ("operation".to_owned(), operation.to_owned()),
    ];
    for key in [
        "source",
        "row",
        "column",
        "expected",
        "observed",
        "primary_code",
        "extended_code",
        "message",
    ] {
        if let Some(value) = error.arg(&format!("db_{key}")) {
            facts.push((key.to_owned(), value.to_owned()));
        }
    }
    Some(facts)
}

/// Shape the alternate-exit payload for a runtime failure.
///
/// Only an ignotum or value channel receives structured leaf/database records; a text channel
/// receives the failure text. Database facts take precedence when both structured forms exist.
/// Every failure without a recognized record retains its text payload.
fn failure_channel_value(
    channel: Primitive,
    fault: Option<(String, String)>,
    database_fault: Option<Vec<(String, String)>>,
    message: String,
) -> Value {
    match (database_fault, fault, channel) {
        (Some(facts), _, Primitive::Ignotum | Primitive::Valor) => database_fault_value(&facts),
        (Some(_), _, _) => Value::Str(message.into()),
        (_, Some((kind, path)), Primitive::Ignotum | Primitive::Valor) => {
            routes::fault_record_value(&kind, &path)
        }
        (_, _, _) => Value::Str(message.into()),
    }
}

/// Build a fixed-key database fault map, filling missing details with nil. Row and native error
/// codes parse as signed integers when possible; unparseable supplied values remain strings.
fn database_fault_value(facts: &[(String, String)]) -> Value {
    let mut fields = FxHashMap::default();
    for key in [
        "kind",
        "operation",
        "source",
        "row",
        "column",
        "expected",
        "observed",
        "primary_code",
        "extended_code",
        "message",
    ] {
        fields.insert(MapKey::Str(key.to_owned()), Value::Nil);
    }
    for (key, value) in facts {
        let item = match key.as_str() {
            "row" | "primary_code" | "extended_code" => value
                .parse::<i64>()
                .map_or_else(|_| Value::Str(value.clone().into()), Value::Int),
            _ => Value::Str(value.clone().into()),
        };
        fields.insert(MapKey::Str(key.clone()), item);
    }
    Value::Map(Rc::new(RefCell::new(fields)))
}

/// Decode a lexer `ascii` literal payload through the one escape table.
///
/// A checked program carries only payloads the typechecker already accepted,
/// so a malformed payload cannot occur here; keep the raw text if it does.
fn decode_ascii_payload(raw: &str) -> String {
    radix_lexer::ascii_literal::decode_ascii_literal(raw).unwrap_or_else(|_| raw.to_owned())
}

/// Build the parse-length resource fault for a `Magnus` constant digit token over the ceiling.
///
/// MIR big-integer digit strings arrive from lowering or MIR text without a bound of their own,
/// so literal evaluation and switch-case comparison both measure the sign-stripped digits against
/// [`inf::RUNNER_INF_PARSE_DIGIT_CEILING`] before any parse work, like the `textus ↦ inf`
/// conversion: decimal parsing is quadratic in the digit count. Returns `None` for an in-bounds
/// token; the caller still parses it.
fn magnus_digits_exhausted(digits: &str, span: Span) -> Option<RunnerError> {
    const OPERATION: &str = "magnus constant";
    let unsigned = digits.strip_prefix(['-', '+']).unwrap_or(digits);
    (unsigned.len() > inf::RUNNER_INF_PARSE_DIGIT_CEILING).then(|| {
        let mut error = RunnerError::internal_with_issue(
            span,
            format!(
                "inf size exhausted in {OPERATION}: the digit token exceeds the runner ceiling of \
                 {} digits",
                inf::RUNNER_INF_PARSE_DIGIT_CEILING
            ),
            inf::RUNNER_ISSUE_INF_SIZE_EXHAUSTED,
        );
        error
            .args
            .push(("operation".to_owned(), OPERATION.to_owned()));
        error
    })
}

/// Match a switch constant against its runtime carrier, decoding text/regex spelling through
/// the same paths as literal evaluation. Signed/unsigned nonnegative integers compare by value;
/// unsupported carrier pairs and malformed exact integer constants simply do not match. An
/// over-ceiling `Magnus` case never reaches this function: the switch scan refuses it first.
fn constant_equals_value(constant: &MirConstant, value: &Value, interner: &Interner) -> bool {
    match (constant, value) {
        (MirConstant::Int(left), Value::Int(right)) => left == right,
        (MirConstant::UInt(left), Value::UInt(right)) => left == right,
        // Carriers can legitimately mix (e.g. a signed literal case against an
        // unsigned switch subject); compare non-negative integers by value.
        (MirConstant::Int(left), Value::UInt(right)) => {
            u64::try_from(*left).is_ok_and(|left| left == *right)
        }
        (MirConstant::UInt(left), Value::Int(right)) => {
            u64::try_from(*right).is_ok_and(|right| *left == right)
        }
        #[allow(clippy::float_cmp)]
        (MirConstant::Float(left), Value::Float(right)) => left == right,
        (MirConstant::Bool(left), Value::Bool(right)) => left == right,
        // A switch case on an `inf` subject beyond the 64-bit carriers
        // (canonical `Magnus` values never equal an `Int`/`UInt` constant).
        (MirConstant::Magnus(digits), Value::Magnus(right)) => {
            handroll::Magnus::parse_decimal(digits).is_ok_and(|left| left == **right)
        }
        (MirConstant::String(symbol), Value::Str(right)) => {
            radix_lexer::textus_literal::decode_textus_literal(interner.resolve(*symbol)).as_str()
                == right.as_str()
        }
        (MirConstant::Ascii(symbol), Value::Str(right)) => {
            decode_ascii_payload(interner.resolve(*symbol)).as_str() == right.as_str()
        }
        (MirConstant::Ascii(symbol), Value::Ascii(right)) => {
            decode_ascii_payload(interner.resolve(*symbol)).as_bytes() == [*right]
        }
        (MirConstant::Regex { pattern, flags }, Value::Regex(right)) => {
            regex_pattern(
                interner.resolve(*pattern),
                flags.map(|flags| interner.resolve(flags)),
            ) == right.pattern()
        }
        (MirConstant::Nil, Value::Nil) | (MirConstant::Unit, Value::Unit) => true,
        _ => false,
    }
}

/// Value-id static types from `Assign` statements, keyed per function, for
/// display-width resolution at diagnostics.
fn index_value_types(program: &MirProgram) -> FxHashMap<(MirFunctionId, MirValueId), MirType> {
    let mut map = FxHashMap::default();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Assign { value, .. } = &statement.kind {
                    map.insert((function.id, value.id), value.ty);
                }
            }
        }
    }
    map
}

/// Functions that read a `MirOperand::Value` anywhere in their body.
fn index_value_reading_functions(program: &MirProgram) -> FxHashSet<MirFunctionId> {
    struct ValueReaders {
        current: Option<MirFunctionId>,
        readers: FxHashSet<MirFunctionId>,
    }
    impl radix_mir::visit::MirVisitor for ValueReaders {
        fn visit_function(&mut self, function: &MirFunction) {
            self.current = Some(function.id);
            radix_mir::visit::walk_function(self, function);
        }

        fn visit_operand(&mut self, operand: &MirOperand) {
            if let (MirOperand::Value(_), Some(function)) = (operand, self.current) {
                self.readers.insert(function);
            }
            radix_mir::visit::walk_operand(self, operand);
        }
    }
    let mut visitor = ValueReaders {
        current: None,
        readers: FxHashSet::default(),
    };
    radix_mir::visit::walk_program(&mut visitor, program);
    visitor.readers
}

/// Whether a statement writes `temp` through a plain temp place.
fn writes_temp(statement: &radix_mir::MirStatement, temp: MirTempId) -> bool {
    let (MirStatementKind::Assign { place, .. }
    | MirStatementKind::RuntimeCall {
        destination: Some(place),
        ..
    }
    | MirStatementKind::Call {
        destination: Some(place),
        ..
    }
    | MirStatementKind::Construct {
        destination: place, ..
    }) = &statement.kind
    else {
        return false;
    };
    matches!(&place.base, MirPlaceBase::Temp(id) if *id == temp) && place.projections.is_empty()
}

/// The entry block of a conversion's recovery region. The region tail is the
/// block outside the main-reachable set that writes the conversion's
/// destination temp; the entry is that region's root — the member of the
/// non-main-reachable set with no predecessor inside it. Returns `None` when no region block
/// writes the destination. If the backward search finds no predecessor-free root, the tail is
/// retained; uniqueness and reducibility of recovery regions are not checked here.
fn recovery_region_entry(
    function: &MirFunction,
    destination: MirTempId,
    main_reachable: &FxHashSet<MirBlockId>,
) -> Option<MirBlockId> {
    let region_blocks: Vec<&MirBlock> = function
        .blocks
        .iter()
        .filter(|block| !main_reachable.contains(&block.id))
        .collect();
    let tail = region_blocks.iter().copied().find(|block| {
        block
            .statements
            .iter()
            .any(|statement| writes_temp(statement, destination))
    })?;
    let has_region_predecessor = |id: MirBlockId| {
        region_blocks
            .iter()
            .any(|block| terminator_successors(&block.terminator.kind).contains(&id))
    };
    // Backward walk over region-internal predecessors to the root.
    let mut frontier = vec![tail.id];
    let mut seen = FxHashSet::default();
    let mut entry = tail.id;
    while let Some(id) = frontier.pop() {
        if !seen.insert(id) {
            continue;
        }
        if !has_region_predecessor(id) {
            entry = id;
            break;
        }
        for block in &region_blocks {
            if terminator_successors(&block.terminator.kind).contains(&id) {
                frontier.push(block.id);
            }
        }
    }
    Some(entry)
}

/// Collect syntactic CFG reachability from block zero, excluding detached recovery regions.
/// Missing blocks are skipped here; ordinary MIR validation owns successor-existence checks.
fn reachable_block_ids(function: &MirFunction) -> FxHashSet<MirBlockId> {
    let mut reachable = FxHashSet::default();
    let mut stack = vec![MirBlockId(0)];
    reachable.insert(MirBlockId(0));
    while let Some(id) = stack.pop() {
        let Some(block) = function.block_by_id(id) else {
            continue;
        };
        for succ in terminator_successors(&block.terminator.kind) {
            if reachable.insert(succ) {
                stack.push(succ);
            }
        }
    }
    reachable
}

/// Enumerate recovery-analysis CFG edges (default switch edge first, without deduplication).
/// Returns an empty list for every terminal form, including currently unexecutable return-thread.
fn terminator_successors(kind: &MirTerminatorKind) -> Vec<MirBlockId> {
    match kind {
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Unreachable => Vec::new(),
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::Switch { cases, default, .. } => {
            let mut targets = Vec::with_capacity(cases.len() + 1);
            targets.push(*default);
            targets.extend(cases.iter().map(|case| case.target));
            targets
        }
        MirTerminatorKind::TryCall {
            ok_block,
            error_block,
            ..
        } => vec![*ok_block, *error_block],
    }
}

/// Convert supported literal flags into the regex engine's inline prefix. `None`, empty flags,
/// or flags outside `i/m/s/u/U/x` add no prefix; validation of source flags belongs upstream.
fn regex_pattern(pattern: &str, flags: Option<&str>) -> String {
    let Some(flags) = flags else {
        return pattern.to_owned();
    };
    let mapped = flags
        .chars()
        .filter(|flag| matches!(flag, 'i' | 'm' | 's' | 'u' | 'U' | 'x'))
        .collect::<String>();
    if mapped.is_empty() {
        pattern.to_owned()
    } else {
        format!("(?{mapped}){pattern}")
    }
}

#[cfg(test)]
#[path = "entry_exit_test.rs"]
mod entry_exit_tests;

#[cfg(test)]
#[path = "lib_test.rs"]
mod lib_test;

#[cfg(test)]
#[path = "wrapping_u64_parameter_test.rs"]
mod wrapping_u64_parameter_test;

#[cfg(test)]
#[path = "copy_into_test.rs"]
mod copy_into_test;

#[cfg(test)]
#[path = "exit_status_test.rs"]
mod exit_status_test;

#[cfg(test)]
#[path = "tensor_fill_test.rs"]
mod tensor_fill_test;

#[cfg(test)]
#[path = "tensor_extent_test.rs"]
mod tensor_extent_test;

#[cfg(test)]
#[path = "step_budget_test.rs"]
mod step_budget_test;

#[cfg(test)]
#[path = "kernel_lanes_test.rs"]
mod kernel_lanes_test;

#[cfg(test)]
#[path = "tensor_math_test.rs"]
mod tensor_math_test;

#[cfg(test)]
#[path = "conversion_parity_test.rs"]
mod conversion_parity_test;

#[cfg(test)]
#[path = "device_block_test.rs"]
mod device_block_test;

#[cfg(test)]
#[path = "recovery_block_test.rs"]
mod recovery_block_test;

#[cfg(test)]
#[path = "octeti_index_test.rs"]
mod octeti_index_test;

#[cfg(test)]
#[path = "octeti_endian_test.rs"]
mod octeti_endian_test;

#[cfg(test)]
#[path = "octeti_tensor_test.rs"]
mod octeti_tensor_test;

#[cfg(test)]
#[path = "ascii_format_pack_test.rs"]
mod ascii_format_pack_test;

#[cfg(test)]
#[path = "bounded_textus_test.rs"]
mod bounded_textus_test;

#[cfg(test)]
#[path = "octeti_lista_test.rs"]
mod octeti_lista_test;

#[cfg(test)]
mod octeti_valor_test;

#[cfg(test)]
mod valor_numerus_width_test;

#[cfg(test)]
#[path = "vector_lista_test.rs"]
mod vector_lista_test;

#[cfg(test)]
#[path = "tabula_lista_test.rs"]
mod tabula_lista_test;

#[cfg(test)]
#[path = "ascii1_index_test.rs"]
mod ascii1_index_test;

#[cfg(test)]
#[path = "ascii_cursor_test.rs"]
mod ascii_cursor_test;

#[cfg(test)]
#[path = "textus_index_test.rs"]
mod textus_index_test;

#[cfg(test)]
#[path = "proven_index_test.rs"]
mod proven_index_test;
#[cfg(test)]
#[path = "textus_bracket_test.rs"]
mod textus_bracket_test;

#[cfg(test)]
#[path = "collection_index_plain_test.rs"]
mod collection_index_plain_test;

#[cfg(test)]
#[path = "record_element_test.rs"]
mod record_element_test;

#[cfg(test)]
#[path = "tensor_get_direct_test.rs"]
mod tensor_get_direct_test;

#[cfg(test)]
#[path = "matrix_get_set_test.rs"]
mod matrix_get_set_test;

#[cfg(test)]
#[path = "capability_test.rs"]
mod capability_test;

#[cfg(test)]
#[path = "kernel_dispatch_test.rs"]
mod kernel_dispatch_test;

#[cfg(test)]
#[path = "value_test.rs"]
mod value_test;

#[cfg(test)]
#[path = "decimal_test.rs"]
mod decimal_test;

#[cfg(test)]
#[path = "decimal_signum_test.rs"]
mod decimal_signum_test;

#[cfg(test)]
#[path = "policy_float_test.rs"]
mod policy_float_test;

#[cfg(test)]
#[path = "f32_store_test.rs"]
mod f32_store_test;

#[cfg(test)]
#[path = "host_read_all_test.rs"]
mod host_read_all_test;

#[cfg(test)]
#[path = "narrowing_conversio_test.rs"]
mod narrowing_conversio_test;

#[cfg(test)]
#[path = "conversion_flavor_test.rs"]
mod conversion_flavor_test;

#[cfg(test)]
#[path = "ascii_conversio_test.rs"]
mod ascii_conversio_test;

#[cfg(test)]
#[path = "inf_test.rs"]
mod inf_test;

#[cfg(test)]
#[path = "decimal_shared_agreement_test.rs"]
mod decimal_shared_agreement_test;

#[cfg(test)]
#[path = "extremum_test.rs"]
mod extremum_test;

#[cfg(test)]
#[path = "arg_extremum_test.rs"]
mod arg_extremum_test;

#[cfg(test)]
#[path = "queue_stack_test.rs"]
mod queue_stack_test;

#[cfg(test)]
#[path = "tensor_from_flat_failure_test.rs"]
mod tensor_from_flat_failure_test;

#[cfg(test)]
#[path = "set_none_key_test.rs"]
mod set_none_key_test;

#[cfg(test)]
#[path = "tensor_count_test.rs"]
mod tensor_count_test;

#[cfg(test)]
#[path = "stats_test.rs"]
mod stats_test;

#[cfg(test)]
#[path = "format_value_test.rs"]
mod format_value_test;

#[cfg(test)]
#[path = "scribe_scriptum_parity_test.rs"]
mod scribe_scriptum_parity_test;

#[cfg(test)]
#[path = "shuffle_test.rs"]
mod shuffle_test;

#[cfg(test)]
#[path = "value_json_order_test.rs"]
mod value_json_order_test;

#[cfg(test)]
mod exact_int_test;

#[cfg(test)]
mod store_boundary_test;

#[cfg(test)]
mod ranged_store_test;

#[cfg(test)]
#[path = "remainder_floor_test.rs"]
mod remainder_floor_test;
#[cfg(test)]
#[path = "tensor_lift_test.rs"]
mod tensor_lift_test;

#[cfg(test)]
#[path = "vector_lane_select_test.rs"]
mod vector_lane_select_test;

#[cfg(test)]
#[path = "residency_test.rs"]
mod residency_test;

#[cfg(test)]
#[path = "dense_test.rs"]
mod dense_test;

#[cfg(test)]
#[path = "value_dense_test.rs"]
mod value_dense_test;

#[cfg(test)]
#[path = "softmax_rank_test.rs"]
mod softmax_rank_test;

#[cfg(test)]
#[path = "causal_softmax_test.rs"]
mod causal_softmax_test;

#[cfg(test)]
#[path = "sermo_frame_test.rs"]
mod sermo_frame_test;

#[cfg(test)]
#[path = "display_tokens_test.rs"]
mod display_tokens_test;

#[cfg(test)]
#[path = "round_half_even_test.rs"]
mod round_half_even_test;

#[cfg(test)]
#[path = "stepped_interval_test.rs"]
mod stepped_interval_test;
