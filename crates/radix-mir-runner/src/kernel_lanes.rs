//! Sequential CPU execution of device-form MIR, with explicit global-invocation inputs.
//!
//! Device lowering produces scalar-per-lane functions that index shared tensor arguments. These
//! entry points seed named parameter locals from `[x, y, z]` global IDs and the other parameters
//! from caller arguments, then reuse the ordinary interpreter in `lib.rs`. They do not lower
//! kernels, create a grid, dispatch to a device or emulate parallel scheduling. Only global X/Y/Z
//! builtins are supplied; this is not a workgroup-memory or barrier simulator.
//!
//! Input is a [`ValidatedMir`] program with its matching type/context tables and an interner.
//! The caller supplies device-form builtin metadata from that same function and correctly typed
//! argument values; this module checks function existence and argument count, not those semantic
//! relationships or a compute-stage annotation. Parameter seeds bypass ordinary store conversion.
//! Global axes are widened from `u32` to `Value::Int` without grid-bound or declared-width checks.
//! Prepared entry points additionally require [`RunnerPrepared`] indexes from the exact same
//! program/context snapshot. Builtin entries are matched by parameter local ID: the first match
//! wins, and entries naming no parameter are ignored.
//!
//! Each lane starts with fresh invocation frames at block zero; empty local/temp slot allocations
//! are recycled between lanes. Tensor handles remain shared, so writes and [`Host`] effects survive
//! both lane boundaries and failure; no rollback is attempted. The first runtime error or alternate-
//! exit value stops iteration and identifies the failing lane. Setup errors have no lane. The helpers
//! impose no step limit or deadline and use
//! [`RunnerKernelPolicy::Execute`] for nested kernels; callers must admit suitable synchronous
//! bodies. `run_device_form_call_prepared` returns one call's value and mutable rebindings,
//! whereas the lane-sequence wrappers discard returns and keep rebindings in a local argument copy.
//! Setup/execution diagnostics are returned rather than rendered here, but non-returning host
//! methods and host panics are not intercepted. This module creates no files/processes itself;
//! invoked MIR reaches the same host, intrinsic and tensor-access effects as ordinary calls.

use crate::host::Host;
use crate::{Runner, RunnerError, RunnerKernelPolicy, RunnerPrepared, Value};
use radix_lexer::Span;
use radix_mir::{MirBlockId, MirLocalId, MirParamMode, MirPlaceBase};
use radix_mir::{MirFunctionId, MirKernelBuiltin, MirKernelBuiltinInput, ValidatedMir};

/// Failure of lane setup or execution, including an alternate-exit payload when available.
///
/// Earlier lanes and the failing lane's writes before failure stay visible. Errors synthesized
/// by this module use a default span; interpreter errors retain their own diagnostic data.
#[derive(Debug)]
pub struct LaneRunFailure {
    /// Global `[x, y, z]` ID of the failing lane; `None` for setup failures before iteration.
    pub lane: Option<[u32; 3]>,
    /// Setup/interpreter errors, or one synthesized message describing an alternate-exit value.
    ///
    /// Failures produced here carry at least one error; this public structure can also be
    /// constructed by callers, so nonemptiness is not enforced by its type.
    pub errors: Vec<RunnerError>,
    /// Value returned through the error channel, not an ordinary runner diagnostic.
    ///
    /// `None` denotes a setup/interpreter failure. If interpreter errors and an alternate exit
    /// coexist, interpreter errors take precedence and the raised value is not retained.
    pub raised: Option<Value>,
}

/// Run `function_id`'s device form once for `lane` (`[x, y, z]` global
/// invocation id).
///
/// `builtin_inputs` names parameter locals fed from `lane` (`GlobalInvocationX`,
/// `GlobalInvocationY` or `GlobalInvocationZ`); `args` supplies all remaining parameters in
/// declaration order. Values must match those parameters' types, and the validation context
/// must include an interner. These caller obligations are shared by all entry points below.
/// Builtin entries must designate the intended parameter locals, and lane coordinates must be in
/// the domain expected by the body: supplying coordinates is not a bounds check. Function-stage,
/// synchronous-body and builtin/type correspondence are not verified by this API.
///
/// Ordinary returns and `mut` argument rebindings are discarded. Mutations through shared
/// handles, including tensor elements, and host effects are retained even on failure. This
/// convenience wrapper also discards the structured `lane` and `raised` failure fields.
///
/// # Errors
///
/// Returns runner errors for missing interner context, an unknown function, an argument-count
/// mismatch, an unsupported builtin matched to a parameter, or body failure (including an
/// alternate exit). An unused builtin metadata entry is not checked. Host panics propagate;
/// non-returning host operations may terminate or unwind instead of producing this `Result`.
pub fn run_device_form_lane<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    args: &[Value],
    builtin_inputs: &[MirKernelBuiltinInput],
    lane: [u32; 3],
) -> Result<(), Vec<RunnerError>> {
    run_device_form_lanes(
        validated,
        function_id,
        host,
        args,
        builtin_inputs,
        std::iter::once(lane),
    )
    .map_err(|failure| failure.errors)
}

/// Run `function_id`'s device form once for every lane in `lanes`, in the
/// order given, on one runner.
///
/// Arguments and builtins are as for [`run_device_form_lane`]. Whole-program indexes are built
/// once for this call. Each lane starts from fresh frames; mutable rebindings are carried to
/// subsequent lanes through a private argument copy, while tensor element writes also reach
/// the caller through shared handles. Non-parameter locals do not survive lane boundaries.
///
/// Return values are discarded. An empty iterator succeeds after setup validation without
/// executing a body; no grid bounds, coordinate uniqueness or lane ordering are inferred.
/// Iterator order is observable when lanes write the same shared storage or rebind a mutable
/// argument. This serial execution is not evidence of race freedom on a parallel device.
///
/// # Errors
///
/// Stops at the first runner error or alternate exit and returns that lane's ID and errors.
/// Setup failures listed by [`run_device_form_lane`] return with `lane: None`, even for an empty
/// iterator. Completed writes and host effects are not undone.
pub fn run_device_form_lanes<H: Host + ?Sized>(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    args: &[Value],
    builtin_inputs: &[MirKernelBuiltinInput],
    lanes: impl IntoIterator<Item = [u32; 3]>,
) -> Result<(), LaneRunFailure> {
    let prepared = RunnerPrepared::new(
        validated.program(),
        validated.validation(),
        validated.validation().types.as_table(),
    );
    run_device_form_lanes_prepared(
        &prepared,
        validated,
        function_id,
        host,
        args,
        builtin_inputs,
        lanes,
    )
}

/// [`run_device_form_lanes`] over whole-program indexes built earlier.
///
/// `prepared` must have been built from `validated`'s own program, validation context and type
/// table ([`RunnerPrepared::new`]); it can serve any number of calls on that unchanged program.
/// This identity requirement is not checked here. Arguments, builtin mapping, empty iteration,
/// return-value discard and shared mutation behavior are as for [`run_device_form_lanes`].
/// Mutable rebindings do not replace the caller's argument slots.
///
/// # Errors
///
/// As for [`run_device_form_lanes`]. Mismatched prepared indexes violate the caller contract
/// and are not promised a structured setup error.
pub fn run_device_form_lanes_prepared<H: Host + ?Sized>(
    prepared: &RunnerPrepared,
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    args: &[Value],
    builtin_inputs: &[MirKernelBuiltinInput],
    lanes: impl IntoIterator<Item = [u32; 3]>,
) -> Result<(), LaneRunFailure> {
    // Tensor arguments are shared, so a lane's element writes reach the
    // caller's tensors; a rebinding of a `mut` parameter stays in this copy.
    let mut args = args.to_vec();
    run_lanes(
        prepared,
        validated,
        function_id,
        host,
        &mut args,
        builtin_inputs,
        lanes,
        |_| {},
    )
}

/// Run `function_id`'s device form once as lane `[0, 0, 0]`, returning its optional normal result.
///
/// Intended for a sequential kernel without lane builtins: one execution is the whole launch.
/// The absence of builtins is not enforced; supplied global axes receive zero. `prepared` and
/// all input contracts are as for [`run_device_form_lanes_prepared`]. No tensor/scalar filtering
/// is applied to the returned `Value`. An ordinary MIR `Return` without an operand produces
/// `Some(Value::Unit)`; `None` means no normal return value was recorded.
///
/// Unlike the lane-sequence wrappers, this accepts mutable argument slots. A `mut` parameter
/// aliases a synthetic caller cell, so rebindings replace its `args` slot on success or failure,
/// including an alternate exit. Read-only/by-value slots are not replaced, though shared handle
/// mutations remain visible. There is no transactional write-back boundary.
///
/// # Errors
///
/// As for [`run_device_form_lanes`]; execution failures name `[0, 0, 0]`. `args` may already
/// contain mutable rebindings when an error is returned.
pub fn run_device_form_call_prepared<H: Host + ?Sized>(
    prepared: &RunnerPrepared,
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    args: &mut [Value],
    builtin_inputs: &[MirKernelBuiltinInput],
) -> Result<Option<Value>, LaneRunFailure> {
    let mut returned = None;
    run_lanes(
        prepared,
        validated,
        function_id,
        host,
        args,
        builtin_inputs,
        std::iter::once([0, 0, 0]),
        |value| returned = value,
    )?;
    Ok(returned)
}

/// Run setup once, then invoke `on_return` with each successful lane's optional normal result.
///
/// Setup validates interner presence, function lookup, supported matched builtins and argument
/// count before consuming the iterator. Builtin local/type correspondence and runtime argument
/// types are caller obligations; unmatched or duplicate metadata is not rejected.
///
/// Each lane runs as a call from a host frame: frame 0 is a frame of the same
/// function holding the `mut` arguments, and every `mut` parameter of the lane
/// frame aliases its cell there, as an ordinary call aliases the caller's
/// place. After the lane, the host cells hold the final `mut` values. These are copied into `args`
/// before frames are closed, so a later lane and the caller see them even on failure.
/// On success `on_return` receives an owned carrier after cleanup; containers may still
/// share backing storage with arguments or host state. The callback is not called for a failed
/// lane. No result or per-frame locals are carried into the next lane.
#[allow(clippy::too_many_arguments)]
fn run_lanes<H: Host + ?Sized>(
    prepared: &RunnerPrepared,
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    host: &mut H,
    args: &mut [Value],
    builtin_inputs: &[MirKernelBuiltinInput],
    lanes: impl IntoIterator<Item = [u32; 3]>,
    mut on_return: impl FnMut(Option<Value>),
) -> Result<(), LaneRunFailure> {
    let context = validated.validation();
    let program = validated.program();
    let fail = |message: String| LaneRunFailure {
        lane: None,
        errors: vec![RunnerError::internal(Span::default(), message)],
        raised: None,
    };
    let interner = context
        .interner
        .as_interner()
        .ok_or_else(|| fail("runner requires interner context".to_owned()))?;
    let function = validated
        .function_by_id(function_id)
        .ok_or_else(|| fail(format!("no MIR function with id {}", function_id.0)))?;

    // Resolve parameter order once, outside the hot lane loop. Builtins consume no argument
    // position; MutRef parameters need alias cells rather than ordinary by-value initialization.
    let mut arg_seeds: Vec<(usize, usize, bool)> = Vec::with_capacity(function.params.len());
    let mut lane_seeds: Vec<(usize, usize)> = Vec::with_capacity(builtin_inputs.len());
    let mut remaining = 0..args.len();
    for param in &function.params {
        let slot = param.local.0 as usize;
        if let Some(input) = builtin_inputs
            .iter()
            .find(|input| input.local == param.local)
        {
            let axis = match input.builtin {
                MirKernelBuiltin::GlobalInvocationX => 0,
                MirKernelBuiltin::GlobalInvocationY => 1,
                MirKernelBuiltin::GlobalInvocationZ => 2,
                other => {
                    return Err(fail(format!(
                        "device-form lane run does not feed builtin {other:?}"
                    )));
                }
            };
            lane_seeds.push((slot, axis));
        } else {
            let index = remaining
                .next()
                .ok_or_else(|| fail("too few arguments for the kernel's parameters".to_owned()))?;
            arg_seeds.push((slot, index, param.mode == MirParamMode::MutRef));
        }
    }
    if remaining.next().is_some() {
        return Err(fail(
            "too many arguments for the kernel's parameters".to_owned(),
        ));
    }

    let mut runner = Runner::with_prepared(
        prepared,
        program,
        context,
        context.types.as_table(),
        interner,
        host,
    );
    runner.kernel_policy = RunnerKernelPolicy::Execute;
    for lane in lanes {
        run_one_lane(
            &mut runner,
            function_id,
            args,
            &arg_seeds,
            &lane_seeds,
            lane,
            &mut on_return,
        )?;
    }
    Ok(())
}

/// Execute one isolated lane on a runner, recycling both frame slot buffers after cleanup.
/// The synthetic caller frame preserves direct mutable-reference rebinding semantics.
pub(super) fn run_one_lane<H: Host + ?Sized>(
    runner: &mut Runner<'_, H>,
    function_id: MirFunctionId,
    args: &mut [Value],
    arg_seeds: &[(usize, usize, bool)],
    lane_seeds: &[(usize, usize)],
    lane: [u32; 3],
    on_return: &mut impl FnMut(Option<Value>),
) -> Result<(), LaneRunFailure> {
    // Frame zero only supplies addressable MutRef cells; run_until_depth(1) keeps its body
    // from executing. Slot allocations are cleared and recycled after each lane.
    let mut caller = runner.new_frame_from_pool(function_id, MirBlockId(0));
    let mut frame = runner.new_frame_from_pool(function_id, MirBlockId(0));
    for &(slot, index, place) in arg_seeds {
        let value = args[index].clone();
        let cell = if place {
            let local = MirLocalId(u32::try_from(slot).unwrap_or(u32::MAX));
            frame.aliases.insert(
                local,
                crate::PlaceAlias {
                    frame: 0,
                    base: MirPlaceBase::Local(local),
                },
            );
            caller.locals.get_mut(slot)
        } else {
            frame.locals.get_mut(slot)
        };
        if let Some(cell) = cell {
            *cell = Some(value);
        }
    }
    for &(slot, axis) in lane_seeds {
        if let Some(cell) = frame.locals.get_mut(slot) {
            *cell = Some(Value::Int(i64::from(lane[axis])));
        }
    }
    runner.resume_frame(caller);
    runner.resume_frame(frame);
    runner.run_until_depth(1);
    // Copy alias cells before cleanup or error inspection: a throw does not undo a prior
    // rebind, just as it does not undo element writes through shared tensor handles.
    if let Some(caller) = runner.frames.first_mut() {
        for &(slot, index, place) in arg_seeds {
            if place && let Some(Some(value)) = caller.locals.get_mut(slot).map(Option::take) {
                args[index] = value;
            }
        }
    }
    // Return/error slots belong to the whole runner, so drain them between independent lanes.
    runner.close_all_frames_and_recycle();
    let returned = runner.return_value.take();
    let raised = runner.return_error.take();
    runner.yielded = None;
    if !runner.errors.is_empty() {
        return Err(LaneRunFailure {
            lane: Some(lane),
            errors: std::mem::take(&mut runner.errors),
            raised: None,
        });
    }
    // A lane that exits through the error channel failed: dropping the
    // raised value would let a partial write pass as a result. The lanes
    // before it, and this lane's writes before the throw, stay written,
    // as the sequential meaning leaves them.
    if let Some(raised) = raised {
        return Err(LaneRunFailure {
            lane: Some(lane),
            errors: vec![RunnerError::internal(
                Span::default(),
                format!("the kernel raised an error value: {raised:?}"),
            )],
            raised: Some(raised),
        });
    }
    on_return(returned);
    Ok(())
}
