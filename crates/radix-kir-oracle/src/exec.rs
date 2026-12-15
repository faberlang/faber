//! Structured workgroup execution with isolated per-lane state.

mod collective;
mod expr_frame;
mod group;
mod lane;
mod ops;
mod stmt_frame;
mod unsupported;

pub use unsupported::unsupported;

use crate::memory::{AccessError, Buffer, Memory, Value};
use group::{Group, State};
use radix_kir::ir::{Constant, Rounding, StorePolicy, VarId};
use radix_kir::param::Param;
use radix_kir::semantics::{self, NumericError};
use radix_kir::types::{ElemType, ScalarType, Type};
use radix_kir::{Kernel, NamedExtents, Program, Size, SizeError, Stage, StageWork};
use std::collections::BTreeMap;
use std::fmt;
use unsupported::not_yet;

#[cfg(test)]
#[allow(unused_imports)]
use {
    expr_frame::ExprFrame,
    group::{SchedulerStatus, TestScheduler},
    lane::{Lane, mismatch},
    ops::{arith, convert, fit, int_arith, overflow},
    radix_kir::fold::{Fold, FoldOp, FoldOrder, FoldScope},
    radix_kir::ir::{ArithOp, Axis, CompareOp, DecimalOp, Expr, MathFn, Place, Stmt},
    radix_kir::types::AccessWidth,
    stmt_frame::{BindingFrame, BlockFrame, FrameProgress, StmtFrame, StoreFrame, StorePause},
    unsupported::impossible,
};

/// A fault recorded for a lane: the reference for what a device fault record
/// holds.
#[derive(Debug, Clone, PartialEq)]
pub enum FaultKind {
    /// A `Fault` statement.
    Explicit { code: u32, detail: Option<Value> },
    /// An integer division or remainder by zero.
    DivideByZero,
    /// A trapping store or conversion that did not fit, or an exact integer
    /// intermediate that left ruling 17's envelope.
    Trap(NumericError),
}

/// The lowest faulting lane and what it hit.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultReport {
    /// The linear lane index: `linear_group * threads_per_group + linear_thread`,
    /// with x fastest in both.
    pub lane: u64,
    pub kind: FaultKind,
}

/// What a run did.
#[derive(Debug, Clone, PartialEq)]
pub struct Execution {
    /// The number of lanes that ran.
    pub lanes: u64,
    /// The lowest faulting lane, if any lane faulted. A faulting lane stops;
    /// the others carry on, as on a device.
    pub fault: Option<FaultReport>,
}

/// Why the oracle could not run a program (as opposed to a fault of the
/// program, which is an [`Execution`] with a fault).
#[derive(Debug, Clone, PartialEq)]
pub enum OracleError {
    /// The program uses constructs the oracle refuses by name: no supported
    /// form exists, so every listed construct is a permanent refusal.
    Unsupported {
        constructs: Vec<String>,
    },
    /// The program uses constructs this oracle has not implemented yet. Same
    /// prose as [`Self::Unsupported`], with its own variant so a caller can
    /// tell a gap from a permanent refusal.
    NotYet {
        constructs: Vec<String>,
    },
    /// The program has a routine stage: the oracle executes kernel bodies
    /// only, and a provider's routine has no body to step.
    RoutineStage {
        /// The one-based stage index.
        stage: usize,
        /// The routine's name.
        routine: String,
    },
    UndefinedVariable(VarId),
    UnknownBuffer(String),
    MissingExtent {
        buffer: String,
        axis: u8,
    },
    MissingScalar(String),
    /// A value of the wrong kind met an operation.
    TypeMismatch {
        context: String,
    },
    OutOfBounds {
        buffer: String,
        index: i128,
        len: usize,
    },
    Size(SizeError),
    /// A numeric refusal that is not a device trap: a `Plain` store that did
    /// not fit (the program broke its own statement), or an operation the
    /// reference does not define.
    Numeric {
        context: String,
        error: NumericError,
    },
    /// An integer operation left the exact range the oracle computes in.
    Overflow {
        context: String,
    },
    /// A fold the oracle cannot run.
    Fold {
        reason: String,
    },
    /// A bound tensor outside the 32-bit index domain every printer shares:
    /// the oracle refuses what a device would silently wrap.
    IndexDomain(radix_kir::program::IndexDomainError),
    /// The program's target is not a built-in entry, so the oracle has no
    /// subgroup width to run it with.
    UnknownTarget(radix_kir::TargetId),
    /// Legalization refused a named numeric construct.
    Legalize(radix_kir::LegalizeError),
    /// Exact integer arithmetic in legalized KIR left its declared carrier.
    CarrierOverflow {
        carrier: ScalarType,
    },
    /// A `For` step of zero.
    ZeroStep,
    /// The step budget ran out (a `Loop` that does not end).
    StepLimit {
        limit: u64,
    },
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RoutineStage { stage, routine } => write!(
                f,
                "stage {stage} calls routine `{routine}`, which the oracle does not execute"
            ),
            Self::Unsupported { constructs } | Self::NotYet { constructs } => write!(
                f,
                "the oracle does not implement: {}",
                constructs.join(", ")
            ),
            Self::UndefinedVariable(var) => {
                write!(f, "variable v{} read before it has a value", var.0)
            }
            Self::UnknownBuffer(name) => write!(f, "no buffer `{name}` is bound"),
            Self::MissingExtent { buffer, axis } => {
                write!(f, "no extent bound for {buffer}.{axis}")
            }
            Self::MissingScalar(name) => write!(f, "no scalar `{name}` is bound"),
            Self::TypeMismatch { context } => write!(f, "type mismatch: {context}"),
            Self::OutOfBounds { buffer, index, len } => write!(
                f,
                "index {index} is outside buffer `{buffer}` of {len} elements"
            ),
            Self::Size(error) => write!(f, "{error}"),
            Self::Numeric { context, error } => write!(f, "{context}: {error}"),
            Self::Overflow { context } => write!(
                f,
                "exact integer arithmetic overflowed 128 bits in {context}"
            ),
            Self::Fold { reason } => write!(f, "fold: {reason}"),
            Self::IndexDomain(error) => write!(f, "{error}"),
            Self::UnknownTarget(id) => write!(
                f,
                "target `{id}` is not a built-in target, so its subgroup width is unknown"
            ),
            Self::Legalize(error) => write!(f, "legalization failed: {error:?}"),
            Self::CarrierOverflow { carrier } => {
                write!(f, "legalized integer arithmetic left carrier {carrier}")
            }
            Self::ZeroStep => f.write_str("a counted loop with a zero step"),
            Self::StepLimit { limit } => write!(
                f,
                "more than {limit} statements ran (a loop that does not end?)"
            ),
        }
    }
}

impl std::error::Error for OracleError {}

/// How the oracle evaluates floating-point arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Follow the program's operations and order in the stored precision
    /// (`f32` arithmetic stays `f32`, a defined fold runs in its defined
    /// order, an explicit `Fma` is fused and a plain `a * b + c` is two
    /// roundings). Predicts the bits of a
    /// [`Determinism::Deterministic`](radix_kir::Determinism) program.
    #[default]
    Exact,
    /// Evaluate float arithmetic in `f64`, fold exactly in `f64` and keep
    /// float buffer values in `f64` until the caller reads them with
    /// [`Memory::reference`]. This is the oracle the 2026-11-05 reduction
    /// ruling names: a result is acceptable when its error against these
    /// values is within [`reduction_within_bound`].
    Reference,
}

/// Run limits and mode.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// The most statements the whole run may execute.
    pub step_limit: u64,
    pub mode: Mode,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            step_limit: 200_000_000,
            mode: Mode::Exact,
        }
    }
}

/// Run `program` over `memory` in [`Mode::Reference`]: float arithmetic in
/// `f64`, exact folds, and results read with [`Memory::reference`].
///
/// # Errors
///
/// See [`OracleError`].
pub fn run_reference(program: &Program, memory: &mut Memory) -> Result<Execution, OracleError> {
    run_with(
        program,
        memory,
        Config {
            mode: Mode::Reference,
            ..Config::default()
        },
    )
}

/// The reduction ruling's bound (2026-11-05): `got`, a reduction result over
/// `n` `f32` elements, is acceptable when its error against the f64 or exact
/// `reference` is within `sqrt(n) * 2^-24 * sum_abs`, where `sum_abs` is
/// the sum of the absolute values of the reduced elements.
///
/// A non-finite `got` or `reference` is within the bound only when both are
/// the same non-finite value (or both are NaN); a finite one never is.
pub fn reduction_within_bound(got: f32, reference: f64, n: usize, sum_abs: f64) -> bool {
    let got = f64::from(got);
    if !got.is_finite() || !reference.is_finite() {
        return same_non_finite(got, reference);
    }
    // Precision loss converting n to f64 is irrelevant at any real count.
    #[allow(
        clippy::cast_precision_loss,
        reason = "n is a real element count, far below 2^53"
    )]
    let bound = (n as f64).sqrt() * REDUCTION_UNIT * sum_abs;
    (got - reference).abs() <= bound
}

/// Two NaNs, or two infinities of one sign. A finite value is never the same
/// as a non-finite one.
fn same_non_finite(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a.is_infinite() && a == b)
}

/// The `f32` unit in the reduction bound: `2^-24`.
pub const REDUCTION_UNIT: f64 = 1.0 / 16_777_216.0;

/// The route-agreement tolerance (2026-11-05): the same program on two
/// devices agrees to about 1e-6, relative to `sum_abs`, for reductions.
pub const ROUTE_AGREEMENT: f64 = radix_kir::KERNEL_RTOL;

/// Two device answers for one reduction agree when their difference is within
/// `1e-6 * sum_abs` (or both are the same non-finite value).
pub fn route_agreement(a: f64, b: f64, sum_abs: f64) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return same_non_finite(a, b);
    }
    (a - b).abs() <= ROUTE_AGREEMENT * sum_abs
}

/// Run `program` over `memory` with the default limits.
///
/// # Errors
///
/// See [`OracleError`].
pub fn run(program: &Program, memory: &mut Memory) -> Result<Execution, OracleError> {
    run_with(program, memory, Config::default())
}

/// Run `program` over `memory` with `config`.
///
/// # Errors
///
/// See [`OracleError`].
pub fn run_with(
    program: &Program,
    memory: &mut Memory,
    config: Config,
) -> Result<Execution, OracleError> {
    run_inner(program, memory, config, false)
}

/// Legalize `program` for `target` and run the legalized KIR with carrier
/// checks enabled.
///
/// # Errors
///
/// See [`OracleError`].
pub fn run_legalized(
    program: &Program,
    target: &radix_kir::Target,
    memory: &mut Memory,
) -> Result<Execution, OracleError> {
    run_legalized_with(program, target, memory, Config::default())
}

/// Legalize `program` for `target` and run the legalized KIR with `config` and
/// carrier checks enabled.
///
/// # Errors
///
/// See [`OracleError`].
pub fn run_legalized_with(
    program: &Program,
    target: &radix_kir::Target,
    memory: &mut Memory,
    config: Config,
) -> Result<Execution, OracleError> {
    let legal = radix_kir::legalize(program, target).map_err(OracleError::Legalize)?;
    run_inner(legal.program(), memory, config, true)
}

fn run_inner(
    program: &Program,
    memory: &mut Memory,
    config: Config,
    legalized: bool,
) -> Result<Execution, OracleError> {
    preflight_program(program, memory)?;
    let subgroup_width = radix_kir::Target::builtin(&program.target)
        .ok_or_else(|| OracleError::UnknownTarget(program.target.clone()))?
        .subgroup_width as usize;
    let reference = config.mode == Mode::Reference;
    memory.references.clear();
    if reference {
        for stage in &program.stages {
            memory.references.extend(shadow_of(stage.params(), memory));
        }
    }
    let bindings = bindings_of(memory);
    let mut scratch = allocate_scratch(program, &bindings, reference)?;
    let env = StageEnv {
        bindings: &bindings,
        subgroup_width,
        legalized,
        config,
    };
    let mut execution = Execution {
        lanes: 0,
        fault: None,
    };
    let mut steps = 0;
    for stage in &program.stages {
        let count = run_stage(
            stage,
            memory,
            &mut scratch,
            env,
            &mut steps,
            &mut execution.fault,
        )?;
        execution.lanes =
            execution
                .lanes
                .checked_add(count)
                .ok_or_else(|| OracleError::Overflow {
                    context: "program lanes".into(),
                })?;
    }
    Ok(execution)
}

#[derive(Clone, Copy)]
struct StageEnv<'a> {
    bindings: &'a NamedExtents,
    subgroup_width: usize,
    legalized: bool,
    config: Config,
}

fn preflight_program(program: &Program, memory: &Memory) -> Result<(), OracleError> {
    let constructs = unsupported(program);
    if !constructs.is_empty() {
        return Err(OracleError::Unsupported { constructs });
    }
    for (index, stage) in program.stages.iter().enumerate() {
        let StageWork::Routine(call) = &stage.work else {
            continue;
        };
        return Err(OracleError::RoutineStage {
            stage: index + 1,
            routine: call.name.clone(),
        });
    }
    program
        .check_index_domain(&bindings_of(memory))
        .map_err(OracleError::IndexDomain)
}

fn allocate_scratch(
    program: &Program,
    bindings: &NamedExtents,
    reference: bool,
) -> Result<Memory, OracleError> {
    let mut scratch = Memory::new();
    for array in &program.scratch {
        allocate(
            &mut scratch,
            &array.name,
            &array.elem,
            &array.len,
            bindings,
            reference,
            array.init == radix_kir::ScratchInit::Zero,
        )?;
    }
    Ok(scratch)
}

fn run_stage(
    stage: &Stage,
    memory: &mut Memory,
    scratch: &mut Memory,
    env: StageEnv<'_>,
    steps: &mut u64,
    fault: &mut Option<FaultReport>,
) -> Result<u64, OracleError> {
    // preflight_program refuses routine stages before this loop, so every stage
    // here has a kernel body.
    let Some(kernel) = stage.kernel() else {
        return Err(OracleError::RoutineStage {
            stage: 0,
            routine: stage.name().to_owned(),
        });
    };
    let (workgroup, grid) = stage.launch.eval(env.bindings).map_err(OracleError::Size)?;
    let threads = shape_product(workgroup)?;
    let groups = shape_product(grid)?;
    // A stage that splits its lanes numbers a fault's lane by the window's
    // `first` plus the grid position, as a device does.
    let window_first = stage
        .lane_window()
        .and_then(|name| memory.ranges.get(name))
        .map_or(0, |(first, _)| u64::from(*first));
    let count = threads
        .checked_mul(groups)
        .ok_or_else(|| OracleError::Overflow {
            context: "launch lanes".into(),
        })?;
    let reference = env.config.mode == Mode::Reference;
    for group_linear in 0..groups {
        let mut shared = allocate_shared(kernel, env.bindings, reference)?;
        let states = init_group_states(kernel, threads, env.bindings, reference)?;
        let mut group = Group {
            kernel_params: &kernel.params,
            memory,
            shared: &mut shared,
            scratch,
            bindings: env.bindings,
            workgroup,
            coordinates: unlinear(group_linear, grid),
            states,
            steps,
            subgroup_width: env.subgroup_width,
            legalized: env.legalized,
            config: env.config,
            fault,
            lane_base: group_linear * threads + window_first,
        };
        let active: Vec<usize> = (0..group.states.len()).collect();
        group.block(&kernel.body, &active)?;
    }
    Ok(count)
}

fn shape_product(shape: [u64; 3]) -> Result<u64, OracleError> {
    shape
        .into_iter()
        .try_fold(1u64, u64::checked_mul)
        .ok_or_else(|| OracleError::Overflow {
            context: "launch geometry".into(),
        })
}

fn allocate_shared(
    kernel: &Kernel,
    bindings: &NamedExtents,
    reference: bool,
) -> Result<Memory, OracleError> {
    let mut shared = Memory::new();
    for array in &kernel.shared {
        allocate(
            &mut shared,
            &array.name,
            &array.elem,
            &array.len,
            bindings,
            reference,
            false,
        )?;
    }
    Ok(shared)
}

fn init_group_states(
    kernel: &Kernel,
    threads: u64,
    bindings: &NamedExtents,
    reference: bool,
) -> Result<Vec<State>, OracleError> {
    let mut states = Vec::new();
    for _ in 0..threads {
        let mut private = Memory::new();
        for array in &kernel.private {
            allocate(
                &mut private,
                &array.name,
                &array.elem,
                &array.len,
                bindings,
                reference,
                false,
            )?;
            if let Some(values) = &array.init {
                init_private(&mut private, &array.name, values, reference)?;
            }
        }
        states.push(State {
            vars: BTreeMap::new(),
            var_types: BTreeMap::new(),
            private,
        });
    }
    Ok(states)
}

fn allocate(
    memory: &mut Memory,
    name: &str,
    elem: &Type,
    len: &Size,
    bindings: &NamedExtents,
    reference: bool,
    initialized: bool,
) -> Result<(), OracleError> {
    let Type::Scalar(ty) = elem else {
        return Err(not_yet("non-scalar arrays"));
    };
    let len = usize::try_from(len.eval(bindings).map_err(OracleError::Size)?).map_err(|_| {
        OracleError::Overflow {
            context: "array length".into(),
        }
    })?;
    len.checked_mul(ty.size_bytes() as usize)
        .ok_or_else(|| OracleError::Overflow {
            context: "array bytes".into(),
        })?;
    memory
        .buffers
        .insert(name.to_owned(), Buffer::zeroed(*ty, len));
    memory
        .initialized
        .insert(name.to_owned(), vec![initialized; len]);
    if reference && ty.is_float() {
        memory.references.insert(name.to_owned(), vec![0.0; len]);
    }
    Ok(())
}

fn init_private(
    memory: &mut Memory,
    name: &str,
    values: &[Constant],
    reference: bool,
) -> Result<(), OracleError> {
    let Some(buffer) = memory.buffers.get_mut(name) else {
        return Err(OracleError::UnknownBuffer(name.to_owned()));
    };
    let mut ref_values = Vec::with_capacity(values.len());
    for (index, constant) in values.iter().enumerate() {
        let value = match constant {
            Constant::Bool(flag) => Value::Bool(*flag),
            Constant::Int { ty, value } => match semantics::bits_width(*ty) {
                Some(width) => Value::Bits {
                    width,
                    value: u64::try_from(*value & i128::from(semantics::bits_mask(width)))
                        .unwrap_or(0),
                },
                None => Value::Int(*value),
            },
            Constant::Float {
                ty: ScalarType::F32,
                value,
            } => {
                ref_values.push(*value);
                Value::F32(semantics::f64_to_f32(*value, Rounding::NearestEven))
            }
            Constant::Float { value, .. } => {
                ref_values.push(*value);
                Value::F64(*value)
            }
        };
        let index_i128 = i128::try_from(index).map_err(|_| OracleError::Overflow {
            context: "array index".into(),
        })?;
        buffer
            .write(index_i128, &value, StorePolicy::Plain)
            .map_err(|err| match err {
                AccessError::OutOfBounds { index, len } => OracleError::OutOfBounds {
                    buffer: name.to_owned(),
                    index,
                    len,
                },
                AccessError::Mismatch { elem, value } => OracleError::TypeMismatch {
                    context: format!("constant init for `{name}` ({elem} <- {value})"),
                },
                AccessError::Numeric(error) => OracleError::Numeric {
                    context: format!("constant init for `{name}`"),
                    error,
                },
                AccessError::Unsupported(what) => OracleError::Unsupported {
                    constructs: vec![what.to_owned()],
                },
            })?;
    }
    if reference && let Some(cells) = memory.references.get_mut(name) {
        for (slot, val) in cells.iter_mut().zip(ref_values) {
            *slot = val;
        }
    }
    if let Some(init) = memory.initialized.get_mut(name) {
        init.fill(true);
    }
    Ok(())
}

/// The `f64` shadow of every bound float buffer a kernel declares: each
/// element widened exactly.
fn shadow_of(params: &[Param], memory: &Memory) -> BTreeMap<String, Vec<f64>> {
    let mut shadow = BTreeMap::new();
    for param in params {
        let Param::Buffer {
            name,
            elem: ElemType::Value(Type::Scalar(ty)),
            ..
        } = param
        else {
            continue;
        };
        let Some(buffer) = memory.buffers.get(name) else {
            continue;
        };
        if !ty.is_float() || buffer.elem() != *ty {
            continue;
        }
        let values = (0..buffer.len())
            .map(|i| match buffer.read(i as i128) {
                Ok(Value::F32(x)) => f64::from(x),
                Ok(Value::F64(x)) => x,
                _ => f64::NAN,
            })
            .collect();
        shadow.insert(name.clone(), values);
    }
    shadow
}

fn unlinear(linear: u64, shape: [u64; 3]) -> [u64; 3] {
    [
        linear % shape[0],
        (linear / shape[0]) % shape[1],
        linear / (shape[0] * shape[1]),
    ]
}

fn bindings_of(memory: &Memory) -> NamedExtents {
    memory
        .extents
        .iter()
        .fold(NamedExtents::new(), |bindings, ((buffer, axis), value)| {
            bindings.with(buffer, *axis, *value)
        })
}

#[derive(Debug)]
enum Stop {
    Fault(FaultKind),
    Error(OracleError),
}

impl From<OracleError> for Stop {
    fn from(error: OracleError) -> Self {
        Self::Error(error)
    }
}

enum Flow {
    Next,
    Break,
    Return,
}

#[cfg(test)]
#[path = "exec_test.rs"]
mod tests;
