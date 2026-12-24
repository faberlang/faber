//! The validator: every program is checked against a target before printing.
//!
//! A program that fails is refused by name; nothing falls back silently. The
//! result is either a [`ValidationReport`] (every implemented check passed) or
//! the list of [`ValidationError`]s found.
//!
//! # Implemented checks ([`Check`])
//!
//! * **Target identity:** the program was built for this target.
//! * **Sizes:** every `Size` is well-formed (no literal overflow, underflow,
//!   division by zero or `RoundDown` by zero) and names only declared buffers.
//! * **References:** every place, extent, scalar and range names a declared
//!   parameter, array or scratch; every `Extent` parameter has an extent-map
//!   entry; atomics have the operands their operation needs.
//! * **Scoping:** variables are defined before use and never redefined,
//!   `Assign` writes only `Var` locals, a `Var` is assigned on every path
//!   before it is read, fragments are loaded before use, `Break` occurs only
//!   directly inside a `Loop`, a counted loop or scan block has a nonzero
//!   step, and shared arrays, private arrays and scratch buffers have unique
//!   names.
//! * **Barrier uniformity:** a barrier, a workgroup- or grid-scope fold and a
//!   scan must be reached by the whole workgroup. They may not sit under an
//!   `If`, `For` or `Loop` whose controlling value is not workgroup-uniform,
//!   and may not follow a `Return` or `Fault` that is reachable under a
//!   non-uniform condition. A uniform early `Return` (for example surplus
//!   workgroups returning before the first barrier) is allowed. A reachable
//!   `Fault` counts like a `Return`: a faulting lane that a later barrier
//!   waits for is a deadlock.
//! * **Subgroup uniformity:** subgroup operations (subgroup folds, broadcast,
//!   shuffle) require subgroup-uniform control (workgroup-uniform when the
//!   target requires uniform control).
//! * **Launch fits:** literal workgroup shapes fit `max_workgroup` and literal
//!   grids fit `max_grid`. A launch that is not literal is *deferred to
//!   launch time* and listed in the report, because the dispatcher evaluates
//!   it against bound shapes.
//! * **Arrays fit:** shared and private arrays fit the target when their `Size`
//!   folds, and otherwise must declare `max_len`.
//! * **Fragments:** every fragment request has an entry for (target, element
//!   type, shape) at the program's tier, and a fragment is filled or loaded
//!   (`FragFill`, `FragLoad`) before it is used.
//! * **Fold order:** partial counts are powers of two. A hardware-ordered
//!   (`Target`) fold is allowed at every tier for a [`Determinism::Bounded`]
//!   program (the reduction bound covers it).
//! * **Determinism:** a [`Determinism::Deterministic`] program refuses, by
//!   name, a `Target`-ordered float `Sum`, `Product` or `Mean`
//!   ([`ValidationError::NondeterministicFold`]) and atomic float accumulation
//!   ([`ValidationError::NondeterministicAtomic`]). Scans have only the
//!   defined `Blocked` order, so they need no rule. It also refuses, as
//!   [`ValidationError::NondeterministicOperation`], a float vector `Dot` and
//!   a float `TileMma`, whose accumulation order the target chooses; the
//!   integer forms are exact and stay legal.
//! * **Capability:** every named operation is lowerable by the target (see
//!   [`crate::capability`]); matrix fragments are reported by the fragment
//!   check.
//!
//! * **Types:** lexical type environments infer `Let` values and check every
//!   expression, memory access and statement operand. Raw validation refuses
//!   the legal-only nodes ([`ValidationError::LegalOnlyNode`]);
//!   [`check_legal`] admits them under the legal typing rules instead.
//! * **Store ownership:** lane-domain plain stores must have a statically
//!   disjoint lane mapping. Atomics are exempt; float atomic addition needs
//!   at least `relaxed` and is still refused in deterministic programs.
//! * **Parameter order:** parameters equal the independently pinned signature,
//!   including their spaces, types and access modes.

use crate::capability::{self, CapabilityReport, Feature, Requirement};
use crate::fold::{FoldOrder, FoldScope};
use crate::fragment::{FragId, FragShape, FragmentSpec};
use crate::ir::{AtomicOp, Block, Expr, Place, Stmt, StorePolicy, VarId};
use crate::param::Param;
use crate::program::{
    Determinism, Kernel, Program, RoutineOp, RoutineOpKind, Stage, StageSpan, StageWork,
};
use crate::size::{NamedExtents, Size, SizeError};
use crate::target::{Target, TargetId};
use crate::types::{ElemType, ScalarType, Type};
use crate::uniformity::{KernelUniformity, Uniformity, analyze_stage};
use crate::walk::{exprs_of_stmt, for_each_expr};
use radix_syntax::KernelTier;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};

/// A check the validator knows by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Check {
    TargetIdentity,
    Sizes,
    References,
    Scoping,
    BarrierUniformity,
    SubgroupUniformity,
    LaunchFits,
    ArraysFit,
    Fragments,
    FoldOrder,
    Determinism,
    Capability,
    TypeChecking,
    StoreOwnership,
    ParameterOrder,
    StageSpan,
}

impl Check {
    pub const fn name(self) -> &'static str {
        match self {
            Self::TargetIdentity => "target-identity",
            Self::Sizes => "sizes",
            Self::References => "references",
            Self::Scoping => "scoping",
            Self::BarrierUniformity => "barrier-uniformity",
            Self::SubgroupUniformity => "subgroup-uniformity",
            Self::LaunchFits => "launch-fits",
            Self::ArraysFit => "arrays-fit",
            Self::Fragments => "fragments",
            Self::FoldOrder => "fold-order",
            Self::Determinism => "determinism",
            Self::Capability => "capability",
            Self::TypeChecking => "type-checking",
            Self::StoreOwnership => "store-ownership",
            Self::ParameterOrder => "parameter-order",
            Self::StageSpan => "stage-span",
        }
    }
}

/// A check that exists but did not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotRun {
    pub check: Check,
    pub reason: &'static str,
}

/// The outcome of a validation that found no errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationReport {
    pub target: TargetId,
    /// The implemented checks, all of which passed.
    pub passed: Vec<Check>,
    /// Checks that are not implemented yet. Never part of `passed`.
    pub not_run: Vec<NotRun>,
    /// Facts the validator could not decide statically and the dispatcher must
    /// check at bind time.
    pub deferred_to_launch: Vec<String>,
    /// Facts the builder states and the validator does not prove (a
    /// cooperative stage's split ownership): a test must gate each one.
    pub asserted: Vec<String>,
    pub capability: CapabilityReport,
}

impl ValidationReport {
    /// A text rendering: passed checks, checks not run, deferred checks.
    pub fn render(&self) -> String {
        let mut out = format!("target {}\n", self.target);
        let passed = self
            .passed
            .iter()
            .map(|c| c.name())
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "passed: {passed}");
        for not_run in &self.not_run {
            let _ = writeln!(
                out,
                "not run: {} ({})",
                not_run.check.name(),
                not_run.reason
            );
        }
        for deferred in &self.deferred_to_launch {
            let _ = writeln!(out, "deferred to launch: {deferred}");
        }
        for asserted in &self.asserted {
            let _ = writeln!(out, "asserted, not proven: {asserted}");
        }
        out
    }
}

/// Why control flow around a cooperative operation is unsafe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlHazard {
    /// Under a branch or loop whose controlling value has this level.
    NonUniformControl(Uniformity),
    /// After a `Return` or `Fault` reachable under a non-uniform condition.
    AfterDivergentExit,
}

impl fmt::Display for ControlHazard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUniformControl(level) => write!(f, "under {} control", level.name()),
            Self::AfterDivergentExit => {
                f.write_str("after a return or fault reachable under non-uniform control")
            }
        }
    }
}

/// A validation refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum ValidationError {
    TargetMismatch {
        program: TargetId,
        target: TargetId,
    },
    Size {
        context: String,
        error: SizeError,
    },
    UnknownName {
        kernel: String,
        kind: &'static str,
        name: String,
    },
    UndefinedVariable {
        kernel: String,
        var: VarId,
    },
    RedefinedVariable {
        kernel: String,
        var: VarId,
    },
    AssignToImmutable {
        kernel: String,
        var: VarId,
    },
    /// A mutable local is read on a path that has not assigned it.
    UninitializedVariable {
        kernel: String,
        var: VarId,
    },
    /// A counted loop or a scan block whose literal step is zero.
    ZeroStep {
        kernel: String,
        what: &'static str,
    },
    /// Two shared arrays, private arrays or scratch buffers share a name.
    DuplicateName {
        kernel: String,
        kind: &'static str,
        name: String,
    },
    UndefinedFragment {
        kernel: String,
        frag: FragId,
    },
    BreakOutsideLoop {
        kernel: String,
    },
    BreakInCountedLoop {
        kernel: String,
    },
    /// A loop that names a serial law but does not step by one.
    SerialLawStep {
        kernel: String,
        law: &'static str,
    },
    MissingExtentMapping {
        kernel: String,
        buffer: String,
        axis: u8,
    },
    BadAtomic {
        kernel: String,
        reason: &'static str,
    },
    BarrierNotUniform {
        kernel: String,
        operation: String,
        hazard: ControlHazard,
    },
    SubgroupNotUniform {
        kernel: String,
        operation: String,
        hazard: ControlHazard,
    },
    LaunchZero {
        kernel: String,
        what: &'static str,
    },
    LaunchExceedsWorkgroup {
        kernel: String,
        requested: u128,
        max: u32,
    },
    LaunchExceedsGrid {
        kernel: String,
        axis: usize,
        requested: u64,
        max: u64,
    },
    /// A stage that folds, broadcasts or shuffles across a subgroup has a
    /// workgroup that is not a literal whole number of the target's
    /// subgroups, so some subgroup would run with lanes missing.
    SubgroupLaunch {
        kernel: String,
        /// The workgroup's literal width, when it has one.
        workgroup: Option<u64>,
        subgroup: u32,
    },
    ArrayUnbounded {
        kernel: String,
        array: String,
    },
    ArraysTooLarge {
        kernel: String,
        space: &'static str,
        bytes: u64,
        max: u64,
    },
    FragmentUnavailable {
        kernel: String,
        target: TargetId,
        elem: ScalarType,
        shape: FragShape,
        tier: KernelTier,
    },
    InvalidFoldOrder {
        kernel: String,
        reason: String,
    },
    InvalidMatmul2d {
        kernel: String,
        reason: String,
    },
    /// A stage's span statement does not fit its kernel or launch.
    StageSpan {
        kernel: String,
        reason: String,
    },
    /// A deterministic program has a hardware-ordered float fold.
    NondeterministicFold {
        kernel: String,
        op: &'static str,
        ty: ScalarType,
    },
    /// A deterministic program accumulates floats with an atomic.
    NondeterministicAtomic {
        kernel: String,
        place: String,
    },
    /// A deterministic program uses a float operation whose accumulation order
    /// the target chooses (a vector `Dot` or a matrix-tile multiply).
    NondeterministicOperation {
        kernel: String,
        op: &'static str,
        ty: ScalarType,
    },
    TypeChecking {
        kernel: String,
        context: String,
        reason: String,
    },
    /// A node only legalized KIR may contain ([`crate::ir::Expr::Word`] or
    /// [`crate::ir::Expr::Overflows`]) met raw validation.
    LegalOnlyNode {
        kernel: String,
        node: &'static str,
    },
    /// Legal KIR retains a store policy requiring numeric expansion.
    IllegalStorePolicy {
        kernel: String,
        policy: crate::ir::StorePolicy,
    },
    /// An integer arithmetic expression has not been rewritten to one explicit carrier.
    LegalIntegerCarrier {
        kernel: String,
        operation: String,
    },
    StoreOwnership {
        kernel: String,
        place: String,
        reason: &'static str,
    },
    ReadWindowUnproven {
        kernel: String,
        target: String,
    },
    FloatAtomicTier {
        kernel: String,
        place: String,
    },
    ParameterOrder {
        kernel: String,
        index: usize,
    },
    /// A routine call the target's routine table does not serve: no row for
    /// the operation kind at the `out` buffer's element type.
    RoutineUnavailable {
        stage: String,
        op: RoutineOpKind,
        /// The `out` buffer's scalar element, when it has one.
        elem: Option<ScalarType>,
        target: TargetId,
    },
    /// A routine call in a program that promises bit-reproducible results:
    /// the provider computes the bits, and this repository cannot promise
    /// them.
    RoutineNotDeterministic {
        stage: String,
    },
    /// A routine stage whose launch is not one host invocation: the launch
    /// must fold to a 1x1 grid and the span must be [`StageSpan::First`].
    RoutineLaunch {
        stage: String,
    },
    Unsupported {
        target: TargetId,
        missing: Vec<Requirement>,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TargetMismatch { program, target } => {
                write!(
                    f,
                    "program was built for target `{program}`, not `{target}`"
                )
            }
            Self::Size { context, error } => write!(f, "{context}: {error}"),
            Self::UnknownName { kernel, kind, name } => {
                write!(f, "kernel `{kernel}`: unknown {kind} `{name}`")
            }
            Self::UndefinedVariable { kernel, var } => write!(
                f,
                "kernel `{kernel}`: variable v{} used before definition",
                var.0
            ),
            Self::RedefinedVariable { kernel, var } => {
                write!(f, "kernel `{kernel}`: variable v{} defined twice", var.0)
            }
            Self::AssignToImmutable { kernel, var } => {
                write!(f, "kernel `{kernel}`: v{} is not a mutable local", var.0)
            }
            Self::UninitializedVariable { kernel, var } => write!(
                f,
                "kernel `{kernel}`: variable v{} is read before every path assigns it",
                var.0
            ),
            Self::ZeroStep { kernel, what } => {
                write!(f, "kernel `{kernel}`: {what} is zero")
            }
            Self::DuplicateName { kernel, kind, name } => {
                write!(f, "kernel `{kernel}`: {kind} `{name}` is declared twice")
            }
            Self::UndefinedFragment { kernel, frag } => write!(
                f,
                "kernel `{kernel}`: fragment f{} used before it is loaded",
                frag.0
            ),
            Self::BreakOutsideLoop { kernel } => {
                write!(f, "kernel `{kernel}`: `break` outside a loop")
            }
            Self::BreakInCountedLoop { kernel } => write!(
                f,
                "kernel `{kernel}`: `break` directly inside a counted `for`"
            ),
            Self::SerialLawStep { kernel, law } => write!(
                f,
                "kernel `{kernel}`: a `{law}` loop must step by one, in ascending order"
            ),
            Self::MissingExtentMapping {
                kernel,
                buffer,
                axis,
            } => {
                write!(
                    f,
                    "kernel `{kernel}`: extent {buffer}.{axis} has no extent-map entry"
                )
            }
            Self::BadAtomic { kernel, reason } => write!(f, "kernel `{kernel}`: atomic {reason}"),
            Self::BarrierNotUniform {
                kernel,
                operation,
                hazard,
            } => {
                write!(f, "kernel `{kernel}`: {operation} reached {hazard}")
            }
            Self::SubgroupNotUniform {
                kernel,
                operation,
                hazard,
            } => {
                write!(
                    f,
                    "kernel `{kernel}`: subgroup {operation} reached {hazard}"
                )
            }
            Self::LaunchZero { kernel, what } => {
                write!(f, "kernel `{kernel}`: launch {what} is zero")
            }
            Self::LaunchExceedsWorkgroup {
                kernel,
                requested,
                max,
            } => {
                write!(
                    f,
                    "kernel `{kernel}`: workgroup of {requested} invocations exceeds the target maximum {max}"
                )
            }
            Self::SubgroupLaunch {
                kernel,
                workgroup,
                subgroup,
            } => match workgroup {
                Some(width) => write!(
                    f,
                    "kernel `{kernel}`: subgroup operations need whole subgroups, but a workgroup of {width} lanes is not a multiple of the target's subgroup width {subgroup}"
                ),
                None => write!(
                    f,
                    "kernel `{kernel}`: subgroup operations need a literal one-dimensional workgroup that is a multiple of the target's subgroup width {subgroup}"
                ),
            },
            Self::LaunchExceedsGrid {
                kernel,
                axis,
                requested,
                max,
            } => {
                write!(
                    f,
                    "kernel `{kernel}`: grid axis {axis} of {requested} exceeds the target maximum {max}"
                )
            }
            Self::ArrayUnbounded { kernel, array } => {
                write!(
                    f,
                    "kernel `{kernel}`: array `{array}` has a non-literal length and no declared bound"
                )
            }
            Self::ArraysTooLarge {
                kernel,
                space,
                bytes,
                max,
            } => {
                write!(
                    f,
                    "kernel `{kernel}`: {space} arrays need {bytes} bytes, the target allows {max}"
                )
            }
            Self::FragmentUnavailable {
                kernel,
                target,
                elem,
                shape,
                tier,
            } => write!(
                f,
                "kernel `{kernel}`: target `{target}` has no {elem} fragment {}x{}x{} at the {} tier",
                shape.m,
                shape.n,
                shape.k,
                tier.label()
            ),
            Self::InvalidFoldOrder { kernel, reason } => write!(f, "kernel `{kernel}`: {reason}"),
            Self::InvalidMatmul2d { kernel, reason } => {
                write!(f, "kernel `{kernel}`: matmul2d: {reason}")
            }
            Self::StageSpan { kernel, reason } => {
                write!(f, "kernel `{kernel}`: stage span: {reason}")
            }
            Self::NondeterministicFold { kernel, op, ty } => write!(
                f,
                "kernel `{kernel}`: a hardware-ordered {op} fold of {ty} cannot be in a deterministic program (use a defined order)"
            ),
            Self::NondeterministicAtomic { kernel, place } => write!(
                f,
                "kernel `{kernel}`: atomic float accumulation into `{place}` cannot be in a deterministic program"
            ),
            Self::NondeterministicOperation { kernel, op, ty } => write!(
                f,
                "kernel `{kernel}`: a target-ordered {ty} {op} cannot be in a deterministic program"
            ),
            Self::TypeChecking {
                kernel,
                context,
                reason,
            } => write!(f, "kernel `{kernel}`: type-checking {context}: {reason}"),
            Self::LegalOnlyNode { kernel, node } => {
                write!(f, "kernel `{kernel}`: `{node}` is a legal-only node")
            }
            Self::IllegalStorePolicy { kernel, policy } => write!(
                f,
                "kernel `{kernel}`: {} store policy is not legal",
                policy.name()
            ),
            Self::LegalIntegerCarrier { kernel, operation } => write!(
                f,
                "kernel `{kernel}`: integer {operation} operands do not share a legal carrier"
            ),
            Self::StoreOwnership {
                kernel,
                place,
                reason,
            } => write!(f, "kernel `{kernel}`: store-ownership `{place}`: {reason}"),
            Self::ReadWindowUnproven { kernel, target } => {
                write!(f, "kernel `{kernel}`: read-window-unproven for `{target}`")
            }
            Self::FloatAtomicTier { kernel, place } => write!(
                f,
                "kernel `{kernel}`: atomic float accumulation into `{place}` needs relaxed tier"
            ),
            Self::ParameterOrder { kernel, index } => write!(
                f,
                "kernel `{kernel}`: parameter-order differs from the pinned signature at slot {index}"
            ),
            Self::RoutineUnavailable {
                stage,
                op,
                elem,
                target,
            } => match elem {
                Some(elem) => write!(
                    f,
                    "stage `{stage}`: target `{target}` has no {} routine at {elem}",
                    op.name()
                ),
                None => write!(
                    f,
                    "stage `{stage}`: target `{target}` has no {} routine at a scalar element type",
                    op.name()
                ),
            },
            Self::RoutineNotDeterministic { stage } => write!(
                f,
                "stage `{stage}`: a provider routine cannot promise bit-reproducible results (use bounded determinism)"
            ),
            Self::RoutineLaunch { stage } => write!(
                f,
                "stage `{stage}`: a routine is one host invocation, so its launch must fold to a 1x1 grid with span first"
            ),
            Self::Unsupported { target, missing } => write!(
                f,
                "target `{target}` cannot lower: {}",
                missing
                    .iter()
                    .map(Requirement::render)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

impl std::error::Error for ValidationError {}

/// Validate `program` for `target`.
///
/// # Errors
///
/// Every refusal found, in program order.
pub fn validate(
    program: &Program,
    target: &Target,
) -> Result<ValidationReport, Vec<ValidationError>> {
    validate_mode(program, target, super::typing::TypingMode::Raw)
}

pub(crate) fn validate_mode(
    program: &Program,
    target: &Target,
    mode: super::typing::TypingMode,
) -> Result<ValidationReport, Vec<ValidationError>> {
    let mut errors = Vec::new();
    let mut deferred = Vec::new();
    let mut asserted = Vec::new();

    if program.target != target.id {
        errors.push(ValidationError::TargetMismatch {
            program: program.target.clone(),
            target: target.id.clone(),
        });
    }

    let all_buffers: HashSet<&str> = program
        .stages
        .iter()
        .flat_map(|stage| stage.params().iter())
        .filter_map(|param| match param {
            Param::Buffer { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();

    let mut scratch_names = HashSet::new();
    for scratch in &program.scratch {
        if !scratch_names.insert(scratch.name.as_str()) {
            errors.push(ValidationError::DuplicateName {
                kernel: "program".to_owned(),
                kind: "scratch",
                name: scratch.name.clone(),
            });
        }
        check_size(
            &scratch.len,
            &format!("scratch `{}` length", scratch.name),
            &all_buffers,
            "program",
            &mut errors,
        );
    }
    if let Some(selection) = &program.selection {
        check_predicate(selection, &all_buffers, &mut errors);
    }

    for (index, stage) in program.stages.iter().enumerate() {
        let Some(kernel) = stage.kernel() else {
            routine_checks(program, stage, target, &all_buffers, &mut errors);
            continue;
        };
        let buffers: HashSet<&str> = kernel
            .params
            .iter()
            .filter_map(|param| match param {
                Param::Buffer { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        launch_checks(target, stage, &buffers, &mut errors, &mut deferred);
        array_checks(kernel, target, &buffers, &mut errors);
        duplicate_array_checks(kernel, &mut errors);
        let mut walk = KernelWalk::new(program, target, kernel, &buffers, &mut errors);
        walk.params();
        for assumption in &kernel.assumptions {
            walk.expr(assumption);
        }
        walk.block(&kernel.body);
        initialization_checks(kernel, &mut errors);
        uniformity_checks(program, index, target, &mut errors);
        match mode {
            super::typing::TypingMode::Raw => super::typing::check(program, kernel, &mut errors),
            super::typing::TypingMode::Legal => {
                super::typing::check_mode(program, kernel, mode, &mut errors);
            }
        }
        let stripes = super::ownership::check(stage, &mut errors);
        span_checks(
            program,
            stage,
            &stripes,
            &all_buffers,
            &mut errors,
            &mut asserted,
        );
        if kernel.params != kernel.signature {
            let index = kernel
                .params
                .iter()
                .zip(&kernel.signature)
                .position(|(actual, expected)| actual != expected)
                .unwrap_or(kernel.params.len().min(kernel.signature.len()));
            errors.push(ValidationError::ParameterOrder {
                kernel: kernel.name.clone(),
                index,
            });
        }
    }

    let capability = capability::report(program, target);
    // Matrix fragments are reported (with their shape and tier) by the fragment check.
    let missing: Vec<Requirement> = capability
        .missing
        .iter()
        .filter(|need| need.feature != Feature::TileMma)
        .cloned()
        .collect();
    if !missing.is_empty() {
        // impossible, target: the target declares it lacks these operations
        errors.push(ValidationError::Unsupported {
            target: target.id.clone(),
            missing,
        });
    }

    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(ValidationReport {
        target: target.id.clone(),
        passed: vec![
            Check::TargetIdentity,
            Check::Sizes,
            Check::References,
            Check::Scoping,
            Check::BarrierUniformity,
            Check::SubgroupUniformity,
            Check::LaunchFits,
            Check::ArraysFit,
            Check::Fragments,
            Check::FoldOrder,
            Check::Determinism,
            Check::Capability,
            Check::TypeChecking,
            Check::StoreOwnership,
            Check::ParameterOrder,
            Check::StageSpan,
        ],
        not_run: vec![],
        deferred_to_launch: deferred,
        asserted,
        capability,
    })
}

/// Type-check `program` in legal mode: [`crate::ir::Expr::Word`] and
/// [`crate::ir::Expr::Overflows`] type as their carrier and as bool, with
/// both operands exactly the carrier. Only the typing rules run: a legal
/// program has already passed [`validate`] as raw KIR before legalization
/// produced these nodes.
///
/// # Errors
///
/// Every typing refusal found, in program order.
pub fn check_legal(program: &Program) -> Result<(), Vec<ValidationError>> {
    let mut errors = Vec::new();
    for stage in &program.stages {
        let Some(kernel) = stage.kernel() else {
            continue;
        };
        super::typing::check_mode(
            program,
            kernel,
            super::typing::TypingMode::Legal,
            &mut errors,
        );
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// A split stage names a `Range` parameter of its kernel and reads it, has
/// a linear launch, and owns exactly what it writes: every buffer parameter
/// it may write and every buffer or scratch it stores to is an owned write,
/// and every owned write is stored to. In a lane kernel the store-ownership
/// check proves each lane's stripe over the window (`first` plus the grid
/// position), and each owned write's bytes per lane are that stripe's; a
/// cooperative kernel's per-unit ownership is the builder's statement,
/// reported as asserted.
fn span_checks(
    program: &Program,
    stage: &crate::program::Stage,
    stripes: &super::ownership::Stripes,
    buffers: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
    asserted: &mut Vec<String>,
) {
    use crate::ir::{Expr, MemorySpace, Place, Stmt};
    use crate::program::{KernelDomain, StageSpan, WriteTarget};
    let Some(kernel) = stage.kernel() else {
        return; // routine stages are checked by routine_checks, not here
    };
    span_size_checks(&stage.span, buffers, &kernel.name, errors);
    let mut fail = |reason: String| {
        errors.push(ValidationError::StageSpan {
            kernel: kernel.name.clone(),
            reason,
        });
    };
    let (range, owned, units) = match &stage.span {
        StageSpan::SplitLanes { range, owned, .. } => (range, owned, "lane"),
        StageSpan::SplitWorkgroups {
            range,
            owned,
            workgroups_per_unit,
            reads,
        }
        | StageSpan::SplitWorkgroupsTiled {
            range,
            owned,
            workgroups_per_unit,
            reads,
            ..
        } => {
            if let StageSpan::SplitWorkgroupsTiled { tile, .. } = &stage.span {
                if tile.rows == 0 || tile.columns == 0 {
                    fail("zero tiled rows or columns".to_owned());
                }
                if owned.iter().any(|write| !write.order.is_ascending()) {
                    fail("tiled writes must be ascending".to_owned());
                }
            }
            if *workgroups_per_unit == 0 {
                fail("zero workgroups per unit".to_owned());
            }
            let mut seen = HashSet::new();
            for read in reads {
                if !seen.insert(&read.target) {
                    fail(format!("stated read windows state {read:?} twice"));
                }
            }
            if !reads.is_empty() {
                asserted.push(format!(
                    "kernel `{}`: each workgroup unit reads its stated windows (cooperative \
                     split)",
                    kernel.name
                ));
            }
            (range, owned, "workgroup unit")
        }
        StageSpan::Replicate | StageSpan::First { .. } => return,
    };
    if !kernel.params.iter().any(|p| match p {
        Param::Range { name } => name == range,
        Param::Constants { slots, .. } => {
            slots.contains(&crate::param::ConstantSlot::Window(range.to_owned()))
        }
        _ => false,
    }) {
        fail(format!(
            "the split names range `{range}`, which is not a parameter"
        ));
    }
    let mut reads_window = false;
    crate::walk::for_each_expr_in_block(&kernel.body, &mut |expr| {
        reads_window |= matches!(expr, Expr::RangeOf(name) if name == range);
    });
    if !reads_window {
        fail(format!(
            "the kernel never reads its window `{range}`, so every partition would run the whole range"
        ));
    }
    let one = Size::lit(1);
    if stage.launch.workgroup[1..] != [one.clone(), one.clone()]
        || stage.launch.grid[1..] != [one.clone(), one]
    {
        fail("a split needs a linear launch (y and z are 1)".to_owned());
    }
    if owned.is_empty() {
        fail("a split owns no writes".to_owned());
    }
    // Every device buffer or scratch the kernel stores to.
    let mut stored: Vec<WriteTarget> = Vec::new();
    let mut stored_set = HashSet::new();
    crate::walk::for_each_stmt(&kernel.body, &mut |stmt| {
        let place = match stmt {
            Stmt::Store { target, .. } => Some(target),
            Stmt::FragStore { to, .. } => Some(to),
            Stmt::Matmul2d { c, .. } => Some(c),
            Stmt::Atomic { target, .. } => Some(target),
            Stmt::Scan(scan) => Some(&scan.output),
            _ => None,
        };
        let target = match place {
            Some(Place::Buffer { param, .. }) => WriteTarget::Buffer(param.clone()),
            Some(Place::Scratch { name, .. }) => WriteTarget::Scratch(name.clone()),
            _ => return,
        };
        if stored_set.insert(target.clone()) {
            stored.push(target);
        }
    });
    // Keep the first declaration, just as the original linear searches did.
    // A buffer can be known without having a value element type.
    let mut buffer_names = HashSet::new();
    let mut buffer_bytes = HashMap::new();
    for param in &kernel.params {
        if let Param::Buffer { name, elem, .. } = param {
            buffer_names.insert(name.as_str());
            if let crate::types::ElemType::Value(ty) = elem {
                buffer_bytes
                    .entry(name.as_str())
                    .or_insert(u64::from(ty.size_bytes()));
            }
        }
    }
    let mut scratch_bytes = HashMap::new();
    for scratch in &program.scratch {
        scratch_bytes
            .entry(scratch.name.as_str())
            .or_insert(u64::from(scratch.elem.size_bytes()));
    }
    let elem_bytes = |target: &WriteTarget| -> Option<u64> {
        match target {
            WriteTarget::Buffer(name) => buffer_bytes.get(name.as_str()).copied(),
            WriteTarget::Scratch(name) => scratch_bytes.get(name.as_str()).copied(),
        }
    };
    let owned_set: HashSet<_> = owned.iter().map(|write| &write.target).collect();
    for write in owned {
        let known = match &write.target {
            WriteTarget::Buffer(name) => buffer_names.contains(name.as_str()),
            WriteTarget::Scratch(name) => scratch_bytes.contains_key(name.as_str()),
        };
        if !known {
            fail(format!(
                "owned write {:?} is not a buffer or scratch of the program",
                write.target
            ));
        } else if !stored_set.contains(&write.target) {
            fail(format!("owned write {:?} is never stored to", write.target));
        }
    }
    let owns = |target: &WriteTarget| owned_set.contains(target);
    for param in &kernel.params {
        if let Param::Buffer {
            name,
            access: crate::param::Access::Write | crate::param::Access::ReadWrite,
            ..
        } = param
            && !owns(&WriteTarget::Buffer(name.clone()))
        {
            fail(format!(
                "buffer `{name}` may be written but is not an owned write, so a split would leave it stale"
            ));
        }
    }
    for target in &stored {
        if !owns(target) {
            fail(format!("{target:?} is stored to but is not an owned write"));
        }
    }
    if kernel.domain == KernelDomain::Lane {
        for write in owned {
            if write.order == crate::program::UnitOrder::Mirrored {
                fail(format!(
                    "owned write {:?} is mirrored, which a lane stripe cannot state",
                    write.target
                ));
                continue;
            }
            let (space, name) = match &write.target {
                WriteTarget::Buffer(name) => (MemorySpace::Global, name),
                WriteTarget::Scratch(name) => (MemorySpace::Scratch, name),
            };
            // A refused store was already reported by the ownership check.
            let Some(stride) = stripes.get(&(space, name.clone())) else {
                continue;
            };
            let expected = elem_bytes(&write.target).and_then(|bytes| stride.checked_mul(bytes));
            let stated = write.bytes_per_unit.literal().ok().flatten();
            if expected.is_none() || stated != expected {
                fail(format!(
                    "owned write {:?} states {} bytes per lane, but each lane stores a stripe of {stride} elements ({})",
                    write.target,
                    write.bytes_per_unit,
                    expected
                        .map_or_else(|| "of no fixed size".to_owned(), |b| format!("{b} bytes")),
                ));
            }
        }
    }
    if matches!(&stage.span, StageSpan::SplitLanes { .. }) && kernel.domain != KernelDomain::Lane {
        for write in owned {
            if write.order == crate::program::UnitOrder::Mirrored {
                fail(format!(
                    "owned write {:?} is mirrored, which a lane stripe cannot state",
                    write.target
                ));
            }
        }
    }
    if kernel.domain != KernelDomain::Lane {
        asserted.push(format!(
            "kernel `{}`: each {units} owns its stated writes (cooperative split)",
            kernel.name
        ));
    }
    if let StageSpan::SplitLanes { reads, .. } = &stage.span {
        let derived = crate::read_window::lane_read_windows(stage);
        let mut derived_by_target = HashMap::new();
        for window in &derived {
            derived_by_target.entry(&window.target).or_insert(window);
        }
        let mut seen = HashSet::new();
        for stated in reads {
            let duplicate = !seen.insert(&stated.target);
            let proven = !duplicate
                && (stated.relative.is_some() || stated.absolute.is_some())
                && derived_by_target
                    .get(&stated.target)
                    .is_some_and(|window| stated_components_proven(stated, window));
            if !proven {
                errors.push(ValidationError::ReadWindowUnproven {
                    kernel: kernel.name.clone(),
                    target: format!("{:?}", stated.target),
                });
            }
        }
    }
}

fn stated_components_proven(
    stated: &crate::program::ReadWindow,
    derived: &crate::program::ReadWindow,
) -> bool {
    let literal = |size: &Size| size.literal().ok().flatten();
    if let Some(s) = &stated.relative {
        let Some(d) = &derived.relative else {
            return false;
        };
        if s.align_rows == 0
            || d.align_rows == 0
            || s.align_rows % d.align_rows != 0
            || literal(&s.bytes_per_unit) != literal(&d.bytes_per_unit)
            || literal(&s.before_bytes)
                .zip(literal(&d.before_bytes))
                .is_none_or(|(s, d)| s < d)
            || literal(&s.after_bytes)
                .zip(literal(&d.after_bytes))
                .is_none_or(|(s, d)| s < d)
        {
            return false;
        }
    }
    if let Some((s_offset, s_len)) = &stated.absolute {
        let Some((d_offset, d_len)) = &derived.absolute else {
            return false;
        };
        let (Some(d_start), Some(d_len), Some(s_start), Some(s_len)) = (
            literal(d_offset),
            literal(d_len),
            literal(s_offset),
            literal(s_len),
        ) else {
            return false;
        };
        if s_start > d_start
            || s_start
                .checked_add(s_len)
                .is_none_or(|s_end| d_start.checked_add(d_len).is_none_or(|d_end| s_end < d_end))
        {
            return false;
        }
    }
    true
}

/// Every `Size` a stage's span states is well formed and names only known
/// buffers: a division by zero or an unknown extent in an owned write would
/// otherwise reach the dispatcher.
fn span_size_checks(
    span: &crate::program::StageSpan,
    buffers: &HashSet<&str>,
    kernel: &str,
    errors: &mut Vec<ValidationError>,
) {
    use crate::program::StageSpan;
    let (lanes, owned, reads) = match span {
        StageSpan::SplitLanes {
            lanes,
            owned,
            reads,
            ..
        } => (Some(lanes), owned, Some(reads)),
        StageSpan::SplitWorkgroups { owned, reads, .. }
        | StageSpan::SplitWorkgroupsTiled { owned, reads, .. } => (None, owned, Some(reads)),
        StageSpan::Replicate | StageSpan::First { .. } => return,
    };
    if let StageSpan::SplitWorkgroupsTiled { tile, .. } = span {
        check_size(
            &tile.stride_bytes,
            "stage span tile stride",
            buffers,
            kernel,
            errors,
        );
    }
    if let Some(lanes) = lanes {
        check_size(lanes, "stage span lanes", buffers, kernel, errors);
    }
    for write in owned {
        check_size(
            &write.bytes_per_unit,
            "stage span owned write bytes per unit",
            buffers,
            kernel,
            errors,
        );
        check_size(
            &write.total_bytes,
            "stage span owned write total bytes",
            buffers,
            kernel,
            errors,
        );
    }
    if let Some(reads) = reads {
        for read in reads {
            if let Some(relative) = &read.relative {
                check_size(
                    &relative.bytes_per_unit,
                    "stage span relative read bytes per unit",
                    buffers,
                    kernel,
                    errors,
                );
                check_size(
                    &relative.before_bytes,
                    "stage span relative read before bytes",
                    buffers,
                    kernel,
                    errors,
                );
                check_size(
                    &relative.after_bytes,
                    "stage span relative read after bytes",
                    buffers,
                    kernel,
                    errors,
                );
            }
            if let Some((offset, length)) = &read.absolute {
                check_size(
                    offset,
                    "stage span absolute read offset",
                    buffers,
                    kernel,
                    errors,
                );
                check_size(
                    length,
                    "stage span absolute read length",
                    buffers,
                    kernel,
                    errors,
                );
            }
        }
    }
}

/// The checks a routine stage runs instead of the kernel body checks: the
/// buffers its operation names are declared parameters, the target's
/// routine table serves the operation at the `out` element, the program's
/// determinism allows it, the launch folds to a 1x1 grid with span
/// [`StageSpan::First`], and the operand sizes are well-formed. Uniformity,
/// body typing, ownership, initialization and parameter order do not apply: a
/// routine has no body to check. Its parameter ABI is still validated.
fn routine_checks(
    program: &Program,
    stage: &Stage,
    target: &Target,
    all_buffers: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    let StageWork::Routine(call) = &stage.work else {
        return;
    };
    let stage_name = stage.name().to_owned();
    super::typing::check_routine_params(program, call, errors);
    for param in &call.params {
        if let Param::Extent { buffer, axis } = param {
            if !call
                .params
                .iter()
                .any(|p| matches!(p, Param::Buffer { name, .. } if name == buffer))
            {
                errors.push(ValidationError::UnknownName {
                    kernel: stage_name.clone(),
                    kind: "buffer for extent",
                    name: buffer.clone(),
                });
            }
            if program.extent_map.binding(buffer, *axis).is_none() {
                errors.push(ValidationError::MissingExtentMapping {
                    kernel: stage_name.clone(),
                    buffer: buffer.clone(),
                    axis: *axis,
                });
            }
        }
    }
    let RoutineOp::Gemm {
        left,
        right,
        out,
        m,
        k,
        n,
    } = &call.op;
    for operand in [left, right, out] {
        if !stage
            .params()
            .iter()
            .any(|param| matches!(param, Param::Buffer { name, .. } if name == operand))
        {
            errors.push(ValidationError::UnknownName {
                kernel: stage_name.clone(),
                kind: "routine buffer",
                name: operand.clone(),
            });
        }
    }
    if let Some(elem) = call.elem() {
        for (name, read) in [(left, true), (right, true), (out, false)] {
            if let Some(Param::Buffer {
                elem: actual,
                access,
                ..
            }) = call
                .params
                .iter()
                .find(|p| matches!(p, Param::Buffer { name: n, .. } if n == name))
            {
                let access_ok = if read {
                    *access != crate::param::Access::Write
                } else {
                    *access != crate::param::Access::Read
                };
                if *actual != crate::types::ElemType::Value(crate::types::Type::Scalar(elem))
                    || !access_ok
                {
                    errors.push(ValidationError::TypeChecking {
                        kernel: stage_name.clone(),
                        context: "routine buffer".into(),
                        reason: format!("buffer `{name}` has incompatible element type or access"),
                    });
                }
            }
        }
    }
    let elem = call.elem();
    if elem
        .and_then(|elem| target.routine(call.op.kind(), elem))
        .is_none()
    {
        errors.push(ValidationError::RoutineUnavailable {
            stage: stage_name.clone(),
            op: call.op.kind(),
            elem,
            target: target.id.clone(),
        });
    }
    if program.determinism == Determinism::Deterministic {
        errors.push(ValidationError::RoutineNotDeterministic {
            stage: stage_name.clone(),
        });
    }
    let literal_one = |sizes: &[Size; 3]| {
        sizes
            .iter()
            .all(|size| size.eval(&NamedExtents::new()) == Ok(1))
    };
    let span_first = matches!(stage.span, StageSpan::First { .. });
    if !(literal_one(&stage.launch.workgroup) && literal_one(&stage.launch.grid) && span_first) {
        errors.push(ValidationError::RoutineLaunch {
            stage: stage_name.clone(),
        });
    }
    for (what, size) in [("m", m), ("k", k), ("n", n)] {
        check_size(
            size,
            &format!("stage `{}` gemm {what}", stage.name()),
            all_buffers,
            stage.name(),
            errors,
        );
    }
}

fn check_size(
    size: &Size,
    context: &str,
    buffers: &HashSet<&str>,
    kernel: &str,
    errors: &mut Vec<ValidationError>,
) {
    if let Err(error) = size.check_well_formed() {
        errors.push(ValidationError::Size {
            context: context.to_owned(),
            error,
        });
    }
    for (buffer, _) in size.extents() {
        if !buffers.contains(buffer) {
            errors.push(ValidationError::UnknownName {
                kernel: kernel.to_owned(),
                kind: "buffer in size",
                name: buffer.to_owned(),
            });
        }
    }
}

fn check_predicate(
    predicate: &crate::program::ClassPredicate,
    buffers: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    use crate::program::ClassPredicate as P;
    match predicate {
        P::Always => {}
        P::Compare { lhs, rhs, .. } => {
            check_size(lhs, "class predicate", buffers, "program", errors);
            check_size(rhs, "class predicate", buffers, "program", errors);
        }
        P::All(parts) | P::Any(parts) => parts
            .iter()
            .for_each(|part| check_predicate(part, buffers, errors)),
        P::Not(inner) => check_predicate(inner, buffers, errors),
    }
}

fn launch_checks(
    target: &Target,
    stage: &crate::program::Stage,
    buffers: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
    deferred: &mut Vec<String>,
) {
    let Some(kernel_struct) = stage.kernel() else {
        return; // routine stages are checked by routine_checks, not here
    };
    let kernel = kernel_struct.name.as_str();
    let axes = ["x", "y", "z"];
    for (axis, size) in stage.launch.workgroup.iter().enumerate() {
        check_size(
            size,
            &format!("kernel `{kernel}` workgroup {}", axes[axis]),
            buffers,
            kernel,
            errors,
        );
    }
    for (axis, size) in stage.launch.grid.iter().enumerate() {
        check_size(
            size,
            &format!("kernel `{kernel}` grid {}", axes[axis]),
            buffers,
            kernel,
            errors,
        );
    }
    let literal = |size: &Size| size.literal().ok().flatten();
    let workgroup: Vec<Option<u64>> = stage.launch.workgroup.iter().map(literal).collect();
    if workgroup.contains(&Some(0)) {
        errors.push(ValidationError::LaunchZero {
            kernel: kernel.to_owned(),
            what: "workgroup",
        });
    } else if let [Some(x), Some(y), Some(z)] = workgroup[..] {
        let product = u128::from(x)
            .checked_mul(u128::from(y))
            .and_then(|p| p.checked_mul(u128::from(z)));
        let requested = product.unwrap_or(u128::MAX);
        if requested > u128::from(target.max_workgroup) {
            errors.push(ValidationError::LaunchExceedsWorkgroup {
                kernel: kernel.to_owned(),
                requested,
                max: target.max_workgroup,
            });
        }
    } else {
        deferred.push(format!(
            "kernel `{kernel}` workgroup {} against max {}",
            render_shape(&stage.launch.workgroup),
            target.max_workgroup
        ));
    }
    let mut grid_deferred = false;
    for (axis, size) in stage.launch.grid.iter().enumerate() {
        match literal(size) {
            Some(requested) if requested > target.max_grid[axis] => {
                errors.push(ValidationError::LaunchExceedsGrid {
                    kernel: kernel.to_owned(),
                    axis,
                    requested,
                    max: target.max_grid[axis],
                });
            }
            Some(_) => {}
            None => grid_deferred = true,
        }
    }
    if grid_deferred {
        deferred.push(format!(
            "kernel `{kernel}` grid {} against max {:?}",
            render_shape(&stage.launch.grid),
            target.max_grid
        ));
    }
    // A subgroup fold, broadcast or shuffle reads every lane of its
    // subgroup, so the workgroup must hold whole subgroups.
    let mut cross_lane = false;
    crate::walk::for_each_stmt(&kernel_struct.body, &mut |stmt| {
        cross_lane |=
            matches!(stmt, Stmt::Fold(fold) if fold.scope == crate::fold::FoldScope::Subgroup);
    });
    crate::walk::for_each_expr_in_block(&kernel_struct.body, &mut |expr| {
        cross_lane |= matches!(
            expr,
            Expr::SubgroupBroadcast { .. } | Expr::SubgroupShuffle { .. }
        );
    });
    if cross_lane {
        let width = match workgroup[..] {
            [Some(x), Some(1), Some(1)] => Some(x),
            _ => None,
        };
        let whole = width.is_some_and(|x| {
            target.subgroup_width != 0 && x % u64::from(target.subgroup_width) == 0
        });
        if !whole {
            errors.push(ValidationError::SubgroupLaunch {
                kernel: kernel.to_owned(),
                workgroup: width,
                subgroup: target.subgroup_width,
            });
        }
    }
}

fn render_shape(shape: &[Size; 3]) -> String {
    format!("[{}, {}, {}]", shape[0], shape[1], shape[2])
}

fn array_checks(
    kernel: &Kernel,
    target: &Target,
    buffers: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    let name = kernel.name.as_str();
    let mut shared_total: u64 = 0;
    for array in &kernel.shared {
        check_size(
            &array.len,
            &format!("kernel `{name}` shared array `{}` length", array.name),
            buffers,
            name,
            errors,
        );
        match array_elements(&array.len, array.max_len) {
            Some(elements) => {
                shared_total = shared_total
                    .saturating_add(elements.saturating_mul(u64::from(array.elem.size_bytes())));
            }
            None => errors.push(ValidationError::ArrayUnbounded {
                kernel: name.to_owned(),
                array: array.name.clone(),
            }),
        }
    }
    if shared_total > target.shared_bytes {
        errors.push(ValidationError::ArraysTooLarge {
            kernel: name.to_owned(),
            space: "shared",
            bytes: shared_total,
            max: target.shared_bytes,
        });
    }
    let mut private_total: u64 = 0;
    for array in &kernel.private {
        check_size(
            &array.len,
            &format!("kernel `{name}` private array `{}` length", array.name),
            buffers,
            name,
            errors,
        );
        match array_elements(&array.len, array.max_len) {
            Some(elements) => {
                private_total = private_total
                    .saturating_add(elements.saturating_mul(u64::from(array.elem.size_bytes())));
            }
            None => errors.push(ValidationError::ArrayUnbounded {
                kernel: name.to_owned(),
                array: array.name.clone(),
            }),
        }
    }
    if let Some(max) = target.max_private_bytes
        && private_total > max
    {
        errors.push(ValidationError::ArraysTooLarge {
            kernel: name.to_owned(),
            space: "private",
            bytes: private_total,
            max,
        });
    }
}

/// Shared and private arrays are found by name: a second array of the same
/// name would be silently shadowed by the first (types) or the last (oracle).
fn duplicate_array_checks(kernel: &Kernel, errors: &mut Vec<ValidationError>) {
    let mut report = |kind: &'static str, names: Vec<&str>| {
        let mut seen = HashSet::new();
        for name in names {
            if !seen.insert(name) {
                errors.push(ValidationError::DuplicateName {
                    kernel: kernel.name.clone(),
                    kind,
                    name: name.to_owned(),
                });
            }
        }
    };
    report(
        "shared array",
        kernel.shared.iter().map(|a| a.name.as_str()).collect(),
    );
    report(
        "private array",
        kernel.private.iter().map(|a| a.name.as_str()).collect(),
    );
}

/// What a path through a kernel has assigned: `None` once the path has ended
/// (a `Return`, `Fault` or `Break`), which every variable counts as assigned
/// on.
type Assigned = Option<HashSet<VarId>>;

fn assigned_meet(a: Assigned, b: Assigned) -> Assigned {
    match (a, b) {
        (None, other) | (other, None) => other,
        (Some(a), Some(b)) => Some(a.intersection(&b).copied().collect()),
    }
}

/// A `Var` is uninitialized until assigned: reading one on a path that has not
/// assigned it is refused. A counted loop may run zero times, so what its body
/// assigns is not assigned after it; an uncounted loop is left only by `Break`,
/// so what every break path has assigned is assigned after it.
fn initialization_checks(kernel: &Kernel, errors: &mut Vec<ValidationError>) {
    struct Walk<'a> {
        kernel: &'a str,
        errors: &'a mut Vec<ValidationError>,
        declared: HashSet<VarId>,
        reported: HashSet<VarId>,
        /// The states at each `Break` of the enclosing uncounted loops.
        breaks: Vec<Vec<Assigned>>,
    }
    impl Walk<'_> {
        fn read(&mut self, expr: &Expr, state: &Assigned) {
            let Some(assigned) = state else { return };
            let mut unassigned = Vec::new();
            for_each_expr(expr, &mut |e| {
                if let Expr::Var(var) = e
                    && self.declared.contains(var)
                    && !assigned.contains(var)
                {
                    unassigned.push(*var);
                }
            });
            for var in unassigned {
                if self.reported.insert(var) {
                    self.errors.push(ValidationError::UninitializedVariable {
                        kernel: self.kernel.to_owned(),
                        var,
                    });
                }
            }
        }

        fn block(&mut self, block: &Block, mut state: Assigned) -> Assigned {
            for stmt in block {
                for expr in exprs_of_stmt(stmt) {
                    self.read(expr, &state);
                }
                match stmt {
                    Stmt::Var { var, .. } => {
                        self.declared.insert(*var);
                        if let Some(assigned) = &mut state {
                            assigned.remove(var);
                        }
                    }
                    Stmt::Assign { var, .. } => {
                        if let Some(assigned) = &mut state {
                            assigned.insert(*var);
                        }
                    }
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        let then_state = self.block(then_block, state.clone());
                        let else_state = self.block(else_block, state);
                        state = assigned_meet(then_state, else_state);
                    }
                    Stmt::For { body, .. } => {
                        self.block(body, state.clone());
                    }
                    Stmt::Loop { body } => {
                        self.breaks.push(Vec::new());
                        self.block(body, state.clone());
                        let exits = self.breaks.pop().unwrap_or_default();
                        state = exits.into_iter().fold(None, assigned_meet);
                    }
                    Stmt::Break => {
                        if let Some(exits) = self.breaks.last_mut() {
                            exits.push(state.take());
                        }
                        state = None;
                    }
                    Stmt::Return | Stmt::Fault(_) => state = None,
                    _ => {}
                }
            }
            state
        }
    }
    let mut walk = Walk {
        kernel: &kernel.name,
        errors,
        declared: HashSet::new(),
        reported: HashSet::new(),
        breaks: Vec::new(),
    };
    walk.block(&kernel.body, Some(HashSet::new()));
}

/// The element count the target check uses: the literal length, or the
/// declared bound; `None` when neither exists.
fn array_elements(len: &Size, max_len: Option<u64>) -> Option<u64> {
    match len.literal() {
        Ok(Some(literal)) => Some(literal),
        _ => max_len,
    }
}

#[derive(Default)]
struct Frame {
    vars: HashMap<VarId, bool>,
    frags: HashSet<FragId>,
}

/// Scoping, reference, atomic, break, fragment and fold-order checks over one
/// kernel body.
struct KernelWalk<'a> {
    program: &'a Program,
    target: &'a Target,
    kernel: &'a Kernel,
    buffers: &'a HashSet<&'a str>,
    errors: &'a mut Vec<ValidationError>,
    frames: Vec<Frame>,
    /// `true` for a `Loop`, `false` for a counted `For`.
    loops: Vec<bool>,
}

impl<'a> KernelWalk<'a> {
    fn new(
        program: &'a Program,
        target: &'a Target,
        kernel: &'a Kernel,
        buffers: &'a HashSet<&'a str>,
        errors: &'a mut Vec<ValidationError>,
    ) -> Self {
        Self {
            program,
            target,
            kernel,
            buffers,
            errors,
            frames: vec![Frame::default()],
            loops: Vec::new(),
        }
    }

    fn name(&self) -> String {
        self.kernel.name.clone()
    }

    fn params(&mut self) {
        for param in &self.kernel.params {
            if let Param::Extent { buffer, axis } = param {
                if !self.buffers.contains(buffer.as_str()) {
                    self.errors.push(ValidationError::UnknownName {
                        kernel: self.name(),
                        kind: "buffer for extent",
                        name: buffer.clone(),
                    });
                }
                if self.program.extent_map.binding(buffer, *axis).is_none() {
                    self.errors.push(ValidationError::MissingExtentMapping {
                        kernel: self.name(),
                        buffer: buffer.clone(),
                        axis: *axis,
                    });
                }
            }
        }
    }

    fn lookup(&self, var: VarId) -> Option<bool> {
        self.frames
            .iter()
            .rev()
            .find_map(|frame| frame.vars.get(&var).copied())
    }

    fn define(&mut self, var: VarId, mutable: bool) {
        if self.lookup(var).is_some() {
            self.errors.push(ValidationError::RedefinedVariable {
                kernel: self.name(),
                var,
            });
        }
        if let Some(frame) = self.frames.last_mut() {
            frame.vars.insert(var, mutable);
        }
    }

    fn frag_defined(&self, frag: FragId) -> bool {
        self.frames.iter().any(|frame| frame.frags.contains(&frag))
    }

    /// A fragment is defined by its first `FragFill` or `FragLoad`.
    fn define_frag(&mut self, frag: FragId) {
        if !self.frag_defined(frag)
            && let Some(frame) = self.frames.last_mut()
        {
            frame.frags.insert(frag);
        }
    }

    fn use_frag(&mut self, frag: FragId) {
        if !self.frag_defined(frag) {
            self.errors.push(ValidationError::UndefinedFragment {
                kernel: self.name(),
                frag,
            });
        }
    }

    fn size(&mut self, size: &Size, what: &str) {
        let context = format!("kernel `{}` {what}", self.kernel.name);
        check_size(size, &context, self.buffers, &self.kernel.name, self.errors);
    }

    /// One of a scan's step sizes: inside the index-domain limits and not a
    /// literal zero.
    fn scan_step(&mut self, size: &Size, what: &'static str) {
        self.size(size, what);
        if size.literal() == Ok(Some(0)) {
            self.errors.push(ValidationError::ZeroStep {
                kernel: self.name(),
                what,
            });
        }
    }

    fn unknown(&mut self, kind: &'static str, name: &str) {
        self.errors.push(ValidationError::UnknownName {
            kernel: self.name(),
            kind,
            name: name.to_owned(),
        });
    }

    /// The name check of a place (its index expression is a separate walk).
    fn place_name(&mut self, place: &Place) {
        match place {
            Place::Buffer { param, .. } if !self.buffers.contains(param.as_str()) => {
                self.unknown("buffer", param);
            }
            Place::Shared { array, .. } if !self.kernel.shared.iter().any(|a| &a.name == array) => {
                self.unknown("shared array", array);
            }
            Place::Private { array, .. }
                if !self.kernel.private.iter().any(|a| &a.name == array) =>
            {
                self.unknown("private array", array);
            }
            Place::Scratch { name, .. }
                if !self.program.scratch.iter().any(|s| &s.name == name) =>
            {
                self.unknown("scratch", name);
            }
            _ => {}
        }
    }

    /// A statement-level place: its name and its index expression.
    fn place(&mut self, place: &Place) {
        self.place_name(place);
        self.expr(place.index());
    }

    fn expr(&mut self, expr: &Expr) {
        let mut found: Vec<&Expr> = Vec::new();
        for_each_expr(expr, &mut |e| found.push(e));
        for e in found {
            match e {
                Expr::Var(var) => {
                    if self.lookup(*var).is_none() {
                        self.errors.push(ValidationError::UndefinedVariable { kernel: self.name(), var: *var });
                    }
                }
                Expr::ScalarOf(name) => {
                    if !self.kernel.params.iter().any(|p| matches!(p, Param::Scalar { name: n, .. } if n == name)) {
                        self.unknown("scalar parameter", name);
                    }
                }
                Expr::FieldOf { param, field } => {
                    let record = self.kernel.params.iter().find_map(|p| match p {
                        Param::Scalar { name: n, ty: crate::types::Type::Record(record) } if n == param => Some(record),
                        _ => None,
                    });
                    match record {
                        None => self.unknown("record parameter", param),
                        Some(record) => {
                            if !record.fields.iter().any(|f| &f.name == field) {
                                self.unknown("record field", &format!("{param}.{field}"));
                            }
                        }
                    }
                }
                Expr::RangeOf(name) => {
                    if !self.kernel.params.iter().any(|p| match p {
                        Param::Range { name: n } => n == name,
                        Param::Constants { slots, .. } => slots.contains(&crate::param::ConstantSlot::Window(name.clone())),
                        _ => false,
                    }) {
                        self.unknown("range parameter", name);
                    }
                }
                Expr::SlabOriginOf(buffer) => {
                    if !self.kernel.params.iter().any(|p| match p {
                        Param::SlabOrigin { buffer: b } => b == buffer,
                        Param::Constants { slots, .. } => slots.contains(&crate::param::ConstantSlot::SlabOrigin { buffer: buffer.clone() }),
                        _ => false,
                    }) {
                        self.unknown("slab origin parameter", buffer);
                    }
                    if !self.kernel.params.iter().any(|p| matches!(p, Param::Buffer { name: b, .. } if b == buffer)) {
                        self.unknown("slab origin buffer", buffer);
                    }
                }
                Expr::ExtentOf { buffer, axis } => {
                    if !self.kernel.params.iter().any(|p| matches!(p, Param::Extent { buffer: b, axis: a } if b == buffer && a == axis)) {
                        self.unknown("extent parameter", &format!("{buffer}.{axis}"));
                    }
                }
                Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => self.place_name(from),
                _ => {}
            }
        }
    }

    fn fragment(&mut self, spec: FragmentSpec) {
        let served = self
            .target
            .fragments
            .iter()
            .any(|entry| entry.serves(spec, self.program.tier));
        if !served {
            self.errors.push(ValidationError::FragmentUnavailable {
                kernel: self.name(),
                target: self.target.id.clone(),
                elem: spec.elem,
                shape: spec.shape,
                tier: self.program.tier,
            });
        }
    }

    fn scoped(&mut self, body: impl FnOnce(&mut Self)) {
        self.frames.push(Frame::default());
        body(self);
        self.frames.pop();
    }

    fn block(&mut self, block: &Block) {
        for stmt in block {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { var, value } => {
                self.expr(value);
                self.define(*var, false);
            }
            Stmt::Var { var, .. } => self.define(*var, true),
            Stmt::Assign { var, value } => {
                self.expr(value);
                match self.lookup(*var) {
                    None => self.errors.push(ValidationError::UndefinedVariable {
                        kernel: self.name(),
                        var: *var,
                    }),
                    Some(false) => self.errors.push(ValidationError::AssignToImmutable {
                        kernel: self.name(),
                        var: *var,
                    }),
                    Some(true) => {}
                }
            }
            Stmt::Store { target, value, .. } => {
                self.place(target);
                self.expr(value);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                self.expr(cond);
                self.scoped(|walk| walk.block(then_block));
                self.scoped(|walk| walk.block(else_block));
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                self.expr(from);
                self.expr(to);
                self.size(step, "loop step");
                if step.literal() == Ok(Some(0)) {
                    self.errors.push(ValidationError::ZeroStep {
                        kernel: self.name(),
                        what: "counted loop step",
                    });
                }
                if let Some(law) = law
                    && *step != Size::lit(1)
                {
                    self.errors.push(ValidationError::SerialLawStep {
                        kernel: self.name(),
                        law: law.name(),
                    });
                }
                self.loops.push(false);
                self.scoped(|walk| {
                    walk.define(*var, false);
                    walk.block(body);
                });
                self.loops.pop();
            }
            Stmt::Loop { body } => {
                self.loops.push(true);
                self.scoped(|walk| walk.block(body));
                self.loops.pop();
            }
            Stmt::Break => match self.loops.last() {
                None => self.errors.push(ValidationError::BreakOutsideLoop {
                    kernel: self.name(),
                }),
                Some(false) => self.errors.push(ValidationError::BreakInCountedLoop {
                    kernel: self.name(),
                }),
                Some(true) => {}
            },
            Stmt::Return | Stmt::Barrier | Stmt::Fence { .. } => {}
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                result,
                ..
            } => {
                self.place(target);
                self.expr(value);
                if let Some(expected) = expected {
                    self.expr(expected);
                }
                let reason = match (*op == AtomicOp::CompareExchange, expected.is_some()) {
                    (true, false) => Some("compare_exchange needs an expected value"),
                    (false, true) => Some("only compare_exchange takes an expected value"),
                    _ => None,
                };
                if let Some(reason) = reason {
                    self.errors.push(ValidationError::BadAtomic {
                        kernel: self.name(),
                        reason,
                    });
                }
                if self.program.determinism == Determinism::Deterministic
                    && *op == AtomicOp::Add
                    && self.place_is_float(target)
                {
                    self.errors.push(ValidationError::NondeterministicAtomic {
                        kernel: self.name(),
                        place: target.name().to_owned(),
                    });
                }
                if *op == AtomicOp::Add
                    && self.place_is_float(target)
                    && self.program.tier < KernelTier::Relaxed
                    && self.program.determinism != Determinism::Deterministic
                {
                    self.errors.push(ValidationError::FloatAtomicTier {
                        kernel: self.name(),
                        place: target.name().to_owned(),
                    });
                }
                if let Some(result) = result {
                    self.define(*result, false);
                }
            }
            Stmt::Fold(fold) => {
                self.size(&fold.domain.count, "fold count");
                self.fold_order(fold);
                self.scoped(|walk| {
                    walk.define(fold.domain.index, false);
                    walk.expr(&fold.domain.elem);
                });
                self.define(fold.result, false);
            }
            Stmt::Scan(scan) => {
                self.size(&scan.domain.count, "scan count");
                match &scan.order {
                    crate::scan::ScanOrder::Blocked { block, .. } => {
                        self.scan_step(block, "scan block");
                    }
                    crate::scan::ScanOrder::TwoLevel { block, group, .. } => {
                        self.scan_step(block, "scan block");
                        self.scan_step(group, "scan group");
                    }
                }
                self.scoped(|walk| {
                    walk.define(scan.domain.index, false);
                    walk.expr(&scan.domain.elem);
                    walk.place(&scan.output);
                });
            }
            Stmt::FragFill { frag, spec, value } => {
                self.fragment(*spec);
                self.expr(value);
                self.define_frag(*frag);
            }
            Stmt::FragLoad {
                frag,
                spec,
                from,
                pitch,
                ..
            } => {
                self.fragment(*spec);
                self.place(from);
                self.expr(pitch);
                self.define_frag(*frag);
            }
            Stmt::FragStore {
                frag,
                to,
                pitch,
                epilogue,
            } => {
                self.use_frag(*frag);
                self.place(to);
                self.expr(pitch);
                if let Some(epilogue) = epilogue {
                    for place in epilogue.places() {
                        self.place(place);
                    }
                    for expr in epilogue.exprs() {
                        self.expr(expr);
                    }
                    if let Some(gate) = epilogue.gate() {
                        self.use_frag(gate);
                    }
                }
            }
            Stmt::TileMma { spec, a, b, acc } => {
                self.fragment(*spec);
                for frag in [*a, *b, *acc] {
                    self.use_frag(frag);
                }
            }
            Stmt::Matmul2d {
                tile_m,
                tile_n,
                simdgroups,
                elem,
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
                ..
            } => {
                if self.program.determinism == Determinism::Deterministic {
                    self.errors
                        .push(ValidationError::NondeterministicOperation {
                            kernel: self.name(),
                            op: "matmul2d",
                            ty: *elem,
                        });
                }
                if *tile_m == 0 || *tile_n == 0 || *simdgroups == 0 {
                    self.errors.push(ValidationError::InvalidMatmul2d {
                        kernel: self.name(),
                        reason: format!(
                            "tile dimensions and simdgroups must be non-zero (got {tile_m}x{tile_n}, {simdgroups} simdgroups)"
                        ),
                    });
                } else {
                    let threads = u32::from(*simdgroups).saturating_mul(self.target.subgroup_width);
                    if threads > self.target.max_workgroup {
                        self.errors.push(ValidationError::InvalidMatmul2d {
                            kernel: self.name(),
                            reason: format!(
                                "{simdgroups} simdgroups * subgroup {} = {threads} exceeds max workgroup {}",
                                self.target.subgroup_width, self.target.max_workgroup
                            ),
                        });
                    }
                }
                self.place(a);
                self.place(b);
                self.place(c);
                for e in [m, n, k, tile_row, tile_col] {
                    self.expr(e);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    self.expr(detail);
                }
            }
        }
    }

    fn fold_order(&mut self, fold: &crate::fold::Fold) {
        match &fold.order {
            FoldOrder::Defined { partials, grid, .. } => {
                if *partials == 0 || !partials.is_power_of_two() {
                    self.errors.push(ValidationError::InvalidFoldOrder {
                        kernel: self.name(),
                        reason: format!(
                            "defined fold needs a power-of-two partial count, got {partials}"
                        ),
                    });
                }
                if let Some(stage) = grid {
                    self.size(&stage.partials, "fold grid partials");
                }
            }
            FoldOrder::Target => {
                if self.program.determinism == Determinism::Deterministic
                    && fold.op.is_float_order_sensitive()
                    && fold.ty.is_float()
                {
                    self.errors.push(ValidationError::NondeterministicFold {
                        kernel: self.name(),
                        op: fold.op.name(),
                        ty: fold.ty,
                    });
                }
            }
        }
    }

    /// Whether `place` holds floats, by its declared element type (the
    /// type checker checks the operands separately).
    fn place_is_float(&self, place: &Place) -> bool {
        let float = |ty: &Type| match ty {
            Type::Scalar(scalar) => scalar.is_float(),
            Type::Vector { elem, .. } => elem.is_float(),
            Type::Record(_) | Type::Decimal128 => false,
        };
        match place {
            Place::Buffer { param, .. } => self.kernel.params.iter().any(|p| {
                matches!(p, Param::Buffer { name, elem: ElemType::Value(ty), .. } if name == param && float(ty))
            }),
            Place::Shared { array, .. } => self.kernel.shared.iter().any(|a| &a.name == array && float(&a.elem)),
            Place::Private { array, .. } => self.kernel.private.iter().any(|a| &a.name == array && float(&a.elem)),
            Place::Scratch { name, .. } => self.program.scratch.iter().any(|s| &s.name == name && float(&s.elem)),
        }
    }
}

/// The exit state of the control-flow walk: whether a thread exit (a `Return`,
/// a `Fault`, or a trapping store, which records a fault and returns)
/// reachable under non-uniform control has been passed.
#[derive(Default)]
struct ExitState {
    /// Some thread of the workgroup may already be gone.
    workgroup: bool,
    /// Some lane of a subgroup may already be gone.
    subgroup: bool,
}

impl ExitState {
    /// Record a thread exit that sits at control level `ctrl`: a uniform exit
    /// takes the whole workgroup along, so nobody is left behind.
    fn exit_at(&mut self, ctrl: Uniformity) {
        if ctrl > Uniformity::Uniform {
            self.workgroup = true;
        }
        if ctrl == Uniformity::Varying {
            self.subgroup = true;
        }
    }

    fn absorb(&mut self, other: &Self) {
        self.workgroup |= other.workgroup;
        self.subgroup |= other.subgroup;
    }
}

struct UniformityWalk<'a> {
    kernel: &'a Kernel,
    facts: &'a KernelUniformity,
    uniform_control_required: bool,
    /// True while walking the kernel's top-level prefix of pure entry
    /// early-return guards before any effectful statement has executed.
    entry_prefix: bool,
    errors: &'a mut Vec<ValidationError>,
}

fn uniformity_checks(
    program: &Program,
    stage: usize,
    target: &Target,
    errors: &mut Vec<ValidationError>,
) {
    let Some(kernel) = program.stages[stage].kernel() else {
        return; // a routine stage has no body to walk
    };
    let facts = analyze_stage(program, stage);
    let mut walk = UniformityWalk {
        kernel,
        facts: &facts,
        uniform_control_required: target.uniform_control_required,
        entry_prefix: true,
        errors,
    };
    let mut exit = ExitState::default();
    walk.block(&kernel.body, Uniformity::Uniform, &mut exit);
}

impl UniformityWalk<'_> {
    fn cooperative(&mut self, operation: &str, ctrl: Uniformity, state: &ExitState) {
        let hazard = if ctrl > Uniformity::Uniform {
            Some(ControlHazard::NonUniformControl(ctrl))
        } else if state.workgroup {
            Some(ControlHazard::AfterDivergentExit)
        } else {
            None
        };
        if let Some(hazard) = hazard {
            self.errors.push(ValidationError::BarrierNotUniform {
                kernel: self.kernel.name.clone(),
                operation: operation.to_owned(),
                hazard,
            });
        }
    }

    fn subgroup(&mut self, operation: &str, ctrl: Uniformity, state: &ExitState) {
        let limit = if self.uniform_control_required {
            Uniformity::Uniform
        } else {
            Uniformity::SubgroupUniform
        };
        let hazard = if ctrl > limit {
            Some(ControlHazard::NonUniformControl(ctrl))
        } else if state.subgroup || (self.uniform_control_required && state.workgroup) {
            Some(ControlHazard::AfterDivergentExit)
        } else {
            None
        };
        if let Some(hazard) = hazard {
            self.errors.push(ValidationError::SubgroupNotUniform {
                kernel: self.kernel.name.clone(),
                operation: operation.to_owned(),
                hazard,
            });
        }
    }

    /// Every thread exit the statements of `block` can reach, wherever they
    /// sit in it: what a later trip of an enclosing loop starts out with.
    fn exits_in(&self, block: &Block, ctrl: Uniformity) -> ExitState {
        let mut found = ExitState::default();
        for stmt in block {
            match stmt {
                Stmt::Return | Stmt::Fault(_) => found.exit_at(ctrl),
                Stmt::Store {
                    value,
                    policy: StorePolicy::Trapping,
                    ..
                } => found.exit_at(ctrl.join(self.facts.of_expr(value))),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let inner = ctrl.join(self.facts.of_expr(cond));
                    found.absorb(&self.exits_in(then_block, inner));
                    found.absorb(&self.exits_in(else_block, inner));
                }
                Stmt::For { from, to, body, .. } => {
                    let inner = ctrl
                        .join(self.facts.of_expr(from))
                        .join(self.facts.of_expr(to));
                    found.absorb(&self.exits_in(body, inner));
                }
                Stmt::Loop { body } => {
                    let inner = ctrl.join(self.facts.loop_exit(body));
                    found.absorb(&self.exits_in(body, inner));
                }
                _ => {}
            }
        }
        found
    }

    /// Walk a loop body. A thread that left in one trip is missing from every
    /// later one, so the body starts with every exit it can itself reach.
    fn loop_body(&mut self, body: &Block, ctrl: Uniformity, state: &mut ExitState) {
        let reachable = self.exits_in(body, ctrl);
        state.absorb(&reachable);
        self.block(body, ctrl, state);
    }

    fn block(&mut self, block: &Block, ctrl: Uniformity, state: &mut ExitState) {
        for stmt in block {
            let mut subgroup_ops: Vec<(&'static str, Uniformity)> = Vec::new();
            let mut workgroup_ops: Vec<(&'static str, Uniformity)> = Vec::new();
            // A cooperative fold evaluates its element only for the lanes
            // inside the count, so the element runs under varying control.
            let guarded = match stmt {
                Stmt::Fold(fold) if fold.scope != FoldScope::Serial => Some(&*fold.domain.elem),
                _ => None,
            };
            for expr in exprs_of_stmt(stmt) {
                let level = if guarded.is_some_and(|elem| std::ptr::eq(elem, expr)) {
                    Uniformity::Varying
                } else {
                    ctrl
                };
                for_each_expr(expr, &mut |e| match e {
                    Expr::SubgroupBroadcast { .. } => subgroup_ops.push(("broadcast", level)),
                    Expr::SubgroupShuffle { .. } => subgroup_ops.push(("shuffle", level)),
                    // A workgroup broadcast has a barrier of its own, so it
                    // needs the whole workgroup under the same control.
                    Expr::WorkgroupBroadcast { value } => {
                        workgroup_ops.push(("workgroup broadcast", level));
                        // The operand executes only in lane zero; collectives
                        // inside it cannot be reached by the other lanes.
                        for_each_expr(value, &mut |child| match child {
                            Expr::WorkgroupBroadcast { .. } => {
                                workgroup_ops.push(("workgroup broadcast", Uniformity::Varying))
                            }
                            Expr::SubgroupBroadcast { .. } => {
                                subgroup_ops.push(("broadcast", Uniformity::Varying))
                            }
                            Expr::SubgroupShuffle { .. } => {
                                subgroup_ops.push(("shuffle", Uniformity::Varying))
                            }
                            _ => {}
                        });
                    }
                    _ => {}
                });
            }
            for (operation, level) in subgroup_ops {
                self.subgroup(operation, level, state);
            }
            for (operation, level) in workgroup_ops {
                self.cooperative(operation, level, state);
            }
            let is_entry_guard = matches!(
                stmt,
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } if self.entry_prefix
                    && ctrl == Uniformity::Uniform
                    && else_block.is_empty()
                    && matches!(then_block.as_slice(), [Stmt::Return])
            );
            if !is_entry_guard {
                self.entry_prefix = false;
            }
            match stmt {
                Stmt::Barrier => self.cooperative("barrier", ctrl, state),
                Stmt::Scan(_) => self.cooperative("scan", ctrl, state),
                Stmt::Matmul2d { .. } => self.cooperative("matmul2d", ctrl, state),
                Stmt::Fold(fold) => match fold.scope {
                    FoldScope::Serial => {}
                    FoldScope::Subgroup => self.subgroup("fold", ctrl, state),
                    FoldScope::Workgroup | FoldScope::Grid => {
                        self.cooperative("workgroup fold", ctrl, state);
                    }
                },
                Stmt::Return | Stmt::Fault(_) => state.exit_at(ctrl),
                // A trapping store faults and returns for the lanes whose
                // value does not fit: the exit is as varying as the value.
                Stmt::Store {
                    value,
                    policy: StorePolicy::Trapping,
                    ..
                } => state.exit_at(ctrl.join(self.facts.of_expr(value))),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    if is_entry_guard {
                        let inner = ctrl.join(self.facts.of_entry_expr(cond));
                        state.exit_at(inner);
                    } else {
                        let inner = ctrl.join(self.facts.of_expr(cond));
                        self.block(then_block, inner, state);
                        self.block(else_block, inner, state);
                    }
                }
                Stmt::For { from, to, body, .. } => {
                    let inner = ctrl
                        .join(self.facts.of_expr(from))
                        .join(self.facts.of_expr(to));
                    self.loop_body(body, inner, state);
                }
                Stmt::Loop { body } => {
                    let inner = ctrl.join(self.facts.loop_exit(body));
                    self.loop_body(body, inner, state);
                }
                _ => {}
            }
        }
    }
}
