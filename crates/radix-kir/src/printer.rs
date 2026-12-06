//! The printer seam: what every device printer implements.
//!
//! A printer turns a validated [`Program`] into target text (or bytes) plus the
//! facts a dispatcher needs: per-stage entry symbols, launches and parameter
//! bindings, and the extent map. The printers live in the emitter crates
//! (`radix-kir-msl`, `radix-kir-llvm`, `radix-mir-wgsl`, `radix-kir-clif`);
//! this module owns only the seam.
//!
//! # The refusal contract
//!
//! [`Printer::print`] **runs [`validate`](crate::validate::validate) first**.
//! Printers call [`admit`], which does that and sorts a failure into the two
//! reasons it can have:
//!
//! * [`PrintError::Invalid`]: the program is wrong (a validator refusal other
//!   than a capability gap, or a target that is not the printer's kind).
//! * [`PrintError::Refused`]: the program is valid but the target lacks a
//!   named operation or type it needs; the [`CapabilityReport`] lists what.
//!
//! A construct that passed both but that this printer has not implemented yet
//! is [`PrintError::NotImplemented`], raised per node by name. There is no
//! fallback: a printer never produces something for a construct it does not
//! lower.
//!
//! # Contraction
//!
//! Whether the backend may fuse `a * b + c` follows the program's
//! [`Determinism`](crate::program::Determinism). A `Bounded` program permits
//! contraction (a default-tier deviation). A `Deterministic` program does not:
//! its printer must disable backend contraction so that only an explicit
//! [`Expr::Fma`](crate::ir::Expr::Fma) fuses. An explicit `Fma` always prints
//! as a real fused operation.

use crate::capability::{self, CapabilityReport};
pub use crate::constants_block::{ConstantEntry, ConstantValue, ConstantsBlock};
use crate::param::{BoundParam, ExtentMap};
use crate::program::{Launch, Program, StageWork};
use crate::target::{Target, TargetKind};
use crate::validate::{ValidationError, ValidationReport, validate};
use std::fmt;

/// What a printer produced.
#[derive(Debug, Clone, PartialEq)]
pub enum Artifact {
    Text(String),
    Bytes(Vec<u8>),
}

impl Artifact {
    /// The text, when the artifact is text.
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::Bytes(_) => None,
        }
    }
}

/// One kernel argument and the binding slot a printer gave it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Binding {
    /// The binding index at launch (for Metal, the `[[buffer(n)]]` slot).
    pub slot: u32,
    pub source: BindingSource,
}

/// What the dispatcher binds at a slot.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BindingSource {
    /// A kernel call argument: a buffer or a record scalar
    /// ([`BoundParam`]). Extents, the window and slab addressing are folded
    /// parameters: every printer carries them in the stage's constants
    /// block, never as a per-parameter binding.
    Param(BoundParam),
    /// A program scratch buffer (see [`Printed::scratch`]): the dispatcher
    /// allocates it from the declaration and binds the same buffer at every
    /// stage that names it.
    Scratch(String),
    /// The device fault record ([`crate::fault_record_layout`]): thirty-two
    /// bytes the dispatcher zeroes before the launch and reads after it. A
    /// printer binds it last, and only for a stage whose body has a `Fault`.
    /// The record's lane word holds the faulting lane plus one (zero means no
    /// fault) and the lowest faulting lane wins that word. The lane word is
    /// also the lock on the code and detail words: its top bit is set while a
    /// lane writes them and cleared by the store that publishes its lane, so
    /// the record always shows the code and detail of the lane it names, never
    /// a mix of two lanes. The lane word is 64-bit; Metal uses only its low 32 bits.
    /// A fault is one-dimensional: its lane is `group * group_size + thread`
    /// on X, so a printer refuses a `Fault` in a launch with a Y or Z extent.
    FaultRecord,
    /// One aligned constants buffer holding the stage's constants
    /// ([`ConstantsBlock`]). Every printer emits the block: extents, the
    /// lane window, slab origins and folded scalars ride its entries, and
    /// the dispatcher reads them from this binding.
    Constants(ConstantsBlock),
}

impl Binding {
    /// The bound parameter at this slot, if there is one.
    pub fn param(&self) -> Option<&BoundParam> {
        match &self.source {
            BindingSource::Param(param) => Some(param),
            BindingSource::Scratch(_)
            | BindingSource::FaultRecord
            | BindingSource::Constants(_) => None,
        }
    }
}

/// One stage of a printed program.
#[derive(Debug, Clone, PartialEq)]
pub struct PrintedStage {
    /// The entry symbol the runtime looks up.
    pub entry: String,
    /// The launch the dispatcher performs (workgroup shape and grid, as sizes
    /// over named extents).
    pub launch: Launch,
    /// Every parameter and its binding slot, in slot order.
    pub bindings: Vec<Binding>,
}

/// A printed program.
#[derive(Debug, Clone, PartialEq)]
pub struct Printed {
    pub artifact: Artifact,
    pub stages: Vec<PrintedStage>,
    /// The program's table from logical extents to dispatcher bindings,
    /// carried through so the artifact is self-describing.
    pub extent_map: ExtentMap,
    /// The program's scratch declarations, which stage bindings name.
    pub scratch: Vec<crate::program::Scratch>,
}

/// The class of a [`PrintError::NotImplemented`] refusal: whether the
/// printer will never lower the construct, has not lowered it yet, or hit
/// a state that cannot occur in a valid program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalClass {
    /// A feature this printer will never support (language rule, target or
    /// ABI limit, or operator ruling).
    Impossible,
    /// A valid feature this printer has not implemented yet.
    NotYet,
    /// An internal consistency error, not a feature refusal.
    Internal,
}

impl RefusalClass {
    /// The diagnostic issue suffix this class names its refusal with: a
    /// designed gap ends in `_not_yet`; never-support and internal refusals
    /// end in `_unsupported`.
    fn issue_stem(self) -> &'static str {
        match self {
            Self::Impossible | Self::Internal => "unsupported",
            Self::NotYet => "not_yet",
        }
    }
}

/// Why a printer did not print.
#[derive(Debug, Clone, PartialEq)]
pub enum PrintError {
    /// The program failed validation, or was built for another target.
    Invalid(Vec<ValidationError>),
    /// The program is valid but the target lacks something it needs.
    Refused { missing: CapabilityReport },
    /// This printer does not implement a construct the program uses.
    NotImplemented {
        feature: String,
        printer: &'static str,
        /// The diagnostic issue that names this refusal. A designed gap ends in
        /// `_not_yet`; a construct the printer will never support (language
        /// rule, target or ABI limit, or operator ruling) or an internal
        /// consistency error ends in `_unsupported`. A caller that turns the
        /// refusal into a diagnostic uses [`PrintError::issue`] rather than
        /// inventing an issue of its own.
        issue: String,
        /// Why the printer refuses: never, not yet, or a state a valid
        /// program cannot reach.
        class: RefusalClass,
    },
    /// The program has a routine stage and this printer lowers kernel bodies
    /// only. Named identity: a printer that gains a routine path stops
    /// returning this, and its name stays in the variant.
    RoutineStage {
        /// The one-based stage index.
        stage: usize,
        /// The routine's name.
        routine: String,
        printer: &'static str,
    },
}

impl PrintError {
    /// A [`PrintError::NotImplemented`] for `feature`, under the printer's
    /// unnamed not-yet issue `<printer>_not_yet`.
    pub fn not_implemented(feature: impl Into<String>, printer: &'static str) -> Self {
        Self::not_yet(feature, printer)
    }

    /// A [`PrintError::NotImplemented`] for `feature`, under the printer's
    /// unnamed limit issue `<printer>_unsupported`: a construct the printer
    /// will never support (language rule, target or ABI limit, or operator
    /// ruling), or an internal consistency error. It carries class
    /// [`RefusalClass::Impossible`]; an internal consistency error that
    /// should carry [`RefusalClass::Internal`] is [`PrintError::internal`],
    /// under the same issue.
    pub fn unsupported(feature: impl Into<String>, printer: &'static str) -> Self {
        Self::NotImplemented {
            feature: feature.into(),
            printer,
            issue: format!("{printer}_{}", RefusalClass::Impossible.issue_stem()),
            class: RefusalClass::Impossible,
        }
    }

    /// A [`PrintError::NotImplemented`] for a construct whose name is static,
    /// under `<printer>_<construct>_not_yet`.
    pub fn not_implemented_named(
        feature: impl Into<String>,
        printer: &'static str,
        construct: &str,
    ) -> Self {
        Self::NotImplemented {
            feature: feature.into(),
            printer,
            issue: format!("{printer}_{construct}_not_yet"),
            class: RefusalClass::NotYet,
        }
    }

    /// A [`PrintError::NotImplemented`] of class [`RefusalClass::NotYet`]: a
    /// valid feature this printer has not implemented yet, under the printer's
    /// unnamed not-yet issue `<printer>_not_yet`.
    pub fn not_yet(feature: impl Into<String>, printer: &'static str) -> Self {
        Self::NotImplemented {
            feature: feature.into(),
            printer,
            issue: format!("{printer}_not_yet"),
            class: RefusalClass::NotYet,
        }
    }

    /// A [`PrintError::NotImplemented`] of class [`RefusalClass::Impossible`]:
    /// a feature this printer will never support, under the printer's
    /// unsupported issue `<printer>_unsupported`.
    pub fn impossible(feature: impl Into<String>, printer: &'static str) -> Self {
        Self::NotImplemented {
            feature: feature.into(),
            printer,
            issue: format!("{printer}_{}", RefusalClass::Impossible.issue_stem()),
            class: RefusalClass::Impossible,
        }
    }

    /// A [`PrintError::NotImplemented`] of class [`RefusalClass::Internal`]:
    /// an internal consistency error, not a feature refusal, under the
    /// printer's unsupported issue `<printer>_unsupported`.
    pub fn internal(feature: impl Into<String>, printer: &'static str) -> Self {
        Self::NotImplemented {
            feature: feature.into(),
            printer,
            issue: format!("{printer}_{}", RefusalClass::Internal.issue_stem()),
            class: RefusalClass::Internal,
        }
    }

    /// The diagnostic issue this refusal carries, when it has one.
    pub fn issue(&self) -> Option<&str> {
        match self {
            Self::NotImplemented { issue, .. } => Some(issue),
            Self::Invalid(_) | Self::Refused { .. } | Self::RoutineStage { .. } => None,
        }
    }

    /// The [`RefusalClass`] of this refusal, when it is a
    /// [`PrintError::NotImplemented`]: never, not yet, or a state a valid
    /// program cannot reach.
    pub fn class(&self) -> Option<RefusalClass> {
        match self {
            Self::NotImplemented { class, .. } => Some(*class),
            Self::Invalid(_) | Self::Refused { .. } | Self::RoutineStage { .. } => None,
        }
    }
}

impl fmt::Display for PrintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(errors) => {
                write!(
                    f,
                    "invalid program: {}",
                    errors
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("; ")
                )
            }
            Self::Refused { missing } => write!(
                f,
                "refused: {}",
                missing.render().trim_end().replace('\n', "; ")
            ),
            Self::NotImplemented {
                feature, printer, ..
            } => {
                write!(f, "{printer} printer: {feature} is not implemented")
            }
            Self::RoutineStage {
                stage,
                routine,
                printer,
            } => write!(
                f,
                "{printer} printer: stage {stage} calls routine `{routine}`, which this printer does not serve"
            ),
        }
    }
}

impl std::error::Error for PrintError {}

/// Refuse a program with a routine stage. A printer that lowers kernel
/// bodies only calls this right after [`admit`]; a printer that serves some
/// routines matches [`StageWork`] itself instead.
///
/// # Errors
///
/// [`PrintError::RoutineStage`] naming the first routine stage.
pub fn kernel_stages_only(program: &Program, printer: &'static str) -> Result<(), PrintError> {
    for (index, stage) in program.stages.iter().enumerate() {
        if let StageWork::Routine(call) = &stage.work {
            return Err(PrintError::RoutineStage {
                stage: index + 1,
                routine: call.name.clone(),
                printer,
            });
        }
    }
    Ok(())
}

/// A device printer.
pub trait Printer {
    /// The kind of target this printer prints for.
    fn kind(&self) -> TargetKind;

    /// Print `program` for `target`. Implementations call [`admit`] before
    /// anything else.
    ///
    /// # Errors
    ///
    /// [`PrintError::Invalid`], [`PrintError::Refused`] or
    /// [`PrintError::NotImplemented`].
    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError>;
}

/// Validate `program` for `target` and check the target is of the printer's
/// `kind`. Every printer calls this first.
///
/// # Errors
///
/// * [`PrintError::NotImplemented`] when `target` is not of `kind` (this
///   printer has no lowering for that target).
/// * [`PrintError::Refused`] when validation fails *only* because the target
///   lacks named operations or a matrix fragment, or validation passes yet the capability report
///   shows something missing.
/// * [`PrintError::Invalid`] for every other validation failure.
pub fn admit(
    program: &Program,
    target: &Target,
    kind: TargetKind,
    printer: &'static str,
) -> Result<ValidationReport, PrintError> {
    if target.kind != kind {
        return Err(PrintError::not_implemented(
            format!("target `{}`", target.id),
            printer,
        ));
    }
    match validate(program, target) {
        Ok(report) => {
            if report.capability.is_supported() {
                Ok(report)
            } else {
                Err(PrintError::Refused {
                    missing: report.capability,
                })
            }
        }
        Err(errors) => {
            // A missing operation or a missing matrix fragment is the target's
            // limit, not a defect of the program.
            if errors.iter().all(|error| {
                matches!(
                    error,
                    ValidationError::Unsupported { .. }
                        | ValidationError::FragmentUnavailable { .. }
                )
            }) {
                Err(PrintError::Refused {
                    missing: capability::report(program, target),
                })
            } else {
                Err(PrintError::Invalid(errors))
            }
        }
    }
}
