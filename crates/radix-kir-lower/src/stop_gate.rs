//! Early-exit device stop-predicate gating for KIR kernels and programs.
//!
//! When a host dispatches bounded chunks of autoregressive decode steps
//! (`radix_device_core::gated_dispatch`), a step inside an already-encoded
//! chunk may set the device-resident `u32` stop flag. Trailing steps in that
//! chunk (and any in-flight next chunk) still launch on the GPU, so every step
//! kernel checks the same `u32` stop word at kernel entry and returns
//! immediately before performing any store, atomic, barrier, or state/cache
//! mutation.
//!
//! This module is deliberately policy-free: it knows only the buffer parameter
//! name and `u32` word offset (zero = run, nonzero = return immediately). Token
//! sampling, EOS detection, and loop-state layout stay with the caller.

use radix_kir::ir::{CompareOp, Constant, Expr, Place, Stmt};
use radix_kir::param::{Access, AlignFact, Param};
use radix_kir::program::{Kernel, Launch, Program, StageWork};
use radix_kir::size::Size;
use radix_kir::types::{AccessWidth, ElemType, ScalarType, Type};
use std::fmt;

/// Default KIR buffer parameter name for a dedicated `u32` stop-predicate word.
pub const DEFAULT_STOP_FLAG_BUFFER: &str = "kir_stop_flag";

/// Byte width of the device-resident stop predicate word (`u32`, little-endian),
/// matching `radix_device_core::gated_dispatch::STOP_FLAG_BYTES`.
pub const STOP_FLAG_WORD_BYTES: u64 = 4;

/// Where a gated kernel reads its device-resident `u32` stop predicate.
///
/// Zero means continue; any nonzero value causes an immediate early return at
/// kernel entry before any store, barrier, or private-array initialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopGateSpec {
    /// Name of the `u32` device buffer parameter carrying the stop predicate.
    pub buffer_name: String,
    /// Element (`u32` word) index of the stop predicate inside `buffer_name`.
    pub word_offset: u32,
}

impl Default for StopGateSpec {
    fn default() -> Self {
        Self {
            buffer_name: DEFAULT_STOP_FLAG_BUFFER.to_owned(),
            word_offset: 0,
        }
    }
}

impl StopGateSpec {
    /// Build a stop-gate specification from a buffer name and `u32` word index.
    pub fn new(buffer_name: impl Into<String>, word_offset: u32) -> Result<Self, StopGateError> {
        let buffer_name = buffer_name.into();
        if buffer_name.is_empty() {
            return Err(StopGateError::EmptyBufferName);
        }
        Ok(Self {
            buffer_name,
            word_offset,
        })
    }

    /// Build a stop-gate specification from a buffer name and a 4-byte-aligned
    /// byte offset inside a larger device state buffer (for example, `done` at
    /// byte offset 4 in a `{pos, done, ...}` `u32` state buffer).
    pub fn at_byte_offset(
        buffer_name: impl Into<String>,
        byte_offset: u64,
    ) -> Result<Self, StopGateError> {
        if !byte_offset.is_multiple_of(STOP_FLAG_WORD_BYTES) {
            return Err(StopGateError::UnalignedByteOffset { byte_offset });
        }
        let word = u32::try_from(byte_offset / STOP_FLAG_WORD_BYTES)
            .map_err(|_| StopGateError::OffsetOutOfRange { byte_offset })?;
        Self::new(buffer_name, word)
    }

    /// Byte offset of the `u32` stop predicate inside `buffer_name`.
    pub const fn byte_offset(&self) -> u64 {
        (self.word_offset as u64) * STOP_FLAG_WORD_BYTES
    }
}

/// Why a KIR kernel or program could not be gated on a stop predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopGateError {
    /// The configured stop-predicate buffer name was empty.
    EmptyBufferName,
    /// The requested byte offset is not 4-byte aligned for a `u32` word.
    UnalignedByteOffset { byte_offset: u64 },
    /// The requested byte offset exceeds the `u32` word-index range.
    OffsetOutOfRange { byte_offset: u64 },
    /// A stage is a host-dispatched library routine without a KIR body.
    RoutineStageUnsupported { program: String, stage: String },
    /// The kernel already declares a parameter with the stop-predicate name,
    /// but its kind, element type, access mode, or launch shape is incompatible.
    IncompatibleExistingParam {
        kernel: String,
        param: String,
        reason: &'static str,
    },
}

impl fmt::Display for StopGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBufferName => write!(f, "stop-gate buffer name must not be empty"),
            Self::UnalignedByteOffset { byte_offset } => write!(
                f,
                "stop-gate byte offset {byte_offset} is not aligned to {STOP_FLAG_WORD_BYTES} bytes"
            ),
            Self::OffsetOutOfRange { byte_offset } => {
                write!(
                    f,
                    "stop-gate byte offset {byte_offset} exceeds u32 word index range"
                )
            }
            Self::RoutineStageUnsupported { program, stage } => write!(
                f,
                "program `{program}` stage `{stage}` is a routine without a KIR body and cannot be stop-gated"
            ),
            Self::IncompatibleExistingParam {
                kernel,
                param,
                reason,
            } => write!(
                f,
                "kernel `{kernel}` parameter `{param}` cannot be used as a stop gate: {reason}"
            ),
        }
    }
}

impl std::error::Error for StopGateError {}

/// Construct the canonical entry early-return statement for `spec`:
/// `if (buffer[word_offset] != 0u) { return; }`.
pub fn stop_gate_stmt(spec: &StopGateSpec) -> Stmt {
    Stmt::If {
        cond: Expr::Compare(
            CompareOp::Ne,
            Box::new(Expr::Load {
                from: Place::Buffer {
                    param: spec.buffer_name.clone(),
                    index: Box::new(Expr::Const(Constant::Int {
                        ty: ScalarType::U32,
                        value: i128::from(spec.word_offset),
                    })),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            }),
            Box::new(Expr::Const(Constant::Int {
                ty: ScalarType::U32,
                value: 0,
            })),
        ),
        then_block: vec![Stmt::Return],
        else_block: Vec::new(),
    }
}

fn is_single_workgroup(launch: &Launch) -> bool {
    launch.grid == [Size::Literal(1), Size::Literal(1), Size::Literal(1)]
}

/// Gate one KIR [`Kernel`] in place on the device-resident stop predicate in
/// `spec`.
///
/// If the kernel does not already declare a parameter named `spec.buffer_name`,
/// a read-only `u32` buffer parameter is appended to both `kernel.params` and
/// `kernel.signature`, preserving all earlier parameter slots. If it already
/// declares `spec.buffer_name` (for example, a single-workgroup state-update
/// kernel that both checks and sets `done` inside a `ReadWrite` state buffer),
/// that parameter is reused after verifying its type, access mode, and launch
/// safety.
///
/// The early-return guard is inserted at statement 0 of `kernel.body` before
/// every store, atomic, barrier, fold, or loop. Calling `gate_kernel` twice
/// with the same `spec` is idempotent.
pub fn gate_kernel(
    kernel: &mut Kernel,
    launch: &Launch,
    spec: &StopGateSpec,
) -> Result<(), StopGateError> {
    if spec.buffer_name.is_empty() {
        return Err(StopGateError::EmptyBufferName);
    }
    // Named params include Scalar/Range/Constants; Buffer-only find left the
    // non-buffer refusal arm unreachable and appended a duplicate name instead.
    if let Some(existing) = kernel.params.iter().find(|param| match param {
        Param::Buffer { name, .. }
        | Param::Scalar { name, .. }
        | Param::Range { name }
        | Param::Constants { name, .. } => name == &spec.buffer_name,
        Param::Extent { .. } | Param::SlabOrigin { .. } => false,
    }) {
        match existing {
            Param::Buffer {
                elem: ElemType::Value(Type::Scalar(ScalarType::U32)),
                access: Access::Read,
                ..
            } => {}
            Param::Buffer {
                elem: ElemType::Value(Type::Scalar(ScalarType::U32)),
                access: Access::ReadWrite,
                ..
            } => {
                if !is_single_workgroup(launch) {
                    return Err(StopGateError::IncompatibleExistingParam {
                        kernel: kernel.name.clone(),
                        param: spec.buffer_name.clone(),
                        reason: "read-write stop predicate requires a single-workgroup (1x1x1) launch",
                    });
                }
            }
            Param::Buffer {
                access: Access::Write,
                ..
            } => {
                return Err(StopGateError::IncompatibleExistingParam {
                    kernel: kernel.name.clone(),
                    param: spec.buffer_name.clone(),
                    reason: "write-only buffer cannot be read as a stop predicate",
                });
            }
            Param::Buffer { .. } => {
                return Err(StopGateError::IncompatibleExistingParam {
                    kernel: kernel.name.clone(),
                    param: spec.buffer_name.clone(),
                    reason: "buffer element type must be u32",
                });
            }
            _ => {
                return Err(StopGateError::IncompatibleExistingParam {
                    kernel: kernel.name.clone(),
                    param: spec.buffer_name.clone(),
                    reason: "parameter is not a buffer",
                });
            }
        }
    } else {
        let param = Param::Buffer {
            name: spec.buffer_name.clone(),
            elem: ElemType::Value(Type::Scalar(ScalarType::U32)),
            access: Access::Read,
            align: AlignFact::Element,
        };
        kernel.params.push(param.clone());
        kernel.signature.push(param);
    }

    let guard = stop_gate_stmt(spec);
    if kernel.body.first() != Some(&guard) {
        kernel.body.insert(0, guard);
    }
    Ok(())
}

/// Gate every kernel stage of a KIR [`Program`] on the device-resident stop
/// predicate in `spec`.
///
/// Every stage in a multi-stage program (for example a staged scan or grid
/// reduction) receives the entry guard so no stage writes output or scratch
/// once the stop predicate is set. Any `StageWork::Routine` stage is refused
/// explicitly because it has no KIR body to guard.
pub fn gate_program(program: &Program, spec: &StopGateSpec) -> Result<Program, StopGateError> {
    if spec.buffer_name.is_empty() {
        return Err(StopGateError::EmptyBufferName);
    }
    let mut gated = program.clone();
    for stage in &mut gated.stages {
        match &mut stage.work {
            StageWork::Kernel(kernel) => gate_kernel(kernel, &stage.launch, spec)?,
            StageWork::Routine(call) => {
                return Err(StopGateError::RoutineStageUnsupported {
                    program: program.name.clone(),
                    stage: call.name.clone(),
                });
            }
        }
    }
    Ok(gated)
}

#[cfg(test)]
#[path = "stop_gate_test.rs"]
mod stop_gate_test;
