//! Pure MIR-to-KIR codegen builders, error vocabulary, and shared recipe helpers.

pub use radix_kir::printer::RefusalClass;
use radix_mir_core::StructLayoutRefusal;
use std::fmt;

pub mod attention;
pub mod constant_fold;
pub mod crux_entropia_int;
pub mod elementwise_plan;
pub mod exact_f32_sum;
pub mod gather;
pub mod gemm_epilogue;
#[cfg(test)]
mod gemm_epilogue_test;
pub mod gemv;
pub mod group_write_scope;
pub mod helpers;
pub mod logsumexp;
pub mod product;
pub mod records;
pub mod rope;
pub mod row_stats;
pub mod row_wide;
pub mod scatter_add;
pub mod signature;
pub mod stop_gate;
pub mod tensor_topk;

pub use elementwise_plan::{
    COMPLEX_ELEMENT_NOT_YET, ConcreteTensorShape, ElementwiseBarrierError, ElementwiseExpr,
    ElementwiseInput, ElementwiseOp, ElementwiseOutput, ElementwisePlan, IndexMapping,
    NumericalPolicy, ReassociationPolicy, SourceSpanFact, plan_elementwise,
};
pub use stop_gate::{
    DEFAULT_STOP_FLAG_BUFFER, STOP_FLAG_WORD_BYTES, StopGateError, StopGateSpec, gate_kernel,
    gate_program, stop_gate_stmt,
};

/// Why a lowering did not produce KIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LowerError {
    /// This recipe or kernel form is not lowered yet. `recipe` names it.
    /// Class [`RefusalClass::NotYet`].
    NotYet { recipe: &'static str },
    /// MIR's resolver refused the record layout.
    Layout {
        refusal: StructLayoutRefusal,
        class: RefusalClass,
    },
    /// The record layout is fine for the host but has no KIR representation.
    RecordField {
        field: String,
        reason: &'static str,
        class: RefusalClass,
    },
    /// The validation context carries no interner, so field names cannot be
    /// resolved. Class [`RefusalClass::Internal`].
    NoInterner,
    /// The source ABI cannot be projected unambiguously.
    /// Class [`RefusalClass::Internal`].
    Signature { reason: &'static str },
    /// The plan's shape or operands do not fit the recipe's builder.
    /// Class is recorded at the refusal site.
    Shape {
        reason: &'static str,
        class: RefusalClass,
    },
    /// A user kernel form the lane lowering does not take, named.
    Unsupported {
        form: String,
        /// Why the form is not taken; the refusal's text does not depend on it.
        class: RefusalClass,
    },
    /// A single-word bit operation is unsupported on the target.
    WordBitTargetUnsupported {
        method: &'static str,
        target: String,
        width: u32,
    },
}

impl LowerError {
    /// The class of this refusal.
    pub fn class(&self) -> RefusalClass {
        match self {
            Self::NotYet { .. } => RefusalClass::NotYet,
            Self::Layout { class, .. }
            | Self::RecordField { class, .. }
            | Self::Unsupported { class, .. } => *class,
            Self::WordBitTargetUnsupported { .. } => RefusalClass::Impossible,
            Self::NoInterner | Self::Signature { .. } => RefusalClass::Internal,
            Self::Shape { class, .. } => *class,
        }
    }

    /// Return the structured flat-code diagnostic for errors that carry a
    /// registered [`radix_diagnostics::DiagnosticId`].
    #[must_use]
    pub fn diagnostic(&self) -> Option<radix_diagnostics::Diagnostic> {
        match self {
            Self::WordBitTargetUnsupported {
                method,
                target,
                width,
            } => Some(
                radix_diagnostics::Diagnostic::from_id_bridged_with_message(
                    radix_diagnostics::DiagnosticId::WordBitTargetUnsupported,
                    format!(
                        "word-bit method `{method}` at width {width} is unsupported on target `{target}`"
                    ),
                )
                .with_arg("method", *method)
                .with_arg("target", target.clone())
                .with_arg("width", width.to_string()),
            ),
            _ => None,
        }
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotYet { recipe } => write!(f, "`{recipe}` is not lowered to KIR yet"),
            Self::Layout { refusal, .. } => write!(f, "record layout refused: {refusal}"),
            Self::RecordField { field, reason, .. } => {
                write!(f, "record field `{field}`: {reason}")
            }
            Self::Signature { reason } => write!(f, "MIR kernel signature: {reason}"),
            Self::Shape { reason, .. } => write!(f, "plan shape: {reason}"),
            Self::Unsupported { form, .. } => {
                write!(f, "lane kernel form not lowered to KIR: {form}")
            }
            Self::WordBitTargetUnsupported {
                method,
                target,
                width,
            } => write!(
                f,
                "[{}] word-bit method `{method}` at width {width} is unsupported on target `{target}`",
                radix_diagnostics::DiagnosticId::WordBitTargetUnsupported.code()
            ),
            Self::NoInterner => {
                f.write_str("the validation context carries no interner to name record fields")
            }
        }
    }
}

impl std::error::Error for LowerError {}

impl From<StructLayoutRefusal> for LowerError {
    fn from(refusal: StructLayoutRefusal) -> Self {
        let class = match refusal {
            StructLayoutRefusal::NotAClass | StructLayoutRefusal::UnknownFields => {
                RefusalClass::Internal
            }
            StructLayoutRefusal::Vec3PackedNotYet => RefusalClass::NotYet,
            _ => RefusalClass::Impossible,
        };
        Self::Layout { refusal, class }
    }
}
