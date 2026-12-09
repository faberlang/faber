//! Structured execution diagnostics and the f16/bf16 rounding helpers of the value carriers.

use radix_lexer::Span;
use radix_runtime_contract::trap::{ConversionTrap, Trap};

#[cfg(test)]
#[path = "error_test.rs"]
mod tests;

/// Human-readable unsupported prefix; consumers classify by code/arguments, not this text.
pub const RUNNER_UNSUPPORTED_PREFIX: &str = "faberscript unsupported";

/// Stable diagnostic code for operations outside the runner's supported execution surface.
pub const RUNNER_CODE_UNSUPPORTED: &str = "runner_unsupported";

/// Diagnostic class for runner failures, including runtime traps and malformed execution state.
pub const RUNNER_CODE_INTERNAL: &str = "runner_internal";

/// Stable diagnostic code for recoverable conversion failures: malformed
/// source text or a value outside the target width. The `cape`
/// classifier keys on this code, never on the rendered message.
pub const RUNNER_CODE_CONVERSION: &str = "runner_conversion";

/// Malformed input to the failable JSON parser follows its text alternate exit.
pub const RUNNER_JSON_PARSE_FAILED: &str = "runner_json_parse_failed";

/// A flat `lista` whose length does not fill the target tensor's shape
/// (`ys ↦ tensor<E, [..]>`, `tensor.construct`). It is a recoverable
/// conversion failure carrying the `expected` and `actual` element counts,
/// like every other `↦` failure: `⊥`, `fac … cape` and `⇥` see it.
pub const RUNNER_CONVERSION_LENGTH_MISMATCH: &str = "conversion_length_mismatch";
/// A statement of a conversion's recovery region left the frame (its failure
/// followed the alternate exit). The frame is already popped, so the
/// conversion statement reports `FrameReturned` instead of writing a result.
pub const RUNNER_RECOVERY_FRAME_RETURNED: &str = "runner_recovery_frame_returned";
/// Two live lists of an elementwise operator differ in length (hard error).
pub const RUNNER_LISTA_LENGTH_MISMATCH: &str = "runner_lista_elementwise_length_mismatch";
/// The same mismatch between two bounded lists is a recoverable runtime
/// failure, like a push at capacity.
pub const RUNNER_BOUNDED_LISTA_LENGTH_MISMATCH: &str =
    "runner_bounded_lista_elementwise_length_mismatch";

/// Stable diagnostic identity for refusing execution of a device-annotated
/// function. The runner's execution policy keys on MIR shader-stage metadata,
/// not on source names or rendered diagnostic text.
pub const RUNNER_KERNEL_REFUSED_ISSUE: &str = "runner_kernel_refused";

/// Issue a device runtime's out-of-memory refusal carries (its `E_DEVICE_*`
/// code), which classifies the run's exit as unavailable rather than a
/// program-logic trap.
pub const DEVICE_OUT_OF_MEMORY_ISSUE: &str = "E_DEVICE_OUT_OF_MEMORY";

/// Argument name of an exit class a runner failure asks for.
pub const EXIT_CLASS_ARG: &str = "exit_class";

/// [`EXIT_CLASS_ARG`] value for an unsupported program or target capability refusal: exit status 65.
pub const EXIT_CLASS_DATA_ERROR: &str = "data_error";

/// [`EXIT_CLASS_ARG`] value for a feature or target the run cannot use: exit status 69.
pub const EXIT_CLASS_UNAVAILABLE: &str = "unavailable";

/// Issue stem for the unsupported family; identity comes from the structured
/// code + feature arg, never from parsing the prose message.
pub const RUNNER_ISSUE_UNSUPPORTED_STEM: &str = "runner_faberscript_unsupported";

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

#[cfg(feature = "test-support")]
thread_local! {
    /// Test seam: how many `RunnerError::internal` values this thread has built.
    pub static INTERNAL_ERRORS_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Lowercase identifier fragment for a structured fact value.
pub fn runner_slug(value: &str) -> String {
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

    /// A feature this crate will never support (language rule, target or ABI limit, or operator ruling).
    ///
    /// Builds the same diagnostic as [`Self::unsupported`].
    #[must_use]
    pub fn impossible(span: Span, feature: &str) -> Self {
        Self::unsupported(span, feature)
    }

    /// A valid feature this crate has not implemented yet.
    ///
    /// Builds the same diagnostic as [`Self::unsupported`], with the shared
    /// `_not_yet` suffix appended to the formatted issue so the refusal is
    /// classified as a gap rather than a permanent one.
    #[must_use]
    pub fn not_yet(span: Span, feature: &str) -> Self {
        let mut error = Self::unsupported(span, feature);
        error.issue = radix_codegen_shared::not_yet_issue(error.issue);
        error
    }

    /// Build an internal/trap-class diagnostic with a `detail` fact containing the message.
    ///
    /// The issue is derived from the message's ASCII identifier fragments. Prefer
    /// [`Self::internal_with_issue`] when identity must remain independent of message wording.
    pub fn internal(span: Span, message: impl Into<String>) -> Self {
        // WHY: identity derives from the structured `detail` arg, not from
        // parsing the rendered prose message field.
        #[cfg(feature = "test-support")]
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
    pub fn conversion_with_issue(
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
    pub fn conversion(span: Span, message: impl Into<String>) -> Self {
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

    /// Attach a conversion trap's declared built-in fault identity to a
    /// recoverable conversion failure: the `(family, variant)` pair
    /// [`ConversionTrap::fault_identity`] names for the same failure
    /// (declared in `runtime/faults.fab`) plus the site's source and target type names. The prose is unchanged — the
    /// caught value and the uncaught report read exactly as before — the
    /// identity only completes the structured record, so a fault surface can
    /// match the failure by its declared variant without comparing sentences.
    #[must_use]
    pub fn with_conversion_fault_identity(mut self, trap: &ConversionTrap) -> Self {
        let (from, to) = match trap {
            ConversionTrap::Failed { from, to } | ConversionTrap::OutOfRange { from, to } => {
                (from.as_str(), to.as_str())
            }
        };
        let (family, variant) = trap.fault_identity();
        self.args.extend([
            ("fault_family".to_owned(), family.to_owned()),
            ("fault_variant".to_owned(), variant.to_owned()),
            ("fault_from".to_owned(), from.to_owned()),
            ("fault_to".to_owned(), to.to_owned()),
        ]);
        self
    }

    /// A built-in trap failure: its stable prose ([`Trap::text`], byte-identical
    /// to the plain-text path) plus its declared fault identity
    /// ([`Trap::fault_identity`], the `runtime/faults.fab` pair) in the
    /// structured record, so a fault surface can match the failure by its
    /// declared variant without comparing sentences.
    pub fn trap(span: Span, trap: &Trap) -> Self {
        Self::internal(span, trap.text()).with_fault_identity(trap)
    }

    /// Attach a declared built-in fault identity ([`Trap::fault_identity`],
    /// the `runtime/faults.fab` pair) to a trap-class failure. The prose is
    /// unchanged; an unfamilied trap (`mori`, a failed `adfirma`, an unhandled
    /// failable call, `UnwrapOfNihil`) attaches nothing.
    #[must_use]
    pub fn with_fault_identity(mut self, trap: &Trap) -> Self {
        if let Some((family, variant)) = trap.fault_identity() {
            self.args.extend([
                ("fault_family".to_owned(), family.to_owned()),
                ("fault_variant".to_owned(), variant.to_owned()),
            ]);
        }
        self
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
    /// class never comes from the message wording. A device out-of-memory
    /// refusal takes the unavailable class 69.
    #[must_use]
    pub fn exit_status(&self) -> i32 {
        use radix_runtime_contract::trap::{TrapKind, exit_status, io_fault_kind};
        let kind = match self.arg("fault_kind") {
            Some(variant) => io_fault_kind(variant).unwrap_or(TrapKind::ProgramLogic),
            None if self.is_conversion_failure() => TrapKind::Conversion,
            // A device that cannot hold the program's data is a resource the
            // program needed and did not get, the class of a missing device.
            None if self.issue == DEVICE_OUT_OF_MEMORY_ISSUE => TrapKind::Unavailable,
            // A target or device capability refusal is a compile/data refusal (`EX_DATAERR`, 65).
            None if self.arg(EXIT_CLASS_ARG) == Some(EXIT_CLASS_DATA_ERROR) => TrapKind::Conversion,
            // A refusal that names the unavailable class (a missing device or engine, 69).
            None if self.arg(EXIT_CLASS_ARG) == Some(EXIT_CLASS_UNAVAILABLE) => {
                TrapKind::Unavailable
            }
            None => TrapKind::ProgramLogic,
        };
        exit_status(kind)
    }

    /// Classify recoverable conversion failures solely by their structured diagnostic class.
    #[must_use]
    pub fn is_conversion_failure(&self) -> bool {
        // Malformed text and width overflow both use this channel; wording can change without
        // changing recovery behavior.
        self.code == RUNNER_CODE_CONVERSION
    }
}

/// Normalize diagnostic detail to an ASCII issue suffix: lowercase alphanumerics separated by
/// underscores, prefixed with `runner`. Empty/non-ASCII-only detail can collapse to the prefix.
pub fn runner_issue(message: &str) -> String {
    // The shared runtime trap prose is user-facing, while these established issue
    // identities are machine-facing and must not move with English wording.
    use radix_runtime_contract::tensor::{ERR_ACCIPE_INVALID_INDEX, ERR_PONDE_INVALID_INDEX};
    use radix_runtime_contract::trap::text;
    match message {
        ERR_ACCIPE_INVALID_INDEX => return "runner_tensor_accipe_invalid_index".to_owned(),
        ERR_PONDE_INVALID_INDEX => return "runner_tensor_ponde_invalid_index".to_owned(),
        text::MAP_MISSING_KEY => return "runner_tabula_missing_key".to_owned(),
        text::TENSOR_CONSTRUCTION_COUNT_MISMATCH => {
            return "runner_tensor_structa_element_count_does_not_match_shape".to_owned();
        }
        text::ASCII_PACK_NEGATIVE_SOURCE => return "runner_ascii_pack_negative_source".to_owned(),
        text::ASCII_PACK_WIDTH_OVERFLOW => return "runner_ascii_pack_width_overflow".to_owned(),
        text::FORMAT_VALUE_OPERAND => {
            return "runner_format_value_operand_not_admitted_by".to_owned();
        }
        text::SORT_BY_KEYS_LENGTH_MISMATCH => {
            return "runner_sort_by_keys_length_mismatch".to_owned();
        }
        text::NUMERUS_OVERFLOW => return "runner_numerus_overflow".to_owned(),
        text::NUMERUS_DIVISION_FAILED => return "runner_numerus_division_failed".to_owned(),
        text::NEGATIVE_EXPONENT => {
            return "runner_numerus_potentia_failed_negative_exponent".to_owned();
        }
        text::NEGATIVE_INDEX => {
            return "runner_expected_non_negative_numerus_index".to_owned();
        }
        _ => {}
    }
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

/// Round binary32 to binary16 (nearest, ties to even) and widen back for float evaluation.
/// This preserves the half-precision result in a carrier that the host can operate on.
pub fn f16_round_f32(x: f32) -> f32 {
    half_to_f32(f32_to_f16_rn(x))
}

/// Compute the runner's deliberate IEEE binary32 rounding of its f64 value carrier.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // WHY: narrow-float operations require this exact IEEE binary64-to-binary32 rounding.
pub fn round_f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// The half-precision round trip applied to the runner's f64 value carrier
/// (round through f32/f16 and widen back to f64 — the IEEE conversion is
/// inherently a narrowing cast). A NaN keeps its sign and payload bits by
/// [`slot_nan_f64`].
pub fn f16_round_f64(v: f64) -> f64 {
    if v.is_nan() {
        return slot_nan_f64(v, 10);
    }
    f64::from(f16_round_f32(round_f64_to_f32(v)))
}

/// A NaN rounded into a narrower format while staying in the f64 value carrier:
/// the sign is kept, and the source payload's top `mantissa_bits` follow it with
/// the destination quiet bit set, widened back into an f64 NaN.
///
/// The pattern is assembled from integer shifts rather than by casting a NaN
/// between float widths: an optimized build folds such a cast of a NaN constant to
/// the canonical positive NaN, which drops the sign the slot must preserve.
fn slot_nan_f64(value: f64, mantissa_bits: u32) -> f64 {
    let shift = 52 - mantissa_bits;
    let bits = value.to_bits();
    let sign = bits & (1u64 << 63);
    let payload = ((bits >> shift) & ((1u64 << mantissa_bits) - 1)) | (1u64 << (mantissa_bits - 1));
    f64::from_bits(sign | 0x7ff0_0000_0000_0000 | (payload << shift))
}

/// Round the runner's f64 carrier to bfloat16 using round-to-nearest-even.
/// A NaN keeps its sign and payload bits by [`slot_nan_f64`].
pub fn bf16_round_f64(v: f64) -> f64 {
    if v.is_nan() {
        return slot_nan_f64(v, 7);
    }
    let bits = round_f64_to_f32(v).to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
    f64::from(f32::from_bits(rounded << 16))
}

/// Encode binary16 with round-to-nearest, ties-to-even, including subnormals and infinities.
/// A NaN keeps its sign and the top ten payload bits, with the quiet bit set so that
/// rounding a payload can never carry into the exponent; bit-layout shifts and
/// narrowing are intentional.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unnecessary_cast
)]
pub fn f32_to_f16_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if x.is_nan() {
        return sign | 0x7c00 | ((bits >> 13) & 0x03ff).max(0x0200) as u16;
    }
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        // Infinity (NaN is handled above).
        return sign | 0x7c00;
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
pub fn half_to_f32(bits: u16) -> f32 {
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
        // Preserve the sign of infinities and NaNs; a NaN payload is canonicalized
        // into a quiet NaN, assembled by bits so no NaN cast can drop the sign.
        let magnitude = if mantissa == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        };
        return f32::from_bits((sign << 31) | magnitude.to_bits());
    }
    let value = (1.0f32 + mantissa as f32 / 1024.0f32) * 2f32.powi(exponent as i32 - 15);
    if sign == 1 { -value } else { value }
}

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
    /// [`crate::kernel_dispatch::KernelDispatcher`] instead of being refused or
    /// executed locally. Device completion/fault delivery can be deferred by handled blocks.
    /// The caller must supply a dispatcher through a dispatcher-capable entry point, such as
    /// `run_function_with_kernel_dispatcher`. Selecting this policy does not dispatch the
    /// directly entered root; use a host root whose body calls the device function.
    Dispatch,
}
