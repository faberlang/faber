//! Owned kernel-call snapshots and first-divergence comparison for runner/device observations.
//!
//! Call execution in `lib.rs` collects top-level compute-stage calls when tracing is enabled,
//! suppressing nested kernel records on the interpreted route. Each record contains post-call
//! tensor backings, a supported scalar return and optional physical-stage metadata. Capture does
//! not trace arbitrary claimed, unannotated dispatcher functions. This module owns the snapshot
//! format and comparison, not call routing, device execution or source-level effect validation.
//!
//! Capture receives runner values and may synchronize device-resident storage through
//! `kernel_dispatch`; it returns owned elements or a [`RunnerError`] without emitting diagnostics.
//! Tracing can therefore change transfer counts and fault-delivery timing. Comparison itself
//! performs no device work or I/O and only constructs a verdict and displayable divergence.
//!
//! Callers supply aligned traces from the same logical program in execution order. The comparator
//! checks entry names, tensor layout and captured values, not MIR identity or record numbering;
//! type distinctions erased by the snapshot cannot be recovered. It stops at the first mismatch
//! and accepts finite float differences within the fixed tolerance or a supplied reference-side
//! reduction allowance. A matching trace proves agreement only for the captured observations,
//! not complete program equivalence. See `compare_traces` for check order and exclusions.

use crate::value::{TensorValue, Value};
use crate::{RunnerError, kernel_dispatch};
use radix_lexer::Span;
use std::fmt;

/// Absolute term in the finite-float acceptance test, in the element's numeric units.
///
/// [`match_elements`] adds this to [`FLOAT_RTOL`] times the absolute reference value, unless a
/// larger reference-side reduction bound is supplied.
pub const FLOAT_ATOL: f64 = 1e-6;

/// Dimensionless relative term in the finite-float acceptance test.
///
/// It scales the absolute reference value, not the device value, so comparison is directional.
pub const FLOAT_RTOL: f64 = 1e-6;

/// Owned comparison representation of one backing element or supported scalar return.
///
/// This is intentionally less typed than [`Value`]: signed/unsigned integers and bools can
/// share an `Exact` pattern, and unsupported values use debug text rather than semantic equality.
#[derive(Debug, Clone, PartialEq)]
pub enum TraceElement {
    /// Runner floating carrier as `f64`; an `f32` backing element is widened exactly.
    ///
    /// Original width is not recorded. Bit comparison distinguishes signed zero and NaN payloads;
    /// tolerance matching can still classify different patterns as conforming.
    Float(f64),
    /// An `Int` two's-complement pattern, a `UInt` value, or a bool encoded as zero/one.
    ///
    /// The source kind is not retained; equal patterns compare identically across those kinds.
    Exact(u64),
    /// Any other tensor element rendered with `Value`'s debug formatter.
    ///
    /// Matching compares these strings exactly; this is not a portable numeric encoding or a
    /// stable serialization contract for arbitrary values.
    Text(String),
}

/// Parameter/return classification, not the time at which a tensor was captured.
///
/// Runner capture snapshots all roles after the call; `Input` is not a saved pre-call image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceRole {
    /// A tensor passed by value or read-only reference.
    Input,
    /// A `mut` tensor parameter, whether or not this invocation actually changed it.
    Output,
    /// The call's returned tensor.
    Return,
}

/// Caller-supplied reduction partition used to enlarge the float comparison allowance.
///
/// `p` partial sums contain at most `m` source elements each, with absolute source sum `Σ|x|`.
/// Producers are responsible for finite, nonnegative magnitude/roundoff data and a partition
/// that describes the computation. Neither construction nor comparison validates those facts.
/// [`traced_tensor`] leaves this absent; a producer with reduction metadata can attach it.
/// The comparator never infers a reduction from an entry name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReductionExtent {
    /// Number of partial sums `p`; zero is allowed by the representation.
    pub partials: u64,
    /// Maximum source elements `m` in one partial; zero is allowed by the representation.
    pub partial_len: u64,
    /// Nonnegative finite `Σ|x|` over the whole reduced source, supplied by the producer.
    pub sum_abs: f64,
    /// Nonnegative finite unit roundoff `u` of the element type (`2^-24` for `f32`).
    pub unit_roundoff: f64,
}

impl ReductionExtent {
    /// Compute the allowance `((m - 1) + (p - 1)) * u * Σ|x|` used by the comparator.
    ///
    /// Each subtraction saturates at zero, and the counts are summed in `u128` before conversion
    /// to `f64`. The resulting floating arithmetic can round or overflow to infinity. This
    /// method supplies a formula, not a proof that the caller's reduction satisfies its premises.
    #[allow(clippy::cast_precision_loss)] // WHY: the stability allowance intentionally approximates the combined count in f64 arithmetic.
    #[must_use]
    pub fn bound(&self) -> f64 {
        // Each count fits u64, but their combined addition count may not.
        let terms = u128::from(self.partial_len.saturating_sub(1))
            + u128::from(self.partials.saturating_sub(1));
        terms as f64 * self.unit_roundoff * self.sum_abs
    }
}

/// Owned post-call tensor snapshot in physical backing-array order.
///
/// Shape and element count are kept independently: a view's full backing can exceed its logical
/// shape. Offset, strides and element type are not recorded or validated by this structure.
#[derive(Debug, Clone, PartialEq)]
pub struct TracedTensor {
    /// The tensor's slot: `arg<N>` for the call's `N`th argument (zero-based,
    /// as written at the call site), or `return` for the returned tensor.
    pub slot: String,
    /// Parameter/return classification; not proof that any particular read or write occurred.
    pub role: TraceRole,
    /// The tensor's logical shape.
    pub shape: Vec<i64>,
    /// Captured elements in backing-array order, possibly empty for an empty backing.
    pub elements: Vec<TraceElement>,
    /// Optional producer-supplied reduction allowance; `None` uses only fixed float tolerance.
    ///
    /// Comparison consults the reference tensor's value and ignores the device tensor's value.
    pub reduction: Option<ReductionExtent>,
}

/// One completed interpreter/dispatch call selected for capture by the runner.
///
/// All tensor arguments are sampled after the call, followed by a directly returned tensor.
/// Tensors nested inside tuples or other composites are not recursively captured. Metadata is
/// descriptive: [`compare_traces`] aligns records by slice position and entry name, not IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelTraceRecord {
    /// One-based source-level kernel-call number in the run. A call the
    /// device expands into several launches is still one call.
    pub index: usize,
    /// Raw program-local MIR function ID; not a cross-program identity or a comparison key.
    pub function: u32,
    /// Kernel entry name from the program/interner, used to align corresponding calls.
    pub entry: String,
    /// Optional count of physical stages supplied by the dispatcher for a multi-stage call.
    ///
    /// `None` on the interpreted route or when no count was supplied. Used only for divergence
    /// reporting; stage counts do not have to match for traces to agree.
    pub physical_stages: Option<u32>,
    /// Direct tensor arguments in call order, then a direct tensor return; empty if none exist.
    pub tensors: Vec<TracedTensor>,
    /// Direct `Float`, `Int`, `UInt` or `Bool` return, as selected by [`traced_result`].
    ///
    /// `None` includes unit, a tensor return (stored in `tensors`), arbitrary-precision integers,
    /// decimals, text and composites. Absence does not establish that the call returned unit.
    pub result: Option<TraceElement>,
}

/// Kernel-call records in capture order; an empty vector means no calls were captured.
///
/// This alias does not enforce the runner's one-based contiguous record numbering.
pub type KernelTrace = Vec<KernelTraceRecord>;

/// Capture a tensor's backing array as traced elements.
///
/// Copies `slot`, `role` and the logical shape, but reads the entire physical backing, ignoring
/// view strides and offset. It does not validate a dispatcher's view restrictions or require
/// the shape's element product to equal the backing length. `reduction` starts as `None`.
///
/// A device-resident backing is made host-current before reading; this can download data and
/// surface device faults, changing transfer counts and observation timing. Each available
/// backing value is converted independently; an index for which `get` returns `None` is omitted.
///
/// # Errors
///
/// Returns the retained residency error if host synchronization fails, or a default-span
/// `kernel trace: device download failed` error if no residency error was retained. No partial
/// snapshot is returned on that path.
pub fn traced_tensor(
    slot: &str,
    role: TraceRole,
    tensor: &TensorValue,
) -> Result<TracedTensor, RunnerError> {
    let count = tensor.data.len();
    if !tensor.make_host_current(0..count) {
        return Err(tensor.host_read_error(|| {
            RunnerError::internal(Span::default(), "kernel trace: device download failed")
        }));
    }
    let elements = (0..count)
        .filter_map(|index| tensor.data.get(index))
        .map(trace_value)
        .collect();
    Ok(TracedTensor {
        slot: slot.to_owned(),
        role,
        shape: tensor.shape.clone(),
        elements,
        reduction: None,
    })
}

/// Erase carrier distinctions not needed by the trace's numeric comparison rules.
///
/// Signed integers preserve their bit pattern, not their numeric conversion to `u64`; all
/// carriers outside the explicitly supported numeric/bool cases fall back to debug text.
fn trace_value(value: Value) -> TraceElement {
    match value {
        Value::Float(value) => TraceElement::Float(value),
        Value::Int(value) => TraceElement::Exact(u64::from_le_bytes(value.to_le_bytes())),
        Value::UInt(value) => TraceElement::Exact(value),
        Value::Bool(value) => TraceElement::Exact(u64::from(value)),
        other => TraceElement::Text(format!("{other:?}")),
    }
}

/// Capture a direct `Float`, `Int`, `UInt` or `Bool` return as an owned element.
///
/// `None` means this scalar capture does not support the value, including `Magnus`, decimals,
/// unit, text, tensors and composites. The runner captures a direct tensor return separately;
/// this helper performs no recursive traversal or host synchronization.
#[must_use]
pub fn traced_result(value: &Value) -> Option<TraceElement> {
    match value {
        Value::Float(_) | Value::Int(_) | Value::UInt(_) | Value::Bool(_) => {
            Some(trace_value(value.clone()))
        }
        _ => None,
    }
}

/// Read optional stage metadata immediately after dispatch without retaining a mutable borrow.
///
/// A busy hook silently yields `None`, just like a dispatcher supplying no count. This is
/// advisory trace metadata, so the probe does not turn a completed call into a runner error.
pub(crate) fn last_call_stages(hook: &kernel_dispatch::ResidencyHook) -> Option<u32> {
    hook.try_borrow_mut()
        .ok()
        .and_then(|mut dispatcher| dispatcher.last_call_stages())
}

/// Classification of two captured elements under bit/text identity and float tolerance.
///
/// Classifications concern the captured representation, not erased source types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementMatch {
    /// Same variant and equal float bits, exact bits or text; no tolerance was needed.
    Identical,
    /// Float patterns that differ but pass tolerance/reduction allowance, or two differing NaNs.
    ///
    /// Signed zeros with different bits also conform. This is deliberately not identity.
    Conforming,
    /// Different variants or values outside the comparison's acceptance rules.
    Differs,
}

/// Relate a device element to the reference element.
///
/// Same-bit floats are identical, including same-bit NaNs/infinities. Differing NaN patterns
/// conform when both values are NaN; any other pair containing a nonfinite value differs.
/// Finite differing values conform within `FLOAT_ATOL + FLOAT_RTOL * |reference|`, or the
/// supplied reduction allowance if larger. Different signed-zero patterns therefore conform.
///
/// `reduction` describes the reference tensor; `None` uses only fixed tolerance. Its premises
/// are a producer obligation, not checked here. Exact patterns and text must match within the
/// same variant; different variants always differ. No runtime values or source types are read.
#[must_use]
pub fn match_elements(
    reference: &TraceElement,
    device: &TraceElement,
    reduction: Option<&ReductionExtent>,
) -> ElementMatch {
    match (reference, device) {
        (TraceElement::Float(want), TraceElement::Float(got)) => {
            if want.to_bits() == got.to_bits() {
                return ElementMatch::Identical;
            }
            if want.is_nan() && got.is_nan() {
                return ElementMatch::Conforming;
            }
            if !want.is_finite() || !got.is_finite() {
                return ElementMatch::Differs;
            }
            let tolerance = FLOAT_ATOL + FLOAT_RTOL * want.abs();
            let allowed = reduction.map_or(tolerance, |extent| tolerance.max(extent.bound()));
            if (want - got).abs() <= allowed {
                ElementMatch::Conforming
            } else {
                ElementMatch::Differs
            }
        }
        (TraceElement::Exact(want), TraceElement::Exact(got)) if want == got => {
            ElementMatch::Identical
        }
        (TraceElement::Text(want), TraceElement::Text(got)) if want == got => {
            ElementMatch::Identical
        }
        _ => ElementMatch::Differs,
    }
}

/// What differed at the first divergence.
#[derive(Debug, Clone, PartialEq)]
pub enum DivergenceDetail {
    /// Common call prefix agreed, but one trace has an additional record.
    CallCount {
        /// Calls in the reference trace.
        reference: usize,
        /// Calls in the device trace.
        device: usize,
    },
    /// Entry names differ at the same slice position, before comparing that call's values.
    Entry {
        /// The reference run's kernel.
        reference: String,
        /// The device run's kernel.
        device: String,
    },
    /// Tensor count, slot, role, shape or backing length differs, or only one scalar was captured.
    ///
    /// The string describes the first layout check that failed; it is report text, not a
    /// structured diagnostic code.
    Layout(String),
    /// The call's scalar return differs beyond the identical / conforming
    /// rules.
    Return {
        /// The reference value.
        reference: TraceElement,
        /// The device value.
        device: TraceElement,
    },
    /// One element differs beyond the identical / conforming rules.
    Element {
        /// The tensor's slot.
        slot: String,
        /// The tensor's logical shape.
        shape: Vec<i64>,
        /// The backing-array index of the element.
        element: usize,
        /// The reference value.
        reference: TraceElement,
        /// The device value.
        device: TraceElement,
    },
}

/// First nonconforming observation or alignment failure, owned independently of both traces.
#[derive(Debug, Clone, PartialEq)]
pub struct Divergence {
    /// One-based position in the compared slices, independent of `KernelTraceRecord::index`.
    pub call: usize,
    /// Optional stage metadata from the device record, or `None` if no count was available.
    pub physical_stages: Option<u32>,
    /// The kernel entry name (the reference's, or the one present).
    pub entry: String,
    /// What differed.
    pub detail: DivergenceDetail,
}

/// Comparison verdict and prefix counters, stopping at the first divergence.
///
/// Empty traces agree identically. Manually constructed values are not checked for counter or
/// divergence consistency.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// Positions visited, including a divergent position even if one trace has no call there.
    ///
    /// Zero when both traces are empty; not necessarily the number of fully compared records.
    pub calls_compared: usize,
    /// Conforming float observations before divergence, including scalar returns and differing
    /// NaN/zero patterns. Counts can include a partially compared divergent call.
    pub conforming_elements: usize,
    /// The first divergence, or `None` when the traces agree.
    pub divergence: Option<Divergence>,
}

impl Comparison {
    /// Whether captured observations agree with no divergence or merely conforming float pairs.
    ///
    /// Empty traces satisfy this. Ignored metadata and erased value kinds are not part of the
    /// identity claim; this tests the two verdict fields rather than reexamining any trace.
    #[must_use]
    pub fn is_identical(&self) -> bool {
        self.divergence.is_none() && self.conforming_elements == 0
    }

    /// Allocate one report line: `IDENTICAL`, `CONFORMING` or `DIVERGENT` with the first mismatch.
    ///
    /// This does not print or emit a diagnostic; conforming counts include scalar returns.
    #[must_use]
    pub fn report(&self) -> String {
        match &self.divergence {
            Some(divergence) => format!("DIVERGENT: {divergence}"),
            None if self.conforming_elements == 0 => {
                format!(
                    "IDENTICAL: {} kernel calls, no divergence",
                    self.calls_compared
                )
            }
            None => format!(
                "CONFORMING: {} kernel calls, {} elements differ within tolerance, no divergence",
                self.calls_compared, self.conforming_elements
            ),
        }
    }
}

impl fmt::Display for TraceElement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Float(value) => write!(f, "{value:?} (0x{:016x})", value.to_bits()),
            Self::Exact(bits) => write!(f, "{bits} (0x{bits:x})"),
            Self::Text(text) => f.write_str(text),
        }
    }
}

impl fmt::Display for Divergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kernel call {} `{}`", self.call, self.entry)?;
        if let Some(stages) = self.physical_stages {
            write!(f, " ({stages} physical stages)")?;
        }
        match &self.detail {
            DivergenceDetail::CallCount { reference, device } => {
                write!(
                    f,
                    ": reference ran {reference} kernel calls, device ran {device}"
                )
            }
            DivergenceDetail::Entry { reference, device } => {
                write!(f, ": reference ran `{reference}`, device ran `{device}`")
            }
            DivergenceDetail::Layout(message) => write!(f, ": {message}"),
            DivergenceDetail::Return { reference, device } => {
                write!(f, ": return value: reference {reference}, device {device}")
            }
            DivergenceDetail::Element {
                slot,
                shape,
                element,
                reference,
                device,
            } => write!(
                f,
                ": slot {slot} element {element}{}: reference {reference}, device {device}",
                coordinates(shape, *element)
            ),
        }
    }
}

/// Format ` at [i, j]` by treating a backing index as row-major logical coordinates.
///
/// Returns an empty suffix for invalid/zero extents or an index beyond the shape. Empty shape
/// with index zero yields ` at []`. Strides and offsets are unavailable in the snapshot, so
/// these coordinates are descriptive only and need not locate an element of a strided view.
fn coordinates(shape: &[i64], element: usize) -> String {
    let mut remaining = element;
    let mut at = vec![0_usize; shape.len()];
    for (axis, extent) in shape.iter().enumerate().rev() {
        let Ok(extent) = usize::try_from(*extent) else {
            return String::new();
        };
        if extent == 0 {
            return String::new();
        }
        at[axis] = remaining % extent;
        remaining /= extent;
    }
    if remaining != 0 {
        return String::new();
    }
    let text = at
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!(" at [{text}]")
}

/// Walk `reference` and `device` in launch order and report the first kernel
/// call and element whose values differ beyond the identical / conforming
/// rules.
///
/// Records align by slice position; recorded `index`, `function` and `physical_stages` do not
/// affect agreement. For each pair, entry name is checked before tensor count, then each tensor's
/// slot/role, shape/length and elements in order, then the scalar return. An earlier tensor's
/// element mismatch takes precedence over a later tensor's layout mismatch. Extra calls are checked
/// only after the common prefix agrees; the missing position counts as visited.
///
/// Floats that differ but conform are counted, including scalar returns. Tensor matching uses
/// only the reference's reduction metadata; scalar matching uses no reduction allowance. Text
/// and exact patterns must match exactly. No shape-product, numbering, type or reduction-metadata
/// validation is performed. Empty traces produce an identical comparison with zero calls.
#[must_use]
pub fn compare_traces(reference: &[KernelTraceRecord], device: &[KernelTraceRecord]) -> Comparison {
    let mut conforming_elements = 0;
    for (position, (want, got)) in reference.iter().zip(device).enumerate() {
        let call = position + 1;
        let detail = if want.entry == got.entry {
            compare_record(want, got, &mut conforming_elements)
        } else {
            Some(DivergenceDetail::Entry {
                reference: want.entry.clone(),
                device: got.entry.clone(),
            })
        };
        if let Some(detail) = detail {
            return Comparison {
                calls_compared: call,
                conforming_elements,
                divergence: Some(Divergence {
                    call,
                    physical_stages: got.physical_stages,
                    entry: want.entry.clone(),
                    detail,
                }),
            };
        }
    }
    // Delay count mismatch until the common prefix has passed: an earlier value/entry mismatch
    // is more precise than merely reporting that one run eventually made an extra call.
    let compared = reference.len().min(device.len());
    let divergence = (reference.len() != device.len()).then(|| {
        let extra = if reference.len() > device.len() {
            &reference[compared]
        } else {
            &device[compared]
        };
        Divergence {
            call: compared + 1,
            physical_stages: device
                .get(compared)
                .and_then(|record| record.physical_stages),
            entry: extra.entry.clone(),
            detail: DivergenceDetail::CallCount {
                reference: reference.len(),
                device: device.len(),
            },
        }
    });
    Comparison {
        calls_compared: if divergence.is_some() {
            compared + 1
        } else {
            compared
        },
        conforming_elements,
        divergence,
    }
}

/// Compare one aligned call in deterministic tensor order, then its direct scalar return.
///
/// Update the shared conforming counter as observations pass; counts are retained even when a
/// later observation in this record diverges. Device reduction metadata is deliberately ignored.
fn compare_record(
    want: &KernelTraceRecord,
    got: &KernelTraceRecord,
    conforming: &mut usize,
) -> Option<DivergenceDetail> {
    if want.tensors.len() != got.tensors.len() {
        return Some(DivergenceDetail::Layout(format!(
            "reference traced {} tensors, device traced {}",
            want.tensors.len(),
            got.tensors.len()
        )));
    }
    for (want, got) in want.tensors.iter().zip(&got.tensors) {
        if want.slot != got.slot || want.role != got.role {
            return Some(DivergenceDetail::Layout(format!(
                "slot {} ({:?}) against slot {} ({:?})",
                want.slot, want.role, got.slot, got.role
            )));
        }
        if want.shape != got.shape || want.elements.len() != got.elements.len() {
            return Some(DivergenceDetail::Layout(format!(
                "slot {}: reference shape {:?} with {} elements, device shape {:?} with {}",
                want.slot,
                want.shape,
                want.elements.len(),
                got.shape,
                got.elements.len()
            )));
        }
        // Only the reference can authorize a wider reduction allowance; the candidate result
        // cannot make itself conform by declaring a more permissive partition.
        for (element, (r, d)) in want.elements.iter().zip(&got.elements).enumerate() {
            match match_elements(r, d, want.reduction.as_ref()) {
                ElementMatch::Identical => {}
                ElementMatch::Conforming => *conforming += 1,
                ElementMatch::Differs => {
                    return Some(DivergenceDetail::Element {
                        slot: want.slot.clone(),
                        shape: want.shape.clone(),
                        element,
                        reference: r.clone(),
                        device: d.clone(),
                    });
                }
            }
        }
    }
    compare_result(want, got, conforming)
}

/// Compare the scalar returns of one call: a float is identical, conforming
/// or divergent by the same rules as a tensor element; an integer, bool or
/// bit pattern must match exactly.
fn compare_result(
    want: &KernelTraceRecord,
    got: &KernelTraceRecord,
    conforming: &mut usize,
) -> Option<DivergenceDetail> {
    match (&want.result, &got.result) {
        (None, None) => None,
        (Some(reference), Some(device)) => match match_elements(reference, device, None) {
            ElementMatch::Identical => None,
            ElementMatch::Conforming => {
                *conforming += 1;
                None
            }
            ElementMatch::Differs => Some(DivergenceDetail::Return {
                reference: reference.clone(),
                device: device.clone(),
            }),
        },
        (Some(_), None) => Some(DivergenceDetail::Layout(
            "reference returned a scalar, device returned none".to_owned(),
        )),
        (None, Some(_)) => Some(DivergenceDetail::Layout(
            "reference returned no scalar, device returned one".to_owned(),
        )),
    }
}
