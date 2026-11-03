//! Structural admission of explicit executor-plan v2 runtime-binding facts.
//!
//! Borrows a decoded payload and the companion program's kernel count; returns success or
//! the first `ExecutorPlanAdmissionError`, without mutating either input. The version-aware
//! entry point checks the outer section version before the payload ABI version. Selection
//! count/order, allocation identities, view bounds, and launch ranges are then checked in
//! that order. Arithmetic uses checked `u64` operations and fails closed on overflow.
//!
//! Success proves only these structural checks. It does not validate selection bodies,
//! constant-source type strings, backend support, actual invocation values, or initialization.
//! Dtype widths are resolved only for allocations referenced by views; launch ranges are
//! bounded by allocation capacity but are not matched to declared views. The legacy static
//! helper checks only its carrier version. Static selection-field admission is separate in
//! `schema/admit.rs`; wire records and conversions live in `schema/executor_plan.rs`, and
//! `schema/device.rs` owns the outer carriers. These helpers allocate local lookup tables,
//! return errors rather than emit diagnostics, and perform no I/O or device execution.

use super::executor_plan::{
    WireAllocationFact, WireExecutorPlanSource, WireExecutorPlanV2, WireRuntimeSource,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// First structural failure found while admitting an executor-plan carrier or payload.
///
/// Version errors precede interpretation of payload fields. Otherwise the check order is
/// selection shape, allocation facts, views, then launch bindings. `Display` renders a
/// human-readable message; callers can match variants and fields for structured diagnostics.
/// No error value represents a partially admitted payload or authorizes execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorPlanAdmissionError {
    /// The producer payload version is not the v2 version understood here.
    UnsupportedVersion {
        /// Version carried by the payload.
        actual: u16,
        /// Version this helper accepts.
        expected: u16,
    },
    /// The outer FMIR executor-plan section version is stale or skewed.
    UnsupportedSectionVersion {
        /// Version carried by the outer section.
        actual: u32,
        /// Version this helper accepts.
        expected: u32,
    },
    /// Selection count/order or a launch binding's kernel index contradicts the supplied kernel
    /// count.
    SelectionShape {
        /// Focused shape diagnostic.
        detail: String,
    },
    /// A runtime source is not one of the four typed invocation-state fields.
    UnknownRuntimeSource {
        /// The unknown source spelling carried by the payload.
        source: String,
    },
    /// A checked span calculation overflowed `u64`.
    ArithmeticOverflow {
        /// The span component whose checked operation overflowed.
        field: &'static str,
    },
    /// A structurally inconsistent fact, such as a duplicate ID, unknown allocation, or
    /// out-of-bounds span.
    ///
    /// Also used when no launch binding carries a tagged runtime source.
    InvalidFact {
        /// Focused fact diagnostic.
        detail: String,
    },
    /// A view's allocation dtype has no supported scalar byte width.
    ///
    /// Dtypes of allocations not referenced by a view are not resolved by this check.
    UnknownDtype {
        /// The unknown dtype spelling carried by the payload.
        dtype: String,
    },
}

impl fmt::Display for ExecutorPlanAdmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion { actual, expected } => write!(
                formatter,
                "unsupported executor-plan v2 payload version {actual}; expected {expected}"
            ),
            Self::UnsupportedSectionVersion { actual, expected } => write!(
                formatter,
                "unsupported executor-plan v2 section version {actual}; expected {expected}"
            ),
            Self::SelectionShape { detail } => {
                write!(formatter, "invalid executor-plan shape: {detail}")
            }
            Self::UnknownRuntimeSource { source } => {
                write!(formatter, "unknown executor-plan runtime source `{source}`")
            }
            Self::ArithmeticOverflow { field } => {
                write!(
                    formatter,
                    "executor-plan arithmetic overflow while checking {field}"
                )
            }
            Self::InvalidFact { detail } => {
                write!(formatter, "invalid executor-plan fact: {detail}")
            }
            Self::UnknownDtype { dtype } => {
                write!(formatter, "unknown executor-plan dtype `{dtype}`")
            }
        }
    }
}

impl std::error::Error for ExecutorPlanAdmissionError {}

/// Check a v2 payload against the kernel count of its companion device program.
///
/// The caller must supply the correct program's count; this helper has no program with
/// which to verify identity, signatures, or binding-slot existence. The payload version is
/// checked first, then exactly one ordered selection per kernel, unique nonzero allocation
/// IDs, positive capacities, consistent lifetimes, bounded views, and unique bounded launch slots.
/// At least one launch binding must carry a known runtime source, so a zero-kernel payload
/// cannot pass. Empty views and unreferenced allocations are otherwise allowed.
///
/// View dtypes are case-sensitive `F16`/`BF16` (2 bytes) or `F32`/`U32`/`I32` (4 bytes).
/// Only allocations used by views receive this dtype check. Launch ranges are checked
/// against capacity, not against view declarations or dtype alignment. Selection contents
/// beyond index/count, constant source types/bits, and runtime field values are not checked.
/// Success is not a backend capability or semantic-validation token.
///
/// # Errors
///
/// Returns the first [`ExecutorPlanAdmissionError`] for payload-version skew, selection
/// shape, malformed or duplicate facts, unknown view dtype or runtime source, overflow,
/// out-of-capacity spans, or absence of a runtime source. No diagnostics or I/O are emitted.
pub fn admit_executor_plan_v2(
    payload: &WireExecutorPlanV2,
    kernel_count: usize,
) -> Result<(), ExecutorPlanAdmissionError> {
    if payload.abi_version != super::executor_plan::EXECUTOR_PLAN_V2_VERSION {
        return Err(ExecutorPlanAdmissionError::UnsupportedVersion {
            actual: payload.abi_version,
            expected: super::executor_plan::EXECUTOR_PLAN_V2_VERSION,
        });
    }
    if payload.selections.len() != kernel_count {
        return Err(ExecutorPlanAdmissionError::SelectionShape {
            detail: format!(
                "selection count {} does not match kernel count {kernel_count}",
                payload.selections.len()
            ),
        });
    }
    for (position, selection) in payload.selections.iter().enumerate() {
        if usize::try_from(selection.kernel_index).ok() != Some(position) {
            return Err(ExecutorPlanAdmissionError::SelectionShape {
                detail: format!(
                    "selection index {} is not the ordered kernel index {position}",
                    selection.kernel_index
                ),
            });
        }
    }

    // Establish the ID lookup before following any view or binding reference. This also fixes
    // which failure is reported when malformed identities and out-of-range spans coexist.
    let allocations = admit_allocations(&payload.allocations)?;
    admit_views(payload, &allocations)?;
    admit_launch_bindings(payload, &allocations, kernel_count)?;
    Ok(())
}

/// Check an outer runtime-binding section version before admitting its v2 payload.
///
/// Pass the version actually carried by the decoded section and its companion program's
/// kernel count. A matching outer version does not excuse payload ABI skew. This wrapper
/// borrows its inputs and has the same structural limits as [`admit_executor_plan_v2`].
///
/// # Errors
///
/// Returns `ExecutorPlanAdmissionError::UnsupportedSectionVersion` before inspecting the
/// payload when the outer version differs from `EXECUTOR_PLAN_SECTION_V2_VERSION`.
/// Otherwise returns the first failure from [`admit_executor_plan_v2`].
pub fn admit_executor_plan_section_v2_with_version(
    section_version: u32,
    payload: &WireExecutorPlanV2,
    kernel_count: usize,
) -> Result<(), ExecutorPlanAdmissionError> {
    if section_version != super::executor_plan::EXECUTOR_PLAN_SECTION_V2_VERSION {
        return Err(ExecutorPlanAdmissionError::UnsupportedSectionVersion {
            actual: section_version,
            expected: super::executor_plan::EXECUTOR_PLAN_SECTION_V2_VERSION,
        });
    }
    admit_executor_plan_v2(payload, kernel_count)
}

/// Admit a payload assuming the caller already established the current outer section version.
///
/// This convenience wrapper supplies `EXECUTOR_PLAN_SECTION_V2_VERSION` itself; it cannot
/// check a version from a delivered carrier. Use [`admit_executor_plan_section_v2_with_version`]
/// when admitting a decoded section. Kernel count and all payload checks are unchanged.
///
/// # Errors
///
/// Returns the same payload errors as [`admit_executor_plan_v2`]. The outer-version error
/// cannot occur through this wrapper because no delivered section version is supplied.
pub fn admit_executor_plan_section_v2(
    payload: &WireExecutorPlanV2,
    kernel_count: usize,
) -> Result<(), ExecutorPlanAdmissionError> {
    admit_executor_plan_section_v2_with_version(
        super::executor_plan::EXECUTOR_PLAN_SECTION_V2_VERSION,
        payload,
        kernel_count,
    )
}

/// Check only the version of a previously serialized static executor-plan carrier.
///
/// Requires `LEGACY_EXECUTOR_PLAN_SECTION_VERSION`. It does not inspect `plans`, check their
/// count/order, or run the static selection-field gate in `schema/admit.rs`. Its success
/// therefore does not admit a full device section. Static records have no runtime-source
/// fields, and their scalar bits are not reinterpreted as invocation cursors.
///
/// # Errors
///
/// Returns `ExecutorPlanAdmissionError::UnsupportedSectionVersion` for any other carrier
/// version; matching-version contents are not otherwise examined.
pub fn admit_legacy_static_executor_plan_section(
    section: &super::device::FmirExecutorPlanSection,
) -> Result<(), ExecutorPlanAdmissionError> {
    if section.v != super::device::LEGACY_EXECUTOR_PLAN_SECTION_VERSION {
        return Err(ExecutorPlanAdmissionError::UnsupportedSectionVersion {
            actual: section.v,
            expected: super::device::LEGACY_EXECUTOR_PLAN_SECTION_VERSION,
        });
    }
    Ok(())
}

/// Build an allocation-ID lookup after identity, capacity, and repeated-lifetime checks.
///
/// The map borrows the payload and is discarded on error. The current implementation does not
/// resolve dtypes here: only a nonempty spelling is required.
fn admit_allocations(
    facts: &[WireAllocationFact],
) -> Result<BTreeMap<u32, &WireAllocationFact>, ExecutorPlanAdmissionError> {
    let mut allocations = BTreeMap::new();
    for allocation in facts {
        let id = allocation.buffer.id;
        if id == 0 || allocations.insert(id, allocation).is_some() {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!("allocation id {id} is zero or duplicated"),
            });
        }
        if allocation.capacity_bytes == 0
            || allocation.dtype.is_empty()
            || allocation.buffer.name.is_empty()
        {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!("allocation {id} has an incomplete static fact"),
            });
        }
        if allocation.lifetime != allocation.buffer.lifetime {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!("allocation {id} repeats a conflicting lifetime"),
            });
        }
    }
    Ok(allocations)
}

/// Reject duplicate range keys and dangling allocation references before checking each view.
///
/// The duplicate key is exactly `(allocation, static_base, maximum_span)`; dimensions and
/// strides are not part of it. Distinct ranges may overlap without being rejected.
fn admit_views(
    payload: &WireExecutorPlanV2,
    allocations: &BTreeMap<u32, &WireAllocationFact>,
) -> Result<(), ExecutorPlanAdmissionError> {
    let mut view_keys = BTreeSet::new();
    for view in &payload.views {
        if !view_keys.insert((view.allocation, view.static_base, view.maximum_span)) {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!("allocation {} repeats an identical view", view.allocation),
            });
        }
        let Some(allocation) = allocations.get(&view.allocation) else {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!("view refers to unknown allocation {}", view.allocation),
            });
        };
        validate_view(view, allocation)?;
    }
    Ok(())
}

/// Prove a positive-rank strided view fits its declared span and allocation capacity.
///
/// The base is in elements and the declared span is in bytes. Resolve dtype width before
/// combining them so neither an element count nor a byte span can masquerade as capacity.
/// All multiplication and addition that could overflow use checked operations.
fn validate_view(
    view: &super::executor_plan::WireViewFact,
    allocation: &WireAllocationFact,
) -> Result<(), ExecutorPlanAdmissionError> {
    if view.logical_dims.is_empty()
        || view.logical_dims.len() != view.strides.len()
        || view.logical_dims.contains(&0)
        || view.strides.contains(&0)
        || view.maximum_span == 0
    {
        return Err(ExecutorPlanAdmissionError::InvalidFact {
            detail: format!("allocation {} has an invalid view shape", view.allocation),
        });
    }
    let dtype_width = dtype_width(&allocation.dtype)?;
    // A product of dimensions would undercount a gapped view. The highest addressed element,
    // including its own width, determines the minimum span that the declaration must cover.
    let required_elements = checked_view_elements(&view.logical_dims, &view.strides)?;
    let required_span = required_elements.checked_mul(dtype_width).ok_or(
        ExecutorPlanAdmissionError::ArithmeticOverflow {
            field: "view element count * dtype width",
        },
    )?;
    if view.maximum_span < required_span {
        return Err(ExecutorPlanAdmissionError::InvalidFact {
            detail: format!(
                "view maximum span {} is smaller than required span {required_span}",
                view.maximum_span
            ),
        });
    }
    let base_bytes = view.static_base.checked_mul(dtype_width).ok_or(
        ExecutorPlanAdmissionError::ArithmeticOverflow {
            field: "view static_base * dtype width",
        },
    )?;
    let end = base_bytes.checked_add(view.maximum_span).ok_or(
        ExecutorPlanAdmissionError::ArithmeticOverflow {
            field: "view base + maximum span",
        },
    )?;
    if end > allocation.capacity_bytes {
        return Err(ExecutorPlanAdmissionError::InvalidFact {
            detail: format!(
                "view end {end} exceeds allocation capacity {}",
                allocation.capacity_bytes
            ),
        });
    }
    Ok(())
}

/// Compute `1 + sum((dim - 1) * stride)`, the addressed span in elements, not the shape product.
///
/// The caller has already checked nonempty equal-rank vectors with positive entries. The
/// formula allows strided gaps and overlapping axes; it does not require contiguity.
fn checked_view_elements(dims: &[u64], strides: &[u64]) -> Result<u64, ExecutorPlanAdmissionError> {
    let max_element = dims
        .iter()
        .zip(strides)
        .try_fold(0u64, |acc, (dim, stride)| {
            dim.checked_sub(1)
                .and_then(|extent| extent.checked_mul(*stride))
                .and_then(|extent| acc.checked_add(extent))
        })
        .ok_or(ExecutorPlanAdmissionError::ArithmeticOverflow {
            field: "view dimension * stride",
        })?;
    max_element
        .checked_add(1)
        .ok_or(ExecutorPlanAdmissionError::ArithmeticOverflow {
            field: "view element span accumulation",
        })
}

/// Resolve case-sensitive scalar byte widths used for view range checks.
///
/// Packed or unknown spellings cannot be assigned a guessed width and return `UnknownDtype`.
fn dtype_width(dtype: &str) -> Result<u64, ExecutorPlanAdmissionError> {
    match dtype {
        "F16" | "BF16" => Ok(2),
        "F32" | "U32" | "I32" => Ok(4),
        other => Err(ExecutorPlanAdmissionError::UnknownDtype {
            dtype: other.to_owned(),
        }),
    }
}

/// Check unique kernel slots and allocation byte ranges, then require a known runtime source.
///
/// A binding need not correspond to a declared view, but its positive byte span must fit
/// the referenced allocation. Duplicate slots are rejected regardless of allocation ID.
fn admit_launch_bindings(
    payload: &WireExecutorPlanV2,
    allocations: &BTreeMap<u32, &WireAllocationFact>,
    kernel_count: usize,
) -> Result<(), ExecutorPlanAdmissionError> {
    let mut binding_keys = BTreeSet::new();
    let mut has_runtime_source = false;
    for binding in &payload.launch_bindings {
        if usize::try_from(binding.kernel_index)
            .ok()
            .is_none_or(|index| index >= kernel_count)
        {
            return Err(ExecutorPlanAdmissionError::SelectionShape {
                detail: format!(
                    "launch binding references kernel {} outside {kernel_count} selections",
                    binding.kernel_index
                ),
            });
        }
        let key = (
            binding.kernel_index,
            binding.binding.group,
            binding.binding.binding,
        );
        if !binding_keys.insert(key) {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!(
                    "launch binding repeats kernel {} slot ({}, {})",
                    binding.kernel_index, binding.binding.group, binding.binding.binding
                ),
            });
        }
        let Some(allocation) = allocations.get(&binding.handle) else {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!(
                    "launch binding refers to unknown allocation {}",
                    binding.handle
                ),
            });
        };
        if binding.view_span == 0 {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: "launch binding view span must be nonzero".to_owned(),
            });
        }
        let end = binding.byte_offset.checked_add(binding.view_span).ok_or(
            ExecutorPlanAdmissionError::ArithmeticOverflow {
                field: "launch byte_offset + view_span",
            },
        )?;
        if end > allocation.capacity_bytes {
            return Err(ExecutorPlanAdmissionError::InvalidFact {
                detail: format!(
                    "launch binding end {end} exceeds allocation capacity {}",
                    allocation.capacity_bytes
                ),
            });
        }
        admit_source(&binding.runtime_source)?;
        has_runtime_source |= matches!(
            binding.runtime_source,
            WireExecutorPlanSource::Runtime { .. }
        );
    }
    // The v2 payload is specifically a runtime-binding declaration. Purely static selections
    // must not acquire cursor semantics just by claiming the newer ABI version.
    if !has_runtime_source {
        return Err(ExecutorPlanAdmissionError::InvalidFact {
            detail: "v2 payload carries no tagged runtime source".to_owned(),
        });
    }
    Ok(())
}

/// Validate only tagged runtime names; constant type strings and bit patterns pass unchanged.
fn admit_source(source: &WireExecutorPlanSource) -> Result<(), ExecutorPlanAdmissionError> {
    if let WireExecutorPlanSource::Runtime { source } = source {
        admit_runtime_source(source)?;
    }
    Ok(())
}

/// Refuse the explicitly unknown source variant rather than substituting a known cursor.
fn admit_runtime_source(source: &WireRuntimeSource) -> Result<(), ExecutorPlanAdmissionError> {
    if let WireRuntimeSource::Unknown(source) = source {
        return Err(ExecutorPlanAdmissionError::UnknownRuntimeSource {
            source: source.clone(),
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "executor_plan_admission_test.rs"]
mod tests;
