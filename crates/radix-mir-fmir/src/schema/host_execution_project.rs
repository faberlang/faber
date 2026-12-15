//! Projection from an admitted FMIR device section to the physical
//! execution packet — and its typed gap.
//!
//! A host execution packet may be produced only from admitted physical
//! allocation, view, and runtime-window facts. The current FMIR device
//! section does not carry that plan, so the entry point here verifies every
//! source fact it can verify — device-section admission, artifact
//! declaration, selection agreement, final entry resolution — and then
//! fails closed with a typed [`HostExecutionProjectionError`] naming the
//! missing physical fact. It never derives allocation bytes, alignment, or
//! physical identity from semantic `WireDeviceProgram` fields: guessing a
//! physical plan from semantic facts would turn a producer-side defect into
//! a silent misbinding at launch time, on either side of the boundary.

use std::{error::Error, fmt};

use super::{
    FmirDeviceArtifact, FmirDeviceSection, FmirDeviceSelection, WireHostExecutionEnvelopeV1,
    admit_device_section,
};

/// A typed failure to reduce an admitted device program to the complete
/// physical facts required by the v1 execution packet. Each variant names
/// one missing or contradictory source fact; none of them carries a
/// partially built packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostExecutionProjectionError {
    /// The source device section failed its existing complete FMIR admission.
    DeviceAdmission {
        /// The source admission failure rendered by its owning schema.
        detail: String,
    },
    /// The caller supplied an artifact not declared by the admitted section.
    ArtifactNotDeclared,
    /// The supplied artifact disagrees with an explicit device selection.
    ArtifactSelectionMismatch {
        /// The explicitly selected backend.
        selection: String,
        /// The backend declared by the supplied artifact.
        artifact_backend: String,
    },
    /// A used logical entry has no final entry in the selected artifact.
    MissingArtifactEntry {
        /// The logical entry that requires a final artifact symbol.
        entry: String,
    },
    /// A logical entry maps to more than one final artifact symbol.
    AmbiguousArtifactEntry {
        /// The logical entry with conflicting final symbols.
        entry: String,
    },
    /// The admitted source contains no complete physical allocation/view plan.
    MissingPhysicalFact {
        /// The missing physical fact.
        fact: &'static str,
    },
}

impl fmt::Display for HostExecutionProjectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceAdmission { detail } => {
                write!(formatter, "device section does not admit: {detail}")
            }
            Self::ArtifactNotDeclared => write!(formatter, "selected artifact is not declared"),
            Self::ArtifactSelectionMismatch {
                selection,
                artifact_backend,
            } => write!(
                formatter,
                "selected backend `{selection}` does not match artifact backend `{artifact_backend}`"
            ),
            Self::MissingArtifactEntry { entry } => {
                write!(
                    formatter,
                    "selected artifact has no final entry for `{entry}`"
                )
            }
            Self::AmbiguousArtifactEntry { entry } => {
                write!(
                    formatter,
                    "selected artifact has ambiguous final entries for `{entry}`"
                )
            }
            Self::MissingPhysicalFact { fact } => {
                write!(formatter, "required physical fact is absent: {fact}")
            }
        }
    }
}

impl Error for HostExecutionProjectionError {}

/// Projects one admitted FMIR device section and one selected target artifact
/// into the immutable physical execution packet.
///
/// The current `FmirDeviceSection` has no admitted physical allocation/view
/// plan, so after verifying source admission, target selection, and final
/// artifact entries this function always stops at the typed gap
/// ([`HostExecutionProjectionError::MissingPhysicalFact`]). That is
/// deliberate: it prevents both a semantic reconstruction on this side and a
/// fallback reconstruction on the consumer side. When the device section
/// grows a physical plan, the checks before the gap stay and the gap closes.
///
/// # Errors
/// Returns [`HostExecutionProjectionError`] when FMIR admission fails, the
/// artifact or its final entry is unavailable, or the source lacks the
/// required physical allocation/view facts. No error permits a consumer-side
/// reconstruction.
pub fn project_host_execution_v1(
    device: &FmirDeviceSection,
    artifact: &FmirDeviceArtifact,
) -> Result<WireHostExecutionEnvelopeV1, HostExecutionProjectionError> {
    admit_device_section(device).map_err(|error| {
        HostExecutionProjectionError::DeviceAdmission {
            detail: error.to_string(),
        }
    })?;
    if !device.artifacts.artifact.contains(artifact) {
        return Err(HostExecutionProjectionError::ArtifactNotDeclared);
    }
    if let Some(selection) = explicit_selection(&device.selection)
        && selection != artifact.backend.spelling()
    {
        return Err(HostExecutionProjectionError::ArtifactSelectionMismatch {
            selection,
            artifact_backend: artifact.backend.spelling(),
        });
    }
    for source_launch in &device.device_program.program.launches {
        let source_kernel = device
            .device_program
            .program
            .kernels
            .get(source_launch.kernel_index as usize)
            .ok_or(HostExecutionProjectionError::MissingPhysicalFact {
                fact: "declared launch kernel",
            })?;
        resolve_final_entry(artifact, source_kernel.function, &source_kernel.entry)?;
    }
    Err(HostExecutionProjectionError::MissingPhysicalFact {
        fact: "admitted physical allocation/view plan",
    })
}

// The selection's diagnostic spelling doubles as the comparable backend
// id; `Auto` resolves at run time and constrains nothing here.
fn explicit_selection(selection: &FmirDeviceSelection) -> Option<String> {
    match selection {
        FmirDeviceSelection::Auto => None,
        FmirDeviceSelection::Metal | FmirDeviceSelection::Cuda | FmirDeviceSelection::Amd => {
            Some(selection.spelling())
        }
        FmirDeviceSelection::Unknown(_) => Some(selection.spelling()),
    }
}

/// Resolve the final artifact symbol for one device-program kernel row.
///
/// The explicit entrypoint symbol map takes precedence when the artifact
/// carries one; its rows are keyed by the emitted logical entry name.
/// Otherwise the typed reflection resolves the symbol, and identity there
/// is the typed function id, not a name: the final entry is matched by
/// `FmirReflectedKernel::function` against the kernel's function id, so a
/// renamed entry cannot silently rebind. A missing row, an empty resolved
/// symbol, or more than one row for the same identity is an error — the
/// host must never choose between candidate symbols.
pub(super) fn resolve_final_entry(
    artifact: &FmirDeviceArtifact,
    function_id: u32,
    logical_entry: &str,
) -> Result<String, HostExecutionProjectionError> {
    if !artifact.entrypoints.is_empty() {
        let mut entries = artifact
            .entrypoints
            .iter()
            .filter(|entry| entry.entry == logical_entry)
            .map(|entry| entry.symbol.clone());
        let Some(entry) = entries.next() else {
            return Err(HostExecutionProjectionError::MissingArtifactEntry {
                entry: logical_entry.to_owned(),
            });
        };
        if entry.is_empty() {
            return Err(HostExecutionProjectionError::MissingArtifactEntry {
                entry: logical_entry.to_owned(),
            });
        }
        if entries.next().is_some() {
            return Err(HostExecutionProjectionError::AmbiguousArtifactEntry {
                entry: logical_entry.to_owned(),
            });
        }
        return Ok(entry);
    }
    let Some(reflection) = &artifact.reflection else {
        return Err(HostExecutionProjectionError::MissingArtifactEntry {
            entry: logical_entry.to_owned(),
        });
    };
    let mut entries = reflection
        .kernels
        .iter()
        .filter(|kernel| kernel.function == function_id)
        .map(|kernel| kernel.entry_name.clone());
    let Some(entry) = entries.next() else {
        return Err(HostExecutionProjectionError::MissingArtifactEntry {
            entry: logical_entry.to_owned(),
        });
    };
    if entry.is_empty() {
        return Err(HostExecutionProjectionError::MissingArtifactEntry {
            entry: logical_entry.to_owned(),
        });
    }
    if entries.next().is_some() {
        return Err(HostExecutionProjectionError::AmbiguousArtifactEntry {
            entry: logical_entry.to_owned(),
        });
    }
    Ok(entry)
}
