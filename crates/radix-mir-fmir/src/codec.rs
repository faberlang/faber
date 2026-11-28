//! In-memory TOML (`fmir-text`) and postcard (`fmir`) package-image codecs.
//!
//! Encoders accept wire structs as supplied; they do not validate versions or device
//! facts. Decoders check outer and nested versions before deserializing versioned
//! device programs, then check target and toolchain and admit any device section
//! with the schema's default compatibility table. A missing device section skips
//! device admission.
//!
//! Success preserves the image's program and companion type/interner data, but does
//! not reconstruct arenas, parse the text image's nested MIR JSON, validate CPU MIR,
//! check runtime capabilities, or rehash sources. `radix-program::mir::image` owns the
//! next loading/revalidation boundary. Errors are [`FmirImageError`] values; no files,
//! processes, diagnostics, or caller-owned data are changed here.

use crate::error::FmirImageError;
use crate::schema::{
    FMIR_TARGET_NAME, FMIR_TEXT_TARGET_NAME, FmirBinaryImageFile, FmirTextImageFile,
    PACKAGE_MIR_ARTIFACT_VERSION, admit_device_section, check_target, check_toolchain,
    check_version,
};

/// Serialize the supplied text image as pretty TOML without changing it.
///
/// Returns an owned string; it neither admits the image nor parses `program.json`.
/// The producer must supply coherent arenas, supported versions/tags, and valid device
/// metadata if a later decode is expected to succeed. No file is written.
///
/// # Errors
///
/// Returns [`FmirImageError::Parse`] if TOML serialization rejects a field value or
/// shape. This variant is also used for encoding failures, not only parsing failures.
pub fn encode_text_image(image: &FmirTextImageFile) -> Result<String, FmirImageError> {
    toml::to_string_pretty(image).map_err(|error| FmirImageError::Parse(error.to_string()))
}

/// Serialize the supplied binary image to an owned postcard byte vector.
///
/// Field order is the binary layout, including the leading version varint. This does
/// not admit the image, recompute digests, or validate MIR; the producer must establish
/// those facts separately. The borrowed image is unchanged and no file is written.
///
/// # Errors
///
/// Returns [`FmirImageError::Parse`] on postcard serialization failure.
pub fn encode_binary_image(image: &FmirBinaryImageFile) -> Result<Vec<u8>, FmirImageError> {
    postcard::to_allocvec(image).map_err(|error| FmirImageError::Parse(error.to_string()))
}

/// Parse TOML and admit the outer image and any present device section.
///
/// `expected_toolchain` is compared exactly with the recorded `faber_cli_version`;
/// it is chosen by the caller, not inferred from this crate's version. Outer and
/// nested versions are checked before full schema deserialization, followed by
/// the `fmir-text` tag, toolchain, and default-table device admission.
///
/// Returns owned wire data, retaining the nested MIR JSON as an unparsed string.
/// No CPU MIR validation, arena reconstruction, source I/O, or execution occurs.
///
/// # Errors
///
/// Returns [`FmirImageError::Parse`] on TOML/schema failure, then the first outer
/// version/target/toolchain or device-admission error. No partial image is returned.
pub fn decode_text_image(
    text: &str,
    expected_toolchain: &str,
) -> Result<FmirTextImageFile, FmirImageError> {
    // Admit the version before requiring fields introduced by this generation.
    // An actual v9 image lacks device_mode and must report the version break.
    #[derive(serde::Deserialize)]
    struct VersionHeader {
        version: u32,
    }
    let header: VersionHeader =
        toml::from_str(text).map_err(|error| FmirImageError::Parse(error.to_string()))?;
    check_version(header.version)?;
    // Inspect the nested version without interpreting its versioned program.
    let value: toml::Value =
        toml::from_str(text).map_err(|error| FmirImageError::Parse(error.to_string()))?;
    if let Some(version) = value
        .get("device")
        .and_then(|d| d.get("device_program"))
        .and_then(|p| p.get("v"))
        .and_then(toml::Value::as_integer)
        .and_then(|v| u32::try_from(v).ok())
    {
        check_device_program_version(version)?;
    }
    let image: FmirTextImageFile =
        toml::from_str(text).map_err(|error| FmirImageError::Parse(error.to_string()))?;
    check_target(&image.target, FMIR_TEXT_TARGET_NAME)?;
    check_toolchain(&image.toolchain.faber_cli_version, expected_toolchain)?;
    if let Some(device) = &image.device {
        admit_device_section(device)?;
    }
    if !image.device_function_metadata.is_empty() {
        let program: radix_mir::MirProgram =
            serde_json::from_str(&image.program.json).map_err(|error| {
                FmirImageError::FunctionMetadataInvalid {
                    detail: error.to_string(),
                }
            })?;
        admit_function_metadata(
            &program,
            &image.device_function_metadata,
            image.toolchain.device_mode,
        )?;
    } else if let Ok(program) = serde_json::from_str::<radix_mir::MirProgram>(&image.program.json) {
        admit_function_metadata(
            &program,
            &image.device_function_metadata,
            image.toolchain.device_mode,
        )?;
    }
    Ok(image)
}

fn check_device_program_version(actual: u32) -> Result<(), FmirImageError> {
    let expected = crate::schema::WIRE_DEVICE_PROGRAM_VERSION;
    if actual != expected {
        return Err(FmirImageError::DeviceProgramVersionMismatch { actual, expected });
    }
    Ok(())
}

// Postcard structs have no length delimiter. Deserialize only the prefix ending
// at the nested version; parsing the program itself would require its old schema.
#[derive(serde::Deserialize)]
#[allow(dead_code)]
struct BinaryDeviceVersionPrefix {
    version: u32,
    target: String,
    package_root: String,
    entry: String,
    entry_function: String,
    toolchain: crate::schema::FmirTextToolchainSection,
    runtime: crate::schema::FmirTextRuntimeSection,
    sources: crate::schema::FmirTextSourcesSection,
    cli: Option<crate::schema::FmirTextCliSection>,
    exit_code: Option<i32>,
    types: crate::schema::FmirTextTypesSection,
    interner: Vec<String>,
    device_function_metadata: Vec<crate::schema::FmirDeviceFunctionMetadata>,
    program: radix_mir::MirProgram,
    device: Option<BinaryDevicePrefix>,
}

#[derive(serde::Deserialize)]
struct BinaryDevicePrefix {
    device_program: BinaryProgramPrefix,
}

#[derive(serde::Deserialize)]
struct BinaryProgramPrefix {
    v: u32,
}

/// Read a bounded postcard `u32` version prefix without deserializing the image.
///
/// The binary schema places `version` first. Reading it separately lets an older
/// layout report a version mismatch even when a full struct parse could not finish.
/// This is a prefix reader, not a minimal-encoding or full-message validator.
///
/// `None` means empty input, unterminated continuation, or more than 32 payload bits.
/// The caller still attempts postcard decoding in that case to obtain a parse error.
fn read_version_varint(bytes: &[u8]) -> Option<u32> {
    let mut value: u32 = 0;
    for (shift, &byte) in bytes.iter().take(5).enumerate() {
        let payload = u32::from(byte & 0x7f);
        if shift == 4 && payload > 0x0f {
            // The fifth byte carries only bits 28..=31; more overflows u32.
            return None;
        }
        value |= payload << (shift * 7);
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    // Continuation bit never cleared within the five-byte u32 varint bound.
    None
}

/// Decode postcard bytes and admit the outer image and any device section.
///
/// A readable leading version is checked before structural decoding, so an older
/// layout can report [`FmirImageError::VersionMismatch`] rather than a parse error.
/// The nested device version is also checked before its program is decoded.
/// After deserialization the outer version is checked again, followed by the `fmir` tag,
/// an exact comparison with `expected_toolchain`, and default-table device admission.
/// The expected toolchain string is caller policy, not this crate's own version.
///
/// Returns an owned program with its serialized companion data, not validated MIR.
/// Reconstructing arenas and execution metadata remains the loader's responsibility;
/// this function performs no file I/O or execution.
///
/// # Errors
///
/// Returns [`FmirImageError::VersionMismatch`] for a readable unsupported prefix,
/// [`FmirImageError::Parse`] for postcard/schema failure, or the first subsequent
/// outer/device-admission error. No partial image is returned.
pub fn decode_binary_image(
    bytes: &[u8],
    expected_toolchain: &str,
) -> Result<FmirBinaryImageFile, FmirImageError> {
    // Older layouts may not deserialize under the current schema. Keep their
    // version error specific instead of hiding it behind a structural failure.
    if let Some(actual) = read_version_varint(bytes)
        && actual != PACKAGE_MIR_ARTIFACT_VERSION
    {
        return Err(FmirImageError::VersionMismatch {
            actual,
            expected: PACKAGE_MIR_ARTIFACT_VERSION,
        });
    }
    if let Ok(prefix) = postcard::from_bytes::<BinaryDeviceVersionPrefix>(bytes)
        && let Some(device) = prefix.device
    {
        check_device_program_version(device.device_program.v)?;
    }
    let image: FmirBinaryImageFile =
        postcard::from_bytes(bytes).map_err(|error| FmirImageError::Parse(error.to_string()))?;
    check_version(image.version)?;
    check_target(&image.target, FMIR_TARGET_NAME)?;
    check_toolchain(&image.toolchain.faber_cli_version, expected_toolchain)?;
    if let Some(device) = &image.device {
        admit_device_section(device)?;
    }
    admit_function_metadata(
        &image.program,
        &image.device_function_metadata,
        image.toolchain.device_mode,
    )?;
    Ok(image)
}

fn admit_function_metadata(
    program: &radix_mir::MirProgram,
    rows: &[crate::schema::FmirDeviceFunctionMetadata],
    mode: radix_types::DeviceMode,
) -> Result<(), FmirImageError> {
    use radix_mir::device::MirDeviceRole;
    use radix_mir::{MirFunctionOrigin, MirFunctionVisibility, MirKernelShaderStage};
    let invalid = |detail: String| FmirImageError::FunctionMetadataInvalid { detail };
    let functions: std::collections::BTreeMap<_, _> = program
        .functions
        .iter()
        .map(|function| (function.id, function))
        .collect();
    if functions.len() != program.functions.len() {
        return Err(invalid("duplicate program function ids".to_owned()));
    }
    let mut seen = std::collections::BTreeSet::new();
    for row in rows {
        if !seen.insert(row.function) {
            return Err(invalid(format!("duplicate function {}", row.function.0)));
        }
        let function = functions
            .get(&row.function)
            .ok_or_else(|| invalid(format!("missing function {}", row.function.0)))?;
        let metadata = &row.metadata;
        let parent = functions
            .get(&metadata.identity.parent)
            .ok_or_else(|| invalid(format!("missing parent {}", metadata.identity.parent.0)))?;
        if let Some(prelaunch) = metadata.prelaunch
            && !functions.contains_key(&prelaunch)
        {
            return Err(invalid(format!("missing prelaunch {}", prelaunch.0)));
        }
        let inferred = matches!(
            metadata.origin,
            MirFunctionOrigin::InferredKernelEntry | MirFunctionOrigin::InferredKernelHelper
        );
        if inferred && mode != radix_types::DeviceMode::Eligible {
            return Err(invalid(
                "explicit mode carries inferred device provenance".to_owned(),
            ));
        }
        let reference = metadata.origin == MirFunctionOrigin::InferredKernelEntry
            && parent.id == function.id
            && function.source.is_some()
            && function.shader_stage.is_none();
        let consistent = match metadata.origin {
            MirFunctionOrigin::Source => parent.id == function.id && function.source.is_some(),
            MirFunctionOrigin::SyntheticKernelClosure => {
                parent.id != function.id && function.source.is_none()
            }
            // A second lowering of one kernel body for device callers: source-less, private, and
            // a fragment-role compute body whose parent is the authored kernel.
            MirFunctionOrigin::KernelCallBody => {
                parent.id != function.id
                    && function.source.is_none()
                    && metadata.visibility == MirFunctionVisibility::Private
                    && metadata.role == MirDeviceRole::Fragment
                    && metadata.shader_stage == MirKernelShaderStage::Compute
            }
            MirFunctionOrigin::InferredKernelEntry | MirFunctionOrigin::InferredKernelHelper => {
                metadata.visibility == MirFunctionVisibility::Private
                    && (metadata.origin == MirFunctionOrigin::InferredKernelHelper
                        || metadata.role == MirDeviceRole::Kernel)
                    && (reference
                        || (parent.id != function.id
                            && function.source.is_none()
                            && parent.shader_stage.is_none()))
            }
        };
        if !consistent || (!reference && function.shader_stage != Some(metadata.shader_stage)) {
            return Err(invalid(format!(
                "inconsistent provenance for function {}",
                row.function.0
            )));
        }
    }
    for function in &program.functions {
        if function.shader_stage.is_some() && !seen.contains(&function.id) {
            return Err(invalid(format!(
                "missing provenance for device function {}",
                function.id.0
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "codec_test.rs"]
mod tests;
