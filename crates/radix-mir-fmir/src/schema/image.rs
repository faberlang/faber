//! Top-level image file schemas shared by both FMIR codecs.
//!
//! These structs are the wire shape of a serialized package image: the
//! TOML text image (`fmir-text`) and the postcard binary image (`fmir`)
//! carry the same sections and differ only in how the MIR program itself is
//! encoded — pretty-printed JSON for text, the postcard structure for
//! binary. The codecs in `crate::codec` parse and serialize these structs
//! and run the version, target-tag, toolchain, and device-section admission
//! gates; package assembly, which fills every field, lives in
//! `radix-program`.
//!
//! `deny_unknown_fields` is part of the contract on every struct here: a
//! future field makes an old image fail closed at parse time instead of
//! being silently dropped. In the binary image the struct field order is
//! the postcard layout, so fields are only appended, never reordered or
//! inserted.

use radix_mir::MirProgram;
use radix_types::TypeTableSnapshot;
use serde::{Deserialize, Serialize};

use super::device::FmirDeviceSection;

/// TOML text image top-level schema. `deny_unknown_fields` is part of the
/// contract: unknown keys fail closed at parse time. The binary image
/// ([`FmirBinaryImageFile`]) carries the same sections with the program as
/// a postcard structure instead of JSON text.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextImageFile {
    /// First wire field in both formats. Both decoders gate on it before any
    /// payload interpretation: the text decoder checks it after the TOML
    /// parse and before the target/toolchain/device admission checks; the
    /// binary decoder pre-scans the first postcard varint so a version
    /// mismatch fails with
    /// [`UnsupportedVersion`](crate::error::FmirImageError::VersionMismatch)
    /// before any structural decode.
    pub version: u32,
    /// Declared format tag. The text decoder requires exactly
    /// `FMIR_TEXT_TARGET_NAME` (`fmir-text`) and the binary decoder exactly
    /// `FMIR_TARGET_NAME` (`fmir`), so an image decoded through the wrong
    /// codec fails closed with a target-mismatch diagnostic.
    pub target: String,
    /// Stored relocation root for the recorded paths; packaging always
    /// writes `.`. The absolute root used to read the sources during
    /// packaging is deliberately not recorded in the image.
    pub package_root: String,
    /// Entry source path, relative to `package_root` where possible, kept
    /// for artifact provenance and diagnostics.
    pub entry: String,
    /// Serialized entry name that selects runtime CLI patching; currently
    /// always `run_entry`.
    pub entry_function: String,
    /// Producer toolchain identity; decode requires an exact match with the
    /// caller-supplied expected compiler version.
    pub toolchain: FmirTextToolchainSection,
    /// Declared runtime requirement names (`host:*` / `kernel:*`), sorted
    /// and deduplicated by the packaging route. They are metadata here; the
    /// loading policy in `radix-program` checks them against its catalogs
    /// before execution.
    pub runtime: FmirTextRuntimeSection,
    /// Source identities (stored path + content hash), sorted by stored
    /// filename regardless of packaging traversal order, so two builds of
    /// one package derive identical image bytes.
    pub sources: FmirTextSourcesSection,
    /// Deferred CLI operand schema. `None` leaves the program's entry
    /// arguments exactly as prepared; `Some` describes the record the
    /// runtime CLI binding builds from argv.
    pub cli: Option<FmirTextCliSection>,
    /// Fallback process exit status applied when the entry returns no
    /// integer result. `None` means a successful run returns normally
    /// without forcing a status.
    pub exit_code: Option<i32>,
    /// Snapshot of the semantic type table, retaining the MIR program's
    /// numerical type IDs. Revalidation and interpretation need it beside
    /// the program and the interner.
    pub types: FmirTextTypesSection,
    /// Symbol strings in symbol-ID order; the loader rebuilds the interner
    /// the program was lowered against from them. Empty when lowering
    /// supplied no interner.
    pub interner: Vec<String>,
    /// Complete compiled device facts, sorted by function id.
    pub device_function_metadata: Vec<FmirDeviceFunctionMetadata>,
    pub program: FmirTextProgramSection,
    /// Optional device section. `None` for pure CPU packages; present for
    /// packages compiled with a GPU backend, carrying the device program,
    /// the backend selection, and the declared backend artifacts.
    pub device: Option<FmirDeviceSection>,
}

/// Postcard binary image schema. Field order is the serialized layout
/// (`version` first) and must not be reordered — a silent byte break. New
/// fields are appended after the existing ones, never inserted.
#[derive(Debug, Serialize, Deserialize)]
pub struct FmirBinaryImageFile {
    /// First wire field (postcard varint). [`decode_binary_image`](crate::decode_binary_image)
    /// pre-scans this varint so a legacy-layout image (for example a version
    /// without the device field) fails with
    /// [`UnsupportedVersion`](crate::error::FmirImageError::VersionMismatch)
    /// instead of a structural `Parse` error.
    pub version: u32,
    /// Declared format tag; the binary decoder requires exactly
    /// `FMIR_TARGET_NAME` (`fmir`).
    pub target: String,
    /// Stored relocation root for the recorded paths; packaging always
    /// writes `.`.
    pub package_root: String,
    /// Entry source path, relative to `package_root` where possible, kept
    /// for artifact provenance and diagnostics.
    pub entry: String,
    /// Serialized entry name that selects runtime CLI patching; currently
    /// always `run_entry`.
    pub entry_function: String,
    /// Producer toolchain identity; decode requires an exact match with the
    /// caller-supplied expected compiler version.
    pub toolchain: FmirTextToolchainSection,
    /// Declared runtime requirement names (`host:*` / `kernel:*`), checked
    /// by the loading policy before execution.
    pub runtime: FmirTextRuntimeSection,
    /// Source identities (stored path + content hash), sorted by stored
    /// filename.
    pub sources: FmirTextSourcesSection,
    /// Deferred CLI operand schema; `None` leaves the program's entry
    /// arguments exactly as prepared.
    pub cli: Option<FmirTextCliSection>,
    /// Fallback process exit status applied when the entry returns no
    /// integer result; `None` requests no fallback.
    pub exit_code: Option<i32>,
    /// Snapshot of the semantic type table, retaining the MIR program's
    /// numerical type IDs.
    pub types: FmirTextTypesSection,
    /// Symbol strings in symbol-ID order; the loader rebuilds the interner
    /// the program was lowered against from them. Empty when lowering
    /// supplied no interner.
    pub interner: Vec<String>,
    /// Complete compiled device facts, sorted by function id.
    pub device_function_metadata: Vec<FmirDeviceFunctionMetadata>,
    pub program: MirProgram,
    /// Optional device section. `None` for pure CPU packages; present for
    /// packages compiled with a GPU backend.
    pub device: Option<FmirDeviceSection>,
}

/// The declared runtime requirements of the packaged program.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextRuntimeSection {
    /// Requirement names (`host:*` / `kernel:*`) in declared order; the
    /// packaging route emits them sorted and deduplicated, and the loading
    /// policy checks each against its catalogs before execution.
    pub requirement: Vec<String>,
}

/// The producer toolchain identity of the image.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextToolchainSection {
    /// Compilation policy that determined the available device variants.
    pub device_mode: radix_types::DeviceMode,
    pub faber_cli_version: String,
}

/// The source provenance of the packaged program.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextSourcesSection {
    /// One row per package source file, sorted by stored filename.
    pub source: Vec<FmirTextSourceIdentity>,
}

/// The identity of one source file: its stored path and its content hash.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextSourceIdentity {
    /// Stored path of the file, relative to the recorded package root
    /// where possible.
    pub file: String,
    /// Content hash of the file, as produced by the packaging route.
    pub hash: String,
}

/// The type-table snapshot section.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextTypesSection {
    /// Semantic type arena snapshot retaining numerical type IDs; the image
    /// does not renumber them, so the program's type references stay valid.
    pub table: TypeTableSnapshot,
}

/// The text-image program section.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextProgramSection {
    /// The MIR program as pretty-printed JSON. The codec does not parse it;
    /// the loader deserializes it and revalidates the program against the
    /// carried type table and interner before execution.
    pub json: String,
}

/// The deferred CLI binding schema: which record the runtime CLI binding
/// builds and from which operands.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextCliSection {
    /// The CLI record description.
    pub root: FmirTextCliRootSection,
}

/// The CLI record description: its name and its bound operand rows.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextCliRootSection {
    /// Name of the record type whose fields the CLI operands populate.
    pub record: String,
    /// Bound operand rows, in binding order.
    pub operand: Vec<FmirTextCliOperand>,
}

/// One CLI operand row: the record field it populates and the value type
/// the runtime accepts for it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirTextCliOperand {
    /// Record field name this operand binds.
    pub field: String,
    /// Value type the runtime converts argv into for this operand.
    pub ty: FmirTextCliValueType,
}

/// Value type of one CLI operand on the wire. The set is closed: operand
/// kinds outside it (bytes, number lists) make packaging fall back to no
/// CLI section, so they never appear in an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FmirTextCliValueType {
    /// A text value.
    Textus,
    /// An integer value.
    Numerus,
    /// A float value.
    Fractus,
    /// A boolean value.
    Bivalens,
    /// A final rest operand whose source type is `textus` or `lista<textus>`. It
    /// consumes the remaining argv as a list of text.
    ListaTextus,
}

/// One complete device-function provenance row in a portable image.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDeviceFunctionMetadata {
    pub function: radix_mir::MirFunctionId,
    pub metadata: radix_mir::device::MirDeviceFunctionMetadata,
}
