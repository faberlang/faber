//! Shared external emitter plugin protocol (`faber-emit-*`).
//!
//! Shared by `faber` and `faber-device-runtime` so external emitter discovery,
//! capability negotiation, schema validation, and structured refusal parsing
//! stay in lockstep across all compilation and execution routes.

#![allow(clippy::missing_errors_doc)]

/// Shared configuration for compiler child invocations.
pub mod cli_reentry;
mod discovery;
mod exit_status;
/// External HIR pass plugin protocol (`role: "pass"`).
pub mod pass;

pub use discovery::{
    Discovered, ProviderKind, TOOLCHAIN_DIR_ENV, allows_linked_target, canonical_exe_parent_root,
    canonical_external_target, development_links_dir, discover, discover_all_in_with,
    discover_all_passes, discover_all_passes_in, discover_all_with, discover_in, discover_pass,
    discover_pass_in, in_process_emitter, in_process_pass, in_process_pass_path, in_process_path,
    is_executable, pass_search_dirs, pass_search_dirs_from, restrict_first_party_targets,
    search_dirs, search_dirs_for, search_dirs_from, search_dirs_from_for, valid_name,
};
pub use faber_emitter_api;
pub use pass::{
    HostHirIdentity, PASS_CAPABILITIES_VERB, PASS_ROLE, PASS_SECTION_MARKER, PASS_TRANSFORM_VERB,
    PassCapabilities, PassContractMismatch, PassContractMismatchKind, PassDescriptorError,
    PassDescriptorErrorKind, PassHirContract, PassProviderIdentity, PassStageFailure,
    PassStageFailureKind, negotiate_pass_stage, parse_pass_capabilities,
    validate_hir_unit_document,
};

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use serde::Deserialize;

pub use radix_codegen_shared::emitter_operation::{RequiredFeature, valid_feature_tag};

/// The plugin protocol major this binary speaks. A descriptor with another major is refused.
pub const PROTOCOL_MAJOR: u32 = 1;

/// Experimental BFAB container format version supported for HIR-only package transport.
pub const PACKAGE_BFAB_V1: u16 = 1;

/// Mutually negotiable BFAB container format versions for HIR-only package transport.
pub const SUPPORTED_PACKAGE_BFAB_VERSIONS: &[u16] = &[PACKAGE_BFAB_V1];

/// Version of the opt-in test-emission capability contract (`test_emission` in protocol v1).
pub const TEST_EMISSION_VERSION_V1: u32 = 1;

/// Expected schema version for each prepared tier.
pub const HIR_SCHEMA: u32 = radix_hir_fhir::SCHEMA_VERSION;
/// Canonical format major version supported for HIR.
pub const HIR_CANONICAL_FORMAT: u32 = radix_hir_fhir::CANONICAL_FORMAT_VERSION;
/// AIR codec schema, or the discovery schema when AIR support is unavailable.
#[cfg(feature = "device")]
pub const AIR_SCHEMA: u32 = radix_air_nodes::sexp::SCHEMA_VERSION as u32;
#[cfg(not(feature = "device"))]
pub const AIR_SCHEMA: u32 = 1;

#[cfg(feature = "device")]
fn validate_air_document(text: &str) -> Result<(), String> {
    radix_air_nodes::sexp::decode_document_validated(text, &mut radix_lexer::Interner::new())
        .map(|_| ())
        .map_err(|error| format!("invalid prepared AIR document: {error}"))
}

#[cfg(not(feature = "device"))]
fn validate_air_document(_text: &str) -> Result<(), String> {
    Err("AIR preparation is unavailable".to_owned())
}
pub const MIR_SCHEMA: u32 = radix_mir_core::MIR_SEXP_SCHEMA_VERSION as u32;
pub const PACKAGE_MIR_SCHEMA: u32 = radix_mir_core::MIR_ARENA_SCHEMA_VERSION as u32;
#[cfg(feature = "lir")]
pub const LIR_SCHEMA: u32 = radix_lir::sexp::SCHEMA_VERSION as u32;
// Without the LIR lane the builtin preparation route refuses the request; this value only
// permits descriptors to be listed, never an artifact to be emitted.
#[cfg(not(feature = "lir"))]
pub const LIR_SCHEMA: u32 = 1;
/// Canonical format major version supported for LIR.
#[cfg(feature = "lir")]
pub const LIR_CANONICAL_FORMAT: u32 = radix_lir::sexp::CANONICAL_FORMAT_VERSION;
#[cfg(not(feature = "lir"))]
pub const LIR_CANONICAL_FORMAT: u32 = 1;
#[cfg(feature = "kir")]
pub const KIR_SCHEMA: u32 = radix_kir::program_codec::SCHEMA_VERSION as u32;
// Without KIR support the builtin preparation route refuses the request; this value only
// permits descriptors to be listed, never an artifact to be emitted.
#[cfg(not(feature = "kir"))]
pub const KIR_SCHEMA: u32 = 1;

/// One IR tier a plugin accepts, with the schema version it expects.
///
/// A Racket reader needs both the exact HIR schema and MIR schema 4: CLI
/// analysis is in entry HIR, while MIR carries validated module-local arenas.
/// Resolve identities in their owning document, not by comparing HIR and MIR
/// numeric IDs. Package readers must also consume providers and `mir_links`;
/// schema 4 does not imply a merged arena. Standalone MIR remains schema 2
/// unless schema 4 is explicitly requested by a compatible reader.
///
/// Compiler tree 1680812f0aa9cf608ce7c7e02df868ea40d1829d has HIR schema
/// 161 and MIR schema 4; preparation requires `hir-fhir` and `run` features.
/// This is not a claim that an installed compiler or Racket reader was tested:
/// an absent reader cannot emit and a schema mismatch is refused. HIR evolves,
/// so pin a verified compiler revision and distribute and verify the matching
/// reader before relying on the external Racket route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Hir,
    Air,
    Mir,
    Lir,
    Kir,
}

impl Tier {
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Hir => "hir",
            Self::Air => "air",
            Self::Mir => "mir",
            Self::Lir => "lir",
            Self::Kir => "kir",
        }
    }

    pub fn expected_schema(self, package: bool) -> u32 {
        match self {
            Self::Hir => HIR_SCHEMA,
            Self::Air => AIR_SCHEMA,
            Self::Mir if package => PACKAGE_MIR_SCHEMA,
            Self::Mir => MIR_SCHEMA,
            Self::Lir => LIR_SCHEMA,
            Self::Kir => KIR_SCHEMA,
        }
    }

    pub fn preparation_available(self) -> bool {
        match self {
            Self::Hir => cfg!(feature = "hir-fhir"),
            // Same device gate as `faber emit --target air` / `debug air`.
            Self::Air => cfg!(feature = "device"),
            Self::Mir => cfg!(feature = "run"),
            // Same lir gate as `faber emit --target lir`.
            Self::Lir => cfg!(feature = "lir"),
            Self::Kir => cfg!(all(feature = "run", feature = "kir")),
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "hir" => Some(Self::Hir),
            "air" => Some(Self::Air),
            "mir" => Some(Self::Mir),
            "lir" => Some(Self::Lir),
            "kir" => Some(Self::Kir),
            _ => None,
        }
    }

    /// Builtin `--target` spelling that emits this tier's document.
    pub fn document_target(self) -> &'static str {
        match self {
            Self::Hir => "hir",
            Self::Air => "air",
            Self::Mir => "mir",
            Self::Lir => "lir",
            Self::Kir => "kir",
        }
    }
}

/// Wire contract family negotiated for an IR tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum WireFamily {
    /// Legacy sequential schema integers (`schema_version` / `schema_versions`).
    Legacy,
    /// Canonical format-major integers (`format` / `formats`, starting at 1).
    Canonical,
}

impl WireFamily {
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Canonical => "canonical",
        }
    }
}

/// Outcome of negotiating one IR tier between host compiler and emitter plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegotiatedTier {
    pub tier: Tier,
    pub family: WireFamily,
    pub version: u32,
}

/// Wire versions supported by the host compiler for one IR tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTierSupport {
    pub legacy_schemas: Vec<u32>,
    pub canonical_formats: Vec<u32>,
}

impl HostTierSupport {
    /// Default host support for `tier` on the current compiler build.
    #[must_use]
    pub fn current(tier: Tier, package: bool) -> Self {
        let mut legacy_schemas = vec![tier.expected_schema(package)];
        if tier == Tier::Mir && !package && !legacy_schemas.contains(&PACKAGE_MIR_SCHEMA) {
            legacy_schemas.push(PACKAGE_MIR_SCHEMA);
        }
        let canonical_formats = match tier {
            Tier::Hir => vec![HIR_CANONICAL_FORMAT],
            Tier::Lir => vec![LIR_CANONICAL_FORMAT],
            Tier::Air | Tier::Mir | Tier::Kir => Vec::new(),
        };
        Self {
            legacy_schemas,
            canonical_formats,
        }
    }

    /// Select the highest mutually supported version, preferring canonical over legacy.
    #[must_use]
    pub fn negotiate(
        &self,
        tier: Tier,
        plugin_legacy: &[u32],
        plugin_canonical: &[u32],
    ) -> Option<NegotiatedTier> {
        if let Some(version) = plugin_canonical
            .iter()
            .copied()
            .filter(|v| *v >= 1 && self.canonical_formats.contains(v))
            .max()
        {
            return Some(NegotiatedTier {
                tier,
                family: WireFamily::Canonical,
                version,
            });
        }
        plugin_legacy
            .iter()
            .copied()
            .filter(|v| self.legacy_schemas.contains(v))
            .max()
            .map(|version| NegotiatedTier {
                tier,
                family: WireFamily::Legacy,
                version,
            })
    }
}

/// A requested tier and the wire versions and features the plugin advertises.
///
/// Legacy descriptors declare `schema_version` / `schema_versions` (either in the tier object
/// or in the top-level `schema_versions` mapping). Canonical descriptors declare `format` /
/// `formats` (non-zero `u32` majors) and optional per-tier `features`. Transitional descriptors
/// may declare both families; no schema or format is ever inferred.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierRequest {
    pub tier: Tier,
    /// Primary legacy sequential schema version (`0` when the tier is canonical-only).
    ///
    /// For single-version legacy descriptors this equals the sole legacy schema; if a caller
    /// mutates this field directly while `schema_versions` holds at most one entry,
    /// [`Self::legacy_versions`] honors the mutated value.
    pub schema_version: u32,
    /// All advertised legacy sequential schema versions (sorted, deduplicated).
    pub schema_versions: Vec<u32>,
    /// All advertised canonical `format` major versions (sorted, deduplicated, each >= 1).
    pub formats: Vec<u32>,
    /// All advertised per-tier semantic feature tags (sorted, deduplicated, grammar-checked).
    pub features: Vec<String>,
}

impl TierRequest {
    /// Construct a single-version legacy tier request.
    #[must_use]
    pub fn legacy(tier: Tier, schema_version: u32) -> Self {
        Self {
            tier,
            schema_version,
            schema_versions: vec![schema_version],
            formats: Vec::new(),
            features: Vec::new(),
        }
    }

    /// Effective legacy sequential schema versions advertised for this tier.
    #[must_use]
    pub fn legacy_versions(&self) -> &[u32] {
        if self.schema_versions.len() > 1 {
            &self.schema_versions
        } else if self.schema_version != 0 {
            std::slice::from_ref(&self.schema_version)
        } else {
            &self.schema_versions
        }
    }

    /// Whether this tier advertises the given semantic feature tag.
    #[must_use]
    pub fn supports_feature(&self, tag: &str) -> bool {
        self.features.iter().any(|feat| feat == tag)
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawSchemaVersions {
    Single(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawTierRequest {
    Object {
        tier: String,
        #[serde(default)]
        schema_version: Option<u32>,
        #[serde(default)]
        schema_versions: Option<Vec<u32>>,
        #[serde(default)]
        format: Option<u32>,
        #[serde(default)]
        formats: Option<Vec<u32>>,
        #[serde(default)]
        features: Option<Vec<String>>,
    },
    Word(String),
}

/// In-file `.fab` section an external plugin can refresh via `faber emit --target <name> --cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheSection {
    /// `+++ lean model sha256:<hex>`
    LeanModel,
}

impl CacheSection {
    fn parse(word: &str) -> Option<Self> {
        match word {
            "lean model" => Some(Self::LeanModel),
            _ => None,
        }
    }
}

/// Test output layout advertised by an external emitter plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TestOutputLayout {
    /// Tests are emitted inside the owning target artifact (for example Rust `#[cfg(test)] mod`).
    Inline,
    /// Tests are emitted as separate companion files in a bundle directory.
    Companion,
}

impl TestOutputLayout {
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Inline => "inline",
            Self::Companion => "companion",
        }
    }

    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "inline" => Some(Self::Inline),
            "companion" => Some(Self::Companion),
            _ => None,
        }
    }
}

/// Versioned test-emission capability descriptor (`test_emission` on protocol v1 descriptors).
///
/// Plugins omitting this field remain backwards-compatible and default to test emission
/// unsupported (failing closed whenever `--with-tests` is requested).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestEmissionCapabilities {
    /// Test-emission contract version (`TEST_EMISSION_VERSION_V1`).
    pub version: u32,
    /// Whether the plugin supports `--with-tests` emission.
    pub supported: bool,
    /// Supported test output layouts (`inline`, `companion`, or both).
    pub layouts: Vec<TestOutputLayout>,
    /// Whether entryless `--library --with-tests` output is supported.
    pub supports_entryless_library: bool,
    /// Whether test-only inputs (`*.proba` or test-only `.fab`) are supported.
    pub supports_test_only_inputs: bool,
    /// Optional target manifest filenames the plugin may emit alongside source/test artifacts
    /// (for example `Cargo.toml` or `Package.swift`).
    pub manifest_filenames: Vec<String>,
}

impl TestEmissionCapabilities {
    /// Construct an explicit v1 descriptor advertising that test emission is unsupported.
    #[must_use]
    pub fn unsupported() -> Self {
        Self {
            version: TEST_EMISSION_VERSION_V1,
            supported: false,
            layouts: Vec::new(),
            supports_entryless_library: false,
            supports_test_only_inputs: false,
            manifest_filenames: Vec::new(),
        }
    }

    /// Whether this capability descriptor supports the given output layout.
    #[must_use]
    pub fn supports_layout(&self, layout: TestOutputLayout) -> bool {
        self.supported && self.layouts.contains(&layout)
    }

    /// Whether `filename` is explicitly allowlisted as a target manifest for this plugin.
    #[must_use]
    pub fn allows_manifest(&self, filename: &str) -> bool {
        self.supported
            && self
                .manifest_filenames
                .iter()
                .any(|allowed| allowed == filename)
    }

    /// Validate all standalone test-emission capability invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != TEST_EMISSION_VERSION_V1 {
            return Err(format!(
                "unsupported test_emission version {}; expected {TEST_EMISSION_VERSION_V1}",
                self.version
            ));
        }
        if !self.supported {
            if !self.layouts.is_empty()
                || self.supports_entryless_library
                || self.supports_test_only_inputs
                || !self.manifest_filenames.is_empty()
            {
                return Err(
                    "test_emission with supported=false must not declare layouts, entryless/test-only support, or manifest_filenames"
                        .to_owned(),
                );
            }
            return Ok(());
        }
        if self.layouts.is_empty() {
            return Err(
                "test_emission with supported=true must declare at least one layout".to_owned(),
            );
        }
        let mut seen_layouts = std::collections::BTreeSet::new();
        for &layout in &self.layouts {
            if !seen_layouts.insert(layout) {
                return Err(format!(
                    "duplicate test_emission layout `{}`",
                    layout.spelling()
                ));
            }
        }
        let mut seen_manifests = std::collections::BTreeSet::new();
        for name in &self.manifest_filenames {
            if !safe_manifest_filename(name) {
                return Err(format!("unsafe test_emission manifest filename `{name}`"));
            }
            if !seen_manifests.insert(name.to_ascii_lowercase()) {
                return Err(format!(
                    "duplicate test_emission manifest filename `{name}`"
                ));
            }
        }
        Ok(())
    }
}

/// Input transport envelope selected for an emitter invocation.
///
/// Negotiated separately from [`OutputDestination`] and [`TestOutputLayout`]:
/// even single-artifact `inline` output requires the package envelope when a
/// named source file carries a sibling `+++ faber test` section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputTransport {
    /// Single standalone IR document.
    SingleDocument,
    /// Multi-unit package envelope (`package.json` plus unit documents).
    PackageEnvelope,
}

/// Output destination requested for an emitter invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputDestination {
    /// Write a single complete artifact to stdout.
    Stdout,
    /// Write a single complete artifact to an explicit file (`-o <file>`).
    SingleFile,
    /// Publish output into a directory (`--out-dir <dir>`).
    BundleDir,
}

/// Input and destination shape for a `--with-tests` invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TestEmissionRequest {
    /// Whether the input is a package build.
    pub is_package: bool,
    /// Whether the input carries multiple units (for example a file with a sibling test section).
    pub has_multiple_units: bool,
    /// Whether the input is an entryless library (`--library --with-tests`).
    pub entryless_library: bool,
    /// Whether the input is test-only (`*.proba` or test-only `.fab`).
    pub test_only: bool,
    /// Explicitly requested output layout, or `None` to pick a compatible default.
    pub requested_layout: Option<TestOutputLayout>,
    /// Requested output destination.
    pub destination: OutputDestination,
}

/// Outcome of negotiating test emission against a plugin's [`Capabilities`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegotiatedTestEmission {
    /// Negotiated test-emission contract version.
    pub version: u32,
    /// Input transport envelope (negotiated independently of output layout).
    pub input_transport: InputTransport,
    /// Selected test output layout.
    pub output_layout: TestOutputLayout,
    /// Whether the invocation uses the multi-file bundle verb (`build-files`).
    pub use_bundle_verb: bool,
}

/// Structured refusal produced when test-emission negotiation fails closed.
#[derive(Debug)]
pub struct TestEmissionRefusal {
    /// POSIX `sysexits.h`-style exit status owning this refusal.
    pub status: i32,
    /// Structured refusal record suitable for diagnostic rendering or JSON stderr emission.
    pub refusal: Refusal,
}

impl TestEmissionRefusal {
    fn new(
        status: i32,
        target: &str,
        category: &str,
        issue: impl Into<String>,
        shape: Option<&str>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status,
            refusal: Refusal {
                kind: "target_refusal".to_owned(),
                category: category.to_owned(),
                target: serde_json::Value::String(target.to_owned()),
                issue: serde_json::Value::String(issue.into()),
                shape: shape.map(str::to_owned),
                message: message.into(),
                span: None,
                file: None,
            },
        }
    }

    fn companion_requires_out_dir(target: &str) -> Self {
        Self::new(
            crate::exit_status::USAGE,
            target,
            "destination",
            "test_companion_requires_out_dir",
            Some("companion"),
            "companion test output requires `--out-dir`; stdout and `-o` are only valid for inline single-artifact output",
        )
    }

    fn companion_requires_bundle_transport(target: &str) -> Self {
        Self::new(
            crate::exit_status::UNAVAILABLE,
            target,
            "unsupported",
            "test_companion_requires_bundle_transport",
            Some("companion"),
            format!(
                "plugin `{target}` requires `package_files_v1` with distinct build verb for companion test output"
            ),
        )
    }

    /// Convert into the protocol [`Failure`] wrapper used by CLI dispatch.
    #[must_use]
    pub fn into_failure(self) -> Failure {
        Failure::refusal(self.status, &self.refusal)
    }
}

impl std::fmt::Display for TestEmissionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.refusal.render().fmt(f)
    }
}

/// Resolve an output destination flag combination, failing closed on conflicting flags.
pub fn resolve_output_destination(
    single_file: bool,
    bundle_dir: bool,
) -> Result<OutputDestination, TestEmissionRefusal> {
    if single_file && bundle_dir {
        return Err(TestEmissionRefusal::new(
            crate::exit_status::USAGE,
            "",
            "destination",
            "test_conflicting_destinations",
            Some("destination"),
            "cannot combine single-file `-o` output with `--out-dir` bundle directory",
        ));
    }
    if bundle_dir {
        Ok(OutputDestination::BundleDir)
    } else if single_file {
        Ok(OutputDestination::SingleFile)
    } else {
        Ok(OutputDestination::Stdout)
    }
}

/// Validate a target manifest filename declared in `test_emission.manifest_filenames`.
///
/// Accepts plain ASCII root-level filenames with optional interior dots (for example
/// `Cargo.toml`, `Package.swift`, `go.mod`, `tsconfig.test.json`) while rejecting empty names,
/// path separators, traversal, leading/trailing/repeated dots, colons, whitespace, Faber
/// source/test extensions (`.fab`, `.proba`), `faber.toml`, and `.faber-*` ownership indices.
#[must_use]
pub fn safe_manifest_filename(name: &str) -> bool {
    if name.is_empty() || name.starts_with('.') || name.ends_with('.') {
        return false;
    }
    if name
        .split('.')
        .any(|segment| segment.is_empty() || !segment.bytes().all(is_safe_manifest_byte))
    {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    !(lower == "faber.toml"
        || lower.starts_with("faber-") && lower.ends_with("-modules.json")
        || lower.ends_with(".fab")
        || lower.ends_with(".proba"))
}

fn is_safe_manifest_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

/// Versioned JSON descriptor returned by `<plugin> capabilities`.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "RawCapabilities")]
pub struct Capabilities {
    pub protocol_version: u32,
    pub target: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub output_extension: String,
    #[serde(default)]
    pub supports_package: bool,
    /// Opt in to receiving exact rational values.
    #[serde(default)]
    pub supports_rational: bool,
    #[serde(default)]
    pub supports_build: bool,
    /// Opt in to receiving `build` instead of `emit` for artifact requests.
    #[serde(default)]
    pub distinct_build_verb: bool,
    #[serde(default)]
    pub package_files_v1: bool,
    /// Opt in to omitting proved top-level local provider bodies from package HIR documents.
    #[serde(default)]
    pub package_omit_local_providers: bool,
    /// Opt in to receiving compact single-line S-expression payloads in package HIR documents.
    #[serde(default)]
    pub package_compact_hir: bool,
    /// Experimental BFAB container format versions accepted for HIR-only package transport.
    #[serde(default)]
    pub package_bfab_versions: Vec<u16>,
    /// Opt in to receiving optional per-module `TransportReuseKey` digests (`module_digest`) in
    /// package transport `package.json` entries.
    #[serde(default)]
    pub package_module_digests: bool,
    /// Opt in to entryless libraries and name their artifact extension.
    #[serde(default)]
    pub library_output_extension: Option<String>,
    /// Opt in to receiving `--library` on the `emit` verb (e.g. omitting `@main`).
    #[serde(default)]
    pub supports_emit_library: bool,
    #[serde(default)]
    pub supports_run: bool,
    pub input_tiers: Vec<TierRequest>,
    /// Require an AIR-only module, with records projected to lexical tuples.
    #[serde(default)]
    pub standalone_air: bool,
    /// Widen host floats before HIR emission.
    #[serde(default)]
    pub host_float_widen: bool,
    /// Legacy MIR lowering profile spellings; `range_guard_i64_edges: false` is refused fail-closed.
    #[serde(default)]
    pub mir_options: Option<MirOptions>,
    /// Optional KIR target profile for KIR tier preparation.
    #[serde(default)]
    pub kir_target: Option<String>,
    /// Optional in-file `.fab` section this plugin can splice with `emit --cache`.
    #[serde(default)]
    pub cache_section: Option<CacheSection>,
    /// Optional versioned test-emission capability descriptor (`--with-tests`).
    #[serde(default)]
    pub test_emission: Option<TestEmissionCapabilities>,
}

/// MIR profile, accepting legacy option names or a map of explicit boolean settings.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum MirOptions {
    Names(Vec<String>),
    Settings(
        #[serde(deserialize_with = "deserialize_unique_map")]
        std::collections::BTreeMap<String, bool>,
    ),
}

fn deserialize_unique_map<'de, D, T>(
    deserializer: D,
) -> Result<std::collections::BTreeMap<String, T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    struct UniqueMapVisitor<T>(std::marker::PhantomData<T>);
    impl<'de, T: serde::Deserialize<'de>> serde::de::Visitor<'de> for UniqueMapVisitor<T> {
        type Value = std::collections::BTreeMap<String, T>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a map with unique keys")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut values = std::collections::BTreeMap::new();
            while let Some((name, value)) = map.next_entry::<String, T>()? {
                if values.insert(name.clone(), value).is_some() {
                    return Err(serde::de::Error::custom(format!("duplicate key `{name}`")));
                }
            }
            Ok(values)
        }
    }
    deserializer.deserialize_map(UniqueMapVisitor(std::marker::PhantomData))
}

#[derive(Deserialize)]
struct RawTestEmissionCapabilities {
    version: u32,
    #[serde(default)]
    supported: bool,
    #[serde(default)]
    layouts: Vec<String>,
    #[serde(default)]
    supports_entryless_library: bool,
    #[serde(default)]
    supports_test_only_inputs: bool,
    #[serde(default)]
    manifest_filenames: Vec<String>,
}

impl TryFrom<RawTestEmissionCapabilities> for TestEmissionCapabilities {
    type Error = String;

    fn try_from(raw: RawTestEmissionCapabilities) -> Result<Self, Self::Error> {
        let mut layouts = Vec::with_capacity(raw.layouts.len());
        for word in raw.layouts {
            let layout = TestOutputLayout::parse(&word).ok_or_else(|| {
                format!("unknown test_emission layout `{word}`; expected `inline` or `companion`")
            })?;
            layouts.push(layout);
        }
        let caps = Self {
            version: raw.version,
            supported: raw.supported,
            layouts,
            supports_entryless_library: raw.supports_entryless_library,
            supports_test_only_inputs: raw.supports_test_only_inputs,
            manifest_filenames: raw.manifest_filenames,
        };
        caps.validate()?;
        Ok(caps)
    }
}

#[derive(Deserialize)]
struct RawCapabilities {
    protocol_version: u32,
    target: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    output_extension: String,
    #[serde(default)]
    supports_package: bool,
    #[serde(default)]
    supports_rational: bool,
    #[serde(default)]
    supports_build: bool,
    #[serde(default)]
    distinct_build_verb: bool,
    #[serde(default)]
    package_files_v1: bool,
    #[serde(default)]
    package_omit_local_providers: bool,
    #[serde(default)]
    package_compact_hir: bool,
    #[serde(default)]
    package_bfab_versions: Vec<u16>,
    #[serde(default)]
    package_module_digests: bool,
    #[serde(default)]
    library_output_extension: Option<String>,
    #[serde(default)]
    supports_emit_library: bool,
    #[serde(default)]
    supports_run: bool,
    input_tiers: Vec<RawTierRequest>,
    #[serde(default, deserialize_with = "deserialize_unique_map")]
    schema_versions: std::collections::BTreeMap<String, RawSchemaVersions>,
    #[serde(default)]
    standalone_air: bool,
    #[serde(default)]
    host_float_widen: bool,
    #[serde(default)]
    mir_options: Option<MirOptions>,
    #[serde(default)]
    kir_target: Option<String>,
    #[serde(default)]
    cache_section: Option<String>,
    #[serde(default)]
    test_emission: Option<RawTestEmissionCapabilities>,
}

impl TryFrom<RawCapabilities> for Capabilities {
    type Error = String;

    fn try_from(raw: RawCapabilities) -> Result<Self, Self::Error> {
        let mut input_tiers = Vec::with_capacity(raw.input_tiers.len());
        for request in raw.input_tiers {
            let (word, version, obj_versions, obj_format, obj_formats, obj_features) = match request
            {
                RawTierRequest::Object {
                    tier,
                    schema_version,
                    schema_versions,
                    format,
                    formats,
                    features,
                } => (
                    tier,
                    schema_version,
                    schema_versions,
                    format,
                    formats,
                    features,
                ),
                RawTierRequest::Word(tier) => (tier, None, None, None, None, None),
            };
            let tier = Tier::parse(&word).ok_or_else(|| {
                format!("unknown input tier `{word}`; expected hir, air, mir, lir or kir")
            })?;
            let mut legacy_set = std::collections::BTreeSet::new();
            let mapped = raw.schema_versions.get(&word);
            if let (Some(v), Some(RawSchemaVersions::Single(m))) = (version, mapped)
                && v != *m
            {
                return Err(format!("conflicting schema versions for tier `{word}`"));
            }
            if let Some(v) = version {
                legacy_set.insert(v);
            }
            if let Some(vs) = obj_versions {
                if vs.is_empty() {
                    return Err(format!(
                        "tier `{word}` declares an empty `schema_versions` list"
                    ));
                }
                legacy_set.extend(vs);
            }
            match mapped {
                Some(RawSchemaVersions::Single(m)) => {
                    legacy_set.insert(*m);
                }
                Some(RawSchemaVersions::Many(ms)) => {
                    if ms.is_empty() {
                        return Err(format!(
                            "tier `{word}` declares an empty `schema_versions` list"
                        ));
                    }
                    legacy_set.extend(ms.iter().copied());
                }
                None => {}
            }
            let mut format_set = std::collections::BTreeSet::new();
            if let Some(f) = obj_format {
                if f == 0 {
                    return Err(format!("tier `{word}` canonical `format` must be >= 1"));
                }
                format_set.insert(f);
            }
            if let Some(fs) = obj_formats {
                if fs.is_empty() {
                    return Err(format!("tier `{word}` declares an empty `formats` list"));
                }
                if fs.contains(&0) {
                    return Err(format!(
                        "tier `{word}` canonical `formats` entries must be >= 1"
                    ));
                }
                if let Some(f) = obj_format
                    && !fs.contains(&f)
                {
                    return Err(format!("conflicting canonical formats for tier `{word}`"));
                }
                format_set.extend(fs);
            }
            if legacy_set.is_empty() && format_set.is_empty() {
                return Err(format!(
                    "tier `{word}` must declare an explicit `schema_version` or `formats`"
                ));
            }
            let mut feature_set = std::collections::BTreeSet::new();
            if let Some(feats) = obj_features {
                for tag in feats {
                    if !valid_feature_tag(&tag) {
                        return Err(format!(
                            "invalid feature tag `{tag}` for tier `{word}`; expected `^[a-z][a-z0-9-]*-v[1-9][0-9]*$`"
                        ));
                    }
                    feature_set.insert(tag);
                }
            }
            if input_tiers.iter().any(|r: &TierRequest| r.tier == tier) {
                return Err(format!("duplicate input tier `{word}`"));
            }
            let schema_versions: Vec<u32> = legacy_set.into_iter().collect();
            let schema_version = schema_versions.last().copied().unwrap_or(0);
            input_tiers.push(TierRequest {
                tier,
                schema_version,
                schema_versions,
                formats: format_set.into_iter().collect(),
                features: feature_set.into_iter().collect(),
            });
        }
        for word in raw.schema_versions.keys() {
            if !input_tiers
                .iter()
                .any(|request| request.tier.spelling() == word)
            {
                return Err(format!("schema version for undeclared input tier `{word}`"));
            }
        }
        let cache_section = match raw.cache_section.as_deref() {
            None => None,
            Some(word) => Some(CacheSection::parse(word).ok_or_else(|| {
                format!("unsupported cache_section `{word}`; expected `lean model`")
            })?),
        };
        let test_emission = raw
            .test_emission
            .map(TestEmissionCapabilities::try_from)
            .transpose()?;
        Ok(Self {
            protocol_version: raw.protocol_version,
            target: raw.target,
            description: raw.description,
            output_extension: raw.output_extension,
            supports_package: raw.supports_package,
            supports_rational: raw.supports_rational,
            supports_build: raw.supports_build,
            distinct_build_verb: raw.distinct_build_verb,
            package_files_v1: raw.package_files_v1,
            package_omit_local_providers: raw.package_omit_local_providers,
            package_compact_hir: raw.package_compact_hir,
            package_bfab_versions: raw.package_bfab_versions,
            package_module_digests: raw.package_module_digests,
            library_output_extension: raw.library_output_extension,
            supports_emit_library: raw.supports_emit_library,
            supports_run: raw.supports_run,
            input_tiers,
            standalone_air: raw.standalone_air,
            host_float_widen: raw.host_float_widen,
            mir_options: raw.mir_options,
            kir_target: raw.kir_target,
            cache_section,
            test_emission,
        })
    }
}

pub fn safe_extension(value: &str) -> Option<&str> {
    let extension = value.strip_prefix('.').unwrap_or(value);
    (value != "."
        && extension
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
    .then_some(extension)
}

impl Capabilities {
    /// Whether the descriptor supplies a safe single-file build artifact extension.
    pub fn build_extension(&self) -> Option<&str> {
        safe_extension(&self.output_extension)
    }

    /// Whether this plugin explicitly advertises `--with-tests` support.
    #[must_use]
    pub fn supports_tests(&self) -> bool {
        self.test_emission
            .as_ref()
            .is_some_and(|tests| tests.supported)
    }

    /// Negotiate `--with-tests` input transport, output layout, and bundle-verb dispatch
    /// separately against this plugin's capability descriptor, failing closed with a structured
    /// [`TestEmissionRefusal`] for unsupported targets, layouts, or destination conflicts.
    pub fn negotiate_test_emission(
        &self,
        request: TestEmissionRequest,
    ) -> Result<NegotiatedTestEmission, TestEmissionRefusal> {
        use crate::exit_status::{CONFIG, UNAVAILABLE};
        let Some(tests) = self.test_emission.as_ref().filter(|caps| caps.supported) else {
            return Err(TestEmissionRefusal::new(
                UNAVAILABLE,
                &self.target,
                "unsupported",
                format!("{}_test_emission_unsupported", self.target),
                Some("test_emission"),
                format!(
                    "plugin `{}` does not advertise test-emission support for `--with-tests`",
                    self.target
                ),
            ));
        };
        // Re-validate for defense-in-depth when callers construct or mutate `Capabilities`
        // directly in Rust without going through `TryFrom<RawCapabilities>`.
        if let Err(err) = tests.validate() {
            return Err(TestEmissionRefusal::new(
                CONFIG,
                &self.target,
                "config",
                "invalid_test_emission_capability",
                Some("test_emission"),
                err,
            ));
        }

        // Negotiate input transport independently of output layout and destination:
        // even inline single-artifact output needs the package envelope when a named
        // source file carries a sibling `+++ faber test` section.
        let input_transport = if request.is_package
            || request.has_multiple_units
            || request.entryless_library
            || request.test_only
        {
            InputTransport::PackageEnvelope
        } else {
            InputTransport::SingleDocument
        };
        if input_transport == InputTransport::PackageEnvelope {
            if !self.supports_package {
                return Err(TestEmissionRefusal::new(
                    UNAVAILABLE,
                    &self.target,
                    "unsupported",
                    "test_package_envelope_unsupported",
                    Some("input_transport"),
                    format!(
                        "plugin `{}` does not support package envelope input transport required for `--with-tests`",
                        self.target
                    ),
                ));
            }
            if let Some(tier_req) = self
                .input_tiers
                .iter()
                .find(|tier_req| matches!(tier_req.tier, Tier::Air | Tier::Lir))
            {
                return Err(TestEmissionRefusal::new(
                    UNAVAILABLE,
                    &self.target,
                    "unsupported",
                    "test_package_tier_unsupported",
                    Some(tier_req.tier.spelling()),
                    format!(
                        "external {} tier preparation does not support package envelope transport for `--with-tests`",
                        tier_req.tier.spelling()
                    ),
                ));
            }
        }

        if request.entryless_library && !tests.supports_entryless_library {
            return Err(TestEmissionRefusal::new(
                UNAVAILABLE,
                &self.target,
                "unsupported",
                "test_entryless_library_unsupported",
                Some("supports_entryless_library"),
                format!(
                    "plugin `{}` does not support entryless `--library --with-tests` output",
                    self.target
                ),
            ));
        }
        if request.test_only && !tests.supports_test_only_inputs {
            return Err(TestEmissionRefusal::new(
                UNAVAILABLE,
                &self.target,
                "unsupported",
                "test_only_input_unsupported",
                Some("supports_test_only_inputs"),
                format!(
                    "plugin `{}` does not support test-only inputs (`*.proba` / test-only `.fab`)",
                    self.target
                ),
            ));
        }

        let output_layout = match request.requested_layout {
            Some(layout) => {
                if !tests.supports_layout(layout) {
                    return Err(TestEmissionRefusal::new(
                        UNAVAILABLE,
                        &self.target,
                        "unsupported",
                        format!("test_layout_{}_unsupported", layout.spelling()),
                        Some(layout.spelling()),
                        format!(
                            "plugin `{}` does not support `{}` test output layout",
                            self.target,
                            layout.spelling()
                        ),
                    ));
                }
                layout
            }
            None => match request.destination {
                OutputDestination::Stdout | OutputDestination::SingleFile => {
                    if tests.supports_layout(TestOutputLayout::Inline) {
                        TestOutputLayout::Inline
                    } else {
                        return Err(TestEmissionRefusal::companion_requires_out_dir(
                            &self.target,
                        ));
                    }
                }
                OutputDestination::BundleDir => {
                    if tests.supports_layout(TestOutputLayout::Companion) && self.package_files_v1 {
                        TestOutputLayout::Companion
                    } else if tests.supports_layout(TestOutputLayout::Inline) {
                        TestOutputLayout::Inline
                    } else {
                        return Err(TestEmissionRefusal::companion_requires_bundle_transport(
                            &self.target,
                        ));
                    }
                }
            },
        };

        let use_bundle_verb = match output_layout {
            TestOutputLayout::Companion => {
                if request.destination != OutputDestination::BundleDir {
                    return Err(TestEmissionRefusal::companion_requires_out_dir(
                        &self.target,
                    ));
                }
                if !self.package_files_v1 || !self.supports_build || !self.distinct_build_verb {
                    return Err(TestEmissionRefusal::companion_requires_bundle_transport(
                        &self.target,
                    ));
                }
                true
            }
            TestOutputLayout::Inline => {
                request.destination == OutputDestination::BundleDir
                    && self.package_files_v1
                    && (request.is_package
                        || request.entryless_library
                        || request.test_only
                        || request.has_multiple_units)
            }
        };

        Ok(NegotiatedTestEmission {
            version: tests.version,
            input_transport,
            output_layout,
            use_bundle_verb,
        })
    }

    /// CLI dispatch wrapper around [`Self::negotiate_test_emission`] returning [`Failure`].
    pub fn check_test_emission(
        &self,
        request: TestEmissionRequest,
    ) -> Result<NegotiatedTestEmission, Failure> {
        self.negotiate_test_emission(request)
            .map_err(TestEmissionRefusal::into_failure)
    }

    /// Highest mutually supported BFAB container format version for HIR-only package transport.
    ///
    /// Returns `None` when the plugin does not support packages, does not request the `hir` tier,
    /// or shares no supported BFAB version with this host.
    pub fn negotiate_package_bfab_version(&self) -> Option<u16> {
        if !self.supports_package || !self.input_tiers.iter().any(|r| r.tier == Tier::Hir) {
            return None;
        }
        self.package_bfab_versions
            .iter()
            .copied()
            .filter(|version| SUPPORTED_PACKAGE_BFAB_VERSIONS.contains(version))
            .max()
    }

    pub fn supports_single_dispatch(&self) -> bool {
        self.check_dispatch(false, false, Tier::preparation_available)
            .is_ok()
    }

    pub fn supports_package_dispatch(&self) -> bool {
        self.check_dispatch(true, false, Tier::preparation_available)
            .is_ok()
    }

    /// Whether this plugin emits relocatable native objects (`.o`) over `lir`
    /// for host-owned linking via `faber build --target <name>` and `faber run --target <name>`.
    #[must_use]
    pub fn is_host_linked_object_emitter(&self) -> bool {
        self.output_extension == "o"
            && !self.supports_build
            && !self.distinct_build_verb
            && self.input_tiers.iter().any(|req| req.tier == Tier::Lir)
    }

    pub fn supports_build_dispatch(&self) -> bool {
        [false, true].into_iter().any(|package| {
            self.check_dispatch(package, true, Tier::preparation_available)
                .is_ok()
        })
    }

    pub fn check_host_run(
        &self,
        package: bool,
        tier_available: fn(Tier) -> bool,
    ) -> Result<(), Failure> {
        self.check_dispatch(package, true, tier_available)?;
        if self.is_host_linked_object_emitter() {
            return Ok(());
        }
        if !matches!(self.target.as_str(), "go" | "swift" | "python") {
            return Err(Failure::new(
                crate::exit_status::UNAVAILABLE,
                format!("host-managed run is not supported for {}", self.target),
            ));
        }
        if !self.distinct_build_verb {
            return Err(Failure::new(
                crate::exit_status::UNAVAILABLE,
                format!(
                    "{} run requires a modern emitter with a distinct build verb; upgrade faber-emit-{}",
                    match self.target.as_str() {
                        "go" => "Go",
                        "python" => "Python",
                        _ => "Swift",
                    },
                    self.target
                ),
            ));
        }
        Ok(())
    }

    pub fn supports_host_run(&self) -> bool {
        cfg!(feature = "run")
            && [false, true].into_iter().any(|package| {
                self.check_host_run(package, Tier::preparation_available)
                    .is_ok()
            })
    }

    /// Admit the exact route before preparing any tier or deriving a build output path.
    /// Return the negotiated extension for a build, including the empty extension if requested.
    pub fn check_dispatch(
        &self,
        package: bool,
        build: bool,
        tier_available: fn(Tier) -> bool,
    ) -> Result<Option<&str>, Failure> {
        let (extension, _) = self.check_dispatch_negotiated(
            package,
            build,
            tier_available,
            HostTierSupport::current,
            &[],
        )?;
        Ok(extension)
    }

    /// Admit a route, negotiate wire family and version for every tier, and verify
    /// `program_requires ⊆ emitter.features` before preparing any tier or opening plugin stdin.
    pub fn check_dispatch_negotiated(
        &self,
        package: bool,
        build: bool,
        tier_available: fn(Tier) -> bool,
        host_support: impl Fn(Tier, bool) -> HostTierSupport,
        program_requires: &[(Tier, &[RequiredFeature])],
    ) -> Result<(Option<&str>, Vec<NegotiatedTier>), Failure> {
        use crate::exit_status::{CONFIG, UNAVAILABLE};
        if package && !self.supports_package {
            return Err(Failure::new(
                UNAVAILABLE,
                format!("plugin `{}` does not support packages", self.target),
            ));
        }
        // Whole-program package LIR is admitted when the plugin declares `supports_package: true`;
        // AIR stays on the single-document multi-tier path until per-module package seams exist.
        if package
            && let Some(request) = self
                .input_tiers
                .iter()
                .find(|request| request.tier == Tier::Air)
        {
            return Err(Failure::new(
                UNAVAILABLE,
                format!(
                    "external {} tier preparation does not support packages",
                    request.tier.spelling()
                ),
            ));
        }
        if let Some(request) = self
            .input_tiers
            .iter()
            .find(|request| !tier_available(request.tier))
        {
            let message = if package {
                "external package tier preparation is unavailable".to_owned()
            } else {
                format!(
                    "external {} tier preparation is unavailable",
                    request.tier.spelling()
                )
            };
            return Err(Failure::new(UNAVAILABLE, message));
        }
        let negotiated = self.negotiate_tiers(package, host_support)?;
        for tier_sel in &negotiated {
            for (req_tier, reqs) in program_requires {
                if *req_tier == tier_sel.tier {
                    self.check_tier_features(*tier_sel, reqs)
                        .map_err(|diag| Failure::coded(&diag))?;
                }
            }
        }
        if !build {
            return Ok((None, negotiated));
        }
        if !self.supports_build && !self.is_host_linked_object_emitter() {
            return Err(Failure::new(
                UNAVAILABLE,
                format!("plugin `{}` does not support build", self.target),
            ));
        }
        self.build_extension()
            .map(|ext| (Some(ext), negotiated))
            .ok_or_else(|| Failure::new(CONFIG, "plugin build requires a safe output_extension"))
    }

    /// Validate the descriptor independently of an invocation. MIR may advertise either exact
    /// wire schema, but the selected route must then explicitly admit that version.
    pub fn validate(&self) -> Result<(), String> {
        if self.target == "python" && (!self.package_files_v1 || self.output_extension != "py") {
            return Err("Python requires a package_files_v1 emitter with py extension".to_owned());
        }
        let allows_library_bundle = self
            .test_emission
            .as_ref()
            .is_some_and(|tests| tests.supported && tests.supports_entryless_library);
        if self.package_files_v1
            && (!self.supports_package
                || !self.supports_build
                || !self.distinct_build_verb
                || (self.library_output_extension.is_some() && !allows_library_bundle)
                || self.input_tiers.iter().all(|r| r.tier == Tier::Kir))
        {
            return Err("package_files_v1 requires a distinct package build without library mode (unless test_emission.supports_entryless_library is enabled) and a per-module tier".to_owned());
        }
        if let Some(tests) = &self.test_emission {
            tests.validate()?;
            if tests.supported {
                if tests.supports_layout(TestOutputLayout::Companion)
                    && (!self.package_files_v1
                        || !self.supports_package
                        || !self.supports_build
                        || !self.distinct_build_verb)
                {
                    return Err("test_emission companion layout requires package_files_v1 with distinct package build support".to_owned());
                }
                if !tests.manifest_filenames.is_empty() && !self.package_files_v1 {
                    return Err(
                        "test_emission manifest_filenames requires package_files_v1 support"
                            .to_owned(),
                    );
                }
                if tests.supports_entryless_library
                    && (!self.supports_package || !self.supports_build || !self.distinct_build_verb)
                {
                    return Err("test_emission supports_entryless_library requires package and distinct build support".to_owned());
                }
            }
        }
        if self.protocol_version != PROTOCOL_MAJOR {
            return Err(format!(
                "plugin protocol version {} is unsupported; this faber speaks {PROTOCOL_MAJOR}",
                self.protocol_version
            ));
        }
        if self.target == "sexp"
            && (self.input_tiers.len() != 2
                || !self.input_tiers.iter().any(|t| t.tier == Tier::Hir)
                || !self.input_tiers.iter().any(|t| {
                    t.tier == Tier::Mir && t.legacy_versions().contains(&PACKAGE_MIR_SCHEMA)
                })
                || !self.supports_build
                || !self.supports_package
                || self.output_extension != "rkt")
        {
            return Err("sexp requires a Racket plugin with HIR and self-contained MIR for files and packages".to_owned());
        }
        if self.target == "stablehlo"
            && (!self.standalone_air
                || self.input_tiers.len() != 1
                || self.supports_build
                || self.supports_package
                || self.supports_run
                || self.output_extension != "mlir")
        {
            return Err(
                "stablehlo requires an emit-only MLIR plugin with standalone_air support"
                    .to_owned(),
            );
        }
        if self.standalone_air && !self.input_tiers.iter().any(|t| t.tier == Tier::Air) {
            return Err("standalone_air requires the air tier".to_owned());
        }
        if self.input_tiers.is_empty() {
            return Err("plugin advertises no input_tiers".to_owned());
        }
        if let Some(extension) = &self.library_output_extension {
            if !self.supports_package
                || !self.supports_build
                || !self.distinct_build_verb
                || safe_extension(extension).is_none_or(str::is_empty)
            {
                return Err("entryless library support requires a safe library_output_extension, package and distinct build support".to_owned());
            }
        }
        self.check_route_schema(false)
            .or_else(|single_error| self.check_route_schema(true).map_err(|_| single_error))
    }

    pub fn check_route_schema(&self, package: bool) -> Result<(), String> {
        self.negotiate_tiers(package, HostTierSupport::current)
            .map(|_| ())
    }

    /// Negotiate wire family and version for every declared input tier.
    ///
    /// Prefers canonical `format` majors over legacy sequential schemas when both host and plugin
    /// support canonical, and selects the highest mutually supported version within the chosen
    /// family. Fails closed with `E1933` if any tier has disjoint supported versions.
    pub fn negotiate_tiers(
        &self,
        package: bool,
        host_support: impl Fn(Tier, bool) -> HostTierSupport,
    ) -> Result<Vec<NegotiatedTier>, String> {
        let mut negotiated = Vec::with_capacity(self.input_tiers.len());
        for request in &self.input_tiers {
            let support = host_support(request.tier, package);
            let legacy = request.legacy_versions();
            if let Some(selected) = support.negotiate(request.tier, legacy, &request.formats) {
                negotiated.push(selected);
                continue;
            }
            let (plugin_version, host_version, family) =
                if let (Some(&plugin_fmt), Some(&host_fmt)) = (
                    request.formats.last(),
                    support.canonical_formats.iter().max(),
                ) {
                    (plugin_fmt, host_fmt, WireFamily::Canonical)
                } else if let Some(&plugin_legacy) = legacy.last() {
                    (
                        plugin_legacy,
                        support
                            .legacy_schemas
                            .first()
                            .copied()
                            .unwrap_or_else(|| request.tier.expected_schema(package)),
                        WireFamily::Legacy,
                    )
                } else {
                    let plugin_fmt = request.formats.last().copied().unwrap_or(0);
                    let host_fmt = support
                        .canonical_formats
                        .iter()
                        .max()
                        .copied()
                        .unwrap_or_else(|| request.tier.expected_schema(package));
                    (plugin_fmt, host_fmt, WireFamily::Canonical)
                };
            let mut diagnostic =
                radix_codegen_shared::emitter_operation::schema_mismatch_diagnostic(
                    &self.target,
                    request.tier.spelling(),
                    plugin_version,
                    host_version,
                    package,
                );
            if family == WireFamily::Canonical {
                diagnostic = diagnostic.with_arg("family", family.spelling());
            }
            return Err(
                radix_codegen_shared::emitter_operation::schema_diagnostic_text(&diagnostic),
            );
        }
        Ok(negotiated)
    }

    /// Check `program_requires ⊆ emitter.features` for one negotiated tier.
    pub fn check_tier_features(
        &self,
        negotiated: NegotiatedTier,
        program_requires: &[RequiredFeature],
    ) -> Result<(), radix_diagnostics::Diagnostic> {
        let emitter_features = self
            .input_tiers
            .iter()
            .find(|request| request.tier == negotiated.tier)
            .map_or(&[][..], |request| request.features.as_slice());
        radix_codegen_shared::emitter_operation::check_required_features(
            &self.target,
            negotiated.tier.spelling(),
            negotiated.family.spelling(),
            negotiated.version,
            program_requires,
            emitter_features,
        )
    }

    /// Refuse negotiated lowering profiles this host cannot prepare.
    ///
    /// Canonical MIR always guards default `numerus` (`i64`) range edges. Legacy
    /// `mir_options: { range_guard_i64_edges: false }` requests and unknown MIR options
    /// fail closed before opening plugin stdin.
    /// `kir_target` is honored for the KIR tier and required with it.
    pub fn check_profiles(&self) -> Result<(), String> {
        let requests = |tier: Tier| self.input_tiers.iter().any(|r| r.tier == tier);
        if requests(Tier::Mir)
            && let Some(options) = &self.mir_options
        {
            match options {
                MirOptions::Names(names) => {
                    if let Some(option) = names
                        .iter()
                        .find(|name| name.as_str() != "range_guard_i64_edges")
                    {
                        return Err(format!("unsupported MIR lowering option `{option}`"));
                    }
                }
                MirOptions::Settings(settings) => {
                    if let Some(option) = settings
                        .keys()
                        .find(|name| name.as_str() != "range_guard_i64_edges")
                    {
                        return Err(format!("unsupported MIR lowering option `{option}`"));
                    }
                    if settings.get("range_guard_i64_edges") == Some(&false) {
                        return Err(
                            "refused legacy MIR lowering option `range_guard_i64_edges: false`: \
                             canonical MIR always guards default i64 range edges"
                                .to_owned(),
                        );
                    }
                }
            }
        }
        if requests(Tier::Kir) && self.kir_target.is_none() {
            return Err(
                "plugin requests the kir tier but its descriptor names no `kir_target` profile"
                    .to_owned(),
            );
        }
        #[cfg(feature = "kir")]
        if requests(Tier::Kir)
            && let Some(profile) = &self.kir_target
            && radix_kir::Target::builtin(&radix_kir::target::TargetId::new(profile)).is_none()
        {
            return Err(format!("unsupported KIR target profile `{profile}`"));
        }
        Ok(())
    }

    /// KIR target profile to request, only meaningful when the descriptor asks for KIR.
    pub fn kir_profile(&self) -> Option<&str> {
        self.kir_target.as_deref()
    }

    /// Refuse a descriptor that names another target than the binary was asked about.
    ///
    /// Discovery locates `faber-emit-<name>` by file name; the descriptor must serve the same
    /// name, so a misinstalled binary fails closed instead of receiving another target's IR.
    pub fn check_target(&self, expected: &str) -> Result<(), String> {
        if self.target != expected {
            return Err(format!(
                "plugin declares target `{}`, but this request is `{expected}`",
                self.target
            ));
        }
        Ok(())
    }
}

/// One structured refusal record written by a plugin to stderr.
#[derive(Debug, Deserialize)]
pub struct Refusal {
    pub kind: String,
    pub category: String,
    // Optional extension fields must not affect older refusal records.
    #[serde(default)]
    pub target: serde_json::Value,
    #[serde(default)]
    pub issue: serde_json::Value,
    #[serde(default)]
    pub shape: Option<String>,
    pub message: String,
    #[serde(default)]
    pub span: Option<RefusalSpan>,
    #[serde(default)]
    pub file: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum RefusalSpan {
    Text(String),
    Bytes { start: u32, end: u32 },
}

impl Refusal {
    /// Render through the ordinary diagnostic stream, preserving category, message, and location.
    pub fn render(&self) -> String {
        radix_diagnostics::render_plain(&self.diagnostic(None))
    }

    pub fn diagnostic(&self, unsupported_target: Option<&str>) -> radix_diagnostics::Diagnostic {
        let mut text = format!("[{}] {}", self.category, self.message);
        if let Some(shape) = &self.shape {
            text.push_str(&format!(" [{shape}]"));
        }
        if let Some(RefusalSpan::Text(span)) = &self.span {
            text.push_str(&format!(" ({span})"));
        }
        let mut diagnostic = match unsupported_target {
            Some(target) => radix_diagnostics::Diagnostic::codegen_error(&text)
                .with_arg("target", target)
                .with_arg("issue", "codegen_unsupported_not_yet"),
            None => radix_diagnostics::Diagnostic::new(radix_diagnostics::Severity::Error, text),
        };
        if let Some(file) = &self.file {
            diagnostic = diagnostic.with_file(file);
        }
        if let Some(RefusalSpan::Bytes { start, end }) = self.span.as_ref()
            && start <= end
        {
            diagnostic = diagnostic.with_span(radix_diagnostics::Span::new(*start, *end));
        }
        diagnostic
    }

    /// Whether this record is a refusal the diagnostic stream should render.
    ///
    /// A JSON record with another `kind` is not a refusal; it passes through stderr verbatim.
    pub fn is_refusal(&self) -> bool {
        matches!(self.kind.as_str(), "refusal" | "target_refusal")
    }
}

/// Run `<plugin> capabilities` and validate the descriptor against the requested target name.
pub fn capabilities(path: &Path, expected_target: &str) -> Result<Capabilities, Failure> {
    let (success, status_code, status_label, stdout, stderr) =
        if let Some(emitter) = in_process_emitter(path) {
            match emitter.capabilities_json() {
                Ok(json) => (
                    true,
                    0,
                    "exit status: 0".to_owned(),
                    json.into_bytes(),
                    Vec::new(),
                ),
                Err(err) => {
                    let status = i32::from(err.status());
                    (
                        false,
                        status,
                        format!("exit status: {status}"),
                        Vec::new(),
                        err.to_stderr_bytes(),
                    )
                }
            }
        } else {
            let output = Command::new(path)
                .arg("capabilities")
                .stdin(Stdio::null())
                .output()
                .map_err(|error| {
                    Failure::new(
                        crate::exit_status::UNAVAILABLE,
                        format!("cannot run `{} capabilities`: {error}", path.display()),
                    )
                })?;
            (
                output.status.success(),
                child_failure_status(output.status),
                output.status.to_string(),
                output.stdout,
                output.stderr,
            )
        };
    let refused = render_plugin_stderr(&stderr)
        .map_err(|error| format!("cannot write plugin diagnostics: {error}"))?;
    if !success || refused {
        let code = if status_code == 0 {
            crate::exit_status::SOFTWARE
        } else {
            status_code
        };
        return Err(Failure::new(
            code,
            format!(
                "`{} capabilities` failed ({status_label}){}",
                path.display(),
                if refused { " (plugin refusal)" } else { "" }
            ),
        ));
    }
    let caps: Capabilities = serde_json::from_slice(&stdout).map_err(|error| {
        format!(
            "invalid capabilities JSON from `{}`: {error}",
            path.display()
        )
    })?;
    caps.validate()?;
    caps.check_target(canonical_external_target(expected_target))?;
    caps.check_profiles()?;
    Ok(caps)
}

/// Extract each `+++ sexp <tier>` section from a document, plus its `+++ toml` header.
pub fn split_document(text: &str) -> (Option<String>, Vec<(String, String)>) {
    let mut header = None;
    let mut sections = Vec::new();
    let mut marker: Option<String> = None;
    let mut body = String::new();
    for line in text.lines() {
        let trimmed = line.trim_end();
        if trimmed.starts_with("+++") {
            if let Some(current) = marker.take() {
                if current == "toml" {
                    header = Some(std::mem::take(&mut body));
                } else {
                    sections.push((current, std::mem::take(&mut body)));
                }
            } else {
                body.clear();
            }
            marker = Some(trimmed.trim_start_matches("+++").trim().to_owned());
            continue;
        }
        if marker.is_some() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some(current) = marker {
        if current == "toml" {
            header = Some(body);
        } else {
            sections.push((current, body));
        }
    }
    (header, sections)
}

/// Bundle the prepared tier documents into one `.fab` document.
pub fn bundle(tier_documents: &[(Tier, String)]) -> Result<String, String> {
    let mut header: Option<String> = None;
    let mut sections: Vec<(String, String)> = Vec::new();
    for (tier, text) in tier_documents {
        let (doc_header, doc_sections) = split_document(text);
        if header.is_none() {
            header = doc_header;
        }
        let marker = format!("sexp {}", tier.spelling());
        let mut matches = doc_sections.into_iter().filter(|(name, _)| {
            name == &marker
                || name
                    .strip_prefix(&marker)
                    .is_some_and(|rest| rest.starts_with(' '))
        });
        let (_, section) = matches.next().ok_or_else(|| {
            format!(
                "prepared document has no `+++ sexp {}` section",
                tier.spelling()
            )
        })?;
        if *tier == Tier::Air {
            if matches.next().is_some() {
                return Err("prepared document has duplicate `+++ sexp air` sections".to_owned());
            }
            validate_air_document(&section)?;
        }
        sections.push((tier.spelling().to_owned(), section));
    }
    let mut output = String::new();
    output.push_str("+++ toml\n");
    output.push_str(header.as_deref().unwrap_or("").trim_end());
    output.push('\n');
    for (name, body) in sections {
        output.push_str(&format!("\n+++ sexp {name}\n"));
        output.push_str(body.trim_end_matches('\n'));
        output.push('\n');
    }
    Ok(output)
}

/// A dispatch failure with the CLI exit class that owns it.
#[derive(Debug)]
pub struct Failure {
    pub message: String,
    pub status: i32,
    pub rendered: bool,
}

impl Failure {
    pub fn new(status: i32, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            status,
            rendered: false,
        }
    }

    pub fn unsupported(diagnostic: &radix_diagnostics::Diagnostic) -> Self {
        Self {
            message: radix_diagnostics::render_plain(diagnostic),
            status: crate::exit_status::DATA_ERROR,
            rendered: true,
        }
    }

    /// Wrap a structured [`Refusal`] record with its owning CLI exit status.
    pub fn refusal(status: i32, refusal: &Refusal) -> Self {
        Self {
            message: refusal.render(),
            status,
            rendered: true,
        }
    }

    /// Preserve a diagnostic's code, structured arguments, and message across host APIs
    /// that do not carry a loaded locale pack.
    pub fn coded(diagnostic: &radix_diagnostics::Diagnostic) -> Self {
        Self {
            message: radix_codegen_shared::emitter_operation::schema_diagnostic_text(diagnostic),
            status: crate::exit_status::DATA_ERROR,
            rendered: true,
        }
    }

    pub fn report(&self) {
        if self.rendered {
            eprintln!("{self}");
        } else {
            eprintln!("error: {self}");
        }
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::new(crate::exit_status::SOFTWARE, message)
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.message.fmt(f)
    }
}

impl std::ops::Deref for Failure {
    type Target = str;
    fn deref(&self) -> &str {
        &self.message
    }
}

/// Parse refusal records from plugin stderr.
///
/// Each line with nonempty JSON `category` and `message` fields and a refusal `kind` is a
/// refusal; the remaining lines are returned verbatim so their text is never swallowed.
pub fn parse_refusals(stderr: &str) -> (Vec<Refusal>, Vec<String>) {
    let mut refusals = Vec::new();
    let mut other = Vec::new();
    for line in stderr.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<Refusal>(trimmed) {
            Ok(refusal)
                if refusal.is_refusal()
                    && !refusal.category.trim().is_empty()
                    && !refusal.message.trim().is_empty() =>
            {
                refusals.push(refusal)
            }
            _ => other.push(line.to_owned()),
        }
    }
    (refusals, other)
}

/// A protocol-1 emitter can report an unsupported operation with exit 2,
/// empty stdout, and exactly one target-bound not_yet record. Keep mixed
/// diagnostics, incompatible input and process failures on the ordinary path.
pub fn unsupported_emission(
    target: &str,
    code: Option<i32>,
    stdout: &[u8],
    stderr: &[u8],
) -> Option<radix_diagnostics::Diagnostic> {
    if code != Some(2) || !stdout.is_empty() {
        return None;
    }
    let record: Refusal = serde_json::from_slice(stderr).ok()?;
    if !record.is_refusal()
        || record.category != "not_yet"
        || record.target.as_str() != Some(target)
        || record.issue != format!("{target}_unsupported")
        || record.message.trim().is_empty()
    {
        return None;
    }
    Some(record.diagnostic(Some(target)))
}

/// Render every stderr line, returning whether it contained a structured refusal.
pub fn render_plugin_stderr(stderr: &[u8]) -> std::io::Result<bool> {
    let mut refused = false;
    for line in stderr.split_inclusive(|byte| *byte == b'\n') {
        let text = String::from_utf8_lossy(line);
        let (refusals, _) = parse_refusals(&text);
        if refusals.is_empty() {
            // A refusal-shaped JSON object must not publish an artifact merely because its
            // required fields were malformed or missing.
            let malformed_refusal = serde_json::from_str::<serde_json::Value>(text.trim())
                .ok()
                .is_some_and(|value| match value.get("kind") {
                    Some(kind) => match kind.as_str() {
                        Some(kind) => {
                            kind.is_empty() || matches!(kind, "refusal" | "target_refusal")
                        }
                        None => value.get("category").is_some() && value.get("message").is_some(),
                    },
                    None => value.get("category").is_some() && value.get("message").is_some(),
                });
            if malformed_refusal {
                refused = true;
                eprintln!("error: malformed plugin refusal record");
            }
            // Do not normalize ordinary plugin output, including blank lines or non-UTF-8 bytes.
            std::io::stderr().write_all(line)?;
        } else {
            refused = true;
            for refusal in refusals {
                eprintln!("{}", refusal.render());
            }
        }
    }
    Ok(refused)
}

/// Map a plugin process exit code (or `None` when terminated by signal) to a `faber` exit code.
#[must_use]
pub fn plugin_exit_failure_status(code: Option<i32>) -> i32 {
    use crate::exit_status::{
        CANT_CREATE, CONFIG, DATA_ERROR, NO_INPUT, SOFTWARE, UNAVAILABLE, USAGE,
    };
    code.filter(|code| {
        matches!(
            *code,
            USAGE | DATA_ERROR | NO_INPUT | UNAVAILABLE | SOFTWARE | CANT_CREATE | CONFIG
        )
    })
    .unwrap_or(SOFTWARE)
}

pub fn child_failure_status(status: std::process::ExitStatus) -> i32 {
    plugin_exit_failure_status(status.code())
}

/// Write registered in-process runtime modules beside a build artifact.
/// `browser.mjs` is reserved when browser glue is generated separately.
pub fn write_runtime_assets(target: &str, dir: &Path, browser_glue: bool) -> std::io::Result<()> {
    let Some(emitter) = faber_emitter_api::get(target) else {
        return Ok(());
    };
    for &(name, contents) in emitter.runtime_assets() {
        if browser_glue && name == "browser.mjs" {
            continue;
        }
        let path = Path::new(name);
        if path.components().count() != 1
            || !matches!(
                path.components().next(),
                Some(std::path::Component::Normal(_))
            )
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid runtime asset name",
            ));
        }
        std::fs::write(dir.join(path), contents)?;
    }
    Ok(())
}
