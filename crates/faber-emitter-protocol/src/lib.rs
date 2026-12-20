//! Shared external emitter plugin protocol (`faber-emit-*`).
//!
//! Shared by `faber` and `faber-device-runtime` so external emitter discovery,
//! capability negotiation, schema validation, and structured refusal parsing
//! stay in lockstep across all compilation and execution routes.

#![allow(clippy::missing_errors_doc)]

mod exit_status;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Deserialize;

/// The plugin protocol major this binary speaks. A descriptor with another major is refused.
pub const PROTOCOL_MAJOR: u32 = 1;

/// Experimental BFAB container format version supported for HIR-only package transport.
pub const PACKAGE_BFAB_V1: u16 = 1;

/// Mutually negotiable BFAB container format versions for HIR-only package transport.
pub const SUPPORTED_PACKAGE_BFAB_VERSIONS: &[u16] = &[PACKAGE_BFAB_V1];

/// Expected schema version for each prepared tier.
pub const HIR_SCHEMA: u32 = radix_hir_fhir::SCHEMA_VERSION;
/// AIR codec schema, or the discovery schema when AIR support is unavailable.
pub const AIR_SCHEMA: u32 = radix::services::air_validation::SCHEMA;
pub const MIR_SCHEMA: u32 = radix_mir::sexp::SCHEMA_VERSION as u32;
pub const PACKAGE_MIR_SCHEMA: u32 = radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION as u32;
#[cfg(feature = "lir")]
pub const LIR_SCHEMA: u32 = radix_lir::sexp::SCHEMA_VERSION as u32;
// Without the LIR lane the builtin preparation route refuses the request; this value only
// permits descriptors to be listed, never an artifact to be emitted.
#[cfg(not(feature = "lir"))]
pub const LIR_SCHEMA: u32 = 1;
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

/// A requested tier and the exact schema version the plugin expects.
///
/// A request must name `schema_version` explicitly, either in the tier object or in the
/// descriptor's `schema_versions` mapping; no schema is inferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierRequest {
    pub tier: Tier,
    pub schema_version: u32,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawTierRequest {
    Object {
        tier: String,
        schema_version: Option<u32>,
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
    /// Optional MIR lowering profile spellings (for example `range_guard_i64_edges`).
    #[serde(default)]
    pub mir_options: Option<MirOptions>,
    /// Optional KIR target profile for KIR tier preparation.
    #[serde(default)]
    pub kir_target: Option<String>,
    /// Optional in-file `.fab` section this plugin can splice with `emit --cache`.
    #[serde(default)]
    pub cache_section: Option<CacheSection>,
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
    schema_versions: std::collections::BTreeMap<String, u32>,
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
}

impl TryFrom<RawCapabilities> for Capabilities {
    type Error = String;

    fn try_from(raw: RawCapabilities) -> Result<Self, Self::Error> {
        let mut input_tiers = Vec::with_capacity(raw.input_tiers.len());
        for request in raw.input_tiers {
            let (word, version) = match request {
                RawTierRequest::Object {
                    tier,
                    schema_version,
                } => (tier, schema_version),
                RawTierRequest::Word(tier) => (tier, None),
            };
            let tier = Tier::parse(&word).ok_or_else(|| {
                format!("unknown input tier `{word}`; expected hir, air, mir, lir or kir")
            })?;
            let mapped = raw.schema_versions.get(&word).copied();
            if version.is_some() && mapped.is_some() && version != mapped {
                return Err(format!("conflicting schema versions for tier `{word}`"));
            }
            let schema_version = version.or(mapped).ok_or_else(|| {
                format!("tier `{word}` must declare an explicit `schema_version`")
            })?;
            if input_tiers.iter().any(|r: &TierRequest| r.tier == tier) {
                return Err(format!("duplicate input tier `{word}`"));
            }
            input_tiers.push(TierRequest {
                tier,
                schema_version,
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
        use crate::exit_status::{CONFIG, UNAVAILABLE};
        if package && !self.supports_package {
            return Err(Failure::new(
                UNAVAILABLE,
                format!("plugin `{}` does not support packages", self.target),
            ));
        }
        // Package transport prepares HIR/MIR/KIR only; AIR and LIR stay on the single-document
        // multi-tier path until per-module package seams exist.
        if package
            && let Some(request) = self
                .input_tiers
                .iter()
                .find(|request| matches!(request.tier, Tier::Air | Tier::Lir))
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
        self.check_route_schema(package)?;
        if !build {
            return Ok(None);
        }
        if !self.supports_build {
            return Err(Failure::new(
                UNAVAILABLE,
                format!("plugin `{}` does not support build", self.target),
            ));
        }
        self.build_extension()
            .map(Some)
            .ok_or_else(|| Failure::new(CONFIG, "plugin build requires a safe output_extension"))
    }

    /// Validate the descriptor independently of an invocation. MIR may advertise either exact
    /// wire schema, but the selected route must then explicitly admit that version.
    pub fn validate(&self) -> Result<(), String> {
        if self.target == "python" && (!self.package_files_v1 || self.output_extension != "py") {
            return Err("Python requires a package_files_v1 emitter with py extension".to_owned());
        }
        if self.package_files_v1
            && (!self.supports_package
                || !self.supports_build
                || !self.distinct_build_verb
                || self.library_output_extension.is_some()
                || self.input_tiers.iter().all(|r| r.tier == Tier::Kir))
        {
            return Err("package_files_v1 requires a distinct package build without library mode and a per-module tier".to_owned());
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
                || !self
                    .input_tiers
                    .iter()
                    .any(|t| t.tier == Tier::Mir && t.schema_version == PACKAGE_MIR_SCHEMA)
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
        for request in &self.input_tiers {
            let expected = request.tier.expected_schema(package);
            if request.tier == Tier::Mir && !package && request.schema_version == PACKAGE_MIR_SCHEMA
            {
                continue;
            }
            radix_codegen_shared::emitter_operation::check_schema(
                &self.target,
                request.tier.spelling(),
                request.schema_version,
                expected,
                package,
            )
            .map_err(|diagnostic| {
                radix_codegen_shared::emitter_operation::schema_diagnostic_text(&diagnostic)
            })?;
        }
        Ok(())
    }

    /// Refuse negotiated lowering profiles this host cannot prepare.
    ///
    /// MIR's `range_guard_i64_edges` defaults to enabled; an explicit setting selects either
    /// policy. Unknown MIR options fail closed.
    /// `kir_target` is honored for the KIR tier and required with it.
    pub fn check_profiles(&self) -> Result<(), String> {
        let requests = |tier: Tier| self.input_tiers.iter().any(|r| r.tier == tier);
        if requests(Tier::Mir)
            && let Some(options) = &self.mir_options
        {
            let unknown = match options {
                MirOptions::Names(names) => names
                    .iter()
                    .find(|name| name.as_str() != "range_guard_i64_edges"),
                MirOptions::Settings(settings) => settings
                    .keys()
                    .find(|name| name.as_str() != "range_guard_i64_edges"),
            };
            if let Some(option) = unknown {
                return Err(format!("unsupported MIR lowering option `{option}`"));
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

    pub fn omit_mir_edge_guard(&self) -> bool {
        matches!(&self.mir_options, Some(MirOptions::Settings(options)) if options.get("range_guard_i64_edges") == Some(&false))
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
        radix::module::diagnostics::render_plain(&self.diagnostic(None))
    }

    pub fn diagnostic(&self, unsupported_target: Option<&str>) -> radix::diagnostics::Diagnostic {
        let mut text = format!("[{}] {}", self.category, self.message);
        if let Some(shape) = &self.shape {
            text.push_str(&format!(" [{shape}]"));
        }
        if let Some(RefusalSpan::Text(span)) = &self.span {
            text.push_str(&format!(" ({span})"));
        }
        let mut diagnostic = match unsupported_target {
            Some(target) => radix::diagnostics::Diagnostic::codegen_error(&text)
                .with_arg("target", target)
                .with_arg("issue", "codegen_unsupported_not_yet"),
            None => radix::diagnostics::Diagnostic::new(radix::diagnostics::Severity::Error, text),
        };
        if let Some(file) = &self.file {
            diagnostic = diagnostic.with_file(file);
        }
        if let Some(RefusalSpan::Bytes { start, end }) = self.span.as_ref()
            && start <= end
        {
            diagnostic = diagnostic.with_span(radix::diagnostics::Span::new(*start, *end));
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

/// Emitter search directories in precedence order.
///
/// The default `~/.faber/emitters` comes first, then `PATH`.
/// Lookup and listing share this list so a plugin found for `--target` is also the plugin listed
/// by `faber targets`.
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let home = std::env::var_os("HOME").filter(|value| !value.is_empty());
    #[cfg(windows)]
    let home = home.or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()));
    if let Some(home) = home {
        dirs.push(PathBuf::from(home).join(".faber").join("emitters"));
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    dirs
}

/// Executable file check without following platform-specific extension rules beyond `PATH`.
pub fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.is_file()
            && path
                .metadata()
                .is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// Map CLI aliases to the canonical descriptor and executable name.
pub fn canonical_external_target(name: &str) -> &str {
    match name {
        word if ["stablehlo", "tpu", "xla"]
            .iter()
            .any(|alias| word.eq_ignore_ascii_case(alias)) =>
        {
            "stablehlo"
        }
        word if ["sexp", "racket", "lisp", "rkt"]
            .iter()
            .any(|alias| word.eq_ignore_ascii_case(alias)) =>
        {
            "sexp"
        }
        "wgsl-text" => "wgsl",
        "wasm-text" | "wat" => "wasm",
        "typescript" => "ts",
        other => other,
    }
}

pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Locate `faber-emit-<name>` for a target spelling, searching emitter dirs then `PATH`.
pub fn discover(name: &str) -> Result<PathBuf, String> {
    discover_in(name, &search_dirs())
}

pub fn discover_in(name: &str, dirs: &[PathBuf]) -> Result<PathBuf, String> {
    let name = canonical_external_target(name);
    if !valid_name(name) {
        return Err(format!("invalid external target name `{name}`"));
    }
    let file = format!("faber-emit-{name}");
    for dir in dirs {
        // Windows installations normally include the executable suffix; keep directory
        // precedence even when both suffixed and unsuffixed files are present.
        #[cfg(windows)]
        {
            let candidate = dir.join(format!("{file}.exe"));
            if is_executable(&candidate) {
                return Ok(candidate);
            }
        }
        let candidate = dir.join(&file);
        if is_executable(&candidate) {
            return Ok(candidate);
        }
    }
    Err(format!(
        "unknown target `{name}`: no executable `{file}` in ~/.faber/emitters or PATH; try installing it with `faber library install @faberlang/{file}`"
    ))
}

/// One discovered plugin binary and the target name it serves.
pub struct Discovered {
    pub name: String,
    pub path: PathBuf,
}

/// Run `<plugin> capabilities` and validate the descriptor against the requested target name.
pub fn capabilities(path: &Path, expected_target: &str) -> Result<Capabilities, Failure> {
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
    let refused = render_plugin_stderr(&output.stderr)
        .map_err(|error| format!("cannot write plugin diagnostics: {error}"))?;
    if !output.status.success() || refused {
        return Err(Failure::new(
            child_failure_status(output.status),
            format!(
                "`{} capabilities` failed ({}){}",
                path.display(),
                output.status,
                if refused { " (plugin refusal)" } else { "" }
            ),
        ));
    }
    let caps: Capabilities = serde_json::from_slice(&output.stdout).map_err(|error| {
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
            radix::services::air_validation::validate(&section)?;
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

    pub fn unsupported(diagnostic: &radix::diagnostics::Diagnostic) -> Self {
        Self {
            message: radix::module::diagnostics::render_plain(diagnostic),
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
) -> Option<radix::diagnostics::Diagnostic> {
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

pub fn child_failure_status(status: std::process::ExitStatus) -> i32 {
    use crate::exit_status::{
        CANT_CREATE, CONFIG, DATA_ERROR, NO_INPUT, SOFTWARE, UNAVAILABLE, USAGE,
    };
    status
        .code()
        .filter(|code| {
            matches!(
                *code,
                USAGE | DATA_ERROR | NO_INPUT | UNAVAILABLE | SOFTWARE | CANT_CREATE | CONFIG
            )
        })
        .unwrap_or(SOFTWARE)
}
