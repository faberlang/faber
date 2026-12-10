//! External `faber-emit-<name>` plugin discovery, capabilities negotiation, and dispatch.
//!
//! A non-builtin `--target <name>` resolves to an executable named `faber-emit-<name>` found in
//! `~/.faber/emitters` and `PATH`. The executable answers
//! `capabilities` with a versioned JSON descriptor; the descriptor's `input_tiers` decide which
//! `+++ sexp hir|mir|kir` sections this route prepares and bundles into one `.fab` document.
//!
//! Unsupported protocol majors, empty or unknown tier lists, missing or mismatched per-tier
//! schema versions, unsupported lowering profiles, absent binaries, and non-zero plugin exits
//! fail closed. Plugin stderr JSON refusal records are rendered through the ordinary
//! `error: ...` diagnostic stream before the exit status; a plugin failure never silently falls
//! back to a builtin target.

use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Deserialize;

/// The plugin protocol major this binary speaks. A descriptor with another major is refused.
pub(crate) const PROTOCOL_MAJOR: u32 = 1;

/// Expected schema version for each prepared tier.
const HIR_SCHEMA: u32 = radix_hir_fhir::SCHEMA_VERSION;
const MIR_SCHEMA: u32 = radix_mir::sexp::SCHEMA_VERSION as u32;
const PACKAGE_MIR_SCHEMA: u32 = radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION as u32;
#[cfg(feature = "kir")]
const KIR_SCHEMA: u32 = radix_kir::program_codec::SCHEMA_VERSION as u32;
// Without KIR support the builtin preparation route refuses the request; this value only
// permits descriptors to be listed, never an artifact to be emitted.
#[cfg(not(feature = "kir"))]
const KIR_SCHEMA: u32 = 1;

/// One IR tier a plugin accepts, with the schema version it expects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tier {
    Hir,
    Mir,
    Kir,
}

impl Tier {
    pub(crate) fn spelling(self) -> &'static str {
        match self {
            Self::Hir => "hir",
            Self::Mir => "mir",
            Self::Kir => "kir",
        }
    }

    fn expected_schema(self, package: bool) -> u32 {
        match self {
            Self::Hir => HIR_SCHEMA,
            Self::Mir if package => PACKAGE_MIR_SCHEMA,
            Self::Mir => MIR_SCHEMA,
            Self::Kir => KIR_SCHEMA,
        }
    }

    fn preparation_available(self) -> bool {
        match self {
            Self::Hir => cfg!(feature = "hir-fhir"),
            Self::Mir => cfg!(feature = "run"),
            Self::Kir => cfg!(all(feature = "run", feature = "kir")),
        }
    }

    fn parse(word: &str) -> Option<Self> {
        match word {
            "hir" => Some(Self::Hir),
            "mir" => Some(Self::Mir),
            "kir" => Some(Self::Kir),
            _ => None,
        }
    }

    /// Builtin `--target` spelling that emits this tier's document.
    pub(crate) fn document_target(self) -> &'static str {
        match self {
            Self::Hir => "hir",
            Self::Mir => "mir",
            Self::Kir => "kir",
        }
    }
}

/// A requested tier and the exact schema version the plugin expects.
///
/// A request must name `schema_version` explicitly, either in the tier object or in the
/// descriptor's `schema_versions` mapping; no schema is inferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TierRequest {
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
pub(crate) enum CacheSection {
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
pub(crate) struct Capabilities {
    pub protocol_version: u32,
    pub target: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub output_extension: String,
    #[serde(default)]
    pub supports_package: bool,
    #[serde(default)]
    pub supports_build: bool,
    /// Opt in to receiving `build` instead of `emit` for artifact requests.
    #[serde(default)]
    pub distinct_build_verb: bool,
    /// Opt in to entryless libraries and name their artifact extension.
    #[serde(default)]
    pub library_output_extension: Option<String>,
    #[serde(default)]
    pub supports_run: bool,
    pub input_tiers: Vec<TierRequest>,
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
pub(crate) enum MirOptions {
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
    supports_build: bool,
    #[serde(default)]
    distinct_build_verb: bool,
    #[serde(default)]
    library_output_extension: Option<String>,
    #[serde(default)]
    supports_run: bool,
    input_tiers: Vec<RawTierRequest>,
    #[serde(default, deserialize_with = "deserialize_unique_map")]
    schema_versions: std::collections::BTreeMap<String, u32>,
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
            let tier = Tier::parse(&word)
                .ok_or_else(|| format!("unknown input tier `{word}`; expected hir, mir or kir"))?;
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
            supports_build: raw.supports_build,
            distinct_build_verb: raw.distinct_build_verb,
            library_output_extension: raw.library_output_extension,
            supports_run: raw.supports_run,
            input_tiers,
            host_float_widen: raw.host_float_widen,
            mir_options: raw.mir_options,
            kir_target: raw.kir_target,
            cache_section,
        })
    }
}

fn safe_extension(value: &str) -> Option<&str> {
    let extension = value.strip_prefix('.').unwrap_or(value);
    (value != "."
        && extension
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
    .then_some(extension)
}

impl Capabilities {
    /// Whether the descriptor supplies a safe single-file build artifact extension.
    pub(crate) fn build_extension(&self) -> Option<&str> {
        safe_extension(&self.output_extension)
    }

    pub(crate) fn supports_single_dispatch(&self) -> bool {
        self.check_dispatch(false, false, Tier::preparation_available)
            .is_ok()
    }

    pub(crate) fn supports_package_dispatch(&self) -> bool {
        self.check_dispatch(true, false, Tier::preparation_available)
            .is_ok()
    }

    pub(crate) fn supports_build_dispatch(&self) -> bool {
        [false, true].into_iter().any(|package| {
            self.check_dispatch(package, true, Tier::preparation_available)
                .is_ok()
        })
    }

    /// Admit the exact route before preparing any tier or deriving a build output path.
    /// Return the negotiated extension for a build, including the empty extension if requested.
    fn check_dispatch(
        &self,
        package: bool,
        build: bool,
        tier_available: fn(Tier) -> bool,
    ) -> Result<Option<&str>, Failure> {
        use faber_cli::exit_status::{CONFIG, UNAVAILABLE};
        if package && !self.supports_package {
            return Err(Failure::new(
                UNAVAILABLE,
                format!("plugin `{}` does not support packages", self.target),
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
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.protocol_version != PROTOCOL_MAJOR {
            return Err(format!(
                "plugin protocol version {} is unsupported; this faber speaks {PROTOCOL_MAJOR}",
                self.protocol_version
            ));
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

    fn check_route_schema(&self, package: bool) -> Result<(), String> {
        for request in &self.input_tiers {
            let expected = request.tier.expected_schema(package);
            if request.schema_version != expected {
                let route = if package { "package" } else { "single-input" };
                return Err(format!(
                    "plugin expects {} schema version {}, this faber emits {expected} on the {route} route",
                    request.tier.spelling(),
                    request.schema_version
                ));
            }
        }
        Ok(())
    }

    /// Refuse negotiated lowering profiles this host cannot prepare.
    ///
    /// MIR's `range_guard_i64_edges` defaults to enabled; an explicit setting selects either
    /// policy. Unknown MIR options fail closed.
    /// `kir_target` is honored for the KIR tier and required with it.
    fn check_profiles(&self) -> Result<(), String> {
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

    fn omit_mir_edge_guard(&self) -> bool {
        matches!(&self.mir_options, Some(MirOptions::Settings(options)) if options.get("range_guard_i64_edges") == Some(&false))
    }

    /// KIR target profile to request, only meaningful when the descriptor asks for KIR.
    fn kir_profile(&self) -> Option<&str> {
        self.kir_target.as_deref()
    }

    /// Refuse a descriptor that names another target than the binary was asked about.
    ///
    /// Discovery locates `faber-emit-<name>` by file name; the descriptor must serve the same
    /// name, so a misinstalled binary fails closed instead of receiving another target's IR.
    pub(crate) fn check_target(&self, expected: &str) -> Result<(), String> {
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
pub(crate) struct Refusal {
    pub kind: String,
    pub category: String,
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
pub(crate) enum RefusalSpan {
    Text(String),
    Bytes { start: u32, end: u32 },
}

impl Refusal {
    /// Render through the ordinary diagnostic stream, preserving category, message, and location.
    pub(crate) fn render(&self) -> String {
        let mut text = format!("[{}] {}", self.category, self.message);
        if let Some(shape) = &self.shape {
            text.push_str(&format!(" [{shape}]"));
        }
        if let Some(RefusalSpan::Text(span)) = &self.span {
            text.push_str(&format!(" ({span})"));
        }
        let mut diagnostic =
            radix::diagnostics::Diagnostic::new(radix::diagnostics::Severity::Error, text);
        if let Some(file) = &self.file {
            diagnostic = diagnostic.with_file(file);
        }
        if let Some(RefusalSpan::Bytes { start, end }) = self.span.as_ref()
            && start <= end
        {
            diagnostic = diagnostic.with_span(radix::diagnostics::Span::new(*start, *end));
        }
        radix::module::diagnostics::render_plain(&diagnostic)
    }

    /// Whether this record is a refusal the diagnostic stream should render.
    ///
    /// A JSON record with another `kind` is not a refusal; it passes through stderr verbatim.
    pub(crate) fn is_refusal(&self) -> bool {
        self.kind == "refusal"
    }
}

/// Emitter search directories in precedence order.
///
/// The default `~/.faber/emitters` comes first, then `PATH`.
/// Lookup and listing share this list so a plugin found for `--target` is also the plugin listed
/// by `faber targets`.
fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".faber/emitters"));
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    dirs
}

/// Executable file check without following platform-specific extension rules beyond `PATH`.
fn is_executable(path: &Path) -> bool {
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

/// Normalize legacy retired builtin spellings to their canonical external plugin target name.
///
/// The retired in-tree `wgsl-text` spelling routes to the external `faber-emit-wgsl` plugin,
/// whose capabilities descriptor declares `"target": "wgsl"`.
pub(crate) fn canonical_external_target(name: &str) -> &str {
    match name {
        "wgsl-text" => "wgsl",
        other => other,
    }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Locate `faber-emit-<name>` for a target spelling, searching emitter dirs then `PATH`.
pub(crate) fn discover(name: &str) -> Result<PathBuf, String> {
    discover_in(name, &search_dirs())
}

fn discover_in(name: &str, dirs: &[PathBuf]) -> Result<PathBuf, String> {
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
        "unknown target `{name}`: no executable `{file}` in ~/.faber/emitters or PATH"
    ))
}

/// One discovered plugin binary and the target name it serves.
pub(crate) struct Discovered {
    pub name: String,
    pub path: PathBuf,
}

/// Discover every `faber-emit-*` executable across the configured search locations.
///
/// Only `faber-emit-*` names are listed, so scanning `PATH` cannot flood the table with
/// unrelated tools; builtin spellings are skipped because they never dispatch externally. The
/// first location that carries a name wins, matching lookup precedence.
pub(crate) fn discover_all() -> Vec<Discovered> {
    discover_all_in(&search_dirs())
}

fn discover_all_in(dirs: &[PathBuf]) -> Vec<Discovered> {
    let mut found = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !is_executable(&path) {
                continue;
            }
            let Some(file) = path.file_name().and_then(OsStr::to_str) else {
                continue;
            };
            let Some(name) = file.strip_prefix("faber-emit-") else {
                continue;
            };
            #[cfg(windows)]
            let name = name
                .get(..name.len().saturating_sub(4))
                .filter(|_| {
                    name.get(name.len().saturating_sub(4)..)
                        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".exe"))
                })
                .unwrap_or(name);
            if !valid_name(name) || is_builtin_target(name) || seen.contains(name) {
                continue;
            }
            // Use precisely the executable that dispatch would select, including Windows suffix
            // and directory precedence, regardless of directory enumeration order.
            let Ok(selected) = discover_in(name, dirs) else {
                continue;
            };
            seen.insert(name.to_owned());
            found.push(Discovered {
                name: name.to_owned(),
                path: selected,
            });
        }
    }
    found
}

/// Run `<plugin> capabilities` and validate the descriptor against the requested target name.
pub(crate) fn capabilities(path: &Path, expected_target: &str) -> Result<Capabilities, Failure> {
    let output = Command::new(path)
        .arg("capabilities")
        .stdin(Stdio::null())
        .output()
        .map_err(|error| {
            Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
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
fn split_document(text: &str) -> (Option<String>, Vec<(String, String)>) {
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
pub(crate) fn bundle(tier_documents: &[(Tier, String)]) -> Result<String, String> {
    let mut header: Option<String> = None;
    let mut sections: Vec<(String, String)> = Vec::new();
    for (tier, text) in tier_documents {
        let (doc_header, doc_sections) = split_document(text);
        if header.is_none() {
            header = doc_header;
        }
        let marker = format!("sexp {}", tier.spelling());
        let (_, section) = doc_sections
            .into_iter()
            .find(|(name, _)| {
                name == &marker
                    || name
                        .strip_prefix(&marker)
                        .is_some_and(|rest| rest.starts_with(' '))
            })
            .ok_or_else(|| {
                format!(
                    "prepared document has no `+++ sexp {}` section",
                    tier.spelling()
                )
            })?;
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
pub(crate) struct Failure {
    message: String,
    status: i32,
}

impl Failure {
    pub(super) fn new(status: i32, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            status,
        }
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::new(faber_cli::exit_status::SOFTWARE, message)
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

/// One tier-preparation request handed to a [`PrepareTier`] hook.
pub(crate) struct TierInput<'a> {
    /// File or package path, or `-` for the stdin document captured by the caller.
    pub input: &'a str,
    /// Source bytes captured from stdin when `input` is `-`.
    pub stdin: Option<&'a [u8]>,
    /// KIR target profile spelling; only ever set for the KIR tier.
    pub kir_profile: Option<&'a str>,
    /// Whether host float arithmetic should be widened for HIR.
    pub host_float_widen: bool,
    /// Whether MIR's i64 edge guard is explicitly disabled by the plugin.
    pub omit_mir_edge_guard: bool,
}

/// Hook that produces one tier's `+++ sexp <tier>` document.
///
/// Production uses this binary's builtin emit route; tests inject canned documents.
pub(crate) type PrepareTier<'a> = dyn Fn(Tier, &TierInput<'_>) -> Result<String, Failure> + 'a;

fn child_failure_status(status: std::process::ExitStatus) -> i32 {
    use faber_cli::exit_status::{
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

/// Prepare one tier through this binary's builtin emit route.
fn spawn_prepare(
    tier: Tier,
    request: &TierInput<'_>,
    library_home: Option<&Path>,
) -> Result<String, Failure> {
    let exe = std::env::current_exe()
        .map_err(|error| format!("cannot locate the faber executable: {error}"))?;
    let mut command = Command::new(exe);
    command.args(["emit", "--target", tier.document_target()]);
    if tier == Tier::Hir && request.host_float_widen {
        command.arg("--internal-hir-host-float-widen");
    }
    if tier == Tier::Mir && request.omit_mir_edge_guard {
        command.arg("--internal-mir-omit-i64-edge-guard");
    }
    if tier == Tier::Kir {
        let Some(profile) = request.kir_profile else {
            return Err(format!(
                "the {} tier requires a `--kir-target` profile",
                tier.spelling()
            )
            .into());
        };
        command.args(["--kir-target", profile]);
    }
    if let Some(home) = library_home {
        command.arg("--library-home").arg(home);
    }
    command.arg(request.input);
    let output = match request.stdin {
        Some(bytes) => {
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = command
                .spawn()
                .map_err(|error| format!("cannot prepare {} tier: {error}", tier.spelling()))?;
            let mut pipe = child
                .stdin
                .take()
                .ok_or_else(|| "tier stdin unavailable".to_owned())?;
            let bytes = bytes.to_vec();
            let writer = std::thread::spawn(move || pipe.write_all(&bytes));
            let output = child
                .wait_with_output()
                .map_err(|error| format!("cannot prepare {} tier: {error}", tier.spelling()))?;
            let written = writer
                .join()
                .map_err(|_| "tier stdin writer failed".to_owned())?;
            if output.status.success() {
                written.map_err(|error| {
                    format!("cannot feed the {} tier: {error}", tier.spelling())
                })?;
            }
            output
        }
        None => command
            .output()
            .map_err(|error| format!("cannot prepare {} tier: {error}", tier.spelling()))?,
    };
    // Preserve warnings and diagnostics even when preparation succeeds.
    std::io::stderr()
        .write_all(&output.stderr)
        .map_err(|error| format!("cannot write preparation diagnostics: {error}"))?;
    if !output.status.success() {
        let status = child_failure_status(output.status);
        return Err(Failure::new(
            status,
            format!(
                "preparing the {} tier failed ({})",
                tier.spelling(),
                output.status
            ),
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|_| Failure::from(format!("prepared {} tier is not UTF-8", tier.spelling())))
}

/// Parse refusal records from plugin stderr.
///
/// Each line with nonempty JSON `category` and `message` fields and a refusal `kind` is a
/// refusal; the remaining lines are returned verbatim so their text is never swallowed.
pub(crate) fn parse_refusals(stderr: &str) -> (Vec<Refusal>, Vec<String>) {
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

/// Render every stderr line, returning whether it contained a structured refusal.
fn render_plugin_stderr(stderr: &[u8]) -> std::io::Result<bool> {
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
                        Some(kind) => kind.is_empty() || kind == "refusal",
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

/// Prepare every requested tier, bundle them, invoke the plugin, and reproduce its refusal.
///
/// Plugin stderr is rendered even on success; a structured refusal or non-zero exit fails before
/// publishing stdout. Successful stdout is returned to the caller's sink.
pub(crate) fn emit(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    library_home: Option<&Path>,
    package: bool,
) -> Result<(), Failure> {
    emit_with_mode(
        target,
        input,
        stdin,
        output,
        None,
        package,
        library_home,
        Tier::preparation_available,
        &|tier, request| spawn_prepare(tier, request, library_home),
    )
}

/// [`emit`] with injected tier preparation, so tests can drive the full discovery, handshake,
/// bundling, and invocation path independently of which builtin preparations are compiled.
#[cfg(test)]
pub(crate) fn emit_with(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_mode(
        target,
        input,
        stdin,
        output,
        None,
        false,
        None,
        |_| true,
        prepare,
    )
}

/// Refresh an external plugin's declared in-file `.fab` cache section in place.
pub(crate) fn emit_cache(
    target: &str,
    input: &str,
    library_home: Option<&Path>,
) -> Result<(), Failure> {
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin: None,
            output: None,
            build_dir: None,
            cache: true,
            package: false,
            library_home,
        },
        Tier::preparation_available,
        &|tier, request| spawn_prepare(tier, request, library_home),
    )
}

/// [`emit_cache`] with injected tier preparation for tests.
#[cfg(test)]
pub(crate) fn emit_cache_with(
    target: &str,
    input: &str,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin: None,
            output: None,
            build_dir: None,
            cache: true,
            package: false,
            library_home: None,
        },
        |_| true,
        prepare,
    )
}

struct EmitRequest<'a> {
    target: &'a str,
    input: &'a str,
    stdin: Option<&'a [u8]>,
    output: Option<&'a Path>,
    build_dir: Option<&'a Path>,
    cache: bool,
    package: bool,
    library_home: Option<&'a Path>,
}

struct PreparedCacheTarget {
    path: PathBuf,
    source: String,
    stamp: String,
    section: CacheSection,
}

fn prepare_cache_target(
    target: &str,
    input: &str,
    cache_section: Option<CacheSection>,
) -> Result<PreparedCacheTarget, Failure> {
    let Some(section) = cache_section else {
        return Err(Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            format!("plugin `{target}` does not support `--cache`"),
        ));
    };
    let path = PathBuf::from(input);
    let source = std::fs::read_to_string(&path).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::NO_INPUT,
            format!("cannot read `{}`: {error}", path.display()),
        )
    })?;
    let split = radix::module::driver::split_frontmatter(&source).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("{}: {error}", path.display()),
        )
    })?;
    if !split.has_program {
        return Err(Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            "`emit --cache` requires a `.fab` file with an authored program section",
        ));
    }
    let stamp = match section {
        CacheSection::LeanModel => {
            let body = radix::module::driver::body_after_lean_model_splice(&source, &split);
            handroll::sha256_hex(body.as_bytes())
        }
    };
    Ok(PreparedCacheTarget {
        path,
        source,
        stamp,
        section,
    })
}

fn write_cache_target(target: &PreparedCacheTarget, stdout: &[u8]) -> Result<(), Failure> {
    let payload = std::str::from_utf8(stdout).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("plugin `--cache` output is not valid UTF-8: {error}"),
        )
    })?;
    let spliced = match target.section {
        CacheSection::LeanModel => radix::module::driver::splice_lean_model_section(
            &target.source,
            Some(&target.stamp),
            payload,
        ),
    }
    .map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!(
                "cannot splice cached section into `{}`: {error}",
                target.path.display()
            ),
        )
    })?;
    std::fs::write(&target.path, spliced.as_bytes()).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot write `{}`: {error}", target.path.display()),
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_with_mode(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    build_dir: Option<&Path>,
    package: bool,
    library_home: Option<&Path>,
    tier_available: fn(Tier) -> bool,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin,
            output,
            build_dir,
            cache: false,
            package,
            library_home,
        },
        tier_available,
        prepare,
    )
}

fn emit_with_options(
    request: EmitRequest<'_>,
    tier_available: fn(Tier) -> bool,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    let EmitRequest {
        target,
        input,
        stdin,
        output,
        build_dir,
        cache,
        package,
        library_home,
    } = request;
    let target = canonical_external_target(target);
    let path = discover(target)
        .map_err(|message| Failure::new(faber_cli::exit_status::UNAVAILABLE, message))?;
    let caps = capabilities(&path, target)?;
    let extension = caps.check_dispatch(package, build_dir.is_some(), tier_available)?;
    let cache_target = if cache {
        Some(prepare_cache_target(target, input, caps.cache_section)?)
    } else {
        None
    };
    let build_output = if let Some((dir, extension)) = build_dir.zip(extension) {
        let input_path = Path::new(input);
        let package_spec = if package {
            Some(
                faber_cli::package::discover_package(input_path).map_err(|diagnostic| {
                    let status = if diagnostic.issue() == Some("package_path_missing") {
                        faber_cli::exit_status::NO_INPUT
                    } else {
                        faber_cli::exit_status::DATA_ERROR
                    };
                    Failure::new(
                        status,
                        radix::module::diagnostics::render_plain(&diagnostic),
                    )
                })?,
            )
        } else {
            None
        };
        let entryless_library = if let Some(spec) = &package_spec {
            if spec.manifest_backed && !spec.explicit_file_input {
                let manifest =
                    faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))
                        .map_err(|diagnostic| {
                            Failure::new(
                                faber_cli::exit_status::DATA_ERROR,
                                radix::module::diagnostics::render_plain(&diagnostic),
                            )
                        })?;
                manifest.build.kind == "lib" && manifest.paths.entry.is_none()
            } else {
                false
            }
        } else {
            false
        };
        let extension = if entryless_library {
            caps.library_output_extension
                .as_deref()
                .and_then(safe_extension)
                .filter(|extension| !extension.is_empty())
                .ok_or_else(|| {
                    Failure::new(
                        faber_cli::exit_status::UNAVAILABLE,
                        "plugin does not support entryless library builds",
                    )
                })?
        } else {
            extension
        };
        let stem = match &package_spec {
            Some(spec) => spec.package_root.file_name(),
            None => input_path.file_stem(),
        }
        .filter(|stem| !stem.is_empty())
        .ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::USAGE,
                "build requires a named input file",
            )
        })?;
        let mut output_name = stem.to_os_string();
        if !extension.is_empty() {
            output_name.push(".");
            output_name.push(extension);
        }
        let path = dir.join(output_name);
        check_build_collision(&path, input_path)?;
        if let Some(spec) = package_spec {
            check_build_collision(&path, &spec.entry)?;
            if spec.manifest_backed {
                check_build_collision(&path, &spec.package_root.join("faber.toml"))?;
            }
        }
        Some(path)
    } else {
        None
    };
    let output = build_output.as_deref().or(output);
    let per_module_package = package && caps.input_tiers.iter().any(|r| r.tier != Tier::Kir);
    #[cfg(any(feature = "hir-fhir", feature = "run"))]
    let package_transport = if per_module_package {
        let requests = |tier| caps.input_tiers.iter().any(|request| request.tier == tier);
        let kir = if requests(Tier::Kir) {
            Some(prepare(
                Tier::Kir,
                &TierInput {
                    input,
                    stdin: None,
                    host_float_widen: false,
                    omit_mir_edge_guard: false,
                    kir_profile: caps.kir_profile(),
                },
            )?)
        } else {
            None
        };
        Some(super::emitter_package::prepare(
            input,
            library_home,
            requests(Tier::Hir),
            caps.host_float_widen,
            requests(Tier::Mir).then(|| caps.omit_mir_edge_guard()),
            kir,
            build_output.as_deref(),
            caps.library_output_extension.is_some(),
        )?)
    } else {
        None
    };
    #[cfg(not(any(feature = "hir-fhir", feature = "run")))]
    let package_transport: Option<tempfile::TempDir> = {
        if per_module_package {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "package preparation is unavailable",
            ));
        }
        None
    };
    let document = if package_transport.is_none() {
        let kir_profile = caps.kir_profile();
        let mut documents = Vec::with_capacity(caps.input_tiers.len());
        for request in &caps.input_tiers {
            let tier_input = TierInput {
                input,
                stdin,
                host_float_widen: request.tier == Tier::Hir && caps.host_float_widen,
                omit_mir_edge_guard: request.tier == Tier::Mir && caps.omit_mir_edge_guard(),
                kir_profile: if request.tier == Tier::Kir {
                    kir_profile
                } else {
                    None
                },
            };
            let text = prepare(request.tier, &tier_input)?;
            documents.push((request.tier, text));
        }
        bundle(&documents)?
    } else {
        String::new()
    };

    let mut command = Command::new(&path);
    let verb = radix_codegen_shared::emitter_operation::verb(
        build_dir.is_some(),
        caps.distinct_build_verb,
    );
    command.arg(verb);
    if let Some(transport) = &package_transport {
        command.arg(transport.path());
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                format!("cannot run `{} {verb}`: {error}", path.display()),
            )
        })?;
    let plugin_stdout = child.stdout.take();
    let plugin_stderr = child.stderr.take();
    // Drain both output pipes while writing, including when the plugin refuses early.
    let stdout_thread = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = plugin_stdout {
            pipe.read_to_end(&mut buffer)?;
        }
        Ok(buffer)
    });
    let stderr_thread = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = plugin_stderr {
            pipe.read_to_end(&mut buffer)?;
        }
        Ok(buffer)
    });
    let write_result = match child.stdin.take() {
        Some(mut pipe) => pipe.write_all(document.as_bytes()),
        None => Err(std::io::Error::other("plugin stdin unavailable")),
    };
    let result = child
        .wait()
        .map_err(|error| format!("cannot wait for `{}` {verb}: {error}", path.display()))?;
    let stdout = stdout_thread
        .join()
        .map_err(|_| "plugin stdout reader panicked".to_owned())?
        .map_err(|error| format!("cannot read plugin stdout: {error}"))?;
    let stderr = stderr_thread
        .join()
        .map_err(|_| "plugin stderr reader panicked".to_owned())?
        .map_err(|error| format!("cannot read plugin stderr: {error}"))?;
    let refused = render_plugin_stderr(&stderr)
        .map_err(|error| format!("cannot write plugin diagnostics: {error}"))?;
    if !result.success() || refused {
        return Err(Failure::new(
            child_failure_status(result),
            format!(
                "`{} {verb}` failed with {result}{}",
                path.display(),
                if refused { " (plugin refusal)" } else { "" }
            ),
        ));
    }
    write_result.map_err(|error| format!("cannot write the plugin document: {error}"))?;
    if let Some(cache_target) = &cache_target {
        return write_cache_target(cache_target, &stdout);
    }
    if let Some(output) = output {
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot create `{}`: {error}", parent.display()),
                )
            })?;
        }
        if build_output.is_some() {
            // Replace the destination instead of following a symlink or truncating a hard link.
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let mut artifact = tempfile::NamedTempFile::new_in(parent).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!(
                        "cannot create build artifact in `{}`: {error}",
                        parent.display()
                    ),
                )
            })?;
            artifact.write_all(&stdout).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot write `{}`: {error}", output.display()),
                )
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                artifact
                    .as_file()
                    .set_permissions(std::fs::Permissions::from_mode(0o700))
                    .map_err(|error| {
                        Failure::new(
                            faber_cli::exit_status::CANT_CREATE,
                            format!("cannot set permissions on `{}`: {error}", output.display()),
                        )
                    })?;
            }
            artifact.persist(output).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot publish `{}`: {error}", output.display()),
                )
            })?;
            writeln!(std::io::stdout(), "{}", output.display()).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot write build output: {error}"),
                )
            })?;
        } else {
            std::fs::write(output, &stdout).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot write `{}`: {error}", output.display()),
                )
            })?;
        }
    } else {
        std::io::stdout().write_all(&stdout).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot write plugin output: {error}"),
            )
        })?;
    }
    Ok(())
}

/// Reject a destination that refers to a source file. Hard links can safely be replaced
/// (the original source inode is not truncated), but an exact path or symlink alias cannot.
pub(super) fn check_build_collision(output: &Path, source: &Path) -> Result<(), Failure> {
    if output == source
        || std::fs::canonicalize(output).ok().is_some_and(|output| {
            std::fs::canonicalize(source).is_ok_and(|source| output == source)
        })
    {
        return Err(Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            "plugin output would overwrite the input",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "emitter_plugin_test.rs"]
mod tests;

/// Whether a spelling names a builtin `--target` (canonical name or clap alias).
pub(crate) fn is_builtin_target(name: &str) -> bool {
    use clap::ValueEnum;
    crate::cli::FaberCliTarget::from_str(name, true).is_ok()
}

/// Exit status for an external-emit failure of the given kind.
fn refuse(message: &str) -> ! {
    eprintln!("error: {message}");
    faber_cli::exit_status::exit_usage()
}

/// Handle `faber emit --target <external>` after ordinary clap parsing.
///
/// `EmitArgs.target` is a free spelling: when it names no builtin target this route owns the
/// request, including its failure exit. Options the external route cannot honor are refused
/// explicitly rather than silently dropped, so a plugin request never loses policy the user
/// asked for.
pub(crate) fn dispatch_emit(args: &crate::cli::EmitArgs) -> ! {
    let target = &args.target;
    if args.internal_mir_omit_i64_edge_guard || args.internal_hir_host_float_widen {
        refuse("HIR and MIR lowering options are negotiated by the plugin descriptor");
    }
    if args.kir_target.is_some() {
        refuse(
            "`--kir-target` is negotiated by the plugin descriptor, not selectable for an \
             external target",
        );
    }
    if args.format || args.linter || args.reflection || args.threads.is_some() {
        refuse(
            "external emit targets accept no `--format`, `--linter`, `--reflection` or \
             `--threads`; the plugin defines its own output",
        );
    }
    if args.routing.no_package {
        refuse("`--no-package` is not supported for an external emit target");
    }
    if args.source.locale.is_some() {
        refuse("`--locale` is not supported for an external emit target");
    }
    let diagnostics = &args.diagnostics;
    if diagnostics.no_diagnostics
        || diagnostics.diagnostics_locale.is_some()
        || diagnostics.deny_warnings
        || diagnostics.deny_deprecated
        || !diagnostics.allow.is_empty()
        || !diagnostics.warn.is_empty()
        || !diagnostics.deny.is_empty()
    {
        refuse("diagnostic presentation policy is not supported for an external emit target");
    }
    let kernel = &args.kernel;
    if kernel.safe
        || kernel.deterministic
        || kernel.providers.is_some()
        || kernel.device_mode != crate::cli::DeviceMode::Explicit
    {
        refuse(
            "kernel lowering policy (`--safe`, `--deterministic`, `--providers`, \
             `--device-mode`) is not supported for an external emit target",
        );
    }
    if args.input.len() > 1 {
        refuse("an external emit target accepts at most one input");
    }
    let input = args.input.first().map(String::as_str).unwrap_or("-");
    let package = args.routing.package
        || Path::new(input).is_dir()
        || Path::new(input)
            .file_name()
            .is_some_and(|name| name == "faber.toml");
    if package && input == "-" {
        refuse("external package emit requires a path, not stdin");
    }
    if args.cache {
        if args.output.is_some() {
            refuse(
                "`emit --cache` rewrites the input file in place and cannot be combined with `-o` / `--output`",
            );
        }
        if input == "-" {
            refuse("`emit --cache` requires an authored file path, not stdin");
        }
        if package {
            refuse(
                "`emit --cache` requires a single `.fab` source file, not a directory or manifest",
            );
        }
        if let Err(failure) = emit_cache(target, input, args.library.library_home.as_deref()) {
            eprintln!("error: {failure}");
            std::process::exit(failure.status);
        }
        std::process::exit(0);
    }
    // A `-` input is captured once so every tier preparation sees the same document.
    let stdin_bytes = if input == "-" {
        let mut bytes = Vec::new();
        std::io::stdin()
            .read_to_end(&mut bytes)
            .map_err(|error| format!("cannot read stdin: {error}"))
            .unwrap_or_else(|message| {
                eprintln!("error: {message}");
                faber_cli::exit_status::exit_no_input()
            });
        Some(bytes)
    } else {
        None
    };
    if let Err(failure) = emit(
        target,
        input,
        stdin_bytes.as_deref(),
        args.output.as_deref(),
        args.library.library_home.as_deref(),
        package,
    ) {
        eprintln!("error: {failure}");
        std::process::exit(failure.status);
    }
    // stdout is buffered; an explicit exit must not drop the plugin document tail.
    let flush = std::io::stdout().flush();
    if let Err(error) = flush {
        eprintln!("error: cannot write plugin output: {error}");
        faber_cli::exit_status::exit_cant_create();
    }
    std::process::exit(0);
}

/// Build a source file or package with an external emitter that advertises support.
pub(crate) fn dispatch_build(args: &crate::cli::BuildArgs) -> ! {
    if args.routing.no_package {
        refuse("`--no-package` is not supported for an external build target");
    }
    let package = args.routing.package
        || Path::new(&args.input).is_dir()
        || Path::new(&args.input)
            .file_name()
            .is_some_and(|name| name == "faber.toml");
    if args.release
        || args.threads.is_some()
        || args.format
        || args.linter
        || args.source.locale.is_some()
    {
        refuse(
            "external build cannot honor release, threads, formatting, linting or locale options",
        );
    }
    let diagnostics = &args.diagnostics;
    if diagnostics.no_diagnostics
        || diagnostics.diagnostics_locale.is_some()
        || diagnostics.deny_warnings
        || diagnostics.deny_deprecated
        || !diagnostics.allow.is_empty()
        || !diagnostics.warn.is_empty()
        || !diagnostics.deny.is_empty()
    {
        refuse("diagnostic presentation policy is not supported for an external build target");
    }
    let kernel = &args.kernel;
    if kernel.safe
        || kernel.deterministic
        || kernel.providers.is_some()
        || kernel.device_mode != crate::cli::DeviceMode::Explicit
    {
        refuse("kernel lowering policy is not supported for an external build target");
    }
    if args.input == "-" {
        refuse("external build requires a named input file");
    }
    let dir = args.out_dir.as_deref().unwrap_or_else(|| Path::new("."));
    let Some(target) = args.target.as_deref() else {
        refuse("external build requires a target");
    };
    let result = emit_with_mode(
        target,
        &args.input,
        None,
        None,
        Some(dir),
        package,
        args.library.library_home.as_deref(),
        Tier::preparation_available,
        &|tier, request| spawn_prepare(tier, request, args.library.library_home.as_deref()),
    );
    if let Err(failure) = result {
        eprintln!("error: {failure}");
        std::process::exit(failure.status);
    }
    if let Err(error) = std::io::stdout().flush() {
        eprintln!("error: cannot write build output: {error}");
        faber_cli::exit_status::exit_cant_create();
    }
    std::process::exit(0);
}
