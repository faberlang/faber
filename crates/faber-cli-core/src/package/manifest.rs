//! Product configuration and validation for `faber.toml`.
//!
//! Combines compiler-owned identity, source-layout, target, and locale types from
//! `radix::program::manifest` with device, packaging, provider, check, and format settings.
//! Package graph discovery and analysis remain in `radix::program`; locale pack loading is
//! in `locale.rs`, and `mir/manifest.rs` projects device-image inputs for MIR preparation.
//! Naming a target here establishes neither compiled-in availability nor a runnable route.
//!
//! `read_manifest` reads UTF-8 TOML, rejects unknown fields and retired device keys, and
//! returns owned configuration. It does not establish semantic validity: `validate_manifest`
//! checks cross-field constraints, supported source roots, and lexical product paths, returning
//! the first diagnostic without rewriting values. Runner-specific device checks require `runner`.
//!
//! Input-path resolvers use build-layout discovery, which itself reads the compiler manifest
//! projection. Discovery errors become defaults in these resolvers, even when caused by a
//! present but unreadable or malformed manifest. After successful discovery, strict product
//! reads generally propagate errors; locale, check-budget, and safe-kernel probes suppress
//! those too. Defaults are therefore not validation proofs. CLI short-circuits are documented
//! per resolver. Reads are not a shared snapshot; package loading must enforce its own checks.
//! This module does not write files, print diagnostics, or launch tools; callers apply settings
//! to analysis, image construction, packaging, or execution.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use serde::Deserialize;

use radix::program::library::is_valid_provider_segment;
use radix::program::manifest::{
    ManifestBuild, ManifestEmitter, ManifestLibrary, ManifestLifter, ManifestPackage,
    ManifestPaths, ManifestReader, ManifestTarget, ManifestWorkspace,
    manifest_build_target_for_edition, manifest_edition, reject_retired_manifest_aliases,
    resolve_package_diagnostic_policy, validate_diagnostics_table, validate_routes_table,
    validate_target_tables,
};
#[cfg(any(feature = "mir-fmir", feature = "mir-clif"))]
use radix::program::mir::DeviceSelection;

/// Strict product projection of a package manifest, including compiler configuration.
///
/// Missing optional sections use their field defaults; `[package]` remains required. Direct
/// deserialization checks shape, not cross-field validity, and even accepts the retired
/// `device.backend` and `device.steps` fields; `read_manifest` rejects them. Product loaders must also call
/// `validate_manifest` before relying on package identity, build-kind, or path constraints.
/// All strings and paths are stored as deserialized/defaulted, without normalization or
/// filesystem resolution.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaberManifest {
    /// Package identity used for generated crate metadata and binary naming.
    pub package: ManifestPackage,

    /// Source-layout settings for package graph discovery; absent sections use `src`.
    #[serde(default)]
    pub paths: ManifestPaths,

    /// Source-library provider metadata; `None` is allowed for binaries, but not libraries.
    #[serde(default)]
    pub library: Option<ManifestLibrary>,

    /// Optional egress plugin declaration.
    #[serde(default)]
    pub emitter: Option<ManifestEmitter>,
    /// Optional ingress plugin declaration.
    #[serde(default)]
    pub lifter: Option<ManifestLifter>,
    /// Optional workspace member declarations.
    #[serde(default)]
    pub workspace: Option<ManifestWorkspace>,

    /// Build settings; an absent section defaults to a binary with no explicit target.
    /// Package validation still requires a binary entry path.
    #[serde(default)]
    pub build: ManifestBuild,

    /// Device defaults and image inputs; an absent section uses `ManifestDevice::default`.
    #[serde(default)]
    pub device: ManifestDevice,

    /// Optional product packaging recipe, separate from compiler target selection.
    /// `None` requests no product recipe.
    #[serde(default)]
    pub product: Option<ManifestProduct>,

    /// Package reader-locale defaults, including an optional locale-pack path.
    /// `[locale]` is canonical; `[reader]` is accepted as a compatibility alias.
    /// Missing settings leave locale policy to the caller, not the TOML parser.
    #[serde(default, alias = "reader")]
    pub locale: ManifestReader,

    /// Target-specific build and binding metadata, keyed by canonical target spelling.
    /// An empty map adds no overrides; a key does not prove a backend is compiled in.
    #[serde(default)]
    pub target: BTreeMap<String, ManifestTarget>,

    /// Direct dependency version strings, intended as exact pins; empty means none.
    /// This module checks nonempty names and versions, not version syntax or lock resolution.
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,

    /// Package-level route prefix aliases, validated like the compiler projection.
    #[serde(default)]
    pub routes: BTreeMap<String, String>,

    /// Explicit additions to native host providers; an absent section adds none.
    #[serde(default)]
    pub dispatch: ManifestDispatch,

    /// Check-command warning budgets (`[check]`), independently defaulted for ordinary
    /// control flow and kernel-entry complexity; absence changes neither driver default.
    #[serde(default)]
    pub check: ManifestCheck,

    /// Format-command settings (`[format]`): the opt-in wrap width.
    #[serde(default)]
    pub format: ManifestFormat,

    /// Package-level diagnostic enforcement overrides (`[diagnostics]`), mapping named
    /// groups (`deprecated`, `future-incompat`, `perf`, `style`, `all`) or registered
    /// catalog codes to `"allow" | "warn" | "deny"`.
    #[serde(default)]
    pub diagnostics: BTreeMap<String, String>,
}

/// The `faber run --device` / `[device] device` value set.
///
/// This is a request, not evidence of backend availability. The command layer resolves
/// CLI, manifest, and default precedence before admission. `interpreter` requests sequential
/// interpretation; the product CPU route uses a device session and a shared worker budget.
/// Neither is a silent fallback for an unavailable explicit GPU request.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    /// Select the reference route explicitly: plain sequential code on the
    /// MIR runner; the oracle device results are checked against.
    Interpreter,
    /// Select CPU kernel dispatch through a device session. Logical partitions share
    /// the total worker budget; this choice does not imply CPU affinity or disjoint cores.
    Cpu,
    /// Select Metal explicitly; never silently falls back.
    Metal,
    /// Select CUDA explicitly; never silently falls back.
    Cuda,
    /// Select AMD (HIP) explicitly; never silently falls back.
    Amd,
}

impl DeviceChoice {
    /// Parse an exact, case-sensitive spelling, with no whitespace trimming.
    /// Returns `None` for every unrecognized string, including the empty string.
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling {
            "interpreter" => Some(Self::Interpreter),
            "cpu" => Some(Self::Cpu),
            "metal" => Some(Self::Metal),
            "cuda" => Some(Self::Cuda),
            "amd" => Some(Self::Amd),
            _ => None,
        }
    }

    /// Emit-target spelling associated with an explicit GPU run route.
    ///
    /// `None` for `interpreter` and `cpu` means there is no single named emit target
    /// associated with that choice. Capability reporting uses this mapping to relate run
    /// choices to targets. It neither checks feature availability nor promises that every
    /// program accepted by the emitter can execute on that route.
    #[must_use]
    pub const fn run_target_spelling(self) -> Option<&'static str> {
        match self {
            Self::Interpreter | Self::Cpu | Self::Cuda | Self::Amd => None,
            Self::Metal => Some("metal"),
        }
    }

    /// Stable command and diagnostic spelling.
    #[must_use]
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::Interpreter => "interpreter",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Amd => "amd",
        }
    }

    /// Convert this product spelling to the shared package route request.
    /// No capability probe, manifest read, or fallback occurs here.
    #[cfg(any(feature = "mir-fmir", feature = "mir-clif"))]
    #[must_use]
    pub const fn selection(self) -> DeviceSelection {
        match self {
            Self::Interpreter => DeviceSelection::Interpreter,
            Self::Cpu => DeviceSelection::Cpu,
            Self::Metal => DeviceSelection::Metal,
            Self::Cuda => DeviceSelection::Cuda,
            Self::Amd => DeviceSelection::Amd,
        }
    }
}

/// `[device]` runner defaults and optional portable-image inputs.
///
/// Most fields remain raw until validated or projected for a consumer. Missing selection
/// defaults explicitly to `cpu`; a CLI selection takes precedence. Inputs describe image payload
/// construction, while worker count and safe-kernel policy configure product execution.
#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ManifestDevice {
    /// Device selection default: `"cpu"` | `"metal"` | `"cuda"` | `"amd"` | `"interpreter"`.
    /// `None` selects the default `cpu` device.
    #[serde(default)]
    pub device: Option<String>,

    /// Native routine providers: `auto` or `none`, distinct from `[dispatch] providers`
    /// and the `[library] provider` import prefix.
    #[serde(default)]
    pub providers: Option<String>,

    /// Retired spelling of `device`, retained only for a targeted rename diagnostic.
    /// `None` means the key was absent. Direct deserialization accepts a raw value of any
    /// TOML type; `read_manifest` rejects its presence before returning a manifest.
    #[serde(default)]
    pub backend: Option<toml::Value>,

    /// Host inputs keyed by device buffer name, stored as flat row-major element lists.
    /// The image projection preserves name order and casts each `f64` to `f32`, with rounding
    /// and possible overflow. No shape, finiteness, or resource-name checks occur here.
    /// An empty map supplies no external inputs; a named empty list still declares an input.
    #[serde(default)]
    pub inputs: BTreeMap<String, Vec<f64>>,

    /// Retired key, retained as a raw value so every TOML type gets the same diagnostic.
    #[serde(default)]
    pub steps: Option<toml::Value>,

    /// Worker count of the `cpu` device: a positive integer fitting in `u32`.
    /// Applies when the run selects `cpu`; `--threads N` wins over it. Without either,
    /// the route uses half the available cores, at least one. Valid only when `device`
    /// is absent or `"cpu"`. A raw value preserves negative/non-integer values so
    /// `manifest_device_threads` can report a diagnostic naming this key.
    #[serde(default)]
    pub threads: Option<toml::Value>,

    /// Optional explicit CUDA math bitcode path, relative to the manifest directory
    /// unless absolute. This module checks only that it is nonblank, not that it exists
    /// or contains bitcode. `None` leaves toolkit lookup to the CUDA consumer.
    #[serde(default)]
    pub cuda_libdevice: Option<String>,

    /// Optional explicit directory of the ROCm device-library bitcode (`ocml.bc`, `ockl.bc`
    /// and the `oclc_*` control libraries), relative to the manifest directory unless
    /// absolute. This module checks only that it is nonblank, not that it exists or holds
    /// bitcode. `None` leaves lookup to `ROCM_PATH` and the standard ROCm install.
    #[serde(default)]
    pub amd_device_libs: Option<String>,

    /// Request default-tier kernels regardless of authored relaxed or unsafe tiers.
    /// Defaults to `false`; the effective value is `ORed` with the command's `--safe` flag.
    /// This stores policy only: analysis applies the tier restriction.
    #[serde(default)]
    pub safe: bool,

    /// Request deterministic kernels: bit-reproducible on one target, with no
    /// floating-point contraction. Defaults to `false`; the effective value is
    /// `ORed` with the command's `--deterministic` flag.
    #[serde(default)]
    pub deterministic: bool,

    /// Maximum host/device transfer chunk size for eligible device kernels.
    /// Raw TOML is retained so `manifest_device_stream_chunk_bytes` can diagnose
    /// non-positive and non-integer values at the package boundary.
    #[serde(default)]
    pub stream_chunk_bytes: Option<toml::Value>,
}

/// Optional recipe for copying precompiled shader artifacts into a browser product.
///
/// The packaging consumer expects `kernel.wgsl` and `reflection.json` in `source` and
/// copies them below the configured product output's `generated/` directory. This is
/// asset packaging, not a request for a shader compiler pass or proof of a runnable backend.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestProductShaders {
    /// Directory (relative to package root) containing pre-compiled shader
    /// artifacts: `kernel.wgsl` and `reflection.json`.
    pub source: String,
}

/// Optional recipe for packaging prebuilt, already-linked wasm modules into a browser product.
///
/// The product build copies top-level `.wasm` files below `out/generated/wasm/` and records
/// their identities in `product.json`. Generated page and worklet loaders instantiate a
/// caller-selected module; TypeScript remains the controller route. Modules are not compiled
/// by the product builder.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestProductWasm {
    /// Package-relative directory containing prebuilt linked `.wasm` modules.
    pub source: String,
}

/// `[product]` browser application packaging metadata.
///
/// This selects a faber-owned product recipe. It deliberately does not add a
/// Radix `web` backend: browser controllers emit TypeScript and packaging owns
/// assets plus product manifests. Validation rejects blank text, a leading slash, and
/// empty, `.` or `..` slash-separated segments. It checks trimmed text but leaves the stored
/// strings unchanged and does not inspect files or symlinks; this is not a filesystem sandbox.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestProduct {
    /// Required recipe identity; currently only `browser-app` deserializes.
    pub kind: ManifestProductKind,
    /// Required controller output language; currently only `typescript` deserializes.
    pub emit: ManifestProductEmit,
    /// Output directory relative to the package root; defaults to `dist`.
    #[serde(default = "default_product_out")]
    pub out: String,
    /// Template source directory relative to the package root; defaults to `pages`.
    #[serde(default = "default_product_templates")]
    pub templates: String,
    /// Stylesheet source directory relative to the package root; defaults to `styles`.
    #[serde(default = "default_product_styles")]
    pub styles: String,
    /// Public asset source directory relative to the package root; defaults to `public`.
    #[serde(default = "default_product_public")]
    pub public: String,
    /// Asset-index filename relative to `out`; defaults to `assets.json`.
    #[serde(default = "default_product_assets_manifest")]
    pub assets_manifest: String,
    /// Controller-index filename relative to `out`; defaults to `controllers.json`.
    #[serde(default = "default_product_controllers_json")]
    pub controllers_json: String,
    /// Optional shader artifact packaging config. When present, the build
    /// copies precompiled WGSL and reflection into `out/generated/`.
    /// `None` omits these assets; presence does not validate the files here.
    #[serde(default)]
    pub shaders: Option<ManifestProductShaders>,
    /// Optional prebuilt wasm module packaging config. When present, top-level
    /// linked `.wasm` files are copied into `out/generated/wasm/`; this does not
    /// generate wasm or change the TypeScript controller route.
    #[serde(default)]
    pub wasm: Option<ManifestProductWasm>,
}

/// Product recipe vocabulary, independent of compiler target availability.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ManifestProductKind {
    /// Browser application recipe, serialized as `browser-app`.
    BrowserApp,
}

/// Controller output route accepted by the browser-app product recipe.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
pub enum ManifestProductEmit {
    /// TypeScript controllers, serialized as `typescript`; this does not enable a backend.
    #[serde(rename = "typescript")]
    TypeScript,
    /// WebAssembly 1.0 module emitted via the external `faber-emit-wasm` plugin.
    #[serde(rename = "wasm")]
    Wasm,
}

/// `[dispatch]` package policy for native host providers.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ManifestDispatch {
    /// Explicit provider additions; route analysis still supplies inferred providers, so an
    /// empty list removes nothing. Validation accepts only provider-name segments and requires
    /// the raw `[build] target` value to equal `"rust"` when this list is nonempty; unlike target
    /// identity resolution, that comparison does not trim whitespace or apply aliases.
    pub providers: Vec<String>,
}

/// `[check]` settings for the package check command (product view only).
///
/// The `radix-program` compiler projection tolerates `[check]` as an
/// unknown product table; only this view declares and validates its shape.
/// Layering per key: CLI `--complexity-budget` / `--kernel-complexity-budget`
/// beats the same-named key here, which beats the driver's baked default.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "kebab-case")]
pub struct ManifestCheck {
    /// Cognitive-complexity warning budget (`W0046`) for `faber check`; `None`
    /// leaves the baked driver default in place, and `0` disables `W0046` for
    /// non-kernel functions.
    pub complexity_budget: Option<u32>,

    /// Advisory kernel-entry complexity warning budget (`W0046`) for
    /// `faber check` (kernel functions); `None` leaves the baked kernel
    /// default in place, and `0` disables `W0046` for kernel functions.
    /// Warns only; never gates kernel admission.
    pub kernel_complexity_budget: Option<u32>,

    /// Advisory line budget for top-of-file header comments (`W0070`); `None`
    /// leaves the baked default (`10`) in place, and `0` disables `W0070`.
    /// Manifest-only (no CLI flag).
    pub header_comment_budget: Option<u32>,
}

/// `[format]` settings for `faber format` (product view only).
///
/// The `radix-program` compiler projection tolerates `[format]` as an unknown
/// product table; only this view declares and validates its shape. There is
/// no built-in width: with neither the flag nor this key, output is not
/// wrapped. Layering: CLI `--width` beats `width` here.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ManifestFormat {
    /// Wrap width in display columns for `faber format`; `None` leaves width to the CLI,
    /// or disables wrapping if no override is supplied. A raw value lets
    /// `manifest_format_width` reject zero, negative, or non-integer values by key.
    pub width: Option<toml::Value>,
    /// Output surface style (`"preserve"`, `"canonical"`, or `"compact"`); `None` leaves
    /// style to the CLI, defaulting to `preserve`. A raw value lets `manifest_format_style`
    /// reject non-string or unknown spellings by key.
    pub style: Option<toml::Value>,
}

// Keep serde defaults in one literal-to-owned-string adapter; defaults are still subject
// to the same path validation as explicit recipe values.
macro_rules! product_path_default {
    ($name:ident, $value:literal) => {
        fn $name() -> String {
            $value.to_owned()
        }
    };
}

product_path_default!(default_product_out, "dist");
product_path_default!(default_product_templates, "pages");
product_path_default!(default_product_styles, "styles");
product_path_default!(default_product_public, "public");
product_path_default!(default_product_assets_manifest, "assets.json");
product_path_default!(default_product_controllers_json, "controllers.json");

/// Read the product manifest after a successful build-layout lookup.
///
/// `Ok(None)` means discovery failed or the resulting manifest path did not pass `exists`.
/// Discovery reads the compiler projection, so it can fail even for an existing manifest.
/// Only errors from the subsequent product read are propagated. This is a settings probe,
/// not the strict package-validation seam, and it does not call `validate_manifest`.
fn input_manifest(
    input: &Path,
) -> Result<Option<(FaberManifest, std::path::PathBuf)>, Box<Diagnostic>> {
    // A default from this probe is not evidence that the manifest is valid: layout lookup
    // can reject compiler metadata before the stricter product reader below is reached.
    let Ok(layout) = super::discover_build_layout(input) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    Ok(Some((manifest, layout.manifest_path)))
}

/// Resolve the package build-target identity, substituting FHIR for an omitted target.
///
/// Shared by build, check, library checking, and interpreted execution. `Ok(None)` means
/// layout discovery failed or the resulting manifest path was absent; each caller applies
/// its own no-manifest policy. Discovery failures include compiler-manifest read/parse
/// failures and are suppressed by `input_manifest`. After successful discovery, invalid
/// product fields and unsupported target spellings are errors rather than defaults.
/// A present manifest with no target resolves to the portable FHIR identity. This neither
/// runs full manifest validation nor checks backend availability or package-route support.
///
/// # Errors
///
/// Propagates strict product-read failures after layout discovery, or a build-target mapping
/// diagnostic for an unsupported spelling or a compiler-internal target.
pub fn manifest_package_build_target(input: &Path) -> Result<Option<Target>, Box<Diagnostic>> {
    let Some((manifest, path)) = input_manifest(input)? else {
        return Ok(None);
    };
    let edition = manifest_edition(&manifest.package.edition, &path)?;
    manifest_build_target_for_edition(manifest.build.target.as_deref(), edition, &path).map(Some)
}

/// Return an explicitly declared spelling for external target dispatch when
/// the built-in target lookup failed. Invalid manifests remain with the caller.
pub fn manifest_target_spelling(input: &Path) -> Option<String> {
    let (manifest, path) = input_manifest(input).ok()??;
    manifest_edition(&manifest.package.edition, &path).ok()?;
    manifest.build.target
}

/// The `[build] target` explicitly declared for an input's package.
///
/// `Ok(None)` means layout discovery failed, no manifest passed the existence probe, or
/// `[build]` named no target. Discovery errors, including compiler-manifest read/parse
/// failures, are suppressed. Unlike `manifest_package_build_target`, this does not substitute
/// FHIR for an omitted target, so callers can distinguish declared from defaulted identity.
/// Plain `faber check` uses a declared target only. No full validation or availability check
/// occurs here.
///
/// # Errors
///
/// Propagates strict product-read failures after successful layout discovery, or target
/// mapping diagnostics for unsupported or compiler-internal targets.
pub fn manifest_declared_build_target(input: &Path) -> Result<Option<Target>, Box<Diagnostic>> {
    let Some((manifest, path)) = input_manifest(input)? else {
        return Ok(None);
    };
    let edition = manifest_edition(&manifest.package.edition, &path)?;
    match manifest.build.target.as_deref() {
        None => Ok(None),
        Some(_) => {
            manifest_build_target_for_edition(manifest.build.target.as_deref(), edition, &path)
                .map(Some)
        }
    }
}

/// Test whether the governing manifest has exact `[build] kind = "lib"`.
///
/// `Ok(false)` when layout discovery fails, the manifest path is absent, the kind defaults
/// to `bin`, or the kind has any other spelling. This is a read-only declaration probe, not
/// build-kind validation; it does not check required provider metadata, supported target
/// lists, or entry shape. Like the target probes, it suppresses discovery diagnostics.
///
/// # Errors
///
/// Propagates strict product-read failures only after successful layout discovery.
pub fn manifest_declares_library(input: &Path) -> Result<bool, Box<Diagnostic>> {
    let Some((manifest, _)) = input_manifest(input)? else {
        return Ok(false);
    };
    Ok(manifest.build.kind == "lib")
}

/// Resolve the manifest `[check]` section for an input path.
///
/// `None` when no package layout is discoverable, no manifest exists, or
/// the product-view parse fails — the caller then applies the baked
/// defaults, and the strict product-view validation seam reports the parse
/// failure (fail closed there, not here). Per-budget layering is resolved
/// by the caller: CLI flag beats the section key, which beats the baked
/// default.
pub(crate) fn manifest_check_section(input: &Path) -> Option<ManifestCheck> {
    // Same discovery + read seam as `input_manifest`; a read failure here
    // degrades to `None` so the caller applies the baked defaults.
    input_manifest(input)
        .ok()
        .flatten()
        .map(|(manifest, _)| manifest.check)
}

/// Apply manifest `[check]` complexity budgets (with optional CLI overrides) to `config`.
///
/// Each CLI override beats its matching `[check]` key in `faber.toml`, which beats the
/// driver's baked default; the ordinary and kernel budgets never borrow each other's layer.
#[must_use]
pub fn apply_manifest_check_budgets(
    config: radix::module::Config,
    input: &Path,
    complexity_budget: Option<u32>,
    kernel_complexity_budget: Option<u32>,
) -> radix::module::Config {
    let check = manifest_check_section(input);
    let budget = complexity_budget.or_else(|| check.as_ref()?.complexity_budget);
    let kernel_budget =
        kernel_complexity_budget.or_else(|| check.as_ref()?.kernel_complexity_budget);
    let header_budget = check.as_ref().and_then(|c| c.header_comment_budget);
    let config = match budget {
        Some(budget) => config.with_complexity_budget(budget),
        None => config,
    };
    let config = match kernel_budget {
        Some(budget) => config.with_kernel_complexity_budget(budget),
        None => config,
    };
    match header_budget {
        Some(budget) => config.with_header_comment_budget(budget),
        None => config,
    }
}

/// Resolve and validate package-level route prefix aliases for `input` from its
/// nearest `faber.toml`, combining scoped `[dependencies]` targets with explicit
/// `[routes]` overrides (`[routes]` wins on key collision).
///
/// Returns an empty map when `input` does not belong to a manifest-backed package.
///
/// # Errors
///
/// Propagates manifest read/parse errors and invalid `[routes]` validation errors.
pub fn resolve_manifest_route_aliases(
    input: &Path,
) -> Result<BTreeMap<String, String>, Box<Diagnostic>> {
    let Some((manifest, path)) = input_manifest(input)? else {
        return Ok(BTreeMap::new());
    };
    validate_routes_table(&manifest.routes, &path)?;
    let mut aliases = BTreeMap::new();
    for (dep_key, dep_val) in &manifest.dependencies {
        if radix::module::semantic::passes::routes::route_alias_key_is_valid(dep_key)
            && radix::module::semantic::passes::routes::route_alias_target_is_valid(dep_val)
        {
            aliases.insert(dep_key.clone(), dep_val.clone());
        }
    }
    for (alias, target) in &manifest.routes {
        aliases.insert(alias.clone(), target.clone());
    }
    Ok(aliases)
}

/// The `[locale] locale` a package manifest declares for an input path.
///
/// `None` when layout discovery fails, no manifest passes the existence probe, the product
/// read fails, or the locale is absent/blank. Returns a trimmed id without checking that a
/// pack exists. Reference lookup (`faber explain`) uses it as a best-effort reader preference,
/// then chooses the product default. It does not read `[locale] pack` or source frontmatter.
pub(crate) fn manifest_locale(input: &Path) -> Option<String> {
    input_manifest(input)
        .ok()
        .flatten()
        .and_then(|(manifest, _)| manifest.locale.locale)
        .map(|locale| locale.trim().to_owned())
        .filter(|locale| !locale.is_empty())
}

/// Map `[format] width` to a manifest wrap-width preference.
///
/// `None` means the key is absent, not that a CLI width must be disabled. This is a pure
/// value check: `path` attributes diagnostics and is not read. The caller resolves precedence.
///
/// # Errors
///
/// Fails when the width is zero, negative, not an integer, or above `u32::MAX`.
pub fn manifest_format_width(
    format: &ManifestFormat,
    path: &Path,
) -> Result<Option<std::num::NonZeroU32>, Box<Diagnostic>> {
    let Some(value) = format.width.as_ref() else {
        return Ok(None);
    };
    let Some(width) = value
        .as_integer()
        .and_then(|width| u32::try_from(width).ok())
        .and_then(std::num::NonZeroU32::new)
    else {
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml format.width must be a positive integer, found {value}"
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_format_width_invalid")
            .with_arg("key", "format.width")
            .with_arg("width", value.to_string()),
        ));
    };
    Ok(Some(width))
}

/// Resolve the effective `faber format` wrap width for an input path: CLI
/// `--width N` > manifest `[format] width` > `None` (no wrapping; no built-in default).
/// Layout discovery failure or an absent manifest returns the CLI value. After successful
/// discovery, reads and validates the manifest width before applying the flag: unlike device
/// selection, an invalid width is an error even when the flag would win. This validates only
/// the width, not the full manifest.
///
/// # Errors
///
/// Propagates product-read failures after successful layout discovery, or invalid widths
/// from `manifest_format_width`. Compiler-manifest discovery errors are suppressed.
pub fn resolve_format_width(
    cli: Option<std::num::NonZeroU32>,
    input_path: &Path,
) -> Result<Option<std::num::NonZeroU32>, Box<Diagnostic>> {
    let Some((manifest, path)) = input_manifest(input_path)? else {
        return Ok(cli);
    };
    let manifest_width = manifest_format_width(&manifest.format, &path)?;
    Ok(cli.or(manifest_width))
}

/// Validate `[format] style` (`"preserve"`, `"canonical"`, `"compact"`, or `"common"`).
///
/// `Ok(None)` when the key is absent. Non-string values or unsupported spellings fail closed
/// with `package_format_style_invalid`.
///
/// # Errors
///
/// Fails when `[format] style` is present and is not one of `"preserve"`, `"canonical"`,
/// `"compact"`, or `"common"`.
pub fn manifest_format_style(
    format: &ManifestFormat,
    path: &Path,
) -> Result<Option<radix::module::driver::FormatStyle>, Box<Diagnostic>> {
    let Some(value) = format.style.as_ref() else {
        return Ok(None);
    };
    let Some(style) = value
        .as_str()
        .and_then(radix::module::driver::FormatStyle::from_spelling)
    else {
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml format.style must be 'preserve', 'canonical', 'compact', or 'common', found {value}"
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_format_style_invalid")
            .with_arg("key", "format.style")
            .with_arg("style", value.to_string()),
        ));
    };
    Ok(Some(style))
}

/// Resolve the effective `faber format` surface style for an input path: CLI
/// `--canonical` / `--compact` / `--common` > manifest `[format] style` > `Preserve`.
///
/// Validates any manifest `[format] style` before applying the CLI override so an invalid
/// manifest key is never hidden by a flag.
///
/// # Errors
///
/// Propagates product-read failures after successful layout discovery, or invalid style
/// values from `manifest_format_style`.
pub fn resolve_format_style(
    cli: Option<radix::module::driver::FormatStyle>,
    input_path: &Path,
) -> Result<radix::module::driver::FormatStyle, Box<Diagnostic>> {
    let Some((manifest, path)) = input_manifest(input_path)? else {
        return Ok(cli.unwrap_or_default());
    };
    let manifest_style = manifest_format_style(&manifest.format, &path)?;
    Ok(cli.or(manifest_style).unwrap_or_default())
}

/// Map a manifest `[device] device` value to a device choice after trimming it. `None`
/// when the key is absent — the caller applies the portable default `auto`.
/// An unsupported spelling, including an empty string, returns a structured diagnostic.
/// The path only attributes that diagnostic; no file or device is opened.
///
/// # Errors
///
/// Fails when the manifest names a device spelling outside the supported set
/// (`cpu`, `metal`, `cuda`, `amd`, `interpreter`).
pub fn manifest_device_choice(
    device: Option<&str>,
    path: &Path,
) -> Result<Option<DeviceChoice>, Box<Diagnostic>> {
    match device.map(str::trim) {
        None => Ok(None),
        Some(spelling) => match DeviceChoice::from_spelling(spelling) {
            Some(choice) => Ok(Some(choice)),
            None => Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml device.device '{spelling}' is not supported; use 'cpu', 'metal', 'cuda', 'amd', or 'interpreter'"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_device_unsupported")
                .with_arg("key", "device.device")
                .with_arg("device", spelling.to_owned()),
            )),
        }
    }
}

/// Native routine provider policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvidersChoice {
    Auto,
    None,
}

/// Validate the native routine provider policy.
pub fn manifest_device_providers(
    value: Option<&str>,
    path: &Path,
) -> Result<Option<ProvidersChoice>, Box<Diagnostic>> {
    match value.map(str::trim) {
        None => Ok(None),
        Some("auto") => Ok(Some(ProvidersChoice::Auto)),
        Some("none") => Ok(Some(ProvidersChoice::None)),
        Some(value) => Err(Box::new(
            crate::package_diagnostic_error(format!("unsupported device.providers '{value}'"))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_device_providers_invalid")
                .with_arg("key", "device.providers")
                .with_arg("value", value.to_owned()),
        )),
    }
}

/// Resolve CLI over manifest, defaulting to automatic providers.
#[must_use]
pub fn resolve_providers(cli: Option<ProvidersChoice>, input: &Path) -> ProvidersChoice {
    cli.or_else(|| {
        let (manifest, path) = input_manifest(input).ok().flatten()?;
        manifest_device_providers(manifest.device.providers.as_deref(), &path)
            .ok()
            .flatten()
    })
    .unwrap_or(ProvidersChoice::Auto)
}

/// Discover a `[product]` recipe and its package root + entry path for a build input.
///
/// Returns `Ok(None)` when no `faber.toml` exists for `input` or the manifest declares no
/// `[product]` section. Propagates manifest read/validation errors when a manifest exists.
///
/// # Errors
///
/// Returns a package diagnostic when the manifest cannot be parsed, fails validation, or
/// omits `[paths] entry` for a product package.
pub fn manifest_product_for_input(
    input: &Path,
) -> Result<Option<(std::path::PathBuf, std::path::PathBuf, ManifestProduct)>, Box<Diagnostic>> {
    let Ok(layout) = super::discover_build_layout(input) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    let Some(product) = manifest.product.clone() else {
        return Ok(None);
    };
    validate_manifest(&manifest, &layout.manifest_path)?;
    let Some(entry_rel) = manifest.paths.entry.as_deref() else {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml paths.entry is required for a [product] package",
            )
            .with_file(layout.manifest_path.display().to_string())
            .with_arg("issue", "missing_binary_entry"),
        ));
    };
    let entry_path = layout
        .package_root
        .join(&manifest.paths.source)
        .join(entry_rel);
    Ok(Some((layout.package_root, entry_path, product)))
}

/// Return the manifest's explicit `[device] device` selection when present, or `Ok(None)` when
/// discovery fails, no manifest exists, or the key is omitted.
///
/// # Errors
///
/// Propagates product-read failures after successful discovery, or an unsupported
/// `[device] device` diagnostic.
#[cfg(feature = "run")]
pub fn resolve_manifest_device_selection(
    input_path: &Path,
) -> Result<Option<DeviceSelection>, Box<Diagnostic>> {
    let Ok(layout) = super::discover_build_layout(input_path) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    let manifest_device =
        manifest_device_choice(manifest.device.device.as_deref(), &layout.manifest_path)?;
    Ok(manifest_device.map(DeviceChoice::selection))
}

/// Resolve a device request: CLI `--device` > manifest `[device] device` > `cpu`.
///
/// A CLI choice returns immediately without reading the manifest. Without it, failed
/// discovery or an absent manifest defaults explicitly to `cpu`. Discovery includes a
/// compiler-view read, whose errors are suppressed; only after that succeeds is the product
/// view read strictly. This resolves a request, not a capability probe, admission decision,
/// or open device.
///
/// # Errors
///
/// Without a CLI override, propagates product-read failures after successful discovery, or an
/// unsupported `[device] device` diagnostic. Other validation belongs to package loading.
#[cfg(feature = "run")]
pub fn resolve_device_selection(
    cli: Option<DeviceChoice>,
    input_path: &Path,
) -> Result<DeviceSelection, Box<Diagnostic>> {
    if let Some(device) = cli {
        return Ok(device.selection());
    }
    Ok(resolve_manifest_device_selection(input_path)?.unwrap_or(DeviceSelection::Cpu))
}

/// Map a manifest `[device] threads` value to a CPU worker count.
///
/// `None` when the key is absent: the caller applies the device default, and this helper
/// does not validate the selection. A present count requires a positive integer and an
/// absent or explicit `cpu` selection. Numeric validation precedes device validation, so a
/// bad count takes diagnostic priority. No file is read.
///
/// # Errors
/// Fails when the count is zero, negative, not an integer or above `u32::MAX`,
/// when `[device] device` is unsupported, or when it names a device other
/// than `cpu`.
pub fn manifest_device_threads(
    device: &ManifestDevice,
    path: &Path,
) -> Result<Option<std::num::NonZeroU32>, Box<Diagnostic>> {
    let Some(value) = device.threads.as_ref() else {
        return Ok(None);
    };
    let Some(count) = value
        .as_integer()
        .and_then(|count| u32::try_from(count).ok())
        .and_then(std::num::NonZeroU32::new)
    else {
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml device.threads must be a positive integer, found {value}"
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_device_threads_invalid")
            .with_arg("key", "device.threads")
            .with_arg("threads", value.to_string()),
        ));
    };
    if let Some(choice) = manifest_device_choice(device.device.as_deref(), path)?
        && choice != DeviceChoice::Cpu
    {
        let spelling = choice.spelling();
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml device.threads applies only to the cpu device, but device.device is '{spelling}'"
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_device_threads_requires_cpu")
            .with_arg("key", "device.threads")
            .with_arg("device", spelling),
        ));
    }
    Ok(Some(count))
}

/// Validate `[device] stream_chunk_bytes` without performing package discovery.
///
/// `None` when the key is absent. A present value must be a positive integer that fits `u64`.
///
/// # Errors
/// Returns a package diagnostic naming `device.stream_chunk_bytes` for zero, negative,
/// non-integer, or out-of-range values.
#[cfg(feature = "run")]
pub fn manifest_device_stream_chunk_bytes(
    device: &ManifestDevice,
    path: &Path,
) -> Result<Option<std::num::NonZeroU64>, Box<Diagnostic>> {
    let Some(value) = device.stream_chunk_bytes.as_ref() else {
        return Ok(None);
    };
    let Some(bytes) = value
        .as_integer()
        .and_then(|bytes| u64::try_from(bytes).ok())
        .and_then(std::num::NonZeroU64::new)
    else {
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml device.stream_chunk_bytes must be a positive integer, found {value}"
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_device_stream_chunk_bytes_invalid")
            .with_arg("key", "device.stream_chunk_bytes")
            .with_arg("stream_chunk_bytes", value.to_string()),
        ));
    };
    Ok(Some(bytes))
}

/// The `[device] cuda_libdevice` path of a manifest, resolved against the
/// manifest's directory. `None` when the key is absent. Nonblank values are joined
/// verbatim without canonicalization, whitespace removal, or existence checks.
///
/// # Errors
/// Fails when the key is present but blank after trimming. `manifest_path` supplies both
/// the relative-path base and diagnostic attribution; neither it nor the result is opened.
pub fn manifest_device_cuda_libdevice(
    device: &ManifestDevice,
    manifest_path: &Path,
) -> Result<Option<std::path::PathBuf>, Box<Diagnostic>> {
    manifest_device_path(
        device.cuda_libdevice.as_deref(),
        "cuda_libdevice",
        manifest_path,
    )
}

/// The `[device] amd_device_libs` directory of a manifest, resolved against the manifest's
/// directory exactly as `cuda_libdevice` is. `None` when the key is absent.
///
/// # Errors
/// Fails when the key is present but blank after trimming.
pub fn manifest_device_amd_device_libs(
    device: &ManifestDevice,
    manifest_path: &Path,
) -> Result<Option<std::path::PathBuf>, Box<Diagnostic>> {
    manifest_device_path(
        device.amd_device_libs.as_deref(),
        "amd_device_libs",
        manifest_path,
    )
}

/// Resolve one optional `[device]` path key against the manifest directory.
fn manifest_device_path(
    value: Option<&str>,
    key: &str,
    manifest_path: &Path,
) -> Result<Option<std::path::PathBuf>, Box<Diagnostic>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.trim().is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error(format!("faber.toml device.{key} must not be empty"))
                .with_file(manifest_path.display().to_string())
                .with_arg("issue", format!("package_device_{key}_empty"))
                .with_arg("key", format!("device.{key}")),
        ));
    }
    let path = std::path::PathBuf::from(value);
    if path.is_absolute() {
        return Ok(Some(path));
    }
    let base = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    Ok(Some(base.join(path)))
}

/// Resolve and validate package `[diagnostics]` policy for `input_path`, merging `cli_policy`
/// on top so CLI flags always override `faber.toml`.
///
/// Fails closed with a structured diagnostic if a discovered `faber.toml` cannot be read,
/// fails to parse, or contains an invalid `[diagnostics]` entry.
///
/// # Errors
/// Returns the manifest I/O, parse, or `[diagnostics]` validation diagnostic.
pub fn resolve_diagnostic_policy(
    cli_policy: &radix::module::driver::DiagnosticPolicy,
    input_path: &Path,
) -> Result<radix::module::driver::DiagnosticPolicy, Box<Diagnostic>> {
    resolve_package_diagnostic_policy(cli_policy, input_path)
}

/// Whether kernels run at the default tier for the package that owns
/// `input_path`: the `--safe` flag, or `[device] safe = true` in its
/// `faber.toml`. True `cli_safe` short-circuits without reading a manifest. Otherwise
/// discovery/read/parse failure counts as false here; this helper reports no diagnostics.
#[must_use]
pub fn resolve_safe_kernels(cli_safe: bool, input_path: &Path) -> bool {
    cli_safe
        || input_manifest(input_path)
            .ok()
            .flatten()
            .is_some_and(|(manifest, _)| manifest.device.safe)
}

/// Whether kernels are deterministic for the package that owns `input_path`:
/// the `--deterministic` flag, or `[device] deterministic = true` in its
/// `faber.toml`. As [`resolve_safe_kernels`], a true flag short-circuits and
/// a manifest failure counts as false.
#[must_use]
pub fn resolve_deterministic_kernels(cli_deterministic: bool, input_path: &Path) -> bool {
    cli_deterministic
        || input_manifest(input_path)
            .ok()
            .flatten()
            .is_some_and(|(manifest, _)| manifest.device.deterministic)
}

/// Resolved `[target.llvm]` manifest settings for one package or source input.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LlvmTargetConfig {
    /// Manifest `opt` override (`"none" | "basic" | "O2" | "O3"`).
    pub opt: Option<String>,
    /// Manifest `arch` override.
    pub arch: Option<String>,
    /// Manifest `llvm_dir` override.
    pub llvm_dir: Option<String>,
    /// Manifest `clang` override.
    pub clang: Option<String>,
    /// Manifest `linker` override.
    pub linker: Option<String>,
    /// Phase 4 reserved `cgu_count` (`>= 1` when validated).
    pub cgu_count: Option<u32>,
    /// Phase 4 reserved `thinlto` flag.
    pub thinlto: Option<bool>,
}

/// Resolve `[target.llvm]` settings from the `faber.toml` owning `input_path`.
/// Blank strings are ignored; discovery/read/parse failure returns defaults.
#[must_use]
pub fn resolve_llvm_target_config(input_path: &Path) -> LlvmTargetConfig {
    let trimmed = |value: Option<&str>| {
        value
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    input_manifest(input_path)
        .ok()
        .flatten()
        .and_then(|(manifest, _)| {
            manifest.target.get("llvm").map(|target| LlvmTargetConfig {
                opt: trimmed(target.opt.as_deref()),
                arch: trimmed(target.arch.as_deref()),
                llvm_dir: trimmed(target.llvm_dir.as_deref()),
                clang: trimmed(target.clang.as_deref()),
                linker: trimmed(target.linker.as_deref()),
                cgu_count: target.cgu_count,
                thinlto: target.thinlto,
            })
        })
        .unwrap_or_default()
}

/// Resolve the native linker executable override for the package that owns `input_path`:
/// CLI `--linker` takes precedence over `[target.clif] linker` in `faber.toml`.
/// Empty values are ignored and defer to platform defaults.
#[must_use]
pub fn resolve_clif_linker(
    cli_linker: Option<&Path>,
    input_path: &Path,
) -> Option<std::path::PathBuf> {
    if let Some(explicit) = cli_linker
        && !explicit.as_os_str().is_empty()
    {
        return Some(explicit.to_path_buf());
    }
    input_manifest(input_path)
        .ok()
        .flatten()
        .and_then(|(manifest, _)| {
            manifest
                .target
                .get("clif")
                .and_then(|target| target.linker.as_deref())
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(std::path::PathBuf::from)
        })
}

/// Resolve the native linker executable override for `faber build -t llvm`:
/// CLI `--linker` > `[target.llvm].linker` > `[target.clif].linker` > `None`.
/// Empty values are ignored and defer to the next source or platform defaults.
#[must_use]
pub fn resolve_llvm_linker(
    cli_linker: Option<&Path>,
    input_path: &Path,
) -> Option<std::path::PathBuf> {
    if let Some(explicit) = cli_linker
        && !explicit.as_os_str().is_empty()
    {
        return Some(explicit.to_path_buf());
    }
    input_manifest(input_path)
        .ok()
        .flatten()
        .and_then(|(manifest, _)| {
            ["llvm", "clif"].into_iter().find_map(|key| {
                manifest
                    .target
                    .get(key)
                    .and_then(|target| target.linker.as_deref())
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(std::path::PathBuf::from)
            })
        })
}

/// Resolve the explicit CUDA libdevice path for the package that owns
/// `input_path`: the `[device] cuda_libdevice` key of its discovered `faber.toml`.
/// `None` means discovery failed, no manifest passed the existence probe, or the key is
/// absent. The resulting path need not exist; only nonblank text is required here.
///
/// # Errors
///
/// Propagates product-read failures after successful discovery or a blank-path diagnostic.
/// Discovery's own compiler-manifest read/parse errors are suppressed.
pub fn resolve_cuda_libdevice(
    input_path: &Path,
) -> Result<Option<std::path::PathBuf>, Box<Diagnostic>> {
    let Ok(layout) = super::discover_build_layout(input_path) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    manifest_device_cuda_libdevice(&manifest.device, &layout.manifest_path)
}

/// Resolve the explicit ROCm device-library directory for the package that owns
/// `input_path`: the `[device] amd_device_libs` key of its discovered `faber.toml`.
/// `None` means discovery failed, no manifest passed the existence probe, or the key is
/// absent. The resulting path need not exist; only nonblank text is required here.
///
/// # Errors
///
/// Propagates product-read failures after successful discovery or a blank-path diagnostic.
pub fn resolve_amd_device_libs(
    input_path: &Path,
) -> Result<Option<std::path::PathBuf>, Box<Diagnostic>> {
    let Ok(layout) = super::discover_build_layout(input_path) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    manifest_device_amd_device_libs(&manifest.device, &layout.manifest_path)
}

/// Resolve streaming chunk bytes: CLI `--stream-chunk-bytes` > manifest key > off.
///
/// A CLI choice short-circuits manifest reads; zero is invalid. Discovery failure or absent
/// manifest means streaming is off. This option is device-neutral policy; dispatch eligibility
/// is decided by the device runner.
///
/// # Errors
/// Returns a package diagnostic for an invalid CLI value or a malformed manifest value when no
/// CLI override is supplied.
#[cfg(feature = "run")]
pub fn resolve_stream_chunk_bytes(
    cli: Option<u64>,
    input_path: &Path,
) -> Result<Option<std::num::NonZeroU64>, Box<Diagnostic>> {
    if let Some(bytes) = cli {
        return std::num::NonZeroU64::new(bytes).map(Some).ok_or_else(|| {
            Box::new(
                crate::package_diagnostic_error("--stream-chunk-bytes must be a positive integer")
                    .with_arg("issue", "package_device_stream_chunk_bytes_invalid")
                    .with_arg("key", "--stream-chunk-bytes")
                    .with_arg("stream_chunk_bytes", bytes.to_string()),
            )
        });
    }
    let Ok(layout) = super::discover_build_layout(input_path) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    manifest_device_stream_chunk_bytes(&manifest.device, &layout.manifest_path)
}

/// Resolve CPU workers: CLI `--threads N` > manifest `[device] threads` > route default.
///
/// `selection` must already be resolved. A supplied flag returns without reading the
/// manifest; on CPU, zero currently maps to `None`, as does an absent effective count.
/// Without a flag, non-CPU selections return `None` without reading CPU defaults. Thus a
/// reference run ignores a manifest worker default, while a CPU run validates it.
///
/// # Errors
/// Returns `E_THREADS_REQUIRES_CPU` for a flag with a non-CPU selection. On CPU without
/// a flag, propagates product-read failures after successful discovery and invalid worker
/// defaults from `manifest_device_threads`. Discovery failure (including its compiler-view
/// read/parse errors) or an absent manifest returns `None`, not proof of a valid default.
#[cfg(feature = "run")]
pub fn resolve_cpu_threads(
    cli: Option<u32>,
    selection: DeviceSelection,
    input_path: &Path,
) -> Result<Option<std::num::NonZeroU32>, Box<Diagnostic>> {
    if let Some(threads) = cli {
        if selection != DeviceSelection::Cpu {
            return Err(Box::new(
                crate::exit_status::usage_diagnostic_error(
                    "`--threads` is valid only with `--device cpu`",
                )
                .with_arg("issue", "E_THREADS_REQUIRES_CPU")
                .with_arg("device", selection.spelling()),
            ));
        }
        return Ok(std::num::NonZeroU32::new(threads));
    }
    if selection != DeviceSelection::Cpu {
        return Ok(None);
    }
    let Ok(layout) = super::discover_build_layout(input_path) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    manifest_device_threads(&manifest.device, &layout.manifest_path)
}

/// Resolve emitted-host workers with the same explicit/manifest/default precedence as the CPU
/// device, but without selecting a device-session route. `None` is intentionally retained for
/// the generated program to resolve half of its cores at runtime.
///
/// # Errors
/// Returns a diagnostic for product-manifest read/parse errors or an invalid manifest worker
/// value. A CLI count wins without reading the manifest.
pub fn resolve_emitted_host_threads(
    cli: Option<u32>,
    input_path: &Path,
) -> Result<Option<std::num::NonZeroU32>, Box<Diagnostic>> {
    if let Some(threads) = cli {
        return Ok(std::num::NonZeroU32::new(threads));
    }
    let Ok(layout) = super::discover_build_layout(input_path) else {
        return Ok(None);
    };
    if !layout.manifest_path.exists() {
        return Ok(None);
    }
    let manifest = read_manifest(&layout.manifest_path)?;
    manifest_device_threads(&manifest.device, &layout.manifest_path)
}

/// Copy manifest host inputs into the device image's `f32` representation.
///
/// Preserves names, ordering within each flat list, and empty lists/maps. The casts round
/// `f64` values and may overflow to infinity; this projection does not check shapes or ranges.
#[must_use]
pub(crate) fn manifest_device_inputs(
    inputs: &BTreeMap<String, Vec<f64>>,
) -> BTreeMap<String, Vec<f32>> {
    inputs
        .iter()
        .map(|(name, values)| {
            (
                name.clone(),
                values
                    .iter()
                    .map(|value| {
                        // The payload stores f32 even though TOML numbers deserialize through f64.
                        *value as f32
                    })
                    .collect(),
            )
        })
        .collect()
}

/// Read and deserialize a `faber.toml` manifest.
///
/// Unknown manifest fields are rejected by the manifest structs so spelling
/// mistakes become diagnostics rather than silently ignored configuration. Success proves
/// deserialization and absence of retired `[device] backend` and `steps` keys, not semantic or cross-field validity;
/// the package loader calls `validate_manifest` separately. Reads only the named file and
/// performs no discovery, path normalization, pack loading, or device admission.
///
/// # Errors
///
/// Returns an I/O diagnostic for unreadable/non-UTF-8 text, `invalid_package_manifest` for
/// rejected TOML or fields, or a diagnostic for a retired device key. These
/// diagnostics carry `path`; no partial manifest is returned.
pub fn read_manifest(path: &Path) -> Result<FaberManifest, Box<Diagnostic>> {
    let source =
        fs::read_to_string(path).map_err(|err| Box::new(Diagnostic::io_error(path, &err)))?;
    let manifest = toml::from_str::<FaberManifest>(&source).map_err(|err| {
        Box::new(
            crate::package_diagnostic_error(format!("invalid faber.toml manifest: {err}"))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_package_manifest"),
        )
    })?;
    reject_retired_manifest_aliases(&source, &manifest.package.edition, path)?;
    if manifest.device.backend.is_some() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml [device] backend was renamed: use `device = \"cpu\" | \"metal\" | \"cuda\" | \"amd\"` under [device]",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "package_device_backend_renamed")
            .with_arg("replacement_key", "device"),
        ));
    }
    if manifest.device.steps.is_some() {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml [device] steps is retired")
                .with_file(path.display().to_string())
                .with_arg("issue", "package_device_steps_retired"),
        ));
    }
    Ok(manifest)
}

/// Reread the manifest for a package spec previously established by discovery.
///
/// Legacy manifestless inputs (file or directory without `faber.toml`) return
/// `Ok(None)`. A spec whose manifest was read and validated during discovery
/// must keep its manifest: a later missing or unreadable manifest is a
/// diagnostic, never a silent `None` default. Success establishes the read/parse contract
/// only; it does not repeat semantic validation if the file changed after discovery.
/// The lookup probes `spec.source_root` and its immediate parent, in that order, rather
/// than opening a saved handle to the original manifest. Discovery/reading is not atomic.
///
/// # Errors
/// Returns a missing-after-discovery diagnostic or propagates strict read/parse failures.
pub(super) fn manifest_for_spec(
    spec: &radix::program::discovery::PackageSpec,
) -> Result<Option<FaberManifest>, Box<Diagnostic>> {
    if !spec.manifest_backed {
        return Ok(None);
    }
    let Some(path) = radix::program::frontmatter::manifest_path_for_spec(spec) else {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "package manifest faber.toml is missing after discovery validated it",
            )
            .with_file(
                spec.package_root
                    .join(super::MANIFEST_FILE)
                    .display()
                    .to_string(),
            )
            .with_arg("issue", "package_manifest_missing_after_validation"),
        ));
    };
    read_manifest(&path).map(Some)
}

/// Validate product constraints after deserialization, stopping at the first diagnostic.
///
/// Does not mutate the manifest or access referenced paths. Checks identity and source roots
/// before build-kind requirements, then target tables and product settings. Device selection
/// and worker-count validation require `runner`; CUDA path and positive-step checks do not.
/// Dependency version syntax, backend availability, and artifact existence are not checked.
/// Locale validation requires nonblank ids and a locale alongside a pack path; it does not
/// load the pack or check its metadata id. Binary/library rules deliberately differ: a
/// binary needs `paths.entry` and no target list, whereas a library needs provider metadata
/// and a nonempty target list, without requiring an executable entry.
///
/// # Errors
/// Returns a file-attributed package diagnostic for the first unsupported or inconsistent value.
pub(crate) fn validate_manifest(
    manifest: &FaberManifest,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    validate_package_identity(manifest, path)?;

    match manifest.build.kind.as_str() {
        "bin" => validate_binary_build(manifest, path)?,
        "lib" => validate_library_build(manifest, path)?,
        kind => {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml build.kind '{kind}' is not supported"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_build_kind_unsupported")
                .with_arg("kind", kind.to_owned()),
            ));
        }
    }

    validate_target_tables(&manifest.target, path)?;
    validate_diagnostics_table(&manifest.diagnostics, path)?;
    validate_routes_table(&manifest.routes, path)?;

    // Validate defaults at load time as well as in resolvers, so a supported CLI override
    // does not make an invalid package configuration valid.
    #[cfg(feature = "run")]
    manifest_device_choice(manifest.device.device.as_deref(), path)?;
    manifest_device_providers(manifest.device.providers.as_deref(), path)?;
    // Worker defaults must be well formed even when the selected route will not use them.
    #[cfg(feature = "run")]
    manifest_device_threads(&manifest.device, path)?;
    #[cfg(feature = "run")]
    manifest_device_stream_chunk_bytes(&manifest.device, path)?;

    manifest_device_cuda_libdevice(&manifest.device, path)?;
    manifest_device_amd_device_libs(&manifest.device, path)?;

    manifest_format_width(&manifest.format, path)?;
    manifest_format_style(&manifest.format, path)?;

    if let Some(product) = &manifest.product {
        validate_product(product, path)?;
    }

    if let Some(locale) = manifest.locale.locale.as_deref()
        && locale.trim().is_empty()
    {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml locale must not be empty")
                .with_file(path.display().to_string()),
        ));
    }

    if let Some(pack) = manifest.locale.pack.as_deref() {
        if pack.trim().is_empty() {
            return Err(Box::new(
                crate::package_diagnostic_error("faber.toml locale.pack must not be empty")
                    .with_file(path.display().to_string()),
            ));
        }
        if manifest.locale.locale.is_none() {
            // Name both accepted sections because serde also accepts the reader alias.
            return Err(Box::new(
                crate::package_diagnostic_error(
                    "faber.toml locale.pack requires locale (section [locale] or legacy [reader])",
                )
                .with_file(path.display().to_string()),
            ));
        }
    }

    validate_dependencies_and_dispatch(manifest, path)?;

    Ok(())
}

/// Check nonempty dependency pins, provider-name syntax, and target-specific host policy.
/// No dependency resolution or version parsing occurs; provider additions require the raw
/// target string `rust`. Ordered maps give deterministic first-failure order within dependency
/// and target tables; provider entries retain authored list order.
fn validate_dependencies_and_dispatch(
    manifest: &FaberManifest,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    radix::program::manifest::validate_dependencies_table(&manifest.dependencies, path)?;

    for provider in &manifest.dispatch.providers {
        if provider.trim().is_empty() || !is_valid_provider_segment(provider) {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml [dispatch].providers entry `{provider}` is invalid"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_dispatch_provider"),
            ));
        }
    }

    if !manifest.dispatch.providers.is_empty() && manifest.build.target.as_deref() != Some("rust") {
        return Err(Box::new(
            crate::package_not_yet(
                "faber.toml [dispatch] is only supported for the Rust package target",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "dispatch_target_unsupported"),
        ));
    }

    for (target, config) in &manifest.target {
        if target.trim().is_empty() {
            return Err(Box::new(
                crate::package_diagnostic_error("faber.toml [target] key must not be empty")
                    .with_file(path.display().to_string())
                    .with_arg("issue", "invalid_target_table"),
            ));
        }
        if let Some(bindings) = config.bindings.as_deref()
            && bindings.trim().is_empty()
        {
            return Err(Box::new(
                crate::package_diagnostic_error(
                    "faber.toml target bindings path must not be empty",
                )
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_target_bindings"),
            ));
        }
        if config.host.is_some() && target != "rust" {
            return Err(Box::new(
                crate::package_diagnostic_error(
                    "faber.toml target host policy is only supported for target.rust",
                )
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_target_host")
                .with_arg("target", target.to_owned()),
            ));
        }
        if let Some(linker) = config.linker.as_deref() {
            if linker.trim().is_empty() {
                return Err(Box::new(
                    crate::package_diagnostic_error("faber.toml target linker must not be empty")
                        .with_file(path.display().to_string())
                        .with_arg("issue", "invalid_target_linker")
                        .with_arg("target", target.to_owned()),
                ));
            }
            if target != "clif" && target != "llvm" {
                return Err(Box::new(
                    crate::package_diagnostic_error(
                        "faber.toml target linker override is only supported for target.clif or target.llvm",
                    )
                    .with_file(path.display().to_string())
                    .with_arg("issue", "invalid_target_linker")
                    .with_arg("target", target.to_owned()),
                ));
            }
        }
        validate_llvm_target_fields(target, config, path)?;
        for (name, version) in &config.dependencies {
            if name.trim().is_empty() || version.trim().is_empty() {
                return Err(Box::new(
                    crate::package_diagnostic_error(
                        "faber.toml target dependency names and versions must be non-empty",
                    )
                    .with_file(path.display().to_string())
                    .with_arg("issue", "invalid_target_dependency"),
                ));
            }
        }
    }
    Ok(())
}

fn validate_llvm_target_fields(
    target: &str,
    config: &ManifestTarget,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    let target_err = |message: String, issue: &str| {
        Err(Box::new(
            crate::package_diagnostic_error(message)
                .with_file(path.display().to_string())
                .with_arg("issue", issue)
                .with_arg("target", target.to_owned()),
        ))
    };
    if target != "llvm" {
        if config.opt.is_some() {
            return target_err(
                "faber.toml target opt is only supported for target.llvm".to_owned(),
                "invalid_target_opt",
            );
        }
        if config.llvm_dir.is_some() {
            return target_err(
                "faber.toml target llvm_dir is only supported for target.llvm".to_owned(),
                "invalid_target_llvm_dir",
            );
        }
        if config.clang.is_some() {
            return target_err(
                "faber.toml target clang is only supported for target.llvm".to_owned(),
                "invalid_target_clang",
            );
        }
        if config.cgu_count.is_some() {
            return target_err(
                "faber.toml target cgu_count is only supported for target.llvm".to_owned(),
                "invalid_target_cgu_count",
            );
        }
        if config.thinlto.is_some() {
            return target_err(
                "faber.toml target thinlto is only supported for target.llvm".to_owned(),
                "invalid_target_thinlto",
            );
        }
        return Ok(());
    }
    if let Some(opt) = config.opt.as_deref()
        && !matches!(opt, "none" | "basic" | "O2" | "O3")
    {
        return target_err(
            format!("faber.toml [target.llvm].opt '{opt}' must be one of: none, basic, O2, O3"),
            "invalid_target_opt",
        );
    }
    if let Some(llvm_dir) = config.llvm_dir.as_deref()
        && llvm_dir.trim().is_empty()
    {
        return target_err(
            "faber.toml [target.llvm].llvm_dir must not be empty".to_owned(),
            "invalid_target_llvm_dir",
        );
    }
    if let Some(clang) = config.clang.as_deref()
        && clang.trim().is_empty()
    {
        return target_err(
            "faber.toml [target.llvm].clang must not be empty".to_owned(),
            "invalid_target_clang",
        );
    }
    if config.cgu_count == Some(0) {
        return target_err(
            "faber.toml [target.llvm].cgu_count must be >= 1".to_owned(),
            "invalid_target_cgu_count",
        );
    }
    Ok(())
}

/// Check package/provider names and the source-layout assumptions used by discovery.
/// Only `src` and `.` are accepted source roots; path existence is checked elsewhere.
fn validate_package_identity(manifest: &FaberManifest, path: &Path) -> Result<(), Box<Diagnostic>> {
    if manifest.package.name.trim().is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml package.name must not be empty")
                .with_file(path.display().to_string()),
        ));
    }
    if !is_valid_provider_segment(&manifest.package.name) {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml package.name must contain only ASCII letters, numbers, underscore, or hyphen",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "invalid_package_name"),
        ));
    }

    if manifest.package.version.trim().is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml package.version must not be empty")
                .with_file(path.display().to_string()),
        ));
    }

    radix::program::manifest::manifest_edition(&manifest.package.edition, path)?;

    if manifest.paths.source.trim().is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml paths.source must not be empty")
                .with_file(path.display().to_string()),
        ));
    }

    // Manifest rediscovery probes only the conventional source directory and package
    // root. Accepting custom roots here would let discovery create specs whose manifest
    // later resolvers could not reliably find.
    match manifest.paths.source.trim() {
        "src" | "." => {}
        unsupported => {
            return Err(Box::new(
                crate::package_not_yet(format!(
                    "faber.toml paths.source '{unsupported}' is not supported: only \"src\" (the default) and \".\" (the package root) are allowed until a usage contract for custom source roots is decided"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_member_unsupported_source_root")
                .with_arg("source", unsupported.to_owned())
                .with_arg("supported_source_roots", "src,.")
                .with_arg("reason", "custom_source_root_usage_contract_pending"),
            ));
        }
    }

    if let Some(entry) = manifest.paths.entry.as_deref()
        && entry.trim().is_empty()
    {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml paths.entry must not be empty")
                .with_file(path.display().to_string()),
        ));
    }

    if let Some(library) = &manifest.library
        && !is_valid_provider_segment(&library.provider)
    {
        return Err(Box::new(
                crate::package_diagnostic_error(
                    "faber.toml library.provider must contain only ASCII letters, numbers, underscore, or hyphen",
                )
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_library_provider"),
            ));
    }
    Ok(())
}

/// Validate every configurable recipe path without creating or inspecting product files.
fn validate_product(product: &ManifestProduct, path: &Path) -> Result<(), Box<Diagnostic>> {
    match product.kind {
        // Only BrowserApp exists today; future kind variants will need their
        // own dispatch here rather than falling through silently.
        ManifestProductKind::BrowserApp => {}
    }
    match product.emit {
        ManifestProductEmit::TypeScript | ManifestProductEmit::Wasm => {}
    }

    validate_product_path("out", &product.out, path)?;
    validate_product_path("templates", &product.templates, path)?;
    validate_product_path("styles", &product.styles, path)?;
    validate_product_path("public", &product.public, path)?;
    validate_product_path("assets_manifest", &product.assets_manifest, path)?;
    validate_product_path("controllers_json", &product.controllers_json, path)?;
    if let Some(shaders) = &product.shaders {
        validate_product_path("shaders.source", &shaders.source, path)?;
    }
    if let Some(wasm) = &product.wasm {
        validate_product_path("wasm.source", &wasm.source, path)?;
    }
    Ok(())
}

/// Reject empty, absolute-slash, or traversing slash-separated recipe paths.
/// This is a lexical check on trimmed text, not canonicalization or a symlink boundary.
fn validate_product_path(field: &str, value: &str, path: &Path) -> Result<(), Box<Diagnostic>> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed == "."
        || trimmed == ".."
        || trimmed
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml product.{field} must be a non-empty relative path without traversal"
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "invalid_product_path")
            .with_arg("field", field.to_owned()),
        ));
    }
    Ok(())
}

/// Require one binary entry and an accepted target; target lists are library-only.
fn validate_binary_build(manifest: &FaberManifest, path: &Path) -> Result<(), Box<Diagnostic>> {
    if manifest.paths.entry.is_none() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml paths.entry is required when build.kind = \"bin\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "missing_binary_entry"),
        ));
    }
    let edition = manifest_edition(&manifest.package.edition, path)?;
    let is_wasm_product_target = manifest
        .product
        .as_ref()
        .is_some_and(|product| product.emit == ManifestProductEmit::Wasm)
        && manifest
            .build
            .target
            .as_deref()
            .is_some_and(|target| target.trim().eq_ignore_ascii_case("wasm"));
    if !is_wasm_product_target {
        manifest_build_target_for_edition(manifest.build.target.as_deref(), edition, path)?;
    }
    if !manifest.build.targets.is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml build.targets is only valid when build.kind = \"lib\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "binary_targets_unsupported"),
        ));
    }
    Ok(())
}

/// Require provider metadata and a nonempty list of accepted consumer targets.
/// This does not require a binary entry or check that each backend is compiled in. Only
/// `build.targets` is mapped here; an optional singular `build.target` is not checked by this
/// library-specific validator, so successful validation is not a general target-resolution proof.
fn validate_library_build(manifest: &FaberManifest, path: &Path) -> Result<(), Box<Diagnostic>> {
    if manifest.library.is_none() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml [library] is required when build.kind = \"lib\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "missing_library_table"),
        ));
    }
    if manifest.build.targets.is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml build.targets must not be empty when build.kind = \"lib\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "missing_library_targets"),
        ));
    }
    let edition = manifest_edition(&manifest.package.edition, path)?;
    for target in &manifest.build.targets {
        if target.trim().is_empty() {
            return Err(Box::new(
                crate::package_diagnostic_error(
                    "faber.toml build.targets entries must not be empty",
                )
                .with_file(path.display().to_string())
                .with_arg("issue", "empty_library_target"),
            ));
        }
        manifest_build_target_for_edition(Some(target), edition, path)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "manifest_test.rs"]
mod tests;
