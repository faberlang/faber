//! Parser-independent command requests exchanged with product dispatch.
//!
//! These owned values record user intent for checking, emission, verification,
//! and building. They contain paths, targets, warning policy, and separate code
//! and diagnostic locale selections; they do not load packs, validate paths or
//! target capabilities, analyze source, print, or exit. Product dispatch in
//! `faber` chooses file/package routes and applies the supported options.
//!
//! The structs deliberately have no constructors enforcing cross-field rules.
//! A target identity is not proof that its backend or command route is available;
//! consumers must check capabilities and reject unsupported combinations. Empty
//! input vectors and `-` denote stdin on single-source routes, not package input.
//! Optional fields request overrides; absence leaves the consuming route's
//! default policy in control, rather than implying a globally fixed default.
//! Additional command options can live in product dispatch rather than these
//! carriers; these values are not a lossless record of the command line.

use std::path::PathBuf;

/// Diagnostic reporting style requested from a command's renderer.
///
/// This choice does not change severity, warning policy, or reader locale.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DiagnosticMode {
    /// Use the command's normal human-readable output; the default reporting request.
    #[default]
    Normal,

    /// Print one expanded phase-aware record per normalized diagnostic.
    Diagnostics,
}

/// Request semantic checking, with package routing and post-analysis warning policy.
///
/// The carrier does not execute the request. Consumers must combine service
/// success with any errors introduced by `deny_warnings` or `deny_codes`.
/// This request has no backend field: target-specific refusal probes are
/// separate product inputs, not inferred from the diagnostic or reader locale.
#[derive(Debug)]
pub struct CheckCommand {
    /// Compile-time admission policy for device functions.
    pub device_mode: crate::driver::DeviceMode,

    /// Input file path, `-`, or empty for stdin.
    pub input: Vec<String>,

    /// Explicit request for package routing. False still permits automatic
    /// path-based package discovery; true does not make stdin a valid package.
    pub package: bool,

    /// Whether selected unresolved/import-driven semantic errors become warnings.
    pub permissive: bool,

    /// Promote all warning diagnostics to errors.
    pub deny_warnings: bool,

    /// Catalog codes whose warning diagnostics should be promoted to errors.
    /// An empty vector requests no code-specific promotion.
    pub deny_codes: Vec<String>,

    /// Reporting style for normalized diagnostics.
    pub diagnostic_mode: DiagnosticMode,

    /// Requested path to a TOML pack for diagnostic rendering, not tokenization.
    /// `None` requests no path override; loading/support belongs to dispatch.
    pub diagnostics_locale_pack: Option<PathBuf>,

    /// Requested reader-locale identifier, resolved by product policy rather
    /// than this carrier. `None` leaves source/package/default selection intact.
    pub locale: Option<String>,

    /// Requested diagnostic-message locale identifier, independent of the
    /// reader locale. `None` leaves message-locale selection to the consumer.
    pub diagnostics_locale: Option<String>,
}

/// Request an emitted artifact or reflection data without requesting execution.
///
/// The output family is selected by `target`; it is not restricted to source
/// text. Dispatch must check target availability and support for output-mode,
/// reflection, and sidecar options before treating the request as actionable.
#[derive(Debug)]
pub struct EmitCommand {
    /// Input arguments; single-source routes use the first path, `-`, or an
    /// empty vector for stdin. Single-source adapters ignore later entries.
    pub input: Vec<String>,

    /// Explicit request for package routing. False still permits automatic
    /// path-based package discovery; true does not make stdin a valid package.
    pub package: bool,

    /// Target identity for the requested artifact; availability is checked downstream.
    pub target: crate::codegen::Target,

    /// Request reflection JSON instead of the ordinary artifact. Targets
    /// without reflection data must be rejected by the consuming route.
    pub reflection: bool,

    /// Requested NVVM kernel descriptor JSON sidecar path (`llvm-text` only).
    /// `None` requests no sidecar; this carrier does not enforce target pairing.
    #[cfg(feature = "mir-llvm")]
    pub cuda_descriptor: Option<PathBuf>,

    /// Destination override for artifact output, including text or reflection
    /// on routes that support it. `None` leaves normal stdout/output policy in
    /// place; binary serialization and writing belong to product postprocessing.
    pub output: Option<PathBuf>,

    /// Reporting style for normalized diagnostics.
    pub diagnostic_mode: DiagnosticMode,

    /// Requested path to a TOML pack for diagnostic rendering, not tokenization.
    /// `None` requests no path override; loading/support belongs to dispatch.
    pub diagnostics_locale_pack: Option<PathBuf>,

    /// Requested reader-locale identifier, resolved by product policy rather
    /// than this carrier. `None` leaves source/package/default selection intact.
    pub locale: Option<String>,

    /// Requested diagnostic-message locale identifier, independent of the
    /// reader locale. `None` leaves message-locale selection to the consumer.
    pub diagnostics_locale: Option<String>,

    /// Output mode controlling access modifiers and entry-point emission.
    pub output_mode: crate::codegen::OutputMode,

    /// Explicit Swift library module-name override. `None` leaves the emitter's
    /// default naming policy; other target behavior is consumer-specific.
    pub module_name: Option<String>,
}

/// Request source verification and aspect coverage reporting.
///
/// This is not a request to execute a program or invoke a target compiler;
/// package handling is the dispatcher's responsibility. Verification services
/// may use an external aspect checker; constructing this request launches nothing.
#[derive(Debug)]
pub struct VerifyCommand {
    /// Input arguments; single-source routes use the first path, `-`, or an
    /// empty vector for stdin. Single-source adapters ignore later entries.
    pub input: Vec<String>,

    /// Explicit request for package routing. False still permits automatic
    /// path-based package discovery; true does not make stdin a valid package.
    pub package: bool,
}

/// Request a product build from a file or package path.
///
/// Product dispatch owns source loading, package/manifest policy, generated
/// artifacts, and any external tool invocations. This value alone neither
/// proves target support nor creates the output directory.
#[derive(Debug)]
pub struct BuildCommand {
    /// Compile-time admission policy for device functions.
    pub device_mode: crate::driver::DeviceMode,

    /// Input file or package path.
    pub input: String,

    /// Destination directory for build artifacts. Target-specific assembly may
    /// place generated source and further build products beneath it. The CLI
    /// uses `.` when omitted; `out_dir_explicit` preserves whether the user
    /// supplied this destination for target-specific publication policy.
    pub out_dir: PathBuf,

    /// Whether the destination directory was explicitly supplied by the caller.
    /// Package Rust builds use this to copy the final Cargo artifact to `out_dir`
    /// without changing the legacy package-local output when `-o` is omitted.
    pub out_dir_explicit: bool,

    /// Explicit request for package routing. False still permits automatic
    /// path-based package discovery; true does not make stdin a valid package.
    pub package: bool,

    /// Whether to request a release build profile when applicable.
    pub release: bool,

    /// Requested emitted-host worker count. Product policy resolves it against the manifest
    /// after target selection; the compiler config distinguishes runtime default from fixed.
    pub threads: Option<u32>,

    /// Requested build target, subject to manifest selection when
    /// `target_explicit` is false and to downstream capability checks.
    pub target: crate::codegen::Target,

    /// Whether the target came from an explicit CLI/config selection rather
    /// than a command default. The product build route uses this to decide
    /// whether a manifest build target may replace `target`.
    pub target_explicit: bool,

    /// Promote all warning diagnostics to errors.
    pub deny_warnings: bool,

    /// Catalog codes whose warning diagnostics should be promoted to errors.
    /// An empty vector requests no code-specific promotion.
    pub deny_codes: Vec<String>,

    /// Requested reader-locale identifier, resolved by product policy rather
    /// than this carrier. `None` leaves source/package/default selection intact.
    pub locale: Option<String>,

    /// Requested diagnostic-message locale identifier, independent of the
    /// reader locale. `None` leaves message-locale selection to the consumer.
    pub diagnostics_locale: Option<String>,

    /// Reporting style for source diagnostics.
    pub diagnostic_mode: DiagnosticMode,
}
