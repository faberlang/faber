//! Zero-dependency typed in-process emitter library trait and process-wide registry.
//!
//! WHY: Keeps the dependency DAG completely inverted between the `faber` library
//! (`faber_cli` / `faber-device-runtime`) and individual emitter libraries
//! (`emitters-rs/*` and Stage-1-generated `emitters-gen/*`). Neither side depends on
//! the other; a thin composition binary (`faber-bundle`) links any subset of emitter
//! crates, registers them here before entering `faber_cli::run_cli()`, and every
//! capability query, emit, build, and GPU kernel compilation dispatches directly
//! in-process through typed requests and responses.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, PoisonError, RwLock};

/// Operation requested of an in-process emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitterVerb {
    /// Emit target source or object bytes without invoking an external toolchain.
    Emit,
    /// Emit and compile/assemble a runnable or linkable artifact.
    Build,
    /// Emit a multi-file package bundle JSON payload (`package_files_v1`).
    BuildFiles,
}

impl EmitterVerb {
    /// Canonical verb spelling used in diagnostics and external CLI parity.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Emit => "emit",
            Self::Build => "build",
            Self::BuildFiles => "build-files",
        }
    }
}

/// Optimization level for direct native ISA backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptMode {
    /// No optimization passes (`--opt none`).
    None,
    /// Default basic optimization passes (`--opt basic`).
    Basic,
}

/// Output artifact mode for AMD GPU KIR emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdOutputMode {
    /// LLVM IR (`.ll`) output (default).
    Llvm,
    /// Direct gfx942 ISA assembly/lowering (`--direct`).
    Direct,
    /// Linked HSACO code object (`--hsaco`).
    Hsaco,
}

/// Output encoding requested from an emitter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OutputFormat {
    /// Target's default output (source text or binary artifact).
    #[default]
    Default,
    /// Structured JSON envelope (`--json`).
    Json,
    /// Disassembly / text assembly output (`--asm`, ISA target).
    Asm,
    /// Pretty-printed KIR diagnostic dump (`--kir`, GPU targets).
    Kir,
    /// Combined single-module JSON descriptor (`--module --json`, Metal target).
    ModuleJson,
}

/// Optional L3 `.fwlf` fragment-cache configuration for in-process Wasm emission.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WasmFragmentOptions {
    /// Read-only shared fragment lookup directory (`wasm-fragments/<emitter_sha256>/`).
    pub cache_dir: Option<PathBuf>,
    /// Private per-invocation staging directory for newly lowered `.fwlf` fragments.
    pub stage_dir: Option<PathBuf>,
    /// Maximum staged bytes accepted in this invocation (`0` means unbounded).
    pub max_stage_bytes: u64,
    /// Optional path to write JSON fragment-cache statistics.
    pub stats_file: Option<PathBuf>,
}

/// Typed options controlling an emitter invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmitterOptions {
    /// The compiler resolved Norma from its own embedded distribution.
    ///
    /// Defaults to false for callers supplying independent IR or sources.
    pub builtin_norma: bool,
    /// Emit a library artifact without an executable entry point (`--library`).
    pub library: bool,
    /// Include package test units (`--with-tests`).
    pub with_tests: bool,
    /// Requested output encoding.
    pub output_format: OutputFormat,
    /// Target architecture triple for ISA backends (`--arch`).
    pub arch: Option<String>,
    /// Optimization level for ISA backends (`--opt`).
    pub opt: Option<OptMode>,
    /// Selected kernel entry names for Metal module specialization (`--taken`).
    pub taken: Vec<String>,
    /// AMD GPU lowering mode (`--direct` / `--hsaco`).
    pub amd_mode: Option<AmdOutputMode>,
    /// Optional ROCm device library directory for AMD HSACO linking (`--amd-device-libs`).
    pub amd_device_libs: Option<PathBuf>,
    /// Optional L3 `.fwlf` fragment-cache directories for in-process Wasm emission.
    pub wasm_fragments: Option<WasmFragmentOptions>,
}

/// Input payload passed to an in-process emitter.
#[derive(Debug, Clone, Copy)]
pub enum EmitterInput<'a> {
    /// Single `+++ sexp <tier>` text document.
    Document(&'a str),
    /// On-disk `EmitterPackage` v1 transport directory (`package.json` + per-module files).
    PackageDir(&'a Path),
    /// Sealed in-memory IR payload for zero-serialization in-process dispatch.
    ///
    /// Callers pass a reference to the tier's sealed IR value (e.g.
    /// `&Vec<(radix_kir::Program, radix_kir::Target)>`, `&radix_lir::Program`,
    /// `&radix_hir_fhir::loaded::LoadedUnit`, or
    /// `&(radix_hir_fhir::emitter_package::EmitterPackage, Vec<radix_hir_fhir::loaded::LoadedUnit>)`).
    /// Emitters sharing that IR crate downcast via `Any::downcast_ref` without
    /// stringifying to `+++ sexp` and re-parsing.
    SealedIr(&'a dyn Any),
}

/// Complete typed request for one in-process emitter call.
#[derive(Debug, Clone)]
pub struct EmitterRequest<'a> {
    /// Requested verb (`emit`, `build`, or `build-files`).
    pub verb: EmitterVerb,
    /// Single document, package directory, or sealed in-memory IR input.
    pub input: EmitterInput<'a>,
    /// Typed invocation options.
    pub options: EmitterOptions,
}

impl<'a> EmitterRequest<'a> {
    /// Construct an `emit` request for a single document with default options.
    #[must_use]
    pub fn emit_document(document: &'a str) -> Self {
        Self {
            verb: EmitterVerb::Emit,
            input: EmitterInput::Document(document),
            options: EmitterOptions::default(),
        }
    }

    /// Construct a `build` request for a single document with default options.
    #[must_use]
    pub fn build_document(document: &'a str) -> Self {
        Self {
            verb: EmitterVerb::Build,
            input: EmitterInput::Document(document),
            options: EmitterOptions::default(),
        }
    }

    /// Construct an `emit` request for a package transport directory with default options.
    #[must_use]
    pub fn emit_package_dir(dir: &'a Path) -> Self {
        Self {
            verb: EmitterVerb::Emit,
            input: EmitterInput::PackageDir(dir),
            options: EmitterOptions::default(),
        }
    }

    /// Construct a `build` request for a package transport directory with default options.
    #[must_use]
    pub fn build_package_dir(dir: &'a Path) -> Self {
        Self {
            verb: EmitterVerb::Build,
            input: EmitterInput::PackageDir(dir),
            options: EmitterOptions::default(),
        }
    }

    /// Construct an `emit` request for a sealed in-memory IR value with default options.
    #[must_use]
    pub fn emit_sealed_ir(ir: &'a dyn Any) -> Self {
        Self {
            verb: EmitterVerb::Emit,
            input: EmitterInput::SealedIr(ir),
            options: EmitterOptions::default(),
        }
    }

    /// Construct a `build` request for a sealed in-memory IR value with default options.
    #[must_use]
    pub fn build_sealed_ir(ir: &'a dyn Any) -> Self {
        Self {
            verb: EmitterVerb::Build,
            input: EmitterInput::SealedIr(ir),
            options: EmitterOptions::default(),
        }
    }

    /// Attach explicit invocation options.
    #[must_use]
    pub fn with_options(mut self, options: EmitterOptions) -> Self {
        self.options = options;
        self
    }
}

/// Successful output produced by an in-process emitter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmitterPayload {
    /// Emitted text or compiled artifact bytes.
    pub bytes: Vec<u8>,
    /// Whether the artifact represents an executable binary.
    pub executable: bool,
}

impl EmitterPayload {
    /// Construct a non-executable payload from UTF-8 text.
    #[must_use]
    pub fn text(text: String) -> Self {
        Self {
            bytes: text.into_bytes(),
            executable: false,
        }
    }

    /// Construct a non-executable payload from raw bytes.
    #[must_use]
    pub fn bytes(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            executable: false,
        }
    }

    /// Construct an executable binary payload from raw bytes.
    #[must_use]
    pub fn executable(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            executable: true,
        }
    }
}

/// Structured refusal returned by an in-process emitter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmitterRefusal {
    /// Process-equivalent exit status (`2` for target refusal, `64` usage, `65` data, `66` I/O, `69` unavailable, `70` build).
    pub status: u8,
    /// Protocol refusal kind (typically `"refusal"`).
    pub kind: String,
    /// Refusal category (`"not_yet"`, `"unsupported"`, `"target_refusal"`, `"section"`, `"build"`, `"usage"`, `"io"`, ...).
    pub category: String,
    /// Machine-readable issue code.
    pub issue: String,
    /// Canonical target name.
    pub target: String,
    /// Construct or stage shape tag.
    pub shape: String,
    /// Human-readable refusal message.
    pub message: String,
}

impl EmitterRefusal {
    /// Render as a single-line protocol JSON refusal record.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(128 + self.message.len());
        write!(
            out,
            "{{\"kind\":\"{}\",\"category\":\"{}\",\"issue\":\"{}\",\"target\":\"{}\",\"shape\":\"{}\",\"message\":\"{}\"}}",
            escape_json(&self.kind),
            escape_json(&self.category),
            escape_json(&self.issue),
            escape_json(&self.target),
            escape_json(&self.shape),
            escape_json(&self.message),
        )
        .unwrap_or(());
        out
    }
}

/// Failure returned by an in-process emitter call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitterError {
    /// Structured refusal with typed fields (no JSON round-trip needed in-process).
    Refusal(EmitterRefusal),
    /// Pre-serialized single-line JSON refusal (used by pure-Faber generated emitters).
    RawRefusalJson {
        /// Process-equivalent exit status.
        status: u8,
        /// Single-line JSON refusal record without trailing newline.
        json_line: String,
    },
    /// Unstructured error message (e.g. unexpected runtime trap).
    Message {
        /// Process-equivalent exit status.
        status: u8,
        /// Human-readable error message.
        message: String,
    },
}

impl EmitterError {
    /// Construct a structured `"refusal"` error.
    #[must_use]
    pub fn refusal(
        status: u8,
        target: impl Into<String>,
        category: impl Into<String>,
        issue: impl Into<String>,
        shape: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::Refusal(EmitterRefusal {
            status,
            kind: "refusal".to_owned(),
            category: category.into(),
            issue: issue.into(),
            target: target.into(),
            shape: shape.into(),
            message: message.into(),
        })
    }

    /// Construct a structured `"usage"` refusal (status `64`).
    #[must_use]
    pub fn usage(target: &str, message: impl Into<String>) -> Self {
        Self::refusal(
            64,
            target,
            "usage",
            format!("{target}_usage_error"),
            "cli",
            message,
        )
    }

    /// Process-equivalent exit status for this failure.
    #[must_use]
    pub fn status(&self) -> u8 {
        match self {
            Self::Refusal(r) => r.status,
            Self::RawRefusalJson { status, .. } | Self::Message { status, .. } => *status,
        }
    }

    /// Render this failure as protocol stderr bytes (newline-terminated JSON refusal or message).
    #[must_use]
    pub fn to_stderr_bytes(&self) -> Vec<u8> {
        let mut line = match self {
            Self::Refusal(r) => r.to_json_line(),
            Self::RawRefusalJson { json_line, .. } => json_line.clone(),
            Self::Message { message, .. } => message.clone(),
        };
        if !line.ends_with('\n') {
            line.push('\n');
        }
        line.into_bytes()
    }
}

/// One emitter library that can be linked into any Faber binary composition and
/// invoked directly in-process via typed requests.
pub trait InProcessEmitter: Send + Sync + 'static {
    /// Canonical external target name (e.g. `"rust"`, `"ts"`, `"metal"`, `"cuda"`, `"fortran"`).
    fn target(&self) -> &'static str;

    /// Whether this emitter supports zero-copy [`EmitterInput::SealedIr`] inputs.
    fn supports_sealed_ir(&self) -> bool {
        false
    }

    /// Optional embedded host-runtime assets (`(filename, contents)`) paired with emitted artifacts.
    fn runtime_assets(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }

    /// Return the versioned capabilities JSON descriptor for this target.
    ///
    /// # Errors
    ///
    /// Returns an [`EmitterError`] if the emitter cannot serve capabilities (for example,
    /// a Stage-2 placeholder built without Stage-1 code generation).
    fn capabilities_json(&self) -> Result<String, EmitterError>;

    /// Execute one typed `emit`, `build`, or `build-files` request.
    ///
    /// # Errors
    ///
    /// Returns an [`EmitterError`] on unsupported verbs/options, malformed IR input,
    /// target refusals, or build failures.
    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError>;
}

/// Typed options controlling an in-process HIR pass invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PassOptions {
    /// Target name when the pass runs ahead of a specific compilation target, if any.
    pub target: Option<String>,
    /// Include package test units (`--with-tests`).
    pub with_tests: bool,
    /// Optional pass-specific configuration JSON string.
    pub config_json: Option<String>,
}

/// Input payload passed to an in-process HIR pass.
#[derive(Debug, Clone, Copy)]
pub enum PassInput<'a> {
    /// Single `+++ sexp hir` text document.
    Document(&'a str),
    /// On-disk package transport directories (`input` read-only, `output` writable).
    PackageDir {
        /// Read-only input package transport directory (`package.json` + per-module files).
        input: &'a Path,
        /// Writable output package transport directory for transformed module files.
        output: &'a Path,
    },
    /// Sealed in-memory IR payload for zero-serialization in-process dispatch.
    ///
    /// Callers pass a reference to compiler-owned HIR (e.g.
    /// `&radix_hir_fhir::loaded::LoadedUnit` or a package unit envelope) without
    /// `faber-emitter-api` depending on compiler IR crates. Linked passes sharing
    /// that IR crate downcast via `Any::downcast_ref`.
    SealedIr(&'a dyn Any),
}

/// Complete typed request for one in-process HIR pass call.
#[derive(Debug, Clone)]
pub struct PassRequest<'a> {
    /// Single document, package directory pair, or sealed in-memory IR input.
    pub input: PassInput<'a>,
    /// Typed invocation options.
    pub options: PassOptions,
}

impl<'a> PassRequest<'a> {
    /// Construct a pass request for a single HIR document with default options.
    #[must_use]
    pub fn document(document: &'a str) -> Self {
        Self {
            input: PassInput::Document(document),
            options: PassOptions::default(),
        }
    }

    /// Construct a pass request for an input/output package directory pair with default options.
    #[must_use]
    pub fn package_dir(input: &'a Path, output: &'a Path) -> Self {
        Self {
            input: PassInput::PackageDir { input, output },
            options: PassOptions::default(),
        }
    }

    /// Construct a pass request for a sealed in-memory HIR value with default options.
    #[must_use]
    pub fn sealed_ir(ir: &'a dyn Any) -> Self {
        Self {
            input: PassInput::SealedIr(ir),
            options: PassOptions::default(),
        }
    }

    /// Attach explicit invocation options.
    #[must_use]
    pub fn with_options(mut self, options: PassOptions) -> Self {
        self.options = options;
        self
    }
}

/// Successful output produced by an in-process HIR pass.
#[derive(Debug)]
pub enum PassOutput {
    /// Pass made no changes; the caller keeps its input HIR untouched.
    Unchanged,
    /// Transformed single `+++ sexp hir` text document.
    Document(String),
    /// Transformed package unit files were written into the request's output directory.
    PackageWritten,
    /// Owned replacement for a [`PassInput::SealedIr`] input.
    SealedIr(Box<dyn Any + Send>),
}

/// One HIR pass library that can be linked into any Faber binary composition and
/// invoked directly in-process via typed requests.
pub trait InProcessPass: Send + Sync + 'static {
    /// Canonical pass name (e.g. `"inline-const"`, `"my-pass"`).
    fn name(&self) -> &'static str;

    /// Whether this pass supports zero-copy [`PassInput::SealedIr`] inputs.
    fn supports_sealed_ir(&self) -> bool {
        false
    }

    /// Return the versioned capabilities JSON descriptor for this pass.
    ///
    /// # Errors
    ///
    /// Returns an [`EmitterError`] if the pass cannot serve capabilities.
    fn capabilities_json(&self) -> Result<String, EmitterError>;

    /// Execute one typed pass transformation request.
    ///
    /// # Errors
    ///
    /// Returns an [`EmitterError`] on unsupported inputs/options, malformed IR input,
    /// or pass refusals.
    fn transform(&self, request: PassRequest<'_>) -> Result<PassOutput, EmitterError>;
}

/// Validated input accepted by pure-Faber package-capable emitters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FabPackageInput<'a> {
    /// Single `+++ sexp <tier>` text document.
    Document(&'a str),
    /// On-disk `EmitterPackage` v1 transport directory (`package.json` + per-module files).
    PackageDir(&'a Path),
}

fn validate_document_request<'a>(
    target: &'static str,
    request: EmitterRequest<'a>,
) -> Result<&'a str, EmitterError> {
    if request.verb != EmitterVerb::Emit {
        return Err(EmitterError::usage(
            target,
            format!(
                "`{target}` emitter supports only `emit`, not `{}`",
                request.verb.as_str()
            ),
        ));
    }
    let EmitterInput::Document(document) = request.input else {
        return Err(EmitterError::usage(
            target,
            format!("`{target}` emitter accepts single-document input only"),
        ));
    };
    Ok(document)
}

fn validate_package_request<'a>(
    target: &'static str,
    request: EmitterRequest<'a>,
    allowed_verbs: &[EmitterVerb],
) -> Result<(EmitterVerb, FabPackageInput<'a>, EmitterOptions), EmitterError> {
    if !allowed_verbs.contains(&request.verb) {
        let message = if allowed_verbs.is_empty() {
            format!(
                "`{target}` emitter does not accept `{}`",
                request.verb.as_str()
            )
        } else {
            let allowed = allowed_verbs
                .iter()
                .map(|verb| format!("`{}`", verb.as_str()))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "`{target}` emitter supports only {allowed}, not `{}`",
                request.verb.as_str()
            )
        };
        return Err(EmitterError::usage(target, message));
    }
    let input = match request.input {
        EmitterInput::Document(document) => FabPackageInput::Document(document),
        EmitterInput::PackageDir(dir) => FabPackageInput::PackageDir(dir),
        EmitterInput::SealedIr(_) => {
            return Err(EmitterError::usage(
                target,
                format!("`{target}` emitter accepts document or package-directory input only"),
            ));
        }
    };
    Ok((request.verb, input, request.options))
}

fn run_fab_emitter<R, O, F, U, M>(
    target: &'static str,
    invoke: F,
    unpack: U,
    to_payload: M,
) -> Result<EmitterPayload, EmitterError>
where
    F: FnOnce() -> R,
    U: FnOnce(R) -> (bool, i64, O, String),
    M: FnOnce(O) -> EmitterPayload,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(invoke)) {
        Ok(result) => {
            let (ok, status, output, refusal_json) = unpack(result);
            if ok {
                Ok(to_payload(output))
            } else {
                let code = u8::try_from(status).unwrap_or(1);
                Err(EmitterError::RawRefusalJson {
                    status: code,
                    json_line: refusal_json,
                })
            }
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "runtime trap".to_owned());
            Err(EmitterError::Message {
                status: 1,
                message: format!("internal {target} emitter trap: {message}"),
            })
        }
    }
}

/// Shared adapter for Stage-1-generated pure-Faber document emitters (`emitters-gen/*`).
///
/// Validates that the request is a single-document `emit`, invokes the generated
/// `emit_document` function inside `catch_unwind`, and maps its result fields directly
/// to [`EmitterPayload`] or [`EmitterError`].
///
/// # Errors
///
/// Returns an [`EmitterError`] on unsupported verbs/inputs, emitter refusals, or runtime traps.
pub fn execute_fab_document_emitter<R, F, U>(
    target: &'static str,
    request: EmitterRequest<'_>,
    emit_doc: F,
    unpack: U,
) -> Result<EmitterPayload, EmitterError>
where
    F: FnOnce(String) -> R,
    U: FnOnce(R) -> (bool, i64, String, String),
{
    let document = validate_document_request(target, request)?;
    run_fab_emitter(
        target,
        || emit_doc(document.to_owned()),
        unpack,
        EmitterPayload::text,
    )
}

/// Shared adapter for Stage-1-generated pure-Faber binary document emitters (`emitters-gen/*`).
///
/// Validates that the request is a single-document `emit`, invokes the generated
/// `emit_document` function inside `catch_unwind`, and maps its result fields directly
/// to a raw-byte [`EmitterPayload`] or [`EmitterError`].
///
/// # Errors
///
/// Returns an [`EmitterError`] on unsupported verbs/inputs, emitter refusals, or runtime traps.
pub fn execute_fab_binary_document_emitter<R, F, U>(
    target: &'static str,
    request: EmitterRequest<'_>,
    emit_doc: F,
    unpack: U,
) -> Result<EmitterPayload, EmitterError>
where
    F: FnOnce(String) -> R,
    U: FnOnce(R) -> (bool, i64, Vec<u8>, String),
{
    let document = validate_document_request(target, request)?;
    run_fab_emitter(
        target,
        || emit_doc(document.to_owned()),
        unpack,
        EmitterPayload::bytes,
    )
}

/// Shared adapter for Stage-1-generated pure-Faber package-capable text emitters (`emitters-gen/*`).
///
/// Validates that the request verb is listed in `allowed_verbs` and that the input is a single
/// [`EmitterInput::Document`] or [`EmitterInput::PackageDir`], invokes `execute` with the
/// validated verb, [`FabPackageInput`], and [`EmitterOptions`] inside `catch_unwind`, and maps its
/// result fields directly to a UTF-8 [`EmitterPayload`] or [`EmitterError`].
///
/// # Errors
///
/// Returns an [`EmitterError`] on unsupported verbs/inputs, emitter refusals, or runtime traps.
pub fn execute_fab_package_emitter<R, F, U>(
    target: &'static str,
    request: EmitterRequest<'_>,
    allowed_verbs: &[EmitterVerb],
    execute: F,
    unpack: U,
) -> Result<EmitterPayload, EmitterError>
where
    F: FnOnce(EmitterVerb, FabPackageInput<'_>, &EmitterOptions) -> R,
    U: FnOnce(R) -> (bool, i64, String, String),
{
    let (verb, input, options) = validate_package_request(target, request, allowed_verbs)?;
    run_fab_emitter(
        target,
        || execute(verb, input, &options),
        unpack,
        EmitterPayload::text,
    )
}

/// Shared adapter for Stage-1-generated pure-Faber package-capable binary emitters (`emitters-gen/*`).
///
/// Validates that the request verb is listed in `allowed_verbs` and that the input is a single
/// [`EmitterInput::Document`] or [`EmitterInput::PackageDir`], invokes `execute` with the
/// validated verb, [`FabPackageInput`], and [`EmitterOptions`] inside `catch_unwind`, and maps its
/// result fields directly to a raw-byte [`EmitterPayload`] or [`EmitterError`].
///
/// # Errors
///
/// Returns an [`EmitterError`] on unsupported verbs/inputs, emitter refusals, or runtime traps.
pub fn execute_fab_binary_package_emitter<R, F, U>(
    target: &'static str,
    request: EmitterRequest<'_>,
    allowed_verbs: &[EmitterVerb],
    execute: F,
    unpack: U,
) -> Result<EmitterPayload, EmitterError>
where
    F: FnOnce(EmitterVerb, FabPackageInput<'_>, &EmitterOptions) -> R,
    U: FnOnce(R) -> (bool, i64, Vec<u8>, String),
{
    let (verb, input, options) = validate_package_request(target, request, allowed_verbs)?;
    run_fab_emitter(
        target,
        || execute(verb, input, &options),
        unpack,
        EmitterPayload::bytes,
    )
}

static REGISTRY: OnceLock<RwLock<BTreeMap<&'static str, &'static dyn InProcessEmitter>>> =
    OnceLock::new();

fn registry() -> &'static RwLock<BTreeMap<&'static str, &'static dyn InProcessEmitter>> {
    REGISTRY.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Register an in-process emitter for its canonical [`InProcessEmitter::target`].
///
/// Re-registering the same target replaces the previous handler.
pub fn register(emitter: &'static dyn InProcessEmitter) {
    let mut map = registry().write().unwrap_or_else(PoisonError::into_inner);
    map.insert(emitter.target(), emitter);
}

/// Look up a registered in-process emitter by canonical target name.
#[must_use]
pub fn get(target: &str) -> Option<&'static dyn InProcessEmitter> {
    let map = registry().read().unwrap_or_else(PoisonError::into_inner);
    map.get(target).copied()
}

/// Return all registered in-process target names in sorted order.
#[must_use]
pub fn registered_targets() -> Vec<&'static str> {
    let map = registry().read().unwrap_or_else(PoisonError::into_inner);
    map.keys().copied().collect()
}

static PASS_REGISTRY: OnceLock<RwLock<BTreeMap<&'static str, &'static dyn InProcessPass>>> =
    OnceLock::new();

fn pass_registry() -> &'static RwLock<BTreeMap<&'static str, &'static dyn InProcessPass>> {
    PASS_REGISTRY.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Register an in-process HIR pass for its canonical [`InProcessPass::name`].
///
/// Re-registering the same pass name replaces the previous handler.
/// Pass registration is independent of emitter registration.
pub fn register_pass(pass: &'static dyn InProcessPass) {
    let mut map = pass_registry()
        .write()
        .unwrap_or_else(PoisonError::into_inner);
    map.insert(pass.name(), pass);
}

/// Register an in-process HIR pass only if no pass with the same canonical
/// [`InProcessPass::name`] is currently registered.
///
/// Returns `true` if `pass` was newly installed, or `false` if an existing
/// registration was preserved without modification.
pub fn register_pass_if_absent(pass: &'static dyn InProcessPass) -> bool {
    let mut map = pass_registry()
        .write()
        .unwrap_or_else(PoisonError::into_inner);
    if map.contains_key(pass.name()) {
        return false;
    }
    map.insert(pass.name(), pass);
    true
}

/// Register a slice of in-process HIR passes idempotently.
///
/// Each pass is installed if absent; existing registrations with the same
/// canonical [`InProcessPass::name`] are preserved.
pub fn register_passes(passes: &[&'static dyn InProcessPass]) {
    let mut map = pass_registry()
        .write()
        .unwrap_or_else(PoisonError::into_inner);
    for &pass in passes {
        map.entry(pass.name()).or_insert(pass);
    }
}

/// Look up a registered in-process HIR pass by canonical pass name.
#[must_use]
pub fn get_pass(name: &str) -> Option<&'static dyn InProcessPass> {
    let map = pass_registry()
        .read()
        .unwrap_or_else(PoisonError::into_inner);
    map.get(name).copied()
}

/// Return all registered in-process pass names in sorted order.
#[must_use]
pub fn registered_passes() -> Vec<&'static str> {
    let map = pass_registry()
        .read()
        .unwrap_or_else(PoisonError::into_inner);
    map.keys().copied().collect()
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                write!(out, "\\u{:04x}", u32::from(c)).unwrap_or(());
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
