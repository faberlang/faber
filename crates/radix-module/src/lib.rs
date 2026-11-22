//! Single-module compiler driver, services, and feature-gated output carriers.
//!
//! The driver sequences source preparation, lexing/parsing, semantic analysis, target
//! qualification, and emission. Representation and phase implementations live in the public
//! `radix-lexer`, `radix-parser`, `radix-semantic`, `radix-hir`, `radix-mir`, and
//! `radix-mir-lower` crates; this crate exposes their APIs and joins analyzed state to selected
//! consumers. `radix-program` owns package graphs, linking, and artifact assembly; `faber`
//! owns product policy, artifact writing, external builds, and execution orchestration.
//!
//! `Compiler::compile` reads a root file and prepares its import contracts before module
//! compilation. `Compiler::compile_str` accepts already-loaded text and supplies an empty import
//! request: its name is diagnostic identity, not permission to discover packages. Embedders
//! needing explicit imports or analysis-only results use `driver`. Symbols, definition/type IDs,
//! presentation, and analysis side tables must describe the same source snapshot; a traversable
//! HIR tree alone does not establish successful typing. Execution-shaped outputs pass through
//! MIR lowering and validation, while source emitters consume coherent analyzed HIR.
//!
//! `CompileResult` owns diagnostics and optional `Output`. Success requires output and no error
//! diagnostic; warnings can remain. Invalid source, unavailable features, and unsupported target
//! shapes are reported as diagnostics rather than substituted backend guesses. A target identity,
//! an output variant, a compiled-in emitter, and a product build/run route are distinct facts.
//! The enum also carries binary objects and in-memory JIT images, not only generated source.
//!
//! Ordinary compilation returns in-memory artifacts without writing them, linking an executable,
//! or running the program. File/import/locale preparation can read the filesystem and populate
//! session caches; JIT selection additionally generates code in this process. Individual service
//! and tool APIs document stronger effects, such as verification subprocesses. Reuse a compiler
//! only while source layout and cache-affecting policy remain stable: the session is not an
//! incremental source-change invalidation mechanism.
//!
//! For phase contracts start at `driver`; use `services` for product-facing requests, `codegen`
//! for HIR source dispatch, and `mir` for validated lowering and consumers. Public facade modules
//! retain the contracts of their owning crates instead of defining a second pipeline.

// Clippy pedantic allowlist lives in Cargo.toml [lints.clippy] so it covers
// lib, integration tests, examples, and bins (crate attrs only cover lib).

/// Renderable host ABI tables and fingerprints over the `radix-abi` contract.
pub mod abi;
#[cfg(feature = "device")]
/// Optional device analysis, differentiation, and MIR bridge APIs.
pub mod air;
#[cfg(feature = "kir")]
/// The kernel IR (KIR) between MIR and the device printers: types, validator, target table.
pub use radix_kir as kir;
/// Single-quoted ASCII literal payload decoding, owned by `radix-lexer`.
pub use radix_lexer::ascii_literal;
/// HIR obligation recognition, coverage, and external-checker verification.
pub mod aspect;
#[cfg(any(test, feature = "test-support"))]
/// Opt-in test helpers that can write temporary projects and launch target tools.
pub mod backend_smoke;
/// Builtin semantic registries, owned by `radix-semantic`.
pub use radix_semantic::builtins;
/// Normalized CLI annotation facts owned by semantic analysis.
pub mod cli;
/// Versioned static CLI descriptor encoding from analyzed CLI facts.
pub mod cli_descriptor;
/// Analyzed-HIR output dispatch, target adapters, and shared rejection gates.
pub mod codegen;
/// Diagnostic transport, phase conversion, catalog access, and rendering.
pub mod diagnostics;
/// Module analysis, qualification, warning policy, and target-output orchestration.
pub mod driver;
/// Portable file-as-namespace declarations and arena conversion APIs.
pub mod file_interface;
/// HIR representation re-exports, semantic lowering access, and artifact adapters.
pub mod hir;
/// Filesystem lookup for program preparation; not semantic import resolution.
pub(crate) mod import_resolve;
/// Slash-based traversal filter; not a symlink or platform-path containment proof.
pub use import_resolve::contains_path_traversal;
/// Compiler-owned intrinsic signatures and classifications from `radix-intrinsics`.
pub mod intrinsics;
/// Residual kernel-import recognition and manifest-based availability.
pub mod kernel;
/// Tokenization, source spans, symbols, and reader-identity metadata from `radix-lexer`.
pub mod lexer;
/// Direct live-cursor provenance queries over coherent typed HIR.
pub mod live_tuus_cursor;
#[cfg(feature = "mir-llvm")]
/// LLVM tool discovery, assembly verification, and native linking subprocesses.
pub mod llvm_host;
/// Reader-pack schemas, loaders, validated projections, and diagnostic templates.
pub mod locale;
#[cfg(feature = "mir-core")]
/// Execution-shaped representation, validated lowering, and feature-gated consumers.
pub mod mir;
/// Focused numeric/tensor assertion helpers, not a compiler analysis phase.
pub mod tensor_goal_gate;
/// Hexadecimal byte-literal payload decoding, owned by `radix-lexer`.
pub use radix_lexer::octeti_literal;
/// Recursive-descent parser API and recovery contracts from `radix-parser`.
pub mod parser;
/// Path compilation and import-contract preparation below package graph ownership.
pub mod program;
/// Runtime-contract re-exports and locale-derived program display tokens.
pub mod runtime_contract;
/// Semantic coordinator, types, passes, and analyzed facts from `radix-semantic`.
pub mod semantic;
/// Typed checking, inspection, emission, and verification requests for product adapters.
pub mod services;
/// Untyped syntax nodes and traversal from `radix-syntax`.
pub mod syntax;
#[cfg(any(test, feature = "test-support"))]
/// Test-only fixture construction and assertions, also available through `test-support`.
pub mod test_support;
/// Text-literal escape decoding, owned by `radix-lexer`.
pub use radix_lexer::textus_literal;

use std::path::Path;

/// Target identity and feature-availability queries; product capabilities are separate.
pub use codegen::Target;
/// Diagnostic transport, conversion, and catalog queries exposed by `diagnostics`.
pub use diagnostics::{Diagnostic, DiagnosticConvert, is_known_diagnostic_code};
/// Driver configuration, explicit import requests, session memo scope, and warning policy.
pub use driver::{Config, DeviceMode, HostWorkerCount, ModuleCompileRequest, Session, WarnPolicy, apply_warn_policy};

/// Output and diagnostics from one compiler invocation.
///
/// Successful compilations may still carry warnings. Callers should use
/// [`CompileResult::success`] when they need the same success policy as the CLI:
/// target output must exist and no diagnostic may be classified as an error.
pub struct CompileResult {
    /// Owned target artifact; `None` means preparation, analysis, qualification, or emission failed.
    /// Public construction can pair output with errors, so use `success` rather than presence alone.
    pub output: Option<Output>,

    /// Diagnostics in driver accumulation order; empty means no diagnostics were retained.
    /// Warnings are nonfatal unless compilation policy promoted them to errors.
    pub diagnostics: Vec<Diagnostic>,
}

impl CompileResult {
    /// Whether output is present and every retained diagnostic is non-error.
    ///
    /// This only inspects the carrier; it does not apply warning policy, validate manually
    /// constructed output, invoke a target toolchain, or prove execution correctness.
    pub fn success(&self) -> bool {
        self.output.is_some()
            && !self
                .diagnostics
                .iter()
                .any(radix_diagnostics::Diagnostic::is_error)
    }
}

/// Owned artifact selected by target and, for Cranelift, engine policy.
///
/// Source strings are not externally compiled artifacts; object bytes still need linking, and
/// a JIT image must remain alive while used. Variants can exist even when the corresponding
/// emitter is unavailable in this build. The driver checks availability and subset admission;
/// constructing a public carrier manually establishes neither. Consumers choose file delivery,
/// external validation, linking, or execution outside this enum.
pub enum Output {
    /// Experimental EVM deployment and runtime bytecode.
    #[cfg(feature = "mir-evm")]
    Evm(EvmOutput),
    /// Rust source; downstream build and runtime delivery remain separate steps.
    Rust(RustOutput),

    /// TypeScript backend output.
    TypeScript(TypeScriptOutput),

    /// Go backend output.
    Go(GoOutput),

    /// Swift backend output.
    Swift(SwiftOutput),

    /// Python backend output.
    Python(PythonOutput),

    /// Haskell backend output.
    Haskell(HaskellOutput),

    /// Novelty Free Pascal backend output (default-off `hir-pascal` feature).
    #[cfg(feature = "hir-pascal")]
    Pascal(PascalOutput),

    /// Novelty `GnuCOBOL` free-format output emitted from checked HIR.
    #[cfg(feature = "hir-cobol")]
    Cobol(CobolOutput),

    /// Novelty Fortran backend output (default-off `hir-fortran` feature).
    #[cfg(feature = "hir-fortran")]
    Fortran(FortranOutput),

    /// Novelty Odin backend output (default-off `hir-odin` feature).
    #[cfg(feature = "hir-odin")]
    Odin(OdinOutput),

    /// Novelty C backend output (default-off `hir-c` feature).
    #[cfg(feature = "hir-c")]
    C(COutput),

    /// Canonical Faber source output.
    Faber(FaberOutput),

    /// Experimental WebAssembly text output emitted from validated MIR.
    /// Binary conversion is an external-tool step (`wat2wasm` /
    /// `wasm-tools parse`).
    #[cfg(feature = "mir-wasm")]
    WasmText(WasmTextOutput),

    /// Experimental LLVM text output emitted from validated MIR.
    #[cfg(feature = "mir-llvm")]
    LlvmText(LlvmTextOutput),

    /// Native object file emitted from validated MIR by the Cranelift backend.
    #[cfg(feature = "mir-clif")]
    ClifObject(ClifObjectOutput),

    /// A program compiled into this process's memory by the Cranelift JIT
    /// engine (`clif-jit`); produced instead of [`Output::ClifObject`] when the
    /// configuration selects [`ClifEngine::Jit`].
    #[cfg(feature = "mir-clif")]
    ClifJit(ClifJitOutput),

    /// Experimental Metal Shading Language source emitted from validated MIR.
    #[cfg(feature = "mir-metal")]
    MetalText(MetalTextOutput),

    /// Experimental WGSL compute-shader source emitted from validated MIR.
    #[cfg(feature = "mir-wgsl")]
    WgslText(WgslTextOutput),

    /// Experimental Racket s-expression output emitted from validated MIR.
    #[cfg(feature = "mir-sexp")]
    Sexp(SexpOutput),

    /// Novelty classic line-numbered BASIC listing emitted from validated MIR.
    #[cfg(feature = "mir-basic")]
    Basic(BasicOutput),
}

/// Experimental Shanghai deployment and runtime bytecode for admitted entry shapes.
#[cfg(feature = "mir-evm")]
pub struct EvmOutput {
    /// Deployment bytecode that returns the runtime.
    pub init: Vec<u8>,
    /// Runtime bytecode for inspection and independent host verification.
    pub runtime: Vec<u8>,
}

/// Owned Rust source artifact; no Rust compiler has been invoked.
pub struct RustOutput {
    /// Complete generated Rust source.
    pub code: String,
}

/// TypeScript backend output.
pub struct TypeScriptOutput {
    /// Complete generated TypeScript source.
    pub code: String,
}

/// Go backend output.
pub struct GoOutput {
    /// Complete generated Go source.
    pub code: String,
}

/// Swift backend output.
pub struct SwiftOutput {
    /// Complete generated Swift source.
    pub code: String,
}

/// Python backend output.
pub struct PythonOutput {
    /// Complete generated Python source.
    pub code: String,
}

/// Novelty Fortran backend output.
#[cfg(feature = "hir-fortran")]
pub struct FortranOutput {
    /// Complete generated Fortran 2008 program.
    pub code: String,
}

/// Novelty Odin backend output.
#[cfg(feature = "hir-odin")]
pub struct OdinOutput {
    /// Complete generated Odin program.
    pub code: String,
}

/// Novelty C backend output.
#[cfg(feature = "hir-c")]
pub struct COutput {
    /// Generated C translation unit; runtime headers and required compiler extensions are external.
    pub code: String,
}

/// Haskell backend output.
pub struct HaskellOutput {
    /// Complete generated Haskell source.
    pub code: String,
}

/// Novelty Free Pascal backend output.
#[cfg(feature = "hir-pascal")]
pub struct PascalOutput {
    /// Complete generated Free Pascal program.
    pub code: String,
}

/// Novelty COBOL backend output.
#[cfg(feature = "hir-cobol")]
pub struct CobolOutput {
    /// Complete generated `GnuCOBOL` free-format source.
    pub code: String,
}

/// Canonical Faber source output.
#[derive(Debug)]
pub struct FaberOutput {
    /// Complete re-emitted Faber source.
    pub code: String,
}

/// Experimental WebAssembly text output.
#[cfg(feature = "mir-wasm")]
pub struct WasmTextOutput {
    /// Complete generated WAT source.
    pub code: String,
}

/// Experimental LLVM text output.
#[cfg(feature = "mir-llvm")]
pub struct LlvmTextOutput {
    /// Complete generated LLVM text source.
    pub code: String,
}

/// Native relocatable object output from validated MIR through Cranelift.
///
/// Contains neither an executable nor its runtime archive; the product linker supplies those.
#[cfg(feature = "mir-clif")]
pub struct ClifObjectOutput {
    /// Relocatable object file bytes for the host triple.
    pub bytes: Vec<u8>,
}

/// In-memory Cranelift code image, not serialized object bytes.
///
/// Compilation does not execute its entry. Keep the image and its runtime symbols alive for use.
#[cfg(feature = "mir-clif")]
pub struct ClifJitOutput {
    /// The compiled image; keep it alive while the program runs.
    pub program: radix_mir_clif::JitProgram,
}

/// How the Cranelift target (`clif`) turns the lowered program into code.
///
/// The lowering and the capability pre-pass are the same for both engines;
/// only the module the functions are defined in differs.
#[cfg(feature = "mir-clif")]
#[derive(Debug, Clone, Default)]
pub enum ClifEngine {
    /// Write a relocatable object for the system linker (`faber build`).
    #[default]
    Object,
    /// Compile in memory and hand the image back (`faber run --target clif-jit`).
    Jit(ClifRuntimeTable),
}

/// Shared runtime symbol table used to resolve a JIT image's C ABI imports.
///
/// Names and raw addresses are retained without signature, duplicate-name, null, or lifetime
/// validation; an empty/default table supplies no symbols. The embedding runtime must provide
/// correct ABI-compatible functions and keep their code/data alive while the image uses them.
/// Storing addresses as integers does not make arbitrary pointers safe to call.
#[cfg(feature = "mir-clif")]
#[derive(Debug, Clone, Default)]
pub struct ClifRuntimeTable(std::sync::Arc<[(&'static str, usize)]>);

#[cfg(feature = "mir-clif")]
impl ClifRuntimeTable {
    /// Retain `(C name, address)` entries in supplied order without checking their ABI or validity.
    ///
    /// Empty input is allowed. This copies addresses, not the pointed-to code or its lifetime;
    /// no symbol lookup or process loading occurs here.
    #[must_use]
    pub fn new(symbols: Vec<(&'static str, *const u8)>) -> Self {
        Self(
            symbols
                .into_iter()
                .map(|(name, address)| (name, address as usize))
                .collect(),
        )
    }

    /// Allocate an ordered copy of the stored entries as raw pointers for JIT import resolution.
    ///
    /// Empty tables return an empty vector. Pointer validity and symbol lifetime remain the
    /// embedding runtime's responsibility; this conversion performs no validation or execution.
    #[must_use]
    pub fn symbols(&self) -> Vec<(&'static str, *const u8)> {
        self.0
            .iter()
            .map(|(name, address)| (*name, *address as *const u8))
            .collect()
    }
}

/// Runtime symbol table installed by the process that links a CLIF runtime.
///
/// `radix-module` has no crate edge to any `runtime/*` crate, so the binary that
/// links the runtime registers its table here once at startup; build-time
/// `praefixum` evaluation reads it for the in-process JIT image. Code and data
/// behind the addresses must stay alive for as long as an image uses them. The
/// first installation wins; later calls are ignored.
#[cfg(feature = "mir-clif")]
static CLIF_RUNTIME: std::sync::OnceLock<ClifRuntimeTable> = std::sync::OnceLock::new();

/// Register the runtime symbol table for in-process CLIF JIT execution.
///
/// Intended for the product binary, which links the runtime; this crate never
/// links one itself. Nothing is validated, and the first call wins.
#[cfg(feature = "mir-clif")]
pub fn install_clif_runtime(table: ClifRuntimeTable) {
    CLIF_RUNTIME.get_or_init(|| table);
}

/// The installed runtime symbol table, when the process registered one.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn installed_clif_runtime() -> Option<&'static ClifRuntimeTable> {
    CLIF_RUNTIME.get()
}

/// Experimental Metal Shading Language source output.
#[cfg(feature = "mir-metal")]
pub struct MetalTextOutput {
    /// Complete generated Metal Shading Language source.
    pub code: String,
    /// Emitted ABI/layout reflection when attached; `None` means no sidecar was supplied.
    /// Normal driver Metal emission attaches one; presence is not a runtime-resource proof.
    pub reflection: Option<crate::mir::MirGpuReflection>,
}

/// Experimental WGSL compute-shader source output.
#[cfg(feature = "mir-wgsl")]
pub struct WgslTextOutput {
    /// Complete generated WGSL source.
    pub code: String,
    /// Emitted ABI/layout reflection when attached; `None` is valid for annotated-stage output.
    /// It does not mean that reflection should be inferred from source or that launch is ready.
    pub reflection: Option<crate::mir::MirGpuReflection>,
}

/// Experimental Racket s-expression output.
#[cfg(feature = "mir-sexp")]
pub struct SexpOutput {
    /// Complete generated Racket source.
    pub code: String,
}

/// Novelty BASIC listing output.
#[cfg(feature = "mir-basic")]
pub struct BasicOutput {
    /// Complete generated line-numbered BASIC listing.
    pub code: String,
}

/// Stable library entry point for compiling Faber source.
///
/// Owns one `Session`, sharing target/warning policy and import/locale memos across calls.
/// Keep source layout and cache-affecting inputs stable while reusing it; this is not an
/// incremental compiler with automatic file-change invalidation. The session is neither
/// `Send` nor `Sync`. File compilation prepares module import contracts, not a linked package;
/// callers needing package graphs/artifacts use `radix-program` or the `faber` product layer.
pub struct Compiler {
    session: Session,
}

impl Compiler {
    /// Create a fresh session with the supplied target, locale, and warning policy.
    ///
    /// Does not check backend availability, load source, or clear process-wide library caches.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self { session: Session::new(config) }
    }

    /// Read a UTF-8 root file, prepare its imports, and compile one module to an in-memory artifact.
    ///
    /// `path` supplies both diagnostic identity and the anchor for package/import discovery.
    /// Preparation can read imported sources, manifests, and locale data and fill session memos.
    /// It does not link a package, write generated artifacts, or execute the source program.
    ///
    /// # Errors
    ///
    /// Root read/UTF-8 failures return one I/O diagnostic and no output. Import preparation,
    /// analysis, target qualification, and emission failures use the same `CompileResult`
    /// diagnostic channel. Warnings may remain on success; consult `CompileResult::success`.
    #[must_use]
    pub fn compile(&self, path: &Path) -> CompileResult {
        let source = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                return CompileResult { output: None, diagnostics: vec![Diagnostic::io_error(path, &e)] };
            }
        };
        crate::program::compile_prepared_program_path(&self.session, path, &source)
    }

    /// Compile supplied UTF-8 text with an empty explicit import request.
    ///
    /// `name` is diagnostic identity only, even if it looks like a filesystem path. This entry
    /// does not discover a package/import graph; use the driver request API for supplied import
    /// contracts or `compile` for file-backed preparation. Raw source may include frontmatter;
    /// configured reader-pack loading can still read locale files. Source/name are not retained
    /// as borrows in the result. No artifact is written and no source entry is executed.
    ///
    /// # Errors
    ///
    /// Returns driver diagnostics and absent output for rejected source, missing import facts,
    /// unavailable targets, or unsupported emission. Warnings can accompany output.
    #[must_use]
    pub fn compile_str(&self, name: &str, source: &str) -> CompileResult {
        driver::compile(&self.session, name, source, ModuleCompileRequest::default())
    }
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;

#[cfg(test)]
#[path = "parse_probe_test.rs"]
mod parse_probe_test;

#[cfg(test)]
#[path = "reduction_words_pack_test.rs"]
mod reduction_words_pack_test;
