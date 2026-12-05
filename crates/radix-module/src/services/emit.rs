//! Pure output naming and extraction at the compiler/product boundary.
//!
//! `build_output_path` combines caller paths with target extension metadata;
//! `output_code` consumes a compiler `Output` and extracts its textual payload.
//! Neither checks target availability, creates directories, writes artifacts,
//! nor launches tools. Product commands own those effects and must distinguish
//! text extraction from binary/object handling; an empty string is not proof
//! that the output has no artifact. The target used for naming is independent
//! of the `Output` passed for extraction; callers must keep them in agreement.

use std::path::{Path, PathBuf};

/// Derive an output path without checking or creating anything on disk.
///
/// Package output uses the stem `main`; file output uses `input_path`'s UTF-8
/// file stem, falling back to `out` for missing, empty, or non-UTF-8 stems. The
/// extension comes from `target_extension`, including any compound suffix.
/// This is a naming formula, not a target-support or path-existence check.
/// `is_package` ignores the input stem entirely. The result remains relative
/// when `out_dir` is relative; parent components and symlinks are not resolved.
#[must_use]
pub fn build_output_path(
    out_dir: &Path,
    input_path: &Path,
    target: crate::codegen::Target,
    is_package: bool,
) -> PathBuf {
    let base_name = if is_package {
        "main".to_owned()
    } else {
        input_path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|stem| !stem.is_empty())
            .unwrap_or("out")
            .to_owned()
    };
    out_dir.join(format!("{}.{}", base_name, super::targets::target_extension(target)))
}

/// Consume target-specific compiler output and return its text representation.
///
/// Text variants return their code unchanged. When enabled, EVM output returns
/// hex-encoded initialization bytes; Cranelift object/JIT variants return an
/// empty string rather than object bytes or executable state. Callers needing
/// those payloads must handle the original `Output` variant instead. This
/// function performs no output I/O and cannot report target failures.
/// No newline or framing is added, and non-code metadata is discarded. In
/// particular, callers needing reflection must extract it before consuming
/// the output here; empty code and non-text output have the same string result.
#[must_use]
pub fn output_code(output: crate::Output) -> String {
    match output {
        #[cfg(feature = "mir-evm")]
        crate::Output::Evm(out) => handroll::hex(&out.init),
        crate::Output::Rust(out) => out.code,
        crate::Output::TypeScript(out) => out.code,
        crate::Output::Go(out) => out.code,
        crate::Output::Swift(out) => out.code,
        crate::Output::Python(out) => out.code,
        crate::Output::Haskell(out) => out.code,
        #[cfg(feature = "hir-pascal")]
        crate::Output::Pascal(out) => out.code,
        #[cfg(feature = "hir-cobol")]
        crate::Output::Cobol(out) => out.code,
        #[cfg(feature = "hir-fortran")]
        crate::Output::Fortran(out) => out.code,
        #[cfg(feature = "hir-odin")]
        crate::Output::Odin(out) => out.code,
        #[cfg(feature = "hir-c")]
        crate::Output::C(out) => out.code,
        crate::Output::Faber(out) => out.code,
        #[cfg(feature = "mir-wasm")]
        crate::Output::WasmText(out) => out.code,
        #[cfg(feature = "mir-clif")]
        crate::Output::ClifObject(_) | crate::Output::ClifJit(_) => String::new(),
        #[cfg(feature = "mir-metal")]
        crate::Output::MetalText(out) => out.code,
        #[cfg(feature = "air-stablehlo")]
        crate::Output::AirStableHlo(output) => output.code,
        #[cfg(feature = "mir-wgsl")]
        crate::Output::WgslText(out) => out.code,
        #[cfg(feature = "mir-sexp")]
        crate::Output::Sexp(out) => out.code,
        #[cfg(feature = "mir-basic")]
        crate::Output::Basic(out) => out.code,
    }
}
