//! Host and export checks shared by the Norma archive builder and its tests.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

const EMPTY_TABLE: &str = "pub(crate) static PREBUILT_CLIF_STD: Option<(&str, &[u8])> = None;\n\
     pub(crate) fn symbols() -> Vec<(&'static str, *const u8)> { Vec::new() }\n\
     pub(crate) fn signatures() -> &'static [(&'static str, &'static str)] { &[] }\n";

/// Keep all archive work, including Cargo link directives, inside the host-only callback.
pub fn table_for_target(
    enabled: bool,
    host: &str,
    target: &str,
    build: impl FnOnce() -> Option<String>,
) -> String {
    let supported = matches!(
        target,
        "aarch64-apple-darwin"
            | "x86_64-apple-darwin"
            | "aarch64-unknown-linux-gnu"
            | "x86_64-unknown-linux-gnu"
            | "aarch64-pc-windows-msvc"
            | "x86_64-pc-windows-msvc"
    );
    if enabled && host == target && supported {
        if let Some(table) = build() {
            return table;
        }
        println!("cargo:warning=No Norma CLIF objects emitted; using local MIR compilation");
    }
    EMPTY_TABLE.to_owned()
}

/// Sanitize a Windows MSVC `.lib` before embedding it into the binary so `lib.exe`
/// absolute object paths in the COFF `//` longnames table do not trip `scan-release-leakage`.
pub fn prepare_embedded_archive(
    target: &str,
    archive: &Path,
    out_dir: &Path,
    sanitize: impl FnOnce(&mut [u8]) -> usize,
) -> std::io::Result<PathBuf> {
    if !target.contains("-windows-msvc") {
        return Ok(archive.to_path_buf());
    }
    let sanitized = out_dir.join("faber_std_clif.sanitized.lib");
    let mut bytes = fs::read(archive)?;
    sanitize(&mut bytes);
    fs::write(&sanitized, &bytes)?;
    Ok(sanitized)
}

/// Check an entire module before emission. A rejected module must reserve no names.
pub fn validate_exports<T>(
    bindings: &[(T, String)],
    registered: &HashSet<String>,
) -> Result<(), String> {
    if bindings.is_empty() {
        return Err("no exportable functions".to_owned());
    }
    let mut names = HashSet::new();
    for (_, name) in bindings {
        if !names.insert(name) || registered.contains(name) {
            return Err(format!("duplicate symbol {name}"));
        }
    }
    Ok(())
}
