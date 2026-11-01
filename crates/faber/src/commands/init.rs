//! Minimal package scaffolding for `faber init`.
//!
//! Takes a destination path and writes `faber.toml` plus `src/main.fab`; package discovery and
//! compilation belong to `faber_cli::package`. Existing scaffold paths are checked before either
//! write, but creation is not atomic or rolled back on failure. The command prints the manifest
//! path on success and reports creation failures on stderr before exiting with `CANT_CREATE`.

use crate::cli::InitArgs;

/// Create a binary package, deriving its name from the destination's UTF-8 final component.
///
/// Missing, empty, or `.` components use `faber-package`. The name goes verbatim to `scaffold`;
/// it is not escaped or validated. Prints the manifest path only after both writes succeed, or
/// reports the error and exits with `CANT_CREATE`.
pub(super) fn cmd_init(args: InitArgs) {
    let root = args.path;
    let package_name = root
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty() && *name != ".")
        .unwrap_or("faber-package");

    if let Err(message) = scaffold(&root, package_name) {
        eprintln!("error: {message}");
        faber_cli::exit_status::exit_cant_create();
    }
    println!("{}", root.join("faber.toml").display());
}

/// Write a manifest and an English-reader hello-world entry without exiting the process.
///
/// `root` may be relative or absent on disk; missing parents are created. `package_name` must be
/// suitable for direct insertion into a TOML basic string: this function does not quote or validate
/// it. Success means both files were written, not that the resulting package has been checked.
/// Unrelated existing files are left alone.
///
/// # Errors
///
/// Returns a path-bearing message if either scaffold path already exists, directory creation fails,
/// or a write fails. Writes are not transactional: an error may leave directories or the
/// manifest behind. The existence check does not protect against concurrent creators.
pub(crate) fn scaffold(root: &std::path::Path, package_name: &str) -> Result<(), String> {
    let src = root.join("src");
    let manifest = root.join("faber.toml");
    let entry = src.join("main.fab");

    // Check both destinations before creating anything so an ordinary collision cannot leave a
    // new manifest beside somebody else's entry. This is a preflight check, not exclusive creation.
    if manifest.exists() || entry.exists() {
        return Err(format!(
            "package files already exist in {}; refusing to overwrite",
            root.display()
        ));
    }

    if let Err(err) = std::fs::create_dir_all(&src) {
        return Err(format!("failed to create '{}': {}", src.display(), err));
    }

    let manifest_source = format!(
        "[package]\nname = \"{package_name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n"
    );
    if let Err(err) = std::fs::write(&manifest, manifest_source) {
        return Err(format!("failed to write '{}': {}", manifest.display(), err));
    }

    // Untagged sources parse on the `en` reader surface by default, so the
    // scaffold must be en-surface or the fresh package fails its own check.
    if let Err(err) = std::fs::write(&entry, "main {\n    print \"Hello, world!\"\n}\n") {
        return Err(format!("failed to write '{}': {}", entry.display(), err));
    }

    Ok(())
}
