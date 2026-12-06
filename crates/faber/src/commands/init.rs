//! Minimal package scaffolding for `faber init`.
//!
//! Takes a destination path and writes `faber.toml`, `src/main.fab`, and `src/main.proba`. Discovery and build
//! orchestration belong to `faber_cli::package`, and no compiler phase runs here. Existing scaffold
//! paths are checked before any write, but creation is not atomic or rolled back on failure.
//! Success prints the manifest path, not evidence that the package parses or builds. Failures print
//! to stderr and exit with `CANT_CREATE`; no toolchain or subprocess is launched.

use crate::cli::InitArgs;

/// Create a binary package, deriving its name from the destination's UTF-8 final component.
///
/// Missing, non-UTF-8, empty, or `.` final components use `faber-package`. This is a lexical name,
/// not the basename of a canonicalized absolute path: the default `.` does not become the current
/// directory's name. The name goes verbatim to `scaffold`; it is not escaped or validated. Prints
/// the manifest path only after all writes succeed, or reports the error and exits with
/// `CANT_CREATE`.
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

/// Write a manifest, English-reader hello-world entry, and starter test without exiting.
///
/// `root` may be relative or absent on disk; missing parents are created. `package_name` must be
/// suitable for direct insertion into a TOML basic string: this function does not quote or validate
/// it. Success means all three files were written, not that the resulting package has been checked.
/// Unrelated existing files are left alone. Neither the manifest's package name nor the generated
/// entry is validated through package services; callers needing that guarantee must check the
/// created package separately.
///
/// # Errors
///
/// Returns a path-bearing message if any scaffold path already exists, directory creation fails,
/// or a write fails. Writes are not transactional: an error may leave directories or the
/// manifest behind. The existence check does not protect against concurrent creators.
pub(crate) fn scaffold(root: &std::path::Path, package_name: &str) -> Result<(), String> {
    let src = root.join("src");
    let manifest = root.join("faber.toml");
    let entry = src.join("main.fab");
    let test = src.join("main.proba");

    // Check all destinations before creating anything so an ordinary collision cannot leave a
    // new manifest beside somebody else's entry. This is a preflight check, not exclusive creation.
    if manifest.exists() || entry.exists() || test.exists() {
        return Err(format!(
            "package files already exist in {}; refusing to overwrite",
            root.display()
        ));
    }

    if let Err(err) = std::fs::create_dir_all(&src) {
        return Err(format!("failed to create '{}': {}", src.display(), err));
    }

    // The package name is inserted as TOML text, not through a serializer; callers must supply a
    // value safe inside the quoted basic string used by this fixed template.
    let edition = radix::diagnostics::Edition::DEFAULT.name();
    let manifest_source = format!(
        "[package]\nname = \"{package_name}\"\nversion = \"0.1.0\"\nedition = \"{edition}\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n"
    );
    if let Err(err) = std::fs::write(&manifest, manifest_source) {
        return Err(format!("failed to write '{}': {}", manifest.display(), err));
    }

    // Untagged sources parse on the `en` reader surface by default, so the
    // scaffold must be en-surface or the fresh package fails its own check.
    // Output goes through `norma:console`: the bare `print` statement is deprecated (W0064).
    if let Err(err) = std::fs::write(
        &entry,
        "import from \"norma:console\"\n\nmain {\n    console.print(\"Hello, world!\")\n}\n",
    ) {
        return Err(format!("failed to write '{}': {}", entry.display(), err));
    }

    if let Err(err) = std::fs::write(&test, "test \"starter\" {\n    assert 1 ≡ 1\n}\n") {
        return Err(format!("failed to write '{}': {}", test.display(), err));
    }

    Ok(())
}
