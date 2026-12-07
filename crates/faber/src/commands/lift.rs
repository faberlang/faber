//! Discover and invoke foreign-source lifters without exposing partial output on failure.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(clap::Args, Debug)]
pub struct LiftArgs {
    /// Foreign language identifier.
    #[arg(long)]
    from: String,
    /// Input source path, or - for standard input.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Output path (standard output when omitted).
    #[arg(short, long)]
    output: Option<PathBuf>,
}

fn discover_in(name: &str, dirs: &[PathBuf]) -> Result<PathBuf, String> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
    {
        return Err(format!("invalid lifter language `{name}`"));
    }
    let file = format!("faber-lift-{name}{}", std::env::consts::EXE_SUFFIX);
    for dir in dirs {
        let path = dir.join(&file);
        if is_executable(&path) {
            return Ok(path);
        }
    }
    Err(format!(
        "no executable `{file}` in ~/.faber/lifters or PATH"
    ))
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.is_file()
            && path
                .metadata()
                .is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

fn discover(name: &str) -> Result<PathBuf, String> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".faber/lifters"));
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    discover_in(name, &dirs)
}

/// Invoke a lifter with an input stream, refusing failures and non-Faber output.
///
/// # Errors
/// Returns an error if the plugin cannot run, fails, or emits an invalid source envelope.
pub fn lift_source(plugin: &Path, input: Stdio) -> Result<Vec<u8>, String> {
    let output = Command::new(plugin)
        .stdin(input)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("cannot invoke `{}`: {e}", plugin.display()))?;
    if !output.status.success() {
        return Err(format!(
            "lifter `{}` failed ({})",
            plugin.display(),
            output.status
        ));
    }
    let source = std::str::from_utf8(&output.stdout)
        .map_err(|_| "lifter output is not UTF-8".to_string())?;
    if !source.lines().any(|line| line.trim() == "+++ faber")
        || source
            .lines()
            .any(|line| line.trim().starts_with("+++ sexp"))
    {
        return Err(
            "lifter output must contain a +++ faber section and no +++ sexp section".into(),
        );
    }
    Ok(output.stdout)
}

pub fn run(args: LiftArgs) {
    if let Err(error) = run_inner(args) {
        eprintln!("faber lift: {error}");
        std::process::exit(1);
    }
}

fn run_inner(args: LiftArgs) -> Result<(), String> {
    let plugin = discover(&args.from)?;
    run_with_plugin(args, &plugin)
}

fn run_with_plugin(args: LiftArgs, plugin: &Path) -> Result<(), String> {
    let input = if args.input == Path::new("-") {
        Stdio::inherit()
    } else {
        Stdio::from(
            std::fs::File::open(&args.input)
                .map_err(|e| format!("cannot open `{}`: {e}", args.input.display()))?,
        )
    };
    let output = lift_source(plugin, input)?;
    publish(&output, args.output.as_deref())
}

fn publish(output: &[u8], path: Option<&Path>) -> Result<(), String> {
    if let Some(path) = path.filter(|path| *path != Path::new("-")) {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut temp = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        temp.write_all(output).map_err(|e| e.to_string())?;
        temp.persist(&path)
            .map_err(|e| format!("cannot write `{}`: {}", path.display(), e.error))?;
    } else {
        io::stdout()
            .lock()
            .write_all(output)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "lift_test.rs"]
mod tests;
