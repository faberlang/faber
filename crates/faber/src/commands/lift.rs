//! Discover and invoke foreign-source lifters without exposing partial output on failure.

use std::io::{self, Read, Write};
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

/// Discover an executable lifter in the supplied directories, in priority order.
///
/// # Errors
/// Rejects invalid language names and returns an error when no executable is found.
pub fn discover_in(name: &str, dirs: &[PathBuf]) -> Result<PathBuf, String> {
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
    if let Some(home) = crate::library::user_home_dir() {
        dirs.push(home.join(".faber").join("lifters"));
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
    // A lifter is external code: cap its output before buffering or publishing it.
    const MAX_LIFT_BYTES: u64 = 16 * 1024 * 1024;
    let mut child = Command::new(plugin)
        .stdin(input)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("cannot invoke `{}`: {e}", plugin.display()))?;
    let mut output = Vec::new();
    let result = match child.stdout.take() {
        Some(stdout) => stdout.take(MAX_LIFT_BYTES + 1).read_to_end(&mut output),
        None => Err(io::Error::other("missing piped lifter output")),
    };
    if result.is_err() || output.len() as u64 > MAX_LIFT_BYTES {
        drop(child.kill());
        drop(child.wait());
        return Err(match result {
            Err(e) => format!("cannot read lifter output: {e}"),
            Ok(_) => "lifter output exceeds 16 MiB".into(),
        });
    }
    let status = child
        .wait()
        .map_err(|e| format!("cannot wait for lifter: {e}"))?;
    if !status.success() {
        return Err(format!("lifter `{}` failed ({status})", plugin.display(),));
    }
    let source =
        std::str::from_utf8(&output).map_err(|_| "lifter output is not UTF-8".to_string())?;
    // Use the same section parser as the compiler: a marker-looking line alone
    // does not establish a valid source document, and IR must never bypass checking.
    let sections = radix::module::driver::split_frontmatter(source)
        .map_err(|_| "lifter output has invalid section structure".to_string())?;
    if !sections.has_program
        || !sections.ir_sections().is_empty()
        || !source.lines().any(|line| line == "+++ faber")
    {
        return Err(
            "lifter output must contain a +++ faber section and no +++ sexp section".into(),
        );
    }
    Ok(output)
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
    lift_to(plugin, input, args.output.as_deref())
}

/// Lift a source stream and publish the result only after successful validation.
///
/// # Errors
/// Returns an error if the lifter fails, its output is invalid, or publication fails.
pub fn lift_to(plugin: &Path, input: Stdio, destination: Option<&Path>) -> Result<(), String> {
    let output = lift_source(plugin, input)?;
    publish(&output, destination)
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
