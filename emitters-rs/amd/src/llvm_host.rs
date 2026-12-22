//! External LLVM tool discovery for the build-time GPU code compilers.
//!
//! Discovery locates `llvm-as` and `clang`, executes both with `--version`, and admits a pair
//! only when the parsed major versions match. `discover_on_path` uses `PATH` plus a sibling
//! `clang`; `discover` additionally honors `LLVM_HOME` and `llvm-config --bindir`. A selected
//! locator's failure is final rather than permission to try a lower-priority installation.
//! Paths are checked as files, not canonicalized or prechecked for executable permissions.
//!
//! The carrier retains tool paths and their observed major; later operations do not recheck
//! versions. Callers own IR emission and the compile commands (NVVM to PTX, AMDGPU to a code
//! object); a matching major does not prove the toolchain supports a given target.
//!
//! Every command captures stdout/stderr concurrently and polls the child with a two-minute
//! deadline. Timeout handling kills/reaps the direct child best-effort, not its descendants;
//! collector waits are separately bounded and capture memory is not capped. Failures return
//! English strings rather than compiler diagnostics. Discovery can probe files and launch
//! processes. No command here runs a compiled Faber program.

use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

/// Paths to an assembler/compiler pair and their observed shared LLVM major.
///
/// Discovery checks file existence and `--version` output once, not runtime ABI compatibility.
/// Fields are public, so manual construction or later mutation bypasses those checks; callers
/// are responsible for keeping paths/version coherent. Operations execute the current files at
/// these paths without rediscovery, shell expansion, or a cached subprocess result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlvmHostToolchain {
    /// LLVM assembler executable used by `verify`; may retain a relative path spelling.
    pub llvm_as: PathBuf,
    /// Clang executable used by `link`; discovery prefers the assembler's sibling.
    pub clang: PathBuf,
    /// Parsed major shared by both tools at discovery time; minor/patch versions are unchecked.
    pub llvm_major: u32,
}

impl LlvmHostToolchain {
    /// Discover from the current `PATH`, preferring clang beside the first assembler file.
    ///
    /// Does not consult `LLVM_HOME` or `llvm-config`. A found sibling is checked, not assumed
    /// coherent; a failed/mismatched sibling does not trigger a second search for clang. Executes
    /// both version commands with inherited environment and the module's command deadlines.
    ///
    /// # Errors
    ///
    /// Returns a string naming missing tools, command launch/wait/collection/timeouts, failed
    /// version queries, non-UTF-8/unparseable versions, or unequal major versions.
    pub fn discover_on_path() -> Result<Self, String> {
        Self::discover_on_path_value(env::var_os("PATH").as_deref())
    }

    /// Apply `discover_on_path` lookup to an explicit search-path value.
    ///
    /// `None` supplies no search directories and fails to find `llvm-as`; it does not read the
    /// process `PATH`. The override only controls file lookup: launched tools still inherit
    /// the process environment and working directory. Empty components follow `env::split_paths`.
    ///
    /// # Errors
    ///
    /// Has the missing-tool, subprocess, version-decoding, and coherence failures of
    /// `discover_on_path`. Directory probes check regular files, not executable permissions.
    pub fn discover_on_path_value(path: Option<&std::ffi::OsStr>) -> Result<Self, String> {
        let llvm_as =
            find_on(path, "llvm-as").ok_or_else(|| "`llvm-as` was not found on PATH".to_owned())?;
        let sibling_clang = llvm_as
            .parent()
            .map(|parent| parent.join(executable("clang")));
        let clang = sibling_clang
            .filter(|candidate| candidate.is_file())
            .or_else(|| find_on(path, "clang"))
            .ok_or_else(|| "`clang` was not found beside llvm-as or on PATH".to_owned())?;
        Self::from_tools(&llvm_as, &clang, "PATH")
    }

    /// Discover through `LLVM_HOME`, then `llvm-config --bindir`, then `PATH`.
    ///
    /// A present `LLVM_HOME` selects its `bin` directory exclusively, even when empty or broken.
    /// Otherwise the first `llvm-config` file selects its trimmed UTF-8 bindir; only absence of
    /// both locators reaches direct `PATH` discovery. The directory locators require both tools
    /// there; direct lookup prefers a sibling clang. Runs locator/version subprocesses but does
    /// not invoke a compiler on program input.
    ///
    /// # Errors
    ///
    /// Returns strings for missing tools, locator/version command failures or timeouts, invalid
    /// UTF-8 output, unparseable version majors, or mismatched majors. A selected locator's error
    /// is propagated without falling back to another installation.
    pub fn discover() -> Result<Self, String> {
        if let Some(home) = env::var_os("LLVM_HOME") {
            let bin = Path::new(&home).join("bin");
            return Self::from_bin_dir(&bin, "LLVM_HOME");
        }
        if let Some(config) = find_on_path("llvm-config") {
            let output = run(&config, &[OsString::from("--bindir")])?;
            if !output.status.success() {
                return Err(format!("{} --bindir failed", config.display()));
            }
            let bindir = String::from_utf8(output.stdout)
                .map_err(|_| "llvm-config --bindir returned non-UTF-8 output".to_owned())?;
            let bin = PathBuf::from(bindir.trim());
            return Self::from_bin_dir(&bin, "llvm-config");
        }
        let llvm_as =
            find_on_path("llvm-as").ok_or_else(|| "llvm-as not found on PATH".to_owned())?;
        let sibling_clang = llvm_as
            .parent()
            .map(|parent| parent.join(executable("clang")));
        let clang = sibling_clang
            .filter(|path| path.is_file())
            .or_else(|| find_on_path("clang"))
            .ok_or_else(|| "clang not found beside llvm-as or on PATH".to_owned())?;
        Self::from_tools(&llvm_as, &clang, "PATH")
    }

    /// Directory locators keep both tools in that directory instead of mixing installations.
    fn from_bin_dir(bin: &Path, source: &str) -> Result<Self, String> {
        Self::from_tools(
            &bin.join(executable("llvm-as")),
            &bin.join(executable("clang")),
            source,
        )
    }

    /// Establish major coherence by querying the actual files, retaining `source` for errors.
    /// File existence is not executable admission; launch failures still use the string channel.
    fn from_tools(llvm_as: &Path, clang: &Path, source: &str) -> Result<Self, String> {
        if !llvm_as.is_file() || !clang.is_file() {
            return Err(format!(
                "{source} does not provide both llvm-as ({}) and clang ({})",
                llvm_as.display(),
                clang.display()
            ));
        }
        let llvm_version = version_output(llvm_as)?;
        let clang_version = version_output(clang)?;
        let llvm_major = parse_llvm_major(&llvm_version)
            .ok_or_else(|| format!("cannot parse LLVM major from {}", llvm_as.display()))?;
        let clang_major = parse_llvm_major(&clang_version)
            .ok_or_else(|| format!("cannot parse LLVM major from {}", clang.display()))?;
        if llvm_major != clang_major {
            return Err(format!(
                "incoherent LLVM toolchain from {source}: llvm-as {llvm_major}, clang {clang_major}"
            ));
        }
        Ok(Self {
            llvm_as: llvm_as.to_path_buf(),
            clang: clang.to_path_buf(),
            llvm_major,
        })
    }
}

/// Add the Windows executable suffix only; no PATHEXT lookup or shell resolution is attempted.
fn executable(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    }
}

/// Search the current environment's PATH without launching or checking a candidate's permissions.
fn find_on_path(name: &str) -> Option<PathBuf> {
    find_on(env::var_os("PATH").as_deref(), name)
}

/// First file in path order wins; absent paths or metadata errors are misses.
/// An unusable first file is not skipped here, so discovery reports its launch/version failure.
fn find_on(path: Option<&std::ffi::OsStr>, name: &str) -> Option<PathBuf> {
    env::split_paths(path?)
        .map(|directory| directory.join(executable(name)))
        .find(|candidate| candidate.is_file())
}

/// Require successful `--version` and UTF-8 stdout; stderr is not a version fallback.
fn version_output(tool: &Path) -> Result<String, String> {
    let output = run(tool, &[OsString::from("--version")])?;
    if !output.status.success() {
        return Err(format!("{} --version failed", tool.display()));
    }
    String::from_utf8(output.stdout)
        .map_err(|_| format!("{} --version returned non-UTF-8 output", tool.display()))
}

/// Parse the token after the first case-insensitive `version` marker, ignoring minor/patch text.
/// Missing markers or an unparseable first following component return `None`; later markers
/// are not retried, so this is a conventional version-output parser, not a vendor schema check.
fn parse_llvm_major(version: &str) -> Option<u32> {
    let mut follows_version = false;
    for token in version.split_whitespace() {
        if !follows_version {
            follows_version = token.eq_ignore_ascii_case("version");
            continue;
        }
        let token = token.trim_matches(|ch: char| !ch.is_ascii_digit() && ch != '.');
        let component = token.split('.').next()?;
        return component.parse::<u32>().ok();
    }
    None
}

/// Run one inherited-environment command with the production two-minute child deadline.
fn run(tool: &Path, args: &[OsString]) -> Result<Output, String> {
    run_with_timeout(tool, args, Duration::from_mins(2))
}

/// Capture both pipes concurrently while polling the direct child against a caller deadline.
/// Separate three-/ten-second collection waits bound receiver blocking after termination;
/// reader threads are detached, and descendants retaining pipes can outlive this call. Captured
/// bytes are unbounded. A normal return carries exit status even when it is unsuccessful.
/// The explicit timeout lets pipe-pressure tests fail fast without changing production policy.
fn run_with_timeout(tool: &Path, args: &[OsString], timeout: Duration) -> Result<Output, String> {
    let mut child = Command::new(tool)
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|error| format!("cannot execute {}: {error}", tool.display()))?;
    // Move each pipe read end into its own collector thread so a chatty child can
    // never fill either pipe and stall the wait on pipe backpressure. Draining
    // stdout and stderr concurrently is essential: reading stdout to EOF first
    // deadlocks if the child fills stderr before it closes stdout. This
    // deliberately avoids the `wait-timeout` crate: its Unix SIGCHLD self-pipe
    // design can lose an exit notification between spawn and registration under
    // concurrent subprocess load. Polling the child avoids relying on that signal
    // handoff while the independent collectors keep both pipes draining.
    let tool_name = tool.display().to_string();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (sender, receiver) = std::sync::mpsc::channel::<Result<(usize, Vec<u8>), String>>();
    let stdout_sender = sender.clone();
    let stdout_tool_name = tool_name.clone();
    std::thread::spawn(move || {
        use std::io::Read;
        let collected = (|| -> Result<(usize, Vec<u8>), String> {
            let mut out = Vec::new();
            if let Some(mut stdout) = stdout {
                stdout.read_to_end(&mut out).map_err(|error| {
                    format!("cannot collect {stdout_tool_name} stdout: {error}")
                })?;
            }
            Ok((0, out))
        })();
        drop(stdout_sender.send(collected));
    });
    std::thread::spawn(move || {
        use std::io::Read;
        let collected = (|| -> Result<(usize, Vec<u8>), String> {
            let mut err = Vec::new();
            if let Some(mut stderr) = stderr {
                stderr
                    .read_to_end(&mut err)
                    .map_err(|error| format!("cannot collect {tool_name} stderr: {error}"))?;
            }
            Ok((1, err))
        })();
        drop(sender.send(collected));
    });

    let deadline = Instant::now()
        .checked_add(timeout)
        .unwrap_or_else(Instant::now);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => {
                drop(child.kill());
                drop(child.wait());
                return Err(format!("cannot wait for {}: {error}", tool.display()));
            }
        }
        if Instant::now() >= deadline {
            drop(child.kill());
            drop(child.wait());
            // Allow a bounded collector notification after killing the direct child.
            // Descendants can still hold pipes open; this is not a thread/process-tree join.
            drop(receiver.recv_timeout(Duration::from_secs(3)));
            return Err(format!(
                "{} timed out after {}s",
                tool.display(),
                timeout.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let mut out = None;
    let mut err = None;
    let collect_deadline = Instant::now() + Duration::from_secs(10);
    for _ in 0..2 {
        let remaining = collect_deadline.saturating_duration_since(Instant::now());
        let (which, bytes) = receiver
            .recv_timeout(remaining)
            .map_err(|error| format!("cannot collect {} output: {error}", tool.display()))??;
        if which == 0 {
            out = Some(bytes);
        } else {
            err = Some(bytes);
        }
    }
    Ok(Output {
        status,
        stdout: out.unwrap_or_default(),
        stderr: err.unwrap_or_default(),
    })
}

#[cfg(test)]
#[path = "llvm_host_test.rs"]
mod tests;
