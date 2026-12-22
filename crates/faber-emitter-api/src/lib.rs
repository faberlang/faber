//! Zero-dependency in-process emitter plugin trait and process-wide registry.
//!
//! WHY: Keeps the dependency DAG completely inverted between the `faber` library
//! (`faber_cli` / `faber-device-runtime`) and individual emitter libraries
//! (`emitters-rs/*` and future compiled pure-Faber emitters). Neither side depends on
//! the other; a thin composition binary links any arbitrary subset of emitter crates,
//! registers them here before entering `faber_cli::run_cli()`, and every emit/build/GPU
//! call dispatches directly in-process with zero subprocess spawn.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::process::ExitCode;
use std::sync::{OnceLock, PoisonError, RwLock};

/// Result of one in-process emitter plugin invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginOutput {
    /// Process-equivalent exit status (`0` on success).
    pub status: i32,
    /// Captured standard output bytes.
    pub stdout: Vec<u8>,
    /// Captured standard error bytes (including structured JSON refusal records).
    pub stderr: Vec<u8>,
}

impl PluginOutput {
    /// Construct a successful output with the given `stdout` bytes.
    pub fn ok(stdout: Vec<u8>) -> Self {
        Self {
            status: 0,
            stdout,
            stderr: Vec::new(),
        }
    }

    /// Construct a failure output with the given exit `status` and `stderr` bytes.
    pub fn err(status: i32, stderr: Vec<u8>) -> Self {
        Self {
            status,
            stdout: Vec::new(),
            stderr,
        }
    }

    /// Whether the invocation succeeded (`status == 0`).
    pub fn success(&self) -> bool {
        self.status == 0
    }
}

/// One emitter library that can be linked into any Faber binary composition and
/// invoked directly in-process using the canonical plugin CLI protocol.
pub trait InProcessEmitter: Send + Sync + 'static {
    /// Canonical external target name (e.g. `"rust"`, `"ts"`, `"metal"`, `"cuda"`).
    fn target(&self) -> &'static str;

    /// Invoke the emitter with CLI-equivalent arguments (e.g. `["capabilities"]`,
    /// `["emit", "-"]`, `["build", "-o", "..."]`) and a readable stdin stream.
    ///
    /// Implementations must read from `stdin` lazily (only when the command actually
    /// consumes `-` / stdin), so standalone CLI invocations like `capabilities` or
    /// file-path `emit` never block on an interactive TTY.
    fn invoke(&self, args: &[String], stdin: &mut dyn Read) -> PluginOutput;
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
pub fn get(target: &str) -> Option<&'static dyn InProcessEmitter> {
    let map = registry().read().unwrap_or_else(PoisonError::into_inner);
    map.get(target).copied()
}

/// Return all registered in-process target names in sorted order.
pub fn registered_targets() -> Vec<&'static str> {
    let map = registry().read().unwrap_or_else(PoisonError::into_inner);
    map.keys().copied().collect()
}

/// Invoke an in-process emitter with an in-memory `stdin` byte slice.
pub fn invoke_bytes(emitter: &dyn InProcessEmitter, args: &[String], stdin: &[u8]) -> PluginOutput {
    let mut cursor = io::Cursor::new(stdin);
    emitter.invoke(args, &mut cursor)
}

/// Standard `main()` body for a standalone `faber-emit-<target>` executable backed
/// by an [`InProcessEmitter`] implementation.
pub fn run_standalone(emitter: &dyn InProcessEmitter) -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stdin = io::stdin();
    let mut locked = stdin.lock();
    let output = emitter.invoke(&args, &mut locked);
    if !output.stdout.is_empty() && io::stdout().write_all(&output.stdout).is_err() {
        return ExitCode::from(74);
    }
    if !output.stderr.is_empty() {
        drop(io::stderr().write_all(&output.stderr));
    }
    let code = u8::try_from(output.status).unwrap_or(1);
    ExitCode::from(code)
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
