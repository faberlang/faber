//! Blocking command execution and process-context routes for `processus:*`.
//!
//! Host adapters supply positional [`Arg`] values and receive owned [`Reply`] values or
//! [`LeafError`]. Direct argv routes use `Command` without a shell; the two `exsequi` aliases
//! intentionally use `sh -c`, requiring `sh` on PATH. Commands inherit the host environment and
//! working directory unless a trailing options list overrides them: `captura` accepts
//! `[stdin, cwd, env, timeout_ms, raw]` and `genera` accepts `[cwd, env, new_process_group]`. This
//! is a host-effect boundary, not a compiler phase or a sandbox: route recognition does not check
//! executable availability or authorize the command.
//! Spawned children are owned here until `exspecta` removes and waits for them; dropping a language
//! handle or resetting execution state does not reap them. The caller of `genera` therefore takes
//! on a wait obligation even after `neca` succeeds. Detached children instead have a best-effort
//! background reaper and cannot be waited for through this table.
//!
//! Argv overrides have thread-local precedence over a process-wide worker fallback. Environment,
//! working directory, and child state are process-wide; changing the directory affects other
//! executions in the same process. `reset_argv` clears overrides, not children or directory state.
//! Callers must coordinate those effects and reap tracked children explicitly.
//!
//! Argument and OS failures are returned, not rendered as compiler diagnostics. Captured output
//! and paths use lossy UTF-8 conversion unless a capture asks for raw bytes. A `captura` deadline
//! kills the child when it elapses; no output-size bound is imposed on any route. Process exit
//! belongs to the runtime host, not this module. See [`crate::serve`] for
//! registration, `radix-mir-values/src/routes.rs` for runner-value conversion, and the Rust
//! emitter plugin's runtime for generated-runtime reply delivery. Async route spellings do not
//! schedule work here.

#[cfg(test)]
#[path = "process_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
use crate::value::{Arg, Reply};
use std::collections::HashMap;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Poll interval while waiting on a child that has a deadline.
const TIMEOUT_POLL: Duration = Duration::from_millis(2);

/// Grace window added past a capture deadline for pipe readers to finish draining before the
/// capture snapshots the sinks and returns: long enough for output the child wrote before exit or
/// kill to land, short enough that a descendant holding the write ends cannot stretch the call far
/// past the deadline.
const DEADLINE_DRAIN: Duration = Duration::from_millis(250);

/// Process-wide argv, for worker threads that did not install one themselves.
static PROGRAM_ARGV: Mutex<Option<Vec<String>>> = Mutex::new(None);

/// Three-state script path override so `Installed(None)` overrides a stale process fallback.
#[derive(Clone, Default)]
enum ScriptPathSlot {
    #[default]
    Uninstalled,
    Installed(Option<String>),
}

/// Process-wide script path override, for worker threads that did not install one themselves.
static SCRIPT_PATH: Mutex<ScriptPathSlot> = Mutex::new(ScriptPathSlot::Uninstalled);

/// Live spawned children keyed by pid, so `exspecta` / `neca` can reach them.
static CHILDREN: Mutex<Option<HashMap<i64, Child>>> = Mutex::new(None);

/// Mutate the lazily created child table under one poison-recovering lock.
/// Keep blocking waits outside this closure so unrelated children remain accessible.
fn with_children<T>(f: impl FnOnce(&mut HashMap<i64, Child>) -> T) -> T {
    let mut guard = match CHILDREN.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(HashMap::new))
}

thread_local! {
    /// The argv installed on this thread. A program runs on the thread that
    /// installed its argv, so this wins over the process-wide slot; it keeps
    /// concurrent executions in one process (parallel tests) from reading
    /// each other's arguments.
    static THREAD_ARGV: std::cell::RefCell<Option<Vec<String>>> =
        const { std::cell::RefCell::new(None) };

    /// The script path installed on this thread. Mirrors `THREAD_ARGV` so
    /// concurrent executions in one process do not observe each other's script path.
    static THREAD_SCRIPT_PATH: std::cell::RefCell<ScriptPathSlot> =
        const { std::cell::RefCell::new(ScriptPathSlot::Uninstalled) };
}

/// Install the program arguments, which the caller must supply without executable or script paths.
///
/// No elements are stripped here; this is a caller convention, not a checked invariant. These
/// values affect `processus:argumenta`, not the argv passed to child commands; those routes receive
/// a separate list containing the executable and arguments. No arguments from an earlier
/// installation are appended, even if `args` is empty.
///
/// The calling thread receives its own copy, which takes precedence over the process-wide copy
/// used by workers without an override. An empty vector is an explicit empty argv, not permission
/// to fall back to the host executable's arguments. Installation replaces earlier values and does
/// not modify the OS argv. Concurrent executions must coordinate workers: the shared fallback is
/// whichever installation most recently wrote it, not an execution-scoped value.
pub fn install_argv(args: Vec<String>) {
    THREAD_ARGV.with(|slot| *slot.borrow_mut() = Some(args.clone()));
    *lock_argv() = Some(args);
}

/// Clear this thread's override and the process-wide worker fallback.
///
/// Overrides installed on other threads remain intact. Without either override, argument reads
/// fall back to the host process's `std::env::args().skip(1)`. This does not reap children, restore
/// the working directory, or prevent a concurrent installation; coordinate execution boundaries.
pub fn reset_argv() {
    THREAD_ARGV.with(|slot| *slot.borrow_mut() = None);
    *lock_argv() = None;
}

/// Install the script path override for `processus:scriptum`.
///
/// `Some(path)` records the executed script path; `None` explicitly records the absence of a
/// script path (for example inline `-c`/`-e`, stdin, or AOT/test runs).
pub fn install_script_path(path: Option<String>) {
    THREAD_SCRIPT_PATH.with(|slot| *slot.borrow_mut() = ScriptPathSlot::Installed(path.clone()));
    *lock_script_path() = ScriptPathSlot::Installed(path);
}

/// Clear this thread's script-path override and the process-wide worker fallback.
pub fn reset_script_path() {
    THREAD_SCRIPT_PATH.with(|slot| *slot.borrow_mut() = ScriptPathSlot::Uninstalled);
    *lock_script_path() = ScriptPathSlot::Uninstalled;
}

/// A wait attachment scoped to the current supervised process pool generation.
pub use crate::process_pool::PoolWait;

/// Bind a wait to the current supervised process pool generation.
///
/// # Errors
/// Returns an error if the pool cannot be initialized on this host.
pub fn bind_pool_wait() -> Result<PoolWait, LeafError> {
    crate::process_pool::bind_pool_wait()
}

/// Subscribe to readiness notifications for the supervised process pool event queue.
///
/// Registers `target` against the process-wide supervised child pool without moving child
/// lifecycle, replay ring buffers, lag accounting, or event payloads out of the pool. On Unix,
/// this lazily initializes the pool reactor if it has not been started yet and evaluates current
/// queue readiness under the event-queue lock before returning.
///
/// Drain queued events via `processus:pool_next_events` (or `faber:process/pool_next_events`)
/// after receiving a wake notification or immediate readiness result. Calling
/// `processus:pool_shutdown` emits [`crate::readiness::WakeReason::Closed`] to all live
/// subscribers and rotates the pool to a fresh subscription epoch.
///
/// # Errors
///
/// Returns [`LeafError`] with `Unavailable` on non-Unix hosts or if the pool reactor cannot be
/// started.
pub fn subscribe_pool_readiness(
    mode: SubscriptionMode,
    target: WakeTarget,
) -> Result<RegisterStatus, LeafError> {
    crate::process_pool::subscribe_readiness(mode, target)
}

/// Re-arm a persistent supervised process pool readiness subscription after draining events.
///
/// Rechecks event-queue readiness under the event-queue lock so events arriving concurrently with
/// draining return [`RearmStatus::Ready`] instead of being lost.
///
/// # Errors
///
/// Returns [`LeafError`] with `Unavailable` on non-Unix hosts or if the pool reactor failed to
/// initialize.
pub fn rearm_pool_readiness(lease: SubscriptionLease) -> Result<RearmStatus, LeafError> {
    crate::process_pool::rearm_readiness(lease)
}

/// Cancel a live supervised process pool readiness subscription without affecting running children.
///
/// Returns `Ok(true)` if `lease` was live and retired, or `Ok(false)` if it was stale, already
/// cancelled, retired by a prior shutdown epoch, or belonged to another hub.
///
/// # Errors
///
/// Returns [`LeafError`] with `Unavailable` on non-Unix hosts or if the pool reactor failed to
/// initialize.
pub fn cancel_pool_readiness(lease: SubscriptionLease) -> Result<bool, LeafError> {
    crate::process_pool::cancel_readiness(lease)
}

/// Recover poisoned argv state rather than making subsequent program launches panic.
fn lock_argv() -> MutexGuard<'static, Option<Vec<String>>> {
    match PROGRAM_ARGV.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Recover poisoned script-path state rather than making subsequent program launches panic.
fn lock_script_path() -> MutexGuard<'static, ScriptPathSlot> {
    match SCRIPT_PATH.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Choose this thread's installation, then the worker fallback, then the host argv tail.
/// The final fallback inherits `std::env::args`'s panic on non-Unicode OS arguments.
fn program_argv() -> Vec<String> {
    THREAD_ARGV
        .with(|slot| slot.borrow().clone())
        .or_else(|| lock_argv().clone())
        .unwrap_or_else(|| std::env::args().skip(1).collect())
}

/// Return this thread's installed script path, or the worker fallback, or `None` when uninstalled.
fn current_script_path() -> Option<String> {
    match THREAD_SCRIPT_PATH.with(|slot| slot.borrow().clone()) {
        ScriptPathSlot::Installed(path) => return path,
        ScriptPathSlot::Uninstalled => {}
    }
    match &*lock_script_path() {
        ScriptPathSlot::Uninstalled => None,
        ScriptPathSlot::Installed(path) => path.clone(),
    }
}

const WAIT_ROUTE: &str = "processus:exspecta";
const CAPTURE_ROUTE: &str = "processus:captura";

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "processus:genera",
    "processus:dimitte",
    CAPTURE_ROUTE,
    "processus:exsequi",
    "processus:exsequetur",
    "processus:lege",
    "processus:sedes",
    "processus:muta",
    "processus:identitas",
    "processus:argumenta",
    "processus:scriptum",
    WAIT_ROUTE,
    "processus:neca",
    "processus:kill_group",
    "processus:pid_alive",
    "processus:pgid_alive",
];

/// Whether `route` is an exact, case-sensitive registered process name; spawns nothing.
///
/// This tests dispatch ownership only, not argument validity or host command availability.
/// `processus:exi` is deliberately absent because the runtime host owns process termination.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route) || crate::process_pool::static_route(route).is_some()
}

/// Dispatch one process route; an unknown name returns `None` without effects.
///
/// `genera`, `dimitte`, and `captura` accept a single `Arg::Strs` or flattened text arguments,
/// with a nonempty command at index zero. They return a tracked pid, an untracked pid, or a
/// `{status, stdout, stderr}` map respectively. `exsequi` and `exsequetur` take shell command text
/// and return stdout; both run synchronously and errors identify `processus:exsequi`.
///
/// `lege` returns `{present, value}` for an environment name; absent and present-but-empty values
/// differ. `sedes`, `identitas`, and `argumenta` take no arguments and return the directory,
/// current pid, and program argv. `muta` takes a path and changes the process-wide directory.
/// `exspecta` consumes a tracked pid and returns its exit code, or -1 when no code is available;
/// `neca` attempts to kill a tracked child, retaining it for a later wait. It targets that child,
/// not a process group or its descendants. Side-effect-only routes return `Reply::Unit`. Indexed
/// text arguments may have unused trailing values; no-argument and pid routes require exact arity.
///
/// Attempts to spawn and capture are not transactional: a child may have run even if later output
/// collection fails. A tracked pid is an OS process id, not a transferable ownership token; only
/// children registered by `genera` can be waited for or killed through these routes.
///
/// # Errors
///
/// Recognized routes return `Some(Err(_))` for invalid shapes, unknown child pids, non-Unicode
/// environment values, or OS failures. Capture reports nonzero exit status as data, whereas shell
/// execution reports it as an error. Kill deliberately suppresses OS kill errors for known pids.
///
/// # Panics
///
/// Reading argv without an installed override can panic on non-Unicode host arguments. Detaching
/// a child can panic if the background reaper thread cannot be started.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "processus:genera" => spawn(args),
        "processus:dimitte" => detach(args),
        CAPTURE_ROUTE => capture(args),
        "processus:exsequi" | "processus:exsequetur" => exec(args),
        "processus:lege" => read_env(args),
        "processus:sedes" => cwd(args),
        "processus:muta" => chdir(args),
        "processus:identitas" => pid(args),
        "processus:argumenta" => argv(args),
        "processus:scriptum" => script_path(args),
        WAIT_ROUTE => wait(args),
        "processus:neca" => kill(args),
        "processus:kill_group" => kill_group(args),
        "processus:pid_alive" => pid_alive(args),
        "processus:pgid_alive" => pgid_alive(args),
        _ => return crate::process_pool::serve(route, args),
    };
    Some(result)
}

/// Borrow a required text slot, distinguishing a missing argument from the wrong variant.
fn expect_str<'a>(
    route: &'static str,
    args: &'a [Arg],
    index: usize,
    name: &str,
) -> Result<&'a str, LeafError> {
    match args.get(index) {
        Some(Arg::Str(value)) => Ok(value),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be textus"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

/// Collect the child argv from the three shapes the runtime hosts deliver: a
/// list of text values flattened into one positional `Str` per element, a
/// single `Arg::Strs` when the list arrived intact, and one `Arg::List` of
/// text when the argv was nested inside an optioned opener (`[argv, options]`
/// boxes each element as a value, so the all-text fast path no longer sees
/// it). An empty program or command is rejected here so `genera`, `dimitte`
/// and `captura` share one guard. Remaining strings, including empty ones, are
/// literal arguments: shell expansion occurs only if the chosen executable does it.
fn expect_argv(route: &'static str, args: &[Arg]) -> Result<Vec<String>, LeafError> {
    let child_argv = match args {
        [Arg::Strs(value)] => value.clone(),
        [] => return Err(LeafError::invalid_argument(route, "missing args")),
        other => other
            .iter()
            .flat_map(|arg| match arg {
                Arg::List(items) => items.iter().collect::<Vec<&Arg>>(),
                one => vec![one],
            })
            .map(|arg| match arg {
                Arg::Str(value) => Ok(value.clone()),
                _ => Err(LeafError::invalid_argument(
                    route,
                    "args must be lista<textus>",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    if child_argv.is_empty() || child_argv[0].is_empty() {
        return Err(LeafError::invalid_argument(
            route,
            "empty argv / empty command",
        ));
    }
    Ok(child_argv)
}

/// Enforce exact zero arity for process-context queries.
fn empty_ok(route: &'static str, args: &[Arg]) -> Result<(), LeafError> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(LeafError::invalid_argument(route, "unexpected arguments"))
    }
}

/// Require exactly one integer; membership in the child table is checked by the caller.
fn expect_pid(route: &'static str, args: &[Arg]) -> Result<i64, LeafError> {
    match args {
        [Arg::Int(value)] => Ok(*value),
        [] => Err(LeafError::invalid_argument(route, "missing pid")),
        _ => Err(LeafError::invalid_argument(route, "pid must be int")),
    }
}

/// `processus:exspecta` — block until the tracked child exits; return its
/// exit code (-1 when no code is available) and stop tracking it.
/// Removal precedes the wait, so even a wait error loses the table entry, and concurrent kill
/// requests cannot use this pid while the wait is in progress.
fn wait(args: &[Arg]) -> Result<Reply, LeafError> {
    let pid = expect_pid(WAIT_ROUTE, args)?;
    // The registry lock must be released before waiting: otherwise a slow child would also
    // prevent killing any other tracked child. Removal makes wait a one-shot claim on ownership.
    let mut child = with_children(|map| map.remove(&pid))
        .ok_or_else(|| LeafError::invalid_argument(WAIT_ROUTE, "unknown pid"))?;
    let status = child
        .wait()
        .map_err(|err| LeafError::from_io(WAIT_ROUTE, pid.to_string(), &err))?;
    Ok(Reply::Int(i64::from(status.code().unwrap_or(-1))))
}

/// `processus:neca` — attempt to kill a tracked child, retaining its entry for a later wait.
/// All OS kill errors are ignored, not only the already-exited case; only an unknown pid fails.
fn kill(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:neca";
    let pid = expect_pid(ROUTE, args)?;
    let known = with_children(|map| match map.get_mut(&pid) {
        Some(child) => {
            // Keep ownership for `exspecta` to reap and report the eventual outcome. This is
            // best-effort: success here confirms table membership, not successful termination.
            drop(child.kill());
            true
        }
        None => false,
    });
    if !known {
        return Err(LeafError::invalid_argument(ROUTE, "unknown pid"));
    }
    Ok(Reply::Unit)
}

/// `processus:genera` — start the command on inherited stdio and keep the pid
/// tracked, so `exspecta` / `neca` can reach it. Returning the pid proves only successful OS spawn,
/// not successful program completion. No pipe is retained for later output capture.
///
/// A trailing `Arg::List` options slot (`[cwd, env, new_process_group]`) instead runs the child in
/// `cwd`, applies `env` over the inherited environment, and on Unix places it in a new process
/// group when asked. The legacy one-argument form inherits the host directory and environment.
fn spawn(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:genera";
    let (argv_args, options) = split_options(args);
    let child_argv = expect_argv(ROUTE, argv_args)?;
    let opts = match options {
        Some(items) => Some(parse_spawn_options(ROUTE, items)?),
        None => None,
    };

    let mut command = Command::new(&child_argv[0]);
    command.args(&child_argv[1..]);
    command.stdin(Stdio::inherit());
    command.stdout(Stdio::inherit());
    command.stderr(Stdio::inherit());
    if let Some(opts) = &opts {
        if !opts.cwd.is_empty() {
            command.current_dir(&opts.cwd);
        }
        for key in &opts.env_remove {
            command.env_remove(key);
        }
        for (key, value) in &opts.env {
            command.env(key, value);
        }
        if opts.new_process_group {
            set_new_process_group(ROUTE, &mut command)?;
        }
    }
    let child = command
        .spawn()
        .map_err(|err| LeafError::from_io(ROUTE, &child_argv[0], &err))?;
    let pid = i64::from(child.id());
    with_children(|map| map.insert(pid, child));
    Ok(Reply::Int(pid))
}

/// Parse an `env_remove` options slot, accepting either `Arg::Strs` or an `Arg::List` of `Arg::Str`.
fn parse_env_remove(route: &'static str, arg: &Arg) -> Result<Vec<String>, LeafError> {
    match arg {
        Arg::Strs(keys) => Ok(keys.clone()),
        Arg::List(items) => items
            .iter()
            .map(|item| match item {
                Arg::Str(key) => Ok(key.clone()),
                _ => Err(LeafError::invalid_argument(
                    route,
                    "env_remove must be lista<textus>",
                )),
            })
            .collect(),
        _ => Err(LeafError::invalid_argument(
            route,
            "env_remove must be lista<textus>",
        )),
    }
}

/// The options a `processus:genera` call may carry: working directory, environment overrides,
/// whether the child should lead a new process group, and inherited environment keys to remove.
struct SpawnOptions {
    cwd: String,
    env: Vec<(String, String)>,
    new_process_group: bool,
    env_remove: Vec<String>,
}

/// Validate the three- or four-slot spawn options list; every slot is required and typed.
fn parse_spawn_options(route: &'static str, items: &[Arg]) -> Result<SpawnOptions, LeafError> {
    let (cwd, env_arg, new_process_group, env_remove) = match items {
        [
            Arg::Str(cwd),
            env_arg @ Arg::Map(_),
            Arg::Bool(new_process_group),
        ] => (cwd, env_arg, new_process_group, Vec::new()),
        [
            Arg::Str(cwd),
            env_arg @ Arg::Map(_),
            Arg::Bool(new_process_group),
            env_remove_arg,
        ] => (
            cwd,
            env_arg,
            new_process_group,
            parse_env_remove(route, env_remove_arg)?,
        ),
        _ => {
            return Err(LeafError::invalid_argument(
                route,
                "spawn options must be [cwd, env, new_process_group] or [cwd, env, new_process_group, env_remove]",
            ));
        }
    };
    let env = env_arg
        .as_string_map()
        .ok_or_else(|| LeafError::invalid_argument(route, "env map values must be textus"))?;
    Ok(SpawnOptions {
        cwd: cwd.clone(),
        env,
        new_process_group: *new_process_group,
        env_remove,
    })
}

/// Place the child in a new process group on Unix; refuse the request elsewhere. `process_group(0)`
/// makes the child its own group leader, so a later group signal reaches the child and not the
/// caller's group. The call is stored on the command and applied at spawn.
#[cfg(unix)]
fn set_new_process_group(_route: &'static str, command: &mut Command) -> Result<(), LeafError> {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
    Ok(())
}

/// Process groups are a Unix concept; a non-Unix host refuses the request rather than ignoring it.
#[cfg(not(unix))]
fn set_new_process_group(route: &'static str, _command: &mut Command) -> Result<(), LeafError> {
    Err(LeafError::invalid_argument(
        route,
        "new_process_group is not supported on this host",
    ))
}

/// Start with null stdio, return an untracked pid, and transfer reaping to a background thread.
/// This is not OS session detachment: no session or process-group setup is performed.
fn detach(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:dimitte";
    let child_argv = expect_argv(ROUTE, args)?;
    let mut command = Command::new(&child_argv[0]);
    command.args(&child_argv[1..]);
    command.stdin(Stdio::null());
    command.stdout(Stdio::null());
    command.stderr(Stdio::null());
    let mut child = command
        .spawn()
        .map_err(|err| LeafError::from_io(ROUTE, &child_argv[0], &err))?;
    let pid = i64::from(child.id());
    // Transfer Child ownership to a waiter because returning the pid alone would leave no owner
    // to reap it. No session detachment or guarantee of survival after host exit is implied.
    std::thread::spawn(move || {
        // WHY: reaping is best-effort in a detached thread; a wait error has
        // no caller to report to.
        drop(child.wait());
    });
    Ok(Reply::Int(pid))
}

/// `processus:captura` — run the command without a shell and report
/// `{status, stdout, stderr}`; a non-zero status is data, not an error.
///
/// The legacy one-argument form closes stdin and buffers both streams as lossy UTF-8 text. A
/// trailing `Arg::List` options slot (`[stdin, cwd, env, timeout_ms, raw]`) instead pipes the given
/// stdin text, runs in `cwd`, applies `env` over the inherited environment, kills the child after
/// `timeout_ms` (-1 for no deadline), and with `raw` returns each stream as bytes rather than text.
/// Outputs are buffered without a size bound. A status without a numeric exit code is -1. Unlike
/// `spawn`, this never adds a pid to `CHILDREN`; `exspecta` cannot retrieve captured results.
fn capture(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:captura";
    let (argv_args, options) = split_options(args);
    let child_argv = expect_argv(ROUTE, argv_args)?;

    let Some(items) = options else {
        return capture_plain(ROUTE, &child_argv);
    };
    let opts = parse_capture_options(ROUTE, items)?;
    capture_configured(ROUTE, &child_argv, &opts)
}

/// Split a trailing options list off the positional arguments. A route that accepts options sees
/// either the legacy all-text argv or `[argv, options]`; only a trailing `Arg::List` is options.
fn split_options<'a>(args: &'a [Arg]) -> (&'a [Arg], Option<&'a [Arg]>) {
    match args.last() {
        Some(Arg::List(items)) => (args.split_at(args.len() - 1).0, Some(items)),
        _ => (args, None),
    }
}

/// Drain one pipe into a shared buffer on its own thread, so a chatty child cannot fill the pipe
/// and block before the parent reaps it. Chunks land in the sink as they arrive, so a bounded
/// snapshot still sees everything drained so far; read errors are reported to the owner. The
/// thread drops its strong sink reference before each blocking read and stops
/// collecting once the owner has dropped the buffer, so a descendant that keeps writing after
/// the snapshot cannot grow a buffer the caller already copied. The returned receiver signals
/// EOF (or that abandonment) and lets the caller wait with a bound instead of joining
/// unconditionally.
fn spawn_reader<R>(
    mut pipe: R,
    sink: Arc<Mutex<Vec<u8>>>,
) -> std::sync::mpsc::Receiver<std::io::Result<()>>
where
    R: std::io::Read + Send + 'static,
{
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut sink = Some(sink);
        let mut chunk = [0u8; 8192];
        let result = loop {
            // Release the buffer before blocking. While this thread sits in `read`, only the
            // owner's Arc keeps the allocation alive, and dropping that Arc at snapshot frees it.
            let weak = sink.take().map(|arc| std::sync::Arc::downgrade(&arc));
            let n = match pipe.read(&mut chunk) {
                Ok(0) => break Ok(()),
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {
                    sink = weak.and_then(|weak| weak.upgrade());
                    if sink.is_none() {
                        break Ok(());
                    }
                    continue;
                }
                Err(err) => break Err(err),
                Ok(n) => n,
            };
            let Some(arc) = weak.and_then(|weak| weak.upgrade()) else {
                break Ok(());
            };
            if let Ok(mut guard) = arc.lock() {
                guard.extend_from_slice(&chunk[..n]);
            }
            sink = Some(arc);
        };
        if done.send(result).is_err() {
            // The parent detached after the capture deadline expired and snapshotted the sinks
            // already; a missing receiver loses nothing the caller could still read.
        }
    });
    finished
}

/// The legacy capture: stdin closed, both streams decoded as lossy UTF-8 text.
fn capture_plain(route: &'static str, child_argv: &[String]) -> Result<Reply, LeafError> {
    let output = Command::new(&child_argv[0])
        .args(&child_argv[1..])
        .output()
        .map_err(|err| LeafError::from_io(route, &child_argv[0], &err))?;
    Ok(Reply::Map(vec![
        (
            "status".to_owned(),
            Reply::Int(i64::from(output.status.code().unwrap_or(-1))),
        ),
        (
            "stdout".to_owned(),
            Reply::Str(String::from_utf8_lossy(&output.stdout).into_owned()),
        ),
        (
            "stderr".to_owned(),
            Reply::Str(String::from_utf8_lossy(&output.stderr).into_owned()),
        ),
    ]))
}

/// The options a `processus:captura` call may carry, in the fixed slot order the Norma wrapper
/// builds: stdin text, working directory, environment overrides, deadline, raw-bytes flag, and
/// optional inherited environment keys to remove.
struct CaptureOptions {
    stdin: String,
    cwd: String,
    env: Vec<(String, String)>,
    timeout_ms: i64,
    raw: bool,
    env_remove: Vec<String>,
}

/// Validate the five- or six-slot options list. Every slot is required and typed; a wrong shape is
/// an invalid argument, never a defaulted slot, so a caller cannot silently lose an option.
fn parse_capture_options(route: &'static str, items: &[Arg]) -> Result<CaptureOptions, LeafError> {
    let wrong = || {
        LeafError::invalid_argument(
            route,
            "capture options must be [stdin, cwd, env, timeout_ms, raw] or [stdin, cwd, env, timeout_ms, raw, env_remove]",
        )
    };
    let (stdin, cwd, env_arg, timeout_ms, raw, env_remove) = match items {
        [
            Arg::Str(stdin),
            Arg::Str(cwd),
            env_arg @ Arg::Map(_),
            Arg::Int(timeout_ms),
            Arg::Bool(raw),
        ] => (stdin, cwd, env_arg, timeout_ms, raw, Vec::new()),
        [
            Arg::Str(stdin),
            Arg::Str(cwd),
            env_arg @ Arg::Map(_),
            Arg::Int(timeout_ms),
            Arg::Bool(raw),
            env_remove_arg,
        ] => (
            stdin,
            cwd,
            env_arg,
            timeout_ms,
            raw,
            parse_env_remove(route, env_remove_arg)?,
        ),
        _ => return Err(wrong()),
    };
    let env = env_arg
        .as_string_map()
        .ok_or_else(|| LeafError::invalid_argument(route, "env map values must be textus"))?;
    if *timeout_ms < -1 {
        return Err(LeafError::invalid_argument(
            route,
            "timeout_ms must be -1 (no deadline) or non-negative",
        ));
    }
    Ok(CaptureOptions {
        stdin: stdin.clone(),
        cwd: cwd.clone(),
        env,
        timeout_ms: *timeout_ms,
        raw: *raw,
        env_remove,
    })
}

/// Compute the child kill deadline and the reader drain deadline from `timeout_ms` relative to
/// `now`. A negative timeout means no deadline, and an overflowing timeout acts as no deadline
/// instead of panicking the host.
fn capture_deadlines(now: Instant, timeout_ms: i64) -> (Option<Instant>, Option<Instant>) {
    if timeout_ms < 0 {
        return (None, None);
    }
    let Some(child_deadline) = now.checked_add(Duration::from_millis(timeout_ms as u64)) else {
        return (None, None);
    };
    let reader_deadline = child_deadline
        .checked_add(DEADLINE_DRAIN)
        .or(Some(child_deadline));
    (Some(child_deadline), reader_deadline)
}

/// Wait for the readers to reach EOF, bounded by `deadline` when one is given. Chunks land in the
/// shared sinks as they arrive, so past an expired deadline the remaining readers can detach
/// without losing anything already drained; each finishes on its own once its pipe closes.
fn wait_for_readers(
    readers: &[std::sync::mpsc::Receiver<std::io::Result<()>>],
    deadline: Option<Instant>,
    route: &'static str,
    program: &str,
) -> Result<(), LeafError> {
    for reader in readers {
        let result = match deadline {
            Some(limit) => {
                let Some(left) = limit
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                else {
                    break;
                };
                reader.recv_timeout(left).ok()
            }
            None => reader.recv().ok(),
        };
        if let Some(Err(err)) = result {
            if deadline.is_none_or(|limit| Instant::now() < limit) {
                return Err(LeafError::from_io(route, program, &err));
            }
            break;
        }
    }
    Ok(())
}

/// Run the command with piped stdio, optional stdin text, cwd, environment overrides, a watchdog
/// deadline, and optional raw byte capture. Reader threads drain both pipes concurrently so a
/// chatty child cannot deadlock; a finite deadline kills a still-running child and also bounds the
/// reader EOF drain (plus a short drain grace) even when the child exited normally while a
/// descendant kept stdout or stderr open.
fn capture_configured(
    route: &'static str,
    child_argv: &[String],
    opts: &CaptureOptions,
) -> Result<Reply, LeafError> {
    let mut command = Command::new(&child_argv[0]);
    command.args(&child_argv[1..]);
    if !opts.cwd.is_empty() {
        command.current_dir(&opts.cwd);
    }
    for key in &opts.env_remove {
        command.env_remove(key);
    }
    for (key, value) in &opts.env {
        command.env(key, value);
    }
    let pipe_stdin = !opts.stdin.is_empty();
    command.stdin(if pipe_stdin {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    command.stdout(Stdio::piped());
    command.stderr(Stdio::piped());

    let mut child = command
        .spawn()
        .map_err(|err| LeafError::from_io(route, &child_argv[0], &err))?;

    if pipe_stdin {
        // Stdio::piped created the stdin pipe, so the handle is present; a write
        // error means the child exited early, and dropping stdin closes the pipe.
        if let Some(mut stdin) = child.stdin.take() {
            let text = opts.stdin.clone();
            std::thread::spawn(move || {
                use std::io::Write;
                drop(stdin.write_all(text.as_bytes()));
            });
        }
    }

    let stdout = Arc::new(Mutex::new(Vec::new()));
    let stderr = Arc::new(Mutex::new(Vec::new()));
    let mut readers = Vec::new();
    if let Some(pipe) = child.stdout.take() {
        readers.push(spawn_reader(pipe, Arc::clone(&stdout)));
    }
    if let Some(pipe) = child.stderr.take() {
        readers.push(spawn_reader(pipe, Arc::clone(&stderr)));
    }

    let (child_deadline, reader_deadline) = capture_deadlines(Instant::now(), opts.timeout_ms);
    let status = wait_with_deadline(route, &mut child, child_deadline)?;
    // A descendant that inherited stdout or stderr keeps the write ends open whether the direct
    // child was killed or exited normally, so a finite deadline keeps bounding the reader EOF wait
    // (with a short drain grace). Without a deadline (-1 or overflow), wait unconditionally for
    // full EOF capture.
    wait_for_readers(&readers, reader_deadline, route, &child_argv[0])?;

    let out = stdout.lock().map(|guard| guard.clone()).unwrap_or_default();
    let err = stderr.lock().map(|guard| guard.clone()).unwrap_or_default();
    // The clones are the caller's result. Dropping the sinks here ends ownership so a reader
    // parked on a still-open pipe cannot retain or extend the accumulation buffers.
    drop(stdout);
    drop(stderr);
    Ok(Reply::Map(vec![
        (
            "status".to_owned(),
            Reply::Int(i64::from(status.code().unwrap_or(-1))),
        ),
        ("stdout".to_owned(), stream_reply(opts.raw, out)),
        ("stderr".to_owned(), stream_reply(opts.raw, err)),
    ]))
}

/// One captured stream: raw bytes when asked, otherwise lossy UTF-8 text.
fn stream_reply(raw: bool, data: Vec<u8>) -> Reply {
    if raw {
        Reply::Bytes(data)
    } else {
        Reply::Str(String::from_utf8_lossy(&data).into_owned())
    }
}

/// Poll `try_wait` until the child exits, killing it once `deadline` elapses. `None` means no
/// deadline. The kill is best-effort; the loop then reaps the child so the exit status (signal
/// death reports no code) is still returned as data.
fn wait_with_deadline(
    route: &'static str,
    child: &mut Child,
    deadline: Option<Instant>,
) -> Result<std::process::ExitStatus, LeafError> {
    let mut killed = false;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {
                if !killed {
                    if let Some(deadline) = deadline {
                        if Instant::now() >= deadline {
                            drop(child.kill());
                            killed = true;
                        }
                    }
                }
                std::thread::sleep(TIMEOUT_POLL);
            }
            Err(err) => {
                return Err(LeafError::from_io(route, "child wait", &err));
            }
        }
    }
}

/// `processus:exsequi` / `processus:exsequetur` — run the command through
/// `sh -c` and return stdout; a non-zero status is an error carrying the
/// command. Stdin is closed; output is fully buffered and decoded lossily, without a size bound.
/// Only the first text argument is consumed, so this is not the argv form used by `spawn`.
/// The command is shell source, not escaped data; callers must not interpolate untrusted text
/// as though it were a literal argument. Successful execution discards the captured stderr.
fn exec(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:exsequi";
    let command = expect_str(ROUTE, args, 0, "command")?;
    if command.is_empty() {
        return Err(LeafError::invalid_argument(ROUTE, "empty command"));
    }
    let output = shell_command(command)
        .output()
        .map_err(|err| LeafError::from_io(ROUTE, command, &err))?;
    if !output.status.success() {
        return Err(LeafError::from_io(
            ROUTE,
            command,
            &std::io::Error::other(format!(
                "exit non-zero ({}): {}",
                output.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&output.stderr).trim()
            )),
        ));
    }
    Ok(Reply::Str(
        String::from_utf8_lossy(&output.stdout).into_owned(),
    ))
}

/// Build the platform shell invocation for `processus:exsequi`: `cmd /C` on Windows, `sh -c`
/// elsewhere.
fn shell_command(command: &str) -> Command {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(command);
        cmd
    }
    #[cfg(not(windows))]
    {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    }
}

/// Preserve absent versus present-empty environment values in `{present, value}`.
/// The Norma wrapper can therefore return an option without reserving any string as a sentinel.
/// Non-Unicode values fail as invalid arguments; this route never changes the environment.
/// When `present` is false, `value` is an empty placeholder and must not be read as a present
/// value. With `present` true, the same empty string is legitimate data.
fn read_env(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:lege";
    let name = expect_str(ROUTE, args, 0, "name")?;
    match std::env::var(name) {
        Ok(value) => Ok(Reply::Map(vec![
            ("present".to_owned(), Reply::Bool(true)),
            ("value".to_owned(), Reply::Str(value)),
        ])),
        Err(std::env::VarError::NotPresent) => Ok(Reply::Map(vec![
            ("present".to_owned(), Reply::Bool(false)),
            ("value".to_owned(), Reply::Str(String::new())),
        ])),
        Err(err) => Err(LeafError::invalid_argument(ROUTE, err.to_string())),
    }
}

/// Return the process directory as lossy UTF-8; require no arguments.
fn cwd(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:sedes";
    empty_ok(ROUTE, args)?;
    std::env::current_dir()
        .map(|path| Reply::Str(path.to_string_lossy().into_owned()))
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))
}

/// Change the process-wide directory; the caller must coordinate other directory users.
fn chdir(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:muta";
    let path = expect_str(ROUTE, args, 0, "path")?;
    std::env::set_current_dir(path)
        .map(|()| Reply::Unit)
        .map_err(|err| LeafError::from_io(ROUTE, path, &err))
}

/// Return the host process id, not a spawned-child handle.
fn pid(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:identitas";
    empty_ok(ROUTE, args)?;
    Ok(Reply::Int(i64::from(std::process::id())))
}

/// `processus:argumenta` — the installed program argv, which excludes the
/// runtime and script path when explicitly installed; otherwise use the host argv tail.
fn argv(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:argumenta";
    empty_ok(ROUTE, args)?;
    Ok(Reply::Strs(program_argv()))
}

/// `processus:scriptum` — the installed script path (`Reply::Str`) or `Reply::Nil` when absent.
fn script_path(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:scriptum";
    empty_ok(ROUTE, args)?;
    Ok(match current_script_path() {
        Some(path) => Reply::Str(path),
        None => Reply::Nil,
    })
}

/// `processus:kill_group` — send POSIX `signal` (default `SIGTERM`) to process group `-pgid`.
fn kill_group(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:kill_group";
    let pgid = match args.first() {
        Some(Arg::Int(v)) => *v,
        Some(_) => return Err(LeafError::invalid_argument(ROUTE, "pgid must be int")),
        None => return Err(LeafError::invalid_argument(ROUTE, "missing pgid")),
    };
    #[cfg(unix)]
    {
        let signal = match args.get(1) {
            Some(Arg::Int(v)) => i32::try_from(*v)
                .map_err(|_| LeafError::invalid_argument(ROUTE, "signal out of range"))?,
            None | Some(Arg::Nil) => libc::SIGTERM,
            Some(_) => return Err(LeafError::invalid_argument(ROUTE, "signal must be int")),
        };
        let Ok(pgid_i32) = i32::try_from(pgid) else {
            return Ok(Reply::Bool(false));
        };
        if pgid_i32 <= 0 {
            return Ok(Reply::Bool(false));
        }
        // SAFETY: `kill(-pgid, signal)` signals the caller-named Unix process group.
        let rc = unsafe { libc::kill(-pgid_i32, signal) };
        if rc == 0 {
            return Ok(Reply::Bool(true));
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            return Ok(Reply::Bool(false));
        }
        Err(LeafError::from_io(ROUTE, "", &err))
    }
    #[cfg(not(unix))]
    {
        drop(pgid);
        Err(LeafError::unavailable(
            ROUTE,
            "process group signals require Unix",
        ))
    }
}

/// `processus:pid_alive` — probe whether `pid` currently exists (`kill(pid, 0)` on Unix).
fn pid_alive(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:pid_alive";
    let pid = expect_pid(ROUTE, args)?;
    #[cfg(unix)]
    {
        let Ok(pid_i32) = i32::try_from(pid) else {
            return Ok(Reply::Bool(false));
        };
        if pid_i32 <= 0 {
            return Ok(Reply::Bool(false));
        }
        // SAFETY: signal 0 probes process existence without delivering a signal.
        let rc = unsafe { libc::kill(pid_i32, 0) };
        let alive = rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
        Ok(Reply::Bool(alive))
    }
    #[cfg(not(unix))]
    {
        drop(pid);
        Err(LeafError::unavailable(ROUTE, "pid_alive requires Unix"))
    }
}

/// `processus:pgid_alive` — probe whether any process in group `pgid` exists (`kill(-pgid, 0)`).
fn pgid_alive(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:pgid_alive";
    let pgid = expect_pid(ROUTE, args)?;
    #[cfg(unix)]
    {
        let Ok(pgid_i32) = i32::try_from(pgid) else {
            return Ok(Reply::Bool(false));
        };
        if pgid_i32 <= 0 {
            return Ok(Reply::Bool(false));
        }
        // SAFETY: signal 0 probes process-group existence without delivering a signal.
        let rc = unsafe { libc::kill(-pgid_i32, 0) };
        let alive = rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
        Ok(Reply::Bool(alive))
    }
    #[cfg(not(unix))]
    {
        drop(pgid);
        Err(LeafError::unavailable(ROUTE, "pgid_alive requires Unix"))
    }
}
