//! Blocking command execution and process-context routes for `processus:*`.
//!
//! Host adapters supply positional [`Arg`] values and receive owned [`Reply`] values or
//! [`LeafError`]. Direct argv routes use `Command` without a shell; the two `exsequi` aliases
//! intentionally use `sh -c`, requiring `sh` on PATH. Commands inherit the host environment and
//! working directory. This is a host-effect boundary, not a compiler phase or a sandbox: route
//! recognition does not check executable availability or authorize the command.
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
//! and paths use lossy UTF-8 conversion. No command deadline or output-size bound is imposed.
//! Process exit belongs to the runtime host, not this module. See [`crate::serve`] for
//! registration, `radix-mir-interpreter/src/routes.rs` for interpreter conversion, and
//! `runtime/rust/src/leaf.rs` for generated-runtime reply delivery. Async route spellings do not
//! schedule work here.

#[cfg(test)]
#[path = "process_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use std::collections::HashMap;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard};

/// Process-wide argv, for worker threads that did not install one themselves.
static PROGRAM_ARGV: Mutex<Option<Vec<String>>> = Mutex::new(None);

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

/// Recover poisoned argv state rather than making subsequent program launches panic.
fn lock_argv() -> MutexGuard<'static, Option<Vec<String>>> {
    match PROGRAM_ARGV.lock() {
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
    WAIT_ROUTE,
    "processus:neca",
];

/// Whether `route` is an exact, case-sensitive registered process name; spawns nothing.
///
/// This tests dispatch ownership only, not argument validity or host command availability.
/// `processus:exi` is deliberately absent because the runtime host owns process termination.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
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
        WAIT_ROUTE => wait(args),
        "processus:neca" => kill(args),
        _ => return None,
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

/// Collect the child argv from an opener that flattened a list of text values
/// into one positional `Str` per element, while still accepting a single
/// `Arg::Strs` when the list arrived intact. An empty program or command is
/// rejected here so `genera`, `dimitte` and `captura` share one guard. Remaining strings, including
/// empty ones, are literal arguments: shell expansion occurs only if the chosen executable does it.
fn expect_argv(route: &'static str, args: &[Arg]) -> Result<Vec<String>, LeafError> {
    let child_argv = match args {
        [Arg::Strs(value)] => value.clone(),
        [] => return Err(LeafError::invalid_argument(route, "missing args")),
        other => other
            .iter()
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
fn spawn(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:genera";
    let child_argv = expect_argv(ROUTE, args)?;
    let mut command = Command::new(&child_argv[0]);
    command.args(&child_argv[1..]);
    command.stdin(Stdio::inherit());
    command.stdout(Stdio::inherit());
    command.stderr(Stdio::inherit());
    let child = command
        .spawn()
        .map_err(|err| LeafError::from_io(ROUTE, &child_argv[0], &err))?;
    let pid = i64::from(child.id());
    with_children(|map| map.insert(pid, child));
    Ok(Reply::Int(pid))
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
/// Stdin is closed, outputs are buffered without a size bound, and invalid UTF-8 is replaced.
/// A status without a numeric exit code is represented by -1. Unlike `spawn`, this uses
/// `Command::output`'s private child and never adds a pid to `CHILDREN`; `exspecta` cannot retrieve
/// captured results.
fn capture(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "processus:captura";
    let child_argv = expect_argv(ROUTE, args)?;
    let output = Command::new(&child_argv[0])
        .args(&child_argv[1..])
        .output()
        .map_err(|err| LeafError::from_io(ROUTE, &child_argv[0], &err))?;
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
    let output = Command::new("sh")
        .arg("-c")
        .arg(command)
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
