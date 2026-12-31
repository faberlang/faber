//! Host-facing effects for MIR execution: diagnostics, console I/O, process state, and providers.
//!
//! The runner passes evaluated text, bytes, provider metadata, or conversation openers through
//! [`Host`]. Provider names must be resolved with the program's matching interner when formatting
//! an unsupported-provider error. `routes.rs` owns raw conversation decoding and leaf dispatch;
//! `sermo.rs` owns framing and terminal delivery, not this module.
//!
//! Optional trait capabilities default to explicit refusal. Required methods let an embedder
//! decide how diagnostics, input, aborts, providers, and exit behave. These calls receive evaluated
//! values, not HIR or a validation token; the runner owns evaluation and error propagation.
//! [`StdioHost`] uses real streams/process state and can terminate the process. [`BufferHost`]
//! buffers direct console methods and virtualizes direct environment/cwd access, but is not a
//! sandbox: raw routes still delegate to shared native capabilities, and its argument constructor
//! installs shared argv. Direct fields and shared route state are not automatically kept in sync.
//!
//! I/O failures become `RunnerError` with a default span; the caller supplies source context where
//! appropriate. Raw route failures instead return conversation error data. Neither supplied host
//! resolves providers. Buffer abort/exit panic for interception; stdio abort/exit do not return or
//! unwind. Environment mutation has process-wide effects and an unverified threading assumption
//! described at its implementation. No compiler analysis or MIR lowering occurs here.

#![allow(clippy::needless_lifetimes)]

use super::{MapKey, RunnerError, Value};
use handroll::FxHashMap;
use radix_lexer::{Interner, Span};
use radix_mir_core::{MirProvider, MirProviderKind};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::rc::Rc;

/// The runner's opaque internal diagnostic for a failed host IO operation.
fn io_error(error: &io::Error) -> RunnerError {
    RunnerError::internal(Span::default(), error.to_string())
}

/// Render a provider route without exposing interner allocation numbers.
///
/// Provider MIR stores interned symbols, but those numeric ids are an
/// implementation detail and change with source load order. The runner owns
/// the interner, so resolve the route at the boundary where failures become
/// user-visible. All provider symbols must belong to `interner`. The result is
/// `package:module::name` or `kernel:<module-kind>:module::name`; an empty module path contributes
/// only the provider name. This renders identity, not provider availability.
#[must_use]
pub fn provider_identity(provider: &MirProvider, interner: &Interner) -> String {
    let mut route = provider
        .module
        .iter()
        .map(|symbol| interner.resolve(*symbol).to_owned())
        .collect::<Vec<_>>();
    route.push(interner.resolve(provider.name).to_owned());
    let route = route.join("::");
    match provider.kind {
        MirProviderKind::Package => format!("package:{route}"),
        MirProviderKind::Kernel(module) => format!("kernel:{}:{route}", module.name()),
    }
}

impl RunnerError {
    /// Add a resolved route only to an unsupported error whose `feature` argument is `provider`.
    /// Other errors are returned unchanged. The caller supplies the route from `provider_identity`;
    /// this updates message, issue suffix, and an `identity` argument without changing code/span.
    #[must_use]
    pub fn with_provider_identity(mut self, identity: &str) -> Self {
        if self.code == super::RUNNER_CODE_UNSUPPORTED
            && self
                .args
                .iter()
                .any(|(key, value)| key == "feature" && value == "provider")
        {
            // WHY: identity derives from the structured code + args, not from
            // matching prose; the route lands in both the issue and the args.
            self.message = format!("{}: provider {identity}", super::RUNNER_UNSUPPORTED_PREFIX);
            self.issue = format!("{}_{}", self.issue, super::runner_slug(identity));
            self.args.push(("identity".to_owned(), identity.to_owned()));
        }
        self
    }
}

/// Embedder policy boundary for interpreter effects, not proof of a sandbox.
///
/// Required methods define basic I/O, non-returning control, and provider behavior. Optional
/// methods default to `RunnerError::not_yet`, except [`Self::sermo_route`], whose `None` means
/// unserved. Overriding a method opts into its effects; in particular, serving raw native routes
/// can expose capabilities independently of the direct process methods. Errors propagate to the
/// runner; implementations may already have performed partial external effects before failing.
/// The interpreter does not catch host panics, and a custom non-returning method may unwind or
/// terminate according to embedder policy. Built-in buffering is for observation, not isolation.
pub trait Host {
    /// Emit one line, with `stderr` selecting the host's output channel.
    /// Supplied hosts send stderr lines to stderr and other lines to stdout. Buffer stdout scribes
    /// close any pending partial text; stderr scribes leave that pending text untouched.
    ///
    /// # Errors
    ///
    /// Returns `RunnerError` if the host cannot deliver the line; output need not be transactional.
    #[allow(clippy::missing_errors_doc)]
    fn scribe(&mut self, stderr: bool, text: &str) -> Result<(), RunnerError>;
    /// Read one text line without its terminator; `Ok(None)` means immediate EOF.
    /// `Some("")` is a present empty line. Stdio strips trailing CR/LF characters, whereas buffered
    /// input returns each seeded string as supplied. This consumes text input, not the buffer's
    /// independent byte queue.
    ///
    /// # Errors
    ///
    /// Returns `RunnerError` for input/decoding failures or unavailable input.
    #[allow(clippy::missing_errors_doc)]
    fn read_line(&mut self) -> Result<Option<String>, RunnerError>;
    /// End execution with a trap reason; this must never resume interpreted execution.
    /// `StdioHost` writes the reason and exits with the runtime trap status; `BufferHost` records
    /// it in `last_abort` and panics so an embedder/test can catch the unwind.
    ///
    /// # Panics
    ///
    /// The buffered implementation always panics after recording the reason.
    fn abort(&mut self, reason: &str) -> !;
    /// Resolve a provider descriptor into its runtime capability value.
    /// Both supplied hosts refuse all providers; route serving is a separate capability. An
    /// implementation must use metadata/interner state coherent with the executing program.
    ///
    /// # Errors
    ///
    /// Returns `RunnerError` when the provider is unserved or its acquisition fails. The runner
    /// decorates generic unsupported-provider errors with a stable resolved identity.
    #[allow(clippy::missing_errors_doc)]
    fn provider(&mut self, provider: &MirProvider) -> Result<Value, RunnerError>;
    /// End the run with the requested process status, never returning to the interpreter.
    /// Stdio terminates the real process; buffer mode panics without terminating it.
    ///
    /// # Panics
    ///
    /// The buffered implementation always panics with the requested status in its message.
    fn exit(&mut self, code: i32) -> !;

    /// Serve a raw conversation route using its evaluated opener and source span.
    ///
    /// `Some(Ok(items))` supplies ordered content items followed by `done`; an empty vector is a
    /// successful reply with no content. `Some(Err(data))` supplies an `error` terminal, not a
    /// runner diagnostic. `None` means unserved, so the router refuses the route. The default
    /// serves nothing; both concrete hosts delegate native routes through `routes.rs`, potentially
    /// performing filesystem, network, database, or process effects. Buffered direct I/O methods
    /// do not imply that raw routes use the same buffers.
    fn sermo_route(
        &mut self,
        _route: &str,
        _opener: &Value,
        _span: Span,
    ) -> Option<Result<Vec<Value>, Value>> {
        None
    }

    /// Write text to stdout **without** appending a newline (`consolum.write_partial`).
    ///
    /// Default hosts reject the surface so callers fail closed until a real
    /// console-capable host opts in. `StdioHost` writes immediately and flushes;
    /// `BufferHost` accumulates into `pending_stdout` until a stdout scribe closes it. Embedded
    /// newline characters do not themselves close buffered entries.
    ///
    /// # Errors
    ///
    /// Returns an error when writing fails or the host has not enabled this capability.
    fn write_stdout_raw(&mut self, _text: &str) -> Result<(), RunnerError> {
        Err(RunnerError::not_yet(
            Span::default(),
            "host write_stdout_raw (consolum.write_partial)",
        ))
    }

    /// Write bytes to stdout **without** appending a newline (`consolum.write_bytes`).
    ///
    /// Stdio preserves bytes and flushes. Buffer mode converts with lossy UTF-8 and appends to
    /// pending text; it does not preserve invalid byte sequences. The default refuses the call.
    ///
    /// # Errors
    ///
    /// Returns an error when the underlying write fails, or when the host does
    /// not expose a console.
    fn write_stdout_bytes(&mut self, _bytes: &[u8]) -> Result<(), RunnerError> {
        Err(RunnerError::not_yet(
            Span::default(),
            "host write_stdout_bytes (consolum.write_bytes)",
        ))
    }

    /// Read up to `len` bytes from stdin (`consolum.read_bytes`).
    ///
    /// Short reads (including EOF) return the bytes obtained. Both supplied hosts return an
    /// empty buffer for `len == 0`; the default still refuses the capability even for zero.
    /// Stdio performs one stream read, which may block and need not fill the requested length;
    /// buffer mode drains at most `len` entries from its separate byte queue.
    ///
    /// # Errors
    ///
    /// Returns an error when the underlying read fails, or when the host does
    /// not expose stdin.
    fn read_bytes(&mut self, _len: usize) -> Result<Vec<u8>, RunnerError> {
        Err(RunnerError::not_yet(
            Span::default(),
            "host read_bytes (consolum.read_bytes)",
        ))
    }

    /// Read all of stdin to EOF (`consolum.read`).
    ///
    /// Stdio returns verbatim UTF-8 text, including newlines, or `Ok(None)` for immediate EOF.
    /// Buffer mode drains its text queue, joins entries with `\n`, and adds a final newline;
    /// an empty queue is `None`. Byte input is independent in buffer mode, but shares the real
    /// stream in stdio mode. This can block until EOF on a real stream.
    ///
    /// # Errors
    ///
    /// Returns an error when the underlying read fails, or when the host does
    /// not expose stdin.
    fn read_all(&mut self) -> Result<Option<String>, RunnerError> {
        Err(RunnerError::not_yet(
            Span::default(),
            "host read_all (lege)",
        ))
    }

    /// Whether stdin is a TTY (`consolum.stdin_is_tty`).
    ///
    /// # Errors
    ///
    /// Returns an error when the host does not expose TTY probes.
    fn stdin_is_tty(&self) -> Result<bool, RunnerError> {
        Err(RunnerError::not_yet(
            Span::default(),
            "host stdin_is_tty (consolum.stdin_is_tty)",
        ))
    }

    /// Whether stdout is a TTY (`consolum.stdout_is_tty`).
    ///
    /// # Errors
    ///
    /// Returns an error when the host does not expose TTY probes.
    fn stdout_is_tty(&self) -> Result<bool, RunnerError> {
        Err(RunnerError::not_yet(
            Span::default(),
            "host stdout_is_tty (consolum.stdout_is_tty)",
        ))
    }

    /// Whether stderr is a TTY (`consolum.stderr_is_tty`).
    ///
    /// # Errors
    ///
    /// Returns an error when the host does not expose TTY probes.
    fn stderr_is_tty(&self) -> Result<bool, RunnerError> {
        Err(RunnerError::not_yet(
            Span::default(),
            "host stderr_is_tty (consolum.stderr_is_tty)",
        ))
    }

    /// Borrow script arguments forwarded after `faber run script.fab -- …`.
    /// An empty slice means no forwarded arguments; it does not include the executable name.
    ///
    /// # Errors
    ///
    /// Returns an error when the host does not expose process arguments.
    fn argumenta(&self) -> Result<&[String], RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "host argumenta"))
    }

    /// Read an environment variable (`processus.read_env`). Hosts that do not
    /// expose process env return `Err`. `Ok(None)` means the variable is not
    /// set; `Ok(Some(v))` returns the value. Stdio also maps non-Unicode values to `None`.
    ///
    /// # Errors
    ///
    /// Returns an error when the host does not expose environment access.
    fn env_get(&self, _name: &str) -> Result<Option<String>, RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "host env_get"))
    }

    /// Write an environment variable (`processus.write_env`).
    ///
    /// # Errors
    ///
    /// Returns an error when the host does not expose environment mutation.
    ///
    /// # Panics
    ///
    /// `StdioHost` delegates to `std::env::set_var`, which panics for empty names, names containing
    /// `=` or NUL, or values containing NUL. Its process-wide threading precondition is not
    /// enforced by this trait. `BufferHost` stores arbitrary strings without those checks.
    fn env_set(&mut self, _name: &str, _value: &str) -> Result<(), RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "host env_set"))
    }

    /// Current working directory (`processus.cwd`).
    /// Buffer mode returns the virtual string, empty by default. Stdio converts the real path
    /// lossily to text and falls back to `"."` if directory lookup fails.
    ///
    /// # Errors
    ///
    /// Returns an error when the host does not expose a filesystem.
    fn cwd(&self) -> Result<String, RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "host cwd"))
    }

    /// Change the current working directory (`processus.chdir`).
    /// Buffer mode replaces a virtual string without checking existence. Stdio changes process-wide
    /// state and returns an error if the real directory change fails.
    ///
    /// # Errors
    ///
    /// Returns an error when directory changes are unavailable or fail. `StdioHost` reports
    /// real directory-change failures; `BufferHost` accepts any path string.
    fn set_cwd(&mut self, _path: &str) -> Result<(), RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "host set_cwd"))
    }

    /// Process id (`processus.pid`); buffer mode uses `0` as a synthetic sentinel.
    ///
    /// # Errors
    ///
    /// Returns an error when the host refuses process-ID access. The synthetic buffered ID is
    /// a successful result, not an error or a claim that a real process has ID zero.
    fn pid(&self) -> Result<i64, RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "host pid"))
    }
}

/// Buffered direct I/O and virtual direct process state for tests and embedders.
///
/// Default queues/maps/strings are empty and `last_abort` is `None`. Direct environment/cwd methods
/// affect only these fields, and TTY probes are always false. This is not a security boundary:
/// `sermo_route` overrides cwd and seeded environment reads but otherwise serves native routes,
/// including unseeded environment reads from the real process. Constructors that install arguments
/// also update shared leaf state. Abort and exit panic rather than terminating the process.
#[derive(Debug, Default)]
pub struct BufferHost {
    /// Completed stdout scribes, without an automatically appended newline character.
    pub stdout_lines: Vec<String>,
    /// Stderr scribes, without combining pending stdout or adding newline characters.
    pub stderr_lines: Vec<String>,
    /// Incomplete stdout from `write_stdout_raw` not yet closed by a newline
    /// line writer (`nota` / `consolum.write_line`). Byte writes append lossy UTF-8 here too;
    /// embedded newlines do not split entries, and pending text remains visible at run end.
    pub pending_stdout: String,
    /// FIFO text input; `read_line` returns strings unchanged and `read_all` adds line separators.
    pub stdin_lines: VecDeque<String>,
    /// FIFO byte input for direct `read_bytes`, independent of text input and raw native routes.
    pub stdin_bytes: VecDeque<u8>,
    /// Forwarded script arguments returned by the direct host API, excluding an executable name.
    /// Direct field edits do not update the shared native argv installed by `with_argumenta`.
    pub argumenta: Vec<String>,
    /// Virtual direct environment; seeded entries also override raw `processus:lege` replies.
    pub env: FxHashMap<String, String>,
    /// Virtual cwd, empty by default; no path normalization or filesystem validation occurs.
    pub cwd: String,
    /// Last abort reason recorded before panicking; `None` means no abort has been recorded.
    pub last_abort: Option<String>,
}

impl BufferHost {
    /// Store forwarded arguments and install a clone in the shared native process-route state.
    /// An empty vector clears those forwarded arguments; this is not a purely local constructor.
    #[must_use]
    pub fn with_argumenta(argumenta: Vec<String>) -> Self {
        faber_leaf::process::install_argv(argumenta.clone());
        Self {
            argumenta,
            ..Self::default()
        }
    }

    /// Install an optional script path in the shared native process-route state.
    #[must_use]
    pub fn with_script_path(self, script_path: Option<String>) -> Self {
        faber_leaf::process::install_script_path(script_path);
        self
    }

    /// Seed or replace a virtual environment entry, including the raw route's seeded-name override.
    /// Names and values are stored verbatim, with no validation or real environment mutation.
    #[must_use]
    pub fn with_env(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(name.into(), value.into());
        self
    }

    /// Replace the virtual cwd used by both direct lookup and the raw cwd route.
    /// An empty string is accepted; no normalization, directory change or existence check runs.
    #[must_use]
    pub fn with_cwd(mut self, cwd: impl Into<String>) -> Self {
        self.cwd = cwd.into();
        self
    }

    /// Replace the text-input queue in iteration order; seeded strings should omit terminators.
    /// Empty input means immediate text EOF and leaves the independent byte queue untouched.
    #[must_use]
    pub fn with_stdin_lines(mut self, lines: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.stdin_lines = lines.into_iter().map(Into::into).collect();
        self
    }

    /// Replace the direct byte-input queue; empty input means immediate byte EOF.
    /// Does not alter text input or input consumed through raw native routes.
    #[must_use]
    pub fn with_stdin_bytes(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.stdin_bytes = bytes.into().into();
        self
    }
}

/// The environment name of a `processus:lege` opener: one plain string
/// argument, passed either bare or as a one-element list.
fn process_env_name(opener: &Value) -> Option<String> {
    match opener {
        Value::Str(name) => Some(name.to_string()),
        Value::Array(items) => match items.borrow().as_slice() {
            [Value::Str(name)] => Some(name.to_string()),
            _ => None,
        },
        _ => None,
    }
}

impl Host for BufferHost {
    fn sermo_route(
        &mut self,
        route: &str,
        opener: &Value,
        span: Span,
    ) -> Option<Result<Vec<Value>, Value>> {
        let normalized = faber_leaf::normalize_route(route);
        // The raw cwd route must observe the same virtual state as the direct API, rather than
        // leaking the ambient process directory into buffered-host observations.
        if normalized == "processus:sedes" {
            return Some(Ok(vec![Value::Str(self.cwd.clone().into())]));
        }
        // A seeded environment name must agree between direct and raw access without changing
        // the real process environment. Preserve the leaf's {present, value} reply shape for
        // library consumers. Unseeded reads deliberately fall through to the native leaf, so
        // this override does not isolate the host from the ambient environment.
        if normalized == "processus:lege"
            && let Some(name) = process_env_name(opener)
            && let Some(value) = self.env.get(&name)
        {
            let mut record = FxHashMap::default();
            record.insert(MapKey::Str("present".to_owned()), Value::Bool(true));
            record.insert(
                MapKey::Str("value".to_owned()),
                Value::Str(value.clone().into()),
            );
            return Some(Ok(vec![Value::Map(Rc::new(RefCell::new(record)))]));
        }
        super::routes::serve_route(self, route, opener, span)
    }

    fn scribe(&mut self, stderr: bool, text: &str) -> Result<(), RunnerError> {
        if stderr {
            self.stderr_lines.push(text.to_owned());
        } else {
            let mut line = std::mem::take(&mut self.pending_stdout);
            line.push_str(text);
            self.stdout_lines.push(line);
        }
        Ok(())
    }

    fn write_stdout_raw(&mut self, text: &str) -> Result<(), RunnerError> {
        self.pending_stdout.push_str(text);
        Ok(())
    }

    // Buffer output is textual: invalid UTF-8 is replaced, not preserved as raw byte patterns.
    // Partial output stays pending until a stdout scribe; embedded newlines do not split entries.
    fn write_stdout_bytes(&mut self, bytes: &[u8]) -> Result<(), RunnerError> {
        self.pending_stdout
            .push_str(&String::from_utf8_lossy(bytes));
        Ok(())
    }

    fn read_line(&mut self) -> Result<Option<String>, RunnerError> {
        Ok(self.stdin_lines.pop_front())
    }

    fn read_all(&mut self) -> Result<Option<String>, RunnerError> {
        if self.stdin_lines.is_empty() {
            return Ok(None);
        }
        // WHY: each seeded line models a terminated line, so rejoining with
        // `\n` and a trailing terminator reproduces the verbatim fixture
        // bytes `read all of stdin to EOF` promises.
        let lines: Vec<String> = self.stdin_lines.drain(..).collect();
        Ok(Some(lines.join("\n") + "\n"))
    }

    fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>, RunnerError> {
        let n = len.min(self.stdin_bytes.len());
        Ok(self.stdin_bytes.drain(..n).collect())
    }

    fn stdin_is_tty(&self) -> Result<bool, RunnerError> {
        Ok(false)
    }

    fn stdout_is_tty(&self) -> Result<bool, RunnerError> {
        Ok(false)
    }

    fn stderr_is_tty(&self) -> Result<bool, RunnerError> {
        Ok(false)
    }

    fn abort(&mut self, reason: &str) -> ! {
        self.last_abort = Some(reason.to_owned());
        panic!("runner abort: {reason}");
    }

    fn provider(&mut self, _provider: &MirProvider) -> Result<Value, RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "provider"))
    }

    fn exit(&mut self, code: i32) -> ! {
        panic!("runner exit: {code}");
    }

    fn argumenta(&self) -> Result<&[String], RunnerError> {
        Ok(&self.argumenta)
    }

    fn env_get(&self, name: &str) -> Result<Option<String>, RunnerError> {
        Ok(self.env.get(name).cloned())
    }

    fn env_set(&mut self, name: &str, value: &str) -> Result<(), RunnerError> {
        self.env.insert(name.to_owned(), value.to_owned());
        Ok(())
    }

    fn cwd(&self) -> Result<String, RunnerError> {
        Ok(self.cwd.clone())
    }

    fn set_cwd(&mut self, path: &str) -> Result<(), RunnerError> {
        self.cwd = path.to_string();
        Ok(())
    }

    fn pid(&self) -> Result<i64, RunnerError> {
        Ok(0)
    }
}

/// Real stream and process host, with no capability sandbox or output capture.
///
/// Diagnostics append newlines; raw stdout methods flush immediately. Text input requires UTF-8,
/// while byte reads preserve bytes. Raw routes reach native leaves, environment/cwd mutations are
/// process-wide, and abort/exit terminate without Rust unwinding. Providers remain unsupported.
/// `Default` leaves forwarded arguments empty without installing shared route arguments.
#[derive(Debug, Default)]
pub struct StdioHost {
    /// Forwarded script arguments, excluding the executable name; direct mutation does not update
    /// the shared leaf argv installed by `with_argumenta`.
    pub argumenta: Vec<String>,
}

impl StdioHost {
    /// Store forwarded arguments and install a clone in the shared native process-route state.
    /// An empty vector clears those forwarded arguments; this is not a purely local constructor.
    #[must_use]
    pub fn with_argumenta(argumenta: Vec<String>) -> Self {
        faber_leaf::process::install_argv(argumenta.clone());
        Self { argumenta }
    }

    /// Install an optional script path in the shared native process-route state.
    #[must_use]
    pub fn with_script_path(self, script_path: Option<String>) -> Self {
        faber_leaf::process::install_script_path(script_path);
        self
    }
}

impl Host for StdioHost {
    fn sermo_route(
        &mut self,
        route: &str,
        opener: &Value,
        span: Span,
    ) -> Option<Result<Vec<Value>, Value>> {
        super::routes::serve_route(self, route, opener, span)
    }

    fn scribe(&mut self, stderr: bool, text: &str) -> Result<(), RunnerError> {
        let target: &mut dyn Write = if stderr {
            &mut io::stderr()
        } else {
            &mut io::stdout()
        };
        writeln!(target, "{text}").map_err(|error| io_error(&error))
    }

    fn write_stdout_raw(&mut self, text: &str) -> Result<(), RunnerError> {
        let mut out = io::stdout();
        write!(out, "{text}").map_err(|error| io_error(&error))?;
        out.flush().map_err(|error| io_error(&error))
    }

    fn write_stdout_bytes(&mut self, bytes: &[u8]) -> Result<(), RunnerError> {
        let mut out = io::stdout();
        out.write_all(bytes).map_err(|error| io_error(&error))?;
        out.flush().map_err(|error| io_error(&error))
    }

    fn read_line(&mut self) -> Result<Option<String>, RunnerError> {
        let mut line = String::new();
        let read = io::stdin()
            .lock()
            .read_line(&mut line)
            .map_err(|error| io_error(&error))?;
        if read == 0 {
            return Ok(None);
        }
        while line.ends_with('\n') || line.ends_with('\r') {
            line.pop();
        }
        Ok(Some(line))
    }

    fn read_all(&mut self) -> Result<Option<String>, RunnerError> {
        let mut buf = String::new();
        io::stdin()
            .lock()
            .read_to_string(&mut buf)
            .map_err(|error| io_error(&error))?;
        if buf.is_empty() {
            Ok(None)
        } else {
            Ok(Some(buf))
        }
    }

    fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>, RunnerError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut buffer = vec![0_u8; len];
        let read = io::stdin()
            .lock()
            .read(&mut buffer)
            .map_err(|error| io_error(&error))?;
        buffer.truncate(read);
        Ok(buffer)
    }

    fn stdin_is_tty(&self) -> Result<bool, RunnerError> {
        Ok(io::stdin().is_terminal())
    }

    fn stdout_is_tty(&self) -> Result<bool, RunnerError> {
        Ok(io::stdout().is_terminal())
    }

    fn stderr_is_tty(&self) -> Result<bool, RunnerError> {
        Ok(io::stderr().is_terminal())
    }

    fn abort(&mut self, reason: &str) -> ! {
        let _ = writeln!(io::stderr(), "abort: {reason}");
        std::process::exit(radix_runtime_contract::trap::abort_exit_status(reason));
    }

    fn provider(&mut self, _provider: &MirProvider) -> Result<Value, RunnerError> {
        Err(RunnerError::not_yet(Span::default(), "provider"))
    }

    fn exit(&mut self, code: i32) -> ! {
        std::process::exit(code);
    }

    fn argumenta(&self) -> Result<&[String], RunnerError> {
        Ok(&self.argumenta)
    }

    fn env_get(&self, name: &str) -> Result<Option<String>, RunnerError> {
        // The direct API conflates an unset name with a non-Unicode value; raw route replies
        // have their own leaf conversion and failure contract.
        Ok(std::env::var(name).ok())
    }

    fn env_set(&mut self, name: &str, value: &str) -> Result<(), RunnerError> {
        // SAFETY: on platforms requiring it, set_var needs the caller to exclude concurrent
        // environment reads/writes, including ones in native libraries. That exclusion is not
        // verified here: a mutable host reference does not serialize the process environment.
        // Invalid names/values retain std's panic behavior rather than becoming RunnerError.
        #[allow(unused_unsafe)]
        unsafe {
            std::env::set_var(name, value);
        }
        Ok(())
    }

    fn cwd(&self) -> Result<String, RunnerError> {
        Ok(std::env::current_dir().map_or_else(
            |_| ".".to_owned(),
            |path| path.to_string_lossy().into_owned(),
        ))
    }

    fn set_cwd(&mut self, path: &str) -> Result<(), RunnerError> {
        std::env::set_current_dir(path).map_err(|err| {
            RunnerError::internal(Span::default(), format!("processus.chdir failed: {err}"))
        })
    }

    fn pid(&self) -> Result<i64, RunnerError> {
        Ok(i64::from(std::process::id()))
    }
}

#[cfg(test)]
#[path = "host_test.rs"]
mod scribe_test;
