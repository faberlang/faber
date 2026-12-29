//! Shared invocation boundary for faber_run and faber_test.
use crate::workspace_tools::{DEFAULT_SCRUB_ENV_VARS, primary_root};
use radix_mcp::WorkspaceRoots;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_STREAM_BYTES: usize = 2 * 1024 * 1024;
const DRAIN_GRACE: Duration = Duration::from_millis(200);

/// Configuration shared by plugins that invoke a trusted Faber CLI.
#[derive(Clone, Debug)]
pub struct CliToolConfig {
    /// Executable selected by the embedding host, never by tool arguments.
    pub faber_bin: PathBuf,
    pub roots: WorkspaceRoots,
    pub library_home: Option<PathBuf>,
    pub diagnostics_locale: Option<String>,
    /// Wall-clock limit per invocation.
    pub timeout: Duration,
    pub scrub_env_vars: Vec<String>,
}

impl CliToolConfig {
    #[must_use]
    pub fn new(faber_bin: PathBuf, roots: WorkspaceRoots) -> Self {
        Self {
            faber_bin,
            roots,
            library_home: None,
            diagnostics_locale: None,
            timeout: DEFAULT_TIMEOUT,
            scrub_env_vars: DEFAULT_SCRUB_ENV_VARS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }
    }
    pub fn scrub_env_var(&mut self, name: impl Into<String>) {
        let name = name.into();
        if !name.is_empty() && !self.scrub_env_vars.contains(&name) {
            self.scrub_env_vars.push(name);
        }
    }

    pub(crate) fn command(&self, subcommand: &str) -> Result<Command, String> {
        let mut cmd = Command::new(&self.faber_bin);
        cmd.arg(subcommand)
            .current_dir(primary_root(&self.roots)?)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for key in &self.scrub_env_vars {
            cmd.env_remove(key);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        Ok(cmd)
    }

    pub(crate) fn execute(&self, mut cmd: Command) -> Result<Captured, String> {
        let deadline = Instant::now()
            .checked_add(self.timeout)
            .ok_or("invalid CLI timeout")?;
        let mut child = cmd
            .spawn()
            .map_err(|err| format!("failed to launch Faber: {err}"))?;
        let stdout = child.stdout.take().map(drain);
        let stderr = child.stderr.take().map(drain);
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) if Instant::now() >= deadline => {
                    terminate(&mut child);
                    break None;
                }
                Ok(None) => thread::sleep(Duration::from_millis(10)),
                Err(err) => {
                    terminate(&mut child);
                    return Err(format!("failed waiting for Faber: {err}"));
                }
            }
        };
        // A descendant can inherit either pipe. Never join an unbounded reader.
        let until = Instant::now() + DRAIN_GRACE;
        Ok(Captured {
            status,
            stdout: collect(stdout, until)?,
            stderr: collect(stderr, until)?,
        })
    }
}

fn terminate(child: &mut Child) {
    #[cfg(unix)]
    if let Ok(pid) = i32::try_from(child.id())
        && pid > 0
    {
        // SAFETY: the unreaped child leads its own group (process_group(0)).
        // A negative PID signals that group, with no Rust memory involved.
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
    }
    drop(child.kill());
    drop(child.wait());
}

pub(crate) struct Captured {
    pub status: Option<ExitStatus>,
    pub stdout: Stream,
    pub stderr: Stream,
}
pub(crate) struct Stream {
    pub text: String,
    pub truncated: bool,
}

fn drain(mut input: impl Read + Send + 'static) -> Receiver<io::Result<Stream>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = input
            .by_ref()
            .take((MAX_STREAM_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .and_then(|size| {
                // Keep consuming after the cap so the program can complete normally.
                let truncated = size > MAX_STREAM_BYTES;
                if truncated {
                    bytes.truncate(MAX_STREAM_BYTES);
                    io::copy(&mut input, &mut io::sink())?;
                }
                Ok(Stream {
                    text: String::from_utf8_lossy(&bytes).into_owned(),
                    truncated,
                })
            });
        drop(tx.send(result));
    });
    rx
}
fn collect(reader: Option<Receiver<io::Result<Stream>>>, until: Instant) -> Result<Stream, String> {
    match reader
        .ok_or("missing Faber output pipe")?
        .recv_timeout(until.saturating_duration_since(Instant::now()))
    {
        Ok(result) => result.map_err(|err| format!("unable to read Faber output: {err}")),
        Err(mpsc::RecvTimeoutError::Timeout) => Ok(Stream {
            text: String::new(),
            truncated: true,
        }),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err("Faber output reader failed".into()),
    }
}
