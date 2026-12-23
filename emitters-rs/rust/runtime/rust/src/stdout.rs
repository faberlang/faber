//! Block-buffered output helpers for generated Faber programs.
//!
//! Generated print operations share one process-wide stdout buffer. Explicit
//! flushes are used at program boundaries and before stderr or interactive
//! input, since process exits do not drop static values.

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::{Mutex, MutexGuard, OnceLock};

#[cfg(unix)]
fn new_writer() -> BufWriter<File> {
    use std::os::fd::AsFd;

    let file = io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .map(File::from)
        .unwrap_or_else(|error| panic!("failed to duplicate stdout: {error}"));
    BufWriter::new(file)
}

#[cfg(windows)]
fn new_writer() -> BufWriter<File> {
    use std::os::windows::io::AsHandle;

    let file = io::stdout()
        .as_handle()
        .try_clone_to_owned()
        .map(File::from)
        .unwrap_or_else(|error| panic!("failed to duplicate stdout: {error}"));
    BufWriter::new(file)
}

static STDOUT: OnceLock<Mutex<BufWriter<File>>> = OnceLock::new();

fn writer() -> MutexGuard<'static, BufWriter<File>> {
    STDOUT
        .get_or_init(|| Mutex::new(new_writer()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Write formatted bytes to the shared buffered stdout without a newline.
pub fn print(arguments: fmt::Arguments<'_>) {
    if crate::in_process::try_write_stdout_fmt(arguments, false) {
        return;
    }
    if let Err(error) = writer().write_fmt(arguments) {
        panic!("failed printing to stdout: {error}");
    }
}

/// Write formatted bytes and a newline to the shared buffered stdout.
pub fn println(arguments: fmt::Arguments<'_>) {
    if crate::in_process::try_write_stdout_fmt(arguments, true) {
        return;
    }
    let mut output = writer();
    if let Err(error) = output
        .write_fmt(arguments)
        .and_then(|()| output.write_all(b"\n"))
    {
        panic!("failed printing to stdout: {error}");
    }
}

/// Flush buffered stdout, returning any I/O error to the caller.
pub fn flush() -> io::Result<()> {
    if crate::in_process::is_active() {
        return Ok(());
    }
    writer().flush()
}

/// Write raw text bytes to stdout without a newline. A console sink reports
/// success only once the bytes reach the descriptor, so a deferred buffer
/// failure cannot be discovered after the program has continued.
pub fn write_raw(text: &str) -> io::Result<()> {
    if crate::in_process::try_write_stdout_bytes(text.as_bytes()) {
        return Ok(());
    }
    let mut output = writer();
    output.write_all(text.as_bytes())?;
    output.flush()
}

/// Write raw text bytes to stderr without a newline, first flushing stdout
/// to preserve stream order (the console `err` sink write), returning any
/// I/O error to the caller.
pub fn ewrite_raw(text: &str) -> io::Result<()> {
    if crate::in_process::try_write_stderr_bytes(text.as_bytes()) {
        return Ok(());
    }
    let mut stdout = writer();
    let _ = stdout.flush();
    io::stderr().lock().write_all(text.as_bytes())
}

/// Write formatted bytes to stderr, first flushing stdout to preserve stream order.
pub fn eprint(arguments: fmt::Arguments<'_>) {
    if crate::in_process::try_write_stderr_fmt(arguments, false) {
        return;
    }
    let mut stdout = writer();
    let _ = stdout.flush();
    if let Err(error) = io::stderr().lock().write_fmt(arguments) {
        panic!("failed printing to stderr: {error}");
    }
}

/// Write formatted bytes and a newline to stderr, first flushing stdout.
pub fn eprintln(arguments: fmt::Arguments<'_>) {
    if crate::in_process::try_write_stderr_fmt(arguments, true) {
        return;
    }
    let mut stdout = writer();
    let _ = stdout.flush();
    let mut output = io::stderr().lock();
    if let Err(error) = output
        .write_fmt(arguments)
        .and_then(|()| output.write_all(b"\n"))
    {
        panic!("failed printing to stderr: {error}");
    }
}

/// Scope guard used by generated `main` to flush on normal return and unwind.
pub struct FlushOnDrop;

impl Drop for FlushOnDrop {
    fn drop(&mut self) {
        let _ = flush();
    }
}
