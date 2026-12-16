//! Terminal progress bar for `faber update` archive downloads.
//!
//! Renders a single updating `  progress: ...` line underneath `  download: ...` when stdout is an
//! interactive terminal (and `TERM != "dumb"`). Non-interactive outputs (pipes, logs, tests) emit
//! nothing so machine-read or captured output stays clean.

use std::io::{self, IsTerminal, Write};
use std::time::{Duration, Instant};

/// Number of inner cells rendered inside `[...]`.
const BAR_WIDTH: usize = 24;
/// Width of the moving pulse inside an indeterminate bar when `Content-Length` is absent.
const PULSE_WIDTH: usize = 4;
/// Minimum interval between intermediate terminal redraws.
const REDRAW_INTERVAL: Duration = Duration::from_millis(50);
/// Minimum elapsed transfer time before displaying throughput to avoid initial burst spikes.
const MIN_RATE_ELAPSED: Duration = Duration::from_millis(50);
/// Minimum elapsed transfer time before estimating remaining time.
const MIN_ETA_ELAPSED: Duration = Duration::from_millis(200);

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;

/// Live single-line download progress renderer aligned with `faber update` status labels.
pub(crate) struct DownloadProgress<W: Write> {
    writer: W,
    interactive: bool,
    started_at: Instant,
    transfer_started_at: Option<Instant>,
    last_draw: Instant,
    last_line_len: usize,
    last_total: Option<u64>,
    pulse_step: usize,
    wrote_line: bool,
    saw_data: bool,
    rendered_data: bool,
    finished: bool,
}

impl DownloadProgress<io::Stdout> {
    /// Create a progress renderer targeting stdout, active only on interactive non-dumb terminals.
    pub(crate) fn stdout() -> Self {
        let interactive =
            io::stdout().is_terminal() && std::env::var("TERM").ok().as_deref() != Some("dumb");
        Self::new(io::stdout(), interactive, Instant::now())
    }
}

impl<W: Write> DownloadProgress<W> {
    /// Create a progress renderer writing to `writer` with explicit interactivity and start time.
    pub(crate) fn new(writer: W, interactive: bool, start: Instant) -> Self {
        Self {
            writer,
            interactive,
            started_at: start,
            transfer_started_at: None,
            last_draw: start,
            last_line_len: 0,
            last_total: None,
            pulse_step: 0,
            wrote_line: false,
            saw_data: false,
            rendered_data: false,
            finished: false,
        }
    }

    /// Print the initial `  progress: connecting...` line before the first HTTP bytes arrive.
    pub(crate) fn start_connecting(&mut self) {
        if !self.interactive {
            return;
        }
        self.redraw_line("  progress: connecting...");
    }

    /// Record transfer progress using the current wall-clock time.
    pub(crate) fn update(&mut self, received: u64, total: Option<u64>) {
        self.update_at(received, total, Instant::now());
    }

    /// Record transfer progress at an explicit instant (used by deterministic tests).
    pub(crate) fn update_at(&mut self, received: u64, total: Option<u64>, now: Instant) {
        if self.transfer_started_at.is_none() {
            self.transfer_started_at = Some(now);
        }
        self.saw_data = true;
        self.last_total = total.filter(|&size| size > 0);
        if !self.interactive {
            return;
        }
        let reached_total = self.last_total.is_some_and(|size| received >= size);
        let due = !self.rendered_data
            || reached_total
            || now.saturating_duration_since(self.last_draw) >= REDRAW_INTERVAL;
        if !due {
            return;
        }
        let elapsed =
            now.saturating_duration_since(self.transfer_started_at.unwrap_or(self.started_at));
        let line = format_progress_line(received, self.last_total, elapsed, false, self.pulse_step);
        self.pulse_step = self.pulse_step.wrapping_add(1);
        self.rendered_data = true;
        self.last_draw = now;
        self.redraw_line(&line);
    }

    /// Render the final 100% progress line and terminate it with a newline.
    pub(crate) fn finish(self, final_bytes: u64) {
        self.finish_at(final_bytes, Instant::now());
    }

    /// Render the final 100% progress line at an explicit instant (used by deterministic tests).
    pub(crate) fn finish_at(mut self, final_bytes: u64, now: Instant) {
        self.finished = true;
        if !self.interactive {
            return;
        }
        let elapsed =
            now.saturating_duration_since(self.transfer_started_at.unwrap_or(self.started_at));
        let line =
            format_progress_line(final_bytes, self.last_total, elapsed, true, self.pulse_step);
        self.redraw_line(&line);
        drop(self.writer.write_all(b"\n"));
        drop(self.writer.flush());
    }

    /// Borrow the underlying writer (used by unit tests to inspect rendered output).
    #[cfg(test)]
    pub(crate) fn writer(&self) -> &W {
        &self.writer
    }

    /// Overwrite the current terminal line in place, padding with spaces to erase any longer tail.
    fn redraw_line(&mut self, line: &str) {
        let padding = self.last_line_len.saturating_sub(line.len());
        if self.wrote_line {
            drop(self.writer.write_all(b"\r"));
        }
        drop(self.writer.write_all(line.as_bytes()));
        if padding > 0 {
            let spaces = " ".repeat(padding);
            drop(self.writer.write_all(spaces.as_bytes()));
        }
        drop(self.writer.flush());
        self.last_line_len = line.len();
        self.wrote_line = true;
    }
}

impl<W: Write> Drop for DownloadProgress<W> {
    fn drop(&mut self) {
        if !self.interactive || self.finished || !self.wrote_line {
            return;
        }
        if self.saw_data {
            drop(self.writer.write_all(b"\n"));
        } else {
            let clear = format!("\r{}\r", " ".repeat(self.last_line_len));
            drop(self.writer.write_all(clear.as_bytes()));
        }
        drop(self.writer.flush());
    }
}

/// Format a single `  progress: ...` line (ASCII only, no leading `\r` or trailing `\n`).
pub(crate) fn format_progress_line(
    received: u64,
    total: Option<u64>,
    elapsed: Duration,
    finished: bool,
    pulse_step: usize,
) -> String {
    let mut out = String::from("  progress: ");
    match total.filter(|&size| size > 0) {
        Some(total_bytes) => {
            let shown = if finished {
                total_bytes
            } else {
                received.min(total_bytes)
            };
            let pct = if finished {
                100
            } else {
                u64::try_from((u128::from(shown) * 100) / u128::from(total_bytes))
                    .unwrap_or(100)
                    .min(100)
            };
            let bar = format_determinate_bar(shown, total_bytes, finished);
            out.push_str(&format!("[{bar}] {pct:>3}%  "));
            out.push_str(&format_byte_pair(shown, total_bytes));
            append_rate_and_timing(&mut out, shown, Some(total_bytes), elapsed, finished);
        }
        None => {
            if finished {
                let bar = "=".repeat(BAR_WIDTH);
                out.push_str(&format!("[{bar}] 100%  "));
            } else {
                let bar = format_indeterminate_bar(pulse_step);
                out.push_str(&format!("[{bar}]  "));
            }
            out.push_str(&format_bytes(received));
            append_rate_and_timing(&mut out, received, None, elapsed, finished);
        }
    }
    out
}

/// Render a fixed-width bar (`=`, optional `>`, and spaces) for a known total size.
fn format_determinate_bar(received: u64, total: u64, finished: bool) -> String {
    if finished || received >= total {
        return "=".repeat(BAR_WIDTH);
    }
    if received == 0 {
        return " ".repeat(BAR_WIDTH);
    }
    let filled = usize::try_from((u128::from(received) * (BAR_WIDTH as u128)) / u128::from(total))
        .unwrap_or(BAR_WIDTH - 1)
        .min(BAR_WIDTH - 1);
    let empty = BAR_WIDTH - filled - 1;
    format!("{}>{}", "=".repeat(filled), " ".repeat(empty))
}

/// Render a fixed-width bouncing pulse bar when the total download size is unknown.
fn format_indeterminate_bar(step: usize) -> String {
    let span = BAR_WIDTH - PULSE_WIDTH;
    let cycle = span * 2;
    let phase = step % cycle;
    let offset = if phase <= span { phase } else { cycle - phase };
    let right = span - offset;
    format!(
        "{}{}{}",
        " ".repeat(offset),
        "=".repeat(PULSE_WIDTH),
        " ".repeat(right)
    )
}

/// Append throughput and either ETA (in progress) or elapsed duration (finished).
fn append_rate_and_timing(
    out: &mut String,
    received: u64,
    total: Option<u64>,
    elapsed: Duration,
    finished: bool,
) {
    let rate = bytes_per_second(received, elapsed);
    if let Some(bps) = rate {
        out.push_str("  ");
        out.push_str(&format_bytes(bps));
        out.push_str("/s");
    }
    if finished {
        if elapsed >= MIN_RATE_ELAPSED {
            out.push_str("  ");
            out.push_str(&format_elapsed(elapsed));
        }
    } else if let (Some(total_bytes), Some(bps)) = (total, rate)
        && elapsed >= MIN_ETA_ELAPSED
        && received < total_bytes
        && bps > 0
    {
        let remaining = total_bytes - received;
        let eta_secs =
            u64::try_from((u128::from(remaining) + u128::from(bps) / 2) / u128::from(bps))
                .unwrap_or(u64::MAX);
        out.push_str("  eta ");
        out.push_str(&format_eta(eta_secs));
    }
}

/// Compute average throughput in bytes/sec once enough elapsed time has accumulated.
fn bytes_per_second(received: u64, elapsed: Duration) -> Option<u64> {
    if received == 0 || elapsed < MIN_RATE_ELAPSED {
        return None;
    }
    let millis = elapsed.as_millis();
    if millis == 0 {
        return None;
    }
    let bps = (u128::from(received) * 1000) / millis;
    u64::try_from(bps).ok().filter(|&rate| rate > 0)
}

/// Format a `received / total` byte pair using one shared unit derived from `total`.
pub(crate) fn format_byte_pair(received: u64, total: u64) -> String {
    if total < KIB {
        format!("{received} / {total} B")
    } else if total < MIB {
        format!(
            "{} / {} KiB",
            format_one_decimal(received, KIB),
            format_one_decimal(total, KIB)
        )
    } else if total < GIB {
        format!(
            "{} / {} MiB",
            format_one_decimal(received, MIB),
            format_one_decimal(total, MIB)
        )
    } else {
        format!(
            "{} / {} GiB",
            format_two_decimals(received, GIB),
            format_two_decimals(total, GIB)
        )
    }
}

/// Format a single byte count in human-readable IEC binary units (`B`, `KiB`, `MiB`, `GiB`).
pub(crate) fn format_bytes(bytes: u64) -> String {
    if bytes < KIB {
        format!("{bytes} B")
    } else if bytes < MIB {
        format!("{} KiB", format_one_decimal(bytes, KIB))
    } else if bytes < GIB {
        format!("{} MiB", format_one_decimal(bytes, MIB))
    } else {
        format!("{} GiB", format_two_decimals(bytes, GIB))
    }
}

/// Format `value / unit` rounded to one decimal place without floating-point casts.
fn format_one_decimal(value: u64, unit: u64) -> String {
    let tenths = (u128::from(value) * 10 + u128::from(unit) / 2) / u128::from(unit);
    format!("{}.{}", tenths / 10, tenths % 10)
}

/// Format `value / unit` rounded to two decimal places without floating-point casts.
fn format_two_decimals(value: u64, unit: u64) -> String {
    let hundredths = (u128::from(value) * 100 + u128::from(unit) / 2) / u128::from(unit);
    format!("{}.{:02}", hundredths / 100, hundredths % 100)
}

/// Format an estimated remaining duration (`<1s`, `4s`, `1m05s`, `1h02m`).
fn format_eta(seconds: u64) -> String {
    if seconds == 0 {
        "<1s".to_owned()
    } else if seconds < 60 {
        format!("{seconds}s")
    } else if seconds < 3600 {
        format!("{}m{:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{}h{:02}m", seconds / 3600, (seconds % 3600) / 60)
    }
}

/// Format a completed download's elapsed duration (`1.5s`, `23s`, `1m05s`).
fn format_elapsed(elapsed: Duration) -> String {
    let millis = elapsed.as_millis();
    if millis < 10_000 {
        let tenths = (millis + 50) / 100;
        format!("{}.{}s", tenths / 10, tenths % 10)
    } else {
        format_eta(elapsed.as_secs())
    }
}
