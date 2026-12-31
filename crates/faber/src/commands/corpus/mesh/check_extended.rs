//! FCH1 extended-language check-tier worker (`fortran`, `haskell`, `odin`, `pascal`, `cobol`, `sexp`).
//!
//! Probes host toolchains once at construction without reading tool-specific environment
//! variables and advertises only capabilities available on this host. `haskell` (`ghci`) and
//! `sexp` (`racket`) run inside persistent sentinel-framed REPL sessions that auto-restart on
//! crash or timeout; `fortran`, `odin`, `pascal`, `cobol`, and the `ghc` fallback run inside
//! per-job [`tempfile::TempDir`]s via the shared `check_gpu_ir_pool` runner on Unix.

#[cfg(test)]
#[path = "check_extended_test.rs"]
mod check_extended_test;

use super::check_extended_session::{
    OneshotOutcome, SessionOutcome, SessionSlot, SessionSpec, resolve_tool, run_oneshot,
    stage_files,
};
use super::check_gpu_ir_pool::format_failure_diag;
use super::protocol::{
    MAX_WIRE_PAYLOAD_BYTES, TargetCapability, TargetJobRequest, TargetJobResponse, Tier,
};
use super::target_worker::{
    TargetChecker, error_response, ok_response, refusal_response, timeout_response,
};
use super::target_worker_pool::elapsed_ms;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const GHCI_READY: &str = "__FCH1_EXT_GHCI_READY__";
const GHCI_PREFIX: &str = "__FCH1_EXT_HS_";
const RACKET_PREFIX: &str = "__FCH1_EXT_RKT_";

/// Matches `standard_targets.rs` `sexp_recipe` expansion semantics without executing top-level code.
const RACKET_REPL_SCRIPT: &str = "(define (check-one p) (with-handlers ([exn:fail? (lambda (e) (eprintf \"~a\\n\" (exn-message e)) (flush-output (current-error-port)) #f)]) (let-values ([(dir _ __) (split-path p)]) (parameterize ([current-namespace (make-base-namespace)] [read-accept-reader #t] [read-accept-lang #t] [current-output-port (open-output-string)] [current-load-relative-directory (if (path? dir) dir (current-directory))]) (call-with-input-file* p (lambda (in) (port-count-lines! in) (let loop () (let ([stx (read-syntax p in)]) (unless (eof-object? stx) (expand stx) (loop)))))) #t)))) (let loop () (let ([line (read-line (current-input-port) 'any)]) (unless (eof-object? line) (let* ([sep (let f ([i 0]) (cond [(= i (string-length line)) #f] [(char=? (string-ref line i) #\\tab) i] [else (f (+ i 1))]))] [tok (if sep (substring line 0 sep) \"\")] [path (if sep (substring line (+ sep 1)) line)] [ok (check-one path)]) (eprintf \"~a\\n\" tok) (flush-output (current-error-port)) (printf \"~a\\n~a\\n\" (if ok \"OK\" \"ERR\") tok) (flush-output (current-output-port)) (loop)))))";

/// Optional per-tool overrides for deterministic testing without mutating `PATH`.
#[derive(Clone, Debug, Default)]
pub(super) struct ToolOverrides {
    pub(super) ghci: Option<Option<PathBuf>>,
    pub(super) ghc: Option<Option<PathBuf>>,
    pub(super) racket: Option<Option<PathBuf>>,
    pub(super) gfortran: Option<Option<PathBuf>>,
    pub(super) flang_new: Option<Option<PathBuf>>,
    pub(super) odin: Option<Option<PathBuf>>,
    pub(super) fpc: Option<Option<PathBuf>>,
    pub(super) cobc: Option<Option<PathBuf>>,
}

struct OneshotTool {
    label: &'static str,
    bin: PathBuf,
    prefix: &'static [&'static str],
    suffix: &'static [&'static str],
    use_parent_dir: bool,
}

impl OneshotTool {
    fn argv(&self, entry: &Path) -> Result<Vec<String>, String> {
        let tgt = if self.use_parent_dir {
            entry
                .parent()
                .ok_or_else(|| "staged entry has no parent dir".to_owned())?
        } else {
            entry
        };
        let mut argv = Vec::with_capacity(self.prefix.len() + self.suffix.len() + 2);
        argv.push(self.bin.to_string_lossy().into_owned());
        argv.extend(self.prefix.iter().map(|s| (*s).to_owned()));
        argv.push(tgt.to_string_lossy().into_owned());
        argv.extend(self.suffix.iter().map(|s| (*s).to_owned()));
        Ok(argv)
    }
}

enum HaskellBackend {
    Ghci(SessionSlot),
    Ghc(OneshotTool),
}

/// [`TargetChecker`] for `fortran`, `haskell`, `odin`, `pascal`, `cobol`, and `sexp` check jobs.
pub(super) struct ExtendedLanguageChecker {
    haskell: Option<HaskellBackend>,
    sexp: Option<SessionSlot>,
    fortran: Option<OneshotTool>,
    odin: Option<OneshotTool>,
    pascal: Option<OneshotTool>,
    cobol: Option<OneshotTool>,
}

fn tool(
    ov: Option<&Option<PathBuf>>,
    name: &'static str,
    prefix: &'static [&'static str],
    suffix: &'static [&'static str],
    use_parent_dir: bool,
) -> Option<OneshotTool> {
    resolve_tool(ov, name).map(|bin| OneshotTool {
        label: name,
        bin,
        prefix,
        suffix,
        use_parent_dir,
    })
}

impl ExtendedLanguageChecker {
    /// Probe host toolchains on `PATH` once at startup.
    #[must_use]
    pub(super) fn probe() -> Self {
        Self::probe_with_overrides(&ToolOverrides::default())
    }

    /// Probe host toolchains, applying explicit per-tool overrides where set.
    #[must_use]
    pub(super) fn probe_with_overrides(ov: &ToolOverrides) -> Self {
        let haskell = resolve_tool(ov.ghci.as_ref(), "ghci")
            .map(|b| HaskellBackend::Ghci(SessionSlot::new(ghci_spec(b))))
            .or_else(|| {
                tool(
                    ov.ghc.as_ref(),
                    "ghc",
                    &["-fno-code", "-fdiagnostics-color=never"],
                    &[],
                    false,
                )
                .map(HaskellBackend::Ghc)
            });
        let sexp =
            resolve_tool(ov.racket.as_ref(), "racket").map(|b| SessionSlot::new(racket_spec(b)));
        let fortran = tool(
            ov.gfortran.as_ref(),
            "gfortran",
            &["-fsyntax-only", "-std=f2008"],
            &[],
            false,
        )
        .or_else(|| {
            tool(
                ov.flang_new.as_ref(),
                "flang-new",
                &["-fsyntax-only"],
                &[],
                false,
            )
        });
        let odin = tool(
            ov.odin.as_ref(),
            "odin",
            &["check"],
            &["-no-entry-point"],
            true,
        );
        let pascal = tool(ov.fpc.as_ref(), "fpc", &["-s", "-O-"], &[], false);
        let cobol = tool(
            ov.cobc.as_ref(),
            "cobc",
            &["-fsyntax-only", "-free"],
            &[],
            false,
        );
        Self {
            haskell,
            sexp,
            fortran,
            odin,
            pascal,
            cobol,
        }
    }
}

impl TargetChecker for ExtendedLanguageChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        let mut caps = Vec::with_capacity(6);
        if let Some(hs) = &self.haskell {
            let label = match hs {
                HaskellBackend::Ghci(_) => "ghci",
                HaskellBackend::Ghc(t) => t.label,
            };
            caps.push(make_cap("haskell", format!("haskell:{label}")));
        }
        if self.sexp.is_some() {
            caps.push(make_cap("sexp", "sexp:racket".to_owned()));
        }
        for (target, t) in [
            ("fortran", &self.fortran),
            ("odin", &self.odin),
            ("pascal", &self.pascal),
            ("cobol", &self.cobol),
        ] {
            if let Some(t) = t {
                caps.push(make_cap(target, format!("{target}:{}", t.label)));
            }
        }
        caps
    }

    fn check(&self, req: &TargetJobRequest) -> TargetJobResponse {
        let started = Instant::now();
        let opt = |t: Option<&OneshotTool>, name, exts| {
            t.map_or_else(
                || unavailable(req, name, started),
                |t| run_oneshot_tool(t, exts, req, started),
            )
        };
        match req.target.as_str() {
            "haskell" => match &self.haskell {
                Some(HaskellBackend::Ghci(slot)) => check_ghci(slot, req, started),
                Some(HaskellBackend::Ghc(t)) => run_oneshot_tool(t, &[".hs", ".lhs"], req, started),
                None => unavailable(req, "haskell", started),
            },
            "sexp" => self.sexp.as_ref().map_or_else(
                || unavailable(req, "sexp", started),
                |s| check_racket(s, req, started),
            ),
            "fortran" => opt(
                self.fortran.as_ref(),
                "fortran",
                &[".f90", ".f95", ".f03", ".f08", ".f"],
            ),
            "odin" => opt(self.odin.as_ref(), "odin", &[".odin"]),
            "pascal" => opt(self.pascal.as_ref(), "pascal", &[".pas", ".pp", ".p"]),
            "cobol" => opt(self.cobol.as_ref(), "cobol", &[".cob", ".cbl"]),
            other => error_response(
                &req.job_id,
                "check",
                format!("unsupported extended target `{other}`"),
                elapsed_ms(started),
            ),
        }
    }
}

fn ghci_spec(bin: PathBuf) -> SessionSpec {
    // Emit a leading newline so GHCi's initial `ghci> ` prompt cannot prefix the ready sentinel.
    let startup = format!(
        ":set prompt \"\"\n:set prompt-cont \"\"\n:m +System.IO\n\
         System.IO.hPutStrLn System.IO.stdout \"\"\n{}",
        emit_both(GHCI_READY)
    );
    SessionSpec {
        bin,
        args: vec![
            "-fno-code".to_owned(),
            "-ignore-dot-ghci".to_owned(),
            "-fdiagnostics-color=never".to_owned(),
        ],
        startup_script: Some(startup),
        ready_sentinel: Some(GHCI_READY.to_owned()),
    }
}

fn racket_spec(bin: PathBuf) -> SessionSpec {
    SessionSpec {
        bin,
        args: vec![
            "-l".to_owned(),
            "racket/base".to_owned(),
            "-e".to_owned(),
            RACKET_REPL_SCRIPT.to_owned(),
        ],
        startup_script: None,
        ready_sentinel: None,
    }
}

fn emit_both(tok: &str) -> String {
    format!(
        ":m +System.IO\n\
         System.IO.hPutStrLn System.IO.stderr \"{tok}\"\nSystem.IO.hFlush System.IO.stderr\n\
         System.IO.hPutStrLn System.IO.stdout \"{tok}\"\nSystem.IO.hFlush System.IO.stdout\n"
    )
}

fn check_ghci(slot: &SessionSlot, req: &TargetJobRequest, started: Instant) -> TargetJobResponse {
    let (temp, entry) = match stage_job(req, &[".hs", ".lhs"]) {
        Ok(v) => v,
        Err(msg) => return error_response(&req.job_id, "stage", msg, elapsed_ms(started)),
    };
    let dir_s = escape_ghci(&temp.path().to_string_lossy());
    let entry_s = escape_ghci(&entry.to_string_lossy());
    let end = slot.next_token(GHCI_PREFIX);
    let begin = format!("{end}BEGIN__");
    let payload = format!(
        ":load\n:cd \"{dir_s}\"\n{}:load \"{entry_s}\"\n{}",
        emit_both(&begin),
        emit_both(&end)
    );
    let timeout_ms = effective_timeout(req.timeout_ms);
    let out = slot.run_request(&payload, &end, timeout_ms);
    finish_session(out, req, timeout_ms, started, |o, e| {
        let (o, e) = (after_marker(&o, &begin), after_marker(&e, &begin));
        let (saw_ok, saw_fail) = classify_ghci(o);
        (saw_ok && !saw_fail, o.to_vec(), e.to_vec())
    })
}

fn check_racket(slot: &SessionSlot, req: &TargetJobRequest, started: Instant) -> TargetJobResponse {
    let (_temp, entry) = match stage_job(req, &[".rkt", ".sexp"]) {
        Ok(v) => v,
        Err(msg) => return error_response(&req.job_id, "stage", msg, elapsed_ms(started)),
    };
    let tok = slot.next_token(RACKET_PREFIX);
    let path_s = entry.to_string_lossy().replace(['\n', '\r', '\t'], " ");
    let timeout_ms = effective_timeout(req.timeout_ms);
    let out = slot.run_request(&format!("{tok}\t{path_s}\n"), &tok, timeout_ms);
    finish_session(out, req, timeout_ms, started, |o, e| {
        let ok = String::from_utf8_lossy(&o)
            .lines()
            .any(|l| l.trim() == "OK");
        (ok, if ok { Vec::new() } else { o }, e)
    })
}

fn finish_session<F>(
    out: SessionOutcome,
    req: &TargetJobRequest,
    timeout_ms: u64,
    started: Instant,
    classify: F,
) -> TargetJobResponse
where
    F: FnOnce(Vec<u8>, Vec<u8>) -> (bool, Vec<u8>, Vec<u8>),
{
    match out {
        SessionOutcome::Completed(stdout, stderr) => {
            let (ok, o, e) = classify(stdout, stderr);
            wrap_result(req, ok, Some(1), 0, o, e, started)
        }
        SessionOutcome::TimedOut => timeout_response(&req.job_id, timeout_ms, elapsed_ms(started)),
        SessionOutcome::Crashed(code, stdout, stderr) => {
            let raw = format_failure_diag(code.unwrap_or(-1), 0, &stderr, &stdout);
            let diag = if stderr.is_empty() && stdout.is_empty() {
                format!("persistent session exited unexpectedly ({code:?})")
            } else {
                format!("persistent session crashed: {raw}")
            };
            let mut r = error_response(&req.job_id, "check", diag, elapsed_ms(started));
            r.exit_code = code;
            r.stdout = stdout;
            r.stderr = stderr;
            r
        }
        SessionOutcome::Error(msg) => {
            error_response(&req.job_id, "check", msg, elapsed_ms(started))
        }
    }
}

fn run_oneshot_tool(
    tool: &OneshotTool,
    exts: &[&str],
    req: &TargetJobRequest,
    started: Instant,
) -> TargetJobResponse {
    let (temp, entry) = match stage_job(req, exts) {
        Ok(v) => v,
        Err(msg) => return error_response(&req.job_id, "stage", msg, elapsed_ms(started)),
    };
    let argv = match tool.argv(&entry) {
        Ok(a) => a,
        Err(msg) => return error_response(&req.job_id, "stage", msg, elapsed_ms(started)),
    };
    let timeout_ms = effective_timeout(req.timeout_ms);
    match run_oneshot(&argv, temp.path(), timeout_ms) {
        OneshotOutcome::Exited(c, s, o, e) => wrap_result(
            req,
            c == 0 && s == 0,
            (s == 0).then_some(c),
            s,
            o,
            e,
            started,
        ),
        OneshotOutcome::TimedOut => timeout_response(&req.job_id, timeout_ms, elapsed_ms(started)),
        OneshotOutcome::Error(msg) => {
            error_response(&req.job_id, "check", msg, elapsed_ms(started))
        }
    }
}

fn wrap_result(
    req: &TargetJobRequest,
    ok: bool,
    code: Option<i32>,
    sig: i32,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    started: Instant,
) -> TargetJobResponse {
    let mut r = if ok {
        ok_response(&req.job_id, "check", elapsed_ms(started))
    } else {
        let diag = format_failure_diag(code.unwrap_or(-1), sig, &stderr, &stdout);
        let mut e = error_response(&req.job_id, "check", diag, elapsed_ms(started));
        e.exit_code = code;
        e
    };
    r.stdout = stdout;
    r.stderr = stderr;
    r
}

fn stage_job(
    req: &TargetJobRequest,
    exts: &[&str],
) -> Result<(tempfile::TempDir, PathBuf), String> {
    let temp = tempfile::TempDir::new().map_err(|e| format!("tempdir: {e}"))?;
    let entry = stage_files(temp.path(), req, exts)?;
    Ok((temp, entry))
}

fn unavailable(
    req: &TargetJobRequest,
    target: &'static str,
    started: Instant,
) -> TargetJobResponse {
    refusal_response(
        &req.job_id,
        "check",
        "unavailable",
        target,
        format!("no verifier installed for `{target}`"),
        elapsed_ms(started),
    )
}

fn make_cap(target: &str, toolchain_id: String) -> TargetCapability {
    TargetCapability {
        target: target.to_owned(),
        tiers: vec![Tier::Check],
        toolchain_id,
        max_payload_bytes: u64::try_from(MAX_WIRE_PAYLOAD_BYTES).unwrap_or(u64::MAX),
    }
}

const fn effective_timeout(ms: u64) -> u64 {
    if ms == 0 { DEFAULT_TIMEOUT_MS } else { ms }
}

fn escape_ghci(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}

fn after_marker<'a>(buf: &'a [u8], marker: &str) -> &'a [u8] {
    let needle = marker.as_bytes();
    let Some(pos) = buf.windows(needle.len()).position(|w| w == needle) else {
        return buf;
    };
    buf[pos + needle.len()..]
        .strip_prefix(b"\n")
        .unwrap_or(&buf[pos + needle.len()..])
}

fn classify_ghci(stdout: &[u8]) -> (bool, bool) {
    let text = String::from_utf8_lossy(stdout);
    let (mut ok, mut fail) = (false, false);
    for line in text.lines() {
        let t = line.trim();
        ok |= t.starts_with("Ok,");
        fail |= t.starts_with("Failed,");
    }
    (ok, fail)
}
