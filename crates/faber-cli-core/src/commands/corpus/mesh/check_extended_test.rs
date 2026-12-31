use super::*;
use crate::commands::corpus::mesh::check_extended_session::validate_relative_path;
use crate::commands::corpus::mesh::protocol::{ArtifactContent, ArtifactFile, TargetJobRequest};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

fn absent_all() -> ToolOverrides {
    ToolOverrides {
        ghci: Some(None),
        ghc: Some(None),
        racket: Some(None),
        gfortran: Some(None),
        flang_new: Some(None),
        odin: Some(None),
        fpc: Some(None),
        cobc: Some(None),
    }
}

fn text_req(job_id: &str, target: &str, filename: &str, body: &str) -> TargetJobRequest {
    TargetJobRequest {
        job_id: job_id.to_owned(),
        case_id: format!("case-{job_id}"),
        target: target.to_owned(),
        tier: Tier::Check,
        entry: filename.to_owned(),
        files: vec![ArtifactFile {
            path: filename.to_owned(),
            content: ArtifactContent::Text(body.to_owned()),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 10_000,
    }
}

#[cfg(unix)]
fn write_mock_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    let content = format!("#!/bin/sh\n{body}\n");
    std::fs::write(&path, content).unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).unwrap();
    path
}

#[test]
fn absent_toolchains_advertise_nothing_and_refuse_cleanly() {
    let checker = ExtendedLanguageChecker::probe_with_overrides(&absent_all());
    assert!(checker.capabilities().is_empty());

    for target in ["haskell", "sexp", "fortran", "odin", "pascal", "cobol"] {
        let resp = checker.check(&text_req("miss", target, "main.txt", ""));
        assert!(!resp.ok);
        assert_eq!(resp.refusal_class.as_deref(), Some("unavailable"));
        assert_eq!(resp.refusal_feature.as_deref(), Some(target));
    }
}

#[test]
fn path_traversal_and_unknown_target_are_rejected() {
    assert!(validate_relative_path("../escape.hs").is_err());
    assert!(validate_relative_path("/etc/passwd").is_err());
    assert!(validate_relative_path("").is_err());
    assert_eq!(
        validate_relative_path("sub/./main.f90").unwrap(),
        PathBuf::from("sub/main.f90")
    );

    let checker = ExtendedLanguageChecker::probe_with_overrides(&absent_all());
    let resp = checker.check(&text_req("bad-t", "unknown", "a.txt", ""));
    assert!(!resp.ok);
    assert!(resp.diagnostics.contains("unsupported extended target"));
}

#[cfg(unix)]
#[test]
fn mock_oneshot_compilers_and_fallbacks_verify_args_pass_fail_and_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let ghc = write_mock_script(
        dir.path(),
        "ghc",
        "if [ \"$1\" != \"-fno-code\" ] || [ \"$2\" != \"-fdiagnostics-color=never\" ]; then echo bad-ghc >&2; exit 2; fi; grep -qx VALID \"$3\"",
    );
    let gfortran = write_mock_script(
        dir.path(),
        "gfortran",
        "if [ \"$1\" != \"-fsyntax-only\" ] || [ \"$2\" != \"-std=f2008\" ]; then echo bad-gf >&2; exit 2; fi; grep -qx VALID \"$3\"",
    );
    let flang = write_mock_script(
        dir.path(),
        "flang-new",
        "if [ \"$1\" != \"-fsyntax-only\" ]; then echo bad-fl >&2; exit 2; fi; grep -qx VALID \"$2\"",
    );
    let odin = write_mock_script(
        dir.path(),
        "odin",
        "if [ \"$1\" != \"check\" ] || [ ! -d \"$2\" ] || [ \"$3\" != \"-no-entry-point\" ]; then echo bad-odin >&2; exit 2; fi; grep -qx VALID \"$2/main.odin\"",
    );
    let fpc = write_mock_script(
        dir.path(),
        "fpc",
        "if [ \"$1\" != \"-s\" ] || [ \"$2\" != \"-O-\" ]; then echo bad-fpc >&2; exit 2; fi; grep -qx VALID \"$3\" || { echo pascal-error; exit 1; }",
    );
    let cobc = write_mock_script(
        dir.path(),
        "cobc",
        "if [ \"$1\" != \"-fsyntax-only\" ] || [ \"$2\" != \"-free\" ]; then echo bad-cobc >&2; exit 2; fi; grep -qx VALID \"$3\"",
    );

    let checker = ExtendedLanguageChecker::probe_with_overrides(&ToolOverrides {
        ghci: Some(None),
        ghc: Some(Some(ghc)),
        racket: Some(None),
        gfortran: Some(Some(gfortran)),
        flang_new: Some(Some(flang.clone())),
        odin: Some(Some(odin)),
        fpc: Some(Some(fpc)),
        cobc: Some(Some(cobc)),
    });
    let ids: BTreeSet<(String, String)> = checker
        .capabilities()
        .into_iter()
        .map(|c| (c.target, c.toolchain_id))
        .collect();
    assert!(ids.contains(&("haskell".to_owned(), "haskell:ghc".to_owned())));
    assert!(ids.contains(&("fortran".to_owned(), "fortran:gfortran".to_owned())));
    assert!(ids.contains(&("odin".to_owned(), "odin:odin".to_owned())));
    assert!(ids.contains(&("pascal".to_owned(), "pascal:fpc".to_owned())));
    assert!(ids.contains(&("cobol".to_owned(), "cobol:cobc".to_owned())));
    assert!(!ids.iter().any(|(t, _)| t == "sexp"));

    for (target, file) in [
        ("haskell", "Main.hs"),
        ("fortran", "main.f90"),
        ("odin", "main.odin"),
        ("pascal", "main.pas"),
        ("cobol", "main.cob"),
    ] {
        let pass = checker.check(&text_req("ok", target, file, "VALID"));
        assert!(pass.ok, "{target} failed: {}", pass.diagnostics);
        assert_eq!(pass.exit_code, Some(0));

        let fail = checker.check(&text_req("err", target, file, "INVALID"));
        assert!(!fail.ok, "{target} unexpectedly passed");
        assert_eq!(fail.exit_code, Some(1));
        if target == "pascal" {
            assert!(fail.diagnostics.contains("pascal-error"));
        }
    }

    // flang-new engages when gfortran is absent.
    let fb = ExtendedLanguageChecker::probe_with_overrides(&ToolOverrides {
        flang_new: Some(Some(flang)),
        ..absent_all()
    });
    let fb_caps = fb.capabilities();
    assert_eq!(fb_caps.len(), 1);
    assert_eq!(fb_caps[0].toolchain_id, "fortran:flang-new");
    assert!(fb.check(&text_req("fb", "fortran", "a.f90", "VALID")).ok);

    // Timeout enforcement on one-shot compiler.
    let slow = write_mock_script(dir.path(), "slow-cobc", "sleep 5");
    let slow_checker = ExtendedLanguageChecker::probe_with_overrides(&ToolOverrides {
        cobc: Some(Some(slow)),
        ..absent_all()
    });
    let mut req = text_req("to", "cobol", "slow.cob", "VALID");
    req.timeout_ms = 80;
    let t0 = Instant::now();
    let resp = slow_checker.check(&req);
    assert!(!resp.ok);
    assert_eq!(resp.phase, "timeout");
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[cfg(unix)]
#[test]
fn mock_ghci_session_reuses_process_and_restarts_after_crash_and_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let pid_log = dir.path().join("ghci.pids");
    let mock_ghci = write_mock_script(
        dir.path(),
        "mock-ghci",
        &format!(
            "echo $$ >> \"{}\"\n\
             cur_file=\"\"\n\
             while IFS= read -r line; do\n\
               case \"$line\" in\n\
                 'System.IO.hPutStrLn System.IO.stderr \"'*)\n\
                   tok=$(printf '%s' \"$line\" | sed 's/.*\"\\([^\"]*\\)\".*/\\1/')\n\
                   printf '%s\\n' \"$tok\" >&2\n\
                   ;;\n\
                 'System.IO.hPutStrLn System.IO.stdout \"'*)\n\
                   tok=$(printf '%s' \"$line\" | sed 's/.*\"\\([^\"]*\\)\".*/\\1/')\n\
                   printf '%s\\n' \"$tok\"\n\
                   ;;\n\
                 ':load \"'*)\n\
                   cur_file=$(printf '%s' \"$line\" | sed 's/:load \"\\([^\"]*\\)\"/\\1/')\n\
                   if grep -q CRASH \"$cur_file\"; then echo boom >&2; exit 42; fi\n\
                   if grep -q HANG \"$cur_file\"; then sleep 5; fi\n\
                   if grep -q VALID \"$cur_file\"; then echo 'Ok, one module loaded.'; else echo 'type mismatch' >&2; echo 'Failed, no modules loaded.'; fi\n\
                   ;;\n\
                 ':load')\n\
                   echo 'Ok, no modules loaded.'\n\
                   ;;\n\
               esac\n\
             done",
            pid_log.display()
        ),
    );
    let checker = ExtendedLanguageChecker::probe_with_overrides(&ToolOverrides {
        ghci: Some(Some(mock_ghci)),
        ..absent_all()
    });
    assert_eq!(checker.capabilities()[0].toolchain_id, "haskell:ghci");

    // Two jobs reuse the exact same persistent process.
    let ok1 = checker.check(&text_req("h1", "haskell", "A.hs", "VALID"));
    assert!(ok1.ok, "{}", ok1.diagnostics);
    let err1 = checker.check(&text_req("h2", "haskell", "B.hs", "BAD"));
    assert!(!err1.ok);
    assert!(err1.diagnostics.contains("type mismatch"));
    let pids_before: Vec<String> = std::fs::read_to_string(&pid_log)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(pids_before.len(), 1, "expected single persistent ghci");

    // Crash tears down session cleanly; next request spawns a new PID and passes.
    let crash = checker.check(&text_req("h3", "haskell", "C.hs", "CRASH"));
    assert!(!crash.ok);
    assert!(crash.diagnostics.contains("crashed"));
    let ok2 = checker.check(&text_req("h4", "haskell", "D.hs", "VALID"));
    assert!(ok2.ok, "{}", ok2.diagnostics);
    let pids_after_crash: Vec<String> = std::fs::read_to_string(&pid_log)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(pids_after_crash.len(), 2);
    assert_ne!(pids_after_crash[0], pids_after_crash[1]);

    // Timeout tears down session cleanly; next request spawns a new PID and passes.
    let mut hang = text_req("h5", "haskell", "E.hs", "HANG");
    hang.timeout_ms = 120;
    let to = checker.check(&hang);
    assert!(!to.ok);
    assert_eq!(to.phase, "timeout");
    let ok3 = checker.check(&text_req("h6", "haskell", "F.hs", "VALID"));
    assert!(ok3.ok, "{}", ok3.diagnostics);
    let pids_after_timeout: Vec<String> = std::fs::read_to_string(&pid_log)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(pids_after_timeout.len(), 3);
    assert_ne!(pids_after_timeout[1], pids_after_timeout[2]);
}

#[cfg(unix)]
#[test]
fn mock_racket_session_reuses_process_and_restarts_after_crash() {
    let dir = tempfile::tempdir().unwrap();
    let pid_log = dir.path().join("racket.pids");
    let mock_racket = write_mock_script(
        dir.path(),
        "mock-racket",
        &format!(
            "echo $$ >> \"{}\"\n\
             TAB=$(printf '\\t')\n\
             while IFS=\"$TAB\" read -r tok file; do\n\
               if grep -qx CRASH \"$file\"; then echo rkt-crash >&2; exit 9; fi\n\
               if grep -qx VALID \"$file\"; then\n\
                 printf '%s\\n' \"$tok\" >&2\n\
                 printf 'OK\\n%s\\n' \"$tok\"\n\
               else\n\
                 echo 'bad syntax' >&2\n\
                 printf '%s\\n' \"$tok\" >&2\n\
                 printf 'ERR\\n%s\\n' \"$tok\"\n\
               fi\n\
             done",
            pid_log.display()
        ),
    );
    let checker = ExtendedLanguageChecker::probe_with_overrides(&ToolOverrides {
        racket: Some(Some(mock_racket)),
        ..absent_all()
    });
    assert_eq!(checker.capabilities()[0].toolchain_id, "sexp:racket");

    assert!(checker.check(&text_req("r1", "sexp", "a.rkt", "VALID")).ok);
    let bad = checker.check(&text_req("r2", "sexp", "b.rkt", "INVALID"));
    assert!(!bad.ok);
    assert!(bad.diagnostics.contains("bad syntax"));

    let crash = checker.check(&text_req("r3", "sexp", "c.rkt", "CRASH"));
    assert!(!crash.ok);
    assert!(crash.diagnostics.contains("rkt-crash"));

    assert!(checker.check(&text_req("r4", "sexp", "d.rkt", "VALID")).ok);
    let pids: Vec<String> = std::fs::read_to_string(&pid_log)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(pids.len(), 2);
    assert_ne!(pids[0], pids[1]);
}

#[test]
fn host_probed_toolchains_classify_valid_and_invalid_inputs() {
    let checker = ExtendedLanguageChecker::probe();
    let targets: BTreeSet<String> = checker
        .capabilities()
        .into_iter()
        .map(|c| c.target)
        .collect();

    if targets.contains("haskell") {
        let ok = checker.check(&text_req(
            "host-hs-ok",
            "haskell",
            "Ok.hs",
            "module Ok where\nmain :: IO ()\nmain = putStrLn \"hi\"\n",
        ));
        assert!(ok.ok, "haskell ok failed: {}", ok.diagnostics);
        let warn = checker.check(&text_req(
            "host-hs-warn",
            "haskell",
            "Warn.hs",
            "{-# OPTIONS_GHC -Wall #-}\nmodule Warn where\nf :: Int -> Int\nf x = 1\n",
        ));
        assert!(warn.ok, "haskell warn failed: {}", warn.diagnostics);
        let bad = checker.check(&text_req(
            "host-hs-bad",
            "haskell",
            "Bad.hs",
            "module Bad where\nx :: Int\nx = \"nope\"\n",
        ));
        assert!(!bad.ok);
        assert!(!bad.diagnostics.is_empty());
    }
    if targets.contains("sexp") {
        let ok = checker.check(&text_req(
            "host-rkt-ok",
            "sexp",
            "ok.rkt",
            "#lang racket/base\n(displayln \"MUST-NOT-RUN\")\n(define x 42)\n",
        ));
        assert!(ok.ok, "sexp ok failed: {}", ok.diagnostics);
        assert!(!String::from_utf8_lossy(&ok.stdout).contains("MUST-NOT-RUN"));
        let bad = checker.check(&text_req(
            "host-rkt-bad",
            "sexp",
            "bad.rkt",
            "#lang racket/base\n(define x )\n",
        ));
        assert!(!bad.ok);
        assert!(bad.diagnostics.contains("define"));
    }
    if targets.contains("fortran") {
        let ok = checker.check(&text_req(
            "host-f-ok",
            "fortran",
            "ok.f90",
            "program ok\n  print *, 1\nend program ok\n",
        ));
        assert!(ok.ok, "fortran ok failed: {}", ok.diagnostics);
        let bad = checker.check(&text_req(
            "host-f-bad",
            "fortran",
            "bad.f90",
            "program bad\n  x = (1 +\nend program bad\n",
        ));
        assert!(!bad.ok);
    }
    if targets.contains("odin") {
        let ok = checker.check(&text_req(
            "host-odin-ok",
            "odin",
            "main.odin",
            "package main\nfoo :: proc() -> int { return 1 }\n",
        ));
        assert!(ok.ok, "odin ok failed: {}", ok.diagnostics);
        let bad = checker.check(&text_req(
            "host-odin-bad",
            "odin",
            "main.odin",
            "package main\nfoo :: proc() -> int { return \"bad\" }\n",
        ));
        assert!(!bad.ok);
    }
    if targets.contains("pascal") {
        let ok = checker.check(&text_req(
            "host-pas-ok",
            "pascal",
            "ok.pas",
            "program ok;\nbegin\n  writeln(1);\nend.\n",
        ));
        assert!(ok.ok, "pascal ok failed: {}", ok.diagnostics);
        let bad = checker.check(&text_req(
            "host-pas-bad",
            "pascal",
            "bad.pas",
            "program bad;\nvar x: integer;\nbegin\n  x := 'no';\nend.\n",
        ));
        assert!(!bad.ok);
    }
    if targets.contains("cobol") {
        let ok = checker.check(&text_req(
            "host-cob-ok",
            "cobol",
            "ok.cob",
            "IDENTIFICATION DIVISION.\nPROGRAM-ID. OK.\nPROCEDURE DIVISION.\nDISPLAY 1.\nSTOP RUN.\n",
        ));
        assert!(ok.ok, "cobol ok failed: {}", ok.diagnostics);
        let bad = checker.check(&text_req(
            "host-cob-bad",
            "cobol",
            "bad.cob",
            "IDENTIFICATION DIVISION.\nPROGRAM-ID. BAD.\nPROCEDURE DIVISION.\nBOGUS-VERB 1.\n",
        ));
        assert!(!bad.ok);
    }
}
