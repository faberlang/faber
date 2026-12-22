//! The process-level trap contract: once a program entry point calls
//! `exit_on_trap`, a Faber-raised failure prints the one `error: <text>` line
//! and exits with its sysexits class; a native Rust panic keeps the native
//! framing and exit 101; a trap inside an `isolated` scope unwinds to its
//! catcher. Before `exit_on_trap` (a library, a test) every trap unwinds.
//!
//! Each case re-runs this test binary on one `child_*` test (selected by
//! `FABER_TRAP_CHILD`), because a trap ends the process it is raised in.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::{Command, Output};

use faber::Trap;
use faber::trap::{abort, exit_on_trap, fail, isolated, ok, raise, require, some};

const CHILD: &str = "FABER_TRAP_CHILD";

/// Run the named `child_*` test in a fresh process and return its output.
fn run_child(name: &str) -> Output {
    let exe = std::env::current_exe().expect("test binary path");
    Command::new(exe)
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .expect("child test process runs")
}

fn is_child() -> bool {
    std::env::var_os(CHILD).is_some()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn child_fail() {
    if is_child() {
        let _flush = faber::stdout::FlushOnDrop;
        exit_on_trap();
        faber::stdout::println(format_args!("before"));
        fail("integer overflow");
    }
}

#[test]
fn child_conversion() {
    if is_child() {
        exit_on_trap();
        raise(Trap::Conversion("text", "bool"));
    }
}

#[test]
fn child_abort() {
    if is_child() {
        exit_on_trap();
        abort("boom");
    }
}

#[test]
fn child_abort_reason() {
    if is_child() {
        exit_on_trap();
        abort(std::env::var("FABER_ABORT_REASON").unwrap());
    }
}

#[test]
fn coded_abort_exit_classes() {
    for (reason, class) in [
        ("ERR001 missing", 66),
        ("ERR002 denied", 77),
        ("ERR001\tmissing", 66),
        ("ERR001", 70),
        ("ERR999 missing", 70),
        ("missing ERR001", 70),
    ] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "child_abort_reason",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("FABER_ABORT_REASON", reason)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(class), "{reason}");
        assert_eq!(stderr_of(&out), format!("abort: {reason}\n"));
    }
}

#[test]
fn child_some() {
    if is_child() {
        exit_on_trap();
        let _ = some::<u8>(None, Trap::TabulaKey);
    }
}

#[test]
fn child_nonnull() {
    if is_child() {
        exit_on_trap();
        let _ = some::<u8>(None, Trap::Nonnull);
    }
}

#[test]
fn child_fail_result() {
    if is_child() {
        exit_on_trap();
        let _ = faber::trap::fail_result::<(), _>(Err("negative input"));
    }
}

#[test]
fn child_fail_result_fault() {
    if is_child() {
        exit_on_trap();
        let _ = faber::trap::fail_result::<(), _>(Err("ERR001 file not found"));
    }
}

#[test]
fn child_fail_result_unregistered_fault() {
    if is_child() {
        exit_on_trap();
        let _ = faber::trap::fail_result::<(), _>(Err(String::from("ERR999 missing")));
    }
}

#[test]
fn unregistered_fault_uses_program_logic_exit_class() {
    let out = run_child("child_fail_result_unregistered_fault");
    assert_eq!(out.status.code(), Some(70));
    assert_eq!(stderr_of(&out), "error: ERR999 missing\n");
}

#[test]
fn unhandled_fault_uses_payload_exit_class() {
    let out = run_child("child_fail_result_fault");
    assert_eq!(out.status.code(), Some(66));
    assert_eq!(stderr_of(&out), "error: ERR001 file not found\n");
}

#[test]
fn child_ok() {
    if is_child() {
        exit_on_trap();
        let _ = ok::<u8, &str>(Err("InvalidArgument"), Trap::FailableCall);
    }
}

#[test]
fn child_require() {
    if is_child() {
        exit_on_trap();
        require(false, Trap::RangeStep);
    }
}

#[test]
fn child_native_panic() {
    if is_child() {
        exit_on_trap();
        let v: Vec<u8> = Vec::new();
        let idx = std::hint::black_box(3);
        let _ = v[idx];
    }
}

#[test]
fn child_isolated() {
    if is_child() {
        exit_on_trap();
        let caught = catch_unwind(AssertUnwindSafe(|| isolated(|| fail("inside"))));
        assert!(caught.is_err(), "an isolated trap unwinds");
        // The scope is closed again: the next trap ends the process.
        fail("outside");
    }
}

#[test]
fn child_unwinds_by_default() {
    if is_child() {
        // No `exit_on_trap`: a library or test sees the trap as a panic.
        let caught = catch_unwind(AssertUnwindSafe(|| fail("quiet")));
        assert!(caught.is_err(), "a trap unwinds until the entry opts in");
        let caught = catch_unwind(AssertUnwindSafe(|| raise(Trap::RangeStep)));
        assert!(caught.is_err(), "raise unwinds too");
        let caught = catch_unwind(AssertUnwindSafe(|| abort("quiet")));
        assert!(caught.is_err(), "abort unwinds too");
    }
}

#[test]
fn hard_coded_arithmetic_sentences_exit_with_their_registered_code() {
    // Each sentence ends the child, so one run pins the first and the others repeat it.
    for (sentence, code) in [
        ("integer division failed", "ERR032"),
        ("integer overflow", "ERR033"),
        ("modular division failed", "ERR034"),
        ("negative shift count", "ERR035"),
        ("integer power failed: negative exponent", "ERR037"),
    ] {
        let out = std::process::Command::new(std::env::current_exe().expect("test binary path"))
            .args([
                "--exact",
                "child_arithmetic_one",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("FABER_TRAP_SENTENCE", sentence)
            .output()
            .expect("child test process runs");
        assert_eq!(out.status.code(), Some(70), "{sentence}");
        assert_eq!(stderr_of(&out), format!("error[{code}]: {sentence}\n"));
    }
}

#[test]
fn exact_shift_count_too_large_exits_with_err036() {
    let out = run_child("child_shift_count_too_large");
    assert_eq!(out.status.code(), Some(70));
    assert_eq!(stderr_of(&out), "error[ERR036]: integer overflow\n");
}

#[test]
fn child_shift_count_too_large() {
    if is_child() {
        exit_on_trap();
        let _ = faber::exact::shl(1, 65);
    }
}

#[test]
fn child_arithmetic_one() {
    if is_child() {
        exit_on_trap();
        let sentence = std::env::var("FABER_TRAP_SENTENCE").expect("the sentence under test");
        match sentence.as_str() {
            // The `Err(String)` form is what generated checked operations raise.
            "modular division failed" => {
                let _ = faber::trap::fail_result::<(), _>(Err(sentence));
            }
            _ => fail(sentence),
        }
    }
}

#[test]
fn fail_prints_the_trap_line_and_exits_70() {
    let out = run_child("child_fail");
    assert_eq!(out.status.code(), Some(70));
    assert_eq!(stderr_of(&out), "error[ERR033]: integer overflow\n");
    assert!(String::from_utf8_lossy(&out.stdout).contains("before\n"));
}

#[test]
fn a_failed_conversion_exits_65() {
    let out = run_child("child_conversion");
    assert_eq!(out.status.code(), Some(65));
    assert_eq!(
        stderr_of(&out),
        "error[ERR016]: text to bool conversion failed\n"
    );
}

#[test]
fn abort_prints_the_abort_line_and_exits_70() {
    let out = run_child("child_abort");
    assert_eq!(out.status.code(), Some(70));
    assert_eq!(stderr_of(&out), "abort: boom\n");
}

#[test]
fn nonnull_and_uncaught_failable_error_lines_exit_70() {
    for (child, line) in [
        ("child_nonnull", "error: unwrap of none\n"),
        ("child_fail_result", "error: negative input\n"),
    ] {
        let out = run_child(child);
        assert_eq!(out.status.code(), Some(70), "{child}");
        assert_eq!(stderr_of(&out), line, "{child}");
    }
}

#[test]
fn the_trap_helpers_share_the_exit_path() {
    for (child, line) in [
        ("child_some", "error[ERR025]: map missing key\n"),
        (
            "child_ok",
            "error: failable call failed: \"InvalidArgument\"\n",
        ),
        (
            "child_require",
            "error[ERR028]: range step must be positive\n",
        ),
    ] {
        let out = run_child(child);
        assert_eq!(out.status.code(), Some(70), "{child}");
        assert_eq!(stderr_of(&out), line, "{child}");
    }
}

#[test]
fn a_native_panic_keeps_the_native_framing_and_exit_101() {
    let out = run_child("child_native_panic");
    assert_eq!(out.status.code(), Some(101));
    let stderr = stderr_of(&out);
    assert!(stderr.contains("panicked at"), "{stderr}");
    assert!(!stderr.contains("error: "), "{stderr}");
}

#[test]
fn an_isolated_trap_unwinds_and_the_scope_closes() {
    let out = run_child("child_isolated");
    assert_eq!(out.status.code(), Some(70));
    assert!(
        stderr_of(&out).ends_with("error: outside\n"),
        "{}",
        stderr_of(&out)
    );
}

#[test]
fn a_trap_unwinds_until_the_entry_point_opts_in() {
    let out = run_child("child_unwinds_by_default");
    assert_eq!(out.status.code(), Some(0), "{}", stderr_of(&out));
}

#[test]
fn child_packed_slice() {
    if is_child() {
        exit_on_trap();
        let t = faber::TensorPacked::zeros(6, &[3, 4]).unwrap();
        let _ = t.index_slice_nd(&[0, 0], &[3, 2], &[1, 1], &[true, true], &[false, false]);
    }
}

#[test]
fn packed_slice_layout_fault_exits_cleanly() {
    let out = run_child("child_packed_slice");
    assert_eq!(out.status.code(), Some(70));
    assert_eq!(
        stderr_of(&out),
        "error: tensor slice view crosses packed row padding\n"
    );
}
