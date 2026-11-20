//! Runner/native parity for LLVM host aborts, conversions and explicit exits.
//!
//! These proofs require a coherent LLVM host toolchain and do not silently
//! skip when it is missing. Compare the program's raw bytes, not build output
//! or a normalized diagnostic, and pin outcomes so two broken routes cannot
//! pass merely by agreeing.

#![cfg(all(feature = "mir-llvm", feature = "run"))]

use std::fs;
use std::process::{Command, Output, Stdio};

struct Case {
    name: &'static str,
    body: &'static str,
    exit: i32,
    stderr: &'static str,
}

fn output(command: &mut Command) -> Output {
    command
        .stdin(Stdio::null())
        .output()
        .expect("spawn parity subprocess")
}

#[cfg(feature = "interpreter")]
#[test]
#[ignore = "toolchain test: spawns clang, llvm-as; run with scripta/toolchain-tests"]
fn llvm_host_traps_and_exits_match_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let cases = [
        Case {
            name: "assert_plain",
            body: "assert false",
            exit: 70,
            stderr: "abort: assertion failed\n",
        },
        Case {
            name: "assert_message",
            body: "assert 1 ≡ 2 panic \"values differ\"",
            exit: 70,
            stderr: "abort: values differ\n",
        },
        Case {
            name: "assert_coded_message",
            body: "assert false panic \"ERR002 denied\"",
            exit: 77,
            stderr: "abort: ERR002 denied\n",
        },
        Case {
            name: "panic_dynamic",
            body: "let string reason ← \"boom\"\n    panic reason",
            exit: 70,
            stderr: "abort: boom\n",
        },
        Case {
            name: "conversion_out_of_range",
            body: "mut int big ← 300\n    print big ↦ u8",
            exit: 65,
            stderr: "error: numerus to numerus conversion out of range\n",
        },
        Case {
            name: "panic_missing",
            body: "panic \"ERR001 missing\"",
            exit: 66,
            stderr: "abort: ERR001 missing\n",
        },
        Case {
            name: "panic_denied",
            body: "panic \"ERR002 denied\"",
            exit: 77,
            stderr: "abort: ERR002 denied\n",
        },
        Case {
            name: "assert_success",
            body: "assert true\n    assert 1 ≡ 1 panic \"unused\"",
            exit: 0,
            stderr: "",
        },
        Case {
            name: "native_exit",
            body: "assert true",
            exit: 7,
            stderr: "",
        },
    ];
    for case in cases {
        let source = dir.path().join(format!("{}.fab", case.name));
        let entry = if case.name == "native_exit" {
            "main exit 7"
        } else {
            "main"
        };
        fs::write(
            &source,
            format!(
                "+++\nlocale = \"en\"\n+++\n{entry} {{\n    print \"before\"\n    {}\n    print \"after\"\n}}\n",
                case.body
            ),
        )
        .expect("write parity source");
        let runner = output(
            Command::new(env!("CARGO_BIN_EXE_faber"))
                .args(["run", "--device", "interpreter"])
                .arg(&source)
                .current_dir(dir.path()),
        );
        let expected_stdout = if case.stderr.is_empty() {
            b"before\nafter\n".as_slice()
        } else {
            b"before\n".as_slice()
        };
        assert_eq!(
            runner.status.code(),
            Some(case.exit),
            "{}: {runner:?}",
            case.name
        );
        assert_eq!(
            runner.stdout, expected_stdout,
            "{}: runner stdout",
            case.name
        );
        let runner_stderr = runner
            .stderr
            .strip_prefix(b"engine: interpreter\n")
            .unwrap_or_else(|| panic!("runner route receipt missing: {runner:?}"));
        assert_eq!(
            runner_stderr,
            case.stderr.as_bytes(),
            "{}: runner program stderr",
            case.name
        );

        let build = output(
            Command::new(env!("CARGO_BIN_EXE_faber"))
                .args(["build", "-t", "llvm-host", "--out-dir"])
                .arg(dir.path().join(format!("{}-out", case.name)))
                .arg(&source)
                .current_dir(dir.path()),
        );
        assert!(
            build.status.success(),
            "{}: LLVM build failed: {build:?}",
            case.name
        );
        let binary = String::from_utf8(build.stdout).expect("UTF-8 artifact path");
        let native = output(Command::new(binary.trim_end()).current_dir(dir.path()));
        assert_eq!(
            native.status.code(),
            runner.status.code(),
            "{}: native status: {native:?}",
            case.name
        );
        assert_eq!(native.stdout, runner.stdout, "{}: native stdout", case.name);
        assert_eq!(
            native.stderr,
            case.stderr.as_bytes(),
            "{}: native program stderr",
            case.name
        );
    }
}
