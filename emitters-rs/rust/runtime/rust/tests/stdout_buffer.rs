//! Subprocess proofs for buffered stdout ordering, exit flushing, and prompts.

use faber::stdout;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const CHILD: &str = "FABER_STDOUT_CHILD";
static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

fn run_child(test_name: &str, child: &str) -> Output {
    Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", test_name, "--nocapture", "--test-threads=1"])
        .env(CHILD, child)
        .output()
        .expect("run stdout child")
}

fn is_child(name: &str) -> bool {
    std::env::var(CHILD).is_ok_and(|value| value == name)
}

#[test]
fn child_many_lines() {
    if !is_child("many-lines") {
        return;
    }
    let _flush = stdout::FlushOnDrop;
    stdout::println(format_args!("BUFFER-BEGIN"));
    for line in 0..166_000 {
        stdout::println(format_args!("line-{line}"));
    }
    stdout::println(format_args!("BUFFER-END"));
}

#[test]
fn many_lines_are_byte_identical_after_normal_exit() {
    let output = run_child("child_many_lines", "many-lines");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let start = output
        .stdout
        .windows(12)
        .position(|w| w == b"BUFFER-BEGIN")
        .expect("begin marker")
        + 13;
    let tail = &output.stdout[start..];
    let end = tail
        .windows(10)
        .position(|w| w == b"BUFFER-END")
        .expect("end marker");
    let mut expected = Vec::with_capacity(2_000_000);
    for line in 0..166_000 {
        writeln!(expected, "line-{line}").expect("write expected bytes");
    }
    assert_eq!(
        &tail[..end],
        expected.as_slice(),
        "generated-style lines retain identical bytes"
    );
}

#[test]
fn child_interleaved_streams() {
    if !is_child("interleaved") {
        return;
    }
    let _flush = stdout::FlushOnDrop;
    stdout::println(format_args!("ORDER-OUT-1"));
    stdout::eprintln(format_args!("ORDER-ERR-2"));
    stdout::println(format_args!("ORDER-OUT-3"));
}

#[test]
fn stderr_flush_preserves_order_when_both_streams_share_a_file() {
    let output_path = std::env::temp_dir().join(format!(
        "faber-stdout-order-{}-{}.log",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let file = File::create(&output_path).expect("create merged output");
    let stderr = file.try_clone().expect("clone merged output handle");
    let status = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "child_interleaved_streams",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "interleaved")
        .stdout(Stdio::from(file))
        .stderr(Stdio::from(stderr))
        .status()
        .expect("run interleaved child");
    assert!(status.success());
    let bytes = fs::read(&output_path).expect("read merged output");
    fs::remove_file(output_path).ok();
    let positions = ["ORDER-OUT-1", "ORDER-ERR-2", "ORDER-OUT-3"].map(|needle| {
        bytes
            .windows(needle.len())
            .position(|window| window == needle.as_bytes())
            .expect(needle)
    });
    assert!(
        positions[0] < positions[1] && positions[1] < positions[2],
        "{positions:?}: {bytes:?}"
    );
}

#[test]
fn child_print_then_trap() {
    if !is_child("trap") {
        return;
    }
    faber::trap::exit_on_trap();
    stdout::println(format_args!("TRAP-BEGIN"));
    for line in 0..166_000 {
        stdout::println(format_args!("TRAP-LINE-{line}"));
    }
    faber::trap::fail("buffered trap");
}

#[test]
fn trap_flushes_every_printed_line_before_its_message_and_keeps_exit_code() {
    let output_path = std::env::temp_dir().join(format!(
        "faber-stdout-trap-{}-{}.log",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let file = File::create(&output_path).expect("create merged trap output");
    let stderr = file.try_clone().expect("clone merged trap output handle");
    let status = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "child_print_then_trap",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "trap")
        .stdout(Stdio::from(file))
        .stderr(Stdio::from(stderr))
        .status()
        .expect("run trap child");
    assert_eq!(status.code(), Some(70));
    let bytes = fs::read(&output_path).expect("read merged trap output");
    fs::remove_file(output_path).ok();
    let start = bytes
        .windows(b"TRAP-BEGIN\n".len())
        .position(|window| window == b"TRAP-BEGIN\n")
        .expect("trap output marker");
    let mut expected = Vec::with_capacity(3_000_000);
    expected.extend_from_slice(b"TRAP-BEGIN\n");
    for line in 0..166_000 {
        writeln!(expected, "TRAP-LINE-{line}").expect("write expected trap output");
    }
    expected.extend_from_slice(b"error: buffered trap\n");
    assert_eq!(&bytes[start..start + expected.len()], expected.as_slice());
}

#[test]
fn child_prompt_before_stdin_read() {
    if !is_child("prompt") {
        return;
    }
    let _flush = stdout::FlushOnDrop;
    stdout::print(format_args!("PROMPT>"));
    stdout::flush().expect("make prompt visible before input");
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .expect("read answer");
    stdout::println(format_args!("ANSWER:{}", answer.trim_end()));
}

#[test]
fn prompt_is_visible_before_stdin_is_supplied() {
    let mut child = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "child_prompt_before_stdin_read",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "prompt")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn prompt child");
    let mut output = child.stdout.take().expect("child stdout");
    let mut observed = Vec::new();
    let mut byte = [0_u8; 1];
    loop {
        output.read_exact(&mut byte).expect("read prompt output");
        observed.push(byte[0]);
        if observed.ends_with(b"PROMPT>") {
            break;
        }
    }
    assert!(observed.ends_with(b"PROMPT>"), "{observed:?}");
    child
        .stdin
        .take()
        .expect("child stdin")
        .write_all(b"hello\n")
        .expect("send answer");
    let mut rest = Vec::new();
    output.read_to_end(&mut rest).expect("read child result");
    let status = child.wait().expect("wait for prompt child");
    assert!(status.success(), "{}", String::from_utf8_lossy(&rest));
    assert!(
        rest.windows(12).any(|window| window == b"ANSWER:hello"),
        "{rest:?}"
    );
}
