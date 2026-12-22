//! The MSL checked-arithmetic helpers against Rust's `checked_mul`.
//!
//! The helpers compile unchanged as host C++ behind a small shim (`thread`
//! erased, `as_type` as a cast, `mulhi` over `__int128`). Every pair over the
//! edge words {0, ±1, MIN, MAX, ±2^31, ±2^32, ±3037000499, ±3037000500}, the
//! old halves-algorithm's low-half carry counterexample and 250k random
//! words must agree with `i64::checked_mul` / `u64::checked_mul`: the signed
//! check compares `mulhi` against the low product's sign extension, the
//! unsigned one against zero.

use std::process::{Command, Stdio};

use super::*;

const SHIM: &str = "#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n\
typedef unsigned long ulong;\n#define thread\n\
template <typename R, typename T>\nstatic inline R as_type(T v) { return static_cast<R>(v); }\n\
static inline long mulhi(long a, long b) { return (long)((((__int128)a) * b) >> 64); }\n\
static inline ulong mulhi(ulong a, ulong b) { return (ulong)((((unsigned __int128)a) * b) >> 64); }\n";

const DRIVER: &str = r#"
int main(void) {
    unsigned long a, b;
    while (scanf("%lu %lu", &a, &b) == 2) {
        int s = kir_mul_overflows((long)a, (long)b) ? 1 : 0;
        int u = kir_mul_overflows((ulong)a, (ulong)b) ? 1 : 0;
        printf("%d %d\n", s, u);
    }
    return 0;
}
"#;

/// The edge words of both signs: the issue's set {0, ±1, MIN, MAX, ±2^31,
/// ±2^32, ±3037000499, ±3037000500} (the unsigned set reuses the
/// non-negative words and adds `u64::MAX`).
fn words() -> Vec<u64> {
    let signed = [
        0i64,
        1,
        -1,
        i64::MIN,
        i64::MAX,
        1 << 31,
        -(1i64 << 31),
        1 << 32,
        -(1i64 << 32),
        3037000499,
        -3037000499,
        3037000500,
        -3037000500,
    ];
    let unsigned = [0u64, 1, u64::MAX, 1 << 31, 1 << 32, 3037000499, 3037000500];
    let mut out: Vec<u64> = signed.iter().map(|v| *v as u64).collect();
    out.extend_from_slice(&unsigned);
    out.sort_unstable();
    out.dedup();
    out
}

/// Every pair of the edge words, the old halves-algorithm's low-half carry
/// counterexample and its boundary pairs, and 250k random words.
fn pairs() -> Vec<(u64, u64)> {
    let all = words();
    let mut pairs: Vec<(u64, u64)> = all
        .iter()
        .flat_map(|a| all.iter().map(move |b| (*a, *b)))
        .collect();
    pairs.extend_from_slice(&[
        (0xffff_ffffu64, 0x1_ffff_ffffu64),
        (0, 0),
        (0, u64::MAX),
        (u64::MAX, 0),
        (1, u64::MAX),
        (u64::MAX, 1),
        (u64::MAX, u64::MAX),
        (0xffff_ffff, 0xffff_ffff),
        (0x1_0000_0000, 0xffff_ffff),
        (0xffff_ffff, 0x1_0000_0000),
        (0x1_0000_0000, 0x1_0000_0000),
        (0x8000_0000_0000_0000, 3),
    ]);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..250_000 {
        pairs.push((next(), next()));
    }
    pairs
}

#[test]
#[ignore = "toolchain test: spawns clang++; run with scripta/toolchain-tests"]
fn the_metal_multiply_overflow_checks_match_rust_checked_mul() {
    let dir = std::env::temp_dir().join(format!("radix-metal-checked-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("checked_arith.cpp");
    let binary = dir.join("checked_arith");
    std::fs::write(
        &source,
        format!("{SHIM}{}\n{DRIVER}", Helper::CheckedArithmetic.text()),
    )
    .unwrap();
    let compiled = Command::new("clang++")
        .args(["-std=c++17", "-O1", "-w", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .expect("spawn clang++");
    assert!(
        compiled.status.success(),
        "clang++ failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let pairs = pairs();
    let input: String = pairs.iter().map(|(a, b)| format!("{a} {b}\n")).collect();
    let operands = dir.join("pairs.txt");
    std::fs::write(&operands, &input).unwrap();
    let output = Command::new(&binary)
        .stdin(std::fs::File::open(&operands).unwrap())
        .stdout(Stdio::piped())
        .output()
        .expect("run the driver");
    assert!(output.status.success(), "the driver failed");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), pairs.len(), "one line per pair");
    for ((a, b), line) in pairs.iter().zip(&lines) {
        let mut fields = line.split(' ');
        let signed = fields.next().unwrap() == "1";
        let unsigned = fields.next().unwrap() == "1";
        assert_eq!(
            signed,
            (*a as i64).checked_mul(*b as i64).is_none(),
            "signed {a} * {b}: shim said {line}"
        );
        assert_eq!(
            unsigned,
            a.checked_mul(*b).is_none(),
            "unsigned {a} * {b}: shim said {line}"
        );
    }
}
