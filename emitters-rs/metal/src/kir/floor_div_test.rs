//! Exercise the emitted signed 64-bit helpers as host C++.
use super::Helper;
use std::process::Command;

#[test]
#[ignore = "toolchain test: spawns clang++"]
fn metal_floor_helpers_match_floor_references() {
    let dir = std::env::temp_dir().join(format!("radix-metal-floor-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("floor.cpp");
    let binary = dir.join("floor");
    let driver = r#"
#include <cstdio>
int main() {
    long a, b;
    while (scanf("%ld %ld", &a, &b) == 2)
        printf("%ld %ld\n", kir_floor_div(a, b), kir_floor_rem(a, b));
}
"#;
    std::fs::write(
        &source,
        format!(
            "{}{}{}",
            Helper::FloorDiv.text(),
            Helper::FloorRem.text(),
            driver
        ),
    )
    .unwrap();
    let compiled = Command::new("clang++")
        .args(["-std=c++17", "-O1", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let values = [i64::MIN, i64::MIN + 1, -7, -3, -1, 0, 1, 2, 3, 7, i64::MAX];
    let pairs: Vec<_> = values
        .into_iter()
        .flat_map(|a| values.into_iter().map(move |b| (a, b)))
        .collect();
    let input = dir.join("input");
    std::fs::write(
        &input,
        pairs
            .iter()
            .map(|(a, b)| format!("{a} {b}\n"))
            .collect::<String>(),
    )
    .unwrap();
    let output = Command::new(&binary)
        .stdin(std::fs::File::open(input).unwrap())
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), pairs.len());
    for ((a, b), line) in pairs.into_iter().zip(lines) {
        let actual: Vec<i64> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let (quotient, remainder) = if b == 0 || (a == i64::MIN && b == -1) {
            (0, 0)
        } else {
            let (a, b) = (i128::from(a), i128::from(b));
            let mut q = a / b;
            let mut r = a % b;
            if r != 0 && (r < 0) != (b < 0) {
                q -= 1;
                r += b;
            }
            (q as i64, r as i64)
        };
        assert_eq!(actual, [quotient, remainder], "{a} / {b}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "toolchain test: spawns clang++"]
fn metal_floor32_helpers_match_floor_references() {
    let dir = std::env::temp_dir().join(format!("radix-metal-floor32-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("floor.cpp");
    let binary = dir.join("floor");
    let driver = r#"
#include <cstdio>
int main() {
    int a, b;
    while (scanf("%d %d", &a, &b) == 2)
        printf("%ld %d\n", kir_floor_div32(a, b), kir_floor_rem32(a, b));
}
"#;
    std::fs::write(
        &source,
        format!(
            "{}{}{}",
            Helper::FloorDiv32.text(),
            Helper::FloorRem32.text(),
            driver
        ),
    )
    .unwrap();
    let compiled = Command::new("clang++")
        .args(["-std=c++17", "-O1", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let values = [i32::MIN, i32::MIN + 1, -7, -3, -1, 0, 1, 2, 3, 7, i32::MAX];
    let pairs: Vec<_> = values
        .into_iter()
        .flat_map(|a| values.into_iter().map(move |b| (a, b)))
        .collect();
    let input = dir.join("input");
    std::fs::write(
        &input,
        pairs
            .iter()
            .map(|(a, b)| format!("{a} {b}\n"))
            .collect::<String>(),
    )
    .unwrap();
    let output = Command::new(&binary)
        .stdin(std::fs::File::open(input).unwrap())
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), pairs.len());
    for ((a, b), line) in pairs.into_iter().zip(lines) {
        let actual: Vec<i64> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let (quotient, remainder) = if b == 0 {
            (0, 0)
        } else {
            let (a, b) = (i128::from(a), i128::from(b));
            let mut q = a / b;
            let mut r = a % b;
            if r != 0 && (r < 0) != (b < 0) {
                q -= 1;
                r += b;
            }
            (q as i64, r as i64)
        };
        assert_eq!(actual, [quotient, remainder], "{a} / {b}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "toolchain test: spawns clang++"]
fn metal_div_ceil_matches_wide_reference() {
    let dir = std::env::temp_dir().join(format!("radix-metal-ceil-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("ceil.cpp");
    let binary = dir.join("ceil");
    let driver = r#"
#include <cstdio>
using uint = unsigned int;
"#;
    let main = r#"
int main() {
    unsigned a, b;
    while (scanf("%u %u", &a, &b) == 2)
        printf("%u\n", kir_div_ceil(a, b));
}
"#;
    std::fs::write(&source, format!("{driver}{}{main}", Helper::DivCeil.text())).unwrap();
    let compiled = Command::new("clang++")
        .args(["-std=c++17", "-O1", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let values = [0u32, 1, 2, 3, 7, 8, 9, u32::MAX - 1, u32::MAX];
    let divisors = [1u32, 2, 3, 8, 0x8000_0000, u32::MAX];
    let pairs: Vec<_> = values
        .into_iter()
        .flat_map(|a| divisors.into_iter().map(move |b| (a, b)))
        .collect();
    let input = dir.join("input");
    std::fs::write(
        &input,
        pairs
            .iter()
            .map(|(a, b)| format!("{a} {b}\n"))
            .collect::<String>(),
    )
    .unwrap();
    let output = Command::new(&binary)
        .stdin(std::fs::File::open(input).unwrap())
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), pairs.len());
    for ((a, b), line) in pairs.into_iter().zip(lines) {
        let actual: u64 = line.parse().unwrap();
        let (a, b) = (u64::from(a), u64::from(b));
        assert_eq!(actual, (a + b - 1) / b, "{a} / {b}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
