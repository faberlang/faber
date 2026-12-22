//! The MSL decimal helper library against the reference (`radix_kir::decimal`).
//!
//! MSL is C++14 with address-space qualifiers, so the library and the KIR
//! wrappers compile unchanged as host C++ behind a small shim (`thread`
//! erased, `mulhi` over `unsigned __int128`). A driver runs every operation
//! over a spread of operands (carrier edges, scales past the carrier's powers
//! of ten, scales whose sums leave `uint`) and each result must equal the
//! reference's; a bad result is compared by its flag alone, because the value
//! of a bad decimal is unspecified.

use super::WRAPPERS;
use crate::d64_msl::D64_HELPERS;
use radix_kir::decimal::{self, Decimal, DecimalRounding};
use std::process::{Command, Stdio};

const SHIM: &str = "#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n\
#include <cstring>\n#include <algorithm>\n\
typedef unsigned long ulong;\ntypedef unsigned int uint;\n#define thread\n\
using std::max;\n\
static inline ulong mulhi(ulong a, ulong b) { return (ulong)(((unsigned __int128)a * b) >> 64); }\n";

const DRIVER: &str = r#"
int main(int argc, char** argv) {
    const char* op = argv[1];
    unsigned long lo[2], hi[2]; unsigned scale[2], bad[2];
    while (scanf("%lu %lu %u %u %lu %lu %u %u", &lo[0], &hi[0], &scale[0], &bad[0],
                 &lo[1], &hi[1], &scale[1], &bad[1]) == 8) {
        faber_d128 a = faber_d128_make(lo[0], hi[0], scale[0], bad[0]);
        faber_d128 b = faber_d128_make(lo[1], hi[1], scale[1], bad[1]);
        faber_d128 r = faber_d128_make(0ul, 0ul, 0u, 0u);
        if (!strcmp(op, "add")) r = faber_d128_add(a, b);
        else if (!strcmp(op, "sub")) r = faber_d128_sub(a, b);
        else if (!strcmp(op, "mul")) r = faber_d128_mul(a, b);
        else if (!strcmp(op, "div")) r = faber_d128_div(a, b);
        else if (!strcmp(op, "sqrt")) r = faber_d128_sqrt(a);
        else if (!strcmp(op, "neg")) r = faber_d128_negate(a);
        else if (!strcmp(op, "store")) r = kir_dec_store(a);
        else if (!strcmp(op, "cmp")) {
            int o = kir_dec_cmp(a, b);
            r = faber_d128_make((ulong)(long)o, o < 0 ? 0xFFFFFFFFFFFFFFFFul : 0ul, 0u, 0u);
        }
        else if (!strncmp(op, "to_int", 6)) r = kir_dec_to_int(a, (uint)(op[7] - '0'), op[9] == '1');
        printf("%lu %lu %u %u\n", (unsigned long)r.lo, (unsigned long)r.hi, r.scale, r.bad);
    }
    return 0;
}
"#;

fn operands() -> Vec<Decimal> {
    let mantissas: [i128; 23] = [
        0,
        1,
        -1,
        2,
        3,
        5,
        6,
        7,
        8,
        -5,
        15,
        25,
        12_345_678_901_234_567_890,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        100_000_000_000_000_000_005,
        10i128.pow(37),
        -(10i128.pow(37)),
        i128::MAX,
        i128::MAX / 3,
        i128::MIN / 3,
        999_999_999_999,
        123_456_789,
    ];
    let scales = [
        0u32,
        1,
        76,
        77,
        8,
        9,
        16,
        17,
        24,
        37,
        38,
        39,
        40,
        47,
        200,
        1 << 31,
        u32::MAX,
    ];
    let mut out = Vec::new();
    for mantissa in mantissas {
        for scale in scales {
            out.push(Decimal {
                value: mantissa,
                scale,
                bad: false,
            });
        }
    }
    out.push(Decimal {
        value: 4,
        scale: 8,
        bad: true,
    });
    out
}

fn pairs() -> Vec<(Decimal, Decimal)> {
    let all = operands();
    let mut state = 0x5eedu64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as usize
    };
    let mut pairs: Vec<(Decimal, Decimal)> = (0..4000)
        .map(|_| (all[next() % all.len()], all[next() % all.len()]))
        .collect();
    for value in &all {
        pairs.push((*value, all[0]));
        pairs.push((all[0], *value));
        pairs.push((
            *value,
            Decimal {
                value: 3,
                scale: 0,
                bad: false,
            },
        ));
    }
    pairs
}

fn word(d: Decimal) -> String {
    let bits = d.value as u128;
    format!(
        "{} {} {} {}",
        bits as u64,
        (bits >> 64) as u64,
        d.scale,
        u32::from(d.bad)
    )
}

#[test]
#[ignore = "toolchain test: spawns clang++; run with scripta/toolchain-tests"]
fn the_metal_decimal_library_matches_the_reference() {
    let dir = std::env::temp_dir().join(format!("radix-metal-decimal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("decimal.cpp");
    let binary = dir.join("decimal");
    std::fs::write(
        &source,
        format!("{SHIM}{D64_HELPERS}\n{WRAPPERS}\n{DRIVER}"),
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
    let input: String = pairs
        .iter()
        .map(|(a, b)| format!("{} {}\n", word(*a), word(*b)))
        .collect();
    let operands = dir.join("operands.txt");
    std::fs::write(&operands, &input).unwrap();
    let run = |op: &str| -> Vec<Decimal> {
        let output = Command::new(&binary)
            .arg(op)
            .stdin(std::fs::File::open(&operands).unwrap())
            .stdout(Stdio::piped())
            .output()
            .expect("run the driver");
        assert!(output.status.success(), "{op}: the driver failed");
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|line| {
                let mut words = line.split(' ');
                let lo: u64 = words.next().unwrap().parse().unwrap();
                let hi: u64 = words.next().unwrap().parse().unwrap();
                Decimal {
                    value: ((u128::from(hi) << 64) | u128::from(lo)) as i128,
                    scale: words.next().unwrap().parse().unwrap(),
                    bad: words.next().unwrap().parse::<u32>().unwrap() != 0,
                }
            })
            .collect()
    };
    let check = |name: &str, reference: &dyn Fn(Decimal, Decimal) -> Decimal| {
        let got = run(name);
        assert_eq!(got.len(), pairs.len(), "{name}: one line per pair");
        for ((a, b), got) in pairs.iter().zip(got) {
            let want = reference(*a, *b);
            let same = if want.bad {
                got.bad
            } else {
                !got.bad && got.value == want.value && got.scale == want.scale
            };
            assert!(
                same,
                "{name}({a:?}, {b:?}): the library gave {got:?}, the reference {want:?}"
            );
        }
    };
    check("add", &decimal::add);
    check("sub", &decimal::sub);
    check("mul", &decimal::mul);
    check("div", &decimal::div);
    check("sqrt", &|a, _| decimal::sqrt(a));
    check("neg", &|a, _| decimal::neg(a));
    check("store", &|a, _| decimal::store(a));
    check("cmp", &|a, b| Decimal {
        value: decimal::compare(a, b) as i128,
        scale: 0,
        bad: false,
    });
    for (mode, rounding) in [
        (0, DecimalRounding::Trunc),
        (1, DecimalRounding::Floor),
        (2, DecimalRounding::Ceil),
        (3, DecimalRounding::HalfEven),
    ] {
        for unsigned in [false, true] {
            check(
                &format!("to_int {mode} {}", u8::from(unsigned)),
                &move |a, _| decimal::to_integer(a, rounding, unsigned),
            );
        }
    }
    let _ = std::fs::remove_file(&source);
    let _ = std::fs::remove_file(&binary);
    let _ = std::fs::remove_file(&operands);
    let _ = std::fs::remove_dir(&dir);
}
