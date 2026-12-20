#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DOGFOOD_DIR="$(cd "$PKG_DIR/.." && pwd)"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cuda-tier1-parity.XXXXXX")"
FABER_BIN="${FABER_BIN:-faber}"
GOLDEN_SHA256="8beb3abd6ac368b1161058f11ff3412f4311b868b084b77bcccf6dd75ccdbbd7"
EXPECTED_LINES="9430"

cleanup() {
    if command -v trash >/dev/null 2>&1; then
        trash "$WORK_DIR" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

# 1. Stage unmodified mechanically imported Faber package + parity driver, compile natively via CLIF, and run.
mkdir -p "$WORK_DIR/faber-pkg/src"
cp "$PKG_DIR/faber.toml" "$WORK_DIR/faber-pkg/faber.toml"
cp "$PKG_DIR/src/"*.fab "$WORK_DIR/faber-pkg/src/"
cp "$SCRIPT_DIR/faber-dump/src/main.fab" "$WORK_DIR/faber-pkg/src/main.fab"
"$FABER_BIN" build --target clif --library-home "$DOGFOOD_DIR" --out-dir "$WORK_DIR/bin" "$WORK_DIR/faber-pkg/src/main.fab" >/dev/null
"$WORK_DIR/bin/cuda-tier1" > "$WORK_DIR/faber.dump"

ACTUAL_LINES="$(wc -l < "$WORK_DIR/faber.dump" | tr -d ' ')"
ACTUAL_SHA256="$(sha256_file "$WORK_DIR/faber.dump")"
EXP_F32_COUNT="$(grep -c '^=== EXPAND f32::' "$WORK_DIR/faber.dump")"
EXP_F64_COUNT="$(grep -c '^=== EXPAND f64::' "$WORK_DIR/faber.dump")"
EXP_CIRC_COUNT="$(grep -c '^=== EXPAND circular::' "$WORK_DIR/faber.dump")"

# 2. Positive control: full differential parity against reference Rust crate when CUDA_REF_CRATE_DIR is set,
#    otherwise standalone golden SHA-256 + self-consistency verification.
if [ -n "${CUDA_REF_CRATE_DIR:-}" ]; then
    mkdir -p "$WORK_DIR/cuda-ref/src/bin"
    cp -R "$CUDA_REF_CRATE_DIR/src" "$WORK_DIR/cuda-ref/"
    cp "$CUDA_REF_CRATE_DIR/Cargo.toml" "$WORK_DIR/cuda-ref/Cargo.toml"
    cp "$CUDA_REF_CRATE_DIR/Cargo.lock" "$WORK_DIR/cuda-ref/Cargo.lock"

    python3 - "$WORK_DIR/cuda-ref" <<'PY'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
lib_rs = root / "src" / "lib.rs"
text = lib_rs.read_text()
for mod in ("types", "fmod", "decimal_asm"):
    text = re.sub(rf"^mod {mod};$", f"pub mod {mod};", text, flags=re.M)
lib_rs.write_text(text)

for rel, fns in [
    ("src/types.rs", ("float_literal", "double_literal")),
    ("src/fmod.rs", ("library_f32", "library")),
    ("src/decimal_asm.rs", ("library",)),
]:
    p = root / rel
    t = p.read_text()
    for fn in fns:
        t = re.sub(rf"^pub\(crate\) fn {fn}\b", f"pub fn {fn}", t, flags=re.M)
    p.write_text(t)

cargo = root / "Cargo.toml"
ct = cargo.read_text()
ct = re.sub(r"\[\[test\]\][\s\S]*?(?=\[\[|\Z)", "", ct)
pkg_name = re.search(r'^name\s*=\s*"([^"]+)"', ct, flags=re.M).group(1).replace("-", "_")
ct += '\n[[bin]]\nname = "tier1_dump"\npath = "src/bin/tier1_dump.rs"\n'
cargo.write_text(ct)

driver = f"""use {pkg_name}::{{decimal_asm, expand, fmod, types}};
use radix_kir_math::{{Function, Prog, Ty}};

fn fmt_ty(t: Ty) -> &'static str {{
    match t {{
        Ty::F32 => "F32",
        Ty::F64 => "F64",
        Ty::U32 => "U32",
        Ty::I32 => "I32",
        Ty::U64 => "U64",
        Ty::Bool => "Bool",
    }}
}}

fn fn_name(f: Function) -> &'static str {{
    match f {{
        Function::Exp => "exp",
        Function::Exp2 => "exp2",
        Function::Log => "log",
        Function::Log2 => "log2",
        Function::Sin => "sin",
        Function::Cos => "cos",
        Function::Tanh => "tanh",
        Function::Erf => "erf",
        Function::Pow => "pow",
        Function::Rsqrt => "rsqrt",
        Function::Atan2 => "atan2",
    }}
}}

fn dump_expand(label: &str, prog: &Prog) {{
    let (lines, outs) = expand::lines(prog);
    println!("=== EXPAND {{label}} ===");
    for line in lines {{
        println!("{{line}}");
    }}
    let out_str: Vec<String> = outs
        .into_iter()
        .map(|(n, t)| format!("{{n}}:{{}}", fmt_ty(t)))
        .collect();
    println!("OUTS {{}}", out_str.join(","));
}}

fn main() {{
    println!("=== FLOAT_LITERAL ===");
    let f32s: [f32; 10] = [
        0.0_f32,
        -0.0_f32,
        1.0_f32,
        -1.0_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0_f32 / 0.0_f32,
        1.17549435e-38_f32,
        1.0e-40_f32,
        std::f32::consts::PI,
    ];
    for x in f32s {{
        println!("{{}}", types::float_literal(x));
    }}

    println!("=== DOUBLE_LITERAL ===");
    let f64s: [f64; 10] = [
        0.0_f64,
        -0.0_f64,
        1.0_f64,
        -1.0_f64,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0_f64 / 0.0_f64,
        2.2250738585072014e-308_f64,
        1.0e-310_f64,
        std::f64::consts::PI,
    ];
    for x in f64s {{
        println!("{{}}", types::double_literal(x));
    }}

    println!("=== FMOD_F32 ===");
    print!("{{}}", fmod::library_f32());
    println!("=== FMOD_F64 ===");
    print!("{{}}", fmod::library());
    println!("=== DECIMAL_ASM ===");
    print!("{{}}", decimal_asm::library());

    let all_fns = [
        Function::Exp,
        Function::Exp2,
        Function::Log,
        Function::Log2,
        Function::Sin,
        Function::Cos,
        Function::Tanh,
        Function::Erf,
        Function::Pow,
        Function::Rsqrt,
        Function::Atan2,
    ];
    for f in all_fns {{
        dump_expand(&format!("f32::{{}}", fn_name(f)), &f.expand_f32());
    }}
    for f in all_fns {{
        if let Some(p) = f.expand_f64() {{
            dump_expand(&format!("f64::{{}}", fn_name(f)), &p);
        }}
    }}
    dump_expand("f32::sincos", &radix_kir_math::f32::sincos());
    dump_expand("circular::sincos", &radix_kir_math::circular::sincos());
}}
"""
(root / "src" / "bin" / "tier1_dump.rs").write_text(driver)
PY

    cargo build --quiet --locked --manifest-path "$WORK_DIR/cuda-ref/Cargo.toml" --bin tier1_dump --target-dir "$WORK_DIR/rust-target"
    "$WORK_DIR/rust-target/debug/tier1_dump" > "$WORK_DIR/rust.dump"
    diff -u "$WORK_DIR/rust.dump" "$WORK_DIR/faber.dump"
    REF_SHA256="$(sha256_file "$WORK_DIR/rust.dump")"
    if [ "$REF_SHA256" != "$GOLDEN_SHA256" ]; then
        echo "GOLDEN SHA256 MISMATCH: expected=$GOLDEN_SHA256 actual=$REF_SHA256" >&2
        exit 1
    fi
    echo "POSITIVE CONTROL PASSED (differential vs reference Rust crate): ${ACTUAL_LINES} lines, 0 diffs, sha256=${ACTUAL_SHA256} (expand f32=${EXP_F32_COUNT}, f64=${EXP_F64_COUNT}, circular=${EXP_CIRC_COUNT})"
    BASELINE="$WORK_DIR/rust.dump"
else
    if [ "$ACTUAL_LINES" != "$EXPECTED_LINES" ]; then
        echo "LINE COUNT MISMATCH: expected=$EXPECTED_LINES actual=$ACTUAL_LINES" >&2
        exit 1
    fi
    if [ "$ACTUAL_SHA256" != "$GOLDEN_SHA256" ]; then
        echo "GOLDEN SHA256 MISMATCH: expected=$GOLDEN_SHA256 actual=$ACTUAL_SHA256" >&2
        exit 1
    fi
    echo "POSITIVE CONTROL PASSED (standalone golden SHA-256): ${ACTUAL_LINES} lines, sha256=${ACTUAL_SHA256} (expand f32=${EXP_F32_COUNT}, f64=${EXP_F64_COUNT}, circular=${EXP_CIRC_COUNT})"
    BASELINE="$WORK_DIR/faber.dump"
fi

# 3. Negative control: flip one emitted PTX instruction and confirm non-zero diff detection.
python3 - "$WORK_DIR/faber.dump" "$WORK_DIR/faber-mutated.dump" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
needle = "add.u64 %rd"
idx = text.find(needle)
if idx < 0:
    raise SystemExit("no add.u64 instruction found to mutate")
mutated = text[:idx] + "sub.u64 %rd" + text[idx + len(needle):]
open(dst, "w").write(mutated)
PY

if diff -u "$BASELINE" "$WORK_DIR/faber-mutated.dump" >/dev/null 2>&1; then
    echo "NEGATIVE CONTROL FAILED: PTX instruction mutation was not detected!" >&2
    exit 1
fi
MUT_SHA256="$(sha256_file "$WORK_DIR/faber-mutated.dump")"
if [ "$MUT_SHA256" = "$GOLDEN_SHA256" ]; then
    echo "NEGATIVE CONTROL FAILED: mutated SHA-256 matched golden!" >&2
    exit 1
fi
echo "NEGATIVE CONTROL PASSED: deliberate PTX instruction mutation detected (add.u64 -> sub.u64, non-zero diff)"
