#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kir-math-parity.XXXXXX")"
FABER_BIN="${FABER_BIN:-faber}"

cleanup() {
    if command -v trash >/dev/null 2>&1; then
        trash "$WORK_DIR" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

# 1. Build and run Rust reference dump (crates/radix-kir-math) in temp copy so Cargo.lock stays out of git.
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
mkdir -p "$WORK_DIR/rust-dump/src"
cat > "$WORK_DIR/rust-dump/Cargo.toml" <<EOF
[package]
name = "rust-dump"
version = "0.1.0"
edition = "2024"

[workspace]

[dependencies]
radix-kir-math = { path = "${REPO_ROOT}/crates/radix-kir-math" }
EOF
cp "$SCRIPT_DIR/rust-dump/src/main.rs" "$WORK_DIR/rust-dump/src/main.rs"
cargo build --quiet --manifest-path "$WORK_DIR/rust-dump/Cargo.toml" --target-dir "$WORK_DIR/rust-target"
"$WORK_DIR/rust-target/debug/rust-dump" > "$WORK_DIR/rust.dump"

# 2. Stage unmodified generated Faber package + parity driver, compile natively via CLIF, and run.
mkdir -p "$WORK_DIR/faber-pkg/src"
cp "$PKG_DIR/faber.toml" "$WORK_DIR/faber-pkg/faber.toml"
cp "$PKG_DIR/src/"*.fab "$WORK_DIR/faber-pkg/src/"
cp "$SCRIPT_DIR/faber-dump/src/main.fab" "$WORK_DIR/faber-pkg/src/main.fab"
"$FABER_BIN" build --target clif --out-dir "$WORK_DIR/bin" "$WORK_DIR/faber-pkg/src/main.fab" >/dev/null
"$WORK_DIR/bin/radix-kir-math" > "$WORK_DIR/faber.dump"

# 3. Positive control: exact byte-for-byte Prog parity (inputs, ops, IEEE-754 float bits, outputs, output_tys).
diff -u "$WORK_DIR/rust.dump" "$WORK_DIR/faber.dump"
LINE_COUNT="$(wc -l < "$WORK_DIR/rust.dump" | tr -d ' ')"
F32_COUNT="$(grep -c '^PROG f32::' "$WORK_DIR/faber.dump")"
F64_COUNT="$(grep -c '^PROG f64::' "$WORK_DIR/faber.dump")"
NONE_COUNT="$(grep -c '^NONE f64::' "$WORK_DIR/faber.dump")"
CIRC_COUNT="$(grep -c '^PROG circular::' "$WORK_DIR/faber.dump")"
echo "POSITIVE CONTROL PASSED: ${LINE_COUNT} lines, 0 diffs (f32=${F32_COUNT}, f64=${F64_COUNT}, f64_none=${NONE_COUNT}, circular=${CIRC_COUNT})"

# 4. Negative control: flip one IEEE-754 ConstFloat hex bit in a copy and assert diff detects it.
python3 - "$WORK_DIR/faber.dump" "$WORK_DIR/faber-mutated.dump" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
needle = "ConstFloat(0x"
idx = text.find(needle)
if idx < 0:
    raise SystemExit("no ConstFloat found to mutate")
pos = idx + len(needle) + 15
ch = text[pos]
rep = "0" if ch != "0" else "1"
mutated = text[:pos] + rep + text[pos+1:]
open(dst, "w").write(mutated)
PY

if diff -u "$WORK_DIR/rust.dump" "$WORK_DIR/faber-mutated.dump" >/dev/null 2>&1; then
    echo "NEGATIVE CONTROL FAILED: mutation was not detected!" >&2
    exit 1
fi
echo "NEGATIVE CONTROL PASSED: deliberate 1-bit ConstFloat mutation detected (non-zero diff)"
