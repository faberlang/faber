#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DOGFOOD_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
FIXTURES_DIR="$REPO_ROOT/emitters/cuda/tests/fixtures"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kir-tier2-parity.XXXXXX")"
FABER_BIN="${FABER_BIN:-faber}"

cleanup() {
    if command -v trash >/dev/null 2>&1; then
        trash "$WORK_DIR" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

# 1. Build and run Rust reference dump (crates/radix-kir) in temp dir so Cargo.lock stays out of git.
mkdir -p "$WORK_DIR/rust-dump/src"
cat > "$WORK_DIR/rust-dump/Cargo.toml" <<EOF
[package]
name = "rust-dump"
version = "0.1.0"
edition = "2024"

[workspace]

[dependencies]
radix-kir = { path = "${REPO_ROOT}/crates/radix-kir" }
serde_json = "1"
EOF
cp "$SCRIPT_DIR/rust-dump/src/main.rs" "$WORK_DIR/rust-dump/src/main.rs"
cargo build --quiet --manifest-path "$WORK_DIR/rust-dump/Cargo.toml" --target-dir "$WORK_DIR/rust-target"
"$WORK_DIR/rust-target/debug/rust-dump" "$FIXTURES_DIR" > "$WORK_DIR/rust.dump"

# 2. Build and run Faber dump using unmodified radix-kir + thin norma:kir bridge via CLIF.
mkdir -p "$WORK_DIR/faber-dump/src"
cat > "$WORK_DIR/faber-dump/faber.toml" <<EOF
[package]
name = "radix-kir-parity-dump"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"
library_home = "${DOGFOOD_DIR}"

[build]
kind = "bin"
target = "clif"

[locale]
locale = "en"
EOF
cp "$SCRIPT_DIR/faber-dump/src/main.fab" "$WORK_DIR/faber-dump/src/main.fab"
cp "$DOGFOOD_DIR/radix-kir-bridge/src/bridge.fab" "$WORK_DIR/faber-dump/src/bridge.fab"
"$FABER_BIN" build --target clif --out-dir "$WORK_DIR/bin" "$WORK_DIR/faber-dump" >/dev/null
"$WORK_DIR/bin/radix-kir-parity-dump" "$FIXTURES_DIR" > "$WORK_DIR/faber.dump"

# 3. Positive control: exact byte-for-byte parity across all 11 positive fixtures, 7 refusal fixtures, and helpers.
diff -u "$WORK_DIR/rust.dump" "$WORK_DIR/faber.dump"
LINE_COUNT="$(wc -l < "$WORK_DIR/rust.dump" | tr -d ' ')"
POS_DECODED="$(grep -c '^DECODED [^r]' "$WORK_DIR/faber.dump")"
REF_DECODED="$(grep -c '^DECODED refusals/' "$WORK_DIR/faber.dump")"
REF_REFUSED="$(grep -c '^REFUSED refusals/' "$WORK_DIR/faber.dump")"
echo "POSITIVE CONTROL PASSED: ${LINE_COUNT} lines, 0 diffs (positive_decoded=${POS_DECODED}, refusal_decoded=${REF_DECODED}, refusal_rejected=${REF_REFUSED})"

# 4. Negative control: mutate one IEEE-754 hex digit in faber.dump and assert diff detects it.
python3 - "$WORK_DIR/faber.dump" "$WORK_DIR/faber-mutated.dump" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
needle = "rn=0x"
idx = text.find(needle)
if idx < 0:
    raise SystemExit("no rn=0x found to mutate")
pos = idx + len(needle) + 7
ch = text[pos]
repl = "1" if ch == "0" else "0"
open(dst, "w").write(text[:pos] + repl + text[pos + 1:])
PY

if diff -q "$WORK_DIR/rust.dump" "$WORK_DIR/faber-mutated.dump" >/dev/null 2>&1; then
    echo "NEGATIVE CONTROL FAILED: mutation was not detected!" >&2
    exit 1
fi
echo "NEGATIVE CONTROL PASSED: deliberate 1-bit mutation detected with non-zero diff"
