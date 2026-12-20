#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SLICE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/isa-slice-parity.XXXXXX")"
FABER_BIN="${FABER_BIN:-faber}"
LIB_HOME_ARGS=()
if [[ -n "${FABER_LIBRARY_HOME:-}" ]]; then
    LIB_HOME_ARGS=(--library-home "$FABER_LIBRARY_HOME")
fi

cleanup() {
    if command -v trash >/dev/null 2>&1; then
        trash "$WORK_DIR" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

# 1. Stage unmodified generated isa-macho package + parity driver, compile natively via CLIF, and run.
mkdir -p "$WORK_DIR/macho/src"
cp "$SLICE_DIR/isa-macho/faber.toml" "$WORK_DIR/macho/faber.toml"
cp "$SLICE_DIR/isa-macho/src/"*.fab "$WORK_DIR/macho/src/"
cp "$SCRIPT_DIR/faber-macho/src/main.fab" "$WORK_DIR/macho/src/main.fab"
"$FABER_BIN" build "${LIB_HOME_ARGS[@]}" --target clif --out-dir "$WORK_DIR/bin" "$WORK_DIR/macho/src/main.fab" >/dev/null
"$WORK_DIR/bin/isa-macho" > "$WORK_DIR/faber.dump"

# 2. Stage unmodified generated isa-core-slice package + parity driver, compile natively via CLIF, and run.
mkdir -p "$WORK_DIR/core/src"
cp "$SLICE_DIR/isa-core-slice/faber.toml" "$WORK_DIR/core/faber.toml"
cp "$SLICE_DIR/isa-core-slice/src/"*.fab "$WORK_DIR/core/src/"
cp "$SCRIPT_DIR/faber-core/src/main.fab" "$WORK_DIR/core/src/main.fab"
"$FABER_BIN" build "${LIB_HOME_ARGS[@]}" --target clif --out-dir "$WORK_DIR/bin" "$WORK_DIR/core/src/main.fab" >/dev/null
"$WORK_DIR/bin/isa-core-slice" >> "$WORK_DIR/faber.dump"

# 3. Positive control: exact byte-for-byte parity vs Rust reference golden (Mach-O .o bytes + align_up + TrapKind + parallel copy resolution).
diff -u "$SCRIPT_DIR/expected.dump" "$WORK_DIR/faber.dump"
LINE_COUNT="$(wc -l < "$SCRIPT_DIR/expected.dump" | tr -d ' ')"
OBJ_COUNT="$(grep -c '^OBJ ' "$WORK_DIR/faber.dump")"
ALIGN_COUNT="$(grep -c '^ALIGN ' "$WORK_DIR/faber.dump")"
TRAP_COUNT="$(grep -c '^TRAP ' "$WORK_DIR/faber.dump")"
RPC_COUNT="$(grep -c '^RPC ' "$WORK_DIR/faber.dump")"
ORDER_COUNT="$(grep -c '^ORDER ' "$WORK_DIR/faber.dump")"
FRAME_COUNT="$(grep -c '^FRAME ' "$WORK_DIR/faber.dump")"
PLAN_COUNT="$(grep -c '^PLAN ' "$WORK_DIR/faber.dump")"
OPT_COUNT="$(grep -c '^OPT ' "$WORK_DIR/faber.dump")"
echo "POSITIVE CONTROL PASSED: ${LINE_COUNT} lines, 0 diffs (obj=${OBJ_COUNT}, align=${ALIGN_COUNT}, trap=${TRAP_COUNT}, rpc=${RPC_COUNT}, order=${ORDER_COUNT}, frame=${FRAME_COUNT}, plan=${PLAN_COUNT}, opt=${OPT_COUNT})"

# 4. Negative control A: flip one hex nibble in Mach-O .o payload and assert diff detects it.
python3 - "$WORK_DIR/faber.dump" "$WORK_DIR/faber-mutated-obj.dump" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
lines = open(src).read().splitlines(True)
for i, line in enumerate(lines):
    if line.startswith("OBJ full_relocs "):
        pos = line.index("hex=") + 4 + 20
        ch = line[pos]
        rep = "0" if ch != "0" else "1"
        lines[i] = line[:pos] + rep + line[pos + 1:]
        break
else:
    raise SystemExit("no OBJ full_relocs line found to mutate")
open(dst, "w").write("".join(lines))
PY

if diff -u "$SCRIPT_DIR/expected.dump" "$WORK_DIR/faber-mutated-obj.dump" >/dev/null 2>&1; then
    echo "NEGATIVE CONTROL A FAILED: Mach-O object byte mutation was not detected!" >&2
    exit 1
fi
echo "NEGATIVE CONTROL A PASSED: deliberate 1-nibble Mach-O .o mutation detected (non-zero diff)"

# 5. Negative control B: swap two CopyStep entries in resolve_parallel_copies output and assert diff detects it.
python3 - "$WORK_DIR/faber.dump" "$WORK_DIR/faber-mutated-rpc.dump" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
needle = "RPC swap Save(0),Move(8,0),Restore(8)"
replacement = "RPC swap Move(8,0),Save(0),Restore(8)"
if needle not in text:
    raise SystemExit("no RPC swap line found to mutate")
open(dst, "w").write(text.replace(needle, replacement, 1))
PY

if diff -u "$SCRIPT_DIR/expected.dump" "$WORK_DIR/faber-mutated-rpc.dump" >/dev/null 2>&1; then
    echo "NEGATIVE CONTROL B FAILED: resolve_parallel_copies mutation was not detected!" >&2
    exit 1
fi
echo "NEGATIVE CONTROL B PASSED: deliberate CopyStep order mutation detected (non-zero diff)"

# 6. Negative control C: perturb one frame_size byte in FrameLayout::compute output and assert diff detects it.
python3 - "$WORK_DIR/faber.dump" "$WORK_DIR/faber-mutated-frame.dump" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
needle = "FRAME a slots=0:0,1:8,2:16 vals=0:24,1:32,2:48 region=24 size=64"
replacement = "FRAME a slots=0:0,1:8,2:16 vals=0:24,1:32,2:48 region=24 size=72"
if needle not in text:
    raise SystemExit("no FRAME a line found to mutate")
open(dst, "w").write(text.replace(needle, replacement, 1))
PY

if diff -u "$SCRIPT_DIR/expected.dump" "$WORK_DIR/faber-mutated-frame.dump" >/dev/null 2>&1; then
    echo "NEGATIVE CONTROL C FAILED: FrameLayout::compute mutation was not detected!" >&2
    exit 1
fi
echo "NEGATIVE CONTROL C PASSED: deliberate FrameLayout frame_size mutation detected (non-zero diff)"

# 7. Negative control D: perturb one register assignment in AllocPlan::optimized_with_config output and assert diff detects it.
python3 - "$WORK_DIR/faber.dump" "$WORK_DIR/faber-mutated-opt.dump" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
needle = "OPT a slots=0:R(1),1:R(0),2:S(0) vals=0:R(2),6:R(3) region=8 size=16"
replacement = "OPT a slots=0:R(0),1:R(1),2:S(0) vals=0:R(2),6:R(3) region=8 size=16"
if needle not in text:
    raise SystemExit("no OPT a line found to mutate")
open(dst, "w").write(text.replace(needle, replacement, 1))
PY

if diff -u "$SCRIPT_DIR/expected.dump" "$WORK_DIR/faber-mutated-opt.dump" >/dev/null 2>&1; then
    echo "NEGATIVE CONTROL D FAILED: AllocPlan::optimized_with_config mutation was not detected!" >&2
    exit 1
fi
echo "NEGATIVE CONTROL D PASSED: deliberate optimized_with_config register-assignment mutation detected (non-zero diff)"
