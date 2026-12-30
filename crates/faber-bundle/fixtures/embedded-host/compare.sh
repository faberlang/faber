#!/bin/sh
# Compare already-built executables. This script never invokes Cargo.
set -eu
if [ "$#" -ne 4 ]; then
    echo "usage: compare.sh STOCK HOST REPOSITORY OUTPUT_DIRECTORY" >&2
    exit 64
fi
stock=$1
host=$2
repo=$3
out=$4
case "$stock:$host:$repo:$out" in
    /*:/*:/*:/*) ;;
    *) echo "all paths must be absolute" >&2; exit 64 ;;
esac
if [ -e "$out" ]; then
    echo "output directory already exists: $out" >&2
    exit 64
fi
mkdir -p "$out"
cd "$repo"
valid="$repo/corpus/reference/keyword/incipit/salve-munde.fab"
invalid="$repo/corpus/reference/reject/math-word/variable-prefix.fab"

# Capture status as well as both streams; neither host's failure can be hidden.
compare() {
    label=$1
    expected=$2
    shift 2
    stock_status=0
    "$stock" "$@" </dev/null >"$out/$label.stock.out" 2>"$out/$label.stock.err" || stock_status=$?
    host_status=0
    "$host" compiler "$@" </dev/null >"$out/$label.host.out" 2>"$out/$label.host.err" || host_status=$?
    if [ "$stock_status" -ne "$host_status" ] || [ "$stock_status" -ne "$expected" ]; then
        echo "$label: stock=$stock_status host=$host_status expected=$expected" >&2
        exit 1
    fi
    cmp "$out/$label.stock.out" "$out/$label.host.out"
    cmp "$out/$label.stock.err" "$out/$label.host.err"
    echo "PASS $label"
}
compare targets 0 targets --json
emitters=$(sed -n 's/.*"in_process_emitters":\[\([^]]*\)\].*/\1/p' "$out/targets.stock.out")
for target in amd basic c cuda fortran go haskell isa metal pascal python rust swift ts wasm wgsl; do
    if ! printf '%s\n' "$emitters" | grep -F "\"$target\"" >/dev/null; then
        echo "missing in-process emitter: $target" >&2
        exit 1
    fi
done
compare target-providers 0 targets
grep 'plugin=in-process://faber-emit-rust' "$out/target-providers.stock.out" >/dev/null
grep 'plugin=in-process://faber-emit-rust' "$out/target-providers.host.out" >/dev/null
compare help 0 --help
compare valid 0 check --no-diagnostics "$valid"
# Refusal codes may evolve, but both must reject and match.
stock_status=0
"$stock" check --no-diagnostics "$invalid" >"$out/reject.stock.out" 2>"$out/reject.stock.err" || stock_status=$?
host_status=0
"$host" compiler check --no-diagnostics "$invalid" >"$out/reject.host.out" 2>"$out/reject.host.err" || host_status=$?
[ "$stock_status" -ne 0 ] && [ "$stock_status" -eq "$host_status" ]
cmp "$out/reject.stock.out" "$out/reject.host.out"
cmp "$out/reject.stock.err" "$out/reject.host.err"
grep 'E0504' "$out/reject.stock.err" >/dev/null
echo 'PASS rejected check'
compare emit 0 emit -t rust "$valid"
[ -s "$out/emit.stock.out" ]
grep 'fn ' "$out/emit.stock.out" >/dev/null
# Use the same source for each redirected stdin invocation.
stock_status=0
"$stock" check --no-diagnostics - <"$valid" >"$out/stdin.stock.out" 2>"$out/stdin.stock.err" || stock_status=$?
host_status=0
"$host" compiler check --no-diagnostics - <"$valid" >"$out/stdin.host.out" 2>"$out/stdin.host.err" || host_status=$?
[ "$stock_status" -eq 0 ] && [ "$host_status" -eq 0 ]
cmp "$out/stdin.stock.out" "$out/stdin.host.out"
cmp "$out/stdin.stock.err" "$out/stdin.host.err"
echo 'PASS stdin'
# Existing shell CLI test program: arguments after -e are passed verbatim.
program='import from "norma:process"
main {
    let list<string> argv ← process.argv()
    for from argv let a {
        print a
    }
}'
compare shell-args 0 shell -e "$program" --help -l la 'value with spaces'
printf '%s\n' --help -l la 'value with spaces' >"$out/shell.expected"
cmp "$out/shell.expected" "$out/shell-args.stock.out"
# A corpus case launches a child `run`; trace proves the host prefix was used.
"$stock" corpus --target clif-jit "$valid" >"$out/nested.stock.out" 2>"$out/nested.stock.err"
FABER_HOST_TRACE="$out/host.trace" "$host" compiler corpus --target clif-jit "$valid" >"$out/nested.host.out" 2>"$out/nested.host.err"
grep '"status":"pass"' "$out/nested.stock.out" >/dev/null
grep '"status":"pass"' "$out/nested.host.out" >/dev/null
[ "$(wc -l <"$out/host.trace")" -ge 2 ]
echo 'PASS nested helper (both passed; host reentered)'
# Stock help demonstrates the command exists without running a real update.
"$stock" update --help >"$out/update.stock.out" 2>"$out/update.stock.err"
host_status=0
"$host" compiler update >"$out/update.host.out" 2>"$out/update.host.err" || host_status=$?
[ "$host_status" -eq 77 ]
grep 'host refused command' "$out/update.host.err" >/dev/null
echo 'PASS host refusal'
echo "Inspect emitted Rust: $out/emit.stock.out"
