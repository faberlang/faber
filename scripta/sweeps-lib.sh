# Sourced helper for the opt-in sweep scripts (scripta/corpus-sweeps,
# scripta/norma-sweeps): each sweep is an `#[ignore]` test that walks a whole
# tree and checks every file in it, run here by exact name.
#
# The sourcing script defines:
#   SWEEPS        array of sweep names, in run order
#   SWEEPS_TITLE  label for the summary line
#   describe NAME   print a one-line description; non-zero for an unknown name
#   run_sweep NAME  run the sweep (usually through `ignored`)
# then calls: sweeps_main "$@"

source "$(dirname "${BASH_SOURCE[0]}")/test-ran-guard.sh"

# Run one ignored test by exact name; the last argument is the test path, the
# rest select the package and target. Fails when the name matches no test.
ignored() {
  local name="${*: -1}"
  local selectors=("${@:1:$#-1}")
  run_tests_nonempty cargo test "${selectors[@]}" -- --ignored --exact --nocapture "$name"
}

# Usage: SCRIPT [--list] [NAME...]; no names runs every sweep. A failing sweep
# fails the run; the remaining sweeps still run. Prints each sweep's wall time.
sweeps_main() {
  if [[ "${1:-}" == "--list" ]]; then
    local sweep
    for sweep in "${SWEEPS[@]}"; do
      printf '%-24s %s\n' "$sweep" "$(describe "$sweep")"
    done
    return 0
  fi

  local selected=("$@")
  if [[ ${#selected[@]} -eq 0 ]]; then
    selected=("${SWEEPS[@]}")
  fi
  local sweep
  for sweep in "${selected[@]}"; do
    if ! describe "$sweep" >/dev/null; then
      echo "unknown sweep: $sweep (see $0 --list)" >&2
      return 64
    fi
  done

  local failed=() summary=() started verdict
  for sweep in "${selected[@]}"; do
    echo "=== $sweep: $(describe "$sweep") ==="
    started=$SECONDS
    if run_sweep "$sweep"; then
      verdict=ok
    else
      verdict=FAILED
      failed+=("$sweep")
    fi
    summary+=("$(printf '%-24s %-6s %4ds' "$sweep" "$verdict" $((SECONDS - started)))")
  done

  echo "=== $SWEEPS_TITLE ==="
  printf '%s\n' "${summary[@]}"
  if [[ ${#failed[@]} -gt 0 ]]; then
    echo "failed: ${failed[*]}" >&2
    return 1
  fi
}
