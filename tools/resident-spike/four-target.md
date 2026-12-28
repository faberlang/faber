# Four-target corpus comparison

This opt-in local driver compares four sequential independent corpus invocations
(`isa`, `clif-jit`, `c`, `go`) with one unified invocation. It uses an existing
optimized binary, never builds it, and runs the actual `corpus/reference` suite
in place. Run from the repository root with `jq`, `ps`, `awk`, Perl with its core JSON and time modules, and `shasum`
available. The output directory must not exist. Supply an absolute binary path;
record its source revision separately, since version and hash do not establish it.
Inspect `targets.txt` for provider identity before interpreting results.

```sh
# Preflight discovers the selection and records the binary identity; no cases run.
tools/resident-spike/four-target-run "$BIN" target/preflight 1 forward size-law --dry-run
# Focused runs. Repeat with 1 and 4 workers and forward and reverse order.
tools/resident-spike/four-target-run "$BIN" target/run-forward-1 1 forward size-law
tools/resident-spike/four-target-run "$BIN" target/run-reverse-4 4 reverse size-law
```

A filter is an ID substring, as in `faber corpus --filter`; use `'*'` or an
empty string to select the full suite, only when deliberately authorized. The
runner checks the actual emitted case order against its independent discovery.
Reverse requires a binary containing the `FABER_CORPUS_REVERSE=1` support in
this change. An older binary cannot demonstrate reverse execution; a multi-case
reverse run fails the order check instead of silently measuring forward order.
The switch leaves the default ascending order unchanged and is shared by both
execution paths. Selection uses the original paths, so sibling resources and
relative imports resolve normally. Preflight rejects unexpected case/package
manifests rather than silently misdiscovering them.

For unified incremental cache experiments, pass `--cache-dir` followed by an absolute cache directory. Choose a new empty directory for a cold run, repeat with the
same directory for warm evidence, then edit a selected input and repeat for an
edit run. Restore the input after the experiment. Do not share a cache between
concurrent runs. The independent invocations do not use this unified cache;
other compiler and OS caches can still be warm. Check the saved cache telemetry
and miss reasons before describing a run as a hit; absence means unavailable.

Pass `--static-preflight` to forward that optional flag to the unified invocation
when the chosen binary supports it; unsupported binaries report an error.

Each target's JSONL retains original case and target keys, status, refusal,
reason, phase, summary and any cache data. The comparator rejects missing,
duplicate or different status/refusal-class rows, mismatched summary counts,
and explicitly reported positive worker loss. It compares each target only to
its own unified result. Missing loss telemetry is unavailable, never zero. A
matching comparison can include matching failures; inspect statuses and stderr.

The output records requested workers, exit codes, sub-second wall time, first
and last rows and phase counts. Row latency measures arrival at the reader from
before process launch; output buffering can delay it. `*.rss.tsv` contains samples of the sum of
simultaneously observed root and descendant RSS in KiB and process count;
`*.rss-summary.txt` gives the maximum sampled sum, or unavailable if there
were no samples. Shared pages can be counted more than once, short-lived
processes can be missed, and this is not system peak memory. Worker counts in
independent summaries and any unified telemetry are retained in JSONL; requested
workers are not proof that all were active. Cache counts in unified row evidence
are per target row, not distinct cases. `four-target-compare-test` exercises
synthetic matches and rejection cases. A real matched smoke run establishes only
behavior of its recorded binary and selection; it is not a performance claim.
