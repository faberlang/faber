# `charon-extract`

Standalone pure-Faber runner that wraps an opt-in local extraction command (such as `charon` or a test producer) inside an isolated Unix process group with explicit wall-time, memory (RSS), and output-size budgets.

## Posture

- **Pure Faber:** Runs directly with `fsh` or `faber run`; zero Cargo dependency and no new compiler target.
- **Opt-in extraction only:** Keeps `charon-import` completely offline — saved outputs can be inspected/consumed without launching build tools.
- **Safe failure semantics:** Writes to a staging file, promotes atomically to `--out` only on clean completion, never overwrites a prior valid output on breach/failure, labels partial output unusable, and never retries automatically.

## Layout

- `faber.toml` — standalone package manifest (`name = "charon-extract"`, `edition = "balbus"`, `locale = "en"`)
- `src/main.fab` — executable entry point (`#!/usr/bin/env fsh`), validation, report output, and exit code mapping
- `src/cli.fab` — argument parser, profile flag wiring, budget alias validation, and colocated unit tests
- `src/monitor.fab` — process-group isolation, polling loop, group termination (`TERM` then `KILL`), atomic promotion, and unusable-artifact quarantine
- `src/profile.fab` — canonical Charon `0.1.343` extraction profiles (`charon-clean`), cargo target-selector resolution, and deterministic JSON/text rendering
- `src/report.fab` — deterministic JSON report/marker builders (via `norma:json`) and exit code constants
- `tests/verify_bounded.fab` — end-to-end verification suite (success, timeout, excess output, memory overrun, cancellation + unrelated bystander survival)

## Canonical Extraction Profile (`charon-clean`)

`charon-extract` codifies the verified zero-error Charon `0.1.343` extraction profile that drops `--preset aeneas` (which causes exponential control-flow block duplication) and avoids passing `--opaque` on foreign crates whose enums are pattern-matched (which caused `has_errors: true` opaque-discriminant warnings). Foreign function bodies remain opaque by default (no `--extract-opaque-bodies`), while matched foreign enum types remain transparent.

Print the exact canonical command (or structured JSON metadata):

```sh
fsh tools/charon-extract/src/main.fab profile charon-clean
fsh tools/charon-extract/src/main.fab profile charon-clean --format json
fsh tools/charon-extract/src/main.fab profile --list
```

Canonical command emitted by `profile charon-clean`:

```sh
charon cargo --sysroot default --no-code-duplication --no-doc-comments \
  --hide-marker-traits --hide-allocator --erase-body-lifetimes \
  --treat-box-as-builtin --reconstruct-matches --reconstruct-fallible-operations \
  --reconstruct-panic-calls --reconstruct-asserts --consts values \
  --mir elaborated --format json -- --lib
```

Run a bounded extraction directly with `--profile charon-clean` (extra `--arg <val>` flags are forwarded to `charon` before `--dest-file {out}`, and optional args after `--` are forwarded to `cargo`, defaulting to `--lib` when no target selector is supplied):

```sh
fsh tools/charon-extract/src/main.fab run \
  --out /tmp/crate.llbc.json \
  --report /tmp/crate.report.json \
  --profile charon-clean \
  --cwd crates/radix-kir-math \
  --max-seconds 180 \
  --max-rss-mib 4096 \
  --max-output-bytes 134217728 \
  -- --locked
```

> **Encoding note:** `charon-clean` omits `--no-dedup-serialized-ast` to avoid LLBC bloat on large crates (producing deduplicated `Value`/`Shared` nodes). The existing offline `tools/charon-import/src/validate.fab` replay-fixture path still requires `--no-dedup-serialized-ast` (`Untagged` encoding) until deduplicated-AST ingestion lands; pass `--arg --no-dedup-serialized-ast` explicitly if generating a legacy replay fixture.

## Invocation

Pass `{out}` anywhere in the wrapped command arguments to receive the active staging file path:

```sh
fsh tools/charon-extract/src/main.fab run \
  --out path/to/output.llbc.json \
  --report path/to/extraction-report.json \
  --max-seconds 60 \
  --max-rss-mib 4096 \
  --max-output-bytes 536870912 \
  --poll-interval-ms 50 \
  -- charon --dest-file {out}
```

Alternative command form:

```sh
fsh tools/charon-extract/src/main.fab \
  --out path/to/output.llbc.json \
  --timeout-ms 5000 \
  --max-rss-bytes 67108864 \
  --exec charon --arg --dest-file --arg {out}
```

### Flags

Both `--flag value` and `--flag=value` forms are accepted.

| Flag | Required | Description |
| --- | --- | --- |
| `--out <path>` | Yes | Final valid output path (atomically replaced only on clean exit `0` within budgets) |
| `--staging <path>` | No | Explicit staging path (defaults to `<out>.staging.<pid>` in the same directory for atomic POSIX `rename`) |
| `--report <path>` | No | Write the JSON telemetry report durably to this path (also emitted to stdout) |
| `--cwd <dir>` | No | Working directory for the wrapped command |
| `--cancel-file <path>` | No | Cooperative cancellation trigger path (when it appears, the owned group is stopped with `stop_reason = "cancelled"`) |
| `--timeout-ms <ms>` / `--max-seconds <s>` | No | Wall-time budget (positive integer; mutually exclusive) |
| `--max-rss-bytes <bytes>` / `--max-rss-mib <mib>` | No | Summed process-group RSS budget (positive integer; mutually exclusive) |
| `--max-output-bytes <bytes>` | No | Staged output byte-size budget (positive integer) |
| `--poll-interval-ms <ms>` | No | Polling interval in `[10, 5000]` ms (default: `50`) |
| `--profile <name>` | One form | Named canonical Charon profile (`charon-clean`); injects `--dest-file {out}` and `-- --lib` unless a cargo target selector is passed after `--`. Mutually exclusive with `--exec`. |
| `--charon-bin <path>` | No | Override the `charon` executable used with `--profile` (default: `charon`) |
| `--exec <cmd>` / `--arg <val>` | One form | Executable and repeatable literal arguments (mutually exclusive with `-- <cmd> [args...]`; with `--profile`, `--arg` forwards extra Charon flags before `--dest-file {out}`) |
| `-- <cmd> [args...]` | One form | Command vector to execute inside the isolated process group (with `--profile`, forwards extra Cargo flags after `--`) |

## Staging, Atomic Promotion, and Unusable Labeling

1. Before launching, any stale file at `--staging` is removed. `--out` is never modified before clean completion.
2. On **clean completion** (exit code `0`, staged output exists, final byte size is within `--max-output-bytes`): the staging file is atomically renamed to `--out`, and the report records `stop_reason: "completed"`, `usable: true`.
3. On **any limit breach, cancellation, or error**:
   - Only the owned process group (`-<pgid>`) is signalled (`TERM`, up to 500 ms grace, then `KILL` if any non-zombie member remains).
   - `--out` is left completely untouched (`artifacts.prior_output_preserved` records whether a prior file existed).
   - If partial data exists at the staging path, it is renamed to `<staging>.unusable` and accompanied by `<staging>.unusable.meta.json` containing `"usable": false`, `"reason": "<stop_reason>"`, `"retry_performed": false`, observed usage, budgets, and monitoring metadata.
   - No automatic retry is performed.

## Telemetry Report Schema

Each run emits a compact sorted-key JSON object on stdout (and optionally to `--report`):

```json
{
  "artifacts": {
    "marker_path": null,
    "out_path": "output.llbc.json",
    "prior_output_preserved": false,
    "staging_path": "output.llbc.json.staging.1234",
    "unusable_path": null
  },
  "budgets": {
    "max_output_bytes": 536870912,
    "max_rss_bytes": 4294967296,
    "max_wall_ms": 60000,
    "poll_interval_ms": 50
  },
  "message": "extraction completed cleanly and promoted staged output atomically",
  "monitoring": {
    "hard_limits_enforced": false,
    "method": "unix_process_group_polling",
    "output_size_kind": "sampled_estimate",
    "output_size_source": "file_stat_byte_length",
    "platform_limitations": ["..."],
    "poll_interval_ms": 50,
    "rss_kind": "sampled_estimate",
    "rss_source": "ps -axo pid=,pgid=,stat=,rss=",
    "termination_mechanism": "unix_process_group_sigterm_then_sigkill",
    "time_kind": "sampled_wall_clock"
  },
  "observed": {
    "child_pgid": 5678,
    "exit_code": 0,
    "group_cleaned": true,
    "output_bytes": 12345,
    "peak_rss_bytes": 24117248,
    "remaining_group_processes": 0,
    "samples": 8,
    "wall_time_ms": 380
  },
  "profile": "charon-clean",
  "retry_performed": false,
  "stop_reason": "completed",
  "usable": true
}
```

`"profile"` is omitted when running raw `--exec` / `--` commands without `--profile`.

### Stop Reasons & Exit Codes

| `stop_reason` | Exit Code | Meaning |
| --- | --- | --- |
| `completed` | `0` | Clean exit `0`, output within budget, atomically promoted to `--out` |
| `process_error` | `1` | Spawn failure, non-zero exit, missing staged output, or rename failure |
| `timeout` | `124` | Elapsed wall time reached `--timeout-ms` / `--max-seconds` |
| `output_size_limit` | `125` | Staged output exceeded `--max-output-bytes` |
| `cancelled` | `130` | `--cancel-file` appeared during execution |
| `memory_limit` | `137` | Sampled process-group RSS exceeded `--max-rss-bytes` / `--max-rss-mib` |
| *(CLI / path error)* | `64` / `66` | Invalid flags/budgets (`64`) or missing output parent dir / report write failure (`66`) |

## Monitoring Method & Platform Limitations

- **Sampled estimates, not hard limits:** Wall time, RSS, and output size are polled at `--poll-interval-ms` intervals (`hard_limits_enforced: false`). Short spikes between samples can briefly exceed a budget before detection.
- **RSS accounting:** Summed across non-zombie processes matching the owned PGID via `ps -axo pid=,pgid=,stat=,rss=` (`KiB * 1024`). Shared pages may be double-counted across parent and child processes.
- **Unix-only isolation:** `new_process_group` (`setpgid`) and group signalling (`kill -TERM/-KILL -- -<pgid>`) require macOS or Linux; non-Unix hosts fail explicitly without launching the command.
- **No OS sandbox/rlimit/cgroup:** Enforcement relies on cooperative polling and process-group termination rather than kernel hard limits.
- **Cancellation:** Uses `--cancel-file` polling rather than Unix signal forwarding.
- **Atomic promotion scope:** Default staging lives alongside `--out` so POSIX `rename(2)` is atomic on the same filesystem.
- **No silent retry:** Breaches, cancellations, and errors always terminate and report immediately.

## Verification

```sh
faber check --lower tools/charon-extract
faber check --lower tools/charon-extract/tests/verify_bounded.fab
faber format --check tools/charon-extract
faber test tools/charon-extract
faber build --target clif --out-dir /tmp/charon-extract-bin tools/charon-extract
fsh tools/charon-extract/tests/verify_bounded.fab
```
