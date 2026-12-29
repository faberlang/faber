# native/agent — spike (peer/agent-spike, follow-on peer/agent-spike2)

Port of `airmada-engine/legatus` (one-shot Faber LLM ReAct harness) into the
Faber tree as `native/agent`, to test whether `faber agent` can reach the
resident compiler **in-process** via `call`/`answer` routes instead of shelling
out to `faber mcp serve` or the CLI. This is a spike, not a promotion. The
follow-on section below records the `faber-compiler-host` implementation;
Stage-1 automation is still manual (see Not done).

## What changed vs legatus

- Stripped all Airmada couplings: `fetch_skill` tool, `AIRMADA_*` env reads,
  skill URL/token helpers, and the async special case in the agent loop.
- `int` → `signed` throughout (installed `faber 1.44.0-danger-zone` rejects
  `int` with `E1980`); `∈` idiom fixes for `W0073`.
- Fixed the gateway stub test's python (`signed(...)` → `int(...)` — the
  stub crashed with `NameError` before this).
- Added `src/compiler.fab`: `norma:process`-pattern wrappers over typed
  `call 'faber:compiler/<op>' (args-json) ↦ string` routes (one per MCP
  tool), with a `@ conversion` row (`value → string` fault) mirroring
  `norma:process`'s IoFault conversion (`E1357` otherwise). An earlier
  draft used a scoped `external` declaration for standalone degradation;
  see the route-spelling finding below.
- Added two read-only tools backed by those routes: `faber_check_source`,
  `faber_explain` (definitions in `tools.fab`).
- `[check] complexity-budget = 16` in `faber.toml`: ported
  `gateway.complete` (16), `config.from_argv` (13), `agent.run` (13) exceed
  the default 12. Split them before any non-spike promotion.

## Verification (lane faber-03, installed faber 1.44.0-danger-zone)

- `faber check --deny W0046 native/agent` — **ok** (embedded Norma).
  With `--library-home native` it fails on pre-existing lane skew:
  lane `native/norma/src/http/client.fab` uses `http:upload_*` routes the
  installed binary does not know (`E1934`). Unrelated to this package;
  re-verify with a same-revision binary.
- `faber test .` (inside `native/agent`) — **20 passed, 1 failed**.
  The failure is `gateway/recovers from transient pre-dispatch 503s …`
  (`IoFault.Closed` under the `faber test` JIT runner). The same scenario
  against a local python stub **passes** with the built binary
  (`faber build .` → retries 503×2 → `ok-after-retry`, count=3): a
  JIT-runner HTTP difference, not a port regression.
- `faber emit -t rust .` — 5,583 lines; the bridge compiles to
  `faber::frame::sermo_open("@faberlang/agent:tools_call")` +
  `try_sermo_materialize_textus(...).map_err(string_fault)` — the standard
  in-process route seam, no subprocess.

## Key finding: route spelling decides trap vs fault

The first spike draft raw-called `'faber:compiler/tools_call'`. Without an
installed host that **traps** (`channel route … before runner provider
runtime`, exit 70) under the `faber test` JIT runner and the CLIF-built
binary. That trap is deliberate, not a bug: `faber:*` is the reserved
runtime namespace (`E1461` — user programs cannot declare `answer
'faber:…'` contracts), and CLIF/LIR lowering traps on a null provider
handle for unregistered builtin routes (`radix-mir-clif/src/lower/call.rs`,
`radix-lir-lower/src/ad_routes.rs`) — fail-fast for compiler-owned surface
with no provider registered.

The sanctioned spelling is a user-scoped declared contract, now used here:
`answer '@faberlang/agent:tools_call' (…) external`. With no host installed
it faults gracefully to the `⇥` channel on both hosts (verified: `faber
test` degradation case passes; built binary returns `error: compiler tools
unavailable: …` as a tool result and exits 0).

Two adjacent defects surfaced, neither blocking:

1. A `@conversion` body written `return raw ↦ string ⊥ …` recursed when
   invoked on a non-string fault payload (JIT: call-depth limit; generated
   Rust emitted a self-calling `string_fault`). The total convert-assign
   form (`let string text ↤ raw ⊥ …`, current `compiler.fab`) compiles to
   `FromValor::unwrap_or` and works. Worth a compiler issue: a conversion
   whose body materializes to its own target type should not self-recurse.
2. In generated Rust the declared-external route enters the static route
   table with a panic stub (`__answer_0 reached Rust codegen without a
   body`), and the static tier precedes host dispatch. The eventual
   `faber agent` shim therefore cannot rely on `install_host_dispatch`
   alone for this route — it must either filter the generated static
   table at install time or keep the raw-call spelling for the Rust host
   and accept the standalone trap. Decide during shim design.

Embedding design (unchanged): install `HostDispatch` once in `cmd_agent`,
delegate non-compiler routes to `LeafDispatch` (precedent:
`commands/corpus/rust.rs` shim), answer compiler routes from
`radix-mcp` handlers via a new direct `call_tool` dispatch.

## Follow-on spike: faber-compiler-host (implemented, peer/agent-spike2)

- `crates/faber-compiler-host` answers `faber:compiler/<op>` for every
  `radix-mcp` tool (route table derived from `tool_definitions()`) plus
  `faber:compiler/tools_list`. `radix-mcp` gained a direct
  `Server::call_tool` dispatch and `Send + Sync` bounds on
  `HostServices` (the server moves to a worker thread).
- `native/agent` now raw-calls typed per-route wrappers in
  `compiler.fab`; `main` delegates to `@ public run_from_argv`.
  Regenerate with `faber emit -t rust --library native/agent >
  target/generated-agent/agent.rs`; `emitters-gen/agent` wraps it
  (stub fallback when generation is absent).
- `faber agent` (feature `agent`, off by default) installs the host
  and enters the generated entry. Verified: `cargo check -p faber`
  and `--features agent` clean; `cargo test -p faber-compiler-host`
  4/4; built `faber-bare agent` drives a stub-LLM `faber_check_source`
  tool call end-to-end with diagnostics as the tool result.
  Example harness: `cargo run -p faber-compiler-host --example
  agent_spike`.
- Known issues: `faber agent --help` prints clap help (trailing
  capture starts at the first positional — put `--root` first);
  convert-assign fallback literals from `value` miscompile in the
  Rust emitter (`unwrap_or("…")` type error — workaround in
  `compiler.fab` binds a `string` local); `radix-mcp` has one
  pre-existing failure at this base
  (`multi_file_workspace_symbols…`, count 1 vs 3, fails on clean
  main too). `W0014` warns the fault conversion is "unused"
  (conversion usage counts only `↦` reachability).

## Follow-on spike 2: tools wired, fs IO, seam compaction

- All 12 `faber:compiler/*` wrappers are wired into `tools.fab`
  definitions + dispatch (schemas mirror `radix-mcp`); no stubs.
  Definitions are still compiled in statically — the loop does not
  yet consume `tools_list` dynamically.
- `read_file`/`write_file`/`edit_file`/`list_dir`/`grep` and config
  file reads / event appends now ride `norma:fs` routes instead of
  `cat`/`ls`/`sh -c`/`rg` subprocesses. `grep` is a literal-substring
  recursive walk (depth 8, 200-hit cap, hidden/`target` skipped).
  `shell` remains the gated escape hatch.
- `compaction.fab` adapts Tower's seam compaction
  (`airmada/tower/src/memory.fab`): seam = one ReAct step, oldest
  5 seams folded per pass via a silent structured-JSON compaction
  turn (`summary/decisions/open_questions/entities/actions_taken`),
  recent 4 seams always raw, re-folding summaries bumps the level,
  wire rendering matches Tower's
  `[Earlier conversation summary · seams #a..#b (L)]` format.
  Budget via `--context-budget-chars` (default 96000, 0 disables);
  folds log `compaction` events. Simplifications vs Tower: no
  persistent entry ids (seam numbering is per-session positional)
  and no background job queue (folding is inline, max 3 per step).
- Verified: `faber test .` in `native/agent` 25 passed / 1 failed
  (the pre-existing JIT-runner gateway-stub failure); built
  `faber-bare agent` against a scripted stub LLM folds seams under
  a 400-char budget and the next turn sees the summary
  (`saw-summary`, compaction events in the events file).
- Emitter bugs worked around: `const string` in `starts_with`
  miscompiles (`&str` vs `String`) — `summary_prefix()` fn instead.

## Follow-on spike 3: system prompt + [agent] config

- Default system prompt is now a short loop contract in
  `config.fab` (orientation → lookup tools → edit → verify →
  finish), relying on tool definitions for schemas and on
  fine-tuned weights for language idiom. `--system`/`--system-file`
  **append** to the core instead of replacing it.
- `faber agent` resolves upstream defaults before entering the
  loop: CLI flags > project `faber.toml` `[agent]` > user
  `~/.faber/config.toml` `[agent]` > loop env/defaults. Fields:
  `gateway`, `model`, `api_key_env` (env var name holding the
  key), `api_key_file` (path, `~/` expands, first line is the
  key; env wins over file). Resolved values are injected as
  leading argv flags only when absent from the user's argv.
- Verified: `cargo test -p faber --lib --features agent agent::`
  4/4; built `faber-bare agent` in a scratch project with only
  `[agent]` config (no `--gateway`/`--model` flags) completes a
  stub-LLM tool-call turn. `faber test` in this package: 27
  passed (gateway stub test is timing-flaky under the JIT runner).

## Follow-on: dynamic plugin catalog + workspace tool plugins

- `faber-compiler-host` now exposes `faber:compiler/tools_call`
  alongside `faber:compiler/tools_list`, filters `tools_list` in
  `--read-only` mode, enforces read-only annotations uniformly in
  `call_tool`, deduplicates `ToolRegistry::register`, and ships
  the six workspace `AgentTool` plugins (`read_file`, `list_dir`,
  `grep`, `write_file`, `edit_file`, `shell`) bound to
  `WorkspaceRoots` with canonical symlink confinement, real write
  error propagation, bounded 120s shell execution, and scrubbing
  of both built-in and configured `api_key_env` secrets.
- `native/agent` (`compiler.fab`, `tools.fab`, `agent.fab`) no
  longer hardcodes tool schemas or file/shell implementations:
  it discovers the active session's toolset dynamically from
  `faber:compiler/tools_list` and dispatches every tool call
  through `faber:compiler/tools_call`. Any `AgentTool` registered
  on `CliDispatch` is immediately advertised and callable without
  rebuilding `native/agent`.

## Follow-on: detached tasks, parallel tool batching, and partitioned sub-agents

- `faber-rt-rust` (`frame.rs`, `stdout.rs`) gained thread-local
  `with_thread_host_dispatch` and `with_thread_capture` scopes so
  multiple compiled agent instances run concurrently in-process on
  separate threads with isolated tool views and captured stdout/stderr.
- `faber-compiler-host` (`tasks.rs`, `subagent.rs`) adds a detached
  `TaskSupervisor` (`faber:compiler/tasks_submit`, `inbox_drain`,
  `inbox_wait`), lifecycle plugins (`task_status`, `task_pause`,
  `task_resume`, `task_cancel`), and `spawn_agent`: every tool call
  runs detached (unordered parallel batches in one turn, optional
  `notify: false` quiet polling, or `detached: true`), and
  sub-agents share the resident compiler worker with an attenuated
  `ToolRegistry` slice and cooperative pause/resume/steering.
- `native/agent` (`compiler.fab`, `tools.fab`, `agent.fab`) submits
  tool call batches via `tasks_submit`, drains notifications/steering
  via `inbox_drain`, and parks on `inbox_wait` when active `notify`
  tasks remain.

## Private drafts and device execution

Each prepared agent starts with an empty UTF-8 key-value store. A child
agent gets a separate store even when it inherits the same tool plugins.
Keys are opaque names of up to 256 UTF-8 bytes. A session can keep up to
256 keys and 4 MiB of values. An oversized replacement leaves the original
value intact. `memory_get` returns the text, `memory_list` lists keys and
byte counts, and `memory_delete` removes one key. Existing transcript and
event logging settings still apply to tool arguments and results.

For example, send these calls in **separate batches** so the save finishes
before the run starts.

```json
{"name":"memory_put","arguments":{"key":"probe","value":"main {}"}}
{"name":"faber_run","arguments":{"key":"probe","device":"cpu"}}
```

To run an existing file or package, supply a workspace `path` instead of
`key`. For example, from the repository root with a Metal-capable CLI,

```json
{"name":"faber_run","arguments":{"path":"corpus/device/c2-device-smoke","device":"metal"}}
```

The CLI invokes its own `faber run` command. Omit `device` to keep CLI
and manifest defaults or select `cpu`, `metal`, `cuda` or `amd` explicitly.
`threads` and `partitions` pass through to the runner. The string array
`args` follows the program argument separator. Inspect `success`, `exit_code`,
`timed_out`, `stdout` and `stderr` in the JSON result. The CLI emits device
receipts and diagnostics on stderr. The requested device is recorded
separately because a host-only program may never dispatch a kernel.

Saving a draft uses RAM. Running a key snapshots the current value in a
private temporary directory as `main.fab` with IR caching disabled. The
parent removes the snapshot when the invocation returns. Use a disk path
for package discovery or relative imports. Programs run with the host's
permissions and the primary workspace root as the working directory.
Execution and memory mutations are unavailable in `--read-only` sessions.
Embedding hosts opt into execution with `PreparedAgent::register_run_tool`
and supply a trusted CLI executable. The default invocation deadline is
120 seconds. Capture retains up to 2 MiB per stream before the agent's
ordinary tool output limit applies.

## Hosted session spike

An embedding host can set `Config.hosted`, construct the generated
`agent::run(cfg)` future, and wrap it in
`faber_compiler_host::hosted::HostedSession::new(dispatch, future)`.
Poll on a local executor that honors wakes. Each poll and cancellation
installs that session's Sermo dispatch and console buffers for the duration
of the operation. The CLI continues to use its original transport and
blocking receivers.

The embedding host supplies the following operations.

- Answer `faber:compiler/tools_list` and `inbox_drain` immediately.
  They still use synchronous receives. Return the allowed catalog for
  the current session and enforce the same permissions on submission.
- Accept the OpenAI-compatible request JSON on `faber:agent/complete`.
  The host owns transport, credentials, timeouts and retries. Return
  response JSON as a text item followed by done, or a Sermo error.
- Retain response senders for pending completions, `tasks_submit` and
  `inbox_wait`. Complete them when ready. Dropping the session signals
  cancellation of outstanding asynchronous receives. The host remains
  responsible for cleaning up its own underlying operations.

The Unix integration test runs the generated loop against both HTTP
reactors on loopback. A scripted host implements a two-level spawn and
join, one tool per role and an immutable shared history prefix. It
projects that prefix at HTTP admission, replaces part of alternate
child views with a summary, and checks original source retrieval and
cross-family denial. The agent still owns its local message tail.
This fixture exercises the hosted interface independently of the CLI
task supervisor, production plugins and live inference.

With a matching Stage 1 binary set in `FABER_THIN_BIN`, run the small
control first. The second command repeats the larger workload in a
single process.

```sh
cargo test --locked -p faber-compiler-host --test reactor_sessions -- --nocapture
AGENT_PARENTS=500 AGENT_FANOUT=8 AGENT_WINDOW=128 AGENT_WAVES=3 \
  cargo test --locked -p faber-compiler-host --test reactor_sessions -- --nocapture
```

The barrier holds every parent's inbox wait and every child's first
completion before admitting any child HTTP traffic. `AGENT_WINDOW` caps
outstanding HTTP requests. `AGENT_CANCEL_EVERY` defaults to 7 and zero
disables cancellation. These cancellations occur before HTTP admission.
`AGENT_HISTORY_BYTES` sets the common prefix size (default 64).
`AGENT_HOLD_MS` extends the barrier for external thread and RSS sampling.
The fixture checks exact replies, cancellation and rejected late replies,
empty queues and release of host references. Each wave has a 50 s watchdog.

## Not done (next steps if promoted)

1. Stage-1 generation is build-time via `faber-thin`
   (`emitters-gen/stage1_build.rs`); `scripta/generate-fab-emitters`
   orchestrates thin + gen-crate builds, and the `agent` bundle
   feature is part of `all-emitters`. Remaining: locked-release
   pregenerated-reuse flow validation on a real release build.
2. Split the three over-budget functions; drop the budget raise.
3. External MCP servers as `AgentTool` plugins; shell/write
   approval UX. (`LEGATUS_*` env remains only as the final
   fallback below `[agent]` config.)
4. Phase-2 gated routes (`test_run`, `corpus_run`, `run_source`,
   `emit_target`) per the route design.
5. Connect the hosted session path to the CLI's plugin and task implementation.
