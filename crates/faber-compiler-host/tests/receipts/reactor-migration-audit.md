# Reactor migration parity, scheduling, and resource-limit audit

Issue #3963 rechecks parity, sparse scheduling cost, timer behavior, teardown, and resource limits after the reactor migration (`#3997`–`#4061`), with `#3940` measured separately. This receipt coordinates with [hosted-qualification.md](hosted-qualification.md) (`#3829`) without replacing its production qualification or modifying CI policy.

## Revisions, environment, and method

| Label | Commit | Role |
| --- | --- | --- |
| `base` | `b9e5cdb08577835bf5c69f067752ad7f088e1805` | Pre-migration baseline |
| `c3940` | `9f83256f8482905389a11ed0d21f3690d3e18114` | Baseline + `#3940` (`EventInbox::pop_batch` unfiltered prefix drain) |
| `cand` | `81e5ec381` | Merged candidate containing `#3940`, `#3997`–`#4061`, and `#4062` (only `crates/radix-parser/` changed after `22e86e38f`) |

- **Host profile:** macOS `27.2.1` (`arm64`), `18` logical cores, `128 GiB` RAM, `ulimit -n 1048575`.
- **Toolchain & build profile:** `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1`, matched unoptimized debug test profile (`test` / `dev`) across all three revisions.
- **Identical cross-revision test binary:** `crates/faber-leaf/tests/reactor_migration_controls.rs` uses only public `faber_leaf::serve` routes and Unix `libc` telemetry (`getrusage` CPU/max RSS, `/dev/fd` count, `proc_pidinfo` thread count on macOS, monotonic `Instant` percentiles). The exact same source file compiled unchanged against `base`, `c3940`, and `cand`.
- **Execution protocol:** Prebuilt test binaries were invoked directly as fresh OS processes (zero Cargo compile overlap), three alternating runs per revision per control in order `base -> c3940 -> cand -> cand -> c3940 -> base -> c3940 -> base -> cand` (63 runs total; `63/63` exited `0`, each guarded by a 15-second alarm).
- **Reproduction command:**
  - `cargo test --locked -p faber-leaf --test reactor_migration_controls <control_name> -- --exact --nocapture`
  - Opt-in 8K channel backlog sweep: `cargo test --locked -p faber-leaf --test reactor_migration_controls channel_unfiltered_backlog_drain_8k_opt_in -- --exact --nocapture --ignored`

All numeric cells below report `median [min..max]` across `n = 3` fresh processes (or a single value when all three runs matched exactly).

## Paired comparison summary (`b9e5cdb08` vs `#3940` vs `81e5ec381`)

### 1. Logical channels

`channel_unfiltered_backlog_drain` buffers `N` small integer items (`max_batch = 8`, `empty_polls = 0` on all 18 runs, strict FIFO ordering verified, `push_errors = 0`, `order_errors = 0`) before draining to isolate `#3940`.

| Control | Rev | Drain wall (µs) | Drain CPU (µs) | Batch p50 (µs) | Batch p99 (µs) | Batch max (µs) | Peak RSS (KiB) | FDs (b/m/a) | Threads (m/a) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2,048 items | `base` | 9,365 [9,272..9,457] | 10,492 [9,266..10,628] | 34 [32..35] | 68 [64..130] | 129 [100..159] | 12,208 [12,192..12,320] | 4/10/7 | 3/3 |
| 2,048 items | `c3940` | 1,695 [1,229..2,052] | 1,459 [1,364..2,398] | 2 [2..4] | 21 [6..22] | 36 [36..715] | 11,296 [11,280..11,312] | 4/10/7 | 3/3 |
| 2,048 items | `cand` | 1,592 [1,366..1,790] | 1,617 [1,349..2,581] | 3 [2..4] | 10 [8..18] | 43 [39..280] | 11,440 [11,408..11,520] | 4/10/7 | 3/3 |
| 8,192 items (opt-in) | `base` | 125,837 [125,331..139,032] | 130,434 [130,196..136,694] | 122 [119..132] | 248 [247..289] | 437 [424..513] | 17,840 [17,456..17,840] | 4/10/7 | 3/3 |
| 8,192 items (opt-in) | `c3940` | 5,953 [5,704..6,693] | 8,026 [7,644..9,647] | 3 [3..4] | 9 [7..14] | 40 [35..74] | 14,784 [14,752..14,800] | 4/10/7 | 3/3 |
| 8,192 items (opt-in) | `cand` | 6,238 [5,504..6,527] | 8,561 [7,378..9,031] | 3 [3..4] | 7 [7..11] | 36 [35..37] | 14,912 [14,912..14,960] | 4/10/7 | 3/3 |

- **`#3940` attribution (`c3940` vs `base`):** Eliminates the O(N) tail copy during unfiltered drains, yielding **5.5× faster** drain wall time at 2,048 items (−81.9%) and **21.1× faster** at 8,192 items (−95.3%, batch p50 `122 -> 3 µs`, p99 `248 -> 9 µs`, peak RSS `−3,056 KiB` / −17.1%).
- **Post-`#3940` migration (`cand` vs `c3940`):** Preserves the `#3940` speedup (`1,592 µs` / `6,238 µs`) with `+128..144 KiB` fixed RSS overhead and identical FD/thread counts. The `+3` residual FDs (`4 -> 7`) and `+1` thread (`2 -> 3`) are the process-global singleton `faber-channel` reactor thread across all three revisions.

`channel_sparse_read_and_backpressure` interleaves 64 × 16 KiB stream frames with 16 concurrent `channel:call` / `channel:reply` RPCs (`pushed=64`, `flood_received=64`, `rpc_ok=16`, `rpc_errs=0`, `elapsed_ms=1` across all 9 runs).

| Rev | RPC p50 (µs) | RPC p95/p99 (µs) | RPC max (µs) | CPU total (µs) | Peak RSS (KiB) | FDs (b/m/a) | Threads (m/a) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | 62 [55..70] | 87 [87..127] | 133 [105..187] | 4,066 [3,958..4,989] | 10,464 [10,416..10,480] | 4/13/7 | 3/3 |
| `c3940` | 58 [48..67] | 110 [97..161] | 132 [127..191] | 4,068 [3,902..4,683] | 10,432 [10,432..10,464] | 4/13/7 | 3/3 |
| `cand` | 52 [34..53] | 82 [55..135] | 139 [122..191] | 4,468 [3,319..4,534] | 10,560 [10,544..10,592] | 4/13/7 | 3/3 |

### 2. Physical sockets and in-flight HTTP

`http_sockets_and_inflight_pool` separates graceful physical sockets (128 conns, 8 senders), client `SO_LINGER(0)` close physical sockets (64 conns, 8 senders), and a bounded HTTP client pool (64 requests, `max_total_conns = 16`, `peak_in_flight = 16`). Across all 9 runs: `addr_exh = 0`, `conn_err = 0`, `io_err = 0`, `emfile_pauses = 0`, `final_active = 0`, `final_inflight = 0`, `total_accepted = 208`, `total_requests = 256`, `served_total = 256`, `pool_settle_ms = 0`, `fds = 4 -> 49 -> 4`, `threads = 2 -> 8 -> 2`.

| Rev | Graceful p50 (µs) | Graceful p99 (µs) | RST-close p50 (µs) | RST-close p99 (µs) | Pool p50 (µs) | Pool p99 (µs) | CPU total (µs) | Peak RSS (KiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | 239 [210..323] | 671 [628..750] | 278 [271..341] | 411 [396..740] | 451 [410..456] | 962 [707..1,061] | 26,609 [25,060..27,761] | 10,912 [10,896..10,944] |
| `c3940` | 330 [261..374] | 700 [555..761] | 265 [212..293] | 369 [285..380] | 376 [230..479] | 862 [576..1,052] | 27,142 [26,359..29,943] | 10,928 [10,928..10,960] |
| `cand` | 330 [294..376] | 603 [587..5,007] | 249 [200..312] | 386 [277..448] | 319 [294..453] | 839 [682..1,036] | 28,118 [24,354..28,433] | 11,024 [11,024..11,040] |

- **Preserved outlier:** `cand` round 3 recorded `graceful_p99_us = 5,007` (rounds 4 and 9 recorded `587` and `603 µs`).
- **Address exhaustion & generator caveat:** Zero `EADDRINUSE`/`EADDRNOTAVAIL` or `EMFILE` pauses occurred at this scale. `peer_resets` was `0` on all 9 runs because Wave B sent `Connection: close` and waited for the full `200 ok` body before calling `SO_LINGER(0)` close, so the server finished closing before client RST arrived. Mid-keep-alive server-observed resets remain covered by `crates/faber-leaf/src/http_reactor/chaos_test.rs`.

### 3. Mesh RPCs (sparse 6-node linear chain)

`mesh_sparse_multihop_and_splice` runs 96 bidirectional RPCs over a 6-node Unix-domain chain (`0-1-2-3-4-5`), including reversed two-hop pairs (`0->2`, `2->0`, `1->3`, `3->1`) and five-hop pairs (`0->5`, `5->0`). Across all 9 runs: `completed = 96/96`, `errors = 0`, `mismatches = 0`, `total_transit = 384`, `local_served = 96`, `residual_splices = 0`.

| Rev | Elapsed (ms) | RPC p50 (µs) | RPC p95 (µs) | RPC p99 (µs) | RPC max (µs) | CPU total (µs) | Peak RSS (KiB) | FDs (b/m/a) | Threads (m/a) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | 3 [3..3] | 1,829 [1,811..3,031] | 3,083 [3,047..3,138] | 3,086 [3,051..3,141] | 3,089 [3,052..3,141] | 8,993 [8,538..9,342] | 11,072 [10,864..11,088] | 4/38/10 | 8/2 |
| `c3940` | 3 [3..4] | 3,189 [2,966..3,534] | 3,249 [3,014..3,583] | 3,256 [3,020..3,586] | 3,258 [3,021..3,988] | 8,616 [7,864..9,633] | 11,120 [11,024..11,152] | 4/38/10 | 8/2 |
| `cand` | 4 [2..7] | 2,948 [2,814..4,889] | 4,235 [2,925..6,979] | 4,238 [2,929..6,982] | 4,239 [2,933..6,983] | 8,502 [8,289..11,038] | 11,264 [11,216..11,296] | **4/38/4** | 8/2 |

- **Teardown improvement:** `cand` consistently settled back to `fds_after = 4` (0 residual FDs) 20 ms after `mesh:stop_node`, whereas both `base` and `c3940` still held `fds_after = 10` (6 residual FDs) at the same post-stop sample.
- **Latency variance / caveat:** `cand` showed higher debug-profile RPC p99 variance (`[2,929..6,982] µs`, round 3 `elapsed_ms = 7`) versus `base` (`[3,051..3,141] µs`) and `c3940` (`[3,020..3,586] µs`), while round 9 on `cand` was the fastest run overall (`elapsed_ms = 2`, `p99 = 2,929 µs`). The driver loop sleeps 1 ms when empty, so wakeup quantization and debug scheduling jitter amplify multi-hop tail spread. This should be rechecked in a release profile if Mesh multi-hop tail latency becomes critical.

### 4. Both timer implementations and supervised children

- **Timer implementation 1 — HTTP listener `DeadlineHeap` (`http_timer_deadline`):** 32 physical sockets (16 partial-header targeting `header_timeout_ms = 120`, 16 post-keep-alive idle targeting `idle_timeout_ms = 120`). All 9 runs recorded `timeouts_header = 16`, `timeouts_idle = 16`, `addr_exh = 0`, `connect_err = 0`, `active_after = 0`, `fds = 4 -> 75 -> 4`, `threads = 2 -> 4 -> 2`.

| Rev | Settle (ms) | Elapsed (ms) | CPU total (µs) | Peak RSS (KiB) |
| --- | --- | --- | --- | --- |
| `base` | 121 [120..125] | 124 [123..126] | 4,117 [4,017..4,641] | 9,920 [9,888..9,952] |
| `c3940` | 122 [121..122] | 124 [123..125] | 4,997 [4,424..5,392] | 9,888 [9,888..9,936] |
| `cand` | 125 [124..127] | 128 [126..129] | 4,012 [3,994..4,325] | 10,112 [10,080..10,112] |

- **Timer implementation 2 — Process pool `DeadlineHeap` and supervised children (`supervised_children_timers_and_teardown`):** 12 real `/bin/sh` stdin-barrier children, 1 active sleeping child with `timeout_ms = 180`, and 6 unacked exited children with `tombstone_ms = 200`. All 9 runs verified `barrier_ok = 12/12`, `timeout_fired = true`, `tomb_exited = 6/6`, `tomb_remaining = 0`, `residual_entries = 0`, `fds = 4 -> 7 -> 7` (singleton process-pool wake/signal FDs), `threads = 2 -> 3 -> 3`.

| Rev | Timeout actual (ms) | Tombstone reap (ms) | Total (ms) | Barrier p50 (µs) | Barrier p99 (µs) | CPU total (µs) | Peak RSS (KiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | 192 [189..194] | 70 [48..72] | 297 [275..311] | 10,076 [6,990..12,473] | 12,715 [10,758..19,761] | 8,383 [8,004..9,139] | 9,872 [9,824..9,952] |
| `c3940` | 194 [193..194] | 70 [53..71] | 304 [291..307] | 14,375 [11,897..15,090] | 20,010 [18,034..21,800] | 8,491 [8,280..8,925] | 9,936 [9,920..9,952] |
| `cand` | **182 [181..188]** | **46 [43..49]** | **268 [259..268]** | 12,487 [9,158..15,893] | 17,801 [10,213..21,046] | 8,901 [7,309..9,135] | 10,112 [10,112..10,144] |

`cand` tightened `timeout_ms_actual` from `192–194 ms` to `182 ms` (vs the `180 ms` budget) and reduced tombstone reap latency from `70 ms` to `46 ms`.

## Candidate-only controls

### Retained Sermo HTTP waits (`faber-rt-rust`, `81e5ec381`)

- `leaf_wait::leaf_wait_test::http_wait_immediate_delayed_timeout_and_validation`: **passed** (`0.06s`).
- `leaf_wait::leaf_wait_test::http_wait_simultaneous_unrelated_sources_bounded_worker_and_peak_metrics`: **passed** (`0.00s`).
  - `worker_threads=1 total_submitted=12 total_registered=12 peak_registrations=8 peak_leases=8 active_registrations=0 active_leases=0 delayed=6 closed=4 cancelled=2`.

### Mixed-source bounded-turn `WaitSet` owner (`faber-compiler-host`, `#3962`)

Executed from the warm prebuilt `mixed_wait_owner` binary compiled at `22e86e38f` (parent of `81e5ec381`; `81e5ec381` touched only `crates/radix-parser/`):

- `mixed_source_owner_bounded_turns_single_wait`: **passed** (`0.32s`).
  - `idle_wakeups=1 idle_elapsed_ms=153 phase2_wakeups=5 http_served=25 pool_completed=25 mesh_received=33 child_lines=32 driver_completed=1 driver_cancelled=1 owner_polls=5 peak_batches=[listener=4,pool=4,mesh=4,child=4] peak_inflight=[http=8,mesh=33,driver=1] ready_visits=[listener=8,pool=7,mesh=10,child=10,driver=2] requeues=[listener=6,pool=0,mesh=8,child=7,driver=0] wait_stats=[visited=33,popped=33,coalesced=0,requeued=21,wakeups=0,active=0,ready=0] threads=[before=Some(12),peak=Some(14),after_waits=Some(10),after_teardown=Some(3)] latency_us=[p50=8616,p95=11708,p99=11993,cold_p99=2190] leaked_registrations=0 remaining_children=0`.

### Generated-agent control (`hosted_qualification`, `#3829`)

- **Not re-run at `81e5ec381` (blocked outside `#3963` scope):** After incrementally relinking `faber-thin` at `81e5ec381`, `faber-gen-agent` built cleanly, but compiling `faber-compiler-host` tests failed in `faber-gen-norma` with `error[E0605]: non-primitive cast: Option<i64> as i128` inside generated Norma output.
- `#3829`'s production qualification in [hosted-qualification.md](hosted-qualification.md) remains untouched and authoritative for hosted sessions and authenticated Mesh ramps.

## Summary of improvements, regressions, and open ranges

**Improvements**
- `#3940`: Unfiltered channel backlog drain is **5.5× faster** at 2,048 items and **21.1× faster** at 8,192 items, with **−3,056 KiB** peak RSS at 8,192 items.
- Migration (`cand` vs `base`/`c3940`):
  - Bounded HTTP client pool p50 improved from `451 µs` (`base`) / `376 µs` (`c3940`) to `319 µs`.
  - Mesh `stop_node` teardown dropped residual FDs at `+20 ms` from `10` (6 residual) to `4` (0 residual).
  - Process-pool `DeadlineHeap` tightened `timeout_ms_actual` (`192 -> 182 ms` vs `180 ms` budget) and tombstone reap (`70 -> 46 ms`).
  - Retained Sermo HTTP waits and mixed-source owner proof share a bounded worker/wait set with zero leaked leases, registrations, or children.

**Regressions, noise, and caveats (preserved)**
- Fixed baseline RSS increased by ~`+100..250 KiB` across small controls on `cand` relative to `c3940`.
- `http_sockets_and_inflight_pool` graceful p50 was `330 µs` on `c3940`/`cand` vs `239 µs` on `base`, and `cand` round 3 had a single `graceful_p99_us = 5,007` outlier.
- `mesh_sparse_multihop_and_splice` showed wider debug-profile RPC tail variance on `cand` (`p99 = 4,238 [2,929..6,982] µs` vs `base` `3,086 [3,051..3,141] µs`).
- `http_timer_deadline` settled `+3..5 ms` later on `cand` (`125 [124..127] ms` vs `121 [120..125] ms` on `base`, 120 ms budget).

**Skipped / unmeasured ranges**
- High-concurrency socket exhaustion (64K+ physical connections / ephemeral port exhaustion) and release-profile throughput sweeps remain opt-in and unmeasured here.
- `hosted_qualification` was not re-run at `81e5ec381` due to the unrelated `faber-gen-norma` `E0605` build error noted above.
- Generator-level comparisons across `base` / `c3940` / `cand` remain scoped to `#3829` rather than this small leaf/host audit.
