# IR Cache Experiment T: Checkout-Local Packed Store Benchmark (Rotating Segments vs. SQLite WAL vs. `redb`)

- **Tracking**: `#735` (Experiment T — standalone storage experiment following `#727` and S2 gate `#734`; companion to Experiment U `#736`)
- **Base revision**: `3eaf7f67` (`main`, includes default-on IR cache `v2` PR `#884`)
- **Date**: `2026-12-20`
- **Host / Toolchain**: `Darwin`, `arm64`, `rustc 1.99.1`, `cargo 1.99.1`, standalone `--release` harness (no changes to workspace `Cargo.toml` or `Cargo.lock`)
- **Production store status**: **Unchanged.** Live `target/faber/ir/v2/` remains on loose `FBRB` Zstd-1 files.
- **Verdict**:
  - **Module-level caching (current `v2` default-on):** **`NO-GO` to migrate now — keep loose `v2`.**
  - **Future per-function caching (`#736` / Experiment U):** **`CONDITIONAL GO` for Rotating Immutable Segments + Log-Delta Index (`seg-log`)** *only* once Experiment U proves per-function caching worthwhile and needs bounded file counts (~4–5 files).
  - **SQLite WAL (`NORMAL` and `OFF`):** **`NO-GO`** (4.1×–34.8× write amp, per-CLI-close checkpoint doubling, plain read-only open failure without unsafe `immutable=1`).
  - **`redb 5.0.1`:** **`NO-GO`** (`Durability::None` disallowed in multi-process modes, 508–905 fsyncs or 30/30 blocked writes, 20.3 MiB CoW bloat, +826 KiB net-new binary cost).

---

## 1. Executive Summary

| Candidate | Trace A Write Amp (Module-50) | Trace B Write Amp (Per-Fn 150×100) | Peak Files (A / B) | `sync` Calls (A / B) | Trace C Concurrent `radix-lsp` | Read-Only `0555`/`0444` Warm Hit | Net-New Crate / Binary Delta | Decision |
| --- | ---: | ---: | :---: | :---: | --- | --- | --- | :---: |
| **Loose `v2` (baseline)** | **`1.47×`** | **`4.06×`** | `170 / 247` | **`0 / 0`** | `0` blocked, `6.46 MB` → `3.64 MB`, `61 B` spike | **PASS (`0` writes)** | `0 B` (current `main`) | **Keep now** |
| **Rotating segments (`seg-rewrite-4m`)** | `2.03×` | `8.66×` | **`5 / 4`** | **`0 / 0`** | `0` blocked, `6.49 MB` → `3.80 MB`, `1.50 MB` spike | **PASS (`0` writes)** | `0 B` (pure Rust) | Defer |
| **Rotating segments (`seg-log-4m`)** | `1.97×` | `5.75×` | **`6 / 5`** | **`0 / 0`** | Same locking contract (`LOCK_SH` / `LOCK_EX`) | **PASS (`0` writes)** | `0 B` (pure Rust) | **Conditional Go for `#736`** |
| **SQLite WAL (`NORMAL`)** | `4.09×` | `34.78×` | **`1 / 1`** | `173 / 308` | `0` blocked, WAL pinned `5.26 MB`, `2.90 MB` ckpt | **FAIL** without `immutable=1` | `~0 B` (already in `faber-leaf`) | **No-Go** |
| **SQLite WAL (`OFF`)** | `4.09×` | `34.78×` | **`1 / 1`** | **`0 / 0`** | `0` blocked, WAL pinned `5.26 MB`, `2.90 MB` ckpt | **FAIL** without `immutable=1` | `~0 B` (already in `faber-leaf`) | **No-Go** |
| **`redb 5.0.1` (`ExclusiveWriter` + `None`)** | `2.62×` | `17.59×` | **`1 / 1`** | `298 / 527` | **FAIL (`30/30` writers blocked!)** | **PASS (`0` writes)** | `+825,776 B` | **No-Go** |
| **`redb 5.0.1` (`MultiWriter` + `Immediate`)** | `2.86×` | `24.26×` | **`1 / 1`** | `508 / 905` | `0` blocked, **`20.30 MB` CoW bloat** | **PASS (`0` writes)** | `+825,776 B` | **No-Go** |

**Core surprise from honest end-to-end measurement:** None of the packed stores beat loose `v2` on total SSD bytes written! Loose `v2` achieved **`1.47×`** on module-level edits and **`4.06×`** on per-function edits. Replacing loose files with a ring of immutable segments eliminates ~97% of files/inodes (`247 → 4–5`), **not** write amplification: index updates and live-data compaction copying add measurable overhead (`1.72×–2.03×` on Trace A, `5.75×–8.66×` on Trace B). Meanwhile, both embedded B-tree stores suffer severe amplification (`2.62×–4.09×` on Trace A, `17.59×–34.78×` on Trace B) under short-lived CLI open/commit/close invocations.

---

## 2. Corpus, Candidates & Measurement Methodology

### 2.1 Real Captured Corpus

All payloads were captured directly from live `faber` (`3eaf7f67`) runs against the diamond fixtures (`m8` = `2:2:16`, `m36` = `16:4:535`) with schema-matched `emitters/wasm`:

| Payload Group | Source | Count | Total Stored Bytes | Min–Max Size |
| --- | --- | ---: | ---: | ---: |
| `m8` HIR blobs (`FBRB` Zstd-1) | `faber check` + `faber build -t wasm` | 19 | `255,738 B` | `1,790–73,425 B` |
| `m8` output blobs (`FBRB` Zstd-1 `.wasm` + record) | `faber build -t wasm` | 2 | `4,685 B` | `533–4,152 B` |
| `m8` Wasm L3 fragments (`.fwlf`) | `faber build -t wasm` | 8 | `12,541 B` | `445–2,186 B` |
| `m36` HIR blobs (`FBRB` Zstd-1) | `faber check` (`16:4:535`) | 38 | `3,510,490 B` | `3,057–102,039 B` |
| Per-function `#736` HIR blobs (`FBRB` Zstd-1) | Sliced from decoded `m36` HIR + re-encoded Zstd-1 | 150 | `406,245 B` | `222–13,835 B` |

### 2.2 Exact I/O Boundary Instrumentation

To ensure apples-to-apples cumulative write bytes (including WAL writes, checkpoints, last-close writes, index rewrites, and live-data compaction copying — **not** ending directory size):

- **Loose `v2` & Rotating Segments:** Instrumented inside the Rust file wrapper (`write_atomic_counted` and segment appends), counting every `create`, `write` byte, `rename`, `unlink`, `fsync` (`0`), index byte, and compaction copy byte.
- **SQLite WAL (`rusqlite 0.32.1`, exact workspace lockfile version):** Registered a custom `sqlite3_vfs` wrapper (`counting_unix`) delegating to the `"unix"` VFS, intercepting every `xOpen`, `xWrite` (split into `-wal` vs. main `.db`), `xSync`, `xTruncate`, `xDelete`, and `xShmMap` extension. Every write transaction opens a fresh connection, commits, and closes — modeling real short-lived `faber` CLI processes (which trigger last-close WAL checkpointing when no reader holds the database open). `-shm` file size is observed and reported separately.
- **`redb 5.0.1`:** Wrapped `redb::backends::FileBackend` in a custom `CountingBackend` implementing `redb::StorageBackend`, intercepting every `write`, `set_len`, `sync_data`, and range-lock call.

**Zero-write warm-read invariant:** None of the candidates maintain `last_accessed` timestamps or perform writes on cache hits. Every trace asserted `warm_writes == 0` across all warm reads.

### 2.3 Candidate Design Details

1. **Baseline — Loose `v2` (`loose-v2`):** Faithful model of `crates/radix-program/src/ir_cache/{store_v2.rs,store_v2_budget.rs,blob_envelope.rs}`: `lifetime.lock` (`LOCK_SH` / `LOCK_EX`) + `commit.lock`, sharded `blobs/<shard>/<sha>.blob`, `generations/<id>.json`, `heads/<route>.json`, `outputs/{blobs,index}/`, `wasm-fragments/`, `budget-state.json`, zero `sync_all()`.
2. **Candidate 1 — Rotating Immutable Segments + Rebuildable Index (`seg-rewrite-{2m,4m,8m}`, `seg-log-4m`):**
   - Self-describing 54-byte `FBRS` record header (`magic`, `version`, `kind`, `flags`, `seg_gen`, `key_len`, `payload_len`, `payload_sha256`) so the index is 100% rebuildable by linear scan.
   - Every index entry binds `(seg_gen, offset, payload_len, kind, sha256)`.
   - `seg-rewrite-*` atomically rewrites `index.bin` (with trailing SHA-256) on each commit; `seg-log-4m` appends checksummed delta records to `index.log` and compacts to `index.bin` at `64 KiB`.
   - Reclamation acquires non-blocking exclusive `lifetime.lock` (defers if any reader holds `LOCK_SH`), drops dead keys, copies live records out of inactive segments with `>35%` dead bytes into the active segment (honestly counted in both `bytes_written` and `compaction_bytes_copied`), swaps `index.bin`, and only then unlinks reclaimed segments.
3. **Candidate 2a & 2b — SQLite WAL (`sqlite-wal-normal`, `sqlite-wal-off`):**
   - `PRAGMA journal_mode = WAL; PRAGMA auto_vacuum = NONE; PRAGMA wal_autocheckpoint = 1000;` (freelist reuse, never `VACUUM`).
   - Normalized `WITHOUT ROWID` tables: `blobs`, `generations`, `heads`, `gen_refs`.
   - Compares `PRAGMA synchronous = NORMAL` vs. `OFF`.
4. **Candidate 3 — `redb 5.0.1` (`redb-excl-nosync`, `redb-mw-immediate`):**
   - `redb` enforces a hard API constraint (`redb-5.0.1/src/transactions.rs:1416-1421`): `Durability::None` returns `Err(SetDurabilityError::NonDurableCommitUnsupported)` whenever `ConcurrencyMode` is `SingleWriter` or `MultiWriter` (multi-process concurrent access).
   - Consequently, both modes had to be benchmarked separately: `ExclusiveWriter + Durability::None` (zero durability, blocks concurrent processes) and `MultiWriter + Durability::Immediate` (allows concurrent `radix-lsp` + `faber build`, forces `sync_data()` per commit).

---

## 3. Trace A — Module-Level Edit/Build/Revert Loop (50 Edits + 5 Reverts + Tight GC)

Workload: cold populate `m36` (38 blobs, 3.51 MiB) + `m8` outputs/fragments, 10 warm hits, 50 single-module edits (each updating 1 HIR blob, 1 output, 1 fragment, manifest, head), 5 reverts (100% blob dedup). **Logical new payload bytes: `8,321,817 B`.** Budget cap: `6,000,000 B` (retains 3 newest generations + active heads). Peak harness RSS: `201.5 MiB`.

| Backend | Total Bytes Written | Write Amp | Index Bytes | Compaction Copied | WAL Bytes | Main DB Bytes | Write Calls | Creates / Renames / Unlinks | `sync` / `trunc` | Peak / Settled Bytes | Peak / Settled Files | Evicted Gens | Cold (ms) | Warm p50/p95 (ms) | Edit p50/p95 (ms) | Revert p95 (ms) | GC Spike Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **`loose-v2`** | **`12,239,307`** | **`1.47×`** | `389,774` | `0` | `0` | `0` | `473` | `475 / 473 / 301` | **`0 / 0`** | `7,179,176 / 3,561,447` | `170 / 59` | `51` | `39.6` | `16.3 / 16.6` | `16.6 / 19.6` | `29.1` | `32.8` |
| `seg-rewrite-2m` | `14,288,287` | `1.72×` | `647,223` | `1,378,499` | `0` | `0` | **`435`** | `71 / 62 / 4` | **`0 / 0`** | `8,253,747 / 5,406,485` | `7 / 6` | `51` | `27.6` | `12.8 / 13.1` | **`11.6 / 12.8`** | `23.5` | **`15.0`** |
| `seg-rewrite-4m` | `16,927,006` | `2.03×` | `647,223` | `4,017,218` | `0` | `0` | `464` | `68 / 62 / 3` | **`0 / 0`** | `8,018,387 / 3,918,291` | `5 / 4` | `51` | **`25.1`** | `12.0 / 13.1` | `12.1 / 13.6` | `12.8` | `31.8` |
| `seg-rewrite-8m` | `16,629,819` | `2.00×` | `723,672` | `3,643,582` | `0` | `0` | `497` | `90 / 86 / 1` | **`0 / 0`** | `8,357,386 / 7,561,741` | `4 / 4` | `53` | `25.9` | **`11.3 / 11.6`** | `11.6 / 13.0` | **`12.3`** | `41.2` |
| `seg-log-4m` | `16,373,115` | `1.97×` | **`93,332`** | `4,017,218` | `0` | `0` | `464` | `18 / 6 / 8` | **`0 / 0`** | `8,018,387 / 3,918,565` | `6 / 5` | `51` | `27.0` | `12.6 / 12.9` | `12.3 / 12.8` | `13.1` | `30.2` |
| `sqlite-wal-normal` | `34,007,612` | `4.09×` | `0` | `0` | `17,627,184` | `16,379,904` | `12,614` | `59 / 0 / 58` | `173 / 57` | `7,561,216 / 7,561,216` | **`1 / 1`** | `53` | `31.6` | `16.8 / 17.1` | `16.8 / 19.1` | `19.5` | `21.5` |
| `sqlite-wal-off` | `34,007,600` | `4.09×` | `0` | `0` | `17,627,184` | `16,379,904` | `12,613` | `59 / 0 / 58` | **`0`** `/ 57` | `7,561,216 / 7,561,216` | **`1 / 1`** | `53` | `30.4` | `16.7 / 17.1` | `16.8 / 18.9` | `19.2` | `20.7` |
| `redb-excl-nosync` | `21,774,208` | `2.62×` | `0` | `0` | `0` | `0` | `1,745` | `1 / 0 / 0` | `298 / 24` | `12,062,720 / 12,062,720` | **`1 / 1`** | `53` | `66.4` | `26.3 / 43.0` | `36.9 / 87.4` | `83.5` | `104.3` |
| `redb-mw-immediate` | `23,785,600` | `2.86×` | `0` | `0` | `0` | `0` | `2,579` | `1 / 0 / 0` | `508 / 24` | `11,325,440 / 11,014,144` | **`1 / 1`** | `53` | `146.4` | `16.4 / 44.0` | `59.9 / 134.9` | `46.0` | `177.0` |

*Key observations on Trace A:*
- **Loose `v2` writes the fewest bytes (`1.47×`)** because deleting obsolete module files frees disk blocks directly with **zero compaction copying**.
- **Segment size matters:** `seg-rewrite-2m` copied only `1.38 MB` during compaction (`1.72×`), whereas `4m`/`8m` copied `3.64–4.02 MB` (`2.00×–2.03×`) because larger segments mix short-lived edited blobs with long-lived unchanged blobs. `seg-log-4m` slashed index writes by **6.9×** (`647 KB → 93 KB`) and renames by **10.3×** (`62 → 6`).
- **SQLite `NORMAL` and `OFF` write identical bytes (`34.01 MB`, `4.09×`):** turning `synchronous = OFF` eliminates `173` fsyncs, **not** WAL write doubling (`17.63 MB` WAL + `16.38 MB` main DB checkpoint on every CLI close) or the `67` `-shm` mappings and `12,614` write syscalls.
- **`redb` `Durability::None` still executed `298` `sync_data()` calls** across the 56 open/close cycles (~5.3 syncs/close from internal metadata/allocator management on close).

---

## 4. Trace B — Per-Function `#736` Large-File Edit Loop (150 Functions, 100 Edits)

Workload: cold populate 150 real-HIR-derived `FBRB` Zstd-1 function blobs (`406,245 B`, `222–13,835 B` each), 20 warm hits, 100 single-function edits (each updating 1 function blob + a 150-entry generation manifest + head pointer). **Logical new payload bytes: `681,448 B`.** Budget cap: `1,500,000 B` (retains 3 newest generations + active head).

| Backend | Total Bytes Written | Write Amp | Index / Manifest Bytes | Compaction Copied | WAL / Main DB Bytes | Write Calls | Creates / Renames / Unlinks | `sync` Calls | Peak / Settled Bytes | Peak / Settled Files | Evicted Gens | Warm p50/p95 (ms) | Edit p50/p95 (ms) | GC Spike Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **`loose-v2`** | **`2,768,253`** | **`4.06×`** | `2,086,805` | `0` | `0 / 0` | **`555`** | `557 / 555 / 180` | **`0`** | `1,496,894 / 666,314` | `247 / 175` | `90` | `11.3 / 88.7` | `14.9 / 31.9` | `46.8` |
| `seg-log-4m` | `3,917,517` | `5.75×` | **`1,113,358`** | `0` | `0 / 0` | `611` | `118 / 58 / 57` | **`0`** | `2,822,659 / 2,822,659` | **`5 / 4`** | `98` | `29.0 / 65.5` | **`3.7 / 7.5`** | **`10.1`** |
| `seg-rewrite-2m` | `5,908,949` | `8.67×` | `2,635,674` | `469,116` | `0 / 0` | `736` | `134 / 130 / 1` | **`0`** | `2,108,165 / 1,205,820` | **`4 / 4`** | `69` | `6.4 / 10.4` | `7.7 / 40.7` | `68.7` |
| `seg-rewrite-4m` | `5,902,008` | `8.66×` | `3,097,849` | `0` | `0 / 0` | `611` | `162 / 159 / 0` | **`0`** | `2,822,659 / 2,822,659` | **`4 / 4`** | `98` | `6.3 / 9.4` | **`3.7 / 5.3`** | **`9.8`** |
| `sqlite-wal-normal` | `23,703,004` | `34.78×` | `0` | `0` | `12.6M / 11.1M` | `8,934` | `104 / 0 / 103` | `308` | **`1,425,408 / 1,425,408`** | **`1 / 1`** | `98` | `3.6 / 3.9` | `6.1 / 13.0` | `23.0` |
| `sqlite-wal-off` | `23,702,992` | `34.78×` | `0` | `0` | `12.6M / 11.1M` | `8,933` | `104 / 0 / 103` | **`0`** | **`1,425,408 / 1,425,408`** | **`1 / 1`** | `98` | `4.6 / 5.3` | `5.7 / 6.6` | **`8.3`** |
| `redb-excl-nosync` | `11,989,120` | `17.59×` | `0` | `0` | `0 / 0` | `2,527` | `1 / 0 / 0` | `527` | `2,977,792 / 2,973,696` | **`1 / 1`** | `98` | **`1.9 / 2.1`** | `21.2 / 29.4` | `35.9` |
| `redb-mw-immediate` | `16,533,376` | `24.26×` | `0` | `0` | `0 / 0` | `4,268` | `1 / 0 / 0` | `905` | `2,215,936 / 2,199,552` | **`1 / 1`** | `98` | `2.1 / 2.2` | `39.7 / 55.2` | `134.3` |

*Key observations on Trace B (directly informing `#736`):*
- **The bottleneck is NOT blob storage — it is full-manifest rewrites!** In `loose-v2`, `2,086,805 B` out of `2,768,253 B` (**75.4%**) was rewriting the 150-entry JSON manifest on every single-function edit! In `seg-rewrite-4m`, rewriting `index.bin` added another **`3.10 MB` (52.5%)** on top of manifests, pushing write amp to **`8.66×`**.
- **`seg-log-4m` cuts `seg-rewrite` write amp by 34%** (`8.66× → 5.75×`) and index writes by **2.8×** (`3.10 MB → 1.11 MB`), while keeping only **`4–5` files** (vs. `247` peak files for `loose-v2`) and slashing edit p95 by **4.3×** (`31.9 ms → 7.5 ms`).
- **SQLite WAL explodes to `34.78×`** (`23.70 MB` written for `681 KB` of new blobs!) because each single-function edit updates 150 `gen_refs` rows + manifest + head inside 4 KiB B-tree pages, writing every touched page to `-wal` and checkpointing it back to `.db` when the CLI process exits.
- **`redb` reaches `17.59×–24.26×`** from CoW B-tree page amplification and `527–905` `sync_data()` calls.

---

## 5. Trace C — Concurrent `radix-lsp` Long-Lived Reader + 30 `faber build` Writer Commits

Workload: open a long-lived reader holding generation `0` (simulating an open `radix-lsp` session), execute 30 sequential writer commits under a tight `4,500,000 B` budget, verify the reader sees intact generation `0` after all 30 commits, then release the reader and measure the post-release reclaim/checkpoint spike.

| Backend | Reader Survived All 30 | Writers Blocked | Writer p50/p95 (ms) | Bytes Written During Reader | WAL Peak (B) | `-shm` (B) | Dir Peak (B) | Settled After Release (B) | Deferred Reclaims | Post-Release Write Spike (B) | Post-Release Spike (ms) |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`loose-v2`** | Yes | `0` | `39.7 / 64.5` | **`2,929,120`** | `0` | `0` | **`6,459,662`** | **`3,636,969`** | `20` | **`61`** | `21.1` |
| **`seg-rewrite-4m`** | Yes | `0` | **`23.7 / 34.7`** | `3,199,765` | `0` | `0` | `6,486,374` | `3,799,721` | `21` | `1,504,102` | `36.9` |
| `sqlite-wal-normal` | Yes | `0` | `31.0 / 37.7` | `5,257,152` | `5,257,152` | `32,768` | `8,947,648` | `4,362,240` | `0` | `2,895,872` | `11.0` |
| `sqlite-wal-off` | Yes | `0` | `30.8 / 88.3` | `5,257,152` | `5,257,152` | `32,768` | `8,947,648` | `4,362,240` | `0` | `2,895,872` | **`8.5`** |
| `redb-excl-nosync` | Yes | **`30 / 30`** | — | `0` | `0` | `0` | `4,853,760` | `9,703,424` | `0` | `3,761,408` | `36.6` |
| `redb-mw-immediate` | Yes | `0` | `49.0 / 56.8` | `8,064,128` | `0` | `0` | **`20,295,680`** | **`20,189,184`** | `0` | `114,112` | `50.7` |

*Key observations on Trace C:*
- **`redb` (`ExclusiveWriter`) is disqualified:** failed `30/30` writer opens (`Database already open. Cannot acquire lock.`) while `radix-lsp` held a read handle.
- **`redb` (`MultiWriter`) balloons on disk:** CoW page retention pushed the database file to **`20.30 MB` peak (`20.19 MB` settled)** — **`5.5×` larger** than `loose-v2` (`3.64 MB`) or `seg-rewrite-4m` (`3.80 MB`).
- **SQLite WAL pins `-wal` at `5.26 MB`** (+ `32 KiB` `-shm`) until the reader exits, then writes a **`2.90 MB`** checkpoint spike to the main DB.
- **Loose `v2` & Rotating Segments** both defer reclamation cleanly under `flock(LOCK_SH)`, keep generation `0` verified and intact throughout all 30 commits, and settle cleanly back to **`3.64–3.80 MB`**. Loose `v2`'s post-release GC writes only **`61 B`** (`budget-state.json`) and unlinks `58` dead files; rotating segments compacts `1.50 MB` of live records before unlinking the old segment.

---

## 6. Trace D — Read-Only Store (`chmod 0555`/`0444`) & Fault Injection

All candidates were verified against a read-only `0555`/`0444` directory snapshot (checking both exact `(len, ino, mtime)` equality and `bytes_written == 0`) followed by truncation, corrupt-index/WAL, and bit-flip fault injection:

| Backend | Read-Only `0555`/`0444` Warm Hit | Zero Mutations | Fault Injection Result (`0` false hits) |
| --- | --- | :---: | --- |
| **`loose-v2`** | **PASS (`0` writes)** | Yes | `truncated_blob`: SHA-256 mismatch → clean miss. `corrupt_head_json`: parse error → clean miss. |
| **`seg-rewrite-4m`** | **PASS (`0` writes)** | Yes | `truncated_index_wraparound`: clean miss → **rebuilt 37/37 entries** from `FBRS` headers → recovered. `torn_segment_tail`: detected `1` torn tail, rebuilt `37/37`, recovered. |
| `sqlite-wal-normal` | **Plain RO: FAIL** (`attempt to write a readonly database`); `immutable=1`: OK (`0` writes) | Yes | `truncated_db_50pct`: `DatabaseCorrupt (11)`. `corrupt_wal`: ignored unindexed WAL safely (`quick_check = ok`). **`bit_flip_active_blob`: `sqlite_quick_check = Ok(true)`** — caught *only* by app SHA-256! |
| `sqlite-wal-off` | **Plain RO: FAIL** (`attempt to write a readonly database`); `immutable=1`: OK (`0` writes) | Yes | Identical to `NORMAL`: requires app-layer SHA-256 + wipe-and-rebuild on `SQLITE_CORRUPT`. |
| `redb-excl-nosync` | **PASS (`0` writes)** | Yes | `truncated_db_50pct`: `Err(Database repair aborted.)`. `bit_flip_db`: SHA-256 mismatch → clean miss. |
| `redb-mw-immediate` | **PASS (`0` writes)** | Yes | `truncated_db_50pct`: `Err(I/O error: failed to fill whole buffer)`. `bit_flip_db`: SHA-256 mismatch → clean miss. |

**Important safety findings:**
1. **SQLite WAL cannot be opened read-only safely on a read-only directory** without `file:...?mode=ro&immutable=1` — and SQLite documents `immutable=1` as unsafe if any other process writes to the DB concurrently. Plain `SQLITE_OPEN_READ_ONLY` fails because WAL tries to create/write `-shm`.
2. **SQLite B-tree pages have no payload checksum:** flipping a byte inside an active `kind=1` blob passed `PRAGMA quick_check` (`Ok(true)`)! Application-layer SHA-256 verification remains mandatory regardless of storage engine.
3. **`redb`'s `Database::open` warns** it may panic on external corruption unless `Builder::set_check_integrity_on_open(true)` is enabled (which scans and verifies every page checksum of the committed trees on open).
4. **Rotating segments with `FBRS` self-describing headers** recovered cleanly from both a truncated `index.bin` during multi-segment wraparound and a torn segment append tail with `0` false hits.

---

## 7. Compile-Time & Stripped Binary-Size Cost

Measured on clean offline `--release` (`strip = true`) builds of a minimal single-function binary (`Darwin`, `arm64`):

| Dependency | Clean Release Build | Stripped Binary Bytes | Standalone Delta vs. `none` | Incremental Workspace Delta |
| --- | ---: | ---: | ---: | --- |
| `none` (baseline) | `0.54 s` | `342,112` | `+0` | — |
| `zstd = "=0.13.6"` (`default-features = false`) | `12.09 s` *(under load; Q5 isolated: `3.14 s`)* | `756,928` | `+414,816` | **`0 B`** (already in `radix-program`) |
| `rusqlite = "=0.32.1"` (`bundled`, `column_decltype`, `hooks`) | `27.58 s` | `2,025,904` | `+1,683,792` | **`~0 B`** (already in `faber-leaf`!) |
| `redb = "=5.0.1"` | `10.02 s` | `1,167,888` | `+825,776` | **`+825,776 B`** (net-new crate) |

**Workspace SQLite overlap verified via `cargo tree -i faber-leaf -e normal`:** `faber-leaf` already bundles `rusqlite 0.32.1` + `libsqlite3-sys 0.30.1` (`bundled`, `column_decltype`, `hooks`), and is already linked unconditionally by `faber`, `radix-program`, `radix-module`, `radix-lsp`, `radix-mcp`, `radix-mir-values`, `radix`, `faber-host-clif`, `faber-device-runtime`, `faber-emitter-protocol`, and `proba`. Thus SQLite would add negligible binary/compile overhead — **it is rejected on write amplification (`4.09×–34.78×`), WAL pinning, and read-only `-shm` behavior, not binary size.**

---

## 8. Go / No-Go Recommendation & Next Steps

### Verdict

1. **Module-level caching (current `v2`, default-on since `#884`): `NO-GO` to migrate — KEEP loose `v2`.**
   - Wins outright on SSD wear (`1.47×` vs. `1.72×–2.03×` segments, `2.62×–2.86×` `redb`, `4.09×` SQLite WAL), `0` fsyncs, `0` blocked writers, zero-write `0555`/`0444` warm reads, and a `61 B` post-reader GC spike.
   - Only `59` settled / `170` peak files for the 38-module `m36` diamond — well below any filesystem scaling cliff.
2. **Per-function caching (`#736` / Experiment U): `CONDITIONAL GO` for Rotating Immutable Segments + Log-Delta Index (`seg-log`).**
   - **Precondition:** Only build it *after* Experiment U (`#736`) demonstrates real-world per-function speedups and requires bounding file counts (hundreds/thousands of per-function files → ~4–5 files).
   - **Design requirements from this benchmark:**
     - Use **smaller segments (`2 MiB`)** or segregate long-lived unchanged artifacts from high-churn edited records to minimize compaction copying (`1.38 MB` at `2 MiB` vs. `4.02 MB` at `4 MiB`).
     - Use an **append-only checksummed `index.log`** compacted to `index.bin` at `~64 KiB` (cuts index write bytes by `2.8×–6.9×` vs. snapshot rewrite).
     - **Replace full JSON manifests with compact/delta manifests** before shipping per-function caching — Trace B proved full-manifest rewrites account for **75%** of `loose-v2` writes!
     - Retain the existing `flock(LOCK_SH)` / `flock(LOCK_EX)` lifetime contract so inactive segments are never unlinked or reused while `radix-lsp` holds a snapshot, and keep SHA-256 verification inside every `FBRS` record header so `index.bin` stays 100% rebuildable.
3. **SQLite WAL (`NORMAL` / `OFF`) and `redb 5.0.1`: `NO-GO`.**
   - Do not revisit either backend for the disposable checkout-local IR cache unless Faber switches to a **persistent daemon** that eliminates per-CLI-close WAL checkpointing (even then, SQLite page churn and read-only `-shm` failures remain structural disadvantages versus `seg-log`).

---

## 9. Reproducing This Benchmark

This experiment intentionally leaves `Cargo.toml` and `Cargo.lock` untouched. To reproduce on macOS/Linux:

1. Build a schema-matched Wasm emitter plugin into a temp directory (`TMP_CAP="$(mktemp -d)"`):
   ```sh
   faber build -t clif -o "$TMP_CAP/plugin" emitters/wasm
   ```
2. Generate real `m8` (`2:2:16`, check + wasm build) and `m36` (`16:4:535`, check) `target/faber/ir/v2/` stores under `$TMP_CAP` using `emitters/wasm/tests/bench_package_hir_scale.py`'s `build_diamond_fixture`.
3. Create an isolated Cargo crate (`BENCH_DIR="$(mktemp -d)"`) pinning `rusqlite = "=0.32.1"` (`bundled`, `column_decltype`, `hooks`), `redb = "=5.0.1"`, `zstd = "=0.13.6"` (`default-features = false`), `serde`, `serde_json`, `sha2`, and `libc`, implementing:
   - `counting_unix` `sqlite3_vfs` wrapper (intercepting `xWrite`, `xSync`, `xTruncate`, `xDelete`, `xShmMap`),
   - `CountingBackend` wrapping `redb::backends::FileBackend` (forwarding `StorageBackend` including range locks),
   - `LooseV2Store` and `SegmentStore` (`FBRS` 54-byte header, `SnapshotRewrite` + `LogDelta`, `flock` lifetime locking, honest compaction copy accounting),
   - Traces A, B, C, and D as specified in §§3–6.
4. Run `cargo build --release` and execute against `$TMP_CAP`.
5. Clean up temporary directories with `trash "$TMP_CAP" "$BENCH_DIR"` (never `rm`).
