# Radix Shipyard Agent Rules

These rules apply to **every** Shipyard role (`agent`, `plan`, `triage`, `reject`, `review`, `judge`, `cto`, `mentat`, `compact`, `stuck`, `audit`).

## What `Done when` May and May Not Require

`Done when` describes **code and verifiable in-lane test outcomes** that an agent PR can satisfy. It is **never** a release checklist of builds, receipts, CI artifacts, or human follow-ups.

- **Allowed in `Done when`:**
  - Observable compiler/runtime behavior verified by targeted crate tests (`cargo test --locked -p <crate> <test_filter>`).
  - Scoped proof via `check-changed` (rustfmt on touched files, targeted `cargo check --locked --all-targets`, static checks, `scripta/check-open-core-boundary`).
  - CPU `clif-jit` corpus or CLI checks (`faber corpus|run|check ...` with no other `--target`/`--device`) verified via `"met": "after_merge"`.
- **Forbidden in `Done when` (never author, carry forward in compaction, uphold in Judge/CTO, or block on in review; scrub via `illegal_done_when` in `triage`/`reject`):**
  - Building or testing the `faber` binary (`cargo build -p faber`, `cargo test -p faber`), workspace-wide `cargo test`/`clippy`/`cargo doc`, `cargo test -p radix-hygiene`, `./scripta/test --stage 1-4`, or `./scripta/test --full`.
  - Delivering execution receipts, uploading/attaching CI artifacts or run logs, or running external toolchains / equipped-CI diffchecks (`gfortran`, `cobc`, `fpc`, `diffcheck` against `faber run`, timing/speedup/quiet-period receipts, `--ignored` benchmarks).
  - Running the MIR interpreter (`--device interpreter`, `-c`, REPL) or physical GPU/CUDA/Metal execution in-lane.
  - Posting comments or reporting links to other GitHub issues (implementer agents have no GitHub credentials).
  - Creating, modifying, or "authorizing" `.github/workflows/*` files (the GitHub App token lacks `workflows` permission; GitHub rejects every workflow push).
  - Adding or translating rows in `role = "translated"` locale packs (`ar`, `de`, `es`, `fr`, `he`, `hi`, `pt-BR`, `ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`), or running `./scripta/check-locale-sweep` in feature/coding PRs (periodic localization sweeps own translated packs).
- **When only unexecutable receipts/builds/workflows remain:** If all legal code and test work is already landed on `main`, close the issue as completed (or route genuine human-only verification to `needs:human` without looping implementer agents).

## Standing Repository Invariants

- **Frozen ceilings:** Never raise `scripta/check-tracked-file-size.allow` or `naming_budgets.toml`; split new tests into `*_test.rs` files instead.
- **Open-core boundary:** Keep private-backend references out of public crates (`scripta/check-open-core-boundary`).
- **Locale packs (core-only for feature PRs):** Feature/coding issues and PRs update only `role = "core"` packs (`en`, `la`) plus `grammar/sources/grammar.jsonl` when `grammar/sources/source.fg` changes (and run `python3 scripta/locale-pack-tool.py prune --all --write` if retiring keys/codes). Never translate `role = "translated"` packs in feature PRs; periodic localization sweeps own them.
- **Language changes:** Any change to Faber syntax, semantics, or program meaning requires `language:ruled` with an explicit operator `**Ruling:**` comment on the linked issue.
- **Skills:** Only consult `skills/faber/SKILL.md` or `skills/faberlang/SKILL.md` via targeted `rg` when a specific rule is unclear; never read either file in full.
