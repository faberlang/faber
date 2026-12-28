# Compiler Work

Use this reference for parser, syntax tree, diagnostics, recovery, semantic,
or IR lowering work (HIR, AIR, MIR, LIR, KIR) in this repository, not for
writing `.fab` application code.

The compiler driver is `crates/radix-module`; semantic analysis is
`crates/radix-semantic`. The lexer, parser, syntax tree, types, HIR, AIR, MIR,
LIR, KIR, and backends are their own crates (see the 80-member crate map in
`SKILL.md`). Follow the live tree instead of a memorized list.

Co-authorities: `grammar/sources/source.fg` (+ `prose.en.md`), `corpus/`,
`docs/design/`, and the charters at the top of each source file.

## When to use

- clean up recent parser, syntax, or diagnostics work
- tighten code after a language feature landed in the compiler
- review compiler changes for grammar fidelity and mechanical correctness
- fix syntax-phase or lowering bugs without losing the visible structure of the grammar
- add or review file charters, roadsigns, or rationale comments

Typical first stops: `crates/radix-parser/src/`, `crates/radix-syntax/src/`,
`crates/radix-diagnostics/src/`, `crates/radix-lexer/src/`,
`crates/radix-semantic/src/passes/`; descend into `crates/radix-air`,
`crates/radix-mir-lower`, `crates/radix-lir-lower`, `crates/radix-kir-lower`,
or `crates/radix-module` when the root cause or cleanup boundary demands it.

Not for: broad hygiene unrelated to compiler mechanics, architecture critique
disconnected from current code, or generic style cleanup outside phase
boundaries.

## Core stance

The language is mechanical on purpose; the compiler should honor that.

- Grammar is law. Check `grammar/sources/source.fg` and `corpus/` before inventing a rule.
- Preserve explicit syntactic distinctions; do not collapse node shapes early
  because downstream code could recover the meaning.
- Keep parse decisions local when the grammar allows it. Prefer predictive
  clarity over clever inference.
- Recovery is part of correctness. Malformed input produces diagnostics and
  forward motion, not a panic, a hang, or silently dropped structure.
- Diagnostics are code-first: emit a flat `[EWI]nnnn` code (`DiagnosticId`) and
  named args, leaving prose to the reader packs. Default CLI output expands the
  message and help; `--no-diagnostics` prints compact identity (`error[E####]`),
  and `faber explain <CODE>` shows catalog detail.
- A new diagnostic requires a registry entry
  (`crates/radix-diagnostics/src/registry.rs`), a catalog entry
  (`crates/radix-semantic/src/catalog*.rs`), and message/help rows in
  `locale/{en,la}/pack.toml` (`[diagnostics.<CODE>]`) in the same change.
  `crates/radix-module/src/*_pack_completeness_test.rs` and
  `python3 scripta/check-diagnostic-registry.py` enforce completeness. Tests
  assert code and args, never prose.
- Make phase boundaries, recovery points, and invariants visible in the code.
- Refactor only when it sharpens structure; do not hide grammar truth behind
  abstraction.

## Mechanical biases

- keyword-led constructs are a feature, not noise
- early syntactic signaling stays visible in parser code
- type-first syntax stays explicit in AST shape and parser helpers
- node shape mirrors what the source made unambiguous
- spans, node IDs, and attached annotations are real compiler data
- fallback guessing in a later phase is usually evidence an earlier phase got
  lazy

If a cleanup makes code shorter but blurs one of these, reject it.

## Workflow

### 1. Orient to the construct

Read the grammar and the nearest `corpus/` exempla before touching code. Inspect
the exact recent change and its neighbors. Name the phase boundary (lexing,
parsing, syntax tree, diagnostics, semantic, HIR, AIR, MIR, LIR, KIR) and the
invariants that should hold there before editing.

### 2. Check mechanical fidelity

Which token announces the construct? Where does disambiguation happen? What
must survive into the syntax tree? Which spans, annotations, or node IDs stay
attached? If parsing fails halfway, where does synchronization resume? Is a
later phase compensating for an avoidable syntax-phase blur? Start from the
construct, not the implementation.

### 3. Fix the real boundary

- grammar misunderstandings belong in parser logic or tree shape
- missing source facts belong in syntax structures, not downstream guesswork
- weak diagnostics belong in the diagnostics path, not in comments
- recovery bugs belong in synchronization and control flow, not scattered guards

If the root cause is structural but the safe fix is small, make the smallest
honest correction and say plainly what design debt remains.

### 4. Shape the code

Give helpers one syntactic job each. Keep the happy path visible. Use guard
clauses to expose failure edges. Align sibling branches that correspond to
sibling grammar forms. Extract only helpers that map to named grammar concepts.
Keep token movement obvious; hidden advancement is a footgun.

### 5. Present the source

Follow `references/compiler-source-presentation.md` after correctness and
structure are settled. A routine local change reviews the touched charter and
adjacent rationale only.

### 6. Validate

Smallest proof first, then widen:

- targeted `_test.rs` files in the owning crate
- `cargo check --locked -p <owning-crate> --all-targets` and
  `cargo test --locked -p <owning-crate> <filter>`
- `faber debug parse` / `faber check --lower` / `faber emit -t <target>` on
  `corpus/` files that exercise the construct (inspect emitted LIR/LLVM/ISA/Rust
  text directly for perf-sensitive changes)
- `faber corpus corpus/reference --target clif-jit` and `--target roundtrip`
  when behavior crosses phases or the formatter

Validate both directions: valid exempla still flow through, and malformed input
reports the right diagnostics and continues safely.

### 7. Fan out

When the work splits cleanly into one fix per crate or per emitter, decompose
and verify units under the `parallel` skill (`skills/parallel/SKILL.md`),
choosing **intra-PR subagent fan-out** (shared branch, disjoint files, subagents
never commit) for tightly coupled edits or **independent issue/PR fan-out**
(isolated clones, separate branches/PRs, never ad-hoc `git worktree`) when units
need independent builds or Cargo edits. Four repository facts govern how units
must be cut and what goes into every brief:

- **Emitter coverage spans the emitter crate and driver routing tests.**
  Target-specific emit and pipeline proofs live with each emitter
  (`emitters-rs/<target>/`, `emitters/<target>/`, or `emitters-gen/<target>/`),
  while driver-level routing and delegation tests live in
  `crates/radix-module/src/backend_smoke.rs`,
  `crates/radix-module/src/mir/fmir_target_delegation_test.rs`, and
  `crates/radix-module/src/services/check_backend_test.rs`. Never assign two
  parallel writers the same shared driver test file.
- **Every tracked lockfile is shared.** **20** `Cargo.lock` files are currently
  tracked (`git ls-files Cargo.lock '*/Cargo.lock'`): the root `Cargo.lock`,
  `crates/radix-hir-fhir/tests/lean-consumer/Cargo.lock`, 17
  `fixtures/charon/*/Cargo.lock` fixtures, and
  `tools/rust-import/extract/Cargo.lock`. Any dependency change rewrites its
  lockfile, and `./scripta/check-lock-resolution` checks every tracked
  `Cargo.lock` under `--locked`. Never allow concurrent edits to lockfiles in a
  shared checkout — either forbid dependency edits inside a fan-out or isolate
  each unit in its own clone/PR.
- **Socket-binding tests are load-sensitive.** `crates/faber-leaf/src/`
  (`tcp_test.rs`, `http_test.rs`, `http_intake_test.rs`,
  `http_persistence_test.rs`, `websocket_test.rs`, `error_test.rs`) binds
  loopback ports and reads raw sockets. When many parallel jobs run on one host,
  treat a socket timeout there as suspect, report it, and re-run on an idle host
  before calling it a regression (`http_test.rs` caps raw-socket reads/writes at
  5 s).
- **Record the baseline first.** Run the target check/test once before fanning
  out and paste any pre-existing failures into every brief
  (`skills/parallel/scripts/lane-brief.md`, Baseline), so workers do not waste
  turns re-diagnosing pre-existing noise.

## What to inspect

- token consumption and lookahead clarity
- synchronization boundaries
- syntax node shape and whether fields pay rent
- span coverage, annotation attachment, node identity
- source distinctions lost during parsing
- parser loops that may fail to advance
- diagnostics precision
- ad hoc downstream recovery for upstream syntax mistakes

## Red flags

- token advancement that is hard to audit
- helpers named after implementation accidents instead of grammar concepts
- syntax variants merged because the parser wanted less work
- recovery that can stall, recurse badly, or skip too far
- diagnostics that describe the implementation's confusion
- later phases inferring facts the parser already knows
- formatting-only cleanup that obscures token flow or invariants
- generic abstractions that erase the rhythm of the grammar

## Review output

Findings first, in this order:

1. Mechanical problem: the one compiler boundary that is wrong or messy.
2. Findings: flat bullets by severity.
3. Cleanup plan: the exact parser, tree, diagnostics, or lowering changes.
4. Validation: what ran and what still needs to.
5. Residual risk: only if something important remains.

For implementation, report the boundary corrected, the shape pruned, and how it
was validated.

## Success criteria

The code matches the grammar more directly than before; the tree preserves the
distinctions the source made explicit; malformed input behaves better, not
merely differently; diagnostics are more precise; token flow is easier to
follow; the file charter stays truthful and stable.
