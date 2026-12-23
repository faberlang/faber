# Built-in run-time errors deliver enum error codes, not prose text

**Status:** approved 2026-11-25 (operator ruling). The direction this note
serves is that caught built-in failures carry locale-neutral error codes as
enum members instead of string messages, with the readable sentence left to
the uncaught report. The note settles the four open points that direction
left as design work: family structure, the form of the identity, the
program-surface test form, and host-side payload detail.

## Where things stand

A caught built-in failure delivers prose. Measured on main:

```
do { const i32 n ← "abc" ↦ i32 } catch err { print err }
```

prints `text to integer conversion failed`. The caught value is a `textus`.
It is the program's only handle on which failure happened, it is a wording
contract, and it leaks Latin type names into an en-surface program.

The identity machinery already exists and is unused at this seam:

- `crates/radix-runtime-contract/src/fault_codes.rs` holds the flat `ERRnnn`
  registry: one row per declared `(family, variant)` pair, allocation in
  creation order, numbers fixed forever, retired numbers never reused. Today
  it covers the fifteen `IoFault` variants of `native/norma/src/fault.fab`
  (ERR001-ERR015).
- `scripta/check-fault-registry.py` is the stage-1 gate that keeps the
  registry in exact correspondence with declared `.fab` fault unions: every
  declared variant has a row, every row names a declared variant, numbers
  have no gaps and no duplicates.
- `Trap` (`crates/radix-runtime-contract/src/trap.rs`) is already the enum of
  built-in failure kinds — index bounds, map misses, range steps, conversion
  failures — with `Trap::text()` fixing the one stable wording per kind on
  every route (runner, MIR lowering, CLIF runtime). Its doc carries the
  "when per-issue codes land" note for the trap line; the codes are the part
  that has not landed.
- `RunnerError` (`crates/radix-mir-values/src/error.rs`) carries `code` +
  `issue` + args, but `RunnerError::conversion` derives the issue slug from
  the message prose, and `failure_channel_value`
  (`crates/radix-mir-interpreter/src/lib.rs`) drops the identity when it
  shapes the caught value: a text channel receives `Value::Str(message)` and
  nothing else. Only leaf I/O failures travel structured today (the
  `kind`/`path` record that Norma's `io_fault_from` converts back into
  `IoFault`).

So the remaining work is deciding the built-in families, and surfacing the
identity to the caught value. That is what the four points decide.

## Point 1: one error enum, or one per family?

**Proposal: one declared union per family, in the same `.fab` fault-union
form the gate already audits.** This is what both precedents do: the checker
splits `SEM`/`PARSE` families, and the registry carries a `family` column
with `IoFault` as the first family. One flat enum of every built-in failure
would put forty-plus variants in one name space, make every `discerne`
list every variant, and give unrelated failures one type — the checker
rejected that shape for diagnostics for the same reasons.

The families mirror the groups `Trap` already has; variant names come from
the existing trap kinds and stay the words the registry rows name:

| Family (en surface) | Covers |
| ------------------- | ------ |
| `ConversioFault` (en `ConversionFault`) | every `ConversionTrap`: failed, out of range, per source/target pair as payload |
| `IndexFault` | negative index, list/text/bytes index out of bounds, window out of bounds |
| `MapFault` | missing key, map changed during iteration, bounded push at capacity |
| `RangeFault` | range step, interval step, interval bounds, interval clamp empty |
| `ArithmeticaFault` (en `ArithmeticFault`) | division by zero, overflow, modulus, shifts, negative exponent |

`mori`, a failed `adfirma`, and the CLIF runtime consistency checks stay out:
they are fatal and uncatchable, so no program can ever match their identity;
their sentence remains their whole surface.

Where the unions are declared: not in Norma. `IoFault` lives in
`native/norma/src/fault.fab` because Norma owns the I/O crossing; built-in
failures are language-owned. Ruled: the fault source ships with the
embedded runtime support as `runtime/faults.fab`, is added to the registry
gate's `--faults` list so the same stage-1 audit covers both files, and
reaches every program through an **implicit prelude** — no `norma:` import
is required to name a built-in family union.

## Point 2: number, slug, or both?

**Proposal: both, as one identity, allocated from the existing `ERRnnn` flat
space.** This is what the checker does (`SEM016` +
`conversio_via_target_takes_no_hint`) and what the registry encodes (`ERR001`
+ `IoFault.NotFound`). The number is stable
forever, fits wire records, device fault reports and stored logs, and is the
only form a device lane can carry; the variant name is what an LLM author and
a `discerne` arm read. One identity, two renderings — never a number that
one surface invents from the slug at read time.

Allocation continues after ERR015 in creation order. `Trap`'s per-issue note
says the uncaught trap line becomes `error[F####]: <text>`; that separate
`F####` space is **withdrawn** by this proposal: there is one code space, the
registry's. A trap that reaches stderr uncaught prints its code the way the
panic intrinsic already prefixes registered faults
(`runtime_panic.rs`): `error[ERRnnn]: text to integer conversion failed`,
with the code the conversion variant holds when the rows are issued.

## Point 3: what does a program write to test for one?

**Proposal: `discerne` over the family union, binding the payload.** The
natural form:

```
do { const i32 n ← "abc" ↦ i32 } catch err {
    discerne err {
        case ConversioFault.Failed { from, to } → print "no {from}→{to}"
        case ConversioFault.OutOfRange { from, to } → print "too big for {to}"
        ceterum → print "other"
    }
}
```

`catch err` binds the family union type instead of `textus`; a `ceterum` arm
keeps the family open for growth, exactly like the checker's coverage rule.
A program that wants the old sentence converts: the union's display keeps the
stable trap sentence as its `Display`, code-prefixed (`[ERRnnn] ...`), so
uncaught reports and `print` after an explicit conversion read with the code
in front, never as the bare sentence.

Mixed error types in one `do` block: a block whose body can fail with
distinct error types accumulates them into a union type using the same
`fresh_union_hole()` machinery that `trap { ... }` already uses — a single
error type binds directly, multiple error types bind as a union (for
example `ConversionFault | IoFault`), matchable by type without splitting
the block.

Transition: existing `catch err { print err }` programs change what they
print (the variant display, code-prefixed, not the bare sentence), so every
`.expected` golden that pins a caught sentence needs a sweep, not yet
costed. The uncaught stderr report keeps its sentence and
gains only the `[ERRnnn]` prefix, so goldens that pin uncaught output change
by one token.

## Point 4: does a host-side error carry details?

**Proposal: a variant carries only facts that are compile-time constants per
site; the offending runtime value stays on the uncaught report.** A device
lane records only which failure site fired — it has no host channel to
carry a runtime value — so a device-reachable fault keeps a constant
payload per site. The payload fields a family declares must
therefore be identical on the runner, the interpreter and every emitting
target for the same site — that is what makes "matched by its code" a real
cross-target contract rather than a host-only one.

Concretely: `ConversioFault.Failed` carries `from`/`to` — the source and
target type names, fixed by the conversion site's types — and never the bad
text. An `IndexFault` index-out-of-bounds variant carries no index. The
runtime value (the text that failed to parse, the index that overflowed)
remains where it is today: the `detail` of the uncaught report. A payload
that wants the value would split host and device shapes and break the
one-identity rule of point 2.

## Consequence for kernels (deferred)

While every built-in error is text, the kernel-legality rule in
`crates/radix-semantic/src/passes/kernel_legality.rs` — a kernel may declare
`⇥ text` and nothing else — is consistent. Once built-ins deliver
these unions, the consistent rule is that a kernel reports the same family
union as the host, constant per site — which is exactly what point 4's
per-site-constant rule guarantees. Amending the kernel error channel from
`⇥ text` to the built-in fault unions is **deferred to a separate follow-up,
after the host and CLIF routes land** (with a paired device run); this note
does not amend the rule.

## Cost, and what approval buys

Named costs, none yet counted against a lane:

- the sweep of tests and `.expected` files that pin current caught-error
  sentences (not yet counted);
- registry rows and the `.fab` family declarations, gated by the existing
  stage-1 audit;
- `failure_channel_value` learns the family record shape for every route,
  mirroring how the `kind`/`path` record already works for `IoFault`;
- the per-target emitters must carry the same union and the same codes;
  `runtime/c/faber.h` already repeats the registry table and its sync test
  extends by construction;
- the kernel `⇥` ruling amendment.

The exemplar that proves the change is
`corpus/behavior/conversio-error-sites/text-to-number-failures-at-several-sites-reach-the-catch`:
its four catch sites match `ConversioFault` variants by identity, with no
string comparison, and the same codes hold on the runner and every emitting
target. That, with the operator's approval of the four points above, is the done
condition of the direction this note serves.

## RangeFault reachability audit (2026-12-10)

prior work audited every `RangeFault` identity and every range access site
for a catchable channel: a failable call whose `⇥` channel or `fac … cape`
handler could receive one of the four variants as an `erratum<RangeFault>`
carrier. None exists. Each route below ends the process, and no site
attaches `fault_family`/`fault_variant` to a thrown carrier, so the identity
(`Trap::fault_identity`, pinned in `crates/radix-runtime-contract/src/trap_test.rs`)
never reaches a handler. A channel would need a language ruling (a failable
intervallum operation, or a guard lowered as a throw); it is not invented
here, and fatal range behavior is unchanged.

| Identity | Code | Sentence (`Trap::text`) | Where it is raised |
| -------- | ---- | ----------------------- | ------------------ |
| `RangeFault.RangeStep` | ERR028 | `range step must be positive` | A stepped range whose runtime step is not positive: MIR lowering emits a runtime abort (`crates/radix-mir-lower/src/lower/control/range_loop.rs`, `collection_loop.rs`; pinned by `control_test.rs`), the interpreter raises the internal `runner_range_step_not_positive` at loop entry (`crates/radix-mir-interpreter/src/runtime.rs`; no fault record, not a call failure), Rust emits `faber::trap::require(step > 0, faber::Trap::RangeStep)` (`crates/radix-hir-rust/src/expr/control/iteration.rs`, `runtime/rust/src/trap.rs`), C `c_abort_lit`, Go `trap_form::fail`, Swift `faberFail(…, 70)`, TS `__faberRaise` / runtime `raise(…, 70)`, Python `FaberTrap`. A constant non-positive step is the compile-time refusal `SEM011 range_step_not_positive`, never a runtime fault. |
| `RangeFault.IntervalStep` | ERR029 | `interval step must be positive` | Intervallum construction on CLIF: `trap_if(invalid, INTERVAL_STEP)` (`crates/radix-mir-clif/src/lower/collections/aggregate.rs`) and the runtime's `interval_stride` (`runtime/clif/src/interval.rs`); a stepped text window on Rust (`trap::fail`, `runtime/rust/src/textus.rs`), C (`faber_trap`, `runtime/c/faber_text_ops.inc`), Go (`panic(TrapFail(…))`, `runtime/go/rt.go`), Swift (`faberFail`), TS (`__faberRaise(…, 70, false)`). |
| `RangeFault.IntervalBoundsMonotonic` | ERR030 | `interval bounds must be monotonic (start ≼ end)` | Intervallum construction on CLIF only: `trap_if(reversed, INTERVAL_BOUNDS_MONOTONIC)` (`crates/radix-mir-clif/src/lower/collections/aggregate.rs`). No other route raises this sentence. |
| `RangeFault.IntervalClampEmpty` | ERR031 | `interval clamp produced an empty interval` | `clamp` on disjoint ranges: CLIF `trap_if(empty, INTERVAL_CLAMP_EMPTY)` (`crates/radix-mir-clif/src/lower/collections/interval.rs`), Rust `trap::fail` (`runtime/rust/src/intervallum.rs`), C `faber_trap` (`runtime/c/faber_exact.inc`), Go `panic(TrapFail(…))` (`runtime/go/intervallum.go`), TS runtime `raise(…, 70)`, Python `FaberTrap`. |

Evidence that no catchable channel exists:

- **No range method reports on `⇥`.** Every `Range` receiver row of the
  intrinsic registry is non-failable and carries no range-checked argument
  (`range_receiver_declares_no_failable_method`,
  `crates/radix-intrinsics/src/catalog_invariants_test.rs`). Range
  construction, `itera` and reductions are expressions and statements, not
  calls, so the checker has no alternate exit a handler could bind.
- **Every runtime site is process-terminal.** The MIR abort, the CLIF
  `trap_if`, Rust `trap::raise`/`trap::fail` (`std::process::exit` once
  `exit_on_trap` is in force), Go `TrapFail` (every generated handler
  re-panics it; the entry's `TrapHandle` ends the process), C `faber_trap`,
  Swift `faberFail`, Python `FaberTrap` (not a `FaberError`; the lane launch
  carries it across the pool under its own `trap` mark, apart from the
  catchable `error` channel) and the TS runtime trap (no `__faberConversion`
  marker: "a runtime trap is not" recoverable) all end the program with
  exit class 70.
- **The interpreter's typed-channel route does not reach a range site.**
  `propagate_runtime_failure` (`crates/radix-mir-interpreter/src/calls.rs`)
  delivers a built-in fault as a family carrier only when a *call* fails
  with `fault_family`/`fault_variant` attached inside a function declaring
  `⇥ E`; the range-step failure is an internal failure raised at loop entry
  with no fault record.
- **No corpus case catches one.** `rg RangeFault corpus/` finds only
  `corpus/behavior/intervallum-clamp/disjoint-range-clamp-traps`, which
  expects the fatal trap line and a non-zero exit.

Observations left as found: on the Rust route the interval step and
clamp-empty sites go through `trap::fail` with a plain sentence, whose
`fail_with` coder maps only `ArithmeticaFault` sentences, so those two lines
print uncoded (`error: <text>`).
