---
name: "faber"
description: "Write, check, build, run, review, or translate Faber (.fab) source: locale packs and the en/la reader surfaces, grammar and idioms, corpus exempla, and compiler validation recipes (check, stdin checking, parse-only, build, run, format, convert). Use for any question about whether Faber syntax is legal or how to express something in Faber. For compiler internals, corpus management, or other changes to the Faber repo itself, use the faberlang skill instead."
---

# Faber (language usage)

Use this skill whenever the task involves Faber *source*: writing programs,
checking whether syntax parses or validates, building and running packages,
reviewing `.fab` code, or translating between reader locales. The companion
`faberlang` skill covers changing the repo itself (compiler, CLI, corpus,
runtimes, Norma, grammar); when a session does both, keep the modes separate.

Faber 1.x is experimental and unstable: the language changes between minor
releases, so verify any construct with `faber check` against the repo you have.

This is a usage skill, not a specification. Never answer from memory when a
construct, spelling, or flag can be checked against the live tree. When this
skill and the repo disagree, the live tree wins — inspect before answering.

## The two rules that prevent most bad Faber

**1. One locale per file — locale surfaces are sealed against each other.**

Faber has one grammar with multiple reader-localized code surfaces (`en`,
`la`, `zh-Hans`, …). A locale pack maps stable Latin-keyed identities to that
locale's spellings (`fn` is the en spelling of the identity `functio`, `string`
of `textus`), and **only the selected
pack's keyword, value, method and type spellings are accepted** (a Latin type
name like `textus` in an en file is `E0438`; write
`string`). English and Latin are therefore not interchangeable
spellings of one language — `fn` and `functio` are as mutually foreign as
English and Chinese keywords would be. Mixing them in one file is the single
most common LLM failure: seeing `fn` in one example and `functio` in another
does not mean they combine. Pick one locale per file (default `en`; a Latin
file must declare `locale = "la"`), declare it in frontmatter, and use only that
surface throughout — keywords, types, intrinsics, and translated library
members alike.

**2. Verify with the compiler; do not trial-and-error past a diagnostic.**

Faber looks like other languages often enough to trigger wrong priors, and it
is mechanically different often enough that those priors fail. The escape is
to inspect `grammar/sources/source.fg`, mirror a `corpus/reference/` exemplar, and
confirm with `faber check`. Diagnostics teach
the actual error; guessing the next spelling teaches nothing.

Generated HIR source uses `p_` for every parameter and `l_` for every local, regardless of whether the original spelling is a target keyword, builtin or emitter helper name. These are binding-kind markers, not Faber syntax; fields and caller-visible function/type names keep their separate target naming rules. Swift keeps the original caller label separately from the prefixed parameter binding (`width p_width: Int64`, called as `width:`). Python has no separate label, so hand-written keyword-argument callers use the emitted `p_` parameter name; generated code calls positionally. Diagnostics and runtime messages keep the original source spelling.

## Type hole `_` and name hole `?`

These holes occupy different slots and never substitute for each other.

- `_` is the type/shape inference hole: `let _ value ← expr`, `_ { field ← expr }`,
  and `tf32[_]`. It also remains the inline-regex type hole in
  `_ /pattern/`, and `_` remains the catch-all match pattern in `case _`.
- `?` is the name hole: it occupies a positional name slot and binds nothing.
  Examples are `let signed ? ← expr`, `let signed ? ↢ future`, a parameter `fn f(signed ?) { … }`,
  an array pattern `let [first, ?] ← pair`, a variant payload binder `case Rect let ?, h { … }`, and a
  loop binder `for from xs let ? { … }`.
  It cannot be read, may repeat in one scope, and raises no unused-name warning.
- In particular, `let _ x ← expr` infers `x`'s type; it does not discard the
  name. Conversely, `let signed ? ← expr` discards the value but does not infer
  its type. `_` is refused in a name slot — a loop binder, a lone typed binding (`let signed _ ← e`)
  or an array-pattern element reports `E0259` / `E0323`;
  `?` fills those name slots. Bounded capacity and shape slots use `[_]` as their inference hole (`string[_]`, `ascii[_]`, `list<T, [_]>`, `queue<T, [_]>`, `stack<T, [_]>`, `vector<T, [_]>`, `tensor<T, [_]>`). A policy
  generic slot uses `via _` as its inference hole (`f<via _>(x)`); bare `_` there is `E0705`. `mut ?`, `const ?` and `ref ?` are refused by name
  (`E0302`): `?` binds nothing, so there is nothing to write. A
  `T?` type suffix is refused (`E0428`; write `T ∪ none`); `signed ?` with a
  space in a name slot is the name hole, not that suffix. Every written `for` binder opens with `let` or `mut`; the
  entire binder series may be omitted to discard all loop values, as in
  `for from xs { … }`. A written binder series covers the complete head.

The question mark has other punctuation uses outside a name slot, including
optional access (`x?field`); those are not name holes.


## Collection search, selection, and checked mutation

- List search: `xs.bisect(value)` (la `biseca`) returns the lower-bound insertion index, and `xs.bisect<via upper>(value)` (la `biseca<via superior>`) the upper bound; `xs.position(pred)` (la `positio`) returns the first matching index as `signed ∪ none`. The element type must be orderable and non-optional for `bisect` (`E1064`).
- List selection: `xs.argsort()` (la `argsort`) returns the stable source-index permutation, ascending by default; `xs.argsort<via desc>()` reverses the order while equal elements keep source order. `xs.topk(k)` (la `topk`) returns the `[values, indices]` tuple, descending by default, and `xs.topk<via asc>(k)` selects the smallest. `k` is a run-time count; a negative count is refused, and a count above the length takes the whole list.
- Tensor `x.argsort([axis k])` and `x.argsort<via asc | desc>([axis k])` return a same-shape `tensor<u32, …>` of axis-local indices, ascending by default. Rank-1 may omit the axis; higher ranks require a compile-time axis. The selected extent may be symbolic or zero. Ordering is stable with NaNs last in either direction.
- Tensor selection: `x.topk<size K>([axis k])` and `x.topk<size K, via asc | desc>([axis k])` (la `topk<magnitudo K[, via ascendens | descendens]>([axis k])`) select per slice along one axis on an ordered real numeric tensor, returning the `[values, indices]` tuple (`values` keeps the receiver element type, `indices` is `tensor<u32, …>` of zero-based axis-local coordinates, both keeping the receiver's rank with the selected extent replaced by `K`). Generic order is `<size K>` first and optional word-only `via asc | desc` second (default `desc`; glyph policies and list-style runtime counts are refused). Omitting the axis means axis 0 on rank-1 tensors only; higher-rank tensors require one `axis`-marked compile-time integer in `0 <= axis < rank`. `0 <= K <= selected_extent` is checked at compile time (never clamped): `K = 0` yields a shaped empty pair without reading elements (admitting symbolic selected extents), while positive `K` requires a static selected extent whose largest coordinate fits `u32` (symbolic unselected extents are preserved). NaNs follow all numeric values in both directions, and ties (including `-0.0`/`+0.0` and NaN ties) favor the lower axis-local index, matching `.argmax()`.
- Checked mutation: `xs.insert(i, value)` (la `insere`) admits `0 ≤ i ≤ length`, while `xs.swap(i, j)` (la `commuta`) requires both indices below length. Both need a mutable receiver; invalid method indices fail without mutation after evaluating both arguments, while receiver access fails before arguments. Rust and host MIR support unbounded local list places with field/list/map-index projections and asserted locals; bounded carriers, other receiver shapes and some MIR inserted-value conversions remain not yet supported.

## Character classification

A `string[1]` or `ascii[1]` receiver has zero-argument Boolean methods `digit()`, `letter()`,
`space()`, `upper()`, `lower()`, `control()`, and `ascii()` (all single words,
without underscores). `digit()` is Unicode general category Decimal_Number
(`Nd`), not general numeric status: Arabic-Indic and fullwidth digits match,
superscript digits and Roman numerals do not. The other definitions are Unicode
`Alphabetic`, `White_Space`, `Uppercase`, `Lowercase`, general category `Cc`,
and the exact ASCII range U+0000–U+007F, respectively. Latin uses the same
canonical spellings when no translated row is present.

## Float classification

A float scalar (`f16`, `bf16`, `f32`, `f64`, `float`, and policy/ranged floats)
has zero-argument Boolean methods `finite()`, `infinite()`, and `nan()`,
mirroring `string[1]` / `ascii[1]` classification. Each evaluates its receiver once and works on
host and inside `kernel` device paths (`x ⊨ T` / `x ⊭ T` test type
satisfaction only; `is` / `is finite` are retired, `E1886`).

## Set and range inclusion methods and glyphs

Both `set<T>` (la `copia<T>`) and unit-step `range<T>` (la `intervallum<T>`)
support four single-argument Boolean inclusion relations taking a matching peer
(`(set<T>, set<T>) → bool` or `(range<T>, range<T>) → bool`), spelled either as
underscore-free methods or as comparison-tier glyphs (no ASCII alias):

- `a ⊂ b` ↔ `a.subset(b)` (strict subset / strict sub-interval)
- `a ⊆ b` ↔ `a.subseteq(b)` (subset or equal / sub-interval or equal)
- `a ⊃ b` ↔ `a.supset(b)` (strict superset / strict super-interval)
- `a ⊇ b` ↔ `a.supseteq(b)` (superset or equal / super-interval or equal)

On `set<T>`, strict inclusion requires `a.length() ≺ b.length()` (or `≻`). On
`range<T>`, inclusion compares the represented point sets — normalizing mixed
inclusive (`…`) and half-open (`‥`) endpoints as well as descending spans
without endpoint overflow (e.g. `1 ‥ 5` and `1 … 4` are equal point sets), with
every empty range `⊆` any range and `⊂` any non-empty range. All four method
names are standard math stems kept untranslated across every locale pack, and
both surfaces lower through the same four intrinsic operations
(`corpus/reference/keyword/copia/copia-algebra.fab`,
`corpus/reference/operator-group/set-inclusion/set-inclusion-glyphs.fab`,
`corpus/reference/type/intervallum/range-inclusion.fab`). Non-set/non-range
operands (including sequences and scalars) report
`E1773`, mismatched element or bound types (or mixing a
set with a range) report `E1774`, and stepped
ranges report `E0907`.

## Matrix determinants

`m.det()` (la `m.determinans()`) returns the non-optional `f32` or `f64` determinant of a square 2×2, 3×3, or 4×4 matrix. It uses the full matrix and does not clamp small values; unsupported shapes and element types are `E1954`.

## Shaped all-element comparisons

Numeric `tensor<T, S>`, `vector<T, [N]>`, and `matrix<T, [R, C]>` expose the
four square lattice comparison glyphs `⊏` (`U+228F`), `⊑` (`U+2291`), `⊐`
(`U+2290`), and `⊒` (`U+2292`) at the comparison precedence tier, backed 1-for-1
by the underscore-free methods `below`, `beloweq`, `above`, and `aboveeq`
(kept untranslated across every locale pack):

- `a ⊏ b` / `a.below(b)` — every element satisfies `a_i < b_i` (all-strict, not Pareto).
- `a ⊑ b` / `a.beloweq(b)` — every element satisfies `a_i <= b_i`.
- `a ⊐ b` / `a.above(b)` — every element satisfies `a_i > b_i` (all-strict).
- `a ⊒ b` / `a.aboveeq(b)` — every element satisfies `a_i >= b_i`.

All four return a single scalar `bool` via a fused boolean reduction without
allocating an intermediate boolean mask buffer (distinct from elementwise mask
comparisons `≺ ≼ ≻ ≽`). Operands must be same-family equal-shape numeric
aggregates with matching element type `T`, or a numeric shaped aggregate paired
with a scalar `T` (glyphs admit both `shape ⊏ scalar` and `scalar ⊏ shape`;
methods admit same-shape or scalar argument). Any `NaN` element makes all four
return `false`; empty shapes evaluate vacuously to `true`. Non-shaped operands
(sets, ranges, lists, strings, scalar pairs), cross-family pairs, non-numeric
elements, shape mismatches, and element-type mismatches are rejected with
structured diagnostics (`E1726`–`E1730`).

## Numbers: `signed` and `unsigned`

Integer types name the **sign domain**, not a machine width. `signed` (la
`signatus`) admits negative and nonnegative exact integer values; `unsigned`
(la `insignatus`) admits only nonnegative values. `int` and `numerus` are
retired: the compiler recognizes them and reports `E1980` with a fix to the
active signed spelling and a choice between `signed` and `unsigned`.

- **Why not `int`/`uint`?** `int` hides both whether negatives are allowed and
  how wide the storage is (a host `int` may be 32-bit, 64-bit, or target-chosen).
  Faber expression-side numbers are exact mathematical values with no width;
  widths are a separate layer: `signed[W]` / `unsigned[W]`, `i8`…`i512`,
  `u8`…`u512`, and unbounded `inf`. Bare `signed` / `unsigned` default to
  `i64` / `u64` on the host.
- **Which to write?** Use `unsigned` for counts, sizes, indices, and extents
  that cannot be negative—the compiler and targets can omit negative-domain
  checks instead of rechecking them everywhere. Use `signed` when the value may
  be negative. `unsigned` is **not** C unsigned: it does not wrap implicitly.
- **Policies are destination stores, not sign domains.** `trapping<W>` (or bare
  `W`), `saturating<W>`, and `wrapping<W>` act once when a value is stored or
  converted; integer arithmetic itself stays exact. Use `wrapping<W>` for
  explicit modular reduction and `saturating<W>` for explicit clamping.
- **Ranges refine policies.** `trapping|saturating|wrapping<W, lo ‥ hi>` or
  `lo … hi` bounds the destination; ranges must respect the sign domain
  (`-1 ‥ 5` on an unsigned width is refused). Float `trapping`/`saturating`
  policies reject `NaN` and distinguish `0.0 ‥ ∞` (excludes `+∞`) from
  `0.0 … ∞` (includes `+∞`); `wrapping` over floats is refused. See
  [references/grammar.md](references/grammar.md#numeric-model) and
  `faber explain signed`, `faber explain E1980`.

## Common wrong guesses (mainstream-language priors)

These are wrong, and each fails at parse or check. Examples are `en` (the
product default); `la` spellings differ (`print` is `nota`, `fn` is `functio`).

| If you reached for… | Faber is… |
| ------------------ | --------- |
| `x = 5`, `x += 1`, `x++` | the only runtime store is `←` (`x ← x + 1`); postfix `x ↑` / `x ↓` are statements. `=` exists only for compile-time-known values (field defaults, `type` aliases, enum members, annotation metadata, module constants); a bare `x = 6` statement is `E1917` |
| `let T t ← e ↦ T` with a typed destination | use `↤`: `let tensor<f32, [4]> t ↤ [1.0, 1.5, 2.0, -3.0]`, `mut signed n ↤ "42" ⊥ 0`, `let list<b8> raw ↤ floats via le`, `count ↤ "42"`. Both compile, but repeating `T` after `↦` is redundant; `via` / `⊥` follow `↤` directly. Keep `↦` only where no typed destination exists (an argument, a sub-expression, `let _`) |
| `out[:] = x`, `memcpy`, whole `←` into a `mut` tensor param | in-place writes use the into statement `target ⇇ value` (tensor storage: writes into the existing writable storage; `Sink<T>`: adds one exactly typed item, `console.out ⇇ "§\n"(x)`; the `(value, target)` pair decides — one statement, no chain; Copy-Into in `references/grammar.md`). Inside a kernel a whole-tensor `←` into a `mut` tensor param is `E1561` (a kernel param is a device buffer; write it with `⇇`); on the host it is an ordinary rebind. Program output is `console.out ⇇ "§\n"(x)` after `import from "norma:console"`; the `print x` statement is Faber 1.x compatibility syntax (`W0064`) |
| `bytes`, `byte` | not types, just unknown names: `list<b8>` (short `lb8`) for a byte string, `b8` for a raw byte |
| `int` | not a type (`E1980`): integer values are `signed` (may be negative) or `unsigned` (counts, sizes, and extents that cannot be negative); `signed[W]` / `unsigned[W]` fix the width. See **Numbers: `signed` and `unsigned`** above |
| `print(x)` / `println(x)` | line output is `console.out ⇇ "§\n"(x)` after `import from "norma:console"`; the statement `print x` (la `nota x`) is Faber 1.x compatibility syntax (`W0064`). `print(x)` is legal only with a `print` function in scope (a failable `print(string)`, e.g. `import from "norma:console" let { print }`), else `E0508`. `println` does not exist |
| `==`, `!=`, `!x`, `~x`, `&&`, `\|\|`, `->`, `<-` | glyphs and words: `≡` / `≢`, `¬` (logical NOT), `∼` (bitwise NOT), `and` / `or` (la `et` / `aut`), return type after `→`, store `←`. `==` / `!=` in comparison position is `E0381` and recovers as `≡` / `≢`; a condition without its `{ … }` block is `E0366`; `!x`, `~x`, `<-`, and `let signed x -> 5` emit `E1851`, `&&` / `\|\|` are `E0080`; `fn f(signed a) -> signed { … }` leaves the function without a body (`E0327`); with `let list<signed> xs ← [1]`, `xs.map(fn (signed x) -> signed ∴ x + 1)` reports `E0119` (write `→`) |
| `async fn f() { … }`, `f(): Promise<T>` | the posture word follows the parameter list: `fn f() async → signed` (la `fiet`; stream postures `generator` / `stream`, la `fiunt` / `flumen`); the call yields `async<T>`, or `async<T ⇥ E>` when failable (`→` there is `E0432`). A discarded failable promise, unused initialized binding or owned parameter is `E1820`. Entry is `main async { … }` (la `incipit fiet`) beside `main { … }`; a posture annotation above the declaration is `E0297` / `E0293` |
| reading `await fut` for its value | `await` (la `exspecta`) is a statement: awaits and discards; `return await fut` returns it; `yield await fut` yields the resolved value in an `stream` body (plain `async` body `E0850`, sync generator `E0833`). Declarations accept `let T x ← await fut` / `mut T x ← await fut`, destructuring included. Await is not a nested expression operator — bind or lift it instead (`E1850`); or bind the value with `let T x ↢ fut` / `mut T x ↢ fut` (la `sit` / `varia`; `const` has no await form); `let T ? ↢ fut` type-checks while binding nothing. `↢` is a declaration initializer only — not an expression or store — and takes a single name or `?` (destructuring is `E0110`). Await is legal only inside `main async` or an async body (`E0833`) over a `promise` (`E0834`) |
| `name: T` declarations and params | type-first: `string name`, `fn greet(string name) → string` |
| `const x ← 5`, `var x ← 5` | runtime bindings: `let` (write-once; may be declared without an initializer and assigned once), `mut` (writable), `ref` (meaning by type kind: a re-pointable read-only name over an aliasing container — including `pages[N]` — or `class` place; a borrowed read-only view over a bounded buffer that freezes the source until last use, `E1535` / `E1537`; refused `E0739` on scalars and register-class `vector` / `matrix`). `const` defines compile-time values with `=` (`const signed N = 5`, `const size N = 64`). `var` is not a binding word (`E0324`). Every declaration writes its type slot (`_` infers): `let x ← 5`, `mut x`, `ref x`, `const x` are `E0288` (`let _ x ← 5`). Use `?`, not `_`, for an unused binding name; written loop binders open `let` / `mut`. la `sit` / `varia` / `de` / `fixum` |
| `const size N = 4` / `= M` | a class supplies an interface's associated size with an integer literal or one of its own `size` parameters; an ordinary constant or instance field does not satisfy it. Missing row `E0894`, another initializer `E1839`; imported requirements without metadata are refused |
| `T?` optional types | `T ∪ none` (la `T ∪ nihil`); the value is `null` (la `nulla`); never mixed in one file (`T ∪ null` is `E0427`). For `void` (la `vacuum`), the unit value is `pass` (la `tacet`) |
| `{ key: value }` anonymous objects | JSON documents `{ "key": constant }` (typed `json`, quoted keys), or runtime construction `Type { field ← expr }`, `Type { field ↤ expr [via …] [⊥ …] }`, `_ { field ← expr }`, or bare `{ field ← expr }` (the destination supplies the type; bare form is an inferred `record<*>`, `_ { … }` is `E1371`). `P { x: 1 }` is a parse error |
| `r ↦ P` needs reconstruction | a record and a class with **exactly** the same labels and field types convert field by field in either direction, on every target, ignoring label order; a mismatch is `E1404`. Fields stay immutable; a record prints namelessly in written order and compares by label + value regardless of order |
| `fn main()`, a top-level entry function | the entry is the block `main { … }` (la `incipit`); `fn main()` checks but run reports no entry |
| mixing `fn` with `functio` | one locale pack per file, sealed (rule 1): keywords, values, methods and type names are sealed |
| Latin type names (`signatus`, `lista< … >`) in a non-Latin file | Latin is a locale pack like any other, no fallback: a Latin type word in a non-Latin file is `E0438`, and `faber check` names the file locale's spelling. A user-declared name that looks like a Latin type word is not rejected |
| expecting `verum` / `falsum` / `nihil` in output | printed words follow the CODE locale (`en` `true` / `false` / `none` / `tuple`, `la` `verum` / `falsum` / `nihil` / `iuncta`; a pack lacking a word falls back to Latin for that token only). Every target agrees except Haskell (`True` / `False` / `Nothing`). Write `.expected` files in the source locale |
| sidecar `.expected` / `.stdin` files | expectations live in the file: `+++ text \| json \| jsonl \| base64` stdin/stdout/stderr sections in any order (`+++ base64 stdout sha256:…`), and `diagnostics = ["E####", …]` in the `+++ toml` header for rejects. `+++ toml` is closed by `+++ faber`; only the line-1 bare pair uses bare markers (File Header and Sections in `references/grammar.md`) |
| try/catch | `do { … } catch err { … }` (la `fac { … } cape err { … }`) |
| `c ? a : b` ternary | the value conditional is `ubi c ergo a secus b` (en `when c then a else b`); `c ✓ a ✗ b` is temporary input compatibility; `?:` is not a conditional form (`E0383`) |
| `for (i = 0; …)`, `for x in xs`, `while c { … }` | `for from xs let x { … }`; `for exclusive 5 let i { … }` (en; la `itera ex xs sit x`, `itera ante 5 sit i`); host unbounded `for ∞ [step k] [let i] [while c] { … }` or `for range start ‥ ±∞ [step k] [let i] { … }` (banned in kernels). Written binders open with `let` or `mut` (`ref` is refused there: `E0304`); omit the entire binder series (`for from xs { … }`) to discard all values, or write `let ?` for a discarded slot (`_` is refused as a loop binder). A comma opens the next loop inward, with binders grouped by commas; `with`/`cum` joins lockstep sources and binders within one clause, including `from`/`ex` and range clauses. A single optional termination guard — either `while <cond>` (la `dum`, continuation guard: breaks when false and seeds `cond` directly into `flow_range` and type narrowing) or `until <cond>` (la `donec`, stop guard: breaks when true and seeds `¬cond` into `flow_range` and type narrowing; mutually exclusive with `while`), checked on every iteration before `if` and body entry, allowed on single-clause and lockstep `with` heads and refused on comma multi-heads, `thread` loops, and reductions — may be followed by a single optional `if <cond>` filter guard (la `si`, skips elements — false acts as `continue`, and in a reduction repeatable `if` contributes the operator identity). `at [...]` coordinates follow clauses outer-first. `let mut`/`varia` makes every head binder mutable. Implied `exclusive`/`inclusive` ranges ascend from 0: negative bounds (literal or run-time) run zero times; exclusive zero is empty and inclusive zero yields the single element 0. This applies to loops and reductions, including nested and lockstep clauses. A written `step`/`per` evaluates the end and stride once at entry and requires a positive stride unconditionally, even when the bound is zero or negative (otherwise it traps `range step must be positive`). Empty reductions yield the identity for `sum`/`product`/`count`/`all`/`any` and `none` for `max`/`min`/`first` (la `reducta via summa ante n` / `usque n`). Two-bound ranges (`for range a ‥ b` / `a … b`, la `itera ab`) are strictly ascending and empty when inverted (`a ≥ b` for `‥`, `a > b` for `…`). Walk an interval downward with `for reverse a ‥ b [step k]` / `for reverse a … b [step k]` (la `itera retro`, also in `reduce`): empty when inverted, otherwise starts at `b - 1` (`‥`) or `b` (`…`) and subtracts `k` while `≥ a` (`for reverse 0 … 10 step 4` yields `10, 6, 2`). No parentheses around conditions: `if c { } elif c { } else { }` |
| `if c ∴ return x` one-liner | `if c ∴ x` means `if c then return x` (la `si c ergo redde x`); `∴` requires an expression |
| acquiring a bounded buffer from a named place unmarked | `E1666`: choose `copy` (deep copy), `own` (move), or `ref` (borrowed read-only view); fresh values, arguments and last-use local returns need no marker. Exception: `let _ c ← b` with `b` a bounded `ref` view retains the view and freezes its roots until `c`'s last use. A bounded parameter cannot be returned unmarked: copy into a local |
| `copy [spread source]` | mark the operand itself: `[copy spread source]`; an outer `copy` / `own` does not mark it |
| returning a bounded `ref` view | a local-backed or non-`ref`-parameter-backed view cannot escape (`E1539`); return a parameter-backed view only from a `→ ref T` function or closure whose source parameter itself carries `ref` (or from a borrowed method receiver); otherwise copy into a local |
| closure captures a bounded buffer | `E1664`; no marker repairs a capture — pass it as a closure parameter |
| `for exclusive 16 let f32 j { … }` | `let j ↦ f32`; a type before the loop binder is `E0367` |
| `class P { signed x }` | every field carries a modifier: `class P { let signed x; mut signed y; const signed Z = 1 }` (`let` set once in the construction literal, `mut` reassignable, `const` the `P.Z` compile-time constant — store `E1498`, missing `=` `E0292`). Bare field `E0295`; `ref` field `E0305`; `var` `E0324`; `static` `E0320`. Construct `P { x ← 1 }` or `P { x ↤ expr }`; missing required field `E0536` |
| `import … "norma:solum"`, `norma:consolum`, `norma:hal/*` | module names are the English source names (`norma:fs`, `norma:text`, `norma:json`, `norma:console`, `norma:process`, `norma:time`, …) in every locale; Latin and `hal` names are `E1739` |
| `const N ← 5` at module level, `static` | module constants: `const signed N = 5` with a compile-time value; `let signed N ← 5` at module level is `E1642`; `const signed N ← 5` at module level (and `const signed n ← 5` inside `main`) is `E0310`; `static` is not a declaration form (`E0319`) |
| bodiless `fn f(string t) → string` | `E0327`, unless the top-level function or genus method carries `@ unstable "reason"`: it may then omit its block, and any use is `E1439` while the genus's other methods keep working. Never a body that panics as a stub |
| `"${x}"` interpolation, `"a" + 1` | no interpolation: format with `"n=§"(3)`; `+` joins strings only; length is a method (`let list<signed> xs ← [1]` then `xs.length` is `E0535`; `let set<signed> xs ← empty` then `xs.length` is `E0543`; use `xs.length()`) |
| `"she said \"hi\""` | guillemet blocks `«she said "hi"»` are the same `string` type, backslash-raw (no escapes), take `§` holes, and may span lines; they nest by balanced depth (`«she said «he said»↵»`), and a literal `↵` is LF in both `"…"` and `«…»`. A `«` followed by a line break dedents against the closing `»` line (`E1915` on an under-indented line). Escaping a quote inside `"…"` is `W0055` |
| param defaults `f(signed x = 3)` | `signed ∪ none x coalesce null` for a nullable default or `signed x coalesce 3`; `=` / `←` there is `E0152` |
| calling a `⇥` function without handling | `⊥ default` (use `⊥ pass` for a failable `void` operation), a local `do/catch`, or an enclosing `⇥ E` function (`E1137`; conversions `E1138`) |
| `a.b` on `T ∪ none` | `a?b` or `a!b` (`E0539`); `if a ≢ null` narrows `a` in the branch; a nullable passed to a non-null slot checks and traps at run |
| `a ?? b` | `a ⁇ b` (la word `vel`, en word `coalesce`), general optional coalescing — not limited to parameter defaults; ASCII `??` is refused (`E1851`) |
| mutating a `let` list/set | `let list<signed> xs ← [1]` then `xs.append(3)` is `E1503`; with `class P { let list<signed> xs }` and `let P p ← P { xs ← [] }`, `p.xs.append(3)` is `E1506`; use a `mut` binding and, for the field, `mut list<signed> xs` |
| `mut b ← a` copies / `let` shares read-only | three type kinds: (1) **scalars and register-class `vector` / `matrix`** copy on every bind and refuse `ref` / `copy` / `own` (`E0739`); exact-length `string[N]` and `ascii[N]` are immutable text values that widen losslessly to `string` / `ascii`; (2) **bounded buffers** (`list<T, [N]>`, upper-bounded lists, `list<b8, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`) never alias — an unmarked bind from a named place is `E1666`, spell `copy` / `own` / `ref`; (3) **aliasing containers** (unbounded `list`, `queue`, `stack`, `map`, `ledger`, `set`, `tensor`, `sparse`, `pages[N]`) and class instances alias on unmarked binds — take `mut _ b ← copy a` (deep duplicate) or `own a` (move); `ref T x ← place` re-points read-only, and `ref` / `mut` may hold `T ∪ none` over a non-scalar, non-`vector` / `matrix`. Read-only is deep: a `let` aliasing container or genus into a `mut` cell is `E1662` (`copy` / `own`). `Genus { f ← v } from a` takes values (omitted collection fields duplicate) |
| `xs[i]` returns null / `xs.get(i)` panics | three reads: `xs[i]` out of range dies; `xs.get(i)` gives `T ∪ none`; `xs.at(i)` reports an unproven bounds failure on the error channel (a statically proven access needs no handler); under a declared `IndexFault` channel the raise is the exact payload-free variant (`IndexFault.NegativeIndex`, `IndexFault.ListIndexOutOfBounds`; `slice` under it raises `IndexFault.ListWindowOutOfBounds`; `MapFault.MissingKey` for a keyed read under `MapFault`), matchable with `discerne`/`ceterum`. Across the text/ASCII families, scalar reads return `string[1]` (on `string` / `string[N]`) or `ascii[1]` (on `ascii` / `ascii[N]`), and `slice` / `x[i ‥ i + 1]` preserve the family (`string` or `ascii`). A range index out of range dies |
| `"hello".slice(2, 99)` trims / `t.length()` is a rank / `v.length()` a norm | `slice(a, b)` is failable (`⇥ E`), discharged by `flow_range` when `0 ≼ a ≼ b ≼ x.length()` is proven (including after `starts_with` / `find` checks); unchecked `x[a ‥ b]` is the fatal window form. On lists `take` / `take_last` / `drop` report a negative or past-length count on the error channel; trim with `xs.take(5 ⊓ xs.length())`. An unhandled failable call outside `main` is `E1137`. `length()` is the element count on every collection (`tf32[2, 3]` is 6); `t.rank()` the extent count, `t.norm()` / `v.norm()` the Euclidean norm; bare `ascii` has the full method set plus `.iterator()` (la `.cursor()`), and `string[N]` / `ascii[N]` accept literals with exact compile-time Unicode scalar count validation and widen losslessly to `string` / `ascii` |
| copying text to inspect UTF-8 bytes | `s.bytes()` (la `s.octeti()`) borrows `string` or `ascii` storage (unbounded or bounded) in O(1) as an immutable `ref list<b8>` without copying or allocating; keep the receiver alive and do not mutate or move it while the view is live |
| joining a text list with `+` in a loop | `list<string>.join(sep)` is linear: counts the lengths, then copies each piece and separator exactly once (`O(total_len)` vs the `O(n · total_len)` of folded concatenation). Empty list `""`; empty separator concatenates directly; non-`string` element / separator is `E0820` / `E0825` |
| `xs.sorted(key)`, `sort(xs)` | the sort is an expression: `sort via asc from xs` / `desc`, keyed by a body (`return r.k`; a `return [r.a, r.b]` selector gives a lexicographic tuple key); stable, builds a new list. Methods: `xs.sort[<via asc \| desc>](key)` in place, keyless copy `xs.sorted[<via asc \| desc>]()`; invalid policy `E1220`; keyed `.sorted(key)` is `E1259`. A bare sort or reduce as a `for` source is `E0403` — bind it first |
| appending inside `for from xs` | a shape- or order-changing method (including `insert` / `swap`), a potentially growing map bracket store (`m[k] ← v`), or a mutation through a tracked direct local alias on the walked collection is `E1192`; list element writes (`xs[i] ← v`) and proven existing-key map updates (`m[k] ← v` for the loop's own key binder) stay allowed, and indirect map growth in a guarded loop traps `map changed size during iteration` |
| assuming a field order for `for from obj at [name]` | one `at` name walks immediate instance fields (excluding `const` fields), unrolled per field at compile time, the name bound as `string` and each value at its own type. No field order is promised |
| `match` on numbers or open types | `match` takes closed sets only (unions, enums, variants): `E0870`; `switch` is for open scrutinees. In a closed union `case record as r` binds the matching member; multiple matching members are `E0868` |
| camelCase everything | snake_case functions, fields, locals; PascalCase types, unions, variants; not compiler-enforced |
| Latin-flavored pseudo-code | only spellings that exist in the selected pack and `grammar/sources/source.fg` |
| `/` truncates toward zero | integer `/` **floors** (`-7 / 2` is `-4`); `7 ÷ 2` is `3.5` |
| `%` takes the dividend's sign | `%` takes the **divisor's** sign (`-7 % 2` is `1`, `7 % -2` is `-1`) |
| integer `/` gives a float | `/` on integers is an integer; true division is `÷`: an explicit `f32` or `f64` destination stores in that width (a wider quotient may round at the store); with a hole, typed integer operands of at most 16 bits infer `f32` if any constant operand also fits in 16 bits; wider operands or constants, and constant-only expressions, infer `f64` |
| `signed → float` is implicit | crossing integer / decimal / float families needs an explicit conversion (`let signed n ← 1` then `let f64 f ← n` is `E0905`; write `let f64 f ↤ n` or `n ↦ f64`; untyped constants exempt). A different mismatch, `let f64 f ← "x"`, reports `E0877` and `E0900` (the generic initializer mismatch). Comparisons across families are exact |
| `x ↦ signed` rounds a float | a float or `d64` goes to an integer only with a rounding choice: `via floor` / `ceil` / `half_even` / `trunc`; bare `x ↦ signed` is `E1367`; `⊥ default` and `⇥` still apply after `via` |
| `0..n`, `0...n`, `0..<n`, `0..=n` | ranges use single Unicode scalars: `‥` (`U+2025`) half-open — stops before the end bound — and `…` (`U+2026`) closed, inclusive; strictly ascending and empty when inverted (`5 ‥ 0` is empty; use `for reverse 1 … 5` for `5, 4, 3, 2, 1` or `for reverse 0 ‥ n` for `n-1, …, 0`). ASCII `..` / `...` lex as member-access `.` tokens and fail with `E0141` / `E0397`; there is no `..<` / `..=`. For zero-start ascending loop and reduction heads use `exclusive n` / `inclusive n` |
| `u8 + u8` wraps or traps at `+` | arithmetic is exact (`u8 + u8` is `u16`, value 400); the slot checks at the store: a trapping slot traps, `wrapping<W>` reduces, `saturating<W>` clamps |
| `u8<0 ‥ 8>` is a range type | a range needs its policy word and both ends: `saturating<u8, 0 ‥ 8>` (`‥` half open, `…` inclusive, `∞` / `-∞` unbounded sides; canonical formatting spaces both sides, tight input still parses). `u8<0 ‥ 8>` is `E0730`, `0 …` is `E0433`. Integer ranges apply at stores (saturating clamps, trapping traps, wrapping reduces modulo `hi - lo` offset by `lo`). **Kernels admit ranged integer cells and enforce the policy in device lowering; ranged *float* cells are refused there (`E0684`).** Float bounds (`0.0 … 1.0`) refine any binary float width (`f16`, `bf16`, `f32`, `f64`, `float[E, M]`) under `trapping` / `saturating` (`wrapping` over any float width is `E0666`); integer literal bounds are accepted and rounded to width. `trapping<W, lo…hi>` traps outside the range and on NaN; `saturating<W, lo…hi>` clamps into the range (for `‥hi`, to the next float below `hi`, preserving `-0.0`) while **trapping on NaN**. `∞` bounds are IEEE values (`0.0…∞` includes `+∞`). `tf32`, decimal widths and `inf` refinements stay `E0729`; a float bound on an integer width is `E0725`. Ranged integer stores run in the MIR interpreter, on `clif-jit` and in Rust; ranged float stores on `clif-jit` and in Rust; other executable targets decline by name (`E0986`). A static end (`const size N = 8`) and a run-time `let size` witness end are both supported; a witness range intersects both ends with the width, and an empty intersection fails every store. Cross-policy integer stores need no explicit `↦` (the destination's policy applies to the exact value; crossing number families still requires it) |
| aggregate `≅` / `≈` produces a mask | equality compares whole values and returns one `bool` — exact `≅` on every aggregate, fuzzy `≈` / `≉` on the shaped ones only (tensor, vector, matrix); list `≈` / `≉` is `E1263`. Use `a.eq(b)` / `a.neq(b)` for an elementwise tensor, vector or matrix mask, then reduce it (see `references/operators.md`) |
| class / union `≡` and `≢` | same-typed classes with comparable fields compare those fields recursively; unions compare variant and payload fields; the diagnostic screens known non-comparable fields |
| `=` in a construction field clamps | `=` is a fact: a compile-time-known integer must fit the destination field or `E1069` (even `saturating` / `wrapping`); `←` does a policy store; a runtime value written with `=` still uses the destination policy |
| `saturating` clamps every step | it clamps **once, at the store**: `x + 200 - 100` with `x = 250` is `255`, not `155` |
| floats round after every operation; kernels give host bits | host and kernels differ (ruling 2026-11-21). **Host:** float expressions compute in `f64` and round once at the store; `f64` is the ceiling, and literal-only expressions fold exactly. **Kernels**, on every device (`--device cpu` too): floats round at their declared width after each operation, with fused multiply-add and reduction reordering allowed at the default tier (`--deterministic` pins both); results are judged against the tolerance policy — never byte for byte against a host value (host `f32` widening is built; kernels unchanged) |
| integer intermediates cap at 64 bits | host integer arithmetic is exact across arbitrary static widths, checking width and store policy only at the destination store (`(u64_max + u64_max) / 2` stores `u64_max` without trapping; `u64 + u64` widens to `u128`, `u64 - u64` to `i128`, `u128 + u128` to `u256`). **Device kernels remain capped at 64-bit integers** and require explicit conversion when operands cannot widen one-sidedly |
| shifts mask the count | on numbers unmasked: `x ⇐ n` is `x·2ⁿ`, `x ⇒ n` is `floor(x / 2ⁿ)`; `∼ x` is `-x - 1`. Raw `bits[W]` (`1..=65535`, shorthands `b8` / `b16` / `b32` / `b64` / `b128` / `b256` / `b512`; bare `bits` is not a type) are not numbers and act at their own width every operation: `(b ⇐ 4)` on `b8` drops high bits, `∼` flips exactly `W` bits, a shift by `W` or more gives zeros, a negative count errors. Exact-width bitcasts pair `bits[W]` with `signed[W]`, `unsigned[W]`, `float[S, E, M]`; `tensor<bits[W], …>` uses packed `u32` word storage for non-byte `W ≤ 64` |
| `u64 + i8` or `u64 - u64` truncates | host arithmetic widens by power-of-two containers to hold the exact static interval: `u64 + i8` and `u64 - u64` infer `i128`, `u64 + u64` infers `u128`, `u128 + u128` infers `u256` |
| `↦ saturating<u8>` can fail | integer `↦` into `wrapping<W>` reduces and into `saturating<W>` clamps — neither fails or takes `⊥`. A bare float `saturating<f32>` cell clamps overflow and infinity to the finite endpoints and traps NaN (or takes `⊥`); `trapping<f32>` checks non-finite values at store or conversion. The TS/Go/C emitters keep bare unranged saturating floats (no store check) |
| `signed[W]` / `unsigned[W]` | admitted widths `2..=65535` signed, `1..=65535` unsigned, shorthands `i8`…`i512` / `u8`…`u512`; symbolic assignments widen when the target width provably contains the source (strictly greater for unsigned to signed). Bare forms default `i64` / `u64` on the host; bare, wide (> 64) and symbolic forms are refused in kernels; bare forms cannot witness signed / unsigned generics |
| `float[E, M]` / `float[S, E, M]` parameterized floats | `float[E, M]` is signed shorthand for `float[1, E, M]`; `S ∈ {0, 1}`, `E ∈ 1..=11` (`E ≥ 2` when `M ≥ 1`), `M ∈ 0..=52`, `S + E + M ≤ 64`. Markers are aliases (`f16 = float[5, 10]`, `bf16 = float[8, 7]`, `f32 = float[8, 23]`, `f64 = float[11, 52]`); `M = 0` uses OCP exponent-only encoding. `trapping` / `saturating` compose with any width, with or without a range |
| `decimal[W, S]` / bare `decimal` | `decimal[S]` ≡ `decimal[64, S]`; `d64` ≡ `decimal[64, 8]`; bounds `W ∈ 2..=64`, `S ≥ 0`, `10^S ≤ 2^(W - 1) - 1`. Bare `decimal` defaults `d64` on the host and is refused in kernels and `<decimal D>` instantiations; generic `<decimal D>` admits concrete widths and `d64`; exact bitcast `decimal[W, S] ↔ bW` is admitted. On `d64` and bare `decimal`, `.sqrt()` / `√ x` round half-even at the operand's own scale and fault on negatives; other decimal widths and integers are `E0547`. Host execution: CLIF, CLIF-JIT, MIR interpreter; **kernel `d64` sqrt lowers on CPU, Metal, PTX/CUDA, and LLVM NVPTX/AMDGCN** |
| `complex<T>` / `cf32` / `cf64` | pairs bare signed IEEE float components (`f16`, `bf16`, `f32`, `f64`, or signed `float[E, M]` with `M ≥ 1`; unsigned, `M = 0`, policy wrappers refused). Construct `cf32 { re ← a, im ← b }` or `a + b ⅈ`; read `.re` / `.im`; same-width real–complex and complex–complex `+ - * / ÷`, unary `-`, `≡ ≢ ≅ ≇ ≈ ≉` (no ordering), `.conj()` `.abs()` `.norm()` `.exp()` `.ln()` `.sqrt()` `.sin()` `.cos()`, scalar `↦`, and `list<b8> ↔ complex<T>` `via le \| be`. Supported on CLIF and the MIR interpreter; refused by name on other targets |
| `inf` is a keyword or the infinity | `inf` is the opt-in **unbounded integer type** (a width marker, no keyword); `∞` is the float infinity and prints as `inf`; `let inf x ← ∞` is a compile error |
| `x.sqrt()`, hand-rolled `tan_of(x) = x.sin() / x.cos()` | write the math glyph where one exists: `√ x` (floats, float tensors, `d64` — half-even at the operand's scale, faults on negatives), `∛ x`, `∜ x`, `⌊x⌋` / `⌈x⌉` / `⌊x⌉` (unconstrained defaults `i64`), `x.tan()` and the inverse/hyperbolic family, `y.atan2(x)`, `y.hypot(x)` — never a hand-written series. The twelve trig functions also read as prefix words with `exp`, `ln`, `abs`, `sigmoid`, `rsqrt` (untranslated across packs); they bind like `√` (`cos x * y` is `(cos x) * y`; a shadowing binding refuses the prefix form `E0504`, while operand uses mean the binding — reach the builtin via `x.sin()`). `π` is an exact atom rounding once into the storing width — never `math.PI()`, a literal, or `2πr`; `ℯ` / `ⅇ` / `𝑒` normalize to identifier `e`, use `exp x`. Lowers in host code and in kernels, lane-looped or not ([Math prefix words](references/grammar.md#math-prefix-words)) |
| `import from "norma:math"` | retired (`E1873`): use float methods such as `x.sin()` and `x.power(y)`, `π`, `1.0.exp()`, `2.0 * π`, built-in operators, and `x.maximum(lo).minimum(hi)` for clamping |
| `tensor.hypot(tensor)` — binary math on tensors | `hypot` and `atan2` lift elementwise over **two equal-shape float tensors** (no broadcasting; a scalar or unequal shape is a type error; the result has the receiver's shape and element type). `x.ldexp(k)` is single-rounded `x * 2^k` (never rewritten to `x * exp2(k)`) over float scalars, `tensor`, `vector`, `matrix` with any integer `k` or equal-shape fixed-integer container; `rsqrt x` / `x.rsqrt()` likewise. `a.fma(b, c)` is fused multiply-add with one IEEE 754 rounding, **lowers to KIR `Expr::Fma` on device kernels** and fails closed on targets without guaranteed fusion (WGSL, Python, TypeScript, Wasm, Sexp) — never expanded to `a * b + c`. `a.lerp(b, t)` is `a + (b - a) * t` with a scalar or equal-shape weight |
| `u64 - u64` wraps or traps at `i64` | `let _ d ← a - b` widens to `i128`, so the exact signed difference fits without trapping |
| a big literal is a big integer | a literal past `u64` is legal only in a wide slot (`i128`…`signed[65535]`, `u128`…`unsigned[65535]`, `bits[65..=65535]`) that contains it, or beside `inf`; an untyped `let _ x ← 18446744073709551616` is `E0972` (`inf` is never the default) |

When a diagnostic surprises you, the cause is usually one of these rows —
check the table before re-guessing.

## Kernel and device constructs (1.17)

- Declaration: `kernel name<T>(params) [relaxed|unsafe] [→ ret] [⇥ err] { … }` (brackets denote optional clauses; la head `nucleum`, tier words `laxus` / `intutus`). Use `kernel`, not `fn`, for a new kernel; the optional mode follows the parameter list and any function modifiers, before the return/error clauses. Other annotations, such as `@ public` and `@ radix`, stack before the head. `kernel` is contextual before a declaration-name/header shape; ordinary identifier uses and `kernel(...)` calls stay legal. No `fn name(...) kernel` form. This is still a function with the existing kernel contracts, not a new launch or parameter syntax.
- Retired mode: `fragment` on a kernel declaration or legacy kernel annotation is refused with `E0350` (`PARSE018:nucleum_fragment_mode_retired`).
- Accepted legacy: `@ kernel` followed by `fn`, including `@ kernel relaxed` and `@ kernel unsafe`, stays accepted in Edition Balbus (la `@ nucleum` followed by `functio`; retired in Edition Hyginus with `E1801`). Ordinary formatting preserves it; only explicit migration (`faber migrate --id normalize-kernel-heads`) rewrites it to the keyword head. Use `kernel` for dispatchable entries or `fn` for shared helpers. Combining the annotation and keyword heads on one declaration is a named error, never a silent merge.
- For an ordinary helper used in a kernel or thread lane across modules, use `@ public` and postfix `pure static` (Latin `purus generis`).
- Tiers: `kernel name(...) { … }` is the default (checked indexing, IEEE-correct floats; FMA contraction, reordered reductions and bounded library approximations allowed). `kernel name(...) relaxed { … }` adds approximate division and square root, fast transcendentals, flushed denormals and float reassociation. `kernel name(...) unsafe { … }` includes `relaxed` and may drop unproven index checks (out-of-range is undefined). Graphics stages are not built-in annotations: a library declares annotation contracts (`@ annotation { target = fn } class Vertex { }`, `Fragment`, and `@ annotation { target = field } class Position { }`, la `@ annotatio`) and binds them in its target manifest `[annotations]` table, while a standalone `@ vertex` or `@ fragment` without a contract is refused (`E1451`). Keyword-backed annotation family names, including the JSON family (using the pack’s JSON spelling), are locale-sealed (`@ annotation` / `@ kernel` in `en`, `@ annotatio` / `@ nucleum` in `la`; foreign names report `E0355`). Compiler directive words such as `@ faber deprecated` / `@ faber obsoletum` and `allow` / `permitte` are locale-sealed (`E0411` for foreign words). Kernel annotation tier words are locale-sealed (`relaxed` / `unsafe` in `en`, `laxus` / `intutus` in `la`; foreign words report `E0411`). CLI option and operand `global`, `rest`, default, short, long, and description fields, CLI and command names, JSON field names, availability reasons, translation strings, compiler lane strings, CLI metadata sugar, and the `@ contract` target field seal their leading boolean/null value words to the active locale (`true` / `false` in `en`, `verum` / `falsum` in `la`; foreign words report `E0411`). Attachment targets are bare words, not strings (`E0339`), and are locale-sealed: only the active locale's spelling is accepted (`fn`/`field` under `en`, `functio` under `la`; a foreign spelling is `E1834`); `@ contract { target = "evm" }` remains a distinct string-valued compilation target. Source-written checks stay; integer and decimal results stay exact. Metal and CUDA select math from the tier. CUDA's default-tier transcendental expansions meet documented error bounds but are not a correctly-rounded guarantee, so `--safe` does not promise exact transcendental results. CUDA GPU lowering honors `unsafe` by omitting unproven index guards; source-written checks remain (`crates/radix-kir-ptx/src/math.rs`, `crates/radix-kir-lower/src/lane/body.rs`; syntax exemplar: `corpus/reference/annotation/nucleum/tier.fab`).
- `i64`, `u64`, `wrapping<u64>`, `saturating<u64>` and `d64` are legal kernel values, support is per target (Metal carries them; unsupported operations refuse by name). `f64` is also legal, including inferred results of 32- and 64-bit integer `÷`: the CPU device and CUDA carry native binary64; Metal and WGSL refuse it, and AMD refuses it pending a verified native path. No target silently narrows it or emulates a missing float format. Explicit `f32` destinations retain their rounding rules. Use `--device cpu` (the default when `--device` is omitted) to run on CPU, or pass `--device metal|cuda|amd` explicitly for GPU execution. `corpus/reference/kernel/f64-cpu/f64-cpu.fab` is the CPU exemplar. A host-free kernel may declare `⇥ string` and `throw`; another error type is `E0693`.
- Synthesized backward companions take `(primals..., residual, cotangent)`. Pass `null` (la `nulla`) for an empty `none` (la `nihil`) residual; saved companions instead take their nominal saves bundle.
- Record-shaped gradients: a `@ radix backward` primal parameter that is a record contributes one record-shaped gradient slot instead of a tensor slot. The default selection is every floating tensor leaf: selected leaves keep a tensor cotangent, unselected floating leaves become `nihil`, and every other leaf forwards its original type. There is no selection syntax yet, so a record slot is the default plan. A sparse (`sparse<T, […]>`) leaf under the record is refused (`E0470`); device training refuses a record slot by name (`E1750`) because the record gradient slot is not yet linked to the per-field device ABI (kernel `class` parameters already flatten: each tensor field binds its own buffer, scalar and vector fields pack into uniform bytes, and fields the kernel body never touches are not bound), so tensor-carrying records run on the host and CPU routes.
- `return thread` ends the current lane (no value, even from a loop nested in the lane); plain `return` cannot leave a lane. Until lowering implements lane returns, every use is a dedicated diagnostic (`E1037` for a correctly placed return; outside a lane is `E1038`, with a value is `E1039`, and inside a nested closure or reduction body is `E1036`). `corpus/reference/reject/itera-filum-return-thread-lowering-pending/return-thread-lowering-pending.fab` covers a correctly placed return. Host code uses `for … thread lane` / `thread group` for independent work; the current fast forms, host index-check caveats, kernel guidance and device limits are collected in [`references/performance.md`](references/performance.md).

```fab reject=E1038
fn run() → void {
    return thread
}

main {
    run()
}
```

Skill examples are fenced `fab` blocks whose info string carries the contract:
plain `fab` must pass `faber check`, `fab reject=CODE` must fail with `CODE` in
the output, and `fab fragment` is a skipped excerpt.
`scripta/check-skill-examples --faber <path> FILE…` checks each block.

- `thread group` (la `filum group`) admits a top-level, single-source full-rank group loop on clif-jit. A group inside a thread loop is refused as `E0883`; group-mode reductions and scans are refused as `E0628`. Lane loops, threaded reductions and scans inside a group remain unsupported.
- `scan via` is the ordered prefix scan: `scan via sum total exclusive from xs at [i] order desc thread lane let value { return value }`. The positional operators `first`, `argmax`, and `argmin` are rejected by semantic analysis. Its head binder may carry the ordinary conversion tail (`let value ↦ f32`), applied per element before the body; mirror `scan_expr` in `grammar/sources/source.fg`. Device scan lowering admits a plain i32-to-f32 head conversion and f32 or i32 identity conversions; other computing, hinted, or failable terms are refused by name. Device execution of head conversions remains to be verified.
- `do batch { … } catch e { … }` (la `fac gregatim`; legacy `do all` stays accepted in the same modifier slot) defers kernel fault delivery to the block exit; `do device { … } catch e { … }` also checks the body as a device-resident region (host effects, allocations and control flow reading device values are refused by name) and runs exactly as `do batch` in 1.17 (`corpus/reference/keyword/machina/region.fab`).
- `do eligible { … }` (la `fac idonea`) is the contextual eligibility modifier (lowered through MIR and handled in the interpreter and CLIF runtimes). The contract grants permission during execution of the body and synchronous callees, restores surrounding permission on exit, and captures no permission when creating a closure. It keeps regular `do` fault timing. Each `do` accepts at most one runtime modifier (`batch`, `all`, `device`, or `eligible`) and each of `pure`, `readonly`, `static` (la `purus`, `immutata`, `generis`) once, in any order; repeats or a second runtime word are `E0363`. Disciplines accumulate in nested blocks. `corpus/reference/keyword/idonea/eligible.fab` teaches the language/control surface and does not prove GPU placement.
- Performance: before writing a hot loop, read `references/performance.md`. Prefer source forms that expose bounds, output size, and independent lanes; the current host index-check behavior and device/kernel tradeoffs are stated there. The `W0053`/`W0061`/`W0062` performance-lint family is scoped to device-intent blocks (kernels, `do device` and `do batch`) and stays silent in ordinary host code.

### Stencil neighbor views

In a lane kernel, express stencil neighbors as shifted edge-policy views, bind
those views before the lane loop, and read each view at the lane's own
coordinate inside the loop. For periodic fields use `shift(offset).edge<via wrap>()`;
for clamped boundaries use `edge<via clamp>()`. This makes the constant stencil
offsets and boundary rule explicit without building full neighbor planes. Do not call `.materialize()` on shifted tensors just to read neighbors. Call it
only when the algorithm needs an independent copy (for example, a snapshot
that must be kept separate from its source); an explicit copy is real work,
not syntax for a view.

The chemical-diffusion kernel is the compact periodic example (from the `chemical-diffusion` simulation in `faberlang/proof`): reaction remains its own stage, while the four neighbors of each species are views read at `[row, col]` in the lane that writes the outputs.

```fab
@ public
kernel diffuse<size R, size C>(tensor<f32, [R, C]> center_u, tensor<f32, [R, C]> center_v, mut tensor<f32, [R, C]> next_u, mut tensor<f32, [R, C]> next_v, i32 case_id, f32 dt) → void {
    let tensor<f32, [R, C]> up_u ← center_u.shift([1, 0]).edge<via wrap>()
    let tensor<f32, [R, C]> down_u ← center_u.shift([-1, 0]).edge<via wrap>()
    let tensor<f32, [R, C]> left_u ← center_u.shift([0, 1]).edge<via wrap>()
    let tensor<f32, [R, C]> right_u ← center_u.shift([0, -1]).edge<via wrap>()
    let tensor<f32, [R, C]> up_v ← center_v.shift([1, 0]).edge<via wrap>()
    let tensor<f32, [R, C]> down_v ← center_v.shift([-1, 0]).edge<via wrap>()
    let tensor<f32, [R, C]> left_v ← center_v.shift([0, 1]).edge<via wrap>()
    let tensor<f32, [R, C]> right_v ← center_v.shift([0, -1]).edge<via wrap>()
    for from center_u at [row, col] thread lane let u {
        let f32 v ← center_v[[row, col]]
        if case_id ≡ 3 {
            next_u[[row, col]] ← u
            next_v[[row, col]] ← v
        }
        else {
            let f32 lap_u ← up_u[[row, col]] + down_u[[row, col]] + left_u[[row, col]] + right_u[[row, col]] - 4.0 * u
            let f32 lap_v ← up_v[[row, col]] + down_v[[row, col]] + left_v[[row, col]] + right_v[[row, col]] - 4.0 * v
            next_u[[row, col]] ← u + dt * 0.16 * lap_u
            next_v[[row, col]] ← v + dt * 0.08 * lap_v
        }
    }
}
```

For a non-periodic stencil, clamped views can supply safe initial neighbor
values while explicit boundary guards on the lane coordinate replace them with
computed ghosts. In a2-flood's `line_x`, the views are bound before the lane
work and read at `[i, j]`; the `j` guards select the open-edge characteristic
ghost rather than materializing a halo:

```fab fragment
let tensor<vector<f32, [4]>, [H, W]> s_w2 ← src.shift([0, -2]).edge<via clamp>()
let tensor<vector<f32, [4]>, [H, W]> s_w1 ← src.shift([0, -1]).edge<via clamp>()
mut vector<f32, [4]> m2 ← s_w2[[i, j]]
mut vector<f32, [4]> m1 ← s_w1[[i, j]]
if j ≺ 2 {
    let vector<f32, [4]> inner ← when j ≡ 0 then s_e1[[i, j]] else c
    let f32 el_i ← when j ≡ 0 then z_e1[[i, j]] else elev[[i, j]]
    let u8 kd_i ← when j ≡ 0 then k_e1[[i, j]] else kinds[[i, j]]
    m2 ← open_ghost(p, geo, clock, m2, inner, z_w2[[i, j]], k_w2[[i, j]], el_i, kd_i, 0, i, vec2(-1.0, 0.0), (2 - j) ↦ f32)
}
if j ≡ 0 {
    m1 ← open_ghost(p, geo, clock, m1, s_e1[[i, j]], z_w1[[i, j]], k_w1[[i, j]], z_e1[[i, j]], k_e1[[i, j]], 0, i, vec2(-1.0, 0.0), 1.0)
}
```

See [`corpus/device/a2-flood-stencil/src/kernels.fab`](../../corpus/device/a2-flood-stencil/src/kernels.fab) for the related `open_ghost` kernel. The edge guard above is part of the numerical boundary condition; `clamp` alone is not a substitute for that ghost calculation.

- Loop name binders may carry an ordinary conversion tail (`let j ↦ f32`, la `sit j ↦ f32`), including `via` and `⊥`: iteration still steps in integers, and each binder receives its converted value. Each lockstep name has its own tail; array and object patterns take none.
- Reduction binder tails such as `reduce via sum exclusive 16 let j ↦ f32` (la `reducta via summa ante 16 sit j ↦ f32`) lower to a checked conversion prelude before the filter and term. Each binder of a lockstep head takes its own tail (`reduce via sum from a with b let j with k ↦ f32`), converted once per element in binder order, ahead of the filter, so a filter reads the converted binder. Rust emits supported tensor and range cases; converted `first` and unsupported prelude shapes still refuse, so convert at the use site when targeting those paths. A range-led lockstep head keeps the native range walk that binds the raw member; clif and C both carry the conversion prelude, while the desugared shaped path carries it on the other compiling routes. The ruled form steps in integers. A type before the binder, `let f32 j`, is `E0368`.
- Reduction bodies are pure fold terms in every posture. In `via` and `scan` term bodies, host I/O such as `print`, dynamic callees, and writes outside the body's own locals are refused with `E0992`, and host-function or host-method calls not settled pure and static are refused with `E0991` (reason `host_callable`, or `entry_callee` for a kernel the thread pass cannot inline). Pure static helpers are admitted. Carried-state bodies instead refuse direct and transitive host effects, unproved or foreign calls, and writes outside the body's own locals with `E0992`, while a pure static host-function or host-method call is admitted. Effectful range bounds and strides are admitted and evaluated once in source order before the fold.
- Text search: `s.find(needle, offset)` (la `s.reperi(needle, offset)`) returns `signed ∪ none` with Unicode scalar indices; omit `offset` to start at zero. An empty needle matches at the offset, including the end boundary; negative or past-end offsets and missing matches yield `none`.
- Reduction and search: `reduce via first from xs let x { return x ≻ 2.0 }` picks the first matching tensor or matrix element in row-major order, or written-range member in iteration order (always optional; the predicate runs for every element). C and clif lower range-led lockstep reductions (clif with a written-range primary and written-range or rank-one non-optional-element tensor extras); COBOL supports a scalar/operator subset. Haskell lowers a restricted subset of lockstep reductions whose sources are all ranges; other MIR targets refuse lockstep reduction heads but lower direct-interval lockstep for-heads. Unsupported shapes retain named refusals. A list has `xs.find(pred)` (stops at the first match; `none` or the element, never nested) and `xs.extend(ys)` (appends in place; the receiver must be an unbounded `mut list<T>`). Grouped `reduce via argmax/argmin ... per ...` returns one optional winning coordinate per bucket; ties keep the lowest source index, empty buckets are `none`, and `⁇ each v` (word `coalesce each v`) fills only those empty cells in that same pass. The `argmax(axis n)` / `argmin(axis n)` tensor forms are sugar for this grouped statement, not wider method reductions.
- Carried-state reduction: `reduce <head> carry <init> as <carry> [let <bindings>] { … }` (la `reducta … fer <init> ut <carry> [sit …] { … }`) folds any `for`-head shape (single, lockstep `with`, comma-nested, ranges, `at […]`, `?` holes, `if` filters) over an immutable carry binding without `via`, `per`, `thread`, or an unparenthesized trailing coalesce (`⁇` / `coalesce`). Every path ends in `return <next>` (advances; `return carry` keeps the state; `return null` advances a nullable state) or `stop` (la `siste`, ends the reduction immediately with the last accepted state; inside an inner ordinary `for` it ends the reduction; inside a nested carried reduction it ends only the inner one). Empty sources yield `<init>`; faults propagate to the enclosing handler with no final state; direct and transitive host effects, unproved or foreign calls, and writes outside the body's own locals are refused (`E0992`), while a pure static host-function or host-method call is admitted. A generated backward companion is checked against its primal's effects, including through local helpers. A carried record field typed as an unbounded list or a list range without an upper bound is refused with `E1835`; give trace lists a finite maximum. `carry`, `with`, `as`, and `stop` stay contextual (`server.stop()` stays legal). Lowers on MIR/`clif`; HIR source emitters refuse by name (`E0019`). Exempla: `corpus/reference/concept/reducta-carry-*-{en,la}/`.

```fab
import from "norma:console"

fn pick(tf32[3] xs) → f32 ∪ none {
    return reduce via first from xs let x { return x ≻ 2.0 }
}

main {
    let list<signed, [0 … 3]> pair ← [1, 2]
    console.print("§"(pair))
    let list<signed ∪ none> xs ← [null, 7]
    let signed ∪ none seven ← xs.find(fn (signed ∪ none x) → bool ∴ x ≢ null)
    console.print("§"(seven))
    mut list<signed> joined ← [1, 2]
    let list<signed> tail ← [3, 4, 5]
    joined.extend(tail)
    console.print("§"(joined))
}
```

## Verifying source (quick reference)

The stable core:

```bash
faber check [path]                   # full check (defaults to `.`); prints ok or diagnostics; exit 65 on error
cat file.fab | faber check -         # stdin, import-free sources only; reads en unless frontmatter or --locale says otherwise
faber run [path]                     # Cranelift JIT by default (defaults to `.`; `faber run -` is not supported). The MIR interpreter exists only in a build with cargo feature `interpreter`; without it `--device interpreter` is refused by name. Official release binaries omit that feature; use `fsh -c` / `fsh -e` for snippets
faber shell [opts] <script> [args]   # Cranelift JIT script runner (also `fsh` symlink); `-c <stmts|->`, `-e <prog|->`, `-`, or bare on a TTY for the paste sandbox
faber --device interpreter -c '+++ toml
locale = "en"

+++ faber
import from "norma:console"
main { console.print("1") }'         # one-liner through the MIR interpreter (reads en unless the frontmatter says otherwise)
faber test [path]                    # test cases on the Cranelift JIT (defaults to `.`; `--json` for JSON report; `--device cpu [--partitions N]` runs kernels on a CPU device session)
faber debug parse <file>             # JSON summary of top-level syntax
faber debug parse --full <file>      # recursive parse-only JSON in ast, with symbol text. Use - for stdin. The debug schema may change.
faber init [dir]                     # scaffold (defaults to `.`): faber.toml ([package], [paths], [build] kind = "bin") + src/main.fab
faber doctor                         # resolved library home and per-library availability (`norma:*` is embedded in the binary)
faber library check <name>           # check a named library's interface graph from the library home
faber library verify [path]          # verify a library's target binding manifest (defaults to `.`)
faber explain --list                 # glyph / keyword / grammar-term reference
faber explain fn                     # a term in the reader's locale (`faber explain --locale la functio`)
faber explain --grammar <id>         # live EBNF production from the embedded grammar (`--locale`, `--json`)
faber explain --path <path>          # extract `+++ latex explain` sections from a `.fab` file or directory (`--json`, repeatable)
faber explain --export               # export the full reference + grammar JSON catalog with flat URL slugs (`--locale`)
faber corpus list [--category X]     # list embedded corpus examples (`--json`, `--term`, `--kind`, `--grammar`, `--reject`)
faber corpus search <query>          # search embedded examples & diagnostics (`--diagnostic E0297`, `--locale la`)
faber corpus show <id> [--locale X]  # render an embedded example in a reader locale (`--json`)
faber corpus emit <id> -t <target>   # emit live in-tree target code (`faber`, `python`, `clif`, `hir`, `mir`, `kir`, ...)
faber corpus run [id_or_path] -t <t> # verify embedded corpus (default) or on-disk suite/file (`faber corpus <path> -t <t>` shorthand)
faber format [path] --width 100      # opt-in wrapping (`[format] width = N`); unwrapped without either
faber format [path] --canonical      # whitespace-irrelevant explicit form (`[format] style = "canonical"`)
faber format [path] --compact        # maximum shorthand sugar (`[format] style = "compact"`)
faber format [path] --common         # idiomatic middle-ground style (`[format] style = "common"`)
```

`faber format <path>` is report-only: it writes nothing and exits `1` when
formatted output differs. `--check` explicitly selects the same drift check;
use `--write` to apply changes or `--stdout` to print the formatted output
(for exactly one input file).

Format style modes (`--canonical`, `--compact`, and `--common` are mutually
exclusive and override `[format] style` in `faber.toml`, which accepts
`"preserve"`, `"canonical"`, `"compact"`, or `"common"`):

- **`preserve` (default):** layout and vertical rhythm only — keeps authored
  keywords, glyphs, type spellings, annotations, inline comments, and block
  shapes. Bare `class`/`genus` fields, `enum`/`union` variants, and `interface`
  sizes pack tightly with no blank lines between them, with one blank line above
  any commented member and between fields and methods / `@ shared`. Block
  statements and nested function declarations get one empty line before and
  after (except at a block edge), `else`/`elif` and `catch` stay uncuddled and
  attached, and runs of empty lines collapse to one.
- **`--canonical`:** completely whitespace-irrelevant explicit form (collapsing
  all newlines to spaces still parses and re-emits identically) — compact `{}`
  braces on empty marker annotations (`@ public {}` / `@ publica {}`,
  `@ conversion {}` / `@ conversio {}`, `@ shared {}` / `@ commune {}`),
  end-of-line `#` comments promoted above their owning construct (preceding
  stacked annotations), always-braced bodies (no open-tailed `∴`/`then` on
  `fn`, `if`, closures, or reductions) with explicit `pass` (`tacet`) in empty
  blocks, method-form math (`x.sin()` instead of
  newline-sensitive `sin x`), whitespace-invariant glyphs (`√`, `∛`, `∜`,
  `⌊⌋`/`⌈⌉`/`⌊⌉`, `⊔`/`⊓`, `⊺`, `⊂`/`⊆`/`⊃`/`⊇`, `⊏`/`⊑`/`⊐`/`⊒`) with
  receiver-type guards, `↤` for redundant concrete-typed conversions, safe
  guillemets (`«…»`), `kernel`/`nucleum` heads and `"…"(x)` template sugar,
  expanded container/complex types (`tensor<f32, [4, 2]>`, `complex<f32>`,
  `list<b8>`) with short scalar widths (`f32`, `i32`, `u8`, `b8`, `d64`), and
  explicit `← await` (`← exspecta`).
- **`--compact`:** maximum shorthand sugar (lossless dual of `--canonical`) —
  bare marker annotations, inline comments kept inline, empty and `pass`-only
  blocks collapsed to same-line `{}`, compact `∴`/`then`
  (`ergo`) bodies on trivia-free single-return/single-statement functions,
  methods, `if`/`elif`/`else`, `match`/`switch` arms, `guard` clauses, closures,
  and reductions, fused type sugar (`tf32[4, 2]`, `vf32[4]`, `mf32[2, 2]`,
  `sf32[4, 4]`, `cf32`, `lb8`, `lf32`, `b8`), unshadowed prefix math words
  (`sin x`, `cos x`, `exp(a + b)`, `abs n`), shorthand await (`↢`), and pure
  integer `↑`/`↓` updates.
- **`--common`:** idiomatic middle-ground style for standard libraries and
  ordinary packages — expanded container/complex types (`list<b8>`,
  `tensor<f32, [4, 2]>`, `complex<f32>`) with bare scalar widths (`u8`, `f32`,
  `b8`, `d64`), bare valueless marker annotations (`@ public`, `@ shared`) with
  braced key-value annotations when carrying values (`@ faber deprecated { since = "1.0", note = "msg" }`),
  empty and `pass`-only blocks collapsed to same-line `{}`, inline comments kept
  inline, `"…"(x)` template sugar for eligible string-concat chains, keyword
  `then <stmt>` (la `ergo <stmt>`) on standalone `if` guards and `guard` clauses
  only when the statement is a simple-condition `return`/`throw`/`break`/`continue`
  that fits the wrap width, `then <stmt>` on `switch`/`match` arms (no `∴`),
  braced functions/methods and multi-branch `if`/`elif`/`else` chains, `∴ expr`
  on expression closures and single-return reductions, integer `↑`/`↓` updates,
  shared non-preserve glyphs (`√`, `⌊⌋`, `⊔`/`⊓`, `⊺`, `⊂`/`⊏`, `∑`/`∏`, `↤`,
  `«…»`, `kernel` heads, `"…"(x)` template sugar), and author-preserved await
  (`← await`/`↢`) and math-prefix (`sin x`/`x.sin()`) spellings.

Run routes beyond the runner (all take program arguments after `--`, and pass standard streams and the program's own exit status through):

```bash
faber run <package> --target python|go         # build/emit the project, then run it (`go` via external `faber-emit-go`; `rust`/`ts`/`c`/`swift`/`wasm` build via `faber build -t`)
faber run <package> --target clif-jit          # compile and run in memory; same language limits as `clif`; build/emit refuse it
faber run <package> --device cpu --threads 4   # package kernels on CPU workers (`[device] threads`); `--device interpreter` is sequential
faber check <package> --device cpu|metal|cuda  # build the device image without running; I0001–I0007 placement advice, not an error
faber run <package> --safe                     # lower every kernel to the default tier (also `build --safe`, `[device] safe = true`)
faber run <package>                            # never falls back: a run that would land on the MIR interpreter (JIT decline, `--stats` on a kernel-free program, `--shuffle-seed`, archive, `--cluster`) is refused with `E0051`, a CPU kernel without a native executor with `E0052` (exit 69); `--device interpreter` is the interpreter by request
faber test <package>                            # every case runs on the Cranelift JIT in its own process; a case the JIT declines is blocked by name, never passed; `--device interpreter` and the GPU devices are refused; `--test-timeout <s>` kills an overrun case; `--only-in <environment>`
faber --device interpreter -c '<source>'          # source builds only (cargo feature `interpreter`); command strings and `faber repl --device interpreter` need that runner. Official release binaries refuse them with exit 69; use `fsh -c` / `fsh -e` below for snippets
```

Emit-only IR document spellings (`hir`, `air`, `lir`, `mir`, `kir`) are image outputs, not inputs to `faber run`.

Exit statuses of the tool (not of the program it runs; a program's own exit
code passes through): `0` success (warnings alone are success), `65` the source
has error diagnostics (`check`, `build`, `run`, `test`, `emit`, `format`; a
warning promoted by `--deny` / `--deny-warnings` counts), `64` bad
command-line arguments (including an unknown `--deny` code, and a
`faber corpus --target` the suite has no recipe for), `66` an input file, path
or stdin that cannot be read, `69` a feature, runner or target this binary was
not built with, `70` an internal serialization or render failure, `73` an
output file or directory that cannot be written, `78` a bad `faber.toml` key,
a locale pack that fails to load, or a malformed `corpus.toml` / `case.toml`,
`1` only a failure with no known class. Outcomes keep their own status:
failing `faber test` cases and `faber format --check` drift exit `1`;
`faber update --check` exits `0` current, `1` update available, `2` lookup
error. Branch on the status, not on stderr text.

Build from the repo, not from an installed binary, when behavior matters:
installed `faber` binaries go stale and lag the grammar, which shows up as false
reds. From the repo root: `cargo build -p faber` then `target/debug/faber ...`, or
`cargo run -p faber -- check <path>`.

### Running scripts and interactive snippets (`faber shell` / `fsh`)

`faber shell` and the `fsh -> faber` multi-call symlink run Faber scripts and
one-liners directly on the default **Cranelift JIT** (no `--features interpreter`
required) with clean stderr (no engine banners) and Python-style argument
termination (everything after the script path, `-c <value>`, `-e <value>`, or `-`
passes verbatim to `norma:process.argv()` without `--`):

```bash
fsh script.fab --flag value          # run a .fab or extensionless script; flags after path go to argv()
fsh -c 'import from "norma:console"
console.print("hi")'                 # wrap statements in the active locale's entry block (`main`, `incipit`, `入口`, ...)
fsh -l la -c 'importa ex "norma:console"
console.print("salve")'              # explicit reader locale override (`-l` / `--locale`)
fsh -l zh-Hans -c '断言 真'           # explicit Chinese reader locale
printf 'import from "norma:console"\nconsole.print("§"(1 + 2))\n' | fsh -c - # read statements from stdin and wrap
fsh -e 'import from "norma:console"
main { console.print("42") }'        # execute a complete program verbatim (`-e -` or `-` reads raw stdin)
printf 'import from "norma:console"\nmain { console.print("ok") }\n' | fsh # bare piped stdin executes raw stdin
```

Pre-source options (`-l`/`--locale`, `--library-home <DIR>`, `--device <cpu|metal|cuda|amd>`)
must appear before the source selector. Inline (`-c`/`-e`) and stdin runs resolve
relative imports (`import from "./helper"`) against the caller's current working
directory without writing scratch files into it; `-c` keeps top-level `import`
declarations at module level, above the wrapped entry block, so a snippet resolves
`norma:*` and relative imports exactly like the same source in a `.fab` file.

Executable scripts can start with a line-1 `#!` shebang directly before `+++ toml`
(preserved by `faber format` and `faber convert`) and carry co-located
`+++ faber test` cases runnable with `faber test <script>`:

```fab
#!/usr/bin/env fsh
+++ toml
locale = "en"

+++ faber
import from "norma:process"
import from "norma:console"

main {
    let list<string> argv ← process.argv()
    console.print("args: §"(argv.length()))
}
```

**Interactive paste-first TTY sandbox:** running bare `fsh` or `faber shell`
with stdin attached to a terminal opens a paste-first sandbox designed for
running copied/LLM-generated Faber snippets without hand-typing Unicode glyphs:

- **Bracketed paste:** paste a snippet directly (outer ```` ``` ```` / ```` ```faber ````
  markdown fences are stripped automatically). Bare statements auto-wrap in the
  active locale's entry keyword; complete programs run verbatim (honoring any
  frontmatter `locale`); test-only snippets auto-run via `faber test`.
- **Isolated execution:** each paste runs in a fresh `clif-jit` child process
  with inherited terminal stdin (so `norma:console.read_line()` works) and
  parent `SIGINT` isolation (Ctrl-C interrupts a running snippet without exiting
  `fsh`).
- **Plain-ASCII meta-commands:** `:rerun [ARGS...]`, `:save <PATH>` (sets `+x`
  if starting with `#!`), `:test`, `:locale [LOCALE]`, `:paste` (manual
  multi-line fallback finished with `:run` or Ctrl-D, cancelled with `:cancel`),
  `:help`, and `:quit` / Ctrl-D.

### Reading a diagnostic

Default `faber check` prints expanded phase-aware diagnostics, including the
rendered message and help. Use `--no-diagnostics` for the former compact code
and source-line form:

```bash
faber check <path>                                  # message + help + phase/span
faber check --no-diagnostics <path>                 # compact code + source line (error[E####])
faber explain E0900                                 # catalog entry by flat [EWI]nnnn code
faber explain --codes                               # list all registered diagnostic codes
faber check --diagnostics-locale la <path>          # message language
```

`--diagnostics-locale` applies to the default rendered diagnostics too.
Embedded diagnostic locales: `ar`, `de`, `en`, `es`, `fr`, `he`, `hi`, `la`, `pt-BR`,
`ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`, default `en`. The flag takes a locale *name*, not a
pack path. Build, run, test, emit, format, and convert also show message/help
by default; each accepts `--no-diagnostics` for compact output.

- `faber explain` has its own reader locale for terms, syntax, listing and
  search (`--locale` overrides the package `[locale]`; outside a package it is
  `en`); a term from another locale gets a hint naming the reader's spelling, not
  an alias. `--diagnostics-locale` picks the diagnostic-message language
  independently.
- `faber library verify` prints expanded records without message or help unless
  `--diagnostics-locale` is given; do not read its default silence as a missing template.
- Never infer a fix from the bare code. Read the default message and help, or
  use `faber explain`, before editing source.

## Locale First

Before diagnosing syntax, generating source, or translating an exemplar:

1. Inspect line 1 for `+++` TOML frontmatter and read `locale = "…"`.
2. Inspect the nearest `faber.toml`: canonical `[locale]`, then legacy `[reader]`.
3. Check the command for explicit `--locale`, which is authoritative.
4. Open the selected `pack.toml` and map suspect spellings through
   `[keywords]`, `[types]`, `[intrinsics]`, `[[library_members]]`.
5. Only after resolving the locale, consult `grammar/sources/source.fg` and live parser code to
   decide whether the grammar itself changed.

The product default for an untagged file, package, stdin source, `faber shell` / `fsh`
input, or `faber -c` source is `en`; there is no Latin exception on any route, so a Latin
file must say `locale = "la"` in frontmatter or the package manifest (or pass `-l la` to
`fsh` / `faber shell`). `format -` and `convert --to <locale> -` also default to `en`. Converting between locale
surfaces is `faber convert <path> --to <LOCALE>` — not `format` (formatting
reflows; converting translates the surface; both report only until `--write`). Code locale and diagnostics
locale are separate; error-message language is not evidence of source locale.

Read `references/locales.md` for pack structure, route-specific precedence,
and the syntax-or-locale diagnostic procedure.

### Convert complete source units

`faber convert` translates a complete source unit; it does not accept a
statement or local-declaration fragment and does not invent a hidden `main`.
Use a wrapper when testing a local type form:

```fab
main {
    let list<u32> b ← empty
    let lu32 c ← empty
}
```

Use these live routes:

```bash
printf 'import from "norma:console"\nmain { console.print("ok") }\n' | faber convert --to la -
faber convert source.fab --to la --stdout
faber convert source.fab --from en --to la --stdout  # repair stale metadata
faber convert src/ --to zh-Hans             # report only
faber convert src/ --to zh-Hans --write     # apply
```

For `convert`, source selection is `--from` → that file's frontmatter → the
owning package manifest → product-default `en`; `--to` is one target pack for
the entire invocation. Successful output replaces or inserts its target
frontmatter `locale` key while preserving unrelated metadata. For `format`,
source selection is file frontmatter → package manifest → `en`, and the output
stays on that source surface. Conversion and formatting both report structured
diagnostics with the real file line when frontmatter is present.

## Required Workflow

1. Resolve the active code locale (CLI `--locale` → file frontmatter →
   manifest `[locale]` → product default `en`). State it before judging or
   emitting syntax.
2. Read the relevant grammar section in `grammar/sources/source.fg` — quote it, don't
   recall it.
3. Read at least one nearby exemplar under `corpus/reference/` (find it by its
   frontmatter `explains`), including its frontmatter locale, and mirror its
   keyword order and spelling.
4. For `norma:*`, inspect `native/norma/src/`; for any other library, inspect that
   library's own `src/` in the checkout you have.
5. Verify with the compiler (`faber check`) whenever legality matters.
6. Only then answer, review, or generate.

## Canon

In order:

1. `grammar/sources/source.fg` (+ `prose.en.md`) — normative formal grammar and accompanying prose
2. `corpus/reference/` — reference programs
3. `crates/faber/` — CLI behavior (`--help` is live truth)
4. `native/norma/src/` — Norma library APIs
5. `faber targets` — target/package/run capability; kernels/device launch are out of scope for WASM / browser-native Faber compute for now, and WGSL is a separate track. The wasm plugin refuses them as `wasm_unsupported_kernel` (historically `mir_wasm_kernel_*`); these refusals are permanent for this product.

Archived or retired sources are never evidence that a construct exists.
Example repositories demonstrate but do not legislate. A tree-sitter grammar is
highlighting only, never grammar or diagnostics truth.

## More documentation

The public website https://faberlang.org holds the language guide, reference, cheat sheet, targets, toolchain notes and release notes. https://faberlang.org/llms.txt is an index written for language models. If the site and this repository disagree, the repository is the source of truth.

## References

- `references/grammar.md` — compact construct map
- `references/idioms.md` — writing natural Faber (style, naming, semantic tone, beyond-core highlights) and the canonical review pass: evidence ladder, severities, procedure, and the review-only pattern rules
- `references/operators.md` — operator table, precedence, tensor glyphs, the error-conversion seam law. The rank-dispatched vector/matrix/tensor inner product is `a ⋅ b` (U+22C5).
- `references/locales.md` — locale packs, precedence, pack schema, diagnosis
- `references/patterns.md` — the good/bad pattern library the review pass walks, entry by entry
- `references/examples.md` — corpus navigation and high-value exempla

Read only the reference needed for the task, then inspect live repo paths.

## Hard Rules

Names use stable Latin registry keys when describing a language identity (for
example `functio`, which en spells `fn`); render spellings through the active
locale pack.

- Never blend locale surfaces in one file; never classify a spelling as old/new syntax before resolving locale.
- Type-first syntax `T name`; never `name: T`.
- Glyph law: arrows mean runtime effects — `←` runtime assign, `↢` await-directed binding (awaits a `promise` then assigns: `let T x ↢ future`; a declaration initializer only, never an expression operator), `↤` convert-assign, `↦` conversion, `→` return type / function type only, `⇥` error channel. `=` and `:` mean compile-time facts: `=` sets a compile-time-known value (field defaults, `type` aliases, enum members, annotations, module constants); `:` labels (e.g. `ratio` type arguments). `=` is legal but never a runtime assignment.
- A conversion into a typed name or place is `↤`, never the type written twice: `let tensor<f32, [4]> t ↤ [1.0, 1.5, 2.0, -3.0]` and `let tensor<u8, [3, 4]> t ↤ xs`, not `let tensor<f32, [4]> t ← [1.0, 1.5, 2.0, -3.0] ↦ tensor<f32, [4]>`. The written type is the conversion target; `via` and `⊥` still follow (`let list<b8> raw ↤ floats via le`, `let signed n ↤ s ⊥ 0`). Keep `↦` where no typed destination exists: an argument, a sub-expression, `let _` ([idioms](references/idioms.md#conversion-directed-assignment-)).
- `⇥ E` names an error **type** only; it never carries a fallback value. A fallback on a conversion or a failable call is `⊥ expr` (`↦ T ⊥ 0`, `risum() ⊥ 0`, `flush() ⊥ pass`). `pass` (la `tacet`) is both the no-op statement and the unit value literal of type `void` (la `vacuum`).
- The value conditional is `ubi c ergo a secus b` (en `when c then a else b`); formatting emits this spelling. Group it inside tighter operands, as in `k * (when c then a else b)`. Nesting in the condition or either arm is rejected. Glyph input `c ✓ a ✗ b` is temporarily accepted; `?:` reports `E0383`. `¶` is the display-format operator (`value ¶ "spec"`), same glyph in every locale, no word twin.
- Import `norma:console` to write with `console.out ⇇ "§\n"(x)` (line), `console.out ⇇ "§"(x)` (no newline), or `console.err ⇇ "§\n"(x)` (stderr). For line input use `console.read_line()`. The keywords `print`, `write`, `warn`, `debug`, and `read line` are Faber 1.x compatibility syntax and emit `W0064`; bare whole-input `read` is unchanged. `console.out` alone is a `Sink` value, and `console.out "text"` is two discarded expressions (`W0066`). A same-named binding refuses a keyword statement; an ordinary `print(…)` call instead requires a function named `print`.
- A `string` literal whose payload contains `"` or `'` is written with `«…»`: same `textus` type, backslash-raw (every `\` is literal; `E0078` never applies), template holes and multi-line allowed, balanced nesting (`««hi»»` is `«hi»`; an unmatched inner `«` is `E0067` at that `«`). Write an unbalanced `«`/`»` in `"…"` or through a `§` hole. `↵` (U+21B5) is LF in `"…"` and `«…»`; `\u{21B5}` writes the glyph. A `«` directly followed by a line break dedents against the closing `»` line's indent (`E1915` on an under-indented interior line). A `"…"` literal with an escaped quote is `W0055` unless it needs `\\`, `\t`, `\r` or `\u{…}` or holds unbalanced guillemets (exemplar `corpus/reference/existing-home/guillemet/guillemet-quotes.fab`).
- No `Type?`; nullability is `T ∪ none` (en) / `T ∪ nihil` (la); the null value is `null` / `nulla`; for omittable parameters use a declared nullable type and default (`signed ∪ none x coalesce null`, la `signatus ∪ nihil x vel nulla`); optional fields use `optional` (la `sponte`) after the name, while that marker on a parameter is retired (`E1889`).
- `unknown` (la `ignotum`) is the unknown/escape type, not nullability.
- Empty collections need an explicit type: `let list<signed> xs ← empty` (la `vacua`); `let _ xs ← empty` is `E1339`, an untyped `[]` is `E1371`, and a hole element (`let list<_> xs ← []`) is `E1328` — all rejected during checking.
- Bodies use `{ … }`, `then` (la `ergo`) for one statement, or `∴ expr` for a valued return. This applies to control-flow arms, named callables and anonymous functions; reduce, sort and scan allow blocks or `∴ expr`. A void return is `then return` (la `ergo redde`).
- Flat `norma:*` imports use English module names (`norma:fs`).
- Route invocations and channels: `call 'mod:op' [(arg)]` (la `ad`) invokes a declared non-generator `answer 'mod:op' (O) [external] → R [⇥ E]` route directly for its reply `R` (or `⊥ fallback`, including `⊥ pass` for `void`, and may stand in statement position); undeclared raw host routes materialize via `call 'mod:op' (args) ↦ T`. `open 'mod:op' [(arg)]` (la `aperi`, claimed contextually before `'…'`) opens and returns the `channel<O, R>` / `channel` handle for streaming (`generator`) or directional views. Norma wraps host I/O routes; pure user code and ML libraries like Gradus use none of them.
- Every `class` field needs `let`/`mut`/`const` (la `sit`/`varia`/`fixum`): `let T x` and `mut T x` are per-instance, `const T X = e` is the type-level compile-time constant (`static` is refused); a module constant is `const T X = e`.
- Write capacities in brackets: `list<T, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`, `string[N]`, `ascii[N]`, `vector<f32, [4]>` (bare angle-list counts are `E0594` / `E0657` / `E0783`; `vf32[4]` and `[_]` holes are also available). Explicit generic call sizes still carry `size`: `mk<signed, size 4>(xs)`, `construct<signed, size [2, 3]>(xs)`; a missing marker is `E1570`. `list<T, [N]>` is at most N elements (`[0 … N]`), not exactly N; `[lo ‥ hi]` is a half-open length range and `[lo … hi]` includes `hi`. Growth past the maximum or removal below the minimum reports on `⇥`; a minimum of one or more makes `first()` and `last()` non-optional. A fresh short list literal takes its destination's capacity (also in class fields and across imports); an over-long literal is refused.
- A tensor `x.view<tf32[1, D]>()` (la `formata`) takes a tensor type, also `tensor<f32, [1, D]>`, and keeps its element type and count. The host checker accepts matching normalized nonzero symbolic count products with an `i64`-representable literal coefficient, such as `[D]` and `[1, D]`. A dominating product-equality fact over immutable size parameters proves a split count too: `assert H * DH ≡ QD` (la `adfirma`) lets a `tf32[H, DH]` receiver reshape to `tf32[QD]`; `if H * DH ≡ QD` proves on the taken edge and `if H * DH ≢ QD` on the untaken (`else`) edge. The fact equates exactly the two written size-parameter products (literal factors and computed operands prove nothing) and ends with its assertion frame or branch. Unproven symbolic counts report `E1274`. `x.view<_>()` infers its target tensor type from the expected type; without one it reports `E1273`. The Rust emitter still refuses symbolic targets.
- `x.permute<tf32[B, H, T, D]>()` (la `x.permuta<...>`) takes one target tensor type (like `view`) and yields a zero-copy strided view; axes match by size identity, then distinct static extent, and an ambiguous duplicate moving extent is `E1914`. `x.transpose(axis i, axis j)` swaps two static axes (both `axis`-marked), even with equal extents; zero-argument `x.transpose()` is unchanged. `tensor.concat(axis k, [a, b, ...])` concatenates peers along static axis `k` (runtime extent checks off-axis; reverse-mode slices the cotangent). Zero underscores in en and la.
- `size` is the exact naturals, including zero; `signed` can be negative. A run-time integer becomes a type-usable size only through the write-once witness `let size N ← n` (la `sit magnitudo N ← n`), which needs an initializer. `mut size` and `ref size` are not witnesses, and deferred `let size N` is not one. Static sizes use `const size N = 64` (la `fixum magnitudo N = 64`). A witness may be used as a dimension in tensor types and tensor literals; a negative value reports a recoverable error. A bare value name is never an implicit lift, and an `signed` parameter does not become a size by inference: spell `size` where the run-time value is supplied. Reading a size as a value safely widens to read-only `signed` (`N + 1`). Compile-time sizes use `const size N = 2`; see `corpus/reference/concept/size-law/size-law.fab`.
- Sized numerics are bare width markers (`i32`, `u8`, `f32`, `d64`, `inf`); wrapped `signed<W>` forms (la `signatus<W>`) are `E0429`. Policy words keep their argument (`trapping<W>`, `wrapping<W>`, `saturating<W>`).
- Built-in words are lower case and translated per locale: keywords, built-in types, methods, reduce operators and the conversion policy words (the `via` hints `hex`/`bin`/`oct`/`be`/`le`/`code` and the rounding words `floor`/`ceil`/`half_even`/`trunc`). Union variants are TitleCase; enum member case is the author's choice.
- **Newline and same-line boundaries:** Newlines are not general trivia. Beyond bare `return` (where a newline ends `return`, `return thread`, or `return await` — any payload must start on the `return` line), the live parser enforces 10+ same-line continuation guards: `yield await`; same-line `throw`/`panic … if cond` guards; `assert` missing-particle string checks; unbraced output (`print`/`write`/`warn`/`debug`) and `from` extraction lists; conversion `via <hint>` clauses and trailing-`via` call checks; construction `from <source>` suffixes; dotless `?field`/`!field` (and retired `?.`/`!.`); math prefix words (`sin x`, `sin(x)`); `await`, implied-range, and retired prefix/ternary/ASCII-`is` lookaheads; compact `∴ expr` trailing-atom checks; unbraced `@` annotations and `@ option … type <T>`; `schema` same-line `column`; and binding/field/import disambiguation.
- **Unbraced `@` annotations, `schema` `E1671`, and `/` regex lookbehind:** Braced `@ name { … }` ends at `}`. Bare marker or empty unbraced annotations (`@ public`, `@ private`, `@ internal`, `@ conversion`, `@ answer '…'`, bare `@ kernel [tier]`, or empty `@ name`) require a raw newline (or EOF) before the next token; payload-carrying unbraced annotations accept only the parser's `is_annotation_arg` token subset (identifiers, `_`, `"…"`, numbers, `π`, `, ( ) → ⇥ < > : . = ←`, and payload keywords, plus same-line `type <T>` on `@ option` and up to two same-line strings on `@ faber deprecated`) and stop at `NEWLINE`, `@`, or declaration/block-start lookahead (`{` or declaration-start keywords). `schema S { column signed id }` permits one inline column on the header line, while `column column …` or a second `column` on the same line after `column T name` fails with `E1671` (`PARSE010:schema_nested_column`). Inline regex literals (`regex /…/`, `_ /…/`) use one-token lookbehind without skipping trivia (and reject `.regex`), so a newline or `#` comment between `regex`/`_` and `/` stops regex lexing and leaves `/` as division (or a C-comment error).
- Type arguments are invariant: a named `list<u8>` is not a `list<signed>` (write `↦ list<signed>` or build a fresh destination; same for tuples, references, function types). A generic class method keeps its type parameter rigid, so `T ∪ none` cannot be stored into `T` unhandled. Guards, loop bounds and lengths can prove a list or text `at` / `slice` safe, so no handler is needed (mutation invalidates the proof). A function or module value may share a type word such as `list` or `tensor`.
- An optional call skips its arguments when the receiver is absent, captures the receiver first, takes `mut` arguments and flattens an optional result. A template mixing plain (`§`, `§{name}`) and numbered (`§0`) holes warns `W0056`; plain holes count from 0 on their own. Number every hole.
- Locale sealing covers record-form import fields too: en uses `from`, `visibility`, `name`, `as`, `all`, and another locale's field word is `E0450`. English tensor edge policy is `.edge<via clamp>()` (la `.limes<via clamp>()`); `rank()` and `norm()` are spelled the same in every locale.
- Separate grammar facts from implementation facts; if a construct exists only
  in archived sources or stale docs, say so and verify live support first.
  Do not mistake checker refusals for runner gaps: string `≈` is rejected during checking (`E1211`), and an untyped `[]` is rejected during checking (`E1371`).

## Generic Parameters

Call sites can infer type and size parameters from value argument types, including
implet-bounded type parameters and in-scope size parameters forwarded to generic
functions in another module. Bounds are checked after inference. Projected tensor
dimensions such as `M.D` can infer an omitted `implet`-bounded type when the
argument shapes uniquely identify a nominal witness. Evidence across arguments
must agree; ambiguous or insufficient evidence requires an explicit type argument. Return-only
implet-bounded type parameters require explicit arguments. Supply
explicit arguments for ambiguous or otherwise unbound parameters; a concrete
expected result type can also constrain a result-only size. An unresolved size
absent from value parameter types reports `E1332`.

Generic parameters follow the declaration name in `<>`, ordered as type parameters, then `size`
parameters, then `via` policy parameters: `fn f<T, size N, via V>(...)` (la `functio f<T, magnitudo N, via V>(...)`).
A policy parameter is written `via V` (contextual: `<via>` alone remains an ordinary type parameter named `via`)
and may declare a scoped domain (`via P ∈ MyEnum` using a named `enum`/`ordo`, or inline `via P ∈ [a, b]`) and an optional bare-member `= default` (`via P ∈ MyEnum = a` / `via P ∈ [a, b] = a`). Lowering resolves the
members and rejects a duplicate list member (`E1229`), an unknown named domain, and a default outside the
domain (`E1228`). Member names are always bare identifiers — at call sites (`f<via half>(x)`), in defaults (`= half`), in dispatch arms (`case half { ... }`), and in predicates (`P ≡ half`) — never `MyEnum.half`. A bounded callee requires concrete arguments to belong to its domain and forwarded domains
(including those forwarded to `rope` or `softmax`) to be subsets; unbounded forwarding to these
bounded consumers is `E1230`. Inside a generic body, a bounded `via P` supports compile-time dispatch by its bare parameter name (mirroring `<size P>`): exhaustive statement dispatch `match P { case a { ... } case b { ... } default { ... } }` (la `discerne P { casu a { ... } casu b { ... } ceterum { ... } }`, also admitting `case a or b` / `casu a aut b` and `case _` / `casu _`) and compile-time boolean predicates `P ≡ a` / `P ≢ a` (valid in `if` and value conditionals). All arm/comparand members and `match P` exhaustiveness are verified at definition time (`E1228`, `E1707`, `E1515`), specialization folds dispatch and predicates in concrete clones so dead branches emit zero runtime branching, and value-position uses of `P` remain refused (`E0505`). Call sites pass policy arguments inside angle brackets with
`via` (`f<via sum>(x)`, or forwarding an enclosing policy parameter `g<via V>(x)`); the hole
spelling `via _` (`f<via _>(x)`) is the policy inference hole:
solved from initializer/expected or call-argument types, an unsolved hole is `E0706`
(never falling back to a default), conflicting witnesses are `E1719`, a hole
in a parameter/return signature is `E0704` (declare `via P`
explicitly), and bare `_` in a policy slot is `E0705`. Writing `f(x) via sum`
after a call is rejected (`E0377`), while conversion `via` clauses (`x ↦ u32 via hex`,
`let u32 y ↤ f(x) via le`) keep their trailing syntax. Enclosing `<via V>` policy parameters are also admitted
directly in the four built-in `via` surface slots — `reduce via V ...`, `scan via V ...`, `sort via V ...`, and
conversion `via` clauses (`x ↦ T via V`, `dst ↤ x via V`) — strictly as words (never glyphs); non-`via` clauses
such as `scan`'s `order asc|desc` stay literal-only, and unknown or non-policy words in those `via` slots are
refused in semantic analysis. Inside a generic template, `reduce via V` and `scan via V` skip operator-specific
term/result laws until specialization and require a written expected result type (`E1791`
when absent or inferred); `scan via V` preserves the source tensor's shape, and `sort via Dir` keeps direction-independent
typing. At specialization, each concrete binding resolves in the active reader locale to its reduction operator or sort direction
and enforces the concrete head's operator, term-type, nullability/identity, and result-type compatibility laws (refusing
incompatible words or shapes by diagnostic code). For unbounded `<via V>` conversion clauses, specialization validates each concrete
binding against the conversion rows in the template's own context (`E1360`
on mismatch), and bare deferred conversions inside an inferred error sink or `trap` hole are refused
(`E1788`; supply inline `⊥` recovery, a local `do/catch`, or an explicit `⇥ E` channel). A float-constrained
parameter puts the selected locale's float type word before its name: `fn keep<float F>(F value) → F`
(la `functio keep<fractus F>(F value) → F`). That type word claims the marker slot only when a
name follows, so `<float>` by itself is an ordinary type parameter named `float`. Float parameters
admit named widths and concrete `float[E, M]` / `float[S, E, M]` witnesses, but not bare `float`. They may have a named-width type default (`<float F = f32>`), but do not take `implet` bounds. Integer-width
parameters work the same way with `signed I` (la `signatus I`, witnesses concrete `signed[2..=65535]`,
including byte/word shorthands `i8`..`i512`) and
`unsigned U` (la `insignatus U`, witnesses concrete `unsigned[1..=65535]`, including byte/word shorthands `u8`..`u512`); non-native parameterized widths are admitted witnesses, and bare `signed`, `unsigned`, `signed`, `inf`, policy or ranged
integers, floats and bits are refused there (`E1252`,
`E1299`, and `E1251` / `E1297` for invalid defaults). Raw-bits parameters take
`bits B` (la `bits`). The checker accepts raw-bits witnesses, including the named `b8`, `b16`, `b32`, `b64`, `b128`, `b256`, and `b512` and concrete `bits[W]` widths from 1 through 65535; it also accepts symbolic bits widths. Non-bits types are refused. The same constrained parameters are admitted in
`kernel` declarations and lower through kernel monomorphization. `<signed>` alone is an
ordinary parameter name. Defaults must trail: once a parameter has a default, every later
parameter must have one. See [`references/grammar.md`](references/grammar.md#functions),
`corpus/reference/concept/float-param/float-param.fab`, `concept/signed-param/` and
`concept/unsigned-param/`.

Operator table, precedence, tensor glyphs, and the error-conversion seam law
(`@ conversion`) live in `references/operators.md`.

## Response Style

When explaining Faber, state the active code locale first, then show that
locale's accepted surface; cite the authoritative paths used; say whether a
claim came from grammar, exempla, stdlib, or implementation.

When writing Faber, determine the locale before choosing any spelling; mirror
a same-locale corpus exemplar; for an untagged product package use `en`. Keep
examples small and canonical unless asked otherwise.

## Fast Checks

- Did I state the active code locale before judging or emitting syntax?
- Is every spelling I emitted from one pack, only that pack?
- Did I quote `grammar/sources/source.fg` and open a real exemplar rather than recall both?
- Did I verify legality with `faber check` when it matters?
- If a diagnostic was unclear, did I read its message and help (shown by default; or
  `faber explain`) instead of guessing from the code?
- If a library/target/host claim: did I inspect that repo's live source?
- Did I avoid filling gaps with confident invention?

If any answer is no, inspect first.
