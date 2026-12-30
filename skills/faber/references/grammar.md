# Faber Grammar

Deep construct reference backing `SKILL.md`. Primary truth is
`grammar/sources/source.fg`; secondary truth is `corpus/reference/`. Quote the
live EBNF section before claiming a corner case exists.

## Locale Spellings

Reader surfaces are **sealed per locale**: one file, one pack. **`en` is the
default reader**, and this file spells examples in `en` unless a file explicitly
declares `locale = "la"`. Stable grammar identities in `grammar/sources/source.fg`
are Latin (`functio`, `itera`, `summa`, `dum`, `donec`, `si`).

| `en` spelling | Canonical (`la`) | Use |
| --- | --- | --- |
| `map from r let x { return x }` | `mapa ex r sit x { redde x }` | Map concrete record or rebuildable class fields with a pure body. Lockstep sources require matching labels; a single `at` binder receives the field name. An explicit result type produces a record. Invalid binders are `E1843`, multiple field coordinates `E1844`, and comma heads `E1837`. |
| `map from Grid at [i, j] let p → signed { return p.x }` | `mapa ex Grid apud [i, j] sit p → signatus { redde p.x }` | Map a space on the host into a record of dense `values` and boolean `valid` tensors. Positions and holes are preserved; excluded positions hold the element's initialized default and have `valid = false`. A later reduction can traverse the original space and read saved values by position. Unsupported element storage or defaults are refused with `E2036`. |
| `for from x` / `for ref m` / `for range a ‥ b step k` | `itera ex x` / `itera de m` / `itera ab a ‥ b per k` | Iterate values, map keys, or ascending integer range (`reverse`/`retro` walks downward). |
| `for exclusive 16 let j ↦ f32` | `itera ante 16 sit j ↦ f32` | Convert each named binder via ordinary `↦` rules; stepping remains integer. |
| `for from a with b, exclusive n let x with y, i` | `itera ex a cum b, ante n sit x cum y, i` | Commas nest loops outer-to-inner; `with`/`cum` joins lockstep equal-length sources in one `from`/`ex` clause; written binders open with `let`/`mut` or omit the whole series to discard values. |
| `for from xs let x (while \| until) <c> if <f> { … }` | `itera ex xs sit x (dum \| donec) <c> si <f> { … }` | Single optional mutually exclusive `while` (break on false, seeds `c`) or `until` (break on true, seeds `¬c`) termination guard (single-clause and lockstep `with` only; refused on comma multi-heads, `thread`, reductions), followed by optional `if` filter (skips element). |
| `reduce via sum from x at [i]? thread lane let s if c? { … }` | `reducta via summa ex x apud? filum lane sit s si c? { … }` | Reduction with optional repeatable `if` filter (false contributes identity; guarded `max`/`min`/`argmax`/`argmin` return `T ∪ none`). |
| `reduce via sum from a with b let x with y { … }` | `reducta via summa ex a cum b sit x cum y { … }` | Lockstep reduction over provably equal-extent sources sharing one `at [i]` (body required `E0231`, 1 binder/source `E0227`, no comma/`per`/`thread` `E0226`/`E0228`/`E0229`). |
| `for ∞ while <cond> { … }` | `itera ∞ dum <cond> { … }` | Unbounded iteration with continuation guard (`W0072` if walking a unit-step counter over a known range). |
| `if` / `elif` / `else` / `then` | `si` / `sin` / `secus` / `ergo` | Conditionals and one-statement body joint. |
| `break at [i]` / `continue at [row, col]` | `rumpe apud [i]` / `perge apud [row, col]` | Targeted jump to an enclosing `at` coordinate or atomic group (`NO_NEWLINE` before `at`/`apud`; brackets required; `E2032` shadowing, `E2033` unknown/non-coordinate, `E2034` partial/reordered group, `E2035` boundary crossing, `E0847` breaking `thread lane`). |
| `let` / `mut` / `ref` / `const` | `sit` / `varia` / `de` / `fixum` | Write-once, writable, read-only alias/view, and compile-time `=` constant. |
| `fn` / `kernel` / `answer` / `main` | `functio` / `nucleum` / `responsum` / `incipit` | Function, compute kernel, route handler, entry block. |
| `class` / `interface` / `implements` | `genus` / `implendum` / `implet` | Classes and contracts. |
| `union` / `enum` / `variant` | `discretio` / `ordo` / `finge` | Tagged unions and enums. |
| `match` / `switch` / `case` / `default` | `discerne` / `elige` / `casu` / `ceterum` | Closed-set pattern match (`match a with b` multi-subject) vs open `switch`. |
| `do … catch` / `guard` / `pass` | `fac … cape` / `custodi` / `tacet` | Structured handler block, guards, no-op / `void` unit literal. |
| `coalesce` / `null` / `none` / `void` | `vel` / `nulla` / `nihil` / `vacuum` | Nullable default, null literal, null type, unit type. |

Loop binder grammar (`grammar/sources/source.fg`):

```ebnf
itera_binding ::= array_pattern | object_pattern | name_slot conversio_expr? (('cum' name_slot conversio_expr?) | (',' name_slot conversio_expr?))*
conversio_expr ::= conversio_tail
conversio_tail ::= '↦' type_annotation via_clause? inline_default?
```

## File Header and Sections

Whole-line markers `+++ <format> [<name>] [hash]` (single spaces) partition a
`.fab` document before lexing:

| Marker | Section |
| --- | --- |
| `+++ toml` | TOML header, line 1 only (`locale`, `edition`, `faber` version range e.g. `"1.34.0 ‥ ∞"`, `[routes]`, `diagnostics = ["E####"]`) |
| `+++ license <type>` | Verbatim license notice (`[A-Za-z0-9._+-]+`, once per distinct type, empty body `E1911`; comments carrying license boilerplate warn `W0071`) |
| `+++ latex explain` | Verbatim LaTeX reference extracted by `faber explain` / `faber explain --path` |
| `+++ faber` | Program source |
| `+++ faber test` | Co-located test suite, compiled and run only by `faber test` |
| `+++ <format> stdin` / `stdout` / `stderr` | Stream fixtures for `faber corpus` (`text`, `json`, `jsonl`, `base64 sha256:<hex>`) |
| `+++ sexp hir` / `air` / `mir` / `kir` / `lir` `[sha256:<hex>]` | Portable S-expression IR section (`faber emit -t hir --cache`) |
| `+++ lean model` `[sha256:<hex>]` / `+++ lean proof` | Generated Lean 4 model and authored proof sections |
| `+++ signature <alg> <digest>:<hex>` | Repeatable terminal whole-document signature trailer (`E1977` if any non-signature section follows; `E1978` refuses in-place mutation; `faber ir` requires `--allow-unsigned-copy`) |

- Stream `base64` requires `sha256:<hex>` of decoded bytes (`E0451`/`E0452` on
  mismatch; `W0006` > 64 KiB; `W0005` lines > 76 chars). `text` ignores trailing
  spaces, edge blank lines, CRLF, and final newline.
- Once any marker appears, at least one Faber section (`+++ faber` or
  `+++ faber test`) is required unless the file is a standalone `+++ sexp` IR
  document (`E0459`/`E0466`/`E0454`/`E0465`/`E0461`/`E0455`/`E0456`). A line
  starting with `+++` inside an open `«…»` or backtick literal is string payload.
- Canonical format order: header, `license` (authored order), `latex explain`,
  `faber`, `faber test`, streams, `sexp`, `lean`, terminal `signature` trailers.

### Co-Located Test Sections (`+++ faber test`)

- A file may contain both `+++ faber` and `+++ faber test`, or be **test-only**
  (runs under `faber test`, checks under `faber check`, refused by `run`/`build`
  with `E1740`, non-importable `E0470`). Importing a file never imports its
  tests.
- Tests see the program section's `@ public` top-level items directly (private
  top-level helpers are `E0509`) and count as part of the defining module for
  same-file `@ private` class members (read, write, call, construct, `from`).
- `faber test file.fab` analyzes the file's directory as a package (`--no-package`
  disables package discovery).

```fab
+++ toml
locale = "en"

+++ faber
import from "faber:console"

main {
    console.out ⇇ "§\n"(2 + 2)
}

+++ text stdout
4
```

## Module Declaration, Constants & Imports

- `module NAME` (la `regio NAME`) optionally names a file as its very first
  declaration (contextual; ordinary identifier elsewhere).
- **Module constants:** top-level `const T X = e` (`const _ X = e` infers;
  `@ public` exports; out-of-domain constant is `E1069` regardless of policy).
  Top-level `let`/`mut` with `←` is `E1642`; `const T X ← e` is `E0310`;
  declaration `static` is `E0319`/`E0320`.
- **`embed "path"` (la `insere`)** reads a package-relative file at build time
  (no `..`; `string` validates UTF-8, `list<b8>` reads raw bytes); contextual
  before a string literal and legal only as the whole initializer of an `=`
  constant or class field default (`E1637` elsewhere).
- **`comptime { … }` (la `praefixum`)** evaluates at build time as the direct
  initializer of any `=` binding (`E1657` elsewhere); body cannot capture
  enclosing bindings/`self` (`E1652`), use type parameters (`E1660`), or carry
  an unhandled `⇥` channel.
- Top-level declarations are module-private by default (`@ public` exports,
  `@ internal` package-only, `@ private` explicit private; leading `_` warns
  `W0049`).

### Imports & Target-Native Imports

```fab
import from "faber:console"

main {
    console.out ⇇ "hello\n"
}
```

Import forms (requiring resolved packages or sibling modules):

```text
import from "faber:text"                              # binds `text`
import from "faber:console" let c                     # binds `c`
import from "faber:console" let { print, write_partial as out }
import from "./types" public User                     # re-exports `User`
import { from = "faber:json/solve", as = solve_mod }  # record form (locale-sealed keys)
import python "math" py_math                          # target-native import (contextual target)
```

- **Norma imports:** Norma modules always use English source names
  (`faber:fs`, `faber:text`, `faber:console`, `faber:json`, …; Latin module
  paths are `E1739`). `norma:<module>` remains an accepted alias (e.g.
  `faber:console` = `norma:console`; `norma:math` and `faber:math` are retired
  with `E1873`; `faber:*` glob is residual/empty). Under `native/norma/src/`,
  user-facing modules span top-level files and subdirectories (`fs/`, `http/`,
  `json/`, `net/`, `toml/`), alongside compiler/IR/emitter namespaces
  (`air/`, `emitter/`, `hir/`, `ir/`, `isa/`, `kir/`, `lir/`, `mir/`,
  `object/`), excluding the retired `math.fab`.
- **Target-native imports:** `import <target> "spec" [public] <binding>` places
  a target CLI name (contextual, never translated; unknown target errors with
  suggestion; binding required) where `from` stands, passing `"spec"` verbatim
  to that target emitter.
- **Record import fields** are locale-sealed (`en`: `from`, `visibility`,
  `name`, `as`, `all`; `la`: `ex`, `visibilitas`, `nomen`, `ut`, `omnia`;
  foreign field names report `E0449`/`E0450`).
- Selective `let { … }` binds immutable locals (never re-exports); retired
  import binding forms warn `W0059`.

## Declarations, Generics & Callable Modifiers

### Variables & Functions

```fab
import from "faber:console"

main {
    let string name ← "Mark"
    mut signed index ← 0
    index ↑
    let _ inferred ← 1
    let signed late
    late ← 9
    let list<string> xs ← empty
    ref list<string> cur ← xs
    console.out ⇇ "§ § § § §\n"(name, index, inferred, late, cur.length())
}
```

```fab
import from "faber:console"

@ public
fn greet() → void {
    console.out ⇇ "Hello\n"
}

@ public
fn double(signed n) → signed {
    return n * 2
}
```

- Ownership prefixes (`ref`, `mut`, `own`, `copy`) sit in type position.
  Call-site markers repeat `mut`, `own`, `copy` on source-signature arguments
  (`bump(mut a)`, `eat(own a)`, `dup(copy a)`; `ref` optional; missing/wrong
  `E1550`/`E1549`/`E1551`; temporary to `mut` `E1504`; `own` needs whole local
  `E1562`–`E1565`, post-move use `E1529`/`E1526`/`E1527`; binding-side marker
  `E0287`).
- Kernel argument exclusivity is field-path aware: sibling fields of one record
  with disjoint storage (`run(raw, mut p.a, mut p.b)`) are disjoint, while
  overlapping paths (`p` vs `p.a`) or unresolvable record indirection fail with
  `E1559` (and borrow conflicts `E1532`–`E1535`).
- Parameter clauses: `?` name hole, `rest` (la `ceteri`), `as` (la `ut`),
  `coalesce` (la `vel`) default (`optional` on parameters is retired `E1889` —
  use `T ∪ none x coalesce null`; `optional` stays on fields).

### Postfix Callable Modifiers (`pure`, `readonly`, `static`, `capture`, `arena`)

- **`pure` (la `purus`):** forbids `async`/`generator`, host I/O, mutating outer
  captures, and calling non-pure callees; allows local `mut`, explicit `mut`
  params, `⇥ E`, and traps. Same-module unlabeled call chains may be inferred
  `pure` or `static`; cross-module imports require explicit declarations.
- **`readonly` (la `immutata`):** explicit-only (never inferred); forbids `mut`
  params (`E0987`) and makes receiver, parameters, and outer captures deep
  read-only (`E0988`), while allowing local `mut`, host I/O, and `async`.
- **`static` (la `generis`):** forbids dynamic heap allocation/growth (`E1809`),
  non-static callees (`E1810`), capturing closures (`E1811`), and `async`
  (`E1812`).
- **`capture` (la `captura`):** closures and function types only; opts into
  capturing outer bindings (`(A) → B <: (A) capture → B`).
- **`arena` (contextual in `en` and `la`):** runs a concrete synchronous
  function or class method in a pooled child arena (retaining up to 1 MiB warm),
  resets scratch chunks on exit, and promotes only the returned value or `⇥`
  error payload into the caller's active arena (scalars, tensors, direct `sret`
  wide values, rodata, and parent-owned values pass through without copying).
  Composes with `pure` and `readonly`. Refusals: interface methods (`E1964`),
  kernels (`E1965`), `answer` declarations (`E1966`), closures (`E1967`),
  function types (`E1968`), `static`/`async`/`generator` (`E1969`), generic
  declarations (`E1970`), `mut` non-scalar params (`E1971`), `mut` receivers
  (`E1972`), non-promotable inputs (`E1973`) or exits (`E1974`), `thread` loops
  (`E1975`), and `do device` blocks (`E1976`).

### Generics & Associated Sizes

Generic parameters sit in `<…>` after the name (types first, `size` after;
defaults must trail):

- **Constrained numeric/bit params:**
  - `<float F>` (la `<fractus F>`): concrete `f16`/`bf16`/`f32`/`f64`/`float[S, E, M]`; bare `float` refused; defaults allowed (`<float F = f32>`), no `implements` bound.
  - `<decimal D>` (la `<decimalis D>`): concrete `d64`, `decimal[S]`, or `decimal[W, S]`; bare `decimal` refused; literals validated per instantiation.
  - `<signed I>` / `<unsigned U>` (la `<signatus I>` / `<insignatus U>`): concrete `signed[2..=65535]` (`i8`..`i512`) / `unsigned[1..=65535]` (`u8`..`u512`); bare `signed`/`unsigned`/`inf`/policy/ranged refused (`E1252`/`E1299`, bad default `E1251`/`E1297`); `÷` on `I`/`U` is `E1175`; unary `-` on `U` is `E1298`.
  - `<bits B>`: concrete `bits[1..=65535]` (`b8`..`b512`) and symbolic bits widths (`E1110` for non-bits); bitwise ops/shifts/constants checked per instance.
  - `<word W>` (la `<verbum W>`): word-aligned bits (`W ≥ 32`, `W % 32 == 0`, `b32`..`b512`, `words[N]`; `E1308` otherwise).
  - `<page P>` (la `<pagina P>`): `pages[1..=65535]` (`E1222` otherwise).
  - A bare numeric-family word with no parameter name (`<float>`, `<signed>`, etc.) parses as an ordinary type parameter and warns **`W0068`**.
- **Explicit call-site sizes** require the `size` marker (`mk<signed, size 4>(xs)`,
  `tensor.construct<signed, size [2, 3]>(xs)`, `f<size n>(x)`; missing marker is
  `E1570`, superfluous `size` is `E1571`).
- **`at [j]` coordinates & `size N` reads** are widthless dimensions (`0 ‥ E`):
  beside `signed I`/`unsigned U` they adopt that width; unguided they are `i32`
  in kernels and `signed` on host.
- **Associated-size projections (`M.D`):** classes supply interface `const size D`
  with a natural literal or forwarded `size` parameter (`E1839` otherwise,
  missing row `E0894`). Inside `M.D`, brackets accept `M.D` directly
  (`tensor<f32, [M.D]>`, `list<f32, [M.D]>`); generic args and value reads
  require `size M.D` (`E1570`/`E0505`; unbounded param `E1931`, unknown member
  `E1932`).

```fab
interface Measured { const size D }
class Fixed implements Measured { const size D = 4 }
class Box<size N> implements Measured { const size D = N }
class Slot<size N> {}
fn consume<size N>() {}
@ public
fn use<M implements Measured>(Slot<size M.D> ?, tensor<f32, [M.D]> ?) → signed {
    consume<size M.D>()
    return size M.D
}
```

```fab
+++ toml
locale = "la"

+++ faber
implendum Mensuratum { fixum magnitudo D }
genus Fixum implet Mensuratum { fixum magnitudo D = 4 }
genus Arca<magnitudo N> implet Mensuratum { fixum magnitudo D = N }
genus Locus<magnitudo N> {}
functio consume<magnitudo N>() {}
@ publica
functio utere<M implet Mensuratum>(Locus<magnitudo M.D> ?, tensor<f32, [M.D]> ?) → signatus {
    consume<magnitudo M.D>()
    redde magnitudo M.D
}
```

## Conversions, `↤`, `↠`/`↞` & Byte Codecs

- **`place ↤ value`:** converts `value` to the statically known type of `place`
  (or typed `let`/`mut T x ↤ value`) and stores; preserves `via` and `⊥`
  (`a ↤ b ↤ "42"` right-associates, `⊥` attaches to nearest `↤`). Refused on
  `let _ x ↤ …` and destructuring (`E0268`).
- **`↠` / `↞`:** elementwise width conversion on fixed-rank numeric or complex
  `tensor`, `vector`, and `matrix` (`x ↠ f32` preserves family/shape; `dst ↞ x`
  requires matching family/shape; `via` and `⊥` apply per element).

```fab
import from "faber:console"

main {
    mut signed count ← 0
    mut signed a ← 0
    mut signed b ← 0
    count ↤ "42"
    let signed typed ↤ "7"
    let tensor<f32, [4]> weights ↤ [1.0, 1.5, 2.0, -3.0]
    let list<b8> raw ↤ weights via le
    count ↤ "x" ⊥ 0
    a ↤ b ↤ "42"
    console.out ⇇ "§ § § § § §\n"(count, typed, weights, raw, a, b)
}
```

- **`via` hints:** `hex`, `bin`, `oct`, `be`, `le`, `code` for text/bytes;
  `floor`, `ceil`, `half_even`, `trunc` required for float/`d64` → integer
  (`E1367` bare; `⌊x⌉` is `half_even`). `via` binds tighter than `⊥` and applies
  per hop (`raw[0 ‥ 2] ↦ u16 via le ↦ b16 ↦ f16 ↦ f32`).
- **Scalar & sized byte views:** `val ↦ list<b8, [4]> via le|be` (2 B for
  16-bit, 4 B for 32-bit, 8 B for 64-bit; missing hint `E1393`, wrong width
  `E1394`). `raw.slice<size 4>(off)` borrows 4 read-only bytes (checks bounds on
  `⇥`/`⊥`, freezes source; two-arg `.slice(lo, hi)` copies).
- **Bulk bytes ↔ tensor:** `list<b8> ↦ tensor<E, S> via le|be` (and infallible
  inverse `tensor ↦ list<b8> via le|be`) reinterprets raw bytes in row-major
  order (`E` in `u8..u64`, `i8..i64`, `f32`, `f64`, plus supported fixed-layout
  records; `E1376`–`E1379`, `E1426`–`E1427`). Complex tensors use unbounded
  `list<b8> ↔ tensor<complex<T>, S> via le|be` (`E1430` bounded, `E1352`/`E1353`).

## Numeric Model

- **Sign domains & widths:** `signed` / `unsigned` (`int`/`numerus` retired
  `E1980`); `signed[2..=65535]` / `unsigned[1..=65535]` (`i8`..`i512`,
  `u8`..`u512`); bare defaults `i64`/`u64` on host (bare, `> 64`, and symbolic
  widths refused in kernels).
- **Exact host arithmetic:** widens across power-of-two static containers
  (`u8 + u8 → u16`, `u64 + u64 → u128`, `u64 - u64 → i128`, `u128 + u128 → u256`)
  and checks width/policy only at typed stores. Untyped constants fold exactly;
  every `=` initializer is a domain fact (`E1069` out-of-domain regardless of
  policy). `/` floors, `%` keeps divisor sign, `÷` is true division (`f32` for
  `≤ 16`-bit operands/constants with `_`, else `f64`).
- **Float widths & policies:** `float[E, M]` (`float[1, E, M]`) /
  `float[S, E, M]` (`S ∈ {0,1}`, `E ∈ 1..=11`, `E ≥ 2` when `M ≥ 1`,
  `M ∈ 0..=52`, `S+E+M ≤ 64`; `M = 0` OCP exponent-only e.g. `float[0, 8, 0]`).
  Host floats compute in `f64` and round at store; kernels round per op at
  declared width (and refuse implicit `f64` promotion `E1183`).
- **Policies & ranges (`trapping` / `saturating` / `wrapping`):**
  - `trapping|saturating|wrapping<W, lo ‥ hi>` (`‥` half-open, `…` inclusive,
    `∞`/`-∞` unbounded sides; `faber format` spaces both sides).
  - Integer ranges clamp (`saturating`), trap (`trapping`), or reduce modulo
    span offset by `lo` (`wrapping`). Cross-policy integer stores need no `↦`.
  - Binary float ranges (`f16`, `bf16`, `f32`, `f64`, `float[S, E, M]`) admit
    `trapping` and `saturating` (`wrapping` is `E0666`, `tf32`/`d64`/`inf`
    finite range `E0729`); both **trap on `NaN`**, and `0.0 ‥ ∞` excludes `+∞`
    while `0.0 … ∞` includes `+∞`. Kernels admit ranged integers, never ranged
    floats (`E0684`) or `saturating<float>` (`E0691`).
  - Diagnostics: `u8<0 ‥ 8>` (`E0730`), missing end (`E0433`), empty range
    (`E0726`), out-of-width end (`E0727`/`E0728`), float bound on int (`E0725`),
    value name end (`E0724`), undeclared size (`E0723`), unproven ranged tensor
    index (`E1168`).
  - **Size-ended ranges:** `size` generic params or `let size N ← n` witnesses
    can bound integer ranges (`1 ‥ A - 1`); at run time ends intersect with the
    width, and an empty intersection traps under every policy.
- **Raw bits, `words[N]`, `pages[N]`:**
  - `bits[1..=65535]` (`b8`..`b512`; bare `bits` refused): width-local bitwise
    ops, masked shifts, unsigned ordering, exact-width scalar bitcasts (`↦`),
    packed `tensor<bits[W], …>` for non-byte `W ≤ 64`.
  - `words[1..=2047]` (la `verba[N]`) = `bits[32 * N]`, copy-class, `x[i] → b32`
    (LE word order), exact-width bitcasts and `list<b32>`/`list<b8> via le|be`
    / hex conversions.
  - `pages[1..=65535]` (la `paginae[N]`) = `4096 * N` bytes, aliasing container
    (never `E1666`), same-width `≡`/`≢`, word-wise `∧ ∨ ⊻ ∼`, `x[i] → words[32]`,
    conversions to `list<words[32]>`/`list<b32>`/`list<b8> via le|be` (no
    arithmetic, ordering, or cross-page shifts).
- **Decimals (`decimal[W, S]` / `d64`), `complex<T>`, `inf`, `rational`:**
  - `decimal[W, S]` (`W ∈ 2..=64`, `10^S ≤ 2^(W-1)-1`; `decimal[S]` =
    `decimal[64, S]`, `d64` = `decimal[64, 8]`; bare `decimal` host-only).
    `√ x` on `d64` rounds half-even at operand scale and faults on negatives
    (host + CPU/Metal/CUDA/AMD kernels).
  - `complex<T>` (`cf32`, `cf64`; signed IEEE float `M ≥ 1` components):
    `cf32 { re ← a, im ← b }` or `a + b ⅈ`, `.re`/`.im`, arithmetic, `≡`/`≅`/`≈`
    (no ordering), `.conj()`/`.abs()`/`.norm()`/`.exp()`/`.ln()`/`.sqrt()`/`.sin()`/`.cos()`.
  - `inf`: opt-in unbounded integer (`trapping`/`wrapping`/`saturating<inf>` are
    the same type); lossless target of every integer width including `u64`;
    host-only (`E0759` shaped element, `E0679` kernel, `E1581` AIR); `∞` is
    float infinity, never `inf`.
  - `rational` (la `rationalis`): host-only exact rational accepting exact
    decimal/integer literals (rejects `∞`/`NaN`, type/width/range args `E0708`,
    `wrapping` `E0780`, `saturating` `E0781`, shaped elements, kernels, `arena`
    promotion, and file interfaces); converts `↔ string`/`ascii`.
- **AIR lane (`@ faber lane "air"`):** every integer store/op must be proven in
  range. `src.gather(axis k, ids)` and `dst.scatter<via sum>(axis k, ids, src)`
  admit static axes (`E0840` out-of-range, `E0899` shape mismatch) and rank-1
  `i32`/`u32` IDs; MIR traps out-of-bounds indices while StableHLO/XLA clamps
  gather and drops scatter updates, so portable code must keep indices in range.

## Into (`⇇`)

`target ⇇ value` is a single `void` statement (no chaining `E0393`, no value use
`E0864`, unsupported pair `E1180`; tighter than `←`/`↤`/`↞`, looser than
`when … then … else`):

1. **Writable tensor storage:** writes `value` into existing storage in place
   (preserving aliases). Target and value require matching element type and
   shape (`E0863`/`E0899`; runtime extent mismatch traps) and must not alias
   (`E1552`). Admits `mut` locals/params, writable fields, and inline contiguous
   windows (leading-axis scalar indices on rank ≥ 2, sized slices, `view<_>()`;
   saved/strided views `E1554`, `let`/`const` `E1501`, `←` into windows
   `E1285`/`E1508`). Inside a kernel, whole-tensor `←` into a `mut` tensor param
   is `E1561` — use `⇇`.
2. **`Sink<T>`:** appends one exact-type `T` item (`console.out ⇇ "§\n"(x)`,
   `h ⇇ v`).
3. **Direct byte-codec append:** `buf ⇇ (val ↦ list<b8, [4]> via le)` appends a
   supported sized scalar's encoded bytes directly into a `mut list<b8>` without
   an intermediate list.

```fab
import from "faber:console"

fn fill(mut tf32[2, 2] target, tf32[2, 2] source) → void {
    target ⇇ source.transpose()
}

main {
    let tf32[2, 2] source ↤ [1.0, 2.0, 3.0, 4.0]
    mut tf32[2, 2] target ↤ [10.0, 20.0, 30.0, 40.0]
    let tf32[2, 2] alias ← target
    fill(mut target, source)
    target ⇇ source + source
    console.out ⇇ "§\n"(alias.flatten())
}
```

## Classes, Interfaces, Unions & Records

```fab
class Person {
    let string name
    mut signed age = 0
    const string ORIGIN = "Rome"
}

interface Logger {
    fn log(string message) → void
}

union Event {
    Click { signed x signed y },
    Quit
}
```

- Construct with `Type { field ← expr }` or `Type { field ↤ expr [via …] [⊥ …] }`
  (bare `{ field ← expr }` adopts expected class/record or defaults to
  `record<*>`; `_ { … }` requires an expected type `E1371`). Variants use
  `variant Variant { … } ∷ Union` (`Variant(...)` / `Union.Variant(...)` is
  `E1881`).
- **Copy with changes:** `Class { f ← v } from src` duplicates omitted
  collection fields by value; `from` must sit on the closing `}` line; requires
  all instance fields visible (`E1644`/`E1648`).
- **Field modifiers & visibility:** every field carries `let`, `mut`, or
  `const T X = e` (`E0295` bare, `E0320` `static`, `E0305` `ref`, `E1498` store
  to `const`, `E0292` missing `=`). Members are public by default (`W0047` on
  redundant `@ public`); `@ private` is module-scoped (including co-located
  `+++ faber test`), `@ internal` package-scoped (`E1643`–`E1651` violations).
- **Records (`record<k: T, …>`, la `ratio`):** unique labels, order-independent
  identity, exact field types, immutable, nameless display, 1:1 `↦` conversion
  with any `class` having the exact same labels and field types (`E1404` on
  mismatch). Whole-field-list hole is `record<*>` (`E0212` mixed, `E0215` `_`).

## Types, Ownership & Collections

- **Three ownership classes:**
  1. *Scalars, `vector<T, [N]>`, `matrix<T, [R, C]>`* — copy on bind, refuse
     `ref`/`copy`/`own` (`E0739`). *Exact-length text `string[N]` / `ascii[N]`* —
     immutable fixed-length text values (NOT `E1666` bounded buffers): `string[N]`
     widens to `string`, `ascii[1]` widens to `ascii | string`, `ascii[N > 1]`
     widens to `ascii` only (`E0846` to `string`). `s.bytes()` (la `s.octeti()`)
     borrows UTF-8/ASCII storage in O(1) as `ref list<b8>`.
  2. *Bounded buffers* (`list<T, [N]>`, upper-bounded `list<T, [lo … hi]>`,
     `list<b8, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`) — unmarked bind from a
     named place is `E1666`; choose `copy`, `own`, or `ref` (borrows & freezes
     source writes `E1535` and moves `E1537` until last use; `let _ c ← b`
     inherits roots; escape store `E1832`; return `E1539` unless `→ ref T` from
     `ref` param/receiver; closure capture `E1664`/`E1538`).
  3. *Aliasing containers* (`list`, `queue`, `stack`, `heap`, `map`, `ledger`,
     `set`, `tensor`, `sparse`, unbounded-max `list<T, [lo … ∞]>`, `pages[N]`)
     and *`class` instances* — alias on unmarked bind, deep read-only (`E1662`),
     `copy`/`own` for duplicate/move, `ref` re-pointable read-only name
     (`ref`/`mut` admit `T ∪ none`).
- **List length ranges:** `list<T, [lo ‥ hi]>` / `list<T, [lo … hi]>` (trapping
  only; `list<T>` = `[0 … ∞]`, `list<T, [N]>` = `[0 … N]`; finite upper bound
  required in kernels `E0694` and AIR `E1582`). Min `≥ 1` makes `.first()` and
  `.last()` non-optional; `append` past max / removal below min fails on `⇥`
  (`⇇` past max traps). Short fresh literals adopt destination capacity/range
  (`E1238` out-of-range, `E0718`–`E0721` bad bounds).
- **`heap<T[, size N][, via asc|desc]>`:** priority queue (`asc` default,
  `heap<signed> {}` or `mut heap<signed> h ← empty`, `.push()` / `h ⇇ v`,
  `.pop()` / `.peek()` → `T ∪ none`, `.length()`, `.isempty()`; full bounded
  heap fails on `⇥`).
- **Size witnesses:** `const size N = 64` (static) and `let size N ← n` (checked
  write-once run-time natural; negative fails on `⇥`; inline `size n` in tensor
  extents; reads widen safely to read-only `signed`).
- **Width/shape sugar (type position only):** `lu32`, `lb8`..`lb64`,
  `tf32[2, 3]`, `sf32`, `vf32[4]`, `mf32[4, 4]`, `cf32`, `cf64`.
- **Invariance & contracts:** container, tuple, reference, and function type
  arguments are invariant. Contract bounds use `implements` in full
  (`T implements Orderable<T>` from `faber:order`). Nominal intersection `A ∩ B`
  binds tighter than `∪`. `empty` (la `vacua`) is the typed default empty
  collection or all-zero tensor/vector/matrix (`E1302` on unresolved `_` extent).
- **Model A UTF-8 text (`string[N]` / `ascii[N]`), `s.bytes()` & classification:**
  - Exact-length `string[N]` / `ascii[N]` validate Unicode scalar count at
    compile time (`"héll"` has 4 scalars and fits `string[4]`; single-quoted
    `'ok'` is `ascii[2]`). Scalar reads (`s[i]`, `.get(i)`, `.at(i)`) return
    `string[1]` or `ascii[1]`; `.slice(a, b)` is failable (discharged by
    `flow_range` when `0 ≼ a ≼ b ≼ s.length()` is proven) and `s[a ‥ b]` is the
    fatal window preserving the text family.
  - `s.bytes()` (la `s.octeti()`) borrows UTF-8/ASCII storage in O(1) as
    `ref list<b8>` without copying or allocating; keep the receiver alive and
    unmutated while the view is live.
  - `string[1]` / `ascii[1]` expose zero-arg Boolean methods `.digit()`
    (Unicode `Nd`), `.letter()` (`Alphabetic`), `.space()` (`White_Space`),
    `.upper()`, `.lower()`, `.control()` (`Cc`), and `.ascii()` (U+0000–U+007F).
  - `list<string>.join(sep)` joins in linear `O(total_len)` time (`E0820` /
    `E0825` on non-`string` elements or separator).

```fab
import from "faber:console"

main {
    let string[4] word ← "héll"
    let ascii[2] tag ← 'ok'
    let string wide ← word
    ref list<b8> raw ← wide.bytes()
    let string[1] ch ← word[1]
    console.out ⇇ "§ § § §\n"(wide, tag, raw.length(), ch.letter())
}
```

- **Collection reads, search, selection & mutation:**
  - Three reads: `xs[i]` traps; `xs.get(i) → T ∪ none`; `xs.at(i)` fails on `⇥`
    (discharged when `flow_range` proves bounds; delivers exact `IndexFault` /
    `MapFault` variants under those channels). List `.take` / `.take_last` /
    `.drop` fail on negative or past-length counts.
  - `xs.bisect(v)` / `xs.bisect<via upper>(v)` (orderable non-optional elements,
    `E1064`), `xs.position(pred) → signed ∪ none`, `xs.find(pred) → T ∪ none`
    (short-circuits at first match), `xs.extend(ys)` (unbounded `mut list<T>`
    only, `E1135`), `xs.insert(i, v)` (`0 ≤ i ≤ length`), `xs.swap(i, j)`
    (`0 ≤ i, j < length`).
  - `xs.argsort([<via desc>])`, `xs.topk([<via asc>], k)` (runtime `k`,
    clamped above length, negative refused); tensor `.argsort([<via asc|desc>], [axis k])`
    and `.topk<size K[, via asc|desc]>([axis k])` (`0 ≤ K ≤ extent` checked at
    compile time, NaNs last, lower-index tie break, returns `[values, indices]`
    with `tensor<u32, …>` indices).
  - `m.det()` (la `m.determinans()`) returns `f32`/`f64` determinant for square
    2×2, 3×3, or 4×4 matrices (`E1954` otherwise).
  - `xs.sort[<via asc|desc>](key)` sorts in place; `xs.sorted[<via asc|desc>]()`
    returns a keyless copy (`E1220` invalid policy, `E1259` keyed `.sorted(key)`).
- **`atomic<T>`:** `i32` or `u32` only (`E0589`), via `load`/`store`/`exchange`/
  `compare_exchange`.

## Control Flow, Loops, Reductions & Errors

- **Conditionals & loops:** `if`/`elif`/`else`; `then <stmt>` / `∴ expr`;
  `when c then a else b` (single-level); `guard { if c … }`; `for` (`from`,
  `ref`, `range a ‥ b`, `exclusive n`, `inclusive n`, `reverse a ‥ b`, `∞`,
  optional `step k`, `with` lockstep, comma-nested, `at […]`, mutually exclusive
  `while`/`until` before optional `if`, `let`/`mut` or omitted binders,
  `let j ↦ T` conversion tails, loop shape-mutation guard `E1192`).
  - Two-bound `for range a ‥ b` / `a … b` are strictly ascending and empty when
    inverted; `exclusive n` is empty for `n ≤ 0`, `inclusive n` for `n < 0`
    (`inclusive 0` visits `0`). `for reverse a ‥ b [step k]` / `a … b [step k]`
    walks downward from `b - 1` or `b` while `≥ a`. Explicit `step k` evaluates
    once at entry and traps unconditionally if `k ≤ 0`, even on an empty range.
  - `at […]` coordinates bind across nonzero, stepped, and reverse ranges,
    `ref` sources, and unindexed iterables as well as shaped collections,
    composite-key maps, field walks, and spaces; shadowing an active enclosing
    `at` coordinate is refused (`E2032`).
  - Targeted `break at [coords]` / `continue at [coords]` (la
    `rumpe apud [coords]` / `perge apud [coords]`) require `NO_NEWLINE` before
    `at`/`apud` and brackets (never bare `continue at i`). Sequential loop axes
    target individually (`break at [i]`); composite-key maps and `thread lane`
    domains are atomic groups requiring all coordinates in authored order
    (`E2034`). Breaking a `thread lane` is `E0847`; unknown or non-coordinate
    names are `E2033`; crossing a closure, reduction, or outer `thread lane`
    boundary is `E2035`.
  - `for from obj at [name] let v { … }` with one `at` coordinate unrolls over
    immediate non-`const` instance fields at compile time (no field order
    promised).

```fab
import from "faber:console"

main {
    mut list<signed> down ← []

    for reverse 0 … 10 step 4 let n {
        down.append(n)
    }

    let signed acc ← reduce exclusive 5 carry 0 as total let i {
        if i ≡ 3 then stop

        return total + i
    }

    console.out ⇇ "§ §\n"(down, acc)
}
```
- **`switch` & `match`:** `switch` for open values (`case a, b`); `match` for
  closed sets only (`E0870`; `match all` forbids `default` `E1524`/`E1517`;
  `match a with b` multi-subject; text subjects `E0871`; flat patterns `[a, ?, rest t]`,
  `{ f, f as alias, rest r }`).
- **`pass` (`tacet`):** both the explicit no-op statement and the unit value
  literal of `void` (`vacuum`) — usable in `f() ⊥ pass`, `let void u ← pass`,
  and `when c then act() else pass`.
- **Reductions (`reduce via` / `∑ ∏ ∀ ∃` / `reduce … carry`):**
  - Tight source: `reduce via sum from xs + 1` parses as `(reduce …) + 1`;
    parenthesize before `and`. `first` returns `T ∪ none` (predicate runs over
    every element; no `per` or `coalesce`). `per` grouped `max`/`min`/`argmax`/`argmin`
    accept `⁇ each v` / `coalesce each v`. Pure fold bodies (`E0991`/`E0992`).
  - Lockstep `with` heads require a body (`E0231`), one binder per source
    (`E0227`), provably equal extents, and no comma/`per`/`thread` (`E0226`/`E0228`/`E0229`).
  - Carried-state `reduce <head> carry <init> as <c> [let …] { … }` folds any
    `for`-head shape; every path ends in `return <next>` or `stop` (la `siste`);
    carried record fields cannot hold unbounded lists (`E1835`).

```fab
@ public
fn total(tensor<signed, [4]> a, tensor<signed, [4]> b) → signed {
    return reduce via sum from a with b let x with y { return x * y }
}
```

- **Ordered prefix scan:** `scan via <op> [total inclusive|exclusive] from src [at […]] [per key] [order asc|desc] thread lane let v [↦ T] { return v }`
  (`sum`, `product`, `max`, `min`, `all`, `any`, `count`; positional ops and
  exclusive extrema refused).
- **Sort expression:** `sort via asc|desc from xs [let r ∴ [r.a, [r.b]]]`
  (stable new list, recursive lexicographic tuple keys; bind before `for`,
  `E0403`).
- **`do` blocks & error handling:**
  - `do { … } catch err { … }` collects distinct thrown error types into a
    matchable union.
  - `trap { … }` (la `capta`) reifies the error channel as `Success ∪ Errors`.
  - Five built-in prelude fault unions: `ConversionFault`, `IndexFault`,
    `MapFault`, `RangeFault`, `ArithmeticFault`.
  - `require cond throw err` / `reject cond throw err` require `⇥ E` (`E0889`);
    `throw val if cond` / `panic val if cond` are same-line guards; `assert` is
    fatal.
  - Runtime/discipline modifiers on `do`: at most one runtime modifier (`batch`
    [legacy `all`], `device`, `eligible` [la `idonea`]) plus each of `pure`,
    `readonly`, `static` once in any order (`E0363`). `do eligible` grants
    placement permission to proved-eligible callees during execution (normal
    `do` fault timing; not captured by closures). `do device` checks device
    residency (no host effects/alloc `E0688`, direct lane loop `E0690`, nested
    region `E0622`, host read of device value `E0689`).
  - Declared `@ conversion` error-conversion seam rules live in
    [`references/operators.md#error-conversion-seam-law`](operators.md#error-conversion-seam-law).

```fab
import from "faber:console"

fn check_read(list<signed> xs, signed i) → signed ⇥ IndexFault {
    return xs.at(i)
}

main {
    do {
        let signed v ← check_read([10, 20], 5)
        console.out ⇇ "§\n"(v)
    }
    catch err {
        match err {
            case IndexFault.ListIndexOutOfBounds then console.out ⇇ "oob\n"
            default then console.out ⇇ "other\n"
        }
    }
}
```

## Async, Streams & Capability Routes

- **Async & streams:** postfix postures `async` (`fiet`), `generator` (`fiunt`),
  `stream` (`flumen`) after params (annotation above declaration is
  `E0297`/`E0293`). `let`/`mut T x ↢ fut`, `let`/`mut T x ← await fut`,
  `return await fut`, `yield await fut` (`stream` only), statement `await fut`
  (never a nested expression `E1850`; requires async body `E0833` and promise
  `E0834`). Async test hooks: `async_setup`/`setup async`, `async_teardown`/
  `teardown async`, `test "name" async`.
- **Capability routes (`answer` / `call` / `open`):**
  - **Declare:** `answer '<route>' (params) [modifiers] [posture] → R [⇥ E] { … }`
    (la `responsum`) declares a top-level Faber-served route handler without
    naming a function. Adding postfix `external` (la `externa`) declares a
    bodiless host-fulfilled contract (`E1958` if `external` has a body; `E1960`
    if an overriding handler mismatches the external signature).
  - **Scoping:** every route literal (`ascii`) must be fully qualified
    `'@owner/pkg:op'` or bind its prefix in `[routes]` in `faber.toml` or file
    `+++ toml` frontmatter (`E1959` on undeclared prefix).
  - **Direct reply (`call`, la `ad`):** `call '<route>' [(arg)]` invokes a
    declared non-generator route directly for its reply `R` (supports `⊥`
    fallback including `⊥ pass` for `void`, and statement position); refuses
    `generator` routes (`E1963`). Undeclared raw host routes materialize via
    `call 'mod:op' (args) ↦ T`. Built-in kernel routes use
    `faber:<family>/<op>`, for example `faber:http/listen`.
  - **Streaming channels (`open`, la `aperi`):** `open '<route>' [(arg)]`
    (contextual before `'…'`) returns a `channel<O, R>` (la `sermo`; bare
    `channel` = `channel<value, value>`) handle for `generator` routes or
    directional views (`s.send<T>()`, `s.receive<T>()`, `.finish()`, `.get()`,
    `.drain()`, `.iterator()`, `frame`, `status`).

```fab
import from "faber:console"

answer '@demo/math:double' (signed n) → signed {
    return n * 2
}

answer '@demo/host:ping' () external → void ⇥ string

answer '@demo/num:upto' (signed limit) generator → signed {
    for inclusive limit let i {
        yield i
    }
}

main {
    let signed doubled ← call '@demo/math:double' (21)
    let channel<signed, signed> ch ← open '@demo/num:upto' (2)
    let list<signed> items ← ch ↦ list<signed>
    console.out ⇇ "§ §\n"(doubled, items.length())
}
```

## Literals, Format (`¶`), Regex & Intrinsics

- **Literals:** `"…"` / `«…»` (`string`, `↵` = LF; mixed plain `§` and numbered
  `§0` warns `W0056`; `format("§", x)` desugaring), `'…'` (`ascii`),
  `|de ad be ef|` (`list<b8>`), `` `…` `` (`Forma` template), `[ … ]` (list),
  `{ "k": const }` (`json`), `∞` / `NaN` (contextual float literals; rejected in
  integer context).
- **Regex:** `"pat" ↦ regex` (dynamic, failable) or inline `regex /pat/` /
  `_ /pat/` (checked at `faber check`, infallible; single-token lookbehind with
  no newline/comment between `regex`/`_` and `/`; escape `/` as `\/` even in
  `[\/]`; inline flags `(?i)`).
- **Display format (`¶`):** `val ¶ "spec"` renders to `string` (no chaining
  `E0401`, literal spec; integer `d`/`x`/`X`/`b`/`o`, width/align/zero-pad,
  radix rejects precision).
### Math Prefix Words

`MATH_PREFIX_KEYS` (`crates/radix-lexer/src/lib.rs`) is the closed set of 17
untranslated unary math words (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
`sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp`, `ln`, `abs`,
`sigmoid`, `rsqrt`). `word x` is identical to `x.word()` and binds like unary
`-` and radicals (`sin x * y` is `(sin x) * y`; `sin(x * y)` takes the grouped
operand). A word acts as a prefix only in a unary slot when the next same-line
token starts an operand (name, number, `π`, `(`, radical, or rounding opener);
spacing before `(` never changes meaning, whereas a `(` on the next line is not
an operand. Never reserved: a same-named binding works as an operand, refuses
prefix form with `E0504` (reach the builtin via `x.sin()`), and `cos -x` is
`E1831` (write `cos(-x)` or `cos - x`). Exemplars:
`corpus/reference/operator-group/math-word/`.

### Extended Math, Text & DL Intrinsics

- **Float / shaped math:** `.exp2()`, `.expm1()`, `.log2()`, `.log10()`,
  `.log1p()` (float scalars, tensors, vectors, matrices); scalar float
  `.sincos()` returning `[sin, cos]` pair; `.fma(b, c)` (single IEEE rounding,
  lowers to KIR `Expr::Fma`, fails closed on targets without guaranteed fusion),
  `.ldexp(k)` (single-rounded `x * 2^k`), `.lerp(b, t)`, `y.atan2(x)`,
  `y.hypot(x)` (elementwise on equal-shape float tensors, no broadcasting).
- **Text:** `s.bytes()` (`ref list<b8>` O(1) borrow), `s.escape()` (la
  `s.munita()`, escapes regex metacharacters), `s.find(needle[, offset])`,
  `list<string>.join(sep)`.
- **Tensor DL intrinsics:**
  - `x.softmax[<via full | causal>]()` — row softmax (default `full`).
  - `x.rope<size D[, via interleaved | half]>(pos, freqs)` — rotary position
    embedding (default `interleaved`; compile-time `size D`).
  - `q.attention[<via full | causal>](k, v, scale)` — batched scaled
    dot-product attention (default `full`; 3-arg uncached; 5-arg cached form
    checked/reserved).
  - `x.rms_norm(axis k, eps, weight)` — RMS normalization along static axis.
  - `x.layer_norm(axis k, eps[, weight[, bias]])` — layer normalization along
    static axis.
  - `x.logsumexp(axis k)` — stable axis log-sum-exp on static-shape `f32`
    tensors (backward weights axis softmax by reduced cotangent).
  - `x.sum(axis k)` / `x.mean([axis k])` — axis reductions (`mean` on empty is
    `NaN`).

## Kernels, Stencil Views & Annotations

### Kernel Declarations

```fab
@ public
kernel scale(f32 x) → f32 {
    return x * 2.0
}
```

- Head `kernel name<T>(params) [relaxed|unsafe] [→ ret] [⇥ err] { … }` (la
  `nucleum`, tiers `laxus`/`intutus`; contextual before declaration shape;
  duplicate tier `E0345`, unknown tier `E0354`, tier on non-kernel `E0352`,
  retired `fragment` mode `E0350`). Constrained generics (`<float F>`,
  `<signed I>`, `<unsigned U>`, `<bits B>`) lower through kernel
  monomorphization.
- Graphics stages are library-defined contracts (`@ annotation { target = fn } class Vertex {}`,
  `@ annotation { target = field } class Position {}`, bound via `[annotations]`
  in library manifests; unbound `@ vertex` is `E1451`).
- Record-shaped `@ faber backward` gradients default to floating tensor leaves
  (`sparse` leaves `E0470`; device record gradient ABI `E1750`; kernel `class`
  params flatten per tensor buffer and pack scalars/vectors into uniform bytes).

### Stencil Neighbor Views

Bind shifted edge-policy views before the lane loop and read each view at the
lane's coordinate (`shift(offset).edge<via wrap>()` for periodic fields,
`edge<via clamp>()` / `edge<via reflect>()` for clamped/reflected edges). Never
call `.materialize()` just to read neighbors.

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

For open-edge numerical ghosts, pair `edge<via clamp>()` with coordinate guards
rather than materializing a halo (see
`corpus/device/a2-flood-stencil/src/kernels.fab`):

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
```

### Annotations, Directives, CLI & Schemas

- **`@ faber` directive family** (locale-sealed directive words `E0411`; legacy
  `@ radix` emits `I0010`):
  - `@ faber lane "air" | "mir" | "hir-direct"`
  - `@ faber allow|warn|deny(<code-or-group>, …)`
  - `@ faber deprecated ["since" ["note"]]` / `{ since = "…", note = "…" }`
  - `@ faber kernel { suffix = "<ascii>" }` (unlocalized, valid only on `kernel` declarations; appends `_{suffix}` to emitted device entry symbols)
  - `@ faber backward "…"`, `@ faber contract "…"`, `@ faber type T in …`
- **Other annotations:** visibility (`@ public`, `@ private`, `@ internal`),
  contracts (`@ annotation { target = fn | field }`, `@ Contract { … }`,
  `@ json`, `@ shared`, `@ conversion`), availability (`@ unstable [TARGET] ["reason"]`
  enabling bodiless `fn`/method stubs; use is `E1439`/`E1440`), CLI framework
  (`@ cli`, `@ command`, `@ option`, `@ operand`, `@ description`, `@ version`,
  `@ alias`, `@ global`, `@ args`; `corpus/reference/annotation/cli/cli.fab`).
- **Unbraced vs braced parsing:** bare markers (`@ public`, `@ conversion`,
  etc.) require a raw newline before the next token; unbraced payload
  annotations stop at newline, `@`, `{`, or a declaration-start keyword.
- **Test modifiers (not `@` annotations):** `test "name" skip "why" | only | tag "x" | timeout N | bench | repeat N | flaky N | todo "why" | expect_failure | async { … }`.
- **Relational schemas:** `schema S { column signed id }` permits one inline
  column on the header line; no commas; two `column` entries on one line is
  `E1671`.

## Lexer Newline Guards, Comments & Formatting Style Modes

### Newline Boundaries & Punctuation

- **Comments:** `#` sits on its own line or after a complete statement or `{`
  (`E0085` inside an unfinished expression); `//` and `/* */` are not comments.
- **Commas:** required between list/argument/param items and forbidden trailing
  (`E0175`); declaration blocks (`class`, `interface`, `union` fields, `schema`
  columns) take no commas.
- **Newline-sensitive continuations:** newlines are not general trivia. The
  parser enforces same-line guards on: `return` / `return thread` /
  `return await` payload; `yield await`; guarded `throw`/`panic … if cond`;
  `assert` message; `from` extraction and construction `from src` suffixes;
  `via <hint>`; dotless `?field`/`!field`; math prefix words; `regex /pat/` /
  `_ /pat/`; compact `∴ expr`; unbraced `@` annotations and `@ option … type T`;
  inline `schema` `column`. Continuing a postfix delimiter on a new line without
  deeper indentation warns `W0069`.

### Formatting Style Modes

`faber format` accepts `--preserve` (default), `--common`, `--canonical`, and
`--compact` (mutually exclusive; override `[format] style` in `faber.toml`),
plus `--width N` (`[format] width = N`; unwrapped when omitted):

- **`preserve`:** layout and vertical rhythm only — keeps authored spellings,
  glyphs, comments, and block shapes; packs bare class/enum/union/interface
  members tightly; keeps `else`/`elif`/`catch` uncuddled.
- **`--common`:** idiomatic middle-ground for libraries and packages — expanded
  containers (`list<b8>`, `tensor<f32, [4, 2]>`, `complex<f32>`) with bare
  scalar widths (`u8`, `f32`, `b8`, `d64`), bare valueless markers (`@ public`,
  `@ shared`), braced value annotations, same-line `{}` empty blocks, inline
  comments kept inline, `"…"(x)` template sugar, `then <stmt>` on simple
  single-line `if`/`guard` exits and `case` arms, braced functions and
  multi-branch `if`/`elif`/`else`, `∴ expr` on expression closures and
  single-return reductions, `↑`/`↓`, shared glyphs (`√`, `⌊⌋`, `⊔`/`⊓`, `⊺`,
  `⊂`/`⊏`, `∑`/`∏`, `↤`, `«…»`, `kernel`), author-preserved await and math
  prefix forms.
- **`--canonical`:** completely whitespace-irrelevant explicit form — braced
  `{}` on empty markers (`@ public {}`), end-of-line comments promoted above
  owning constructs, always-braced bodies with explicit `pass`, method-form
  math (`x.sin()`), expanded container types + short scalar widths, explicit
  `← await`.
- **`--compact`:** maximum shorthand sugar — bare markers, inline comments,
  same-line `{}`, compact `∴`/`then` single-statement/single-return bodies,
  fused type sugar (`tf32[4, 2]`, `vf32[4]`, `lb8`, `cf32`), unshadowed prefix
  math (`sin x`), shorthand await (`↢`), integer `↑`/`↓`.

## Active Lint Reference

| Code | Scope / Trigger |
| --- | --- |
| `W0039` | Unbounded `string` scalar indexing (walks UTF-8, traps on non-ASCII) |
| `W0046` | Nesting-weighted cognitive complexity above budget (default `12`, `[check] complexity-budget`, `0` disables) |
| `W0055` | Escaped `\"` inside `"…"` (use `«…»`) |
| `W0059` | Retired import binding syntax |
| `W0064` | Deprecated I/O keyword (`print`/`write`/`warn`/`debug`/`read line`) |
| `W0065` | Redundant `≅` on already-matching operand types (use `≡`) |
| `W0066` | Discarded expression statement with no effect |
| `W0067` | Visually confusable identifier in the same scope |
| `W0068` | Bare `<float>`/`<signed>` generic parameter without parameter name |
| `W0069` | Postfix delimiter on a new line without deeper indentation |
| `W0070` | File header comment exceeds line budget (default `10`, `[check] header-comment-budget`) |
| `W0071` | License text in comments instead of `+++ license <type>` |
| `W0072` | Unit-step `for ∞` counter loop over a known range |
| `W0073` | Repeated equality/inequality checks against one value (use `∈`/`∉`) |

## Validation Discipline

When verifying whether a construct is legal:

1. Quote the production from `grammar/sources/source.fg`, not from memory.
2. Confirm with a same-locale exemplar under `corpus/reference/`.
3. Probe directly with `faber check <file>` (or `faber debug parse <file>` /
   `faber debug lex <file>` for syntax/tokens) and `faber explain <CODE>` for
   any diagnostic.
4. Check backend and device admission with `faber check --device cpu|metal|cuda`
   and `faber targets` rather than extrapolating target coverage.
