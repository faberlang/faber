# Canonical Faber — Pattern Library

Prescriptive good/bad style pairs walked by the canonical review pass in
`idioms.md`. Every entry here **compiles today** — compiler-rejected forms
(`name: T`, `T?`, `norma/json`, bare class fields, module `let`, `@ externa`,
etc.) are compile findings owned by `SKILL.md`, not style entries.

Examples use `en`; render replacements in the reviewed file's locale. Every
`fab` fence passes `faber check` (and `faber test` when carrying `+++ faber
test`); `text` fences show ✗/✓ pairs or fragments.

---

## Universal Index

| id | severity | claim |
| --- | --- | --- |
| `console-out-sink-over-print` | canon-violation | default output is `console.out ⇇ "§\n"(x)` (raw, traps); `console.print` is failable (`⇥ fault.IoFault`); bare `print` is deprecated (`W0064`) |
| `unsigned-non-negative-domains` | non-preferred | use `unsigned` for non-negative counts/sizes/indices instead of `signed` + `≥ 0` re-checks |
| `bytes-zero-copy-view` | non-preferred | inspect UTF-8/ASCII bytes via O(1) `s.bytes()` (`ref list<b8>`), not byte-copying loops |
| `pass-void-fallback` | non-preferred | discard failable `void` failures with `⊥ pass` and spell unit `void` as `pass` |
| `arena-scratch-functions` | non-preferred | mark loop-called scratch-heavy sync helpers `arena` for pooled child-arena resets |
| `guillemet-raw-quotes` | non-preferred | strings containing `"` use `«…»` instead of `\"` escapes (`W0055`) |
| `membership-in-operator` | non-preferred | repeated `≡`/`≢` chains against one value use `x ∈ […]`/`x ∉ […]` (`W0073`) |
| `reverse-descending-range` | canon-violation | walk intervals downward with `for reverse a ‥ b` / `for reverse a … b` (two-bound `for range` is strictly ascending) |
| `complexity-budget-split` | non-preferred | stay within `W0046` cognitive complexity (budget 12) via depth-0 early-exit guards and focused helpers |
| `test-colocation-faber-test` | non-preferred | co-locate tests under `+++ faber test` (`faber test`); use `.proba` only for large separate package suites |
| `guard-early-return` | non-preferred | standalone early-exit guards use `if c then return x` (`--common`); reserve `∴ expr` for expression closures & single-return reductions |
| `conversion-directed-assign` | non-preferred | use `place ↤ value` when the destination already states the target type |
| `stroustrup-braces` | non-preferred | opening brace on same line, 4-space indent, one statement per line (`--common`) |
| `naming-case-regime` | non-preferred | `snake_case` functions/fields, `PascalCase` types, `SCREAMING_SNAKE` constants; no `_` prefix (`W0049`) |
| `anonymous-object-literal` | non-preferred | construct via `Type { f ← v }`, `_ { f ← v }`, or bare `{ f ← v }`; quoted-key `{ "k": v }` is JSON |
| `optional-slot-sponte` | non-preferred | omittable `class` fields use `optional`; omittable params use `T ∪ none x coalesce null` |
| `typed-error-union` | non-preferred | public operations with distinct failures return `T ⇥ XError` over a `union` (`@ shared string message`) |
| `failure-posture-selection` | non-preferred | absence → `T ∪ none`; distinct failure identities → typed `union` on `⇥`; one channel per op |
| `null-guard-narrowed-use` | non-preferred | after `if x ⊨ none then return …` on an immutable binding, use `x` plainly without `!` |
| `guard-rebind-over-rebuild` | non-preferred | bind nullable fields/call results to a `let` once before guarding instead of `!` chains |
| `cape-narrowest-scope` | non-preferred | attach `catch` to the narrowest recoverable block, not one whole-function wrapper |
| `switch-for-equality-dispatch` | non-preferred | single-discriminant literal equality ladders use `switch`/`case`/`default` |
| `unary-minus-not-zero-subtraction` | non-preferred | negate with unary `-x`, never `0 - x` or `0.0 - x` |
| `true-division-glyph` | non-preferred | `/` is integer floor division; real quotients use `÷` |
| `range-loop-over-open-while` | non-preferred | known-span counter loops use `for exclusive n` / `for range a ‥ b` (`W0072`) |
| `two-collection-bound-hoist` | non-preferred | hoist `a.length() ⊓ b.length()` once and walk one range instead of compound `while` |
| `text-replace-over-char-loop` | non-preferred | use `.replace()`, `.starts_with()`, `.ends_with()`, `.slice()` instead of per-scalar rebuilds |
| `window-copy-over-direct-index` | non-preferred | index a list carrier directly in hot loops instead of slicing copied list windows per iteration |
| `range-reduction-over-accumulator` | non-preferred | folds over ranges use `reduce via <op> from a ‥ b` (or `reverse`), not a `mut` accumulator |
| `tensor-extremum-over-hand-loop` | non-preferred | tensor extrema use `reduce via max/min from`; best-index scans use `.argmax()`/`.argmin()` |
| `infix-extrema-over-hand-rolled-max` | non-preferred | pairwise/elementwise extrema and clamps use `⊔`/`⊓`, not manual `if` branches |
| `tensor-glyph-operators` | non-preferred | tensor/vector math uses `+ - ⋅ ⊗ ⊙ ⊘ ×` instead of method twins |
| `tensor-glyph-transpose` | preferred | transpose rank ≥ 2 matrices/tensors with postfix `⊺`, not `.transpose()` |
| `tensor-glyph-device-form` | preferred | kernel bodies use the same tensor glyphs (`out ⇇ a ⋅ b`), lowering to tiled/GEMV plans |
| `dimensional-types-when-fixed` | non-preferred | fixed-shape numerics use `vf32[N]`/`tf32[…]`; capacity contracts use `list<T, [N]>` (immutable `string[N]`/`ascii[N]` are not `E1666` buffers) |
| `numeric-type-sugar-by-context` | non-preferred | bare scalar widths everywhere; collection sugar (`tf32`, `lf32`, `lb8`) in numeric-primary modules |
| `endian-conversion-not-manual-packing` | non-preferred | binary payloads use `list<b8>` + `via le\|be`, never hand-rolled bit-shift packing |
| `promoted-equality-over-width-blind-eq` | non-preferred | compare compatible widths losslessly with `≅`/`≇`; use `≡` when types match (`W0065`) |
| `exact-list-equality-through-cast` | non-preferred | compare unbounded lists to literals with `≅`, or cast `[…] ↦ list<T>` for strict `≡` |
| `equality-ladder-tier-choice` | non-preferred | choose strict `≡`, promoted-exact `≅`, or fuzzy `≈` by intent |
| `redundant-ascription` | non-preferred | omit `∷ T` when the destination auto-converts (keep `∷` in `≡` width checks & untyped slots) |
| `generics-when-shape-allows` | non-preferred | parameterize shared algorithms/shapes with `<T>` instead of duplicating per type |
| `locale-pin-at-manifest` | non-preferred | pin package locale once in `faber.toml [locale]`; per-file `+++ toml` only to deviate |
| `leaf-module-imports` | non-preferred | import leaf modules with bare `import from "…"` or `let alias` (never retired `as` form `W0059`) |
| `file-header-charter` | non-preferred | keep `#` charters ≤ 10 lines (`W0070`); move prose to `+++ latex explain` & licenses to `+++ license` (`W0071`) |
| `interpolation-slots` | non-preferred | slotted strings use `"… § …"(args)`; `+` only for slot-free concatenation |
| `named-template-holes` | non-preferred | name multi-hole templates `"§{k}"(k: v)`; keep single trivial holes anonymous `§` |
| `type-holes-no-duplication` | non-preferred | state binding type on one side only (`let _ x ← T { … }` or `let list<T> xs ← empty`); `?` discards names |
| `labeled-tuple-elements` | non-preferred | label role-bearing tuple slots (`tuple<gx: f32, gw: f32>`) and read by label |
| `field-over-trivial-getter` | non-preferred | read stored public fields directly (`m.loss`) instead of zero-arg passthrough getters |

*(Domain-specific ML/graphics/device patterns — `kernel-region-split`, `structure-over-scalar-fanout`, `section-banner-gates`, `greek-paper-identifiers` — sit in the final section.)*

---

## Modern Core Patterns

### console-out-sink-over-print

**Default output uses bare `import from "norma:console"` + `console.out ⇇ "§\n"(x)` (raw, traps on failure, no `⇥`). Use `console.print("…")` (`\n`, `⇥ fault.IoFault`) or `console.out.sink("…")` (raw, `⇥ fault.IoFault`) when handling I/O errors explicitly; never write deprecated bare `print` (`W0064`).**

canon-violation · Evidence: `native/norma/src/console.fab`, `W0064`, `W0066`

```fab
import from "norma:console"
import from "norma:fault"

fn log_count(unsigned n) → void {
    console.out ⇇ "count=§\n"(n)
}

fn write_checked(string msg) → void ⇥ fault.IoFault {
    console.print(msg)
}

main {
    log_count(3)
    write_checked("hello")
    console.err ⇇ "done\n"
}
```

### unsigned-non-negative-domains

**Use `unsigned` for counts, sizes, and indices that cannot be negative instead of `signed` with repeated `≥ 0` checks.**

non-preferred · Evidence: `SKILL.md`, `references/performance.md` §4 (`unsigned` drops negative-domain checks without C wrapping)

```fab
@ public
fn total_bytes(unsigned blocks, unsigned block_size) → unsigned {
    return blocks * block_size
}
```

### bytes-zero-copy-view

**Inspect UTF-8/ASCII bytes via `s.bytes()` (O(1) `ref list<b8>` borrow) rather than byte-copying loops.**

non-preferred · Evidence: `SKILL.md`, `references/performance.md` §5

```fab
import from "norma:console"

fn first_byte(string s) → b8 ∪ none {
    ref list<b8> raw ← s.bytes()
    return raw.get(0)
}

main {
    console.out ⇇ "§\n"(first_byte("abc"))
}
```

### pass-void-fallback

**Discard failable `void` failures with `⊥ pass` and spell the `void` unit literal `pass` instead of empty `do`/`catch` blocks.**

non-preferred · Evidence: `SKILL.md` (`pass` / la `tacet`)

```fab
fn notify(bool ok) → void ⇥ string {
    if ¬ ok then throw "failed"
}

main {
    notify(false) ⊥ pass
}
```

### arena-scratch-functions

**Mark loop-called scratch-heavy synchronous helpers `arena` so temporary allocations reset in a pooled child arena on return.**

non-preferred · Evidence: `corpus/reference/modifier/arena/arena.fab`, `docs/design/allocation-and-memory-lifecycle.md`

```fab
@ public
fn checksum_round(signed seed) pure arena → signed {
    mut list<signed> scratch ← []

    for exclusive 8 let i {
        scratch.append(seed + i)
    }

    return scratch[0] + scratch[7]
}
```

### guillemet-raw-quotes

**Strings containing literal `"` use guillemets `«…»` instead of `\"` escapes (`W0055`).**

non-preferred · Evidence: `W0055`, `SKILL.md`

```text
# ✗ unnecessary quote escapes (W0055)
let string msg ← "she said \"hello\""

# ✓ raw guillemets (also support § holes and nest by depth)
let string msg ← «she said "hello"»
```

### membership-in-operator

**Replace repeated `≡`/`≢` chains against the same value with `∈`/`∉` (`W0073`).**

non-preferred · Evidence: `W0073` (`crates/radix-semantic/src/passes/prefer_membership.rs`)

```fab
@ public
fn is_privileged(string role) → bool {
    return role ∈ ["admin", "owner", "editor"]
}
```

### reverse-descending-range

**Walk intervals downward with `for reverse a ‥ b` / `for reverse a … b` (and `reduce via … reverse`). Two-bound `for range` is strictly ascending and silently empty when `start > end`.**

canon-violation · Evidence: `SKILL.md`, `grammar/sources/source.fg`

```fab
import from "norma:console"

main {
    mut list<signed> out ← empty

    # yields 10, 6, 2 (`for range 10 ‥ 0 step 4` is silently empty)
    for reverse 0 … 10 step 4 let n {
        out.append(n)
    }

    console.out ⇇ "§\n"(out)
}
```

### complexity-budget-split

**Stay within the `W0046` cognitive-complexity budget (default 12) via depth-0 early-exit guards (cost 0) and cohesive helpers.**

non-preferred · Evidence: `W0046` (`crates/radix-semantic/src/passes/complexity.rs`), `AGENTS.md`

```text
# ✗ nested pyramids multiply nesting penalties
fn score(signed ∪ none a, signed ∪ none b) → signed {
    if a ⊭ none { if b ⊭ none { if a ≻ 0 { return a + b } } }
    return 0
}

# ✓ depth-0 early-exit guards cost 0 points
fn score(signed ∪ none a, signed ∪ none b) → signed {
    if a ⊨ none then return 0
    if b ⊨ none then return 0
    if a ≼ 0 then return 0
    return a + b
}
```

### test-colocation-faber-test

**Co-locate tests inside the file under `+++ faber test` (`faber test`); use separate `.proba` files only when splitting large package suites.**

non-preferred · Evidence: `AGENTS.md` (Scripts & Faber-Native Tests)

```fab
+++ toml
locale = "en"

+++ faber
@ public
fn add(signed a, signed b) → signed {
    return a + b
}

+++ faber test
describe "add" {
    test "is commutative" {
        assert add(2, 3) ≡ add(3, 2)
    }
}
```

---

## Control Flow, Style & Error Handling

### guard-early-return

**In `--common` style, standalone simple early-exit guards use `if c then return x` (or `if stop then return` for void). Reserve `∴ expr` for expression closures and single-return reductions.**

non-preferred · Evidence: `idioms.md` §2, `faber format --common`

```fab
@ public
fn classify(signed x) → string {
    if x ≺ 0 then return "negative"

    return "non-negative"
}

@ public
fn doubled(list<signed> xs) → list<signed> {
    return xs.map(fn (signed x) ∴ x * 2)
}
```

### conversion-directed-assign

**When the destination already fixes the target type, write `place ↤ value [via …] [⊥ default]` instead of `← value ↦ T`.**

non-preferred · Evidence: `corpus/reference/operator-group/conversion-assign/conversio-assign.fab` (`↤` is right-associative; `⊥` binds to the nearest `↤`; `let _` refuses `↤`, `E0268`)

```fab
import from "norma:console"

main {
    let signed total ↤ "7"
    let tensor<f32, [4]> weights ↤ [1.0, 1.5, 2.0, -3.0]
    let list<b8> raw ↤ weights via le
    mut signed count ← 0
    count ↤ "x" ⊥ 0
    console.out ⇇ "§ § §\n"(total, raw.length(), count)
}
```

### stroustrup-braces

**Opening brace sits on the same line; 4-space indent; one statement per line.**

non-preferred · Evidence: `faber format --common`

```text
# ✗ Allman brace on its own line       # ✓ Stroustrup same-line brace
fn greet(string name) → string         fn greet(string name) → string {
{                                          return name
    return name                        }
}
```

### naming-case-regime

**`snake_case` functions/locals/fields, `PascalCase` types/unions/variants, `SCREAMING_SNAKE` module constants. Never prefix private helpers with `_` (`W0049`) — unmarked declarations are already module-private.**

non-preferred · Evidence: `W0049`, `native/norma/src/text.fab` (Norma uses English canonical `snake_case`)

```text
# ✗ camelCase and `_`-prefixed helper (W0049)
fn _buildMesh() → quad_mesh { … }

# ✓ idiomatic naming; module-private by default
fn build_mesh() → QuadMesh { … }
```

### anonymous-object-literal

**Construct records/classes via `Type { f ← v }`, `_ { f ← v }` (destination-typed), or bare `{ f ← v }` into a typed cell. Quoted-key `{ "k": v }` is JSON.**

non-preferred · Evidence: `corpus/reference/keyword/genus/inferred-constructor.fab`, `corpus/reference/type/json/json.fab`

```fab
import from "norma:console"

class Config {
    let signed count
}

main {
    let Config explicit ← Config { count ← 2 }
    let Config inferred ← _ { count ← 2 }
    let Config bare ← { count ← 2 }
    let json doc ← { "count": 2 }
    console.out ⇇ "§ § § §\n"(explicit.count, inferred.count, bare.count, doc)
}
```

### optional-slot-sponte

**Omittable `class` fields use `optional` (not `∪ none`, which still requires the field in literals, `E0536`). Omittable params use `T ∪ none x coalesce null` (`optional` on params is `E1889`).**

non-preferred · Evidence: `corpus/reference/keyword/sponte/sponte.fab`

```fab
@ public
class Query {
    let string name
    let signed limit optional
}

@ public
fn paginate(signed page coalesce 1) → signed {
    return page
}
```

### typed-error-union

**Public operations with distinct failure modes return `T ⇥ XError` over a `union` (`@ shared string message`) and guard invariants with `require`/`reject … throw variant`, rather than bare string throws.**

non-preferred · Evidence: `corpus/reference/annotation/commune/commune.fab`, `corpus/reference/keyword/requirit/requirit.fab`

```fab
@ public
union ShapeError {
    @ shared
    string message

    EmptyShape
}

@ public
fn numel(list<signed> dims) → signed ⇥ ShapeError {
    require dims.length() ≻ 0 throw variant EmptyShape { message ← "empty shape" }
    return dims.length()
}
```

### failure-posture-selection

**Absence → `T ∪ none`; distinct failure identities → typed `union` on `⇥`; one channel per operation.**

non-preferred · Evidence: `idioms.md` §3

```text
# ✗ absence modeled as an error          # ✓ absence returns optional union
fn first(list<signed> xs) → signed ⇥ E   fn first(list<signed> xs) → signed ∪ none {
                                             if xs.length() ≡ 0 then return null
                                             return xs[0]
                                         }
```

### null-guard-narrowed-use

**After `if x ⊨ none then return …` on an immutable binding, use `x` directly — the guard narrows the continuation, so `!` is redundant noise.**

non-preferred · Evidence: `crates/radix-semantic/src/passes/typecheck/control.rs`, `corpus/reference/operator-group/bang-dot/nonnulla.fab`

```text
# ✗ redundant `!` after guard            # ✓ narrowed continuation
if q ⊨ none then return null             if q ⊨ none then return null
return q!width * q!height                return q.width * q.height
```

### guard-rebind-over-rebuild

**Narrowing is binding-scoped (a field place like `self.geom` does not narrow). Bind nullable fields or call results to a `let` once, guard it, and use it plainly — never chain `!` or add unreachable `coalesce`.**

non-preferred · Evidence: extends `null-guard-narrowed-use`

```text
# ✗ field place doesn't narrow           # ✓ bind once, guard, use plainly
if self.geom ⊨ none then return null     let _ geom ← self.geom
return self.geom!w * self.geom!h         if geom ⊨ none then return null
                                         return geom.w * geom.h
```

### cape-narrowest-scope

**Attach `catch` to the narrowest recoverable block (`if`/`elif`/`else`, `for`, `switch`, or small `do`), not one whole-function wrapper.**

non-preferred · Evidence: `corpus/reference/keyword/cape/cape.fab`, `grammar/sources/source.fg`

```text
# ✓ recover per failing branch instead of one blanket `do/catch`
if x ≺ 0 { step_a(x) } catch e { return "bad input: §"(e) }
else { step_b(x) } catch e { return "process failed: §"(e) }
```

### switch-for-equality-dispatch

**Single-discriminant literal equality ladders use `switch`/`case`/`default` (la `elige`/`casu`/`ceterum`). Keep `if` for ranges/multi-field tests and `match` for closed unions/enums.**

non-preferred · Evidence: `corpus/reference/keyword/elige/`

```fab
@ public
fn choose(signed code) → signed ∪ none {
    switch code {
        case 1 then return 10
        case 2 then return 20
        default then return null
    }
}
```

### unary-minus-not-zero-subtraction

**Negate with unary `-x`, never `0 - x` or `0.0 - x`.**

non-preferred · Evidence: `corpus/reference/keyword/custodi/custodi.fab`

```fab
import from "norma:console"

main {
    let f32 width ← 4.0
    let f32 half ← -(width * 0.5)
    console.out ⇇ "§\n"(half)
}
```

### true-division-glyph

**Integer `/` floors (`-7 / 2 ≡ -4`) and `%` takes the divisor's sign; real quotients use `÷` (`7 ÷ 2 ≡ 3.5`), never `/` into a float (`E0904`).**

non-preferred · Evidence: `grammar/sources/source.fg`

```fab
import from "norma:console"

main {
    let f64 avg ← 7 ÷ 2
    let signed pages ← 7 / 3
    console.out ⇇ "§ §\n"(avg, pages)
}
```

---

## Loops, Collections & Tensor Idioms

### range-loop-over-open-while

**Known-span counter loops use `for exclusive n`, `for inclusive n`, or `for range a ‥ b [step k]` (`W0072`), reserving `for ∞ while` for data-dependent strides or open termination.**

non-preferred · Evidence: `W0072`, `corpus/reference/operator-group/itera/range-runtime-step.fab`

```fab
@ public
fn sum_step(list<signed> values) → signed {
    mut signed out ← 0

    for exclusive values.length() step 3 let i {
        out ← out + values[i]
    }

    return out
}
```

### two-collection-bound-hoist

**Hoist `a.length() ⊓ b.length()` once and walk one `for exclusive` range instead of repeating two bounds in `for ∞ while`.**

non-preferred · Evidence: `idioms.md` §4, `range-loop-over-open-while`

```text
# ✓ hoist shared bound once
let signed bound ← a.length() ⊓ b.length()
for exclusive bound let i {
    if a[i] ≢ b[i] then return i
}
```

### text-replace-over-char-loop

**Use `.replace()`, `.starts_with()`, `.ends_with()`, and `.slice()` instead of scanning scalar-by-scalar to rebuild text.**

non-preferred · Evidence: `native/norma/src/emitter.fab`, `native/norma/src/toml/solve.fab`

```text
# ✗ scalar loop + list.join("")          # ✓ single built-in method
let string cleaned ← text.replace("_", "-")
```

### window-copy-over-direct-index

**Index a list carrier directly (`xs[i + k]`) inside hot loops instead of cutting a fresh copied list slice (`xs[i ‥ i + w]`) every iteration (unlike tensor views, list slices copy).**

non-preferred · Evidence: `crates/radix-semantic/src/passes/borrow_region_test.rs`, `references/performance.md` §5

```text
# ✗ copies a new list per iteration      # ✓ index carrier directly
let list<f32> w ← samples[r ‥ r + 4]     total ← total + samples[r]
total ← total + w[0]
```

### range-reduction-over-accumulator

**Express folds over ranges as `reduce via <op> from a ‥ b let k { return … }` (or `reverse` for descending walks) instead of a `mut` accumulator loop.**

non-preferred · Evidence: `corpus/reference/concept/reducta-range-en/`, `corpus/reference/concept/reducta-range-kernel-en/`

```text
# ✓ declarative range reduction (strictly ascending; use `reverse` to walk downward)
y[[t, c]] ← reduce via sum from 0 ‥ K let k {
    return x[[t, k]] * w[[k, c]]
}
```

### tensor-extremum-over-hand-loop

**Use `reduce via max/min from` (+ `coalesce` when empty-possible) for tensors and `.argmax()`/`.argmin()` for best-index scans instead of counter loops with `-1` sentinels.**

non-preferred · Evidence: `corpus/reference/concept/summa/max-min.fab`, `corpus/reference/concept/summa/extrema-no-coalesce.fab`

```text
let f32 best ← reduce via max from (row ⊙ scale) coalesce -∞
let signed idx ← scores.argmax() coalesce 0
```

### infix-extrema-over-hand-rolled-max

**Use `⊔`/`⊓` for pairwise/elementwise extrema and clamps (`xs ⊔ lo ⊓ hi`), not manual `if` branches.**

non-preferred · Evidence: `corpus/reference/operator-group/maximum/minmax-infix.fab`

```fab
import from "norma:console"

main {
    let list<signed> values ← [1, 5, 12]
    console.out ⇇ "§ §\n"(3 ⊔ 7, values ⊔ 4 ⊓ 8)
}
```

### tensor-glyph-operators

**Use `+ - ⋅ ⊗ ⊙ ⊘ ×` for tensor/vector arithmetic instead of method-call twins (`.added()`, `.matmul()`).**

non-preferred · Evidence: `corpus/reference/method/tensor/arithmetic-elementwise.fab`, `corpus/reference/operator-group/middle-dot/glyph-matmul.fab`, `corpus/reference/operator-group/circled-dot/glyph-elementwise.fab`, `corpus/reference/operator-group/circled-times/glyph-outer.fab`, `corpus/reference/operator-group/circled-divide/glyph-hadamard-divide.fab`

```fab
import from "norma:console"

main {
    let vf32[3] a ↤ [1.0, 2.0, 3.0]
    let vf32[3] b ↤ [4.0, 5.0, 6.0]
    console.out ⇇ "§ § §\n"(a + b, a ⊙ b, a ⊗ b)
}
```

### tensor-glyph-transpose

**Transpose matrices and rank ≥ 2 tensors with postfix `⊺`, not `.transpose()` (rank-1 is `E1162`).**

preferred · Evidence: `corpus/reference/operator-group/transpose/glyph-transpose.fab`

```fab
import from "norma:console"

main {
    let tf32[2, 3] input ← tf32[2, 3] {}
    let tensor<f32, [3, 2]> output ← input ⊺
    console.out ⇇ "§\n"(output.rank())
}
```

### tensor-glyph-device-form

**Kernel bodies spell contractions with the same glyphs (`out ⇇ a ⋅ b`), lowering through tiled GEMM / fused GEMV plans. Whole-tensor `←` into a `mut` kernel tensor param is `E1561`.**

preferred · Evidence: `corpus/reference/operator-group/middle-dot/glyph-matmul.fab`, `references/performance.md` §6

```fab
@ public
kernel multiply(tf32[16, 8] a, tf32[8, 16] b, mut tf32[16, 16] out) → void {
    out ⇇ a ⋅ b
}
```

```fab reject=E1561
@ public
kernel multiply(tf32[16, 8] a, tf32[8, 16] b, mut tf32[16, 16] out) → void {
    out ← a ⋅ b
}
```

---

## Types, Equality & Module Hygiene

### dimensional-types-when-fixed

**Fixed-shape numerics use `vf32[N]`/`tf32[…]`/`matrix<T, [R, C]>`; capacity contracts use `list<T, [N]>`/`queue<T, [N]>`/`stack<T, [N]>`. Immutable `string[N]`/`ascii[N]` are exact-length text values — NOT `E1666` bounded buffers.**

non-preferred · Evidence: `corpus/reference/type/tensor/bracket-access.fab`, `crates/radix-types/src/types.rs` (`is_bounded_buffer` vs `is_bounded_text`), `references/performance.md` §3

```fab
import from "norma:console"

main {
    let tf32[4] input ← tf32[4] {}
    let string[4] tag ← "v1.0"
    let string copy_tag ← tag
    console.out ⇇ "§ §\n"(input.length(), copy_tag)
}
```

### numeric-type-sugar-by-context

**Write bare scalar widths (`u8`, `i32`, `f32`, `inf`) everywhere; reserve collection sugar (`tf32`, `lf32`, `lb8`) for numeric/tensor-primary modules.**

non-preferred · Evidence: `corpus/reference/type/tensor/index-width.fab`, `idioms.md` §1

```fab
import from "norma:console"

main {
    let list<u8> out ← empty
    let tf32[2, 2] dense ↤ [[1.0, 0.0], [0.0, 2.0]]
    console.out ⇇ "§ §\n"(out.length(), dense.length())
}
```

### endian-conversion-not-manual-packing

**Carry binary payloads in `list<b8>` (`PackedByteList`, 1 B/elem) and convert via `via le|be` instead of hand-rolled shift packing.**

non-preferred · Evidence: `corpus/reference/operator-group/conversion/octeti-endian.fab`, `corpus/reference/conversio/bits/bits-tensor-bytes.fab`, `corpus/reference/concept/extende/methodi-extende-octeti.fab`

```fab
import from "norma:console"

main {
    let list<b8> window ← |de ad be ef|
    let u32 word ↤ window[0 ‥ 4] via le
    let tensor<f32, [2]> floats ↤ [1.0, -2.0]
    let list<b8> raw ↤ floats via le
    let tensor<f32, [2]> back ↤ raw via le
    console.out ⇇ "§ §\n"(word, back)
}
```

### promoted-equality-over-width-blind-eq

**Use lossless promoted-exact `≅`/`≇` across compatible numeric widths; use strict `≡` when both types already match (`W0065`).**

non-preferred · Evidence: `corpus/reference/operator/approx-eq/numeric-value-eq.fab`, `W0065`

```fab
import from "norma:console"

main {
    let u8 port ← 42 ∷ u8
    let signed count ← 42

    if port ≅ count {
        console.out ⇇ "same value\n"
    }
}
```

### exact-list-equality-through-cast

**Compare an unbounded `list<T>` to a fresh literal with `≅` (across capacities), or cast `[…] ↦ list<T>` when strict `≡` is required.**

non-preferred · Evidence: `crates/radix-semantic/src/passes/typecheck/ops/list_lift.rs`

```fab
main {
    let list<signed> actual ← [1, 2]
    assert actual ≡ ([1, 2] ↦ list<signed>)
    assert actual ≅ [1, 2]
}
```

### equality-ladder-tier-choice

**Pick strict `≡`/`≢`, promoted-exact `≅`/`≇`, or fuzzy tolerance `≈`/`≉` strictly by intent.**

non-preferred · Evidence: `corpus/reference/concept/fractus-approximata/fractus-approximata.fab`

```text
assert same_width ≡ (42 ∷ signed)   # strict same-type
assert u8_port ≅ signed_count       # lossless promoted-exact
assert measured ≈ expected          # tolerance match
```

### redundant-ascription

**Omit `∷ T` when the destination converts automatically (`let f32 tol ← 0.01`). Keep `∷` for untyped slots and exact-typed `≡` width checks.**

non-preferred · Evidence: `idioms.md` §1

```text
# ✗ let f32 tol ← (0.01 ∷ f32)         # ✓ let f32 tol ← 0.01
```

### generics-when-shape-allows

**Parameterize shared functions, unions, interfaces, and classes with `<T>` instead of duplicating per type.**

non-preferred · Evidence: `corpus/reference/concept/generic/generic.fab`, `corpus/reference/concept/generic/genus.fab`

```fab
@ public
fn identity<T>(T value) → T {
    return value
}
```

### locale-pin-at-manifest

**Pin package locale once in `faber.toml [locale]`; add per-file `+++ toml` only when deviating.**

non-preferred · Evidence: `references/locales.md`

```text
# ✓ faber.toml
[locale]
locale = "en"
```

### leaf-module-imports

**Import one-concern leaf modules with bare `import from "provider:area/leaf"` or `let alias` / `let { a as b }`. Never use retired trailing `<mod> as <alias>` syntax (`W0059`).**

non-preferred · Evidence: `W0059`, `native/norma/src/http/headers.fab`

```text
# ✗ retired trailing alias (W0059)
import from "norma:json" <mod> as <alias>

# ✓ bare leaf import (binds `json`) or explicit `let` alias
import from "norma:json"
import from "norma:http/headers" let http_headers
```

### file-header-charter

**Keep top-of-file `#` charters concise (≤ 10 lines per `W0070`). Move extended rationale or math to `+++ latex explain` above `+++ faber`, and license notices to `+++ license` (`W0071`).**

non-preferred · Evidence: `W0070`, `W0071`, `native/norma/src/http/headers.fab`

```text
# HTTP header map helpers.
# Public import: import from "norma:http/headers"

import from "norma:text"
```

### interpolation-slots

**Use `"… § …"(args)` for slotted strings; reserve `+` for slot-free concatenation.**

non-preferred · Evidence: `native/norma/exempla/crypta-sha2/src/main.fab`, `faber format --common`

```text
# ✗ "unknown digest: " + alg             # ✓ "unknown digest: §"(alg)
```

### named-template-holes

**Name multi-hole templates (`"§{name} | §{count}"(name: name, count: count)`); keep single trivial holes anonymous (`"Hello, §!"(name)`).**

non-preferred · Evidence: `corpus/reference/existing-home/named-holes/named-holes.fab`, `corpus/reference/keyword/scriptum/scriptum.fab`

```fab
import from "norma:console"

main {
    let string name ← "Ada"
    let signed count ← 3
    let _ row ← "§{name} | §{count}"(name: name, count: count)
    console.out ⇇ "§\n"(row)
}
```

### type-holes-no-duplication

**State a binding's type on one side only (`let _ p ← Vec2 { … }` or `let list<f32> xs ← empty`). Use `∪` for multi-member inferred unions (`W0029`/`W0031`) and `?` to discard positional names.**

non-preferred · Evidence: `corpus/reference/type/type-hole-union/type-hole-union.fab`, `SKILL.md`

```fab
import from "norma:console"

class Vec2 {
    let f32 x
    let f32 y
}

main {
    let _ p ← Vec2 { x ← 1.0, y ← 2.0 }
    let list<f32> xs ← empty
    console.out ⇇ "§ §\n"(p.x, xs.length())
}
```

### labeled-tuple-elements

**Label role-bearing tuple slots (`tuple<gx: f32, gw: f32>`) and read by label (`grads.gx`) or destructuring (`let { gx, gw } ← grads`) rather than `[0]`/`[1]`.**

non-preferred · Evidence: `corpus/reference/keyword/iuncta/labeled-elements.fab`

```text
# ✓ labeled tuple slots
let _ grads ← tuple<gx: f32, gw: f32> [1.5, 0.25]
apply(grads.gx, grads.gw)
```

### field-over-trivial-getter

**Read stored public fields directly (`m.loss`) rather than wrapping them in zero-arg passthrough getters. Keep methods for derived work or `@ private` fields (`E1649`).**

non-preferred · Evidence: `corpus/reference/keyword/genus/genus.fab`

```fab
import from "norma:console"

class Metric {
    mut f32 loss

    fn is_low() → bool {
        return self.loss ≺ 0.1
    }
}

main {
    let _ m ← Metric { loss ← 0.05 }
    console.out ⇇ "§ §\n"(m.loss, m.is_low())
}
```

---

## Domain-Specific Patterns (ML, Graphics & Device Libraries)

Scoped to ML/device and graphics/geometry libraries; not universal requirements
for ordinary packages.

### kernel-region-split

**Scope: device/ML libraries.** Split mixed host-policy/tensor-math functions
into a host wrapper (policy, `⇥ E`, I/O) and a `@ public kernel` (host-free
math; calling a private `kernel` from host code is `E0683`).

non-preferred · Evidence: `crates/radix-semantic/src/passes/kernel_legality.rs` (`E0683`, `E0693`)

```fab
@ public
kernel scale(f32 x) → f32 {
    return x * 2.0
}

@ public
fn checked_scale(f32 x) → f32 ⇥ string {
    require x ≻ 0.0 throw "positive input required"
    return scale(x)
}
```

### structure-over-scalar-fanout

**Scope: graphics/geometry & multi-field APIs.** Pass already-constructed
structures (`quad.a`, `color`) instead of exploding them into 10+ positional
scalars.

non-preferred · Evidence: arity threshold (~5+ positional args)

```text
# ✗ append_quad(p, c, q.a.x, q.a.y, q.a.z, q.b.x, q.b.y, q.b.z, col.r, col.g, col.b)
# ✓ append_quad(p, c, q.a, q.b, col)
```

### section-banner-gates

**Scope: long multi-stage ML/inference pipelines.** Gate stages with aligned
`# --- <stage> ---…` banners (adding `(fail closed)` on `require` stages).

non-preferred · Evidence: model forward-pass convention

```text
# --- scalar invariants (fail closed) --------------------------------------
require ε ≻ 0.0 throw variant ShapeMismatch { message ← "epsilon" }
```

### greek-paper-identifiers

**Scope: paper-facing ML/math libraries.** Use only the visually distinct Greek
set (`α β γ δ ε θ λ μ σ τ φ ω Δ`; `π` is the reserved constant). Never use
Latin lookalikes (`ο ν ρ ι κ χ υ ζ`, `W0067`) or Unicode subscripts.

non-preferred · Evidence: `W0067`, `grammar/sources/source.fg` (`IDENTIFIER`)

```text
@ public
fn rmsnorm(tensor<f32, [4]> x, tensor<f32, [4]> γ, f32 ε) → tensor<f32, [4]> {
    return x
}
```
