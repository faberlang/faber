---
name: "faber"
description: "Write, check, build, run, review, or translate Faber (.fab) source: locale packs and the en/la reader surfaces, grammar and idioms, performance essentials, active lints, corpus exempla, and compiler validation recipes (check, build, run, fsh, test, format, convert, cost, cache). Use for any question about whether Faber syntax is legal or how to express something in Faber. For compiler internals, corpus management, or other changes to the Faber repo itself, use the faberlang skill instead."
---

# Faber (Language Usage)

Use this skill whenever the task involves Faber *source*: writing programs,
checking syntax or semantics, avoiding performance traps, building and running
packages, reviewing `.fab` code, or translating between reader locales. The
companion `faberlang` skill covers changing the compiler repo itself.

When this skill and the live tree disagree, the live tree wins — verify with
`faber check`, inspect `grammar/sources/source.fg`, and mirror a nearby
`corpus/reference/` exemplar.

## The Two Core Rules & Default Hygiene

**1. One locale per file — locale surfaces are sealed against each other.**

Faber has one grammar with multiple reader-localized code surfaces (`en`, `la`,
`zh-Hans`, …). A locale pack maps stable Latin-keyed identities to that
locale's spellings (`fn` is `en` for `functio`, `string` for `textus`), and
**only the selected pack's keyword, value, method, annotation, and type
spellings are accepted** (a Latin type word like `textus` in an `en` file is
`E0438`). Never mix `en` and `la` in one file. Default locale is `en`; a Latin
file must declare `locale = "la"` in line-1 `+++ toml` frontmatter or package
`faber.toml` `[locale]`.

**2. Verify with the compiler; format with `--common`; gate complexity (`W0046`).**

Run `faber check <path>` (and `faber check --deny W0046 <path>` to enforce the
default cognitive-complexity budget of 12) and `faber format --common --write
<path>` after writing `.fab` code. Read the default expanded diagnostic message
and help (or `faber explain <CODE>`) instead of guessing fixes.

**3. Standard console output (`faber:console` + `console.out ⇇`).**

Use bare `import from "faber:console"` (which binds `console` implicitly) and
sink formatted lines with `console.out ⇇ "§\n"(x)` (or `console.err ⇇ "§\n"(x)`
for stderr):

- **`console.out ⇇ "§\n"(x)`** — raw (no automatic `\n`) and **traps on write
  failure** (no `⇥` error channel), so it works inside infallible helpers and
  `main` alike.
- **`console.print("§"(x))`** — appends `\n` and returns `void ⇥ fault.IoFault`
  (requires a `⇥` channel, `do/catch`, or `⊥ pass` outside `main`).
- **`console.out.sink("§\n"(x))`** — raw and returns `void ⇥ fault.IoFault`.
- Bare `print x` (la `nota x`) is deprecated (`W0064`).

```fab
import from "faber:console"

fn greet(string name) → void {
    console.out ⇇ "hello, §\n"(name)
}

main {
    greet("world")
}
```

## Common Wrong Guesses (Mainstream-Language Priors)

All examples use `en` (the product default).

| If you reached for… | Faber is… |
| --- | --- |
| `x = 5`, `x += 1`, `x++` | Runtime store is `←` (`x ← x + 1`); postfix `x ↑` / `x ↓` are statements. `=` is compile-time facts only (`const`, field defaults, `type`, enums, annotations); `x = 6` statement is `E1917`. |
| `let T x ← e ↦ T` | Use convert-assign `↤`: `let signed n ↤ "42" ⊥ 0`, `let tensor<f32, [4]> t ↤ xs`, `let list<b8> raw ↤ floats via le`. Keep `↦` only when no typed destination exists (`let _`, args, sub-expressions). |
| `out[:] = x`, `memcpy`, whole `←` on `mut` kernel tensor | In-place write is `target ⇇ value` (writable tensor storage or `Sink<T>`, single statement, no chain `E0393`). Whole-tensor `←` into a kernel `mut` tensor param is `E1561`. |
| `int` / `uint` | Retired (`E1980`). Use `signed` (may be negative) or `unsigned` (non-negative domain for counts/sizes/indices; does NOT wrap). Fixed widths: `signed[W]` / `unsigned[W]`, `i8`–`i512`, `u8`–`u512`. |
| `bytes` / `byte` | Unknown names. Raw byte is `b8`; byte buffer is `list<b8>` (short `lb8`); numeric byte is `u8`. |
| `var x = 5` / `let x ← 5` / `static` | Bindings are `let` (write-once), `mut` (writable), `ref` (read-only alias/view), `const` (compile-time with `=`, `E0310` with `←`). Every binding requires a type slot (`_` infers: `let _ x ← 5`; omitted is `E0288`). `var` (`E0324`) and declaration `static` (`E0319`/`E0320`) do not exist. |
| `name: T` params / fields | Type-first: `fn greet(string name) → string`. Class fields require `let`/`mut`/`const` (`E0295` bare). |
| `T?`, `a ?? b`, `c ? a : b` | Optional type is `T ∪ none` (`E0428` on `T?`), null value is `null`, coalesce is `a ⁇ b` or `a coalesce b` (`E1851` on `??`), value conditional is `when c then a else b` (`E0383` on `?:`, single-level). |
| `==`, `!=`, `!x`, `~x`, `&&`, `\|\|`, `->`, `<-` | Glyphs and words: `≡` / `≢`, `¬` (bool NOT), `∼` (int/bits NOT), `and` / `or`, return `→`, store `←`. ASCII `<`/`>` are generic delimiters only (`E0381` in comparisons; use `≺ ≻ ≼ ≽`). |
| `print(x)` / `println(x)` | Use `import from "faber:console"` + `console.out ⇇ "§\n"(x)` (or `console.print("…")` with `⇥ fault.IoFault`). `println` does not exist; bare `print x` warns `W0064`. |
| `"${x}"`, `"a" + 1`, `"\"hi\""` | No interpolation: use `"n=§"(3)`. `+` joins strings only (`E1260`). Length is a method (`xs.length()`). Put quotes in raw guillemets `«"hi"»` (escaping `\"` in `"…"` warns `W0055`). |
| `fn main()` | Entry point is the block `main { … }` (or `main async { … }`, `main args argv { … }`). |
| `try { } catch (e) { }` | `do { … } catch err { … }` (union-collecting catch slot). Unhandled `⇥` calls outside `main` fail (`E1137`); handle with `⊥ fallback`, `do/catch`, or caller `⇥ E`. |
| `for (i = 0; i < n; i++)`, `0..n`, `10‥0` | `for exclusive n let i { … }`, `for from xs let x { … }`, `for range a ‥ b let i { … }`. Ranges use Unicode `‥` (half-open) / `…` (inclusive) and are **strictly ascending** (inverted is empty!); walk downward with `for reverse 0 … 10 step 4`. |
| `async fn f()`, `foo(await bar)` | Posture follows params: `fn f() async → T`. `await` is never a nested expression (`E1850`): use `let T x ↢ fut`, `let T x ← await fut`, `return await fut`, or statement `await fut`. |
| `{ a: 1 }` object literals | Quoted-key `{ "a": 1 }` is a `json` literal; runtime records/classes use `Type { a ← 1 }`, `_ { a ← 1 }`, or bare `{ a ← 1 }`. |
| `xs[i]` null / `xs.get(i)` panic | `xs[i]` traps out-of-range; `xs.get(i)` returns `T ∪ none`; `xs.at(i)` fails on `⇥` (discharged by `flow_range` when proven). Same for `.slice(a, b)` (failable) vs `x[a ‥ b]` (fatal). |
| `match n { case 1 … }` | `match` is for closed sets only (unions, enums, variants: `E0870`); open values use `switch`. |
| `/` truncates; `%` keeps dividend sign; `signed → float` implicit | Integer `/` **floors** (`-7 / 2` is `-4`); `%` keeps **divisor's** sign (`-7 % 2` is `1`); `÷` is true division (`7 ÷ 2` is `3.5`). Crossing int/decimal/float needs `↦`/`↤` (`E0905`); float→int needs `via floor\|ceil\|half_even\|trunc` (`E1367`). |
| `import from "norma:math"` | Retired (`E1873`). Use math glyphs (`√`, `∛`, `∜`, `⌊x⌋`, `⌈x⌉`, `⌊x⌉`, `π`), prefix words (`sin x`, `exp x`, `ln x`, `abs x`), float methods, and `⊔`/`⊓`. |
| `u8 + u8` wraps or traps at `+` | Arithmetic is exact (`u8 + u8` widens to `u16`); `trapping`/`saturating`/`wrapping` applies **once, at the destination store**. |
| `u8<0 ‥ 8>` | Range types require a policy word and both ends: `trapping<u8, 0 ‥ 8>`, `saturating<u8, 0 … 255>` (`E0730` without policy). |
| `copy [spread xs]` | Put the marker on the spread operand: `[copy spread xs]`. |
| `fn f(signed x = 3)` | Defaults use `coalesce`: `fn f(signed x coalesce 3)` or `signed ∪ none x coalesce null` (`E0152` on `=`/`←`). |
| `let _ xs ← empty` | `empty` requires a concrete collection/tensor type (`E1339`); untyped `[]` is `E1371`. |
| `f(xs.sort())`, `for from sort …` | `sort via asc\|desc from xs let r ∴ r.k` returns a new list (in-place is `xs.sort(key)`; keyless copy is `xs.sorted()`). Bind sort/reduce before iterating (`E0403`). |
| `x.length()` on tensor / vector | `.length()` is total element count on every collection (`tf32[2, 3].length()` is `6`); `.rank()` is extent count; `.norm()` is Euclidean norm. |

## Bindings, Ownership & Holes

### Space-domain queries

A field signature names a domain and a tensor-storable scalar: `field<Patch, f32>`
(Latin `ager<Patch, f32>`). Compact layout is the default; `via compact` and
`via masked` spell the static layout explicitly. Domain, element, and layout
are part of the type, so equal-size domains do not make fields interchangeable.
Field formation and keyed access are not yet implemented; ordinary tensors and
space `map` observation records retain their existing behavior.

A concrete declared space name denotes a finite domain when used as an iteration source or as the receiver of its domain queries. It is not a class static-method receiver. Spaces and tensors remain distinct; moving between them requires an explicit mapping or conversion.

For a concrete domain `Patches`, `Patches.rank()` returns the axis count, `Patches.shape()` the positional extents, `Patches.capacity()` the dense rectangular capacity, and `Patches.length()` the number of members. `Patches[i]` returns the member at compact ordinal `i`, trapping if it does not exist. `Patches.ordinal(p)` returns a member point's compact ordinal; `Patches.indices(p)` returns its positional axis indices. The argument must belong to that domain, or be a point whose domain is proven to be a subset. Holes change compact ordinals without changing the remaining positional indices.

In a space expression, `D → C` is the finite space of total functions from admitted points of `D` to admitted points of `C`. It binds below space algebra and associates right. `Pixel × Bit` has six pairs when there are three pixels and two colors. `Pixel → Bit` has eight images. A `point<Pixel → Bit>` applies to a `point<Pixel>` with `image(pixel)`. Mapping ordinals encode output ordinals in input order, with the last input changing fastest. `Bit → Bit` has tables `00, 01, 10, 11`.

`A ↔ B` names a directed relation domain with ordered endpoints in a space expression or point annotation. It shares the `→` precedence tier; parenthesize chains containing `↔` or mixtures of `↔` and `→`. Relation operations are not yet implemented and are refused.

CLIF host mapping points can come from an ordinal or a closure proved total and deterministic. The current proof admits capture-free identity, in-bounds constant codomain lookups, and a single conditional on a Boolean input axis with proven branches. It refuses arbitrary calls, captures, unchecked lookups and nested conditionals. Inverting a closure with `.ordinal()` evaluates its inputs and has a separate budget. It permits at most 256 admitted inputs and, for nonempty inputs, 256 dense positions. The input count times the codomain-count bit length may not exceed 4096. Exceeding the budget or using an unsupported input domain traps. Direct closure application can still work. Mapping values on other targets are subject to target admission.

Naming a space, storing one member and traversing every member are distinct costs. `faber debug spaces <file>` displays exact factored counts and `--numeric` materializes at most 131072 bits. Expression display has a separate 4096-byte limit. A 1024-input binary mapping has count `2^1024` (1025 bits), while an individual member ordinal needs up to 1024 bits. Constrained member counts may remain deferred.

### Glyph Law

- **Runtime effects (arrows):** `←` store, `↤` convert-then-store, `↦` explicit
  conversion, `↢` await-directed binding (`let T x ↢ fut`, declaration
  initializer only), `⇇` into (write into tensor storage or `Sink<T>`), `↠`/`↞`
  elementwise shaped conversion, `→` return/function type or finite function space, `⇥` error channel
  type, `⊥` inline fault fallback.
- **Compile-time facts:** `=` (module/local `const`, class `const` / field
  default, `type` alias, enum member, annotation metadata; out-of-domain
  constant is `E1069` even on `saturating`/`wrapping`), `:` (record labels),
  `∷` (static type ascription; narrowing is `E1392`).

### Type Hole `_` vs Name Hole `?`

`_` and `?` occupy disjoint slots and never substitute for each other:

- **`_` (type / shape / match catch-all):** `let _ x ← expr`, `let _ late`
  (inferred deferred binding, assign once), `_ { field ← expr }`, `tf32[_]`,
  `string[_]`, `list<T, [_]>`, `_ /regex/`, `case _`. Policy generics use
  `via _` (`f<via _>(x)`; bare `_` is `E0705`). Standalone finite-union hole is
  `∪` (`list<∪>`).
- **`?` (name hole):** discards a positional binding without warning and may
  repeat in one scope: `let signed ? ← expr`, `let signed ? ↢ fut`,
  `fn f(signed ?)`, `let [first, ?] ← pair`, `case Rect let ?, h`,
  `for from xs let ?`. Refused with `mut ?`, `const ?`, `ref ?` (`E0302`). `_`
  in a name slot is `E0259` / `E0323`.

### Three Ownership Classes (`let`, `mut`, `ref`, `const`, `copy`, `own`)

1. **Copy values — scalars, register-class `vector`/`matrix`, and immutable
   fixed-length text (`string[N]`, `ascii[N]`):**
   - Scalars and `vector`/`matrix` copy on every bind and refuse `ref`/`copy`/`own`
     (`E0739`).
   - Exact-length `string[N]` and `ascii[N]` are **immutable text values** (NOT
     `E1666` bounded buffers): they copy/share cheaply and widen losslessly
     (`string[N] → string`, `ascii[1] → ascii | string`, `ascii[N > 1] → ascii`
     only — widening `ascii[N > 1]` to `string` requires explicit conversion,
     `E0846`).
2. **Bounded buffers (`list<T, [N]>`, upper-bounded `list<T, [lo … hi]>`,
   `list<b8, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`):**
   - Never alias implicitly. An unmarked bind from a named place is `E1666`:
     choose `copy` (deep duplicate), `own` (move; subsequent read is `E1529`),
     or `ref` (borrowed read-only view freezing source writes `E1535` and `own`
     moves `E1537` until last use).
   - `let _ c ← b` on a bounded `ref` view inherits its roots and freezes them
     until `c`'s last use; storing a bounded view into a non-`ref` cell is
     `E1832`; returning a local-backed view is `E1539` (return a `ref`
     parameter-backed view via `→ ref T` or copy into a local); closures cannot
     capture bounded buffers (`E1664`) or bounded views (`E1538`).
3. **Aliasing containers (`list`, `queue`, `stack`, `heap`, `map`, `set`,
   `tensor`, `sparse`, unbounded-max `list<T, [lo … ∞]>`, `pages[N]`) and
   `class` instances:**
   - Unmarked `b ← a` aliases storage; use `mut _ b ← copy a` to deep-copy or
     `mut _ b ← own a` to move. `ref T x ← place` is a re-pointable read-only
     name (`ref` and `mut` may hold `T ∪ none` over non-scalar/non-register
     types).
   - Read-only is deep: storing a `let`/`ref`/unmarked-param aliasing value
     into a `mut` slot is `E1662`; mutating a `let` list or `let` field is
     `E1503` / `E1506`.
   - `Class { f ← v } from src` copies `src` by value (duplicating omitted
     collection fields); `from` must stay on the closing `}` line.
   - **Call-site markers:** repeat `mut`, `own`, `copy` at calls (`bump(mut a)`,
     `eat(own a)`, `dup(copy a)`; `ref` is optional; missing/mismatched is
     `E1550`/`E1549`/`E1551`). `own` requires a whole local binding (`E1562`–`E1565`).

## Numbers, Policies & Ranges

- **Sign domains (`signed` / `unsigned`):** `signed` (la `signatus`) admits
  negative and non-negative integers; `unsigned` (la `insignatus`) encodes a
  strict non-negative domain invariant (never wraps implicitly). Bare
  `signed`/`unsigned` default to `i64`/`u64` on the host. Use `unsigned` for
  counts, indices, and extents so the compiler drops negative-domain checks.
- **Exact arithmetic, checked stores:** Host integers compute exact results and
  widen across power-of-two static containers (`u64 + u64 → u128`,
  `u64 - u64 → i128`, `u128 + u128 → u256`), checking width and policy **once
  at the destination store**. Host floats compute in `f64` and round once at
  store. **Device kernels cap integers at 64 bits** and round floats at their
  declared width after each operation (FMA contraction and reduction reordering
  permitted unless `--deterministic`).
- **Store policies & ranges:**
  - `trapping<W>` (default for bare `W`) traps on out-of-domain store (on
    floats, rejects `NaN` and `±∞`).
  - `saturating<W>` clamps once at store (`↦ saturating<W>` on integers never
    fails; on floats clamps overflow/`±∞` to `[W.MIN, W.MAX]` and **traps on
    `NaN`**).
  - `wrapping<W>` reduces modulo width/range (`wrapping` over floats is
    `E0666`).
  - **Ranged policies:** `trapping|saturating|wrapping<W, lo ‥ hi>` (half-open)
    or `lo … hi` (inclusive); `∞`/`-∞` mark unbounded sides (`0.0 ‥ ∞` excludes
    `+∞`, `0.0 … ∞` includes `+∞`). Static `const size` or runtime `let size N`
    witnesses may serve as integer ends. Kernels admit ranged integers, never
    ranged floats (`E0684`). Cross-policy integer stores need no `↦`.
- **Parameterized widths & families:**
  - `signed[2..=65535]` / `unsigned[1..=65535]` (shorthands `i8`..`i512`,
    `u8`..`u512`).
  - `float[E, M]` (= `float[1, E, M]`) / `float[S, E, M]` (`f16`, `bf16`,
    `f32`, `f64`, OCP `M = 0` e.g. `float[0, 8, 0]`). Width constants:
    `Type.MIN`, `Type.MAX`, `INFINITY`, `NEG_INFINITY`, `NAN`.
  - `bits[1..=65535]` (`b8`..`b512`; bare `bits` refused): width-local bitwise
    ops (`∧ ∨ ⊻ ∼ ⇐ ⇒`) and exact-width bitcasts (`f32 ↔ b32 ↔ u32`), single-word
    methods `.clz()`, `.ctz()`, `.ones()`, `.rotl(k)`, `.rotr(k)`, `.bswap()`,
    `.reverse()`.
  - `words[1..=2047]` (`bits[32 * N]`, copy-class, `x[i] → b32`); `pages[1..=65535]`
    (`4096 * N` bytes, aliasing container, `x[i] → words[32]`).
  - `decimal[W, S]` (`decimal[S]` = `decimal[64, S]`, `d64` = `decimal[64, 8]`,
    `√` half-even on `d64`).
  - `complex<T>` (`cf32`, `cf64`, `a + b ⅈ`, `.re`/`.im`, `.conj()`/`.abs()`/`.norm()`).
  - `inf` (opt-in unbounded integer; never inferred for literals past `u64`,
    `E0972`; host-only, `E0679`/`E0759`).
  - `rational` (host-only exact rational; la `rationalis`; rejects `∞`/`NaN`,
    parameters/ranges `E0708`, `wrapping`/`saturating` `E0780`/`E0781`, kernels,
    and `arena` promotion).
- **Math:** glyphs `√`, `∛`, `∜`, `⌊x⌋`, `⌈x⌉`, `⌊x⌉`, `π`; prefix words `sin`,
  `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`,
  `acosh`, `atanh`, `exp`, `ln`, `abs`, `sigmoid`, `rsqrt`; methods
  `.finite()`, `.infinite()`, `.nan()`, `.exp2()`, `.expm1()`, `.log2()`,
  `.log10()`, `.log1p()`, `.sincos()`, `.fma(b, c)`, `.ldexp(k)`, `.lerp(b, t)`,
  `.atan2(x)`, `.hypot(x)`.

## Text, Strings & Collections

- **Model A UTF-8 text:** `string`, `ascii`, `string[N]`, `ascii[N]` (exact
  compile-time Unicode scalar count). Single-quoted `'…'` literals are `ascii`;
  double-quoted `"…"` and guillemet `«…»` literals are `string`. Scalar reads
  (`s[i]`, `.get(i)`, `.at(i)`) return `string[1]` or `ascii[1]`.
- **Guillemets `«…»`:** backslash-raw, support `§` template holes and balanced
  nesting (`«she said "hi"»`), `↵` is LF in both `"…"` and `«…»`, multi-line
  `«\n…\n»` dedents to the closing `»` line (`E1915` on under-indent). Escaping
  `\"` in `"…"` triggers `W0055`.
- **Zero-copy bytes & text methods:**
  - `s.bytes()` (la `s.octeti()`) borrows `string`/`ascii` UTF-8 storage in O(1)
    as `ref list<b8>` without copying or allocating.
  - `list<string>.join(sep)` joins in linear `O(total_len)` time (never `+` in
    a loop).
  - `s.escape()` (la `s.munita()`) escapes regex metacharacters.
  - `s.find(needle[, offset]) → signed ∪ none` searches by Unicode scalar index.
  - `string[1]`/`ascii[1]` classification: `.digit()`, `.letter()`, `.space()`,
    `.upper()`, `.lower()`, `.control()`, `.ascii()`.
- **Collections & reads:**
  - `list<T>`, `list<T, [N]>`, `list<T, [lo ‥ hi]>` / `list<T, [lo … hi]>`
    (min ≥ 1 makes `.first()`/`.last()` non-optional), `map<K, V>`, `set<T>`,
    `queue<T>`, `stack<T>`, `heap<T[, size N][, via asc|desc]>` (`.push()`,
    `.pop()`, `.peek()`, `h ⇇ v`), `SortedMap<K, V, via asc|desc>`
    (`faber:sorted_map`).
  - Three reads: `xs[i]` traps; `xs.get(i) → T ∪ none`; `xs.at(i)` fails on `⇥`
    (discharged when `flow_range` proves bounds; yields exact `IndexFault` /
    `MapFault` variants when declared). `.slice(a, b)` is failable (also
    `flow_range`-discharged); `x[a ‥ b]` traps. List `.take`/`.take_last`/`.drop`
    fail on negative/past-length counts.
  - Search, selection & mutation: `.bisect([<via upper>], v)`, `.position(pred)`,
    `.find(pred)`, `.extend(ys)`, `.insert(i, v)`, `.swap(i, j)`,
    `.argsort([<via desc>])`, `.topk([<via asc>], k)` (tensor `.topk<size K[, via asc|desc]>([axis k])`),
    `sort via asc|desc from xs let r ∴ [r.a, r.b]` (stable new list; in-place
    `xs.sort(key)`; keyless copy `xs.sorted()`).
  - Inclusion, membership & shaped comparisons: `∈`/`∉` and reverse `∋`/`∌`
    (collections, ranges, spaces, and symmetric literal substring containment
    on text; lists of strings still compare whole elements), `⊂ ⊆ ⊃ ⊇` /
    `.subset`..`.supseteq` (`set<T>` and
    unit-step `range<T>`), `⊏ ⊑ ⊐ ⊒` / `.below`..`.aboveeq` (fused whole-shape
    scalar `bool` comparisons without mask allocation, `E1726`–`E1730`),
    `m.det()` (2×2–4×4 `f32`/`f64`, `E1954`).
  - Byte codecs: `val ↦ list<b8, [4]> via le|be`, `buf ⇇ (val ↦ list<b8, [4]> via le)`
    direct append, `raw.slice<size 4>(off) ↦ u32 via le`, bulk
    `list<b8> ↔ tensor<E, S> via le|be` (`let tf32[2, 2] m ↤ raw via le`).

## Nullability, `pass`/`void`, Errors & `do/catch`

- **Nullability:** `T ∪ none` (value `null`), `a ⁇ b` / `a coalesce b`,
  optional chaining `p?field` / `p?(arg)` and non-null assertion `p!field`,
  type test `x ⊨ T` / `x ⊭ none` (narrows branches).
- **Unit value `pass`:** `pass` (la `tacet`) is both the no-op statement and
  the unit value literal of `void` (`vacuum`): `flush() ⊥ pass`,
  `let void u ← pass`, `when cond then act() else pass`.
- **Error channels (`⇥ E`):** functions declare `→ T ⇥ E`; raise via
  `throw err`, `require cond throw err`, or `reject cond throw err` (same-line
  `throw err if cond` / `panic msg if cond`). `assert cond` is fatal and
  uncatchable. Unhandled failable calls (`E1137`) and conversions (`E1138`)
  outside `main` require `⊥ fallback`, `do/catch`, or an enclosing `⇥ E`.
- **Union-collecting `do/catch`:** `do { … } catch err { … }` automatically
  accumulates distinct error types thrown inside the block into a matchable
  union (e.g. `string ∪ fault.IoFault`, dispatched with `match err`); `E0879`
  applies only to monomorphic error sinks, never `do/catch`.
- **Five built-in prelude fault unions:** `ConversionFault`, `IndexFault`,
  `MapFault`, `RangeFault`, and `ArithmeticFault` are available without import.
  Under `⇥ IndexFault` or `⇥ MapFault`, `.at()` and `.slice()` deliver exact
  variants (`IndexFault.NegativeIndex`, `IndexFault.ListIndexOutOfBounds`,
  `IndexFault.ListWindowOutOfBounds`, `MapFault.MissingKey`).
- **Error-conversion seam:** `@ conversion fn from_a(A err) → B` enrolls one
  direct `A → B` propagation row (no transitive chaining, `E1136`; full rules
  in `references/operators.md#error-conversion-seam-law`).

```fab
import from "faber:console"

fn parse_pos(string raw) → signed ⇥ ConversionFault {
    return raw ↦ signed
}

fn fetch_first(list<signed> xs) → signed ⇥ IndexFault {
    return xs.at(0)
}

main {
    do {
        let signed n ← parse_pos("12")
        let signed first ← fetch_first([n])
        console.out ⇇ "§\n"(first)
    }
    catch err {
        match err {
            case ConversionFault then console.out ⇇ "parse fault\n"
            case IndexFault then console.out ⇇ "index fault\n"
        }
    }
}
```

## Control Flow, Loops, Reductions & Dispatch

- **Computational spaces:** `space Patch<size Side> { axis size edge ∈ [2, 4, 8] ... }`
  declares a finite domain, distinct from tensor storage. `with` predicates
  include points and `without` rejects the whole matching predicate. A
  zero-argument method such as `fn samples() → size ∴ edge * edge` reads
  the point's axes; it adds no field or axis. `space Patches = Patch<size 16>`
  specializes the declaration with a compile-time size witness. `let p`
  binds a point (`p.edge`, `p.samples()`); `at [i, j]` binds positions and
  `let [e, c]` binds axis values in declaration order. A runtime value is not
  a new specialization. See `faber explain space` and `faber explain point`.
- **Conditionals & bodies:** `if c { … } elif c2 { … } else { … }` (no parens);
  `when c then a else b` (single-level value conditional); `then <stmt>` for
  one-statement arms; `∴ expr` for `then return expr` (void return is
  `then return`); `guard { if bad then return … }`.
- **Loops:**
  - `for from xs let x { … }`, `for ref m let k { … }` (map keys),
    `for exclusive n let i { … }` (`0 ‥ n`), `for inclusive n let i { … }`
    (`0 … n`), `for range a ‥ b [step k] let i { … }` (strictly ascending;
    empty when inverted), `for reverse a ‥ b [step k]` / `for reverse a … b [step k]`
    (descending: `for reverse 0 … 10 step 4` yields `10, 6, 2`),
    `for ∞ [step k] [let i] [while c] { … }`.
  - **Guards:** single optional `while <cond>` (continuation; seeds `cond` into
    `flow_range` & narrowing) OR `until <cond>` (la `donec`, stop guard; seeds
    `¬cond` into `flow_range` & narrowing; single-clause and lockstep `with`
    heads only), followed by optional `if <cond>` filter (acts as `continue`).
  - **Multi-clause & binders:** commas nest loops outer-to-inner; `with` joins
    lockstep equal-length sources in one clause (`for from a with b let x with y`);
    `at [i, j]` binds coordinates outer-first (admitted on nonzero, stepped, and
    reverse ranges, `ref` sources, and unindexed iterables as well as shaped
    collections, composite-key maps, field walks, and spaces; shadowing an active
    enclosing `at` coordinate is `E2032`); written binders open with `let` or
    `mut` (omit entire series to discard); `let j ↦ f32` converts each binder
    while stepping in integers. Mutating the shape/order of a walked collection
    inside the loop is `E1192`.
  - **Targeted jumps:** `break at [coords]` / `continue at [coords]` (la
    `rumpe apud […]` / `perge apud […]`, `NO_NEWLINE` before `at`/`apud`,
    brackets required) jump directly to an enclosing `at` destination. Each
    sequential axis/loop coordinate is addressed individually (`break at [i]`),
    while composite-key maps and `thread lane` domains are atomic coordinate
    groups (must list all coordinates in authored order, `E2034`); `break`
    targeting a `thread lane` is `E0847`, unknown or ordinary-local targets are
    `E2033`, and crossing a closure, reduction, or outer `thread lane` boundary
    is `E2035`.
- **Reductions & scans:**
  - `reduce via <op> from xs [at [i]] [per key] [let x [↦ T]] [if cond] { return … }`
    (or `∴ expr`). Glyphs: `∑` (`sum`), `∏` (`product`), `∀` (`all`), `∃`
    (`any`). `first` picks the first predicate match (`T ∪ none`); grouped
    `argmax`/`argmin`/`max`/`min` with `per` fill empty buckets via
    `⁇ each v` / `coalesce each v`. Bodies are pure fold terms (`E0991`/`E0992`).
    Space sources also accept `let p` for a point or `let [x, y]` for
    axis values in declaration order; `at [i, j]` binds positions. Host MIR
    and device KIR support ungrouped and grouped space reductions, including
    `argmax`/`argmin` winning points and grouped bucket positions.
  - **Carried-state reduction:** `reduce <head> carry <init> as <c> [let …] { … }`
    folds over immutable `<c>`, ending every path in `return <next>` or `stop`
    (la `siste`; immediate exit returning last accepted state).
  - **Ordered prefix scan:** `scan via <op> [total inclusive|exclusive] from xs [at [i]] [per key] [order asc|desc] thread lane let v { return v }`.
- **First-delivery queries (`#4933`):**
  - **Labeled `at`:** `at [axis: pos, ...]` on declared spaces and fields binds each axis to both its semantic value and zero-based position in declaration order (partial, mixed, reordered, duplicate, or unnamed-tensor forms are rejected with `E0910`, `E2072`–`E2075`).
  - **Named grouping `per [k]` / `per [k1, k2]`:** fresh axis/field names in `per` over spaces, fields, records, or tensors return an observed-key `map` (absent keys stay absent; observed zero stays `0`; all-missing nullable groups stay `null`). Legacy fixed-bucket tensor grouping (`per [i]` / `per [buckets[i]]` with an expected tensor result shape) fills unobserved buckets with the identity. Float, nullable, and string grouping keys (`E1008`) and duplicate keys (`E0132`) are rejected.
  - **Containment & nullable field predicates:** symmetric `∈`/`∉`/`∋`/`∌` cover collections, ranges, spaces, and literal text substrings (lists of strings compare whole elements). Inside `for`/`reduce` filters over `field<D, T ∪ none>`, ordering/equality/containment are two-valued and absence-aware (absent yields `false`; `≡ null`/`≢ null` test presence; ordinary nullable locals outside queries stay rejected).
  - **Prefix extrema & tuple composition:** `⊓` (min) and `⊔` (max) join `∑`/`∏`/`∀`/`∃` as reduction heads. Compose multiple grouped reductions in an inferred labeled tuple (`tuple<total: _, lowest: _, highest: _> [∑ from ..., ⊓ from ..., ⊔ from ...]`) supporting field access, numeric indexing, and destructuring.
  - **Triangle sort keys & trailing ranges:** `sort from xs by [price △, year ▼, title ▲, id ▲] [range a ‥ b | range a … b | exclusive n | inclusive n]` (`▲` asc nulls-last, `△` asc nulls-first, `▼` desc nulls-last, `▽` desc nulls-first; invalid/stepped/pre-source ranges or malformed keys are rejected with `E1061`, `E2065`–`E2071`).
  - **Not yet supported / deferred:** nullable grouping keys, window/rank/top-k query syntax, `HAVING`, a `mean` keyword, general map conversions, automatic query fusion, general/lazy/device function-space values (`E1741`/`E1765`; explicit host tabulation works), automatic rule tabulation, and extra collation orderings.
- **Dispatch:**
  - `match x { case Variant let a, ? { … } default { … } }` — closed sets only
    (unions, enums, variants; `E0870`); `match all` requires exhaustiveness and
    forbids `default`; `match a with b { case P with Q { … } }` matches
    multiple closed subjects.
  - `switch x { case 1, 2 then … default { … } }` — open scrutinees.

## Functions, Classes, Generics, `arena`, Async & Routes

- **Types & records:** `class P { let T x; mut T y; const T Z = 1 }` (`@ private`
  module-scoped including co-located `+++ faber test`, `@ internal`
  package-scoped; all fields must be visible for `P { … }` / `P { … } from p`);
  `interface I { const size D; fn f() → T }` (`implements` on classes and
  generic bounds); `union U { @ shared string msg; A { signed x }, B }`
  (construct `variant A { msg ← "m", x ← 1 } ∷ U`); `record<a: f32, b: signed>`
  (immutable, label-order-independent, converts 1:1 with matching `class` via
  `↦`); `enum E { Red = 0, Blue = 1 }`.
- **Generics `<T, size N, via V>`:**
  - Constrained numeric/bit params place the family word before the name:
    `<float F>`, `<decimal D>` (`d64`, `decimal[S]`, `decimal[W, S]`),
    `<signed I>` (`signed[2..=65535]`/`i8`..`i512`), `<unsigned U>`
    (`unsigned[1..=65535]`/`u8`..`u512`), `<bits B>` (`bits[1..=65535]`/`b8`..`b512`),
    `<word W>` (`bits[32 * N]`/`words[N]`), `<page P>` (`pages[N]`). Bare
    `<float>` or `<signed>` (without a param name) warns `W0068`.
  - Associated sizes: `M.D` in tensor/bounded brackets, `size M.D` in value and
    generic-argument slots (`E1570` without `size` marker on explicit call-site
    size args: `mk<signed, size 4>(xs)`).
- **Callable modifiers (postfix after params):**
  - `pure` (no host I/O or outer mutation), `readonly` (forbids `mut` params
    `E0987`; deep read-only receiver/params/captures `E0988`), `static` (no
    dynamic heap allocation `E1809`), `capture` (closures only — opt in to
    capturing outer bindings).
  - **`arena`** (contextual in `en` and `la`): runs a concrete synchronous
    function or class method in a pooled child arena (retaining up to 1 MiB
    warm), resets all scratch chunks on return, and promotes only the returned
    value or `⇥` error payload into the caller's arena (scalars, tensors,
    rodata, and parent-owned values pass through with zero copy). Composes with
    `pure` and `readonly`. Refused on interface methods (`E1964`), kernels
    (`E1965`), `answer` routes (`E1966`), closures (`E1967`), function types
    (`E1968`), `static`/`async`/`generator` (`E1969`), generic declarations
    (`E1970`), `mut` non-scalar params (`E1971`), `mut` receivers (`E1972`),
    non-promotable inputs (`E1973`) or exits (`E1974`), `thread` loops
    (`E1975`), and `do device` blocks (`E1976`).

```fab
import from "faber:console"

fn scratch_sum(signed seed) pure arena → signed {
    mut list<signed> tmp ← []

    for exclusive 8 let i {
        tmp.append(seed + i)
    }

    return tmp[0] + tmp[7]
}

main {
    mut signed acc ← 0

    for exclusive 10 let i {
        acc ← acc + scratch_sum(i)
    }

    console.out ⇇ "§\n"(acc)
}
```

- **Async & streams:** postures `async` (`→ async<T>` or `async<T ⇥ E>`),
  `generator` (`→ generator<T>`, collect via `g() ↦ list<T>`), `stream`
  (`→ stream<T>`). `main async { … }`, `let T x ↢ fut` / `let T x ← await fut`,
  `return await fut`, `yield await fut` (`stream` only). Discarding a failable
  promise is `E1820`.
- **Routes & channels (`answer` / `call` / `open`):**
  - Declare a Faber-served handler with `answer '<route>' (params) [generator] → R [⇥ E] { … }`,
    or a bodiless host-fulfilled contract with `answer '<route>' (params) external → R [⇥ E]`
    (`E1958` if `external` has a body; `E1960` if an overriding handler signature
    mismatches).
  - Every route must be scoped as `'@owner/pkg:op'` or declare its prefix in
    `[routes]` in `faber.toml` / `+++ toml` (`E1959` on undeclared prefix).
  - `call '<route>' [(arg)]` invokes a non-generator route directly for reply
    `R` (supports `⊥ fallback`, including `⊥ pass` for `void`; refused on
    `generator` routes with `E1963`; undeclared raw host routes materialize via
    `call 'mod:op' (args) ↦ T`). Built-in kernel routes use
    `faber:<family>/<op>` (for example `faber:http/listen`).
  - `open '<route>' [(arg)]` (la `aperi`) opens a `channel<O, R>` handle for
    streaming `generator` routes or bidirectional views.
- **Imports & Norma:** bare `import from "faber:console"` binds `console`;
  selective `import from "faber:fs" let { read_file }`; re-export
  `import from "./types" public User`; target-native
  `import python "math" py_math`. Norma module names are always English
  (`faber:fs`, `faber:console`; Latin paths are `E1739`); `norma:<mod>` remains an accepted alias
  (`norma:math` / `faber:math` retired `E1873`).
- **File sections & `@ faber` directives:**
  - Sections: `+++ toml` (line 1), `+++ license <id>`, `+++ latex explain`,
    `+++ faber`, `+++ faber test` (co-located tests seeing file `@ public`
    exports and same-file `@ private` class members), `+++ text|json|jsonl|base64 stdin|stdout|stderr`,
    `+++ sexp hir|air|mir|kir|lir`, `+++ lean model|proof`, and repeatable
    terminal `+++ signature <alg> <digest>:<hex>` (`E1977` no non-signature
    section after it; `E1978` immutable under mutation).
  - Compiler directives use `@ faber allow|warn|deny(...)`, `@ faber lane "air"`,
    `@ faber deprecated`, `@ faber kernel { suffix = "<ascii>" }` (unlocalized,
    kernels only; appends `_{suffix}` to emitted device entry symbols),
    `@ faber backward`, `@ faber contract` (legacy `@ radix` emits `I0010`). `@ unstable ["reason"]` permits bodiless stub
    signatures (`E1439` on use).

```fab
+++ toml
locale = "en"

+++ faber
@ public
fn clamp_nonneg(signed n) → unsigned {
    if n ≺ 0 then return 0

    return n ↦ unsigned ⊥ 0
}

+++ faber test
test "clamps negative inputs to zero" {
    assert clamp_nonneg(-5) ≡ 0
    assert clamp_nonneg(7) ≡ 7
}
```

## Kernels & Device Execution

- **Declaration:** `kernel name<T>(params) [relaxed|unsafe] [→ ret] [⇥ err] { … }`
  (shared helpers: `@ public fn helper(...) pure static → T`). Default tier
  preserves IEEE float semantics and unproven index checks; `relaxed` enables
  fast math/FTZ/reassociation; `unsafe` also permits dropping unproven index
  checks. `--safe` (or `[device] safe = true`) forces default tier;
  `--deterministic` forbids FMA contraction and reduction reordering.
- **Lane & group loops:** `for from xs at [r, c] thread lane let v { … }` maps
  independent coordinates across device lanes; `thread group` admits a top-level
  single-source full-rank group loop (`E0883` nested, `E0628` in reduce/scan).
  `continue at [r, c]` ends only the current lane using its full atomic
  coordinate group (partial/reordered is `E2034`, `break at [r, c]` is `E0847`,
  targeting an outer coordinate is `E2035`).
  `return thread` ends only the current lane (no value; outside a lane is
  `E1038`, with value `E1039`, in closure/reduction `E1036`). Placement checks
  are target-independent; the Rust backend lowers `return thread` on sequential
  lane walks, while backends without lowering support refuse it with `E1037`
  (`return_thread_lowering_pending`).

```fab reject=E1038
fn run() → void {
    return thread
}

main {
    run()
}
```

- **Stencil neighbor views & in-place output:** bind shifted edge views
  (`src.shift([dr, dc]).edge<via wrap>()` / `clamp` / `reflect`) before the lane
  loop and index them at the lane coordinate — never `.materialize()` just to
  read neighbors (see `references/grammar.md#stencil-neighbor-views`). Write
  output tensors with `out[[r, c]] ← v` or whole-tensor `out ⇇ a ⋅ b` (never
  rebind a `mut` kernel tensor param with `←`, `E1561`).
- **Reshape views:** `x.view<tf32[1, D]>()` preserves element type and count;
  dominating `assert H * DH ≡ QD` or `if H * DH ≡ QD` proves split symbolic
  counts (`E1274` if unproven).
- **Device regions & scopes:** `do batch { … } catch e { … }` defers kernel
  fault delivery to block exit; `do device { … } catch e { … }` additionally
  checks device residency (no host I/O, host alloc `E0688`, or host read of
  device values `E0689`); `do eligible { … }` grants placement permission to
  device-eligible ordinary callees. At most one runtime modifier (`batch`,
  `device`, `eligible`) per `do`, composable with `pure`/`readonly`/`static`
  (`E0363`).
- **Devices & numerics:** omitted `--device` defaults to `cpu`; pass
  `--device metal|cuda|amd` explicitly for GPU execution. `i64`/`u64`/`d64` are
  legal in kernels; `f64` runs on CPU and CUDA (Metal/WGSL/AMD refuse it without
  silent narrowing). Host-free kernels may declare `⇥ string` (`E0693` for other
  error types).

## Performance Essentials

Before designing a benchmark, optimizing a workload or reporting performance,
read the [benchmark standard](../release/faber/BENCHMARKS.md)
(`faber skill read faber BENCHMARKS.md`). Report useful throughput against
the theoretical hardware ceiling and investigate results below yellow in
the selected mode (production or research).

Full benchmark tables, GPU/cluster scaling, and memory-layout proofs live in
[`references/performance.md`](references/performance.md). Apply these
high-leverage habits from turn one:

1. **Mark loop-called scratch builders `arena`:** `fn build(...) arena → T`
   reuses pooled `<= 1 MiB` child arenas and promotes only the returned exit
   graph — with **zero promotion overhead** when returning scalars or tensors.
2. **Use `unsigned` for non-negative domains:** counts, sizes, indices, and
   extents typed `unsigned` let lowering drop negative-domain checks.
3. **Avoid 3+-operator `signed` chains in hot loops (`wide_limbs` 24× cliff):**
   chaining 3+ `signed` operators in one hot expression can widen intermediates
   to `i128` / `__faber_clif_v1_wide_limbs_binop` (**~24× slower** even at
   `llvm -O3`). Keep hot integer expressions to 2 operands per typed store, use
   narrower proven widths/`unsigned`, and audit hot modules with
   `faber cost <path>` (or `faber cost --min-class C1 <path>`).
4. **Let `MirValidationContext` elide checks via `flow_range`:** explicit loop
   and branch guards (`if i ≺ n`, `while`/`until` bounds, `for exclusive n`)
   propagate proven intervals directly into `radix-lir-lower`, automatically
   eliding overflow traps, div/mod zero/overflow checks, pow2 shifts (even on
   negative `signed`), narrowing checks, and `.at()`/`.slice()` bounds checks.
5. **Prefer zero-copy text and packed bytes:**
   - `s.bytes()` borrows UTF-8 bytes in O(1) (`ref list<b8>`) without copying.
   - `list<b8>` uses `PackedByteList` (**1 B/elem**, 16× smaller than
     polymorphic 16 B `List` cells) and decodes directly into dense/packed
     tensors.
   - `list<string>.join(sep)` is `O(total_len)` instead of quadratic `+` loops;
     Model A strings `≤ 64 B` store inline without pinning parent buffers.
6. **Tensor & GPU hot paths:**
   - Shared-input GEMV (`out ⇇ w ⋅ x`) fuses **`f32`, `f16`, and `bf16`**
     weights with `CrossLaneFold::Defined` and drops GEMV fault sites;
     `DenseKind::F16`/`BF16` store natively at 2 B/elem without redundant host
     zero-fill.
   - Keep steady-state GPU loops inside `do device` for zero steady-loop
     allocation after iteration 1; `TensorRegistry` triggers GC at 256 MiB of
     new distinct backing bytes.
7. **Choose the right backend & inspect emitted target code:**
   - **`clif` / `clif-jit` (default):** fastest dev compile and test turnaround.
   - **`faber build -t llvm`:** **2.0×–3.85× faster runtime** and **~30%
     smaller binaries** than `clif`. Note: `--release` currently maps to `O2`;
     for peak `-O3`, set `[target.llvm] opt = "O3"` in `faber.toml` and omit
     `--release`.
   - **`faber build -t isa` / `faber run -t isa`:** fast zero-LLVM native
     builds with compact binaries and low RSS.
   - **Read generated target code directly:** use `faber emit -t lir|llvm|isa|rust`
     (add `--asm` for ISA assembly) to catch hidden `wide_limbs` calls,
     unelided traps, or redundant copies that green tests won't flag.
8. **Respect the default-on v2 IR cache:** `target/faber/ir/v2` gives
   `7.6×`–`77.9×` warm compile speedups automatically. Always pass
   **`--no-ir-cache`** when measuring cold compile times, and inspect/clean with
   `faber cache status|clean|gc|doctor`.

## Active Lints Quick Reference

Promote warnings via `--deny <CODE>` (or `[diagnostics]` in `faber.toml`);
suppress intentionally with `@ faber allow(W####)`.

| Code | Meaning & Fix |
| --- | --- |
| `W0001` | Identifier is an accent/width variant of an active-pack keyword |
| `W0002` | Undeclared file locale reads as another locale (add `locale = "…"` frontmatter) |
| `W0003` | Identifier mixes scripts (e.g. Cyrillic look-alike in Latin name) |
| `W0039` | Unbounded `string` scalar index walks UTF-8 and traps on non-ASCII (use `ascii`, `.bytes()`, or slice/iteration) |
| `W0046` | Nesting-weighted cognitive complexity exceeds budget (default **12**; tune `[check] complexity-budget`, `0` disables, gate with `faber check --deny W0046`) |
| `W0053`, `W0061`, `W0062` | Device-intent performance lints (active inside `kernel`, `do device`, `do batch`; silent in plain host code) |
| `W0055` | Escaped `\"` inside `"…"` — rewrite with raw guillemets `«…»` |
| `W0059` | Retired import binding form (use bare `import from "…"` or `let name` / `let { … }`) |
| `W0064` | Deprecated I/O keyword (`print`/`write`/`warn`/`debug`/`read line`) — use `faber:console` (`console.out ⇇ "§\n"(x)`, `console.read_line()`) |
| `W0065` | Redundant `≅` when both operand types already match — prefer `≡` |
| `W0066` | Discarded expression statement with no effect |
| `W0067` | Identifier visually confusable with another identifier in the same scope |
| `W0068` | Bare `<float>` / `<signed>` generic type parameter without name (did you mean `<float F>` / `<signed I>`?) |
| `W0069` | Postfix delimiter continues on a new line without deeper indentation |
| `W0070` | File header comment exceeds budget (default **10 lines**; `[check] header-comment-budget`) |
| `W0071` | License boilerplate in comments — move to `+++ license <type>` section |
| `W0072` | Unit-step `for ∞` counter loop over a known range — use `for range` / `for exclusive` |
| `W0073` | Repeated equality/inequality comparisons against one value — use `∈` / `∉` |

## CLI, `fsh`, Formatting & Verification

### Core Commands

```bash
faber check [path]                       # semantic check (defaults to `.`; `-` for import-free stdin)
faber check --deny W0046 [path]          # enforce cognitive-complexity budget
faber check --device cpu|metal|cuda      # check device image + I0001–I0007 placement advice
faber run [path] [-- args...]            # run on Cranelift JIT (`clif-jit` default; `-t go|swift|python|isa`)
faber run [path] --device metal          # explicit GPU dispatch (`cpu` default; also `cuda`, `amd`, `--threads N`, `--safe`)
faber build [path]                       # build native executable (`clif` default; `-t llvm|isa|rust|c|go|swift|ts|python|metal|fhir`)
faber build [path] -t llvm --no-ir-cache # cold LLVM build (`--with-tests` for plugins supporting test emission)
faber test [path]                        # run `+++ faber test` and `*.proba` on `clif-jit` (`-j N`, `--forbid-only`, `--fail-fast`, `--json`, `--device cpu`)
faber emit [path] -t lir|llvm|isa|rust   # emit target/IR text to stdout (`--asm`, `--kir-target metal|nvptx|amdgcn|wgsl|cranelift`, `--cache`)
faber format [path] --common --write     # idiomatic middle-ground format (`--preserve` default, `--canonical`, `--compact`, `--width N`; `--check` report-only)
faber convert [path] --to la --write     # translate reader locale surface (`--from`, `--stdout`, `--check` report-only)
faber migrate [path] --list              # list/apply edition/deprecation migrations (`--id`, `--to-edition`, `--write`)
faber doc norma                          # list stdlib modules (`faber doc faber:<module>` for APIs)
faber explain <term|glyph|code>          # reference & diagnostics (`--list`, `--codes`, `--grammar <id>`, `--path <p>`, `--export`)
faber corpus list|search|show|run        # embedded or on-disk corpus (`--diagnostic E####`, `--domain`, `--category`, `--case`, `--filter`)
faber corpus emit <id> -t <target>       # built-in emit targets: `faber`, `metal`, `ptx-text`, `clif`, `hir`, `air`, `mir`, `kir`, `lir`, `fhir`
faber cost [path] [--min-class C1]       # static MIR cost-class audit (`--json`)
faber cache status|clean|gc|doctor       # manage package-local v2 IR cache (`target/faber/ir/v2`)
faber ir export-dual|strip-dual|export-standalone # out-of-place HIR document export (`--allow-unsigned-copy` if signed)
faber lsp                                # built-in Language Server Protocol server over stdio
faber mcp serve                          # built-in read-only MCP server over stdio
faber targets [--json]                   # live backend/plugin capability matrix
faber init [dir] / faber doctor          # scaffold package / inspect library home & embedded Norma
```

### Scripts & Interactive Snippets (`fsh` / `faber shell`)

`fsh` (symlink to `faber shell`) executes `.fab` or extensionless scripts and
one-liners directly on the Cranelift JIT with clean stderr and Python-style
argument passing (everything after the script, `-c`, `-e`, or `-` goes verbatim
to `faber:process.argv()`):

```bash
fsh script.fab --flag value              # run script; trailing flags go to process.argv()
fsh -c 'import from "faber:console"
console.out ⇇ "§\n"(1 + 2)'              # wrap statements in active locale entry block (imports stay top-level)
fsh -l la -c 'importa ex "faber:console"
console.out ⇇ "salve\n"'                 # explicit reader locale (`-l` / `--locale`)
fsh -e 'import from "faber:console"
main { console.out ⇇ "42\n" }'           # run complete program verbatim (`-` or piped stdin reads raw program)
```

Pre-source options (`-l`/`--locale`, `--library-home`, `--device`) precede the
source selector. Scripts may begin with a line-1 `#!/usr/bin/env fsh` shebang
directly before `+++ toml` and include co-located `+++ faber test` cases
runnable via `faber test <script>`:

```fab
#!/usr/bin/env fsh
+++ toml
locale = "en"

+++ faber
import from "faber:process"
import from "faber:console"

main {
    let list<string> argv ← process.argv()
    console.out ⇇ "args: §\n"(argv.length())
}
```

Running bare `fsh` on a TTY opens a **paste-first sandbox** (bracketed paste
strips markdown fences automatically, runs each paste in an isolated `clif-jit`
child with Ctrl-C safety, supports `:rerun [ARGS]`, `:save <PATH>`, `:test`,
`:locale [ID]`, `:paste` / `:run` / `:cancel`, `:help`, `:quit`).

### Formatting Styles, Diagnostics & Exit Codes

- **Format styles** (`--preserve` default, `--common`, `--canonical`, `--compact`;
  settable via `[format] style` and `[format] width` in `faber.toml`): use
  `--common` for libraries and ordinary packages (expanded containers
  `list<b8>` / `tensor<f32, [4, 2]>`, bare scalar widths `u8`/`f32`/`b8`,
  bare marker annotations `@ public`, braced key-value annotations, `then <stmt>`
  only on simple single-line `if`/`guard` exits and `case` arms, `∴ expr` on
  expression closures and single-return reductions). See
  `references/grammar.md#formatting-style-modes` for full `--canonical`/`--compact`
  rules.
- **Diagnostics:** expanded message + help + span by default (`--no-diagnostics`
  for compact `error[E####]`; `--diagnostics-locale <id>` sets prose language
  independently of code locale).
- **Tool exit statuses** (a run program's own exit status passes through):
  `0` ok, `1` test failure / format drift / unclassified error, `64` bad CLI
  args, `65` source error (or `--deny` warning), `66` unreadable input, `69`
  unavailable target/feature, `70` internal serialization/render failure, `73`
  unwritable output, `78` bad manifest/locale/corpus config.

## Canon, References & Fast Checks

**Canon order:** (1) `grammar/sources/source.fg`, (2) `corpus/reference/`, (3)
`crates/faber/` (`--help` is live truth), (4) `native/norma/src/`, (5)
`faber targets`. Public docs: https://faberlang.org and
https://faberlang.org/llms.txt (live repo wins if they disagree).

**Deep references (load only when needed):**
- `references/grammar.md` — full construct grammar, ownership/newline minutiae, stencil views, intrinsics, sections, format modes
- `references/performance.md` — benchmark receipts, arena/GC internals, LIR elisions, GEMV/Metal/cluster scaling, IR cache
- `references/operators.md` — full operator table, 19-tier precedence, tensor glyphs, bit methods, `@ conversion` seam law
- `references/idioms.md` — idiomatic Faber style and `faber-idiom-review` rubric
- `references/patterns.md` — good/bad review pattern library
- `references/locales.md` — locale pack schema, resolution precedence, diagnosis
- `references/examples.md` — corpus layout and verified exemplar entry points

**Fast checks before answering or finishing:**
1. Active code locale resolved (CLI `--locale` → frontmatter → `[locale]` → `en`) and every spelling drawn from that single pack?
2. `console.out ⇇ "§\n"(x)` used for standard output and `faber check` + `faber format --common --write` run?
3. `W0046` / `W0055` / `W0064`–`W0073` clean and hot loops checked for `arena`, `unsigned`, `wide_limbs`, and `s.bytes()`?
4. Unfamiliar syntax verified against `grammar/sources/source.fg` and a real `corpus/reference/` exemplar rather than guessed?
