# Faber Idioms & Review Pass

Use this file to write natural, idiomatic Faber and to run the canonical review
pass (`faber-idiom-review`). Grammar and type laws live in `SKILL.md`,
`references/grammar.md`, and `references/operators.md`; performance and codegen
mechanics live in `references/performance.md`; concrete good/bad style pairs
live in `references/patterns.md`.

Locale convention: prose uses `en` spellings with `(la …)` glosses where
helpful for corpus/diagnostic lookups. Every `fab` fence passes `faber check`
on the default `en` surface; `text` fences show fragments or ✗/✓ contrasts.
Never mix locales in one file.

Primary authorities: `corpus/` (search frontmatter `explains`),
`grammar/sources/source.fg`, `native/norma/src/`, and the live compiler.

---

## 1. Core Authoring Idioms

Faber is explicit, mechanical, and keyword-forward: construct-leading keywords,
type-first declarations, small direct blocks, and visible control flow over
compressed cleverness.

### Default Console Output (`console.out ⇇` vs `console.print`)

Standardize program output on bare `import from "faber:console"` (which binds
`console` implicitly — no `let console` needed) and the raw sink operator
`console.out ⇇ "§\n"(x)` (and `console.err ⇇ "§\n"(x)` for stderr):

| Form | Newline | Error channel | When to use |
| --- | :---: | --- | --- |
| `console.out ⇇ "§\n"(x)` / `console.err ⇇ "§\n"(x)` | Raw (write `\n`) | **Traps on write failure** (no `⇥` required) | **Default** for apps, CLI output, scripts, tests, and infallible helpers. |
| `console.print("…")` / `console.warn_line("…")` | Appends `\n` | **`⇥ fault.IoFault`** | When callers explicitly handle or propagate `IoFault`. |
| `console.out.sink("…")` / `console.err.sink("…")` | Raw | **`⇥ fault.IoFault`** | Raw streaming writes when callers handle `IoFault`. |
| Bare `print x` | Appends `\n` | — | **Deprecated (`W0064`)** — do not write in new code. |

Writing `console.out "text"` without `⇇` writes nothing and warns `W0066`
(`console.out` is a `ConsoleOut` sink value, not a callable).

### Modern Language Idioms to Reach For First

- **`unsigned` for non-negative domains:** Use `unsigned` for counts, sizes,
  lengths, and indices that cannot be negative — it encodes a non-negative
  domain invariant (never C wrapping) so the compiler omits negative-domain
  checks. Reserve `signed` for values that can be negative.
- **Scoped `arena` functions & methods:** Add `arena` after the parameter list
  on scratch-heavy synchronous helpers (`fn summarize(signed seed) pure arena →
  signed`) to isolate temporary records, strings, lists, maps, regexes, and
  `inf` values in a pooled child arena and promote only the exit value (see
  `references/performance.md` §3 and `corpus/reference/modifier/arena/arena.fab`).
- **Zero-copy `s.bytes()`:** Borrow `string` or `ascii` storage (unbounded or
  exact-length) in O(1) as `ref list<b8>` without copying or allocating.
- **`string[N]` / `ascii[N]` vs bounded buffers:** Exact-length `string[N]` and
  `ascii[N]` are **immutable fixed-length text values** — they share bytes
  cleanly and do **not** trigger `E1666`. Only mutable bounded buffers
  (`list<T, [N]>`, upper-bounded `list<T, [lo…hi]>`, `list<b8, [N]>`,
  `queue<T, [N]>`, `stack<T, [N]>`) require `copy`/`own`/`ref` on binds from a
  named place (`E1666`).
- **Unit literal `pass` & `⊥ pass`:** `pass` (la `tacet`) is both the empty
  statement and the unit literal of `void`. Discard a failable `void` call
  explicitly with `flush() ⊥ pass`.
- **Host capability routes (`open` vs `call`):** `call '<route>' (...)` awaits
  one direct reply `R` (refuses generator routes with `E1963`); `open '<route>'`
  (la `aperi`) opens a `channel<O, R>` for streaming routes. Unscoped routes
  must resolve via `[routes]` in `faber.toml` or `@owner/pkg:op` (`E1959`).
- **Conversion-directed assignment (`↤`):** When the destination already fixes
  the target type, write `let tensor<f32, [4]> w ↤ [1.0, 1.5, 2.0, -3.0]` or
  `count ↤ "42" ⊥ 0` instead of repeating `↦ T`. Keep `↦` when there is no
  typed destination (`let _`, call arguments, sub-expressions). `↤` is
  right-associative and `⊥` binds to the nearest `↤`:

```fab
import from "faber:console"

main {
    let signed total ↤ "7"
    let tensor<f32, [4]> weights ↤ [1.0, 1.5, 2.0, -3.0]
    let list<b8> raw ↤ weights via le
    mut signed count ← 0
    count ↤ "x" ⊥ 0
    console.out ⇇ "§ § §\n"(total, raw.length(), count)
}
```

- **Opt-in big integers (`inf`):** Nothing widens to `inf` implicitly; declare
  `inf` or convert `↦ inf` only when arbitrary-precision arithmetic is the
  point, then narrow back with a checked `↦` (`corpus/reference/type/inf/inf.fab`).
- **Numeric sugar by context:** Always write bare scalar widths (`i32`, `u8`,
  `f32`, `inf`). Use long container names (`list<f32>`, `tensor<f32, [2, 2]>`)
  in general code, and collection sugar (`lf32`, `tf32[2, 2]`, `lb8`) in
  numeric/tensor-primary modules matching the surrounding file.
- **Type hole `_` vs name hole `?`:** `_` fills type/shape slots (`let _ x ←
  …`, `tf32[_]`, `case _`); `?` discards a positional name slot (`let signed ?
  ← …`, `fn f(signed ?)`, `let [head, ?] ← pair`, `for from xs let ?`).
- **Scripts (`fsh`) & co-located tests (`+++ faber test`):** Prefer Faber
  scripts executed directly on the Cranelift JIT via **`fsh`** (`#!/usr/bin/env
  fsh` on line 1 before `+++ toml`, `fsh script.fab --flag value`, `fsh -c`,
  `fsh -e`) over Python or ad-hoc JavaScript/Node. For Faber packages, stdlib,
  emitters, and tools, co-locate tests inside the source file using a
  `+++ faber test` section runnable with `faber test`; use separate `.proba`
  files only when splitting large package suites.
- **Inspect generated target code:** For performance-sensitive changes, audit
  `faber cost <file>` and `faber emit -t lir|llvm|isa|rust <file>` before and
  after rather than guessing from source (see `references/performance.md`).

---

## 2. Formatting (`--common`) & Compiler-Enforced Style Lints

### Formatting & fast verification workflow

Always format changed `.fab` files in **`--common`** mode and enforce the
complexity budget using the **installed `faber` binary** (do not rebuild the
compiler via Cargo for Faber-only work):

```sh
faber format --common --write "$file"
faber check --library-home native --deny W0046 "$file"
```

Four formatter styles (`[format] style` in `faber.toml`, overridden by CLI
flags; `--width N` opts into wrapping):

- **`--common` (idiomatic default for packages & stdlib):**
  - Expanded container/complex types with bare scalar widths; bare valueless
    marker annotations (`@ public`) with braced value annotations (`@ doc { … }`).
  - Stroustrup same-line opening braces, 4-space indent, same-line `{}` empty
    blocks, inline `#` comments preserved.
  - **Early-exit guards use `then <stmt>`:** standalone `if` guards and `guard`
    clauses with simple conditions and a single `return`/`throw`/`break`/`continue`
    that fits the wrap width format as `if x ≺ 0 then return -1` (and `if stop
    then return` for void). Multi-branch `if`/`elif`/`else` chains and named
    functions/methods stay braced; `switch`/`match` arms may use `then <stmt>`.
  - **`∴ expr` is reserved for expression closures and single-return reductions**
    (`xs.map(fn (signed x) ∴ x * 2)`, `∑ from xs let x ∴ x * x`).
  - Template sugar `"…"(x)` for eligible string-concat chains; `↑`/`↓` integer
    step updates; author-preserved `← await`/`↢` and `sin x`/`x.sin()`.
- **`preserve` (formatter default without flag):** layout and vertical rhythm
  only (tight members, blank lines around blocks/nested fns, uncuddled
  `else`/`elif`/`catch`).
- **`--canonical`:** completely whitespace-irrelevant explicit Faber (always-braced
  bodies with `pass`, `x.sin()`, `↤`, safe `«…»`, explicit `← await`, promoted
  comments).
- **`--compact`:** lossless shorthand dual (`∴`/`then` single-return bodies,
  fused sugar `tf32`/`cf32`/`lb8`, prefix math `sin x`, `↢`).

### Compiler-Enforced Style & Advisory Lints

| Code | Trigger | Idiomatic Fix |
| --- | --- | --- |
| `W0039` | Indexing unbounded `string[i]` (walks UTF-8, traps on non-ASCII) | Use `ascii`/`ascii[N]` for O(1) indexing, or `for from s let ch` for Unicode scalars. |
| `W0046` | Cognitive complexity exceeds budget (default **12**; `[check] complexity-budget` / `kernel-complexity-budget`, `0` disables) | Flatten nesting with **depth-0 early-exit guards** (cost **0**!) and inline `⊥`/coalesce (cost **0**), or extract helpers. Six buckets sum to the score: `branches_guards`, `nesting`, `loops_scans`, `logical` (Cap2 `and`/`or`), `handlers`, `closures`. |
| `W0047` | `@ public` on a class member | Drop it — class members are public by default (use `@ private` to hide). |
| `W0049` | Leading `_` on a function name (`fn _helper`) | Drop `_` — declarations are private by default without `@ public`. |
| `W0055` | Escaped `\"` inside `"…"` | Use guillemets `«she said "hi"»`. |
| `W0056` | Mixing plain `§` and numbered `§0` template holes | Number every hole or use named holes `"§{k}"(k: v)`. |
| `W0059` | Retired import binding form (e.g. `import from "faber:json" <mod> as <alias>`) | Use bare `import from "faber:json"`, or `let name` / `let { a as b }`. |
| `W0064` | Deprecated bare `print x` statement | Use `console.out ⇇ "§\n"(x)` after `import from "faber:console"`. |
| `W0065` | Redundant `≅` when both operand types already match | Use strict `≡`. |
| `W0066` | Discarded pure expression (e.g. `console.out "hi"`) | Bind, return, or use the sink operator (`console.out ⇇ "hi\n"`). |
| `W0067` | Visually confusable identifier in the same scope | Rename to an unambiguous identifier. |
| `W0068` | Generic type param named after a bare numeric keyword (`<float>`) | Name the parameter explicitly (`<float T>` or `<T>`). |
| `W0069` | Postfix continuation on a new line without deeper indentation | Indent continuation deeper than the statement start. |
| `W0070` | Top-of-file header comment exceeds 10 lines (`[check] header-comment-budget`) | Keep file charters ≤ 10 lines; move extended prose/math to `+++ latex explain`. |
| `W0071` | License/SPDX boilerplate inside `#` comments | Move to a `+++ license` section. |
| `W0072` | Unit-step `for ∞` counter loop over a known span | Rewrite as `for exclusive n let i` / `for range a ‥ b let i`. |
| `W0073` | Repeated `≡` / `≢` chain against one value (`x ≡ a or x ≡ b`) | Use membership `x ∈ [a, b]` / `x ∉ [a, b]`. |

*(Device-intent performance lints `W0053`, `W0061`, `W0062` are documented in
`references/performance.md` §6.)*

---

## 3. Stdlib, Packages & Semantic Tone

### Norma standard library (`faber:<module>` / `norma:<module>`)

- Discover the live public module surface with **`faber doc norma`** (122
  modules across **26 user-facing namespaces** — including nested modules such
  as `fs/lock`, `fs/path`, `http/{client,server,headers,request,response,chunked,sse}`,
  `net/unix`, `json/*`, `toml/*` — plus **9 compiler/IR/emitter namespaces**:
  `air`, `emitter`, `hir`, `ir`, `isa`, `kir`, `lir`, `mir`, `object`). Never
  assume a flat `*.fab` glob is the module list.
- `norma:math` is retired (`E1873`): use float/math glyphs and methods (`√ x`,
  `π`, `x.sin()`, `x.power(y)`, `x ⊔ lo ⊓ hi`).
- `faber:crypto`: `crypto.digest<via sha256|sha384|sha512>(data)`,
  `crypto.hmac<via sha256>(key, data)` (`⇥ string`), and `crypto.verify_ed25519`.
- `faber:db`: SQLite `Connection`, `Transaction`, `PreparedWrite`, and owned
  `RowCursor` (`⇥ DbFault`, where `DbFault` is a `class`). Reuse prepared writes
  with bound parameters; uncommitted transactions roll back on scope exit.
- `faber:deque`: `Deque<T>` is constructed via `deque.empty<T>()` /
  `deque.from_list(xs)` and mutated via `.append(v)` / `.prepend(v)` /
  `.pop_front()` / `.pop_back()`.

### Packages & CLI contracts

- Package authority is `faber.toml` (`[package]`, `[paths]`, `[build]`,
  `[locale]`, `[library]`, `[device]`, `[product]`, `[target.*]`,
  `[dependencies]`, `[dispatch]`, `[check]`, `[format]`, `[routes]`,
  `[workspace]`, `[emitter]`, `[lifter]`; unknown keys fail closed).
- `faber check`/`build`/`run`/`test`/`emit`/`format`/`convert` show full
  diagnostics by default (`--no-diagnostics` for compact text).
- Exit statuses: `0` ok, `1` failed tests/format drift, `64` bad args, `65`
  source error, `66` missing input, `69` unavailable support, `70` internal
  failure, `73` unwritable output, `78` bad config; program exit status passes
  through on `run`.
- `faber run` executes on `clif-jit` by default (zero MIR interpreter;
  `--device` defaults to `cpu`). `faber test --only-in NAME` filters suites;
  kernel tests accept `--device cpu --threads N`.

### Semantic tone & naming rhythm

Keep Faber's exact construct distinctions visible — never flatten them into
generic "type", "class", or "match" prose:

- `let` (write-once) vs `mut` (writable) vs `ref` (re-pointable read-only alias
  on aliasing containers/classes; freezing read-only view on bounded buffers;
  refused `E0739` on scalars/`vector`/`matrix`) vs `const` (compile-time `=`).
- `class` vs `interface`; `enum` vs `union` (tagged); `switch` (open value
  dispatch) vs `match` (closed unions/enums only, `E0870`).
- `T ∪ none` (nullable value) vs `optional` (omittable `class` field only;
  omittable parameters use `T ∪ none x coalesce null`).
- `async` / `generator` / `stream` postures (after parameter list) vs sync `fn`.
- JSON literals `{ "key": constant }` vs runtime construction `Type { f ← v }`,
  `_ { f ← v }`, or bare `{ f ← v }`.
- Naming: `snake_case` functions, locals, and fields; `PascalCase` types,
  unions, and variants; `SCREAMING_SNAKE` module constants; short, semantically
  sharp names (`name`, `item`, `word`, `row`).

---

## 4. Say the Shape, Not the Accumulator

Language models default to C/Python accumulator loops because those languages
lack expression-level folds, lockstep iteration, and tensor glyphs. In Faber,
language constructs carry shape directly into MIR and KIR kernel plans (for
example, `a ⋅ b` lowers through `CollectionKernelPlan::TiledMatMul` and GEMV
fusion), whereas a hand-rolled loop freezes one imperative shape.

### Tensor & vector glyph operators

Use glyphs instead of method-call twins (`a.matmul(b)`, `a.added(b)`,
`a.transpose()`):

| Glyph | Operation | Notes |
| --- | --- | --- |
| `⋅` | dot / matmul | Rank-dispatched: vector `⋅` vector → dot; rank-2 `⋅` rank-2 → matmul; `(N,K) ⋅ (K,)` → GEMV. |
| `⊗` | outer product | Builds a register matrix from two vectors. |
| `⊙` / `⊘` | Hadamard `*` / `/` | Elementwise product / divide (`tensor * tensor` is `E1282`). |
| `×` | 3-vector cross | Cross product on length-3 vectors. |
| `⊺` | postfix transpose | Swaps last two axes on rank ≥ 2 (`[M, N] → [N, M]`); rank-1 is `E1162`. |

```fab
import from "faber:console"

main {
    let vf32[3] a ↤ [1.0, 2.0, 3.0]
    let vf32[3] b ↤ [4.0, 5.0, 6.0]
    let _ dot ← a ⋅ b
    let _ outer ← a ⊗ b
    let _ had ← a ⊙ b
    let _ gram ← outer ⋅ outer ⊺
    console.out ⇇ "§ § §\n"(dot, had, gram)
}
```

### Construct selection before any loop

| Intent / Hand-rolled habit | Idiomatic Faber construct |
| --- | --- |
| Ordered prefix sums/folds | `scan via sum from xs at [i] thread lane let x { return x }` (`total inclusive\|exclusive`, `corpus/behavior/scan/`) |
| Sum, product, all, any, count, min, max over tensor/range | `reduce via sum\|product\|all\|any\|count\|min\|max from …` or `∑ ∏ ∀ ∃` with `∴ expr` (`corpus/reference/concept/reducta-glyph-en/`) |
| Pure sequential state fold with early stop | `reduce <head> carry <init> as <state> let x { … stop }` |
| List fold / transform / filter / first match | `xs.reduce(fn (signed a, signed x) ∴ … , init)`, `.map(…)`, `.filter(…)`, `.find(…)` |
| Best index scan loop (`-1` sentinel) | `xs.argmax() coalesce 0` / `xs.argmin() coalesce 0` (returns `signed ∪ none`, lowest index wins ties) |
| Append whole list in place | `xs.extend(ys)` (unbounded `mut list<T>`) |
| Element walk with coordinates | `for from grid at [r, c] let cell` (never re-derive extents to index) |
| Walk aligned lists together | Lockstep `for from a with b let x with y` (fail-closed equal-length proof, `corpus/reference/keyword/itera/lockstep-n2.fab`) |
| Lockstep tensor/range reduction | `reduce via sum from a with b let x with y { return x * y }` |
| Zero-start / descending range walk | `for exclusive n` / `for inclusive n`; descending uses **`for reverse a ‥ b`** / **`for reverse a … b`** (two-bound `for range` is strictly ascending) |
| Sorted search / top-k / permutation | `xs.bisect(v)`, `xs.argsort()`, `xs.topk(k)` |
| Pairwise clamp / extrema | Infix `a ⊔ b` / `a ⊓ b` (`xs ⊔ lo ⊓ hi`) |

### Container walks preserve the bound (`canon-violation`)

Re-deriving a shaped container's extent into `for exclusive rows` and manually
computing `i * cols + j` is a **lost static fact** (`canon-violation`): it
severs the loop from the container, defeats bounds proofs and unrolling, and
hides out-of-bounds bugs behind `get(...) coalesce`. Walk the container
directly and put any triangular/causal filter in the body
(`corpus/reference/keyword/itera/apud-rank2-matrix.fab`,
`apud-index-causal.fab`):

```fab
import from "faber:console"

@ public
fn walk_upper(matrix<f32, [2, 3]> grid) → void {
    for from grid at [r, c] let cell {
        if r ≼ c {
            console.out ⇇ "§ § §\n"(r, c, cell)
        }
    }
}
```

Keep `for range` for genuinely count-like loops (protocol steps, retry counts,
numeric series with no container being walked).

### Error-conversion seams: delete administrative wrappers

At an administrative alias/re-export boundary, declare one `@ conversion`
function and propagate the failable call directly instead of wrapping every
call in `do`/`catch` (`native/norma/exempla/error-conversio/`). At a trust
boundary, keep an explicit `match err` in the conversion body so every source
variant is accounted for deliberately. Missing pairs fail closed (`E1136`).

```fab
@ public
union WireError {
    @ shared
    string message

    Invalid
}

@ public
union BoundaryError {
    @ shared
    string message

    WireFailure { WireError inner }
}

@ public
@ conversion
fn from_wire_error(WireError err) → BoundaryError {
    return variant WireFailure { message ← err.message, inner ← err }
}

fn read_wire() → string ⇥ WireError {
    throw variant Invalid { message ← "wire rejected" }
}

@ public
fn inspect() → string ⇥ BoundaryError {
    return read_wire()
}
```

### Easy-to-miss constructs worth using

- **`@ shared` on tagged unions (`corpus/reference/annotation/commune/commune.fab`):**
  Put fields common to every variant in an `@ shared` block so callers read
  `err.message` directly instead of writing a `match` getter.
- **`require` & `reject` (`corpus/reference/keyword/requirit/requirit.fab`, `reice/reice.fab`):**
  `require cond throw err` throws when false; `reject cond throw err` throws
  when true (eliminating negated `require ¬(p)` guards). Both require `⇥ E`.
- **Labeled tuples (`corpus/reference/keyword/iuncta/labeled-elements.fab`):**
  `tuple<gx: f32, gw: f32>` gives self-documenting `.gx` / `let { gx, gw }`
  access while erasing to ordinary tuple identity.
- **Precision-tagged instants (`corpus/reference/keyword/instans/instans.fab`):**
  `instant`, `instant<ms>`, `instant<us>`, `instant<ns>` carry precision in the
  conversion contract (`↦`, never `∷`).
- **Tagged-union construction:** Always construct variants with
  `variant Tag { field ← value }` and unpack with `case Tag let field { … }`
  (`corpus/reference/operator-group/cup/unio.fab`).

---

## 5. Canonical Review Pass (`faber-idiom-review`)

This rubric governs `faber-idiom-review` and manual reviews of packages,
exempla, stdlib, and applications. The pass is prescriptive — frequency in old
code never justifies a non-idiomatic pattern.

### Convert or record

Hunt hand-rolled loops, accumulators, counter walks, and manual wrappers in
changed `.fab` code and replace them when a covering construct exists. When a
site deliberately keeps an explicit loop (to preserve tie-breaking, avoid an
extra pass/allocation, or track coupled state), leave it in place with a brief
in-code reason (libraries may tag deliberate legacy keeps with `# legacy-L2:`
or `# legacy-L3:` — those are recorded, not findings). Never invent semantics
or regress performance solely to eliminate a loop.

### Scope

- **In scope:** Existing or modified `.fab` source (packages, exempla, Norma,
  emitters, scripts, applications) judged for idioms (`idioms.md`, `patterns.md`)
  and performance/codegen hygiene (`performance.md`).
- **Out of scope:** Compile/grammar/type errors (report separately as compile
  findings), compiler Rust source presentation (`skills/faberlang/`).

### Evidence ladder (strongest first)

1. **Documented rules** — `SKILL.md`, `references/idioms.md`, and
   `references/performance.md`.
2. **Live compiler lints & corpus/Norma exemplars** — active `W####`
   diagnostics, `corpus/` (by frontmatter `explains`), and `native/norma/src/`.
3. **Pattern library entries** — `references/patterns.md`, each carrying a
   severity and verifiable `Evidence:` line.

A suspicion backed by none of these is an **`observation`**, never an asserted
finding. When prose and the live tree disagree, the live tree wins.

### Review procedure

1. **Locale first.** Resolve the file's locale (`--locale`, `+++ toml`
   frontmatter, `faber.toml [locale]`, default `en`). Never flag a pack
   spelling as non-idiomatic before resolving the locale.
2. **Separate law from style.** Run installed `faber` directly (never rebuild
   via Cargo for `.fab` reviews):
   ```sh
   faber format --common --check "$file"
   faber check --library-home native --deny W0046 "$file"
   ```
   Report compile errors separately as compile findings. Violations of hard
   rules that still compile remain in scope as `canon-violation`.
3. **Mechanical pass.** Walk `references/patterns.md` and
   `references/performance.md` against the diff. Assert each match at its
   stated severity.
4. **Ground novel suspects.** Look up unfamiliar constructs via `corpus/`
   frontmatter `explains` or `faber explain <term>`. Assert `non-preferred`
   only with a rule or corpus citation; otherwise emit an `observation`.
5. **Report.** For each finding emit: severity, `path:line`, offending snippet,
   preferred replacement rendered in the **file's locale surface**, and
   evidence (rule, diagnostic code, or live path). Close with a library note
   if a genuinely recurring pattern belongs in `patterns.md`.

### Severities

- **`canon-violation`** — violates a documented rule or hard idiom that still
  compiles (lost-static-fact container walk, administrative `do`/`catch`
  wrapper duplicating `@ conversion`, deprecated `W0064`/`W0059` forms in new
  code). Compiler-rejected syntax/type errors are compile findings, not
  `canon-violation`.
- **`non-preferred`** — compiles, but ignores a documented idiom, active style
  lint (`W0046`, `W0049`, `W0055`, `W0070`–`W0073`), or corpus-dominant form.
- **`observation`** — suspected non-idiom without backing yet; phrased as a
  question for future library consideration.
- **`preferred`** — metadata label on endorsed `patterns.md` entries (reviews
  report the non-endorsed twin as `non-preferred`).

### Growing `patterns.md`

- Add an entry only when a pattern recurs or a documented rule/lint backs it
  (never one-off suspicions, never compiler-rejected syntax already owned by
  `SKILL.md`, never raw usage inventories).
- Keep entries concise (`id`, bold claim, severity + verifiable `Evidence:`,
  minimal ✗/✓ pair, optional scope) and verify every cited path exists on disk.
- Retire or fix any entry the live compiler or corpus contradicts. Keep library
  updates in a separate commit from code under review.

### Fast review checklist

- Locale resolved before judging spellings?
- Checked with installed `faber format --common --check` and `faber check --library-home native --deny W0046`?
- Compile findings separated from style findings?
- Every finding cites a rule, diagnostic code, or verified live path?
- Replacements rendered in the file's own locale surface?
