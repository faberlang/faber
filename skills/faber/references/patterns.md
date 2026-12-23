# Canonical Faber — Pattern Library

A growing collection of good/bad pairs used by the canonical review pass in
`idioms.md`: patterns to follow and patterns to avoid. "Canonical" means the
preferred form. Entries cite their evidence; the live tree wins over this
file. This file prescribes — it does not inventory current usage. Examples
use the `en` surface unless noted — render through the reviewed file's locale.

Null surface: the null **value** is `null` (la `nulla`) and the
null **type** is `none` (la `nihil`). A nullable type is `T ∪ none`; the
null test is `x ⊨ none` and its negation is `x ⊭ none`
(la `x ⊭ nihil`; the retired word forms `is`, `not is`, and `is not` are
`E1886`). `T ∪ null` in type position is
`E0427`; the value test spelled with the null
word (`x ⊨ null`) is `E0420`.

Fences: a `fab` fence is a complete unit that passes `faber check`; a `text` fence is a ✗/✓ pair, a schematic (`…`) or a fragment that needs surrounding declarations.

Reading the claims: a `✗` marked **rejected** is a compile error today (the
code is named); a plain `✗` compiles and is only non-canonical. A snippet shown
without `main` is a function body or declaration fragment. Failable
conversions (`↦` to a width that can fail, such as `"7" ↦ signed`) must be handled
in every function except `main`: `⊥ default`, or a `⇥ string` error
channel on the function; the snippets below that omit the handler sit in
`main`.

Entry shape: `id` heading, bold one-line claim, one metadata line
(`severity · Evidence: …`), optional scope, then the pair.

## Index

| id | severity | claim |
| ---- | ---- | ---- |
| type-first-decl | canon-violation | declarations are type-first `T name`, never `name: T` |
| nullable-union | canon-violation | nullability is `T ∪ none`, never an invented suffix |
| flat-norma-imports | canon-violation | `norma:*` imports are flat English module names; the legacy `norma/` path is not the module id |
| text-replace-over-char-loop | non-preferred | text surgery is `s.replace(from, to)` / `s.starts_with(p)` / `s.slice(a, b)`, not a per-character scan rebuilding a list |
| window-copy-over-direct-index | non-preferred | a hot loop indexes its list carrier; it does not cut a fresh list window (`xs[i ‥ i + w]`, `xs.slice(i, i + w)`) per iteration — list slices copy, they are not views |
| mut-class-receiver | canon-violation | a mutating call needs a writable receiver and a `mut` (la `varia`) field; a write-once `let` receiver cannot mutate |
| two-collection-bound-hoist | non-preferred | a walk bounded by two collections hoists `min` once and takes one `for`, not a compound `while` predicate |
| section-banner-gates | non-preferred | a multi-stage pipeline (training/inference forward passes) gates each stage with a fixed-width `# --- label ---…` banner, adding `(fail closed)` to `require` validation stages, instead of bare prose comments |
| externa-subsidia-library-source | canon-violation | `@ externa` / `@ subsidia` are rejected (`E1451`); library source uses native Faber, route calls (`call 'provider:op'`, la `ad`), or explicit `panic` deferral |
| anonymous-object-literal | non-preferred | construction states its destination: `Type { field ← expr }`, `_ { … }` or bare `{ field ← expr }` for a typed cell; quoted-key `{ "k": v }` is JSON, not a record |
| empty-collection-type | canon-violation | empty collections carry a declared type with `empty`; the untyped `let x ← empty` is rejected |
| optional-slot-sponte | non-preferred | omittable fields use the optional marker, not `∪ none`; parameters use `∪ none` + `coalesce` |
| guard-ergo-redde | non-preferred | use `∴ expr` for a valued return, or `then return` (la `ergo redde`) for a void return |
| conversion-directed-assign | non-preferred | `↤` when the conversion is the point of the line; recovery is `⊥ default`, never `⇥` |
| stroustrup-braces | non-preferred | opening brace on the same line |
| naming-case-regime | non-preferred | snake_case functions, PascalCase types, SCREAMING_SNAKE constants; helpers are ordinary fns, no `_` prefix |
| public-export-marker | canon-violation | cross-module exports carry `@ public` |
| greek-paper-identifiers | non-preferred | paper-facing scalar quantities use visually distinct Greek identifiers, not Latin lookalikes or Unicode subscripts |
| test-colocation-proba | non-preferred | tests live in colocated `.proba` files as `describe`/`test`/`assert` |
| typed-error-union | non-preferred | failable operations return `T ⇥ XError` over a `union` with `string message` variants |
| null-guard-narrowed-use | non-preferred | after a `⊨ none` early-return guard on an immutable binding, plain use — the guard narrows the continuation |
| structure-over-scalar-fanout | non-preferred | pass the structured value, not a positional scalar fan-out |
| tensor-glyph-operators | non-preferred | tensor/vector ops through glyph operators (`⊗` `⊙` `⊘` `⋅`), not method-call spellings |
| tensor-glyph-transpose | preferred | matrix transpose uses postfix `⊺` (a tensor of rank 3 or more swaps its last two axes); rank-1 is refused |
| tensor-glyph-device-form | preferred | device (`kernel`, la `nucleum`) bodies spell tensor ops with the same glyphs — `out ⇇ a ⋅ b` lowers through the tiled matmul recipe; method-call spellings in device bodies are non-preferred |
| range-reduction-over-accumulator | non-preferred | a sum, product, count or extremum over `k` in `a ‥ b` is `reduce via <op> from a ‥ b let k { return … }`, not a `mut` accumulator and a `for range` loop |
| tensor-extremum-over-hand-loop | non-preferred | shaped tensor extrema use `reduce via max from` / `reduce via min from` with caller-stated `coalesce`, not a hand-rolled counter loop and sentinel |
| infix-extrema-over-hand-rolled-max | non-preferred | pairwise or elementwise extrema use `⊔` / `⊓`, not a hand-rolled max/min branch; reductions remain `reduce via max from` / `reduce via min from` |
| promoted-equality-over-width-blind-eq | non-preferred | compatible numeric widths use lossless `≅` / `≇` — a signed negative never wraps into an unsigned maximum — not a width-blind `==` mental model or strict-tier `≡` |
| exact-list-equality-through-cast | non-preferred | strict list equality states the concrete bound with `↦`, not a loose untyped literal comparison |
| equality-ladder-tier-choice | non-preferred | choose strict `≡`, promoted-exact `≅`, or fuzzy `≈` in the operands' own joined precision by intent; do not swap tiers |
| redundant-ascription | non-preferred | no `∷` cast when the receiver is already typed and auto-conversion applies |
| dimensional-types-when-fixed | non-preferred | fixed-size data uses dimensional types (`vf32[3]`, `tf32[4]`) or the bounded `list<T, [N]>` family |
| numeric-type-sugar-by-context | non-preferred | bare widths everywhere (wrapped forms are rejected); collection sugar only in numeric modules per the sugar guide |
| endian-conversion-not-manual-packing | non-preferred | `list<b8>` + `↦ u32 via be|le` instead of hand-rolled shift packing |
| range-loop-over-open-while | non-preferred | `for range a ‥ b` over open-ended guarded iteration — ranges are unrollable |
| generics-when-shape-allows | non-preferred | parameterize with `fn<T>` / `class<A, B>` / `union<T>` instead of duplicating per type |
| locale-pin-at-manifest | non-preferred | locale pinned once in `faber.toml [locale]`; frontmatter only to deviate |
| leaf-module-imports | non-preferred | import one-concern leaf modules; broad maps are facades, not the import surface |
| file-header-charter | non-preferred | every library file opens with a charter: what, public import, depends on, decisions |
| failure-posture-selection | non-preferred | absence → `∪ none`; distinct failure identities → typed union `⇥`; one channel per operation |
| interpolation-slots | non-preferred | slotted strings use `§` interpolation; `+` only without slots |
| type-holes-no-duplication | non-preferred | never restate a type on both sides; `_` fills a type/shape slot and `?` fills a discarded name slot |
| labeled-tuple-elements | non-preferred | role-bearing tuple slots carry labels (`tuple<gx: f32, gw: f32>`); access by label, not index |
| named-template-holes | non-preferred | multi-hole templates name their holes (`"§{label} …"(label: value)`); single trivial hole stays `§` |
| cape-narrowest-scope | non-preferred | catch attaches to the narrowest block that can recover — not one whole-function handler |
| guard-rebind-over-rebuild | non-preferred | when the guarded value is a field place or call result, bind it to a `let` first, then guard — not `!` chains, field-by-field rebuilds, or `coalesce` sentinels |
| unary-minus-not-zero-subtraction | non-preferred | negate with unary minus (`-1`, `-x`), never `0 - 1` / `0.0 - x` |
| switch-for-equality-dispatch | non-preferred | literal-equality dispatch chains use `switch`/`case`/`default` (la `elige`/`casu`/`ceterum`), not `if x ≡ k then return` ladders |
| kernel-region-split | non-preferred | mixed host-policy/tensor-math functions split: the wrapper keeps policy and I/O; the math reuses existing `kernel` leaves or becomes a public `kernel` the wrapper calls (`@ public` before the head; a private kernel is a helper only kernels may call) |
| field-over-trivial-getter | non-preferred | a stored class field is the public read (`m.loss`); do not wrap it as `fn loss() { return self.loss }` |
| class-field-modifier | canon-violation | class fields use `let` / `mut` / `const` (type-level constant, with `=`); a bare `T name` field is rejected (`E0295`), and `static` is not a member modifier (`E0320`) |
| module-constant-const | canon-violation | module constants use `const T X = e`; `static` is not a module declaration form (`E0319`), and module-level `←` bindings are rejected (`E1642`) |
| true-division-glyph | non-preferred | `/` on integers is floor division; a real quotient is `÷`, never `/` into a float slot |

## type-first-decl

**Declarations are type-first `T name`; `name: T` annotations are not Faber.**

canon-violation · Evidence: declarations across `corpus/`; the colon form is rejected (`E0141`)

```text
# ✗ rejected (E0141): colon annotation
fn greet(name: string) → string {
    return name
}

# ✓ type-first
fn greet(string name) → string {
    return name
}
```

```fab
fn greet(string name) → string {
    return name
}
```

## nullable-union

**Nullability is a union in type position; suffix `T?` and invented markers are not Faber.**

canon-violation · Evidence: `corpus/reference/operator-group/ergo/ergo-redde.fab`; `T?` is rejected (`E0428`), `∪ null` is rejected (`E0427`)

```text
# ✗ rejected (E0428): invented optional suffix
fn divide(signed a, signed b) → signed? {
    …
}

# ✗ rejected (E0427): the null value word in type position
fn divide(signed a, signed b) → signed ∪ null {
    …
}

# ✓ union with the null type
fn divide(signed a, signed b) → signed ∪ none {
    …
}
```

```fab
fn divide(signed a, signed b) → signed ∪ none {
    if b ≡ 0 then return null
    return a / b
}
```


## flat-norma-imports

**`norma:*` module paths are flat and use the English module names. The module id is `norma:<leaf>`; the legacy `norma/<leaf>` slash path is not a module and its siblings are not reachable through the facade.**

canon-violation · Evidence: live `native/norma/src/` module layout (`fs`, `text`, `json`, `console`, `process`, `time`, …); an unknown module name fails with `E1739`

```text
# ✗ legacy slash path
import from "norma/json"
import from "norma/text"

# ✓ flat English norma module path
import from "norma:json"
import from "norma:fs"
```

Import the leaf that owns the concern (`leaf-module-imports`); the legacy slash spelling appears in ported packages and is a finding, not a supported alias.

## externa-subsidia-library-source

**`@ externa` and `@ subsidia` do not exist: the compiler rejects both (`E1451`, verified in en and la). Norma source (and the sibling libraries) uses native Faber, a route call (`call 'provider:op'`, la `ad 'provider:op'`), or an explicit `panic` deferral naming the undispatched route.**

canon-violation · Evidence: the compiler rejects both annotations (`E1451`); a deferral is an explicit `panic` naming the undispatched route. Scope: library source trees; a hit anywhere is stale grammar.

## anonymous-object-literal

**Construct with a form whose destination is clear: `Type { field ← expr }`, `_ { field ← expr }` with an expected type, or bare `{ field ← expr }` into a typed cell. A quoted-key `{ "key": constant }` is a JSON literal, a different thing.**

non-preferred · Evidence: `grammar/sources/source.fg` ("The typed zero `Type {}`" and "The inferred constructor `_ { … }`"); `corpus/reference/keyword/genus/inferred-constructor.fab`; `corpus/reference/type/json/json.fab`. All the forms below check: bare `{ field ← expr }` takes the expected class or record type (without one it is an inferred `record<*>`, while `_ { … }` without an expected type is `E1371`). Do not confuse it with the JSON form, which has quoted keys and colons.

```fab
import from "norma:console"

class Config {
    let signed count
}

main {
    let Config explicit ← Config { count ← 1 + 1 }
    let Config inferred ← _ { count ← 1 + 1 }
    let Config bare ← { count ← 1 + 1 }
    let json data ← { "count": 2 }
    console.out ⇇ "§\n"(explicit.count)
}
```

## empty-collection-type

**An empty collection carries a declared type with the empty initializer `empty` (la `vacua`); the untyped form `let _ x ← empty` is rejected (`E1339`), and `← []` states no element type.**

canon-violation · Evidence: `corpus/reference/keyword/lista/lista.fab` (a note there says the empty initializer requires a declared collection type); `grammar/sources/source.fg` (prefer `empty` for ordinary empty collection values); `let _ x ← empty` is `E1339` (and `let x ← empty` is `E0288`, since every declaration writes its type slot)

```text
# ✗ rejected (E1339): empty needs a declared type
let _ items ← empty

# ✗ untyped empty literal — rejected, no element type to infer
#   (E1328)
let _ items ← []

# ✓ declared type + empty initializer
let list<signed> items ← empty
```

```fab
import from "norma:console"

main {
    let list<signed> items ← empty
    console.out ⇇ "§\n"(items)
}
```

## optional-slot-sponte

**Omittable `genus` fields use the optional-slot marker `optional` (la `sponte`), not a nullable union — the marker expresses omission, `∪ none` expresses absence. A `∪ none` field must still be written.** An omittable parameter is not spelled with the marker (that form is retired): declare a nullable type with a default, `signed ∪ none page coalesce null`, so the declared type matches the body type.

non-preferred · Evidence: `corpus/reference/keyword/sponte/sponte.fab` (common-mistakes note); verified: `paginate()` against an `signed ∪ none page` parameter is `E1323`, and `Q { name ← "x" }` against an `signed ∪ none limit` field is `E0536`, while the field omission passes with `optional` and the parameter omission passes with `T ∪ none x coalesce null` (`corpus/behavior/call-defaults/an-omitted-bare-optional-parameter-is-null`)

```text
# ✗ nullable union modeling an omittable argument (callers still must pass `null`)
fn paginate(signed ∪ none page) → signed {
    …
}

# ✓ parameter default (`optional` on parameters is retired with E1889)
fn paginate(signed page coalesce 1) → signed {
    …
}

# ✓ `optional` belongs on omittable class fields
class Query {
    let string name
    let signed limit optional
}
```

```fab
class Query {
    let string name
    let signed limit optional
}

fn paginate(signed page coalesce 1) → signed {
    return page
}
```

## guard-ergo-redde

**Use `∴ expr` for a valued guard return, or `then return` (la `ergo redde`) for a void return.**

non-preferred · Evidence: `corpus/reference/operator-group/ergo/ergo-redde.fab`, `idioms.md` (General Style)

```text
# ✗ full block for a single-statement guard
fn classify(signed x) → string {
    if x ≺ 0 {
        return "negative"
    }
    return "positive"
}

# ✓ compact valued return (`∴ expr`) and void return (`then return`)
fn classify(signed x) → string {
    if x ≺ 0 ∴ "negative"
    return "positive"
}

fn bail(bool stop) → void {
    if stop then return
}
```

## conversion-directed-assign

**When the conversion is the point of the line and the destination is an assignable place with a known type, use `place ↤ value` (optionally `⊥ default`) instead of routing `↦` and storing `←` separately.**

non-preferred · Evidence: `idioms.md` (Conversion-Directed Assignment); `corpus/reference/operator-group/conversion-assign/conversio-assign.fab`; `grammar/sources/source.fg` `fixum_decl`, `assignment`, `inline_default` (`inline_default ::= '⊥' unary_expr`), and the Conversion-Directed Assignment prose. `↤` needs a concrete destination type: `let signed total ↤ "7"` is legal, but an inferred slot (`let _ total ↤ "7"`) cannot supply the conversion target (`E0268`); `⊥` belongs to failable conversions (including the one `↤` performs) and failable calls, and is not a fallback on an ordinary `←` assignment. Apply `↤` only where its precondition genuinely holds — an assignable place with a known type where the conversion is the point of the line; otherwise explicit `↦` reads clearer.

```text
# (in main — see the failable-conversion note in the preamble)
# ✗ typed declaration, explicit route + store (declaration form — most of the live family)
let signed total ← "7" ↦ signed
let tensor<f32, [4]> t ← [1.0, 1.5, 2.0, -3.0] ↦ tensor<f32, [4]>
let list<b8> raw ← t ↦ list<b8> via le

# ✓ conversion is the point of the binding — the written type is the target
let signed total ↤ "7"
let tensor<f32, [4]> t ↤ [1.0, 1.5, 2.0, -3.0]
let list<b8> raw ↤ t via le

mut signed count ← 0

# ✗ explicit route + separate store when the place fixes the target (reassignment form)
count ← "42" ↦ signed

# ✓ conversion is the point of the line
count ↤ "42"
```

```fab
import from "norma:console"

main {
    let signed total ↤ "7"
    let tensor<f32, [4]> t ↤ [1.0, 1.5, 2.0, -3.0]
    let list<b8> raw ↤ t via le
    mut signed count ← 0
    count ↤ "42"
    mut signed a ← 0
    mut signed b ← 0
    a ↤ b ↤ "x" ⊥ 7
    console.out ⇇ "§ § § § § §\n"(total, t, raw, count, a, b)
}
```

Recovery is the `⊥` default: `count ↤ "x" ⊥ 0` stores 0 when the conversion fails. Outside `main`, an unhandled failable conversion is `E1138`, so write `let signed total ↤ "7" ⊥ 0` or give the function a `⇥ string` channel.

`↤` binds at the same precedence as `←` and is right-associative: `a ↤ b ↤ "42"` is `a ↤ (b ↤ "42")` (EBNF `assignment`). In a right-associated chain, `⊥ default` attaches to the nearest `↤`, not the outer one (probe: `a ↤ b ↤ "x" ⊥ 7` leaves both `a` and `b` at 7).

```text
mut signed a ← 0
mut signed b ← 0

# ✓ inner converts first; `⊥ 7` rides the nearest `↤` (`b ↤ ("x" ⊥ 7)`)
a ↤ b ↤ "x" ⊥ 7
```

## stroustrup-braces

**Opening brace sits on the same line as its construct; one statement per line; four-space indent.**

non-preferred · Evidence: `idioms.md` Formatting Patterns; corpus throughout. Style only — the Allman form below compiles.

```text
# ✗ opening brace on its own line
fn greet(string name) → string
{
    return name
}

# ✓ opening brace on the same line
fn greet(string name) → string {
    return name
}
```

## naming-case-regime

**Functions and fields are `snake_case`, types `PascalCase`, module constants SCREAMING_SNAKE. A single-file helper is just another function — no `_` prefix; cross-file helpers live in a public `common` module.**

non-preferred · Evidence: a leading-underscore function name warns (`W0049`) because declarations are private by default and `@ public` is required to export, so the prefix adds nothing (a file's own calls do not care whether a callee is exported); naming regime across `native/norma/src/text.fab`

```text
# ✗ camelCase function, snake_case type
fn buildQuadMesh() → quad_mesh { … }

# ✗ underscore-marked "private" helper (W0049)
fn _staged(list<f32> data, list<signed> shape) → tensor.Tensor { … }

# ✓ library naming regime; ordinary helper name (default-private already hides it)
@ public
fn build_quad_mesh(signed code) → data.ColoredQuadMesh { … }

fn staged(list<f32> data, list<signed> shape) → tensor.Tensor { … }
```

Note: norma's Latin-stem public API names are a documented repo dialect, still snake_case. Norma source currently has no `_`-prefixed helper (`rg 'fn _[a-z]' native/norma/src` finds none); report any hit as `W0049` residue. One lesson stands: private-only helpers force cross-file duplication — publish one leaf helper instead of copying a private one per file.

## public-export-marker

**Every cross-module import surface carries `@ public`; unmarked declarations are module-private.**

canon-violation · Evidence: `corpus/reference/keyword/importa/auxilium.fab` (only `@ public`/`@ internal` declarations are importable; la `@ publica`/`@ interna`); `corpus/reference/keyword/publica/publica.fab` (bare `@ public` recommended); `grammar/sources/source.fg`; verified: reading an unmarked function through an import is `E0568`

```text
# ✗ exported-by-intent but unmarked — importers cannot see it
fn face_code_valid(signed code) → bool { … }

# ✓ explicit export marker (`@ public` recommended; braced `@ public { }` also accepted)
@ public
fn face_code_valid(signed code) → bool { … }
```

```fab
@ public
fn face_code_valid(signed code) → bool {
    return code ≽ 0
}
```

## test-colocation-proba

**Tests live in colocated `.proba` files (`src/foo.proba` beside `src/foo.fab`), written as `describe "suite" { test "case" { assert … } }` — not inline test blocks in source.**

non-preferred · Evidence: `faber test` runs a package's test sections and also accepts a standalone `*.proba` file (`faber test --include`)

```text
# ✗ test assertions living in the library source file
@ public
fn add(float a, float b) → float {
    assert add(1.0, 2.0) ≡ 3.0
    return a + b
}

# ✓ src/arithmetic.proba (colocated, not importable, run by `faber test`)
import from "./arithmetic"

describe "arithmetic" {
    test "add is commutative on unit" {
        assert arithmetic.add(1.0, 2.0) ≡ arithmetic.add(2.0, 1.0)
    }
}
```

## typed-error-union

**Failable operations with distinct failure identities return `T ⇥ XError` over a `union` whose variants each carry a `string message`, guarded by `require … throw variant` — not bare string throws.**

non-preferred · Evidence: the `union ShapeError` + `⇥` + `require … throw variant` shape and `MetricError` (`variant Invalid { message ← … }`) in library source. Known weakness: the per-variant `string message` plus a hand-written `message()` mirror states the same fact twice per union; the union/`⇥`/`require throw variant` core is the pattern, the mirror boilerplate is not required. Both forms below check today (the string form is non-canonical, not rejected).

```text
# ✗ untyped string throw as the operation's error surface
fn numel(list<signed> f) → signed ⇥ string {
    require f.length() ≻ 0 throw "empty shape"
    …
}

# ✓ typed error union, variant with message
union ShapeError {
    NegativeDimension {
        string message
    }
}

@ public
fn numel(list<signed> f) → signed ⇥ ShapeError {
    require f.length() ≻ 0 throw variant NegativeDimension {message ← "empty shape"}
    …
}
```

Plain `throw "§ …"(args)` strings remain fine inside test helpers and local plumbing; this entry governs public operation surfaces.

## null-guard-narrowed-use

**After a `⊨ none` early-return guard on an immutable binding (parameter or `let`), continue with plain use — the guard narrows the rest of the block. A `!` assertion after the guard is redundant noise.**

non-preferred · Evidence: `crates/radix-semantic/src/passes/typecheck/control.rs` (`join_flow_states` — "diverging edges contribute nothing", the guard's continuation keeps the refinement); `corpus/reference/operator-group/bang-dot/nonnulla.fab` (the `!` operator itself). Verified by probe and by `faber run`: `if r ⊨ none then return -1` then `return r.a` checks and runs on a `P ∪ none` parameter; the same holds for a typed `let` local and a call-result bound to a typed `let`.

```text
# ✗ guard, then assert non-null on every use
fn area(Quad ∪ none quad) → f32 ∪ none {
    if quad ⊨ none then return null
    return quad!width * quad!height
}

# ✓ the guard narrowed `quad`; plain use
fn area(Quad ∪ none quad) → f32 ∪ none {
    if quad ⊨ none then return null
    return quad.width * quad.height
}
```

The positive form works too, spelled `if quad ⊭ none then return quad.width` (en; la `quad ⊭ nihil`).

Limits (probed): narrowing applies to a visible immutable binding. A field place does not narrow — after `if h.p ⊨ none then return null`, `h.p.a` is `E0539`; bind the field to a typed `let` first (see `guard-rebind-over-rebuild`). A `mut` that is never reassigned narrows but draws `W0026`.

## structure-over-scalar-fanout

**Pass the structured value a call site already holds; exploding it into a positional scalar fan-out discards structure the code just built.**

non-preferred · Evidence: a positional fan-out discards the structure the caller just built; the repaired shape takes four `vector<f32, [3]>` corners and a `Color` instead of 18 positional scalars

```text
# ✗ scalar fan-out — the quad and color just built are flattened away
return data.colored_quad_mesh_append(positions, colors, indices, quad.a.x, quad.a.y, quad.a.z, quad.b.x, quad.b.y, quad.b.z, quad.c.x, quad.c.y, quad.c.z, quad.d.x, quad.d.y, quad.d.z, color.r, color.g, color.b)

# ✓ pass the structured values; the callee reads fields it needs
return data.colored_quad_mesh_append(positions, colors, indices, quad.a, quad.b, quad.c, quad.d, color)
```

Rule of thumb: once a call's positional arguments exceed roughly five, prefer a typed record or the already-constructed value.

## tensor-glyph-operators

**Tensor and vector arithmetic uses canonical operators (`+` `-` `⊗` `⊙` `⊘` `⋅`) where an operator form is legal, not intrinsic method-call twins.**

non-preferred · Evidence: `corpus/reference/method/tensor/arithmetic-elementwise.fab`, `glyph-matmul.fab`, `glyph-elementwise.fab`, `glyph-outer.fab`, `glyph-hadamard-divide.fab` (operator surfaces; `⊘` is element-wise divide at the multiplicative tier). The method twins still compile, so this is style, not a gate.

```fab
import from "norma:console"

main {
    # ✓ canonical operators (probed: vf32 `+`, `-`, `⊙`, and the `⊗` outer product)
    let vf32[3] a ↤ [1.0, 2.0, 3.0]
    let vf32[3] b ↤ [4.0, 5.0, 6.0]
    let vf32[2] p ↤ [1.0, 2.0]
    let vf32[3] sum ← a + b
    let vf32[3] diff ← a - b
    let vf32[3] squared ← b ⊙ b
    let matrix<f32, [3, 2]> outer ← a ⊗ p

    # ✗ method twins where the operator form is legal (a `let` receiver takes
    # the value-returning participles `added` / `subtracted`, not the mutating
    # `add` / `subtract`)
    let vf32[3] method_sum ← a.added(b)
    let vf32[3] method_diff ← a.subtracted(b)
    console.out ⇇ "§ § § § § §\n"(sum, diff, squared, outer, method_sum, method_diff)
}
```

Scope: numeric/tensor code. When reviewing method-call spellings of operations that have an operator form, flag the operator exemplar as the preferred surface.

## tensor-glyph-transpose

**A matrix transpose uses the postfix `⊺` (U+22BA) glyph (`[M,N] → [N,M]`; a tensor of known rank 3 or more swaps its last two axes), not the non-preferred `transpose()` method twin; the glyph is sugar over the existing `Transpose` plan.**

preferred · Evidence: `corpus/reference/operator-group/transpose/glyph-transpose.fab`, `grammar/sources/source.fg` (Postfix tensor transpose); the method twin is `transpose`

```text
# ✓ postfix transpose
let tensor<f32, [3, 2]> output ← input ⊺

# ✗ method twin when the postfix surface is legal
let tensor<f32, [3, 2]> output ← input.transpose()
```

```fab
import from "norma:console"

main {
    let tf32[2, 3] input ← tf32[2, 3] {}
    let tensor<f32, [3, 2]> output ← input ⊺
    console.out ⇇ "§\n"(output.rank())
}
```

The rank rule is deliberate: rank-1 is refused (`E1162`) because there is
no row/column distinction; matrices and tensors of known rank 3 or more transpose (batched tensors keep their leading axes and swap the last two). Execution stays subject to target limits. The precedence form is `a ⋅ b ⊺ ∇ [x]` →
`(a ⋅ b ⊺) ∇ [x]`; `∇` remains parse-only (a gradient expression is
`E0888`).

## tensor-glyph-device-form

**Device (`kernel`) bodies spell tensor operations with the same glyphs as host code — `out ⇇ a ⋅ b` lowers through the tiled matmul recipe (a kernel `mut` tensor parameter is a device buffer, so the write is the copy-into `⇇`; a whole-tensor `←` there is `E1561`); method-call spellings in device bodies are non-preferred.**

preferred · Evidence: the kernel kind dirs under `corpus/reference/kernel/` and the `corpus/reference/operator-group/*/glyph-*.fab` exemplars. Scope: device-library code; device execution is target-specific (see `idioms.md`), so cite exemplars for what a kernel may contain.

```fab
# ✓ glyph body under the canonical `kernel` head
@ public
kernel multiply(tf32[16, 8] a, tf32[8, 16] b, mut tf32[16, 16] out) → void {
    out ⇇ a ⋅ b
}
```

```fab
# accepted legacy annotation spelling in Edition Balbus (retired in Edition Hyginus with E1801)
@ kernel
@ public
fn multiply(tf32[16, 8] a, tf32[8, 16] b, mut tf32[16, 16] out) → void {
    out ⇇ a ⋅ b
}
```

```fab reject=E1561
@ public
kernel multiply(tf32[16, 8] a, tf32[8, 16] b, mut tf32[16, 16] out) → void {
    out ← a ⋅ b
}
```

## range-reduction-over-accumulator

**A fold over the values of a range is `reduce via <op> from a ‥ b let k { return <term> }`, not a `mut` accumulator updated in a `for range` loop. The term body may read tensors at `k`; in a lane kernel each lane folds its own range in order.**

non-preferred · Evidence: `corpus/reference/concept/reducta-range-en/`, `corpus/reference/concept/reducta-range-kernel-en/`, `corpus/reference/reject/reducta-range-en/`. Sum, product, count, all, any, max, min and predicate-bodied first are admitted; first returns the first matching range member as an optional value. `at`, `thread` and `per` clauses on a range source are refused with `E1022`, `E1023`, and `E1024` respectively (unknown `via` operators report `E1675`); argmax and argmin are refused over a range (`E1025`). All, any and first require a term body (`E1026`); bodyless count counts walked elements over implied-zero ranges but requires a body over explicit two-bound ranges, and sum, product, max and min admit bodyless ranges. Lowered on MIR targets (interpreter, clif-jit, Metal, sexp), Python (including range lockstep reductions), and external emitter plugins (`rust`, `c`, `wasm`).

```text
# ✗ a hand-written accumulator
mut f32 acc ← 0.0
for exclusive K let k {
    acc ← acc + x[[t, k]] * w[[k, c]]
}
y[[t, c]] ← acc

# ✓ the sum, written as the math
y[[t, c]] ← reduce via sum from 0 ‥ K let k {
    return x[[t, k]] * w[[k, c]]
}
```

The binder walks exactly what `for range` walks: half-open `‥`, inclusive
`…`, downward when the end is below the start. An empty range gives the
operator's identity; `max` and `min` over a range need `coalesce` unless
constant bounds prove the range nonempty.

## tensor-extremum-over-hand-loop

**A shaped tensor maximum or minimum uses `reduce via max from` / `reduce via min from` with a caller-stated `coalesce` identity when the shape may be empty, not a hand-rolled counter loop with a sentinel. The operand must be a tensor (`tf32[4]`, `tensor<f32, …>`) or matrix; a `list` operand is `E1027`.**

non-preferred · Evidence: `corpus/reference/concept/summa/max-min.fab`; `crates/radix-parser/src/max_min_disambiguation_test.rs`; `grammar/sources/source.fg` `reducta_expr`. For a `list`, use `.argmax()` / `.argmin()` or the infix `⊔` / `⊓` (see the next extremum entry). A bounded-prefix row max (a `for range` walk over a valid prefix, commented as deliberate) is not a finding.

```text
# ✗ row-max loop: a sentinel and a second counter walk the flat carrier
mut f32 maximum ← x.data.get(i * cols) coalesce 0.0
mut signed j ← 0
for ∞ while j ≺ end {
    let f32 value ← x.data.get(i * cols + j) coalesce 0.0
    if value ≻ maximum {
        maximum ← value
    }
    j ← j + 1
}

# ✓ the canonical form is binderless; the caller owns the empty identity
let f32 maximum ← reduce via max from (row ⊙ scale) coalesce 0.0

# ✓ the coordinate clause is the index-needing variant; it binds the index
#   name (a fixed shape needs no `coalesce`; `coalesce floor` is not accepted)
let f32 minimum ← reduce via min from values at [i]
```

`max` and `min` are selected through `via` like `sum`; they are not flags on
one another. The coordinate clause is optional; use `at [...]` when a body or
group key needs the index. A fixed non-empty shape (`tf32[4]`) returns the
element type with no `coalesce`; an empty-possible source without `coalesce`
has result `T ∪ none` and the nullable result must be handled explicitly. A
transform belongs in the operand (`reduce via max from (row ⊙ scale)`).

## redundant-ascription

**`∷` is for type-changing ascription; it is redundant when the receiver is already typed and an auto-conversion is allowed — `1.0 ∷ f32` into a `const f32` is noise.**

non-preferred · Evidence: correct plain assignment is shown at `corpus/reference/keyword/numerus/sized-numerus.fab` (`let i64 signed ← narrow`).

```text
# ✗ receiver already f32; the cast restates the declaration
let f32 tolerance ← (0.01 ∷ f32)

# ✓ auto-conversion reaches the typed place
let f32 tolerance ← 0.01
```

(Bindings inside a function or `describe` block; a module-level constant is `const f32 TOLERANCE = 0.01` (`=`, compile-time) — see `module-constant-const`.)

Keep `∷` where the receiver is untyped or no auto-conversion exists (`0x80 ∷ b8`, narrowing into an inferred place) — those ascriptions carry information.

**Equality is exact-typed (`E0872`) — casts in `≡` positions are load-bearing, not redundant.** `f32 ≡ 1.5` is rejected (`E0872`), so `assert x ≡ (10.0 ∷ f32)` on an `f32` receiver is the correct form (verified; the bare form compiles only when widths already match, e.g. the `ratio ≡ 3.5` compare in `corpus/reference/conversio/valor/valor-scalaria.fab`). This entry flags `∷` in binding/argument/default positions with auto-conversion — never inside `≡` comparisons against float literals.

## dimensional-types-when-fixed

**Data whose size is a compile-time fact uses dimensional types — `vf32[3]`, `tf32[4]`, `matrix<f32, [3, 2]>` — or, for a capacity bound on a list or string, the bounded forms `list<T, [N]>` / `string[N]`; not un-sized collections. `vector` and `matrix` are register-class values on the semantic and MIR layers (every bind and store copies, and `ref`/`copy`/`own` are refused with `E0739`), while statically shaped `tensor` values are aliasing containers whose shape is a compile-time fact the compiler reads (unmarked bind shares storage; `copy`/`own`/`ref` apply). For the bounded list family, the size is a capacity/length contract, not a reserve hint: reservation removes reallocation (18-21 reallocations to zero in the counted list-append receipt) but its measured wall time was mixed — no-reservation/reserved medians of 1.023x and 0.659x, no consistent elapsed-time win — and a bound can add shape guards (native/runtime emitted appends enforce the capacity). Write the size where the bound is a real invariant; the reconciled guidance lives in [`performance.md`](performance.md).**

non-preferred · Evidence: `corpus/reference/type/tensor/bracket-access.fab` (`mut tf32[4] input ← tf32[4] {}`), `glyph-elementwise.fab` (`let vf32[3] a ← …`); sizing caveat (`matrix<T, [R,C]>` and `mf32[R,C]` are register types of the semantic and MIR layers; Rust/Go/TS package targets reject them until host representations exist)

```text
# ✗ fixed-length data represented as an unbounded collection
mut list<f32> input ← [0.0, 0.0, 0.0, 0.0]

# ✓ dimensional type carries the shape (the typed zero `Type {}`)
mut tf32[4] input ← tf32[4] {}
```

```fab
import from "norma:console"

main {
    mut tf32[4] input ← tf32[4] {}
    console.out ⇇ "§\n"(input.length())
}
```

**Bounded-buffer family — shipped.** `list<T, [N]>` (la `lista<T, [N]>`), `string[N]` and `ascii[N]` (beside `list<b8, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`, and upper-bounded `list<T, [lo…hi]>`) are the explicit-value capacity-bearing forms (`grammar/sources/source.fg` Generic Collections lists the bounded list form as the shipped one): they do not alias, so an unmarked bind from a named place is refused (`E1666`; spell `copy`, `own`, or `ref` for a borrowed freezing read-only view), whereas `pages[N]` remain aliasing containers. `list<T, [N]>` is a capacity, at most N elements (`[0 … N]`), not an exact length; a length range is `[lo ‥ hi]` (half open) or `[lo … hi]`, and a fresh literal takes its destination's capacity, so `let list<signed, [0 … 3]> pair ← [1, 2]` is legal (`corpus/reference/operator-group/list-t-size-lo-dot-dot-hi/ranged-short-literal.fab`, `corpus/reference/keyword/genus/sized-list-field-literal.fab`). Probed: `mut list<f32, [2]> a ← [1.0, 2.0, 3.0]` is rejected (`E0899`), the type works in parameter position, and `append` on a bounded list is a failable call (`E1137` without a handler). The `string[_]` / `ascii[_]` forms infer capacity; a bare `_` in a legacy angle-list count slot is `E0593`. Bounded `map` / `set` are not implied by the family.

**Hardcoded-width variant spellings in closed host-vocabulary enums are temporary.** A graphics library's `VertexFormat` (`Float32x4`, `Uint32`, …) mirrors WebGPU `GPUVertexFormat` (itself inherited from three.js); the spellings are accepted only because component width is a runtime value generics cannot parameterize — not because they are canonical. The intent is to convert such unions to proper generics once value-parameterized generics land; the library marks them with a TEMPORARY SHAPE note, so do not flag them today, and treat new ones that mirror a host vocabulary the same way.

## numeric-type-sugar-by-context

**Width markers are bare everywhere (`list<u8>`, `i32`, `f32`, `inf`). Collection sugar (`lf32`, `tf32[2, 3]`, `mf32[4, 4]`, `lu32`, `lb8`) only in numeric-primary modules, chosen per module rather than per repository, with one `# STYLE:` line at the top of the file.**

non-preferred · The raw-bits list spellings `lb8`, `lb16`, `lb32`, `lb64` mean `list<b8>`, `list<b16>`, `list<b32>`, `list<b64>`; no other collection prefix takes bits widths. Evidence: the policy is chosen per module, not per repository (long collection head for general Faber, sugar for numeric/tensor-primary modules); exemplar `corpus/reference/type/tensor/index-width.fab` (`let list<u32> origin ← [r, c]`). The policy words keep their `<W>` argument (`trapping<u8>`, `wrapping<u8>`, `saturating<u8>`; la `exactus`, `modulus`, `saturatus`).

```text
# ✓ bare width marker in general code
mut list<u8> out ← empty

# ✓ full sugar in a numeric-primary module (declared once at top of file)
# STYLE: numeric sugar (tf32, mf32, sf32, lf32, lu32)
let tf32[2, 2] dense ↤ [[1.0, 0.0], [0.0, 2.0]]
```

```fab
import from "norma:console"

main {
    mut list<u8> out ← empty
    let tf32[2, 2] dense ↤ [[1.0, 0.0], [0.0, 2.0]]
    console.out ⇇ "§ §\n"(out.length(), dense.length())
}
```

## endian-conversion-not-manual-packing

**Byte payloads are `list<b8>` (la `lista<b8>`) with typed endian conversion (`↦ u32 via be|le`), never hand-rolled shift-and-append packing. The reverse direction is native too: `x ↦ list<b8, [N]> via le|be` for one number, `list<f32> ↦ list<b8> via le|be` or `tensor<E, shape> ↦ list<b8> via le|be` for a whole list or tensor (`corpus/reference/conversio/bits/bits-tensor-bytes.fab`), and `out.extend(part)` (la `extende`) joins byte lists (`corpus/reference/concept/extende/methodi-extende-octeti.fab`). The hint is a `via` clause.**

non-preferred · Evidence: `corpus/reference/operator-group/conversion/octeti-endian.fab` (`|de ad be ef|[0 ‥ 4] ↦ u32 via be`; endian-omitted conversion is rejected, `E1397`); `grammar/sources/source.fg` (the `via` clause: hints are `hex` `bin` `oct` `be` `le` `code`); the manual form (eight `(n ⇒ k) ↦ u8` appends assembling a little-endian u64 by hand) also needs a `⊥` handler outside `main`

```text
# ✗ manual little-endian assembly
fn header8(signed n) → list<u8> {
    mut list<u8> out ← empty
    out.append((n ⇒ 0) ↦ u8 ⊥ 0)
    out.append((n ⇒ 8) ↦ u8 ⊥ 0)
    …
}

# ✓ typed endian conversion over a byte window; hint is a `via` clause
let u32 word ↤ window[0 ‥ 4] via le
let ascii[4] hex ↤ 255 via hex

# ✓ a whole buffer or weight file at once: `via le|be` for elements wider than
#   one byte, byte length exactly product(shape) x width (a run-time extent such
#   as `tensor<f32, [2, size n]>` is supported; a wrong length is caught on the
#   error channel); never a per-element list round trip
let tf32[2, 3] weights ↤ raw via le
```

```fab
import from "norma:console"

main {
    let list<b8> window ← |de ad be ef|
    let u32 word ↤ window[0 ‥ 4] via le
    let ascii[4] hex ↤ 255 via hex
    let tensor<f32, [2]> floats ↤ [1.0, -2.0]
    let list<b8> raw ↤ floats via le
    let tensor<f32, [2]> back ↤ raw via le
    console.out ⇇ "§\n"(word)
    console.out ⇇ "§\n"(hex)
    console.out ⇇ "§\n"(back)
}
```

## range-loop-over-open-while

**Index loops over a known span are `for range a ‥ b let i` (la `itera ab`), not unbounded guarded iteration with a manual counter — the range states the bounds and stride directly (compile-time-known bounds may enable unrolling; ordinary bounds and steps may be run-time values). A zero-start loop prefers `for exclusive n` / `for inclusive n`; other starts use the explicit `for range a ‥ b` / `for range a … b` forms. A constant stride is spelled `per` (en `step`): `for range a ‥ b step n let i`.**

non-preferred · Evidence: the range states bounds and stride directly; a run-time step is checked at loop entry and must be positive (`corpus/reference/operator-group/itera/range-runtime-step.fab`); `grammar/sources/source.fg` `range_tail` / `itera_stmt`. Probed and run: `for exclusive values.length() step 3 let i` checks, and `faber run` over seven elements sums indices 0, 3, 6.

```text
# ✗ open-ended counter walk over a fixed span
mut signed i ← 0
for ∞ while i ≺ values.length() {
    out ← out + values[i]
    i ← i + 1
}

# ✓ range loop; the span is declared, not maintained
for exclusive values.length() let i {
    out ← out + values[i]
}

# ✓ constant stride is part of the range, not a hand-advanced counter
for exclusive values.length() step 3 let i {
    out ← out + values[i]
}
```

```fab
fn sum_step(list<signed> values) → signed {
    mut signed out ← 0
    for exclusive values.length() step 3 let i {
        out ← out + values[i]
    }
    return out
}
```

`for ∞ while` stays correct when the index advances by computed (data-dependent) strides or the bound is genuinely open (`native/norma/src/text.fab` `count`) — that exception is accepted practice, not a violation.

## two-collection-bound-hoist

**When a walk stops at the shorter of two collections, compute that bound once and walk one range; a compound `while` predicate carries the same fact twice and hides the extent.**

non-preferred · Evidence: `skills/faber/references/idioms.md` (iteration and reduction; `range-loop-over-open-while`) — a range states its extent so the compiler can see the trip count, while a compound counter predicate is an open condition. Owner: `range-loop-over-open-while`, `container-walk` rules in `idioms.md`.

```text
# ✗ compound predicate over two lengths
mut signed i ← 0
for ∞ while i ≺ target.length() and i ≺ candidate.length() {
    if target[i] ≢ candidate[i] { return i }
    i ← i + 1
}

# ✓ hoist the shared bound once, then walk it
mut signed bound ← target.length()
if candidate.length() ≺ bound { bound ← candidate.length() }
for exclusive bound let i {
    if target[i] ≢ candidate[i] { return i }
}
```

A genuinely open predicate (shrinking search, data-dependent stride) stays `for ∞ while`; that is `range-loop-over-open-while`'s keep class.

## text-replace-over-char-loop

**Text surgery states the operation: `s.replace(from, to)`, `s.starts_with(prefix)`, `s.ends_with(suffix)`, `s.slice(a, b)`. A per-character walk that appends to a list, joins, and rebuilds the text is the anti form.**

non-preferred · Evidence: `native/norma/src/emitter.fab` escapes in one `replace` chain and tests suffixes with `ends_with`; `native/norma/src/toml/solve.fab` slices UTF-8 byte ranges once per token via `text_range`. A scalar text read returns `string[1]` or `ascii[1]` (same representation as a 1-scalar slice `x[i ‥ i + 1]` / `x.slice(i, i + 1)`); iterating or slicing scalar-by-scalar to rebuild text is slower than `replace` / `starts_with` / `slice`.

```text
# ✗ per-character scan and rebuild
mut list<string> out ← empty
for from text let ch {
    let string piece ← ch ↦ string
    if piece ≡ "_" {
        out.append("-")
    } else {
        out.append(piece)
    }
}
let string cleaned ← out.join("")

# ✓ one replace states the operation
let string cleaned ← text.replace("_", "-")
```

Keep the loop when the body needs position, several lookaheads, or running state no method expresses; the finding is a hand-rolled scan whose whole job is one of the named methods.

## window-copy-over-direct-index

**Inside a loop over a list, index the carrier directly (`xs[i + k]`); do not cut a fresh list window (`xs[i ‥ i + w]`, `xs.slice(i, i + w)`) per iteration. Take the one window you actually need once, outside the loop, or keep one flat carrier and read it by computed offset.**

non-preferred · Evidence: a list slice is a copied value, not a view — borrow-region tests pin list slices apart from tensor views (`crates/radix-semantic/src/passes/borrow_region_test.rs`, `list_slice_is_not_a_tensor_view`); `native/norma/src/toml/solve.fab` decodes one byte range per token via `text_range` rather than per character. The cost of a per-iteration window is a fresh allocated and copied list every pass, and the compiler cannot turn a copied list window into the direct plain-slice lowering it applies to indexed reads (`skills/faber/references/performance.md`, plain-slice lowering).

```text
# ✗ a fresh copied list window per element
for exclusive rows let row {
    let list<f32> win ← samples[row ‥ row + 4]
    total ← total + win[0]
}

# ✓ index the carrier; no list is built
total ← total + samples[row]

# ✓ arena form: one flat carrier, base-plus-offset reads
#    data holds all rows back to back; row r starts at r * 4
total ← total + data[row * 4]

# ✓ when a window really is the value, take it once
let list<f32> head ← samples[0 ‥ 4]
```

The allocation claim is list-slicing behavior: list slices copy into fresh storage, while statically shaped tensor slices are aliasing views whose unmarked bind shares storage — a tensor window is not a copying allocation, and rank-one tensor slices evaluated once are legitimate. The finding is a list or text window cut in the body of a per-element loop whose contents are read by index anyway.

## mut-class-receiver

**Mutation goes through a writable place: the field is declared `mut` (la `varia`), and the receiver binding is `mut` too. A write-once `let` receiver cannot be mutated, and an unmarked field is `E0295`.**

canon-violation · Evidence: `skills/faber/SKILL.md` — `xs.insert(i, value)` and `xs.swap(i, j)` "need a mutable receiver"; `skills/faber/references/grammar.md` — instance fields are `let` (la `sit`, set once in the construction literal), `mut` (la `varia`, reassignable) or `const`, and an unmarked field is `E0295`. Field-modifier pair: `class-field-modifier`.

```text
# ✗ write-once receiver asked to mutate
let Deque<signed> queue ← Deque<signed> { }
queue.push(1)

# ✓ writable receiver, writable field
mut Deque<signed> queue ← Deque<signed> { }
queue.push(1)
```

```fab
class Counter {
    mut signed hits = 0

    fn bump() → signed {
        self.hits ← self.hits + 1
        return self.hits
    }
}
```

A read-only inspection of a `mut` field stays a read (`c.hits`); only the store needs the writable receiver. Report the binding when it is the write-once one, not the method that mutates.

## generics-when-shape-allows

**Parameterize over the type instead of duplicating a function or shape per type: `fn identity<T>(T value) → T`, `union Result<T>`, `interface Responder<T>`, `class Something<A, B>`.**

non-preferred · Evidence: `corpus/reference/concept/generic/generic.fab` (a generic identity function), `corpus/reference/concept/generic/genus.fab` (a generic `union` and a generic `interface`; grammar note: union/interface/class accept type-parameter lists). Class-generic application is grammar-admitted but corpus-thin — cite the grammar, not an exemplar, for `class<A, B>` until one lands.

```fab
# ✓ from corpus/reference/concept/generic/generic.fab
fn identity<T>(T value) → T {
    return value
}
```

Review direction: near-identical functions differing only in an element/field type (or hand-rolled `signed`/`string` variants of one algorithm) are the finding; the generic form is the preferred shape.

## locale-pin-at-manifest

**Pin the package code locale once in `faber.toml [locale]`; per-file `+++` frontmatter only when a file deviates from the package default.**

non-preferred · Evidence: repeating the package default in every file is boilerplate; `[locale]` is the canonical manifest section and `[reader]` the legacy alias (`locales.md`; `crates/faber/src/package/manifest.rs` keeps `[reader]` only as a serde alias).

```text
# ✗ every src file repeating the package default
+++ toml
locale = "en"

+++ faber
fn greet() → string { … }

# ✓ faber.toml — stated once for the whole package
[locale]
locale = "en"
```

A file that genuinely deviates (a Latin-locale exemplar inside an `en` package) keeps its frontmatter — that is the form's purpose. A standalone probe file outside a package has no manifest, so it carries its own frontmatter.

## leaf-module-imports

**Split a library into one-concern leaf modules and import the leaf (`provider:area/leaf`, alias = last path segment); broad package maps are thin facades, not the import surface.**

non-preferred · Evidence: Norma style is one concern per import path; `native/norma/src/http/headers.fab` and siblings

```text
# ✗ importing the broad facade and qualifying through it
import from "triga:geometry" let geometry
let _ attr ← geometry.BufferAttribute { … }

# ✓ import the leaf that owns the concern
import from "triga:geometry/attribute" let attribute
let _ attr ← attribute.BufferAttribute { … }
```

Aliasing: `let name` chooses a module's local binding (`import from "triga:graph/object" let graph_object`); without it, the path-derived default name is used. The trailing alias spellings remain accepted (probed: `import from "norma:json" json as j` checks).

## file-header-charter

**Every library file opens with a `#` charter: what the module is, its public import, what it depends on — and the rationale for real decisions. Content decides length; there is no length norm.**

non-preferred · Evidence: a header that states what the module is, its import and its dependencies orients a reader; length depends on content; `native/norma/src/http/headers.fab` opens this way

```text
# ✗ file starts cold
import from "triga:math"

# ✓ charter first, then code
# Voxel face quad construction helpers.
#
# Public import: import from "triga:face"
# Depends on: triga:math, triga:geometry/data

import from "triga:math"
```

When a file encodes a real posture decision, record the decision and its why in the charter — that prose is the point, not padding.

## failure-posture-selection

**Choose the failure channel by the kind of failure: absence → `T ∪ none` with a guard; distinct failure identities → typed `union XError` with `⇥` and `require … throw variant`; undispatched route → explicit deferral. One operation, one channel.**

non-preferred · Evidence: the channel follows the kind of failure, not the repository; undispatched route → an explicit `panic` deferral naming the route

```text
# ✗ absence expressed as failure — not-found is not an error
fn first(list<signed> xs) → signed ⇥ LookupError {
    require xs.length() ≻ 0 throw variant LookupError {message ← "empty"}
    return xs[0]
}

# ✓ absence returns the optional union
fn first(list<signed> xs) → signed ∪ none {
    if xs.length() ≡ 0 then return null
    return xs[0]
}
```

The inverse is equally a finding: an operation with genuinely distinct failure identities (malformed, unsupported, overflow) collapsed into a nullable return discards the failure vocabulary — use the typed union.

## interpolation-slots

**Strings with argument slots use `§` interpolation — `"… § … § …"(a, b)`; `+` concatenation only for slot-free strings.**

non-preferred · Evidence: `native/norma/exempla/crypta-sha2/src/main.fab` (`throw "§: byte mismatch at §"(label, i)`)

```text
# ✗ concatenating a slotted message
return "unknown digest algorithm: " + algorithm

# ✓ slot interpolation
return "unknown digest algorithm: §"(algorithm)
```

## type-holes-no-duplication

**A binding states its type on one side only. When the initializer already fixes the type, use an explicit inference slot (`let _ x ← …`, writable `mut _ x ← …`); when the declaration carries the type, let the right side infer (`let list<f32> xs ← empty`). An ordinary declaration always writes its type slot: `let x ← …` is `E0288`. `_` fills type/shape holes; `?` fills a positional name slot when the value is intentionally not bound. Never write the same type on both sides.**

non-preferred · Evidence: `corpus/reference/type/type-hole-union/type-hole-union.fab` (canonical exemplar: `_` solves one inhabitant, `∪` accumulates members across flows, `list<∪>` learns heterogeneous elements; `W0029`/`W0031` police cross-shape solves); `corpus/reference/keyword/ego/ego.fab` (`let Capsa capsa ← Capsa { titulus ← "prima" }`); `corpus/reference/existing-home/named-holes/named-holes.fab` (`let _ named ← …`); `../SKILL.md` (type-hole/name-hole distinction); typical offender: `let Quaternion av ← Quaternion {…}`

```text
# ✗ type restated on both sides — the constructor already names it
let Quaternion av ← Quaternion { w ← 1.0, x ← 0.0, y ← 0.0, z ← 0.0 }

# ✓ left-inferred: the initializer fixes the type
let _ av ← Quaternion { w ← 1.0, x ← 0.0, y ← 0.0, z ← 0.0 }
```

```fab
import from "norma:console"

class Quaternion {
    let f32 w
    let f32 x
    let f32 y
    let f32 z
}

main {
    # ✗ type restated on both sides — the constructor already names it:
    #   let Quaternion av ← Quaternion { … }
    # ✓ left-inferred: the initializer fixes the type
    let _ av ← Quaternion { w ← 1.0, x ← 0.0, y ← 0.0, z ← 0.0 }
    console.out ⇇ "§\n"(av.w)
}
```

The mirror direction is equally binding: when the left side carries the type, the right side stays bare — `let list<f32> xs ← empty`, `mut list<u8> out ← empty` — never `… ← empty` with an untyped place or a duplicated conversion target.

**Hole selection follows the shape (`W0029`/`W0031`):**

- `_` — exactly one inhabitant type flows in (literals, constructor calls, single-typed calls). A `_` solved to a multi-member union warns (`W0029`).
- `∪` — the slot accumulates a member per direct flow: `mut ∪ mixed ← 1` then `mixed ← "hello"` solves `signed ∪ string`. Solved monomorphically it warns (`W0031`).
- `list<∪>` — heterogeneous element inference: `let list<∪> nodes ← [1, "two", 3]` solves `list<signed ∪ string>`.
- A `_` over `T ∪ none` stays quiet — one optional inhabitant is not a multi-member sum.

Scope: bindings whose other side is explicit. Public signatures — parameters, returns, fields — state their types; `?` can replace a parameter name but never supplies or infers its type.

**The holes name different slots.** `_` remains a type/shape hole (`let _ x ← expr`, `_ { … }`, `tf32[_]`, `_ /pattern/`) and the match catch-all (`case _`). `?` occupies a positional name slot and creates no binding: `let signed ? ← expr`, `fn f(signed ?) { … }`, `let [head, ?] ← pair`, `case Rect let ?, h`, or `for exclusive n let ? { … }`. It cannot be read, may repeat in one scope, and raises no unused warning. `_` never names a binding: any name slot that receives it — a loop binder, a parameter, a `catch` binding — is `E0259`, and the loop binder is simply omitted instead; `_` as an array-pattern element is `E0323` (write `?`). Written loop binders open with `let` or `mut`.

```text
let signed ? ← value
fn f(signed ?) { … }
let [head, ?] ← pair
for exclusive n let ? { … }
```

## labeled-tuple-elements

**A tuple whose slots carry distinct roles is labeled: `tuple<gx: f32, gw: f32>` with by-label access (`pair.gx`) and by-label destructuring (`let {gx, gw} ← pair`). Positional `[0]` access on a role-bearing tuple hides meaning (`.0` is a parse error, `E0141`).**

non-preferred · Evidence: `corpus/reference/keyword/iuncta/labeled-elements.fab` (labeled construction, mixed labeled/unlabeled slots, label+hole composition, partial by-label binding with `rest`, identity erasure)

```text
# ✗ role-bearing tuple read by position — the reader must remember the order
let tuple<f32, f32> grads ← tuple<f32, f32> [1.5, 0.25]
apply(grads[0], grads[1])

# ✓ labels carry the roles; mixed slots stay positional only when role-free
let tuple<gx: f32, gw: f32> grads ← tuple<gx: f32, gw: f32> [1.5, 0.25]
apply(grads.gx, grads.gw)
```

Live-surface notes from the exemplar: labels compose with holes (`tuple<loss: _, signed>`); labels are identity-erased (labeled and unlabeled forms assign across); partial binding uses `let {loss, rest leftover} ← metrics`. Labels are legal only in tuple type-argument position — a label in a non-tuple generic list (`f<gx: T>(x)`, `list<gx: T>`) is a parse error. Combine with `type-holes-no-duplication`: `let _ pair ← tuple<gx: string, gw: signed> ["hello", 42]` — the labeled constructor already names the type.

## named-template-holes

**Templates with multiple holes — or whose holes carry meaning — name them: `"§{greet} world"(greet: "Hello")`. A single trivial hole stays anonymous: `"Hello, §!"(name)`.**

non-preferred · Evidence: `corpus/reference/existing-home/named-holes/named-holes.fab` (named-only application, mixed named/anonymous with positional actuals, positional actual on a named hole erases identically); `corpus/reference/keyword/scriptum/scriptum.fab` (anonymous single-slot form)

```text
# ✗ three anonymous holes — the call site is a guess-the-order exercise
let _ row ← "§ | § | §"(name, count, status)

# ✓ named holes read at both template and call site
let _ row ← "§{name} | §{count} | §{status}"(name: name, count: count, status: status)
```

```fab
import from "norma:console"

main {
    let string name ← "Ada"
    let signed count ← 3
    let string status ← "ok"
    let _ anonymous ← "§ | § | §"(name, count, status)
    let _ named ← "§{name} | §{count} | §{status}"(name: name, count: count, status: status)
    console.out ⇇ "§\n"(anonymous)
    console.out ⇇ "§\n"(named)
}
```

Live-surface notes from the exemplar: mixed forms share one positional sequence (`"§{greet} §"("Hello", "World")` fills the named then the anonymous hole in order); labels erase before rendering — output is ordinary text. Reject rows (do not add these to the library): labels on ordinary calls (`f(greet: "x")`), the `=` form (`"§ world"(greet = "x")`), unknown labels.

## cape-narrowest-scope

**`catch` (la `cape`) attaches to the narrowest block that can actually recover — the failing branch, loop, or resource block — one handler per distinct recovery strategy. Wrapping an entire function body in a single `do { … } catch { … }` to reach one deep throw collapses distinct failures into one handler and pushes recovery far from the failure.**

non-preferred · Evidence: EBNF `cape_clause?` attachment points — `do` blocks, every `if`/`elif`/`else` arm, `for`, `switch` (`grammar/sources/source.fg` productions `arm`, `else_arm`, `itera_stmt`, `elige_stmt`, `fac_stmt`); `corpus/reference/keyword/cape/cape.fab`, `corpus/reference/keyword/cape/repro.fab` (arm-attached cape emits and rustc-compiles). Both shapes below check today; the whole-body form is a style finding, not a rejection.

```text
# ✗ one whole-body handler for three different failures; recovery knows nothing
#   about which step failed (the whole-body shape is the first complete block below)
fn handle(signed x) → string ⇥ string {
    do {
        if x ≺ 0 then throw "negative input"
        step_a(x)
        step_b(x)
    }
    catch e {
        return "generic failure: §"(e)
    }
    return "ok"
}

# ✓ catch attached where recovery happens — per arm, smallest scope
fn handle(signed x) → string {
    if x ≺ 0 {
        step_a(x)
    }
    catch e {
        return "input rejected: §"(e)
    }
    else {
        step_b(x)
    }
    catch e {
        return "processing failed: §"(e)
    }
    return "ok"
}
```

```fab
fn step_a(signed x) → void ⇥ string {
    if x ≺ 0 then throw "negative input"
}

fn step_b(signed x) → void ⇥ string {
    if x ≡ 0 then throw "zero input"
}

fn handle(signed x) → string ⇥ string {
    do {
        if x ≺ 0 then throw "negative input"
        step_a(x)
        step_b(x)
    }
    catch e {
        return "generic failure: §"(e)
    }
    return "ok"
}
```

An arm-attached `catch` may catch `throw` (la `iace`) without an enclosing `⇥`, and a failable call (`→ T ⇥ E`) propagates to the function's own error channel without any wrapper. Report the whole-body wrapper whenever it collapses genuinely distinct recoveries into one handler.

## guard-rebind-over-rebuild

**When the nullable value is a field place or a call result, bind it to a typed `let` first and guard the binding; never rebuild the value field by field, chain `!`, or add a post-guard `coalesce` sentinel.**

non-preferred · Evidence: extends `null-guard-narrowed-use` (narrowing is binding-scoped: a field place such as `h.p` does not narrow, a `let` binding does); the green form `let FaceQuad ∪ none quad_result ← …`, `if quad_result ⊨ none then return null`, `let FaceQuad quad ← quad_result`.

```text
# ✗ guard a field place, then rebuild through `!`
if self.geometry ⊨ none then return null
let BufferGeometry geom ← BufferGeometry {topology ← self.geometry!topology, vertex_count ← self.geometry!vertex_count, …}

# ✗ guard, then a sentinel whose default is unreachable
if count_result ⊨ none then return 0
return count_result coalesce 0

# ✓ bind the place to a `let` once, guard the binding, use it plainly
let BufferGeometry ∪ none geometry_result ← self.geometry
if geometry_result ⊨ none then return null
return geometry_result.bounding_box()
```

Pair with `type-holes-no-duplication`: the binding states its type once, on the left.

## unary-minus-not-zero-subtraction

**Negation is unary minus — `-1`, `-89.0`, `-half_width` — never subtraction from zero (`0 - 1`, `0.0 - 89.0`, `0.0 - half_width`).**

non-preferred · Evidence: EBNF `unary_expr ::= ('-' | '∼' | '¬' | '√' | '∛' | '∜') unary_expr` (`grammar/sources/source.fg`); `corpus/reference/keyword/custodi/custodi.fab` (`return -1`), `corpus/reference/keyword/fractus/fractus-comparatio.fab` (`let float value ← -3.75`). Both spellings compile; this is style.

```text
# ✗ subtraction from zero
if pitch_degrees ≺ 0.0 - 89.0 then return 0.0 - 89.0
let f32 half_width ← 0.0 - width * 0.5

# ✓ unary minus
if pitch_degrees ≺ -89.0 then return -89.0
let f32 half_width ← -(width * 0.5)
```

```fab
import from "norma:console"

main {
    let f32 width ← 4.0
    let f32 pitch_degrees ← 100.0

    if pitch_degrees ≺ -89.0 then console.out ⇇ "low\n"

    let f32 half_width ← -(width * 0.5)
    console.out ⇇ "§\n"(half_width)
}
```

Returning a negative literal into an optional slot (`if x ≡ 3 then return -1` on `→ signed ∪ none`) works directly — no `0 - 1` or intermediate `let` workaround is needed.

## switch-for-equality-dispatch

**Dispatch on a literal discriminant uses the value-branch statement — `switch x { case k { … } default { … } }` (la `elige`/`casu`/`ceterum`) — not an `if x ≡ k then return …` ladder.**

non-preferred · Evidence: `corpus/reference/keyword/elige/` (marked canonical, with a note that it works with text, number, and other comparable types); en surface from the locale pack (`switch`/`case`/`default`, `locale/en/pack.toml`); re-probed (en `switch`/`case`/`default` on `signed`, block and `case 1 then return …` forms, check clean); a live ladder shape is `if code ≡ 1 then return …`. Do not confuse with `match` (`discerne`), which matches closed sets — unions, enums, variants — not numeric widths or lengths.

```text
# ✗ equality ladder over a code discriminant
if code ≡ 1 then return Color {r ← 0.8, g ← 0.1, b ← 0.1}
if code ≡ 2 then return Color {r ← 1.0, g ← 0.4, b ← 0.4}
…
return null

# ✓ value dispatch
switch code {
    case 1 {
        return Color {r ← 0.8, g ← 0.1, b ← 0.1}
    }
    case 2 {
        return Color {r ← 1.0, g ← 0.4, b ← 0.4}
    }
    default {
        return null
    }
}
```

```fab
fn choose(signed code) → signed ∪ none {
    switch code {
        case 1 {
            return 10
        }
        case 2 {
            return 20
        }
        default {
            return null
        }
    }
}
```

Guard conditions stay `if` — range checks (`if code ≼ 2`), boolean predicates, and non-literal comparisons are not value dispatch. **Multi-field comparisons are also not dispatch**: a ladder that probes several distinct fields (`if n.x ≡ -1.0 … if n.y ≡ 1.0 …`) has no single discriminant and must stay `if` — converting it to `switch` is a bug, not a fix. Non-exhaustive switches without `default` silently fall through (corpus `switch` common-mistakes note) — cover the values or write the `default`.

## infix-extrema-over-hand-rolled-max

**Pairwise or elementwise extrema use `⊔` / `⊓`; a whole-tensor reduction uses `reduce via max from` / `reduce via min from` — neither needs a hand-rolled max/min branch.**

non-preferred · Evidence: `corpus/reference/operator-group/maximum/minmax-infix.fab` (scalar, list, tensor, and chained clamp); `corpus/reference/concept/summa/max-min.fab` (reduction expressions over shaped inputs); parser precedence in `crates/radix-parser/src/expr.rs`; `grammar/sources/source.fg` `additive_expr` (`⊔ ⊓` sit at the `+ -` tier). Probed: `left ⊔ right` and `values ⊔ 4 ⊓ 8` over a `list<signed>` check clean.

```text
# ✗ hand-rolled pairwise maximum and manual clamp (a `mut` loop binder is a fresh
#   element slot, so assigning it does not clamp the list)
mut signed high ← left
if right ≻ high {
    high ← right
}

# ✓ infix extrema express the operation directly
let signed high ← left ⊔ right
let list<signed> clamped ← values ⊔ 4 ⊓ 8

# ✓ whole-tensor reduction keeps its dedicated head and caller identity
let f32 maximum ← reduce via max from scores coalesce 0.0
```

```fab
import from "norma:console"

main {
    let signed left ← 3
    let signed right ← 7
    let list<signed> values ← [1, 5, 12]
    let signed high ← left ⊔ right
    let list<signed> clamped ← values ⊔ 4 ⊓ 8
    console.out ⇇ "§\n"(high)
    console.out ⇇ "§\n"(clamped)
}
```

Use the glyphs for two-operand scalar, list, or elementwise selection and chained
clamping. Use `reduce via` when one result summarizes a whole shaped
tensor; `coalesce` remains the caller-stated identity for an empty source. A
`reduce via max from` over a plain `list` is rejected — use `.argmax()` or a `⊔` fold.

## promoted-equality-over-width-blind-eq

**Compatible numeric widths use lossless promoted-exact `≅` / `≇`; do not import a width-blind `==` mental model or force a strict `≡` comparison across widths.**

non-preferred · Evidence: `corpus/reference/operator/approx-eq/numeric-value-eq.fab`; `crates/radix-semantic/src/passes/typecheck/ops.rs` (numeric promotion join and numeric-only gate); `crates/radix-semantic/src/passes/typecheck/numeric_value_equality_test.rs`; comparisons across number families are exact. Verified: `u16 ≡ i64` is `E0872`, `u16 ≅ i64` checks.

```text
# ✗ mainstream width-blind equality is not a Faber operator
# if left == right { … }

# ✗ rejected (E0872): strict equality across a deliberate width mismatch
if port ≡ count {
    print "same"
}

# ✓ compatible numeric widths join, then compare exactly
if port ≅ count {
    print "same value"
}
```

```fab
import from "norma:console"

main {
    let u8 port ← 42 ∷ u8
    let signed count ← 42

    if port ≅ count {
        console.out ⇇ "§\n"("same value")
    }
}
```

`≅` compares numbers across widths, text across carriers (`"hi" ≅ 'hi'`), instants, and lists/tensors/vectors/matrices element-by-element (returning one `bool`, including across differing list capacities and compatible element widths); use `≇` for its negation. The
numeric join is lossless: a signed negative never wraps into an unsigned maximum
(with the maximum in a `u64` slot — `let u64 big ← 18446744073709551615`; the
bare literal spelled `18446744073709551615 ∷ u64` is `E0972` — `-1 ≅ big` is false, and the `≇` form is true).

## exact-list-equality-through-cast

**When strict same-type list equality (`≡`) is intended against a fresh list literal, state the concrete list type with `↦` — `X ≡ ([ … ] ↦ list<signed>)` — or use promoted-exact `≅` when comparing values across capacities/widths.**

non-preferred · Evidence: `grammar/sources/source.fg` `cast_expr` / `conversio_expr`; `crates/radix-semantic/src/passes/typecheck/ops.rs` (exact equality); `crates/radix-semantic/src/passes/typecheck/ops/list_lift.rs` (promoted-exact list `≅`); `crates/radix-semantic/src/passes/typecheck/convert_test.rs` (typed list conversion). A fresh literal `[1, 2]` has bounded capacity while `actual` is unbounded `list<signed>`, so strict `≡` rejects it (`E0872`), whereas `≅` compares elements directly across capacities.

```text
# ✗ rejected (E0872): strict `≡` against bounded list literal
assert actual ≡ [1, 2]

# ✓ strict same-type equality: bind the comparison literal to `list<signed>`
assert actual ≡ ([1, 2] ↦ list<signed>)

# ✓ promoted-exact elementwise equality across capacities/widths
assert actual ≅ [1, 2]
```

```fab
main {
    let list<signed> actual ← [1, 2]
    assert actual ≡ ([1, 2] ↦ list<signed>)
    assert actual ≅ [1, 2]
}
```

The `↦` cast states the exact `list<signed>` type when strict `≡` is desired; `≅` compares list values elementwise across differing capacities and compatible element widths.

## equality-ladder-tier-choice

**Choose the equality tier by intent: strict same-type `≡` / `≢`, promoted-exact `≅` / `≇`, or fuzzy tolerance `≈` / `≉`; do not use a neighboring glyph as a vague synonym.**

non-preferred · Evidence: the equality ladder described below; `crates/radix-semantic/src/passes/typecheck/ops.rs`; `corpus/reference/concept/fractus-approximata/fractus-approximata.fab`; integer-family `≈` follows one exact relative-1e-9 rule

```text
# ✗ fuzzy glyph for an exact promoted-value check
assert port ≈ count

# ✓ strict when both operands already have the same type
assert same_width ≡ (42 ∷ signed)

# ✓ promoted-exact compare across compatible widths, text carriers, or aggregates
assert port ≅ count

# ✓ fuzzy only when a tolerance match is intended
assert measured ≈ expected
```

The ladder is monotone: `≡` is strict same-type, `≅` compares exact values across compatible numeric widths, text carriers, instants, lists, and shaped aggregates, and `≈`/`≉` carries the language tolerance default.

## greek-paper-identifiers

**Paper-facing scalar quantities use the visually distinct Greek identifier set — `σ` sigmoid, `γ` norm gain, `ε` tolerance/norm epsilon, `θ` RoPE base or model parameter, `τ` sampling temperature, with `α`/`β` reserved for future optimizer coefficients — never Latin lookalikes, and never Unicode subscripts.**

non-preferred · Evidence: the Faber lexer `IDENTIFIER` rule in `grammar/sources/source.fg` admits these letters; the table below is a library naming convention

scope: library-owned identifier vocabulary only; this does not add grammar, operators or locale-pack spellings, and it sets no naming rule for other libraries.

```text
# ✗ a visually confusable spelling or a Unicode-subscripted quantity
fn normalize(f32 ο, f32 subscripted_beta) → f32 {
    return ο + subscripted_beta
}

# ✓ paper notation uses a visually distinct, plain identifier
@ public { }
fn σ(f32 v) → f32 {
    return v
}

fn rmsnorm(tensor<f32, [4]> x, tensor<f32, [4]> γ, f32 ε) → tensor<f32, [4]> {
    return x
}
```

The preferred table is intentionally small: `σ` is sigmoid; `γ` is normalization
gain; `ε` is tolerance or normalization epsilon; `θ` is the RoPE base or a model
parameter; `τ` is sampling temperature; and `α`/`β` are future optimizer
coefficients. The allowed visually distinct identifier subset is `α β γ δ ε θ λ μ σ τ φ ω Δ` (`π` is a reserved math-atom literal and rejected as an identifier with `E0141`).
Never use the Latin-lookalike codepoints `ο ν ρ ι κ χ υ ζ`, even though they look
like Latin letters on screen. Unicode subscripts are never used; plain digits are
canonical.

## kernel-region-split

**A function that mixes host policy (`⇥` handling, host-side containers, I/O, `source`, optional-bias branches) with tensor math is two functions: an ordinary wrapper that keeps the policy, and a device region the wrapper calls. The region reuses existing `kernel` leaves first; where the wrapper must call a new one, that declaration uses `@ public` before the `kernel` head — a private `kernel` is a helper only other kernels may call.**

non-preferred · Evidence: the kernel visibility rule (host code calling a private kernel is a check-time error) in `crates/radix-semantic/src/passes/kernel_legality.rs` (`E0683`). A host-free kernel may use the text error channel `⇥ string` and `throw`; another declared error type is refused as `E0693` and local handlers are refused, so a `⇥` signature alone neither requires nor permits a kernel; the split below is for bodies that actually need host policy. Cite the legality pass in findings.

scope: device-library conversion of mixed host/math functions. Not session drivers (`decode_step`, `generate`).

```text
# ✗ one function is both host policy and math, so the math never reaches a kernel
fn dense_block_static<size T, size D, size F>(tensor<f32, [T, D]> x, TypedDenseLayer<D, F> layer, f32 ε) → tensor<f32, [T, D]> ⇥ TransformerError {
    require ε ≻ 0.0 throw variant ShapeMismatch {message ← "epsilon"}
    let tensor<f32, [T, F]> gate ← x ⋅ layer.wg
    …
}

# ✗ rejected (E0683): a private kernel called from host code
kernel dense_mlp(…) → tensor<f32, [T, D]> { … }

# ✓ wrapper keeps the policy; the math is a public kernel the wrapper calls
fn dense_block_static<size T, size D, size F>(tensor<f32, [T, D]> x, TypedDenseLayer<D, F> layer, f32 ε) → tensor<f32, [T, D]> ⇥ TransformerError {
    require ε ≻ 0.0 throw variant ShapeMismatch {message ← "epsilon"}
    return dense_mlp(x, nn.rmsnorm(x, layer.ln2, ε), layer.wg, layer.wu, layer.wd)
}

@ public
kernel dense_mlp<size T, size D, size F>(
    tensor<f32, [T, D]> residual,
    tensor<f32, [T, D]> ln2,
    tensor<f32, [D, F]> wg,
    tensor<f32, [D, F]> wu,
    tensor<f32, [F, D]> wd
) → tensor<f32, [T, D]> {
    let tensor<f32, [T, F]> hidden_act ← nn.swiglu_hidden(ln2 ⋅ wg, ln2 ⋅ wu)
    return residual + hidden_act ⋅ wd
}
```

```fab
@ public
kernel scale(f32 x) → f32 {
    return x * 2.0
}

fn checked_scale(f32 x) → f32 ⇥ string {
    require x ≻ 0.0 throw "positive input required"
    return scale(x)
}
```

Closures accept callable modifiers but not `kernel`: a one-off region is a private `kernel` function called from a kernel, a closure inside a kernel needs no kernel modifier, and host code uses `for … thread lane` / `thread group` (la `itera … filum lane` / `filum group`). For current host-loop versus kernel performance guidance and device/parallelism facts, see [`performance.md`](performance.md).

Decision tree for a conversion unit:

1. Body already all glyphs / `kernel` calls and host-free → use the `kernel` head. Prefer calling existing kernel leaves over duplicating math.
2. Mixed policy + math → wrapper keeps the policy; the math is (1) existing leaves, else (2) a new `kernel` with `@ public` that the wrapper calls, or a private `kernel` when only other kernels call it.
3. One illegal nested call (host-side containers, `list.append` head loop, `source()`) → that call becomes an *argument* or its own later unit. Do not drag it into the region.
4. Bias presence is host policy: pass a zero tensor; the kernel always adds. No `if has_bias` in a kernel.
5. Session drivers, loaders, cache admit, sampling → not kernels. Record and skip.

Two device rulings the split must not get wrong:

- **Staged carriers pin; they are not reimplemented.** A staged carrier is a
  library type holding a flat `data` list plus a `shape`. A local flat-walk copy
  of an operation a sibling module already exposes as a carrier (a hand-written
  `transpose` over `shape`/`data`) is the finding: call the shared carrier and,
  when a dimensional type is needed, pin it inside `do`/`catch conv` by
  converting `t.data ↦ tensor<f32, [N]>` (`pin_rank1` / `pin_rank2`, throwing the
  typed variant on failure; a `size`-generic pin is checked on a `⇥ DenseError`
  function). `gather_carrier` and `transpose_carrier` stay ordinary functions —
  a staged-carrier body that walks flat lists is not a kernel; only glyph bodies
  qualify.
- **A conversion that does not change the exported launch plan claims no
  launch-count delta.** The launch plan is the set of device kernel launches;
  replacing `fn` with `kernel` over host-only policy or a typed `⇥ E` channel is
  a false fix, and so is a speedup claim from a refactor that leaves the launch
  count unchanged.

## field-over-trivial-getter

**A stored class field is the public read; do not wrap it as a same-name zero-arg method that only returns the field.**

non-preferred · Evidence: a same-name getter that only returns a field gives one fact two spellings; field reads in `corpus/reference/keyword/genus/genus.fab` (`print p.x`); the repaired shape is `class Metric { mut f32 loss; mut f32 accuracy }` read as `m.loss` (no `fn loss()` twins). File interfaces export struct fields, so `m.loss` typechecks across modules. Member `@ private` **is enforced** across modules: reading a private member from another module is `E1649` (and constructing or `from`-updating a class with a private field from another module is `E1648`) — so a getter whose field is private is a legitimate API, not a twin.

```text
# ✗ stored facts duplicated as call-form twins
@ public
class Metric {
    mut f32 loss
    mut f32 accuracy

    fn loss() → f32 {
        return self.loss
    }

    fn accuracy() → f32 {
        return self.accuracy
    }
}

print m.loss()

# ✓ the field is the read
@ public
class Metric {
    mut f32 loss
    mut f32 accuracy
}

print m.loss
```

```fab
class Shape {
    let list<signed> extents

    fn rank() → signed {
        return self.extents.length()
    }
}
```

Keep a method when the body does work — computation, arguments, mutation, or a `⇥` channel:

```text
# ✓ derived / operational surface stays a call
fn rank() → signed {
    return self.shape.length()
}

fn get(list<signed> indices) → f32 ⇥ TensorError {
    …
}
```

A mixed class is honest when stored facts are fields and derived facts are methods (`block.shape` next to `block.rank()`). Do not keep `shape()` merely so it matches `rank()`. A rename twin (`fn accepted_count() { return self.accepted }`) is the same anti-pattern unless the distinct name is the API; prefer the field name.

Not this entry: builtin collection methods (`list.length()`, `map.get(key)`), constructors / factories (`metric(...)`), or a getter over a field marked `@ private` (enforced). Existing twins are migration candidates — report as non-preferred with this citation, not as a canon-violation flood. Call-site conversion is `m.loss()` → `m.loss`; do not rewrite unrelated `.length()` / `.shape()` hits on other types.

## class-field-modifier

**Every class field carries an explicit modifier — `let` (per instance, set once in the construction literal), `mut` (per instance, reassignable), or `const T X = e` (type-level compile-time constant); a bare `T name` field is rejected.**

canon-violation · Evidence: `grammar/sources/source.fg` `genus_field_decl` (`let` | `mut` per instance, `const` with `=` for the type-level constant; la `sit` | `varia`, `fixum`); `corpus/reference/keyword/genus/genus.fab`; probe: a bare field is `E0295`. Union shared fields (`field_decl`) keep the modifier optional.

```text
# ✗ rejected (E0295)
class Person {
    string name
    signed age = 0
}

# ✓ explicit modifier
class Person {
    let string name
    mut signed age = 0
    mut signed limit optional
    const string HOME = "Rome"
}
```

```fab
class Person {
    let string name
    mut signed age = 0
    mut signed limit optional
    const string HOME = "Rome"
}
```

Note the preceding entries' `class` snippets elide fields for brevity; a real class always writes the modifier.

## module-constant-const

**A module constant is `const T NAME = e` (la `fixum`) — `=` supplies the compile-time value. Module-level `static` is not a declaration form, and module-level `let` / `mut` bindings are not allowed.**

canon-violation · Evidence: `const T x = e` (la `fixum`) is a typed compile-time constant; `grammar/sources/source.fg` `fixum_decl` (`'=' const_init`). `static signed X = 3` reports `E0319`; `let f32 TOL ← 0.5` reports `E1642`; `const signed X = 3` and `const f32 Y = 0.5` check clean. Class-level constants are members written `const T X = e`.

```text
# ✗ rejected (E0319)
static signed LIMIT = 3

# ✗ rejected (E1642): runtime store at module level
let f32 TOLERANCE ← 0.5

# ✓ compile-time constant (also legal inside a function body, and with `embed` / `comptime` initializers)
const signed LIMIT = 3
const f32 TOLERANCE = 0.5
```

```fab
const signed LIMIT = 3
const f32 TOLERANCE = 0.5
```

## true-division-glyph

**`/` and `%` on integers are floor operations; a real-valued quotient is `÷`. Never route an integer `/` into a float slot.**

non-preferred · Evidence: the Division prose in `grammar/sources/source.fg` (`a / b` is ⌊a / b⌋, `-7 / 2` is −4, `-7 % 2` is 1; `÷` is real division with no method twin). Verified: `let f64 avg ← a / b` with `signed` operands is rejected (`E0904`); `a ÷ b` checks and yields `f64` for default `signed`, `f32` for 8/16-bit operands.

```text
# ✗ rejected (E0904): integer quotient stored as a float
let f64 avg ← total / count

# ✓ real division
let f64 avg ← total ÷ count

# ✓ integer floor division stays `/`
let signed pages ← total / page_size
```

```fab
import from "norma:console"

main {
    let signed total ← 7
    let signed count ← 2
    let signed page_size ← 3
    let f64 avg ← total ÷ count
    let signed pages ← total / page_size
    console.out ⇇ "§\n"(avg)
    console.out ⇇ "§\n"(pages)
}
```

Code ported from C, Java, Rust, or Go changes its results on negative operands: do not carry over truncating division.

## section-banner-gates

**A multi-stage pipeline function opens each stage with a fixed-width banner, `# --- <short stage label> ---…---`, rather than a bare prose comment; a stage whose body is `require` validation carries the `(fail closed)` suffix, legacy `# --` banners normalize to `# ---`, and stray inter-stage prose folds into the banner label.**

non-preferred · Evidence: applied across a library's model pipelines (pre-LN, Q/K/V projections, attention, MLP, head, sampling stages).

scope: long staged functions — training and inference forward passes especially. Mark
validation stages fail-closed: they refuse bad input rather than guessing.

```text
# ✗ bare prose marks the stage
    # Pre-LN
    let _ ln1 ← x.layer_norm(axis 1, 0.00001, ln1_s, ln1_o)

# ✗ prose again, with no gate
    # Q/K/V projections (per-channel [8] biases)
    let _ q ← ln1 ⋅ wq
```

```text
# ✓ fixed-width banners gate each stage; validation says so
    # --- pre-LN -----------------------------------------------------------
    let _ ln1 ← x.layer_norm(axis 1, 0.00001, ln1_s, ln1_o)

    # --- scalar invariants (fail closed) ----------------------------------
    require ε ≻ 0.0 throw variant ShapeMismatch {message ← "epsilon"}

    # --- Q/K/V projections (per-channel [8] biases) -----------------------
    let _ q ← ln1 ⋅ wq
```

A long function with ungated stages is the finding; the fix is the banner, not a
rewrite. Banner width stays identical within a file so stages line up.
