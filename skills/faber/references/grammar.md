# Faber Grammar

Use this file when the task is about syntax, grammar, or whether a construct is legal Faber.

Primary source:

- `grammar/sources/source.fg`

Secondary source:

- `corpus/`

This file is a compact map. Quote the live EBNF section before claiming a construct exists.

## Locale spellings (read this first)

Faber's reader surfaces are **sealed per locale**: one file, one language.
**`en` is the default reader**, and this file spells everything in it: a file
with no locale frontmatter (and no package pin) reads as en. An en file may
state `locale = "en"` (most exempla do) and uses the English rows of
`locale/en/pack.toml`; the other packs sit beside it in `locale/`. The
compiler's canonical grammar names, and the Latin (`la`) locale spellings, are
Latin (`itera`, `summa`, `dum`, `si`), so a Latin file must say
`locale = "la"` in its `+++` frontmatter (or the package must pin it). Mixing
spellings inside one file is always a defect. Any Latin sample needs
`locale = "la"` to run as written.

The en forms writers most often need (all probed against the built binary):

| en spelling | Canonical (la) | Use |
| --- | --- | --- |
| `map from r let x { return x }` | `mapa ex r sit x { redde x }` | On clif, map one concrete record or rebuildable accessible class with one value binder and a pure body. `return` supplies the current immediate field value; labels and field types, and the source result type, are preserved. No field order or automatic descent is promised. Multiple sources are `E1842`, missing or multiple binders `E1843`, `at`/`apud` `E1844`, and `→` `E1845`; comma heads are `E1837`. Other backends refuse field maps. |
| `for from x` / `for ref m` / `for range a ‥ b step k` | `itera ex x` / `itera de m` / `itera ab a ‥ b per k` | iterate values / map keys / integer range |
| `for exclusive 16 let j ↦ f32` | `itera ante 16 sit j ↦ f32` | convert each named binder using ordinary `↦` rules; stepping remains integer |
| `for from a with b, exclusive n let x with y, i` | `itera ex a cum b, ante n sit x cum y, i` | comma-separated clauses are nested loops (leftmost outermost); `with`/`cum` joins lockstep sources and matching binders within one `from`/`ex` clause, while commas separate clauses and binder groups; each `range`/`ab` clause has one range and `ref`/`de` remains a single-source key loop; written binders open with `let`/`mut`, and the whole binder series may be omitted to discard values |
| `for from a with b at [i]` | `itera ex a cum b apud [i]` | `thread lane` spans the whole head, with coordinates outer first; a lockstep clause is one axis, fetching all provably equal-length sources at one shared coordinate; a shared write needs the full own tuple, so an unnamed lockstep axis cannot prove it; `E0648` still refuses a multi-binder range clause |
| `for from xs let x (while \| until) <cond> if <cond> { … }` | `itera ex xs sit x (dum \| donec) <cond> si <cond> { … }` | single optional mutually exclusive `while`/`dum` continuation guard (breaks when false; seeds `cond` directly into `flow_range` and narrowing) or `until`/`donec` stop guard (breaks when true; seeds `¬cond` into `flow_range` and narrowing; single-clause & lockstep `with` only, refused on comma multi-heads/`thread`/reductions), preserved verbatim by `faber format`, followed by single optional `if`/`si` filter guard (false skips / `continue`) |
| `reduce via sum from x at [i]? thread lane let s if cond? { … }` | `reducta via summa ex x apud? filum lane sit s si cond? { … }` | reduction with optional repeatable `if`/`si` filter guard after binders (false contributes the operator identity; guarded `max`/`min`/`argmax`/`argmin` return `T ∪ none`) |
| `reduce via sum from a with b let x with y { … }` | `reducta via summa ex a cum b sit x cum y { … }` | lockstep reduction: `with`/`cum` joins tight sources to one head (same joining rule as a `for` head) with one binder per source; a body is required; sources need provably equal extents and share one `at [i]`; a comma clause, `per` and `thread` are refused; tensor/matrix heads desugar; other heads are refused with `E0734` except supported Haskell, C, clif and COBOL range forms (below); boolean `and` on the result requires parentheses (`(reduce via all from flags) and ready`) |
| `for ∞ while <cond> { … }` | `itera ∞ dum <cond> { … }` | unbounded iteration with a continuation guard |
| `if` / `elif` / `else` | `si` / `sin` / `secus` | conditionals |
| `then` | `ergo` | one-statement body joint |
| `let` / `mut` / `ref` / `const` | `sit` / `varia` / `de` / `fixum` | run-time bindings (write-once / writable / read-only `ref`) and the compile-time constant (`const` / la `fixum` takes `=` only); a type-usable run-time size witness is `let size N ← n`. `ref` (la `de`) is a re-pointable read-only name over aliasing containers (including `pages`/`pages[N]`) and classes, a borrowed read-only view over bounded buffers that freezes the source while live (`E1535` on a write, `E1537` on an `own` move, released after the view's last use); bounded views cannot escape by storage or return except a `ref` return rooted entirely in `ref` parameters or the borrowed receiver (`E1539` otherwise), closure capture is currently always refused (`E1538`), and escaping storage is refused with `E1832`; `let _ c ← b` inherits a bounded view’s roots and freezes them until its last use, and re-pointing an existing `ref` view slot (`cur ← other`) is allowed if the new source lives at least as long as the slot; `ref` is refused with `E0739` on scalars and register-class `vector`/`matrix` |
| `fn` / `main` / `print` | `functio` / `incipit` / `nota` | declaration, entry, output |
| `class` / `interface` / `implements` | `genus` / `implendum` / `implet` | classes |
| `union` / `enum` / `variant` | `discretio` / `ordo` / `finge` | tagged unions, enums |
| `match` / `switch` / `case` / `default` | `discerne` / `elige` / `casu` / `ceterum` | dispatch; `match a with b` lists subject paths, with one pattern per subject in each arm (`with` = la `cum`) |
| `do … catch` / `guard` | `fac … cape` / `custodi` | handler block, guards |
| `coalesce` / `null` / `none` | `vel` / `nulla` / `nihil` (type) | nullable default, null value, null type |

**Canonical exemplars to copy, never transliterate:** en-locale iteration lives
in `corpus/reference/keyword/itera/` (see `apud-rank1.fab`, `apud-rank3.fab` and the en
files there), the device reduction in `corpus/reference/concept/summa/summa-en.fab`
(`reduce via sum from … at [i] thread lane let s { … }` inside a kernel entry), and tensor
glyph arithmetic in `corpus/reference/operator-group/*/glyph-*.fab`. When writing en Faber, open the nearest
exemplar first and match its spellings exactly.

Loop binder rule (see `itera_binding` and `conversio_tail` in `grammar/sources/source.fg`):

```ebnf
itera_binding ::= array_pattern | object_pattern | name_slot conversio_expr? (('cum' name_slot conversio_expr?) | (',' name_slot conversio_expr?))*
conversio_expr ::= conversio_tail
conversio_tail ::= '↦' type_annotation via_clause? inline_default?
```

## Core Shape

Programs are statement sequences. The driver peels the optional `+++` TOML header and any file sections before lexing.

Major statement families include:

- declarations: `fn`, `class`, `interface`, `type`, `enum`, `union`
- imports: `import`; file name: `module` (below)
- flow and control: `if`, `for`, `switch`, `match`, `guard`, `do`/`catch`
- imperative forms: `return`, `break`, `continue`, `throw`, `panic`, `assert`, `write`, `warn`, `debug`, `print` (la `redde`, `rumpe`, `perge`, `iace`, `mori`, `adfirma`, `scribe`, `mone`, `vide`, `nota`)
- entry and test forms: `main`, `main async`, `test`, `describe` (la `incipit`, `incipit fiet`, `proba`, `probandum`)
- inferred locals: `let`

## File Header and Sections

A file may label parts of itself with whole-line markers `+++ <format> [<name>] [hash]` (single spaces). The driver peels them before lexing; they are not token grammar.

| Marker | Section |
| --- | --- |
| `+++ toml` | TOML header, line 1 only (known keys include `locale`, `edition`, and `faber` version constraint: exact `"1.34.0"`, minimum `"1.34.0 ‥ ∞"` / `"1.34.0 … ∞"`, half-open `"1.34.0 ‥ 2.0.0"`, or inclusive `"1.34.0 … 1.38.0"`) |
| `+++ license <type>` | verbatim license notice (`+++ license mit`, `+++ license apache-2.0`); `<type>` matches `[A-Za-z0-9._+-]+`, one section per distinct type, empty body refused (`E1911`); preserved verbatim by `faber format` and ignored by compilation |
| `+++ latex explain` | verbatim LaTeX documentation for `faber explain` / `faber explain --path`, ignored by compilation |
| `+++ faber` | the program |
| `+++ faber test` | the tests, compiled and run only by `faber test` |
| `+++ <format> stdin` / `stdout` / `stderr` | input and expected output, read by `faber corpus` |
| `+++ sexp hir` / `air` / `mir` / `kir` / `lir` `[sha256:<hex>]` | portable S-expression IR section, optionally stamped (`faber emit --target hir --cache`) |
| `+++ lean model` `[sha256:<hex>]` | generated Lean 4 model section, optionally stamped (`faber emit --target <plugin> --cache`) |
| `+++ lean proof` | authored Lean 4 proof section, preserved verbatim by `faber format` and ignored by compilation |

Stream formats: `text` (whitespace rule below), `json` (one document, compared by value: key order ignored, numbers by exact decimal), `jsonl` (one document per non-blank line), `base64` (exact bytes, MIME-wrapped at 76 characters, marker ends `sha256:<hex of decoded bytes>`). A missing or wrong digest is `E0452` / `E0451`, and its help prints the right digest. Over 64 KiB decoded (`W0006`) or lines over 76 characters (`W0005`) is a warning. Use `base64` when a test must see exact bytes (trailing spaces, no final newline).

- No markers: the whole file is the program (most files).
- Code before the first marker is the program; sections may follow it.
- Once a marker has appeared, at least one Faber section is required (`+++ faber`, `+++ faber test`, or both) unless the file is a standalone `+++ sexp` IR document. Order is otherwise free; each section appears once (a `license` section once per type); no closers. `explain` is reserved on `latex` markers and `test` is reserved on `faber` markers beside the stream names.
- The legacy bare pair `+++` … `+++` on line 1 reads exactly as `+++ toml` … `+++ faber`. It is still accepted while files migrate, and `faber format` rewrites it to the labelled form; write the labelled form. A bare `+++` anywhere else is an error, including after `+++ toml` (close it with `+++ faber`).
- Any other line starting with `+++` reports a section-framing error (`E0459` malformed marker, `E0466` unknown format, `E0454` duplicate section, `E0465` `toml` not on line 1, `E0461` missing `faber` section, `E0455` empty `faber` section, `E0456` empty `faber test` section, …). A line starting with `+++` inside an open `«…»` or backtick literal of a Faber section is string payload and does not split the file; other payloads are not read for literals.
- `check`/`run`/`build` compile the program only and never compile a test section; `format` rewrites the program only and keeps the other sections byte for byte, in canonical order: header, license sections (authored order), `+++ latex explain`, program, tests, stdin/stdout/stderr, S-expression IR, Lean. Programs cannot read sections.

### Test sections (`+++ faber test`)

- A file may hold one test section beside its program, either order. A file whose only Faber section is the tests is a **test-only file** (start it with the `+++ faber test` marker, or a `+++ toml` header followed by it): `faber test` runs it, `faber check` type-checks it, `faber run`/`faber build` refuse it by name (`E1740`), and nothing may import it (`E0470`). Importing a file brings only its program section, never its tests.
- The tests see the program section's `@ public` top-level items in scope by name (an implicit self-import in the `let { … }` member form; calling a private top-level helper is `E0509`; a test-authored helper or import binding that shares an export's name wins). For `@ private` members of classes declared in the same file, a co-located `+++ faber test` section counts as part of the defining module and may read, write, call, construct, and `from`-update them.
- Standalone single files work: `faber test file.fab` analyzes the file's directory as a package, so the self-import and sibling imports link in-package instead of hitting the runner's provider-route refusal. `--no-package` keeps the bare route (imports there are refused by name on the JIT).
- Stream sections describe `faber run` of the program; test results are pass/fail and never compared against a stream section. A trap case's contract is its exit status plus a pinned code/class (`stderr_contains`); its `text stderr` section documents the reference wording and does not judge it.
- `.proba` files keep working during the transition; prefer test sections or test-only `.fab` files for new tests.
- `faber corpus` feeds a stdin section (text formats normalized, `base64` byte for byte, then closed) and compares stdout/stderr sections by format; `text` ignores trailing spaces, edge blank lines, CRLF and the final newline on both sides, and output that is not valid JSON against `json`/`jsonl` is its own failure. One stream has one section, whatever its format; a stream given both as a section and as a sidecar, `case.toml` key or `--expected` is an error.

```fab
+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\n"(2 + 2)
}

+++ text stdout
4
```

Tooling reads known header metadata such as `group`, `sectio`, `[probanda]`, and package keys consumed by `faber`. A reject exemplum keeps its oracle in the header as `diagnostics = ["E####", …]` (the flat `[EWI]nnnn` codes `faber check` must draw; `scripta/grammar-reject-harness.py` enforces it, and a `kind = "reject"` file without the key fails `scripta/check-corpus-expected`).

Inside quoted strings, `§` is the string-template hole; a line-start `§` is not a file directive.

## Module declaration and top-level constants

`module NAME` (la `regio NAME`) optionally names a file. Legal only as the file's very first
declaration, before any import or statement, at most once. Contextual: `module` is claimed
only in that leading position, so it stays an ordinary identifier everywhere else.

A module-level constant is a top-level `const T X = e` (la `fixum T X = e`): `=`, not `←`, because the
value is a compile-time domain fact (folded, `comptime`, or an embed; an out-of-domain constant is `E1069` regardless of store policy); `const _ X = e` infers the
type; `@ public` exports it. A top-level `let`/`mut` with `←` is `E1642`; `const` defines compile-time values with `=` and is not a run-time binding form (`const T x ← e` reports `E0310`). `static` is not a module or class-member declaration form (`E0319` / `E0320`); write a module constant as `const`. `embed "path"` (la `insere "path"`) is a build-time file embed, read once at
build time, package-relative path, no `..` escape; `string` requires valid UTF-8, `list<b8>` reads raw
bytes. `embed` is contextual: claimed in expression position only when directly followed by a
string literal. It is admitted only as the whole initializer of any `=` constant (module level or
block level) or `class` field default under any modifier; elsewhere `E1637`.
`comptime { … }` (la `praefixum { … }`) is legal as the direct initializer of every `=` binding; its body
stands alone: no captures of enclosing parameters, locals or `self` (`E1652`), no
type parameters (`E1660`).

Unmarked top-level declarations are module-private by default; `@ public` exports, `@ internal`
is package-internal-only, `@ private` is an explicit private marker (la `publica`, `interna`, `privata`).
A leading-underscore name is a warning (`W0049`), not an error.

## Canonical Declaration Forms

Variables (`let` is write-once, la `sit`; `mut` is writable, la `varia`):

```fab
main {
    # let: write-once
    # mut: writable
    let string name ← "Mark"
    mut signed index ← 0
    # inferred forms write the `_` type slot; `let inferred ← 1` is E0288
    let _ inferred ← 1
    mut _ total ← 0
    let list<string> xs ← empty
    # deferred: assign exactly once before any read
    let signed late
    # ref: re-pointable read-only name over an aliasing place (la de)
    ref list<string> cur ← xs
}
```

`let _ name` with no initializer is the inferred deferred form (assign it exactly once before reading it); `let name` without a type slot is `E0288`. `let`/`mut T x ↢ future` and
`let _ x ↢ future` are the await-directed initializers (`↢` is not an
expression operator and cannot target an existing place).

Functions:

```fab
import from "norma:console"

fn greet() {
    console.out ⇇ "Hello"
}

fn double(signed n) → signed {
    return n * 2
}
```

Parameter and field markers:

- ownership prefixes `ref` / `mut` / `own` / `copy` (la `de` / `varia` / `penes` / `exemplum`) appear in type position (`owned_type ::= ('de' | 'varia' | 'own' | 'copy')? base_type` in the grammar, which uses the canonical keys), not as parameter prefixes
- call-site markers repeat the parameter's marker on the argument: a `mut` / `own` / `copy` parameter is called with `bump(mut a)`, `eat(own a)`, `dup(copy a)`; `ref` is optional (`argument ::= template_argument | (call_marker | 'axis')? 'sparge'? expression`). It applies to every source-signature function and to a method's arguments (`obj.run(mut src)`, no receiver marker), and function-value calls use the modes in the function type; built-in/intrinsic methods are exempt. Missing, mismatched, or read-only markers report `E1550` / `E1549` / `E1551`; a temporary to `mut` is `E1504`; `own`/`copy` take a fresh value (`eat(own make())`)
- kernel argument exclusivity is field-path aware: sibling fields of one record with at least one `mut` and disjoint underlying storage are disjoint for a launch (`run(raw, mut p.a, mut p.b)` writes both in one call), while the same field, a prefix path (`p` against `p.a`), or the whole record beside one of its fields overlaps, and a path divergence the checker cannot resolve through record-typed fields (`n.inner.a` against `n.other.a`) stays refused — `E1559` (and borrow conflict errors `E1532`–`E1535`). Parameter trust applies across arguments: two distinct parameters overlap unless at least one is `mut`/`own` (la `varia`/`penes`), so a writable argument beside any argument from another plain parameter is refused, while read-only duplicates are always legal (`E1559` reports only when at least one argument is writable)
- parameter writes follow the marker, never a binding word (parameters take no `let`/`mut`/`const`): unmarked and `ref` are read-only (`E1502` / `E1506`), `mut` writes the caller's value, `own` and `copy` are always writable by the callee (method call, field store, reassignment, element store; an `own` tensor may be rebound whole, a `mut` tensor may not). Only a whole local binding may be passed as `own`: field/element, unmarked parameter, module constant, or `for` binder is `E1564` / `E1565` / `E1563` / `E1562` (`copy b.xs` is fine and keeps `b` alive); after `eat(own a)` a later read of `a` is `E1529` (also `E1526` moved in loop, `E1527` moved name captured by closure; `own`/`copy` belong on the value side of a binding, `let _ b ← own a`, and a binding-position marker is `E0287`)
- `readonly` (la `immutata`) functions, class methods and interface methods reject `mut` parameters, including `axis mut`, even when unused (`E0987`). Inside a readonly callable the receiver, parameters, and a closure's outer captures are deep read-only (`E0988`); local `mut` bindings, host I/O, and `async` remain allowed, and unlabeled callables are never inferred readonly.
- `arena` (contextual postfix modifier in both `en` and `la`) runs a concrete synchronous function or class method body inside a pooled child arena, resets all scratch chunks on exit (retaining up to 1 MiB warm per pooled child), and promotes only the returned value or error-channel payload into the caller's active arena. Scalars, root-owned tensors, direct `sret` wide values, rodata, and parent-owned values pass through without copying. It composes with `pure` and `readonly`, and is refused on interface methods (`E1964`), kernels (`E1965`), `answer` routes (`E1966`), closures (`E1967`), function types (`E1968`), `static`/`async`/`generator` postures (`E1969`), generic declarations (`E1970`), `mut` non-scalar parameters (`E1971`), `mut` receivers (`E1972`), non-promotable inputs (`E1973`) or exits (`E1974`), `thread` loops (`E1975`), and `do device` blocks (`E1976`).
- `?` may replace a parameter's positional name (`fn f(signed ?) { … }`): it binds nothing, cannot be read, may repeat in one scope, and raises no unused-name warning. `_` is not a parameter-name placeholder; it fills type/shape slots, while `?` fills name slots.
- `rest` (la `ceteri`) — rest parameter
- `optional` (la `sponte`) — optional/voluntary declaration slot (post-name) on fields; on a parameter it is retired (`E1889`), write `T ∪ none x coalesce null` (la `T ∪ nihil x vel nulla`)
- `as` (la `ut`) — alias
- `coalesce` (la `vel`) — default expression on a declaration slot
- generic parameters live in `<>` after the name: `fn f<T, size N>( … )`, type parameters first,
  `size` (la `magnitudo`) size parameters after them; there is no `prae typus` parameter form
- a float-constrained type parameter takes the locale's float type word before its name:
  `fn keep<float F>(F value) → F` (la `functio keep<fractus F>(F value) → F`); `float`/`fractus`
  is claimed as a marker only when followed by a parameter name, so `<float>` remains an ordinary
  type parameter named `float`. It may take a type default (`<float F = f32>`), but no `implements` bound.
- integer-width type parameters take `signed` (la `signatus`, witnesses concrete `signed[2..=65535]`,
  including byte/word shorthands `i8`..`i512`) or `unsigned` (la `insignatus`, witnesses concrete
  `unsigned[1..=65535]`, including byte/word shorthands `u8`..`u512`; bare `signed`, `unsigned`, and
  `signed` are refused as witnesses) before the name: `fn sum<signed I>(list<I> xs) → I`.
  Like `float`, the word is a marker only before a parameter name; defaults are allowed
  (`<signed I = i32>`), `implements` bounds and `@ faber type` (legacy `@ radix typus`) are not. In the body `I op I → I`
  for `+ - * / %`, bitwise and shifts; arithmetic is exact and only a store into `I` applies the
  instance's width, so `let I x ← 960` is a compile error for an `i8` instance only
  (`E1069`). Constants in comparisons are not stores. Mixing `I`
  with a concrete width or another parameter is refused; `÷` on `I`/`U`
  (`E1175`) and unary `-` on `U`
  (`E1298`) too. Methods, `↦`, `for range 0 ‥ n` and `t[[i]]` work.
- raw-bits type parameters take `bits` (la `bits` too, witnesses `b8`..`b64`):
  `fn keep<bits B>(B value) → B`; other witnesses are `E1110`.
  In the body `B` follows the `bN` rules once for every width: `∧ ∨ ⊻ ∼`, shifts by an integer
  count, equality and ordering; arithmetic and mixing with a concrete `bN` are refused. A
  constant must fit each instance (`let B m ← 0x1ff` refuses `b8`), and `B ↦ u32`,
  `list<b8> ↦ list<B>` (with or without `via le|be`) and `list<B> ↦ string` are judged per
  instance.
- word type parameters take `word` (la `verbum`, witnesses any word-aligned `bits` width `W ≥ 32` with `W % 32 == 0`, including `b32`..`b512`, `words[N]`, `bits[32 * N]`):
  `fn xor_fold<word W>(list<W> xs) → W`; other witnesses are `E1308`.
- page type parameters take `page` (la `pagina`, witnesses `pages[N]` for `1 ≤ N ≤ 65535`):
  `fn zero_word<page P>(ref P buf) → words[32]`; other witnesses are `E1222`.
  Word (`words[N]`, `1 ≤ N ≤ 2047`, unifying with `bits[32 * N]`) and page (`pages[N]`, `1 ≤ N ≤ 65535`) forms also resolve in type aliases, generic defaults and schema columns. A visible module `const size` may supply a size argument in an alias,
  including an imported generic alias (for example `type T = dt.LayerWeights<size D, size 4>`).
- `at [j]` coordinates and `size N` value reads are widthless dimensions (`0 ‥ E`): beside a
  `signed I` / `unsigned U` value they adopt its type (`let I jj ← j % (2 * h)`), and an
  expression of only dimensions and constants stores into `I` / `U` through the checked store
  (`let U p ← j - 1` traps when `j` is 0 unless `if j ≻ 0` proves it). In a kernel, `j` beside
  `u32` / `u64` adopts that width. Unguided, `j` stays `i32` in kernels and `signed` on host.
- explicit generic arguments at a call echo the kind the signature declares: an explicit size
  carries the `size` marker (la `magnitudo`), `mk<signed, size 4>(xs)` for `fn mk<T, size N>`,
  `tensor.construct<signed, size [4]>(xs)` for a whole shape (`size [2, 3]`, naturals only), and
  `f<size n>(x)` for an in-scope integer. The list binds by marker (a `size` argument binds the
  next `size` parameter, an unmarked one the next type parameter), and the marker is required:
  a bare `mk<signed, 4>(xs)` is `E1570`, `size` on a callee with no `size`
  parameter is `E1571` (`corpus/reference/concept/generic-call-size-arguments/call-size-args.fab`,
  `corpus/reference/operator-group/size/lista-tensor-explicit-shape.fab`)

- Associated-size projections use declared interface evidence, not shape-based inference. A bound intersection may supply the row from any bound; repeated bounds or rows still name the same projection. A class's checked `const size` supply is a natural literal or its own forwarded size parameter. The witness stays symbolic by identity, without a shape solver or synthesized zero/fallback.

  English:
  ```faber
  interface Measured { const size D }
  class Fixed implements Measured { const size D = 4 }
  class Box<size N> implements Measured { const size D = N }
  class Slot<size N> {}
  fn consume<size N>() {}
  fn use<M implements Measured>(Slot<size M.D> slot, tensor<f32, [M.D]> dims) → signed {
      consume<size M.D>()
      return size M.D
  }
  ```
  Latin:
  ```faber
  implendum Mensuratum { fixum magnitudo D }
  genus Fixum implet Mensuratum { fixum magnitudo D = 4 }
  genus Arca<magnitudo N> implet Mensuratum { fixum magnitudo D = N }
  genus Locus<magnitudo N> {}
  functio consume<magnitudo N>() {}
  functio utere<M implet Mensuratum>(Locus<magnitudo M.D> locus, tensor<f32, [M.D]> dims) → signatus {
      consume<magnitudo M.D>()
      redde magnitudo M.D
  }
  ```
  `M.D` is one extent atom in tensor and bounded brackets (`list<f32, [M.D]>`, la `lista<f32, [M.D]>`). Applied generic arguments and calls require `size M.D` (la `magnitudo M.D`), otherwise `E1570`; value reads require the marker too, with bare `M.D` refused as `E0505`. An unbounded parameter is `E1931 assoc_size_param_unbounded`; a member absent from its bounds is `E1932 assoc_size_member_unknown`. Ordinary fields, concrete class constants, qualified types and numeric type-parameter members are unchanged.

Recoverable errors:

- `→ T` — success return type
- `⇥ E` — alternate error-channel type
- `do { ... } catch err { ... }` — explicit do-block with a local handler

`coalesce` is also local nullable elimination in expression position (`T ∪ none coalesce T → T`). It is not logical `or` (la `aut`).

## Shaped conversion arrows

`↠` and `↞` perform elementwise width conversion of fixed-rank
`tensor`, `vector`, and `matrix` values with numeric or complex elements. CLIF
host complex casts convert both components; unsupported targets remain fail-closed.
`value ↠ ElemType` names a scalar target element and preserves the container and shape; `place ↞ value`
and a typed declaration with `↞` use the destination type and require the same
family and shape. Their precedence, `via` and `⊥` tails follow `↦` and `↤`,
respectively; `↞` requires a concrete place and associates right. Each cell uses the
scalar conversion policy and any scalar default. `↦` and `↤` reject
same-family shaped conversions; cross-family and codec conversions remain.

## Conversion-Directed Assignment (`↤`)

`place ↤ value` evaluates the right side, converts it to the statically known
type of the left place through the existing `↦` route, then assigns. Same
precedence and right-associativity as `←`. The
operator is preserved verbatim through syntax and emission — never rewritten
to `←` or `↦`. Both `via` hints and `⊥ default` (see **Format (`¶`) and default (`⊥`)** below) follow `↤` directly; `⊥` is legal only on
`↤` (not `←`) and attaches to the nearest `↤` in a right-associated chain. Prefer `↤` over repeating the destination type with `← … ↦ T`.

```fab
import from "norma:console"

main {
    mut signed count ← 0
    mut signed a ← 0
    mut signed b ← 0
    # string → signed conversion, then store
    count ↤ "42"
    # typed initializer: convert to the written type (scalars, tensors, vectors, bytes)
    let signed typed ↤ "7"
    let tensor<f32, [4]> weights ↤ [1.0, 1.5, 2.0, -3.0]
    let list<b8> raw ↤ weights via le
    # ⊥ default stored only on conversion failure
    count ↤ "x" ⊥ 0
    # right-associated: inner converts first
    a ↤ b ↤ "42"
    console.out ⇇ "§ § § § § §\n"(count, typed, weights, raw, a, b)
}
```

Rejected: `let _ x ↤ …` / `mut _ x ↤ …` and destructuring with `↤` (`E0268`, no concrete destination type), and `let x ↤ …` (`E0288`, missing type slot). Typed `let`/`mut T x ↤ …` declarations are accepted (awaited bindings use `↢` or `← await`).

## Numeric Model

Teaching exemplar: `corpus/reference/operator-group/numerus/numerus-widening.fab`.

- **Sign domain and width are separate.** `signed` (la `signatus`) admits negative and nonnegative exact integer values; `unsigned` (la `insignatus`) admits only nonnegative values. They are named for the mathematical domain rather than `int`/`uint` because `int` conflates sign with a target-chosen storage width (32-bit, 64-bit, or natural), while expression-side numbers in Faber are exact values with no width of their own: width is a separate layer (`signed[W]`/`unsigned[W]`, `i8`…`i512`/`u8`…`u512`, or `inf`). `unsigned` is the right domain for counts, sizes, indices, and extents that cannot be negative, so the compiler and targets do not carry redundant negative-domain checks; `signed` is for values that may be negative. `int`/`numerus` are retired (`E1980`). This is not C unsigned arithmetic: an `unsigned` cell does not wrap implicitly. Store policies are explicit and destination-owned: `trapping<W>` checks (bare `W` is trapping), `saturating<W>` clamps once at the store, `wrapping<W>` reduces modulo the width or range, and a range (`lo ‥ hi` half-open, `lo … hi` inclusive) refines the destination and must respect the sign domain. Floats are signed IEEE values; ranged `trapping`/`saturating` reject `NaN`, and distinguish `0.0 ‥ ∞` (excludes `+∞`) from `0.0 … ∞` (includes `+∞`); `wrapping` over floats is refused. See `docs/design/numeric-model.md` for the full rationale and policy matrix.
- **Exact values, checked stores.** Host integer arithmetic computes the exact result and widens across power-of-two static containers (`u8 + u8` is `u16`, `u8 - u8` is `i16`, `u64 + u64` is `u128`, `u64 - u64` is `i128`). A value is checked only where it lands in a typed slot (declaration, assignment, field, argument, `return`, element). A trapping slot traps with "N does not fit in `T` (…)"; `wrapping<W>` reduces; `saturating<W>` clamps once at the store. An expression with no slot never traps for size. Device kernels remain capped at 64-bit integers; an operand typed `inf` has no static bound (see **The unbounded integer `inf`** below). An implicit trap never enters `⇥`; explicit `↦ T` is the recoverable form.
- **Untyped constants** are exact values that join the other operand's range (`x + 10` is the same operation at every `x`). Every `=` initializer (module `const`, local `const`, class field default `=`, and construction `=`) is a domain fact and rejects any out-of-domain constant with `E1069` regardless of store policy (`trapping`, `saturating`, or `wrapping`); runtime `←` stores apply the destination's policy. `_` slots take the range type (or `signed` for constants alone).
- **Division.** `/` floors, `%` takes the divisor's sign (`-7 / 2` is `-4`, `-7 % 2` is `1`); `÷` is true division (`f32` for an 8/16-bit widest operand, else `f64`; `7 ÷ 2` is `3.5`).
- **Families.** Implicit integer widening is lossless only, and `u64` has no implicit widening: a typed `u64` with a typed signed operand is a compile error (fix with `↦`); constants are exempt. Crossing integer / decimal (`d64`) / float needs `↦`; comparisons across families are exact and need none (`i64 ≺ f64` is legal). A kernel widens integers by the same lossless join, and refuses an implicit float join that would yield `f64` (`E1183`; write `x ↦ f64`).
- **Bits.** On numbers shifts are unmasked (`x ⇐ n` is `x·2ⁿ`); `∼ x` is `-x - 1`; for fixed-width complement or hashing use `wrapping<W>`. Raw `bits[W]` requires a static width `1..=65535`; `b8 b16 b32 b64 b128 b256 b512` are aliases, and bare `bits` is refused. These are not numbers: each operation acts at its own width (`0xF0 ⇐ 4` on a `b8` is `0x00`, `∼ 0xF0` is `0x0f`, a shift by W or more gives zeros, a negative count is an error). They support equality, unsigned-pattern ordering and `∧ ∨ ⊻ ∼ ⇐ ⇒`; exact-width scalar bitcasts use `↦`, including `d64 ↔ bits[64]`. Generic `<bits B>` and packed `tensor<bits[W], …>` are supported, subject to target restrictions.
- **Multi-word values (`words[N]`).** `words[N]` (la `verba[N]`, `1 ≤ N ≤ 2047`) resolves identically to `bits[32 * N]`. Value-class (copy). Shares the full unified `bits` operator set — same-width `≡`/`≢`, unsigned ordering `≺ ≼ ≻ ≽`, bitwise `∧ ∨ ⊻ ∼`, masked shifts `⇐ ⇒`, and word-lane indexing `x[i] → b32` (`0 ‥ N`, little-endian word order) — and refuses arithmetic (`+ - * / % ÷`, unary `-`). Explicit conversions (`↦`): universal exact-width bitcasts without `via` (`words[N] ↔ words[N]`, `words[1] ↔ i32|u32|f32|b32`, `words[2] ↔ i64|u64|f64|b64`, `words[4] ↔ i128|u128|b128`, `words[8] ↔ i256|u256|b256`, `bits[32 * N] ↔ signed[32 * N]|unsigned[32 * N]`), `words[N] ↔ list<b32, [N]>` and checked `list<b32>` (no `via`), `words[N] ↔ list<b8, [4 * N]>` and checked `list<b8> via le|be`, `list<words[N]> ↔ list<b32>` (`N ≥ 2`, no `via`), `list<words[N]> ↔ list<b8> via le|be`, `string ↦ words[N] via hex` (failable), and `words[N] ↦ ascii[8 * N] via hex`.
- **Page-aligned buffers (`pages[N]`).** `pages[N]` (la `paginae[N]`, `1 ≤ N ≤ 65535`) holds `N` 4 KiB pages = `32 * N` `words[32]` = `1024 * N` `b32` = `4096 * N` bytes. Buffer-class aliasing container (explicitly excluded from explicit-value bounded buffers: unmarked `b ← a` shares storage, `let` into `mut` is `E1662`, and `ref`/`mut`/`own`/`copy` apply; a live `ref` freezes writes and `own` moves on the source until last use). Admits same-width `≡`/`≢`, word-wise `∧ ∨ ⊻ ∼`, and sub-unit indexing `x[i] → words[32]` (`0 ‥ 32 * N`, composing with `words[32][j] → b32`); refuses arithmetic (`+ - * / % ÷`, unary `-`), implicit ordering (`≺ ≼ ≻ ≽`), and cross-page shifts (`⇐ ⇒`). Explicit conversions (`↦`): `pages[N] ↔ pages[N]` (no `via`), `pages[N] ↔ list<words[32], [32 * N]>` and checked `list<words[32]>` (no `via`), `pages[N] ↔ list<b32, [1024 * N]>` and checked `list<b32>` (no `via`), `pages[N] ↔ list<b8, [4096 * N]>` and checked `list<b8> via le|be`; direct `pages[N] ↔ string`, cross-width `pages[N] ↔ pages[M]`, scalar/`words[M] ↔ pages[N]`, `pages[N] ↔ list<b16|b64|u32>`, and `pages[N] ↔ tensor<…>` are refused.
- **Float to integer.** A float or `d64` source needs a rounding choice: `x ↦ signed via floor|ceil|half_even|trunc`; the bare `x ↦ signed` is `E1367`, and `⊥ default` / `⇥` follow the `via` as for any failable conversion (`corpus/reference/operator-group/conversion/float-to-int-via.fab`). The glyph `⌊x⌉` (nearest) is the short form of `via half_even`.
- **Local constant.** `const T x = e` is a compile-time local whose value must lie in `T`'s declared domain (`E1069` otherwise, regardless of policy); a run-time binding uses `let T x ← e`, while `const T x ← e` reports `E0310`.
- **AIR lane.** In an `@ faber lane "air"` function (legacy `@ radix lane "air"` emits `I0010`) every integer store and operation must be proven to fit by the range rule; otherwise it is a compile error (declare a wider slot or use `↦ T ⊥ default`). `src.gather(axis k, ids)` and `dst.scatter<via sum>(axis k, ids, src)` admit static axes and rank-one i32/u32 IDs to AIR; the indexed MIR bridge, the interpreter, and the clif-jit CPU bridge all run these operations, with host semantics: gather copies the selected slices in id order along the axis, and scatter applies update slices in logical lane order, so duplicate ids under overwrite keep the last logical lane's update while the reduction policies accumulate in lane order. Static out-of-range axes are rejected (`E0840`), as are scatter updates with a statically mismatched shape (`E0899`): the update shape must match the destination with the selected axis replaced by the ID count. `table.gather(ids)` is admitted there with a run-time rank-one `tensor<u32, [n]>` ids operand (static `n`); MIR execution traps on out-of-bounds gather and scatter indices. Native StableHLO/XLA clamps out-of-bounds gather indices and drops out-of-bounds scatter updates; portable programs must supply in-range indices. The generated companion's table gradient is the compiler's scatter-add (repeated ids accumulate, unselected rows stay zero). The KIR device path lowers explicit indexed gather and scatter at any static axis, and the legacy axis-zero `TensorScatterAdd`. Indexed scatter starts from the destination tensor and scans IDs in logical order in each output lane. The KIR bounds stage checks IDs even when the result has no elements.
- **The unbounded integer `inf`** (teaching exemplar `corpus/reference/type/inf/inf.fab`, with `corpus/reference/operator-group/inf-conversio/inf-conversio.fab`, `inf-json.fab`). The bare marker `inf` is an integer with no bound — opt in by declaring a slot `inf` or converting an operand `↦ inf`; nothing becomes `inf` by default, and a lone literal of any length defaults to `signed` (a literal past `u64` needs a wide integer slot or `inf`, else `E0972`). `inf`, `trapping<inf>`, `wrapping<inf>`, `saturating<inf>` (la `exactus`/`modulus`/`saturatus`) all name the same type; the marker is ASCII in every locale, with no prefixed sugar (`linf` is an identifier). `inf` is the implicit lossless target of every integer width including `u64` (`let inf x ← u` needs no `↦`) and widens into nothing; on the host `u64 - u64` widens to `i128` without `inf`, while opt-in `inf` lifts any static bound. On `inf`: `+ - * ⇐ power` never trap, `/` `%` floor, `∧ ∨ ⊻ ∼` use infinite two's complement, a zero divisor or negative shift count/exponent still traps, comparisons against every integer width, `d64` and float are exact, and an `inf` is a valid `map` key. Narrowing back is a checked conversion: `x ↦ u64 ⊥ 9` (a value that does not fit takes the default; without `⊥`/handler it is `E1138`), `↦ wrapping<W>` reduces and `↦ saturating<W>` clamps (never fail); `↦ float` rounds and a magnitude past the float range is `inf`/`-inf`; a float or `d64` → `inf` needs an explicit rounding hint (`via floor`, `ceil`, `half_even` or `trunc`) and a NaN or infinite float fails; text parses any number of digits (`"ff" ↦ inf via hex`); `inf ↦ list<b8> via be`/`le` is minimal two's complement. A store from `inf` into a bounded slot traps (``300 does not fit in `u8` ...``). `inf` is host-only: `E0759` (tensor/vector/matrix/`sparse` element), `E0679` (kernel), `E1581` (AIR lane). `∞` is the float infinity, never an `inf` value, and a float ∞ prints as `inf`. Targets: `clif-jit`, the interpreter, Python, and sexp carry it; Swift and external emitter plugins fail closed by name (`inf_target_unsupported`) — check `faber targets` for per-target gaps.
- **`≈` on integers.** Between integers of any width including `inf`, `≈` is one exact rule, `10⁹·|a − b| ≤ max(|a|, |b|)`, not a float compare (`corpus/reference/operator-group/fuzzy-eq/approx-integers.fab`).

## Bit Reinterpretation and Float Field Reads

- Bit patterns go through the raw-bits markers `b8 b16 b32 b64` (bits are not numbers): `x ↦ b32` reads the pattern of an `f32` (`↦ b64` for `f64`), `u32 ↦ b32 ↦ f32` and `u16 ↦ b16 ↦ f16` reinterpret a pattern as a float; reinterpretation, never value conversion.
- **The `via` clause.** A convert hint follows the target: `x ↦ u16 via le`, `"ff" ↦ i32 via hex`, `65 ↦ string[1] via code`; register targets take it too (`v ↦ list<b8, [16]> via le`). The text/byte hint set is `hex`, `bin`, `oct`, `be`, `le`, `code`, and a float or `d64` to integer takes the rounding hints `floor`, `ceil`, `half_even`, `trunc`; it binds tighter than `⊥` and applies per hop (`list<b8>[0 ‥ 2] ↦ u16 via le ↦ b16 ↦ f16 ↦ f32`). On bits lists a `via le|be` clause is required when the bit width changes (`list<b8> ↦ list<u16> via le`) and refused on a multi-byte same-width row (`list<b16> ↦ list<u16>`); on 8-bit elements (`list<b8> ↦ list<u8>`) it is an optional no-op. `via` is a contextual keyword (an ordinary identifier elsewhere).
- **Scalar bytes.** `value ↦ list<b8, [4]> via le` encodes a `u32`, `i32`, or `f32`; use 2 bytes for `i16`, `u16`, `f16`, or `bf16`, and 8 for `i64`, `u64`, or `f64`. The same widths apply when decoding; use `via be` for big-endian. A missing hint is `E1393`, a wrong byte width is `E1394`. Widen the bounded result to `list<b8>` to read it back, e.g. `raw ↦ u32 via le`. The checker admits half floats in both directions and MIR/CLIF lowers them; the MIR interpreter declines reads (`BYTES_ENDIAN_WIDTH_UNSUPPORTED`) and writes (internal error). Go declines scalar encoding (`go_scalar_octeti_conversio_unsupported`); Rust emission is external and half-float support is unconfirmed in-tree. Check other targets individually.
- **Sized byte views.** `raw.slice<size 4>(off)` borrows four read-only bytes from a `list<b8>`; `off` and the size are checked against the visible length, including for nested views. Handle failure with `⊥` or `⇥`. The view cannot outlive its source, and the source cannot be written or moved while the view is live. A two-argument `slice(lo, hi)` copies instead. A view can feed an endian conversion directly: `raw.slice<size 4>(off) ↦ u32 via le`.
- **Bulk bytes ↔ tensor.** `list<b8> ↦ tensor<E, shape>` reinterprets a whole byte buffer in row-major order, and the inverse `tensor ↦ list<b8>` is shipped and infallible. For elements wider than one byte write `via le` or `via be` (no hint, or `Bits`/`hex`, is `E1379`); on one-byte `u8`/`i8` elements it is an optional no-op. `E` is one of `u8 i8 i16 u16 i32 u32 i64 u64 f32 f64` (fixed-layout record elements also have supported forms; another element type is `E1376`). Shapes may carry supported run-time extents, e.g. `tensor<f32, [2, size n]>`. A pure bit copy (NaN payloads, `-0.0`, subnormals survive); the byte count must equal `product(shape)·w`: a statically known mismatch is `E1377`, a dynamic one is a recoverable error (`do { } catch`/`⊥`/`⇥`; a bare `↦` outside `main` needs a handler). Example: `let tf32[2, 2] m ↤ raw via le`. Decode a whole buffer at once this way, never element by element; `list<f32> via le` is still `E1430`. Byte-list/tensor conversion diagnostics are `E1376`–`E1379` (`list<b8>` → tensor) and `E1426`–`E1427` (tensor → `list<b8>`); check target support before choosing an emitter.
- **Complex tensor bytes.** `list<b8> ↔ tensor<complex<T>, S> via le|be` encodes real then imaginary component, each in the indicated byte order. The byte list must be unbounded `list<b8>`: bounded byte lists are refused with `E1430` in both directions. Decode requires exactly `product(S) · 2 · sizeof(T)` bytes and fails at run time on mismatch; missing endian and non-byte-aligned components are `E1352` and `E1353`. The MIR interpreter implements the row; CLIF lowers both directions for component carrier widths of 8, 16, 32, or 64 total bits, including 8-bit formats, `f16`, `bf16`, `f32`, `f64`, and `float[E,M]` formats of those widths. Other carrier widths decline by name (`clif_complex_tensor_bytes_not_yet`).
- For float classification use `x.finite()`, `x.infinite()`, or `x.nan()`; bit reinterpretation (`x ↦ b32 ↦ u32`) remains useful when inspecting the IEEE fields themselves.

## Into (`⇇`)

`target ⇇ value` is the one into-operator, and the `(value, target)` pair
decides what it does. With tensor storage on the left, every value of the
tensor `value` is copied INTO the existing storage of `target`: the storage
identity is preserved, so every alias of the target sees the new values. `←`
only ever rebinds a name; `⇇` is the one way to write into a tensor that
already exists. With a `Sink<T>` on the left, `target ⇇ item` adds one item to
the sink and is the operator form of `target.sink(item)`; the item must be
exactly the sink's `T`, with no implicit conversion. The direct byte-codec exception
`buf ⇇ (value ↦ list<b8, [4]> via le)` appends a `u32` value’s encoded bytes to a mutable
`list<b8>` without an intermediate list. Only directly written, unrecovered conversions
of supported sized scalars qualify; their width and endian requirements still apply.
Other byte-list items are not implicitly flattened. A pair that is neither is
`E1180`. It is a statement (result `void`), single only
(`transfer ::= ternary ('⇇' ternary)?`), and binds above assignment and below
ternary, so `output ⇇ (q ⋅ kt) ⊙ s` copies the whole product.

```fab
import from "norma:console"

fn fill(mut tf32[2, 2] target, tf32[2, 2] source) → void {
    target ⇇ source.transpose()
}

main {
    let list<f32> flat_source ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> flat_target ← [10.0, 20.0, 30.0, 40.0]
    let tf32[2, 2] source ↤ flat_source
    mut tf32[2, 2] target ↤ flat_target
    # `←` makes an alias of the same storage
    let tf32[2, 2] alias ← target

    fill(mut target, source)
    # writes in place; `alias` sees it
    target ⇇ source + source
    console.out ⇇ "§\n"(alias.flatten())
}
```

The copy-into rules, each a named diagnostic:

- The target and value have the same element type and shape (`E0863`;
  a static shape mismatch is `E0899`). Extents that are
  run-time values are decided when the copy runs: a mismatch stops the program
  with `tensor copy into shape mismatch`. `⇇` has no error channel, so `⇥` and
  `do … catch` do not carry or catch it.
- The target is writable tensor storage: a `mut` parameter, a `mut` local,
  a field of a writable root, or an inline contiguous window of such storage.
  This admits scalar leading-axis tensor indices (rank ≥ 2), sized tensor
  slices on MIR/Cranelift, and explicit `view<_>()` calls in `⇇` and `mut`
  positions. A saved view, strided view, or two-argument slice is not a writable
  window (`E1554` for `⇇`). A `let` or `const` is not writable (`E1501`), and
  scalar/list/matrix/vector targets do not use tensor `⇇` (`E1180`). Same-root
  windows alias, even at different offsets; a value-position `view<_>()`
  remains fresh. Host MIR lowers contiguous windows and `mut` arguments to
  zero-copy views; kernel-body windows remain unsupported. Ordinary `←` stores
  to windows fail in semantic analysis (`E1285` for bracket windows, `E1508`
  for `view`/`slice` targets); `E1848` is a lowering-internal MIR guard.
  Unsupported `⇇` destinations are `E1849`; the Rust emitter also fails closed.
- The value may be a view but must not alias the target
  (`E1552`, `←` aliases count).
- There is no value use (`E0864`), for either pair.
- There is no chain (`a ⇇ b ⇇ c` is `E0393`), for either pair.
- A whole-tensor `←` into a host `mut` tensor parameter is an ordinary rebind (`corpus/reference/operator/transfer/copy-into-rebind-host.fab`). Inside a kernel a `mut` tensor parameter is device storage and cannot be rebound whole (`E1561`, help names `⇇`); use `⇇` to write its existing storage (`corpus/reference/reject/transfer/copy-into-rebind-reject.fab`).
- Program output is `console.out ⇇ "§\n"(x)` after `import from "norma:console"`; `print` (la `nota`) is Faber 1.x compatibility syntax (`W0064`).

Execution paths: the MIR interpreter, Cranelift JIT, Rust (`Tensor::write_values`), and Metal/WGSL
kernels (the value is computed straight into the output buffer) carry it. TypeScript and Python
emit the carrier's `writeValues` call, and Go emits `Impone`; Swift, LLVM, Wasm and sexp
fail closed by name. See `crates/radix-module/src/codegen/copy_into_emit_test.rs` for
source-emitter coverage. Teaching exemplum:
`corpus/reference/operator/transfer/transfer.fab` (negatives `transfer/copy-into-*-reject.fab`).

## Classes, Interfaces, Unions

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

Variant calls `Variant(...)` and `Union.Variant(...)` are rejected (`E1881`); use `variant Variant { field ← value } ∷ Union` (la `finge`). Class, record, and variant construction uses runtime field stores such as `Type { field ← expr }` or `Type { field ↤ expr via policy ⊥ fallback }`. Legacy `field = expr` remains accepted during migration; an out-of-range constant integer fact is `E1069` even for a wrapping or saturating field, whereas `←` applies the destination policy. Bare `{ field ← value }` takes an expected class or record type (without one it defaults to `record<*>`); the quoted-key `{ "key": constant }` is the JSON-literal form.

**Copy with changes:** `Class { field ← value, … } from source` (la `ex`) builds a new value: the braced fields
override, every other field comes from `source` by value (`from` takes values: an omitted list or object field is
duplicated, so the new value shares nothing with `source`). Both `Class { … }` and `Class { … } from source` require every instance field of `Class` to be visible at the site (`E1648` / `E1644` when any field is hidden). `from` must open on the closing `}`'s line — a line-leading `from` is
instead the extraction statement (`from p let x, y`). Exactly one source per literal. Construction literals take no `spread` (la `sparge`; it stays for lists and calls).

**Field modifiers and privacy:** every field declares exactly one of `let`
(la `sit`: per instance, set once in the construction literal), `mut` (la `varia`: per instance, reassignable), or `const T X = e` (la `fixum`: the type-level compile-time constant, one per type, read through the type name `Person.ORIGIN`; a store is `E1498`, a missing `=` is `E0292`); an unmarked field is `E0295`, `static` is `E0320`, and `ref` (la `de`) on a field is `E0305`. An associated `const size N = ...` (la `fixum magnitudo`) supplies a contract size with a natural literal or the class’s own size parameter; other initializers report `E1839`. Missing contract rows report `E0894`, including for imported contracts with known requirements; unavailable imported requirement metadata is refused. Members are public
by default; `@ private` is module-scoped (accessible to the class's own methods, same-file functions, and co-located `+++ faber test` sections; hidden outside the defining file), and `@ internal` is package-scoped (accessible anywhere in the defining package; hidden outside it). A construction literal `Class { … }` and update `Class { … } from p` are legal only where every instance field of `Class` is visible. Reading/writing/calling/constructing an inaccessible member from outside its scope reports `E1643`–`E1651`.
`@ public` on a member is a redundant-annotation warning (`W0047`). `class` types compose through `implements` contracts only.

Imports:

```fab
import from "norma:console" let { print }

main {
    print("hello")
    print("another line")
}
```

Other import shapes (they need their packages, or a sibling module, to exist):

```text
import from "norma:console" let console
import from "norma:text"                       # binds `text`; no marker means no re-export
import { from = "norma:json/solve", as = solve_mod }
import from "./types" public User              # `public` re-exports a sibling module
import from "norma:console" let { write_partial as output }
import from "norma:fs" let { write_file as out_file, write_bytes as out_bytes }
```

External packages and sibling modules must resolve. `import from "faber:*"` is script-only and not a package import, and the kernel namespace supplies no host-library modules: use the matching `norma:*` library.

The record form's five field names are reader-pack words like every other keyword: en `from`, `visibility`
(value `public`), `name`, `as`, `all` (la `ex`, `visibilitas`, `nomen`, `ut`, `omnia`; the other packs follow their
own keyword rows). A field word from another locale is `E0450`, so the Latin `ex = …`
in an en file fails and names `from`; an English word in a la record is `E0449`.

An import without a marker
does not re-export; `public` is the only marker. Norma module names are the English source names
(`norma:console`, `norma:text`, `norma:fs`, `norma:json`, `norma:process`, `norma:time`, …; the module list
is `native/norma/src/*.fab`); a Latin name such as `norma:consolum` or `norma:chorda` is `E1739`. The `la` pack only projects member names (for example `dic`, `scribe`, `funde` for the en
`write_partial`, `write_file`, `write_bytes`);
`native/norma/locale/la/pack.toml` lists them.

Selective imports (`let { … }` member list after the import path) bind exported
members as ordinary immutable locals: the imported file interface supplies the
complete type, and the bindings are never re-exports. The bare `const` member
list is the retired migration-window tail: it still binds, warns
`W0059`, and `faber format` rewrites it.

## Types

The formatter always pads both `‥` and `…` with spaces in type positions, just as it does in expressions. Tight type-range input remains valid and is normalized on output.

Primitives:

- `string`, `ascii`, `signed`, `float`, `bool`
- `trapping<W>` (la `exactus<W>`) — the trapping policy spelled out: the same type as the bare marker `W`, and a store traps when the value does not fit (integer widths and `d64`; float widths too: a trapping float cell rejects non-finite values at stores and conversions)
- `wrapping<W>` (la `modulus<W>`) — modular word, signed or unsigned; the value reduces mod 2^W at the store, and `↦` into it reduces and cannot fail
- `saturating<W>` (la `saturatus<W>`) — saturating integer or binary float width; arithmetic is exact and the value clamps to `W` **once, at the store** (never per operation); for integers `↦` into it clamps and cannot fail, while a float `saturating<F>` clamps overflow and `±∞` into `[F.MIN, F.MAX]` (the finite endpoints) and traps on NaN
- **Ranged store policy** — `saturating|trapping|wrapping<W, lo ‥ hi>` (la `saturatus|exactus|modulus<W, lo ‥ hi>`), for integer widths (`saturating`, `trapping`, `wrapping`) and binary float widths (`f16`, `bf16`, `f32`, `f64`, and parameterized `float[E, M]` / `float[S, E, M]`) (`saturating`, `trapping`; `wrapping` over any float width is refused with `E0666`; standalone `tf32` is refused with `E0729`) (teaching exempla `corpus/reference/operator-group/saturating-w-lo-dot-dot-hi/ranged-saturating.fab`, `ranged-float-saturating.fab`, `ranged-trapping.fab`, `ranged-float-trapping.fab`, `ranged-wrapping.fab`, `ranged-sugar.fab`). A range is the second argument of the policy word; the width stays explicit and the range refines it. `‥` is half open (`0 ‥ 8` holds 0 to 7; for floats `0.0 ‥ 1.0` excludes `1.0` and `0.0 ‥ ∞` excludes `+∞`) and `…` is inclusive (`1 … 5` holds 1 to 5; for floats `0.0 … ∞` includes `+∞`); both ends are always written, and `∞` / `-∞` write "no bound on this side" (`-∞ ‥ 8`, `4 ‥ ∞`; IEEE infinities for floats). The store applies the range once and arithmetic stays exact: for integers, saturating clamps into it, trapping traps (message names ``trapping<i32, -2 ‥ 3>``), wrapping reduces modulo `hi - lo` offset by `lo` (12 in `wrapping<u8, 3 ‥ 9>` is 6). For binary floats, integer and float literal bounds are accepted and rounded to width; `trapping<W, lo … hi>` traps outside the range and on NaN, while `saturating<W, lo … hi>` clamps into the range (for `‥ hi`, to the next representable float below `hi` at the cell width; preserving `-0.0` when in range) and **traps on NaN** (NaN never clamps to a number). The whole-width integer range is the existing spelling (`saturating<u8, 0 … 255>` is `saturating<u8>`, `trapping<u8, 0 … 255>` is `u8`, `trapping<inf, -∞ … ∞>` is `inf`: one type); no ranged float canonicalizes to an unranged float cell. Narrowing an integer range of the same policy is a store, and so is an integer store across policy families: ruling 51 is built — a value of any integer policy stores into a cell and the destination's policy applies to the exact value, so `↦` is not needed there (it stays legal, and crossing number families still requires it). Refused by name: `u8<0 ‥ 8>` (`E0730`), `0 …` (`E0433`), `5 ‥ 5` / `1.0 ‥ 1.0` (`E0726`), `0 ‥ 300` on `u8` (`E0727`), `-1 ‥ 5` on `u8` (`E0728`), a float bound on an integer width (`E0725`), `tf32`/`d64` or `inf` with a finite range (`E0729`), a value name as an end (`E0724`), a name that is not a declared size in scope (`E0723`; a module-scope `const size N = 8`, or an affine term such as `1 ‥ N - 1`, resolves to that static snapshot), and a ranged tensor index not contained in `0 ‥ E` (`E1168`; witness ends compare by identity). Integer ranges run in the MIR interpreter, on `clif-jit` and in Rust; float ranges run on `clif-jit` and in Rust (the interpreter refuses them); other host targets decline (`E0986`). Kernels admit ranged integer cells and enforce the policy in device lowering; ranged *float* cells are refused in kernels (`E0684`).
- **Size-ended range** — an end may name a size witness instead of a static snapshot: a `size` parameter (la `magnitudo`), as in `fn keep<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table)`, or the write-once run-time binding `let size N ← n`. A call argument into a witness-ended parameter is checked at the call by the MIR/Cranelift path and by Rust, which stages the check after its shape checks so the callee parameter's witness is read in the call's scope. The end stays an index term, so `1 ‥ A - 1` writes an interior and the range is known only at run time. The type checks and an index proves against it (the form is described in `corpus/reference/operator-group/range/ranged-static-size.fab`, with the witness stores in `ranged-witness-trapping.fab`, `ranged-witness-wrapping.fab`, `ranged-witness-saturating.fab`, `ranged-witness-mixed.fab` and the empty-witness cases), and a store applies the policy against the run-time ends: trapping checks, wrapping reduces modulo the witnessed span (`hi - lo` for `‥`, `hi - lo + 1` for `…`) offset by `lo`, and saturating clamps after intersecting both ends with the integer width (so an end above the width does not enlarge the cell); an empty intersection traps at every store under every policy, including saturating and wrapping. The interpreter, Cranelift JIT, Rust and Faber re-emission carry the store check (`Target::lowers_witness_ranged_int`); other emitters refuse the type by name (`E0731`)
- **Float policy cells** are distinct types: `saturating<f32>` is `saturating<f32, f32.MIN … f32.MAX>` — overflow and infinity clamp to the finite endpoints and NaN traps at the store or conversion, never inside an operation; `trapping<f32>` checks for non-finite values when stored or converted into the cell, not after each operation. The float math methods (`.sqrt()`, `.abs()`, …) and the extremum twins (`.maximum`, `.minimum`, `⊔`, `⊓`) compute as on the bare width: a `trapping` operand's result is the bare float, a `saturating` operand's keeps the cell, and the destination decides at the store (`corpus/behavior/policy-float/`). Every `=` initializer must lie in the declared domain (`E1069` on any out-of-domain constant, including saturating overflow/infinities); on runtime `←` stores, trapping checks fail at check time for constants (`E1069`) and trap dynamically, while saturating overflow and infinities clamp (and NaN traps / fails with `E1069`). Both are host-only (`corpus/reference/type/trapping/policy-float.fab`).
- **List length range** — `list<T, [lo ‥ hi]>` / `list<T, [lo … hi]>` (la `lista<T, [lo ‥ hi]>`; teaching exempla `corpus/reference/operator-group/list-t-size-lo-dot-dot-hi/ranged-length.fab`, `ranged-length-conversio.fab`, `ranged-length-sink-trap.fab`). The bracketed range is the second argument of `list`, with the same glyphs as integer ranges (`‥` half open, `…` inclusive, `∞` no upper end, both ends written; a kernel or AIR lane needs a finite upper size, `[lo … ∞]` is `E0694` / `E1582`); it is trapping only, and `list<T>` is `[0 … ∞]` while `list<T, [N]>` is `[0 … N]` (one type). `append` past the maximum and `remove_first` / `remove_last` below the minimum report on `⇥` (`⇇` past the maximum dies); `list ↦ list<T, [lo ‥ hi]>` checks the length and takes `⊥`; a range with a minimum of one or more is never empty, so `first()` / `last()` return `T`, not `T ∪ none`. Refused by name: a literal or `empty` outside the range (`E1238`), `4 ‥ 4` (`E0721`), a negative end (`E0718`), a name as an end (`E0719`), and a policy word around a list (`E0720`). Built in the MIR interpreter, on `clif-jit` and in Rust; other targets decline (`E0985`)
- `none`, `void`, `never`, `unknown`, `instant`
- `string[1]` / `ascii[1]` — exact-length one-scalar text values; elements of `string`/`ascii` iteration and `string[i]`/`ascii[i]` indexing (they widen losslessly to `string` / `ascii`)
- There is no `bytes` or `byte` type. A byte string is `list<b8>` (la `lista<b8>`, bounded `list<b8, [N]>`); a raw byte is `b8`; a numeric byte is `u8`. `list<b8>` is not a list of numbers: it converts to `list<u8>` only with an explicit `↦`

`signed` and `unsigned` are the two integer sign domains: `signed` may be negative, while `unsigned` is nonnegative and covers counts, sizes, indices, and extents; the pair replaces the retired `int`/`numerus` spelling (`E1980`) so the domain is visible without encoding a target width. Sized integers use `signed[W]` / `unsigned[W]` (la `signatus[W]` / `insignatus[W]`), with bare byte/word shorthands `i8`/`i16`/`i32`/`i64`/`i128`/`i256`/`i512` and `u8`/`u16`/`u32`/`u64`/`u128`/`u256`/`u512`. Non-byte widths use the parameterized form, e.g. `signed[7]` or `unsigned[4]`, not `i7` or `u4`. Count names such as `w4` and `p2` are not built-in types; use `words[4]` and `pages[2]`. Parameterized binary floats use `float[E, M]` / `float[S, E, M]` (la `fractus[E, M]` / `fractus[S, E, M]`): the two-parameter form is signed shorthand for `float[1, E, M]`. `S ∈ {0, 1}`, `E ∈ 1..=11` (`E ≥ 2` when `M ≥ 1`), `M ∈ 0..=52`, and `S + E + M ≤ 64`. `M = 0` uses OCP exponent-only encoding; unsigned `float[0, 8, 0]` is 8-bit UE8M0. Other numeric markers are `f16`, `bf16`, `f32`, `f64`, `d64`, and `inf`. Bare `signed` / `float` are `i64` / `f64`. Policy words keep their argument: `trapping<W>` / `wrapping<W>` / `saturating<W>`.

Width constants use `Type.MEMBER`: signed widths `i2`…`i64` and `signed` have `MIN`/`MAX`; unsigned widths `u1`…`u64` have `MIN`/`MAX`; `f16`, `bf16`, `f32`, `f64`, and `float` have `MIN`/`MAX` (finite endpoints), `INFINITY`/`NEG_INFINITY`, and `NAN` (canonical quiet NaN). `signed I`, `unsigned U`, and `float F` parameters expose the corresponding members, resolved at monomorphization. These are legal in constant expressions, host code, and kernel bodies, subject to target support.


Collections and buffers:

- `list<T>`, `map<K,V>`, `set<T>`, `queue<T>`, `stack<T>`, `heap<T>` (la `lista`, `tabula`, `copia`)
- bounded capacity forms use `[...]` (widths, capacities, and shapes use `[...]`; types and `via` policies use `<...>`): `string[N]` / `string[_]` (la `textus[N]`), `ascii[N]` / `ascii[_]`, `list<T, [N]>` / `list<T, [_]>`, `queue<T, [N]>` / `queue<T, [_]>`, `stack<T, [N]>` / `stack<T, [_]>`, and `vector<T, [N]>` / `vector<T, [_]>`; container capacities are compile-time values (literals, `size` parameters, static `const size`, or affine/division terms; supported run-time tensor extents are a separate case)
- **Short literals:** a fresh list literal takes the destination's capacity or length range, so `let list<signed, [0 … 3]> pair ← [1, 2]` is legal and prints `[1, 2]`; an overlong literal is still refused, and the rule covers list-valued fields. Sized and length-ranged list types keep their constraints across export and import (`corpus/reference/operator-group/list-t-size-lo-dot-dot-hi/ranged-short-literal.fab`, `corpus/reference/keyword/genus/sized-list-field-literal.fab`).
- **List search and join:** `xs.find(pred)` walks left to right, stops at the first match and returns the element or `none` (one optional, never nested; tensor `reduce via first` instead evaluates every predicate). `xs.extend(ys)` appends all of `ys` in order, in place; the receiver must be an unbounded `mut list<T>` (a bounded or length-ranged receiver is `E1135`), the source may be bounded, and `xs.extend(xs)` appends the original elements once (`corpus/reference/concept/reperta-over-optional-elements/find-optional-element.fab`, `methodi-extende.fab`).
- **Invariant type arguments:** a named `list<u8>` does not become `list<signed>`; container, tuple, reference and function type arguments are invariant. Write `↦ list<signed>` or build a fresh destination (fresh literals, spreads and lifted results are built by element stores). A generic class method keeps its type parameters rigid, so `T ∪ none` cannot be stored into `T` unhandled. A function or module value may share a pack type word such as `list` or `tensor`; type lookup still finds the builtin.
- `async<T>`, `generator<T>`, `stream<T>` (la `fiet`, `fiunt`, `flumen`); async and stream also accept `<T ⇥ E>`. Nested carriers remain distinct.
- `tensor<T, Figura>`, `sparse<T, Figura>` (la `sparsa`) — shaped buffers
- **Size lift and force:** `size` is the exact naturals (including zero), unlike possibly-negative `signed`. A type-usable run-time lift is the initialized, write-once witness `let size N ← n` (la `sit magnitudo N ← n`); it may appear in tensor dimensions, including tensor literals. A deferred `let size`, `mut size` and `ref size` are not witnesses. A static size uses `const size N = 2` (la `fixum magnitudo N = 2`), with a natural literal. A negative value reports a recoverable error. A bare value name is never an implicit lift: an `signed` parameter does not become a size by inference, so write the explicit `size` marker where the run-time value is supplied. Reading a size as an ordinary value safely widens to read-only `signed` (`N + 1`, `print N`). See `corpus/reference/concept/size-law/size-law.fab` and the size paragraph in `grammar/sources/source.fg`.
- `vector<T, [N]>`, `matrix<T, [R, C]>` — register-class values, not buffer aliases: every bind and store copies the whole value (`b ← a` copies, like a scalar), and `ref`/`copy`/`own` (including `ref T ∪ none`) are refused with `E0739`. The `vf32[4]` shorthand is identical to `vector<f32, [4]>`, and `vector<T, [_]>` is the width inference hole.
- `atomic<T>` — storage-sensitive atomic cell; `T` is `i32` or `u32` only (`E0589`), access through `load`/`store`/`exchange`/`compare_exchange`
- `record<Label: T, …>` (la `ratio`) — labeled record type; every element needs a unique label, fields are accessed by label only (no positional or bracket access). Record identity ignores field order and compares field types exactly (no width subtyping); a record is not a class. `record<*>` (la `ratio<*>`) is the whole-field-list hole, legal only as the sole `record` argument: `record<g: f32, *>` is `E0212` and `record<_>` is `E0215`. A bare `{ field ← value }` with no typed cell is `record<*>`, each field taking its default type, while `_ { … }` still needs a cell. A record is immutable (no field assignment), prints like a genus value without the name (`{ g = 1.0, w = 2 }`, written order), and `↦` converts a record to and from a genus with the same fields. `faber explain record` for construction forms; see `corpus/reference/keyword/ratio/ratio.fab`.

`at [i, j]` coordinate binding, the sort expression `sort via asc|desc from xs` (la `ordinata via ascendens|descendens ex xs`; grammar `sort_expr`; a body `let r { return r.k }` (la `sit r`) gives the key, ties keep source order; a map sorts values with `from`, keys with `ref`; no body sorts by natural order via `Orderable`; a bare sort or reduce as a `for` source is `E0403`, bind it first), the in-place method `xs.sort<via asc|desc>(key)` (la `ordina<via ascendens|descendens>`, default ascending), `norma:sorted_map`'s `SortedMap<K, V, via asc|desc>` / `empty` / `from_map` (default `asc`; la `via ascendens|descendens`), and hashable keys (tuples,
`class`/`union` values when every part is hashable) are live on `list`/`map`/`set`; a
non-hashable map key or set element is a named diagnostic (`E1072`,
`E0862`).

A sort-expression selector may return a nonempty bracket tuple key, including nested tuples, e.g. `sort via asc from ps let p { return [p.age, [p.rank]] }`. Components must be recursively orderable; comparisons are lexicographic and ties remain stable. Parenthesized comma keys are not admitted. Selector returns must cover all paths.

Type forms:

- nullable values: `T ∪ none` (la `T ∪ nihil`; not `T?`). The null *type* and null *value* are different words: type `none` (la `nihil`), value `null` (la `nulla`); `T ∪ null` is `E0427`, and `⊨`/`⊭` test a type (`x ⊨ none`); float classification uses `.finite()`, `.infinite()`, or `.nan()`; `x ⊨ true` is `E1133` (use `≡`)
- inline unions: `T ∪ U`
- tagged unions: `union`
- function types: `(A) → B`, optionally `(A) readonly capture pure static → B ⇥ E` (la `immutata`, `captura`, `purus`, `generis`)
- `readonly` (la `immutata`) after a function or method parameter list declares a non-mutation constraint on its receiver and parameters; it forbids `mut` parameters but permits local `mut` bindings and I/O
- closures and function types are capture-free by default (`(A) → B <: (A) capture → B`); `capture` (la `captura`) after `(...)` and before `→` opts a closure or function type into capturing outer bindings (not valid on `fn` or method declarations). `pure` (la `purus`) on `fn`, closure literals, and function types (`pure <: impure`) forbids `async`/`generator`, host I/O/ambient effects, mutating captured outer bindings, and calling callables not proven `pure`, while permitting local `mut`, explicit `mut` params, `⇥ E`, and runtime-checked traps. `static` (la `generis`) occupies the same postfix callable-modifier slot on `fn`, methods, closures, and function types (`static <: allocating`; prefix declaration and class-member `static` remain refused with `E0319` / `E0320`)
- Authored `static` bodies reject heap/unbounded allocation or growth (`E1809`) and calls without a static contract (`E1810`); they also reject capturing closures or `capture static` (`E1811`) and `static async` (`E1812`). Same-module unlabeled call chains can be inferred `static` or `pure` when their bodies and calls satisfy the respective discipline; imported calls rely on their declared contracts.
- `readonly` (la `immutata`) is the same postfix modifier position on `fn`, methods, closures, and function types, and is explicit-only (never inferred): inside a readonly callable, `mut` parameters are refused and the receiver, parameters, and outer captures of a readonly closure are deep read-only (no `←`/`↤`/`⇇`, postfix `↑`/`↓`, mutating method calls, or `mut`/`own` forwarding); local `mut`, host I/O, and `async` remain allowed (`readonly <: mutable-capable`)
- ownership prefixes on types: `ref T`, `mut T`
- inferred binding type: `let _ name ← value`, `mut _ name ← value`, `ref _ name ← place`, `const _ NAME = value`; there is no type-omitted declaration (`let name ← value`, `mut name`, `ref name`, `const name` are `E0288`); binders take no type slot
- `heap<T[, size N][, via asc | desc]>` is a host priority queue. Give the element type first; the optional compile-time natural `size N` precedes the optional direction word (Latin `magnitudo`, `ascendens` / `descendens`). Ascending is the default and explicit `via asc` gives the same type. Descending is distinct. Heaps do not infer direction.
- Use `heap<signed> {}` or `mut heap<signed> h ← empty` to construct an empty heap. Insert with `h.push(v)` or `h ⇇ v`. `h.pop()` removes and `h.peek()` reads the smallest live element (largest with `via desc`); both return `T ∪ none`. `h.length()` counts live elements and `h.isempty()` tests for zero. A full bounded heap takes the alternate exit before mutation; capacity zero always overflows.
- type holes: `_` fills a type or shape slot (`let _ name`, `_ { … }`, `tf32[_]`, `_ /pattern/`); `∪` is a standalone finite-union hole. Bounded capacity slots use `[_]` (`string[_]`, `ascii[_]`, `list<T, [_]>`, `queue<T, [_]>`, `stack<T, [_]>`, `vector<T, [_]>`). A policy generic slot uses `via _` as its inference hole (`f<via _>(x)`): solved from initializer/expected or call-argument witnesses, unsolved it is `E0706`, conflicting witnesses are `E1719`, in a parameter/return signature `E0704`, and bare `_` there is `E0705`. `_` also remains the catch-all match pattern (`case _`).
- name hole: `?` fills a positional name slot and binds nothing: `let signed ? ← value`, `fn f(signed ?) { … }`, array destructuring `[first, ?]`, a variant payload binder `case V let a, ?`, and a loop name `for from xs let ?`. It cannot be read, may repeat in one scope, and does not raise an unused warning. `_` is refused as a loop binder, as a lone typed binding (`let signed _ ← e`) and as an array-pattern element; `?` fills those name slots. `mut ?`, `const ?` and `ref ?` are refused by name (`E0302`). `T?` as a type suffix is refused (write `T ∪ none`); `signed ?` in a name slot is the hole. These holes are not interchangeable.
- loop binders: every written `for` or carried-`reduce` binder series opens with `let` or `mut` (`let mut` makes every head binder mutable); the entire binder series may be omitted (`for from xs { … }`) to discard values, while a written series covers the complete head. A `for` name may carry an ordinary `↦` conversion tail, including `via` and `⊥`, applied to each value before the body; each lockstep name has its own tail. Array and object patterns take none; carried reductions currently refuse binder tails (`E0220`).
- inferred constructor: `_ { x ← 1 }` builds the cell's class, `_ [1, "a"]` its tuple or list; a bare `{ x ← 1 }` or `[1, "a"]` takes the cell's type (sugar for `_ shape`); with no typed cell a bare `{ x ← 1 }` defaults to `record<*>`, while `_ { … }` is `E1371` (`corpus/reference/keyword/genus/inferred-constructor*.fab`, `inferred-literals.fab`)
- labeled tuple forms: `tuple` (la `iuncta`) type arguments, construction, and member access
- width / shape sugar (type position only, identical to the long form): `lu32` = `list<u32>`;
  `lb8`, `lb16`, `lb32`, `lb64` = `list<b8>`, `list<b16>`, `list<b32>`, `list<b64>`;
  `tf32[2, 3]` =
  `tensor<f32, [2, 3]>`, `sf32` = `sparsa<f32, _>`, `vf32[4]` = `vector<f32, [4]>`, `mf32[4, 4]` =
  `matrix<f32, [4, 4]>` (matrix needs both extents); bits widths take only the list prefix
  (`tb8`, `sb8`, `vb8`, `mb8` stay unknown); value identifiers named `lb8` etc. are unchanged;
  `inf` takes no prefix (`linf` is an identifier)
- `list<∪>` / `map<K, ∪>` infer a heterogeneous union element; `list<_>` the single inhabitant
- inline intersection `A ∩ B` (nominal; binds tighter than `∪`); `class G implements A ∩ B` is the same as `implements A, B`
- contract bounds: `fn larger<T implements C<T>>(T a, T b) → T` — one keyword, `implements` (la `implet`), on a `class`
  declaration and on a type parameter; bounds are written in full (`T implements Orderable<T>`, no bare-name
  shorthand). `Orderable<T>` (`norma:order`) is the one ordering contract — its `compare` drives every
  comparison glyph so they cannot disagree; built-ins conform automatically, user types opt in.

Banned:

- postfix `T[]` array syntax
- `Type(...)` construction for tensors, vectors, matrices, or scalars — use `↦`, named constructors, or `Class { field ← value }`

`empty` (la `vacua`) needs an explicit collection type. `empty` is the DEFAULT EMPTY INSTANCE of the declared type on the left: an empty collection for lists, maps and sets, one default slot for a rank-0 tensor, an all-zero sparse tensor, and for a tensor, vector or matrix the ZERO, so `mut tf32[2, 3] blank ← empty` means exactly `mut tf32[2, 3] blank ← tf32[2, 3] {}`. A tensor with an unresolved `_` extent is refused by name (`E1302`). `faber format` keeps writing `empty` as authored. The typed zero `Type {}` stays the explicit spelling.

## Control Flow

- `if` / `elif` / `else` (la `si` / `sin` / `secus`) — conditionals; `elif` takes its condition directly (`elif if b` and `else if b` are parse errors)
- `then` (la `ergo`) introduces one statement; `∴ expr` means `then return expr` on control-flow arms, named callables and anonymous functions. Reduce, sort and scan accept a block or `∴ expr`; a void return uses `then return`.
- `for` — loops, including `for ∞ while <cond>`
- `for from` / `for ref` / `for range` — iteration (values / keys / range, `exclusive 10 step 2`); commas open nested loop clauses from outer to inner, with one comma-separated binder group per clause. Within a `from` clause, `with` (`cum`) joins lockstep sources and matching name binders; a `range` clause has one range, and `ref` stays unary. Every written binder opens with `let`/`mut` (`ref` is refused, `E0304`). The whole binder series may be omitted to discard values; if present, it covers the complete head. A single-source clause may use a name or an array/object pattern; lockstep binders are names only. `?` is the non-binding name hole; `_` is refused as a loop binder. `at [..]` on `from` clauses binds coordinates clause-by-clause outer-first and shares one coordinate set across a lockstep clause; `let mut` applies mutability to every binder in the head.
- `switch` / `case` / `default` — switch-like dispatch; alternatives use commas: `case a, b { ... }` (la `casu a, b { ... }`)
- `match` / `case` — pattern-match dispatch, a statement not an expression; `match all` (la `discerne omnia`) is the exhaustive form and forbids `default` (`E1524`, `E1517`); patterns are flat (no nesting, no guards, no range patterns)
  - Multi-subject form: `match a with b { case Circle let r with Square let s { … } case _ with _ { … } }`; subjects are paths into a closed set, as for one subject, and arms are tried in order—the first whose patterns all match runs. `_` matches anything for its subject; `default` is the catch-all. Text subjects are refused by name (`E0871`).
  - Closed set only: a union's members or an enum/`union`'s variants. A type pattern outside the scrutinee's closed set is `E0870`; width (`case u32`) and length-shape (`case list<signed, [4]>`) patterns are refused — ask width with `⊨`, length with `if x.length() …`; open scrutinees use `switch`

  ```fab fragment
  match a with b {
      case Circle let r with Square let s { … }
      case _ with _ { … }
  }
  ```

- concrete patterns bind in `match`/`case` clauses, `for` binders, and `←` destructuring: `_` remains the catch-all in `case _`; literals, `ID as alias`, multi-bind `(let|mut) a as b, c as d`, arrays `[a, ?, rest tail]`, objects `{ f, f as alias, rest … }` (`pattern`, `array_pattern`, `object_pattern`). `?` is the name hole in positional name slots (including each slot of a variant payload binder list) and binds nothing; `_` array-pattern elements and `_` payload binders are refused by name. Array `rest` binds the tail and labeled-tuple `rest` the labeled elements not bound by name; on a genus or record subject `rest` binds the fields not bound by name as an anonymous record, printed in record form without a genus name (`{ name = value, … }`), which needs the subject's type known from an explicit annotation or a declared callable return (an unknown type binds the whole value).
- `reduce via op from operand at? per? (thread? (let | mut) binder { … })?` (la `reducta via op ex …`) — shaped-source reduction expression (`reducta_expr`; the source is tight (ruling 2026-11-16): one operand, a parenthesized expression or a written range, and a following operator applies to the result, so `reduce via sum from xs + 1` is `(reduce via sum from xs) + 1` and boolean `and` on a result needs parentheses: `(reduce via all from flags) and ready`; sources may join in lockstep with `with` (la `cum`), the same joining rule as a `for` head — `reduce via sum from a with b let x with y { return x * y }` walks all sources together and binds one name per source; a lockstep head requires a body (`E0231`) with exactly one binder per source (`E0227`), provably equal extents (a known mismatch is refused at check, an unproven one too — never truncated) and one shared `at [i]` coordinate; a comma clause in a reduce head is refused (`E0226`), written ranges parse in a lockstep reduction head, and lockstep with `per` or `thread` is refused (`E0229`, `E0228`); a zero-start range also sugars behind the head words `inclusive N` / `exclusive N` (la `usque` / `ante`), and descending intervals use `reverse a ‥ b` / `reverse a … b` (la `retro`); all two-bound ranges are strictly ascending and empty when inverted; `via` selects one of ten locale-pack operator words; `first` (la `prima`) is the first-match selection: its body is a boolean predicate written with `return`, the result is always `T ∪ none` (none for no match or an empty source), the predicate runs for every element, and it takes no `per` group and no `coalesce` identity; the source is a tensor or matrix)
  Tensor/matrix lockstep heads desugar on compiling routes; remaining heads are refused with
  `E0734`, except Haskell all-range heads with a binding and
  body and no coordinates, grouping or `thread`; clif heads with a written-range primary and
  written-range or rank-one non-optional-element tensor extras, with no coordinates, grouping or `thread`; C heads with a written range in
  any source position, at most one shared walk coordinate, no grouping, `thread` or custom identity,
  and `sum`, `product`, `count`, `all`, `any`, `max`, `min` or `first`; and COBOL plain
  integer-range heads with one immutable binder per source, a single-term body, no coordinates,
  grouping, `thread` or filter. C emission further rejects Magnus (`inf`) range carriers and
  requires integer elements for list or tensor companions; qualification alone does not guarantee
  emission. COBOL supports `sum`, `product`, `count`, `all`, `any`, `max`, `min` and
  `first` with supported result cells; optional trapping integer `max`/`min`/`first`
  results take no `coalesce` identity. Check-only exemplar:
  `corpus/reference/concept/reducta-range-en/reducta-lockstep-check.fab`; CLIF tensor-primary/range refusal:
  `corpus/reference/reject/reducta/reducta-lockstep-unsupported.fab`.

  ```fab
  fn total(tensor<signed, [4]> a, tensor<signed, [4]> b) → signed {
      return reduce via sum from a with b let x with y { return x * y }
  }
  ```
- `reduce <sources> [at [coords]] carry <init> as <carry> [let <bindings>] { … }` (la `reducta <sources> [apud [coords]] fer <init> ut <carry> [sit <bindings>] { … }`) — carried-state reduction (`carried_reducta_expr`, separate from `reduce via`: `via` and `carry` are mutually exclusive; `per`, `thread`, and an unparenthesized trailing `coalesce` are refused). Sources, lockstep `with` (`cum`), nested comma clauses, ranges, `at [coords]`, explicit `let`/`mut` or omitted binder series, `?` holes, and repeatable `if` filters follow `for` heads; the carry name is mandatory and read-only, never in the binder list. Source and initializer are evaluated once; an empty source yields the initializer; state type comes from the destination if present, else the initializer. Every path through the body must end in a valued `return <next>` (advances the state, including `return carry` to keep it or `return null` for a nullable state) or bare `stop` (la `siste`, ends the reduction immediately and yields the last accepted state, discarding any computed unreturned value; bare `return`, fallthrough, and `break`/`continue` targeting the reduction are refused). Inside an inner ordinary `for`, `stop` ends the reduction; inside a nested carried reduction it ends only the inner one; inside a nested closure or `thread` loop it is refused, while a nested closure owns its own `return`. Faults (`throw` and failable calls) propagate to the enclosing error channel with no final state; direct and transitive host effects, unproved or foreign calls, and writes outside the body's own locals are refused (`E0992`), while a pure static host-function or host-method call is admitted. `carry`, `with`, `as`, and `stop` stay contextual (`server.stop()` stays legal). Lowers on MIR / Cranelift (`clif`); source emitters refuse by name (`E0019`). Exempla: `corpus/reference/concept/reducta-carry-*-{en,la}/`.
- `guard { if cond … }` — guard
- `ubi c ergo a secus b` (en `when c then a else b`) — the one value conditional ("`a` when `c` holds, else `b`"), one level. `when` is contextual (`when(x)` can be a call). Group a conditional used as a tighter operand: `ready and (when c then a else b)`. The formatter emits the prefix form; `c ✓ a ✗ b` is temporary input compatibility, not `?:`.
- `comptime { ... }` (la `praefixum`) — build-time-evaluated block; legal only as the direct initializer of an `=`
  binding (module/block constant, `class` field default), else `E1657`. Body stands
  alone: no enclosing params/locals/`self`, no type parameters (`E1652`,
  `E1660`); no `⇥` channel inside — failable calls must be handled within the block
- `do { ... }` — explicit breakable block
- `catch` — structured local handler on `do` and other named forms, not arbitrary bare blocks
- `pass` (la `tacet`) — no-op
- `main { ... }` (la `incipit`) — entry block
- `main args args { ... }` — CLI entry with bound args; `main async { ... }` (la `incipit fiet`) is the async entry, with the posture after `args` and before `exit`; `exit expr` (la `exitus`) supplies the exit code

Membership is the glyph pair `∈` (member) / `∉` (not member), in the comparison tier, with no ASCII spelling. One operator covers
collections (`x ∈ list`, `x ∈ set`, map keys) and ranges (`x ∈ 0 … 10`, `x ∈ a ‥ b`); `∉` is a first-class negation. There is no
membership over text (`E0964`): use `haystack.contains(needle)` (la `continet`).
Set and range inclusion uses the comparison-tier glyphs `⊂` (strict subset), `⊆` (subset or equal), `⊃` (strict superset), and `⊇` (superset or equal),
backed 1-to-1 by the `set<T>` and unit-step `range<T>` methods `subset`, `subseteq`, `supset`, and `supseteq` on matching element/bound pairs (no ASCII spelling).
`break`/`continue` take no label. Functions and type declarations are top-level only
(`E0294` inside a block).

## Error Handling

- `require` (la `requirit`) — recoverable condition plus typed thrown value; it requires a `⇥ E` channel and is distinct from fatal `assert` (la `adfirma`)
- `reject` (la `reice`) — the boolean opposite of `require`: it throws the typed value when the condition holds (`reject cond throw err` lowers to `if (cond) { throw err }`); same `⇥ E` requirement
- `throw` (la `iace`) — throw (recoverable)
- `panic` (la `mori`) — panic (fatal)
- `assert` — runtime invariant; failure is fatal and uncatchable by `catch`
- `catch name { ... }` — local handler on the structured forms that name `catchClause`
- same-line `throw val if cond` / `panic val if cond` is line-sensitive sugar for an `if` block

Current error handling is `do { } catch err { }`.

### Declared error-conversion functions

The live EBNF keeps unions pure (fields plus variants) and declares each
error conversion as a named standalone annotated function:

```ebnf
union_member ::= annotation* field_decl
```

```fab
union WireError {
    @ shared
    string message

    Invalid
}

union BoundaryError {
    @ shared
    string message

    WireFailure {
        WireError inner
    }
}

@ conversion
fn from_wire_error(WireError err) → BoundaryError {
    return variant WireFailure { message ← err.message, inner ← err }
}
```

The en surface is `@ conversion fn …` (la `@ conversio functio …`); the annotation identity remains
`conversio` and the active locale pack supplies the spelling. Annotation
stacking is legal.

The function's concrete source parameter and destination return type form one
ordered pair, enrolled exactly once in the shared conversion table alongside
the compiler-shipped builtin rows. The function stays callable by its declared
name.

A failable call may propagate through that pair, but a missing pair is a named
fail-closed `E1136` diagnostic; the compiler does not
compose A→B and B→C rows. The declaring module must own, define, or re-export
the source or destination type, and the body is a pure re-presentation. A local
handler sees the original source error, and non-call sinks such as `↤`, `throw`,
and `require` retain their ordinary type checks.

## Closures

Closures are capture-free by default; use the postfix `capture` (la `captura`) to capture outer bindings. They also accept callable modifiers such as `pure`, `readonly`, and `static`, but not `kernel`. Closures inside kernels are legal;
kernel-ness is owned by the `kernel` (la `nucleum`) declaration head (or its
accepted legacy annotation) plus the check-time kernel legality pass. Kernel
examples live in the kernel sections of `references/idioms.md`.

## Async and Streams

Prefer posture keywords over posture annotations:

- `async` (la `fiet`) — async finite
- `generator` (la `fiunt`) — sync stream; a call returns `generator<T>` (collect with `gen() ↦ list<T>`; `let list<T> xs ← gen()` is a type error)
- `stream` (la `flumen`) — async stream
- `let T x ↢ future` / `mut T x ↢ future`, or `let T x ← await future` / `mut T x ← await future` — await-bind
- `await` (la `exspecta`) awaits and discards; `return await fut` awaits and returns from an `async` function. Await is not a nested expression operator: bind or lift it instead of using it in arguments, conditions, operators, or literals (`E1850`).
- `yield` (la `cede`) — yield (`generator` / `stream` only)
- `main async { … }` — async entrypoint
- `async_setup` / `setup async`, `async_teardown` / `teardown async`, and `test "name" [modifiers...] async` permit `await` and `↢` in their bodies. Plain hooks and tests remain synchronous even when they inherit async hooks (la `praeparabit` / `praepara fiet`, `postparabit` / `postpara fiet`, `proba "name" [modifiers...] fiet`).

Posture words go after the parameters; a posture annotation above the declaration is an error (`E0297` / `E0293`).

## Literals and Construction

- `"..."` / `«...»` — `string`
- `'...'` — `ascii`
- `|de ad be ef|` — `list<b8>` (compile-time hex bytes)
- `` `...` `` — backtick `Forma` template literal (not a plain `string` literal)
- `[ ... ]` — list
- `{ "key": constant }` — JSON document (`json`); values are JSON constants only
- `Type { field ← expr }` / `Type { field ↤ expr [via ...] [⊥ ...] }` — class / record / variant construction
- `∞` — positive infinity; `NaN` — universal NaN literal (spelled `NaN` identically in every locale pack; former `nonnumerus` and lowercase `nan` in value position are retired with `E1819`). Both are contextual floating-point literals: a surrounding `f16`, `bf16`, `f32`, or `f64` supplies the width, bare `float` remains unsized, and neither form has a width suffix. `-∞` is unary negation of `∞`, not a separate literal. An `signed` context rejects either form (fail-closed); neither maps to an integer.
- `"pattern" ↦ regex` — compiled regex from dynamic text, failable at run time; `regex /pattern/` and `_ /pattern/` — inline regex literal (the locale regex type word or `_`, then a raw slash-delimited body; the lexer uses one-token lookbehind on the immediately preceding emitted token without skipping trivia and rejects `.regex`, so a newline or `#` comment between `regex`/`_` and `/` stops regex lexing and leaves `/` as division or a C-comment error; `\/` is the only escape and a slash inside a character class needs it too, so write `[\/]`; no suffix flags, use the inline `(?i)` form)

Bare `{ key ← expr }` / `{ key ↤ expr [via ...] [⊥ ...] }` field literals are legal: they use the expected type or default to an inferred record. They are not the colon-keyed JSON-literal form.

**Format (`¶`) and default (`⊥`):** `value ¶ "spec"` renders a value to `string` — the value is the
value, `¶` says how it is shown (`"§"(price ¶ ".2")`). Same glyph in every locale (no word twin);
`¶` binds looser than arithmetic, tighter than comparison; it does not chain. Integer specs support
`d`, `x`, `X`, `b`, `o`, width, alignment and zero-padding (e.g. `n ¶ "07d"`, `n ¶ "08X"`).
Radix kinds reject precision; negative values use a sign followed by the magnitude. `⊥` supplies a value when a
conversion or a failable call fails: `let signed n ↤ "abc" ⊥ 0` (or `let _ n ← "abc" ↦ signed ⊥ 0`), or `let signed n ←
read_count() ⊥ 0` when `read_count` is failable. On a conversion it follows the target immediately (`↦ T ⊥
expr`, or the right side of `↤`); at a call site it follows the call. `⇥ E` names an error **type** only, never a fallback value.

## Operators and expression notes

Grounded in `grammar/sources/source.fg` and probes against the built binary.

- Ranges: `a ‥ b` (exclusive), `a … b` (inclusive), zero-ascending `exclusive n` / `inclusive n` head words, descending `reverse a ‥ b` / `reverse a … b` head word (la `ante` / `usque` / `retro` / `per`), optional `step k`. All ranges are strictly ascending intervals (empty when inverted): `exclusive n` is empty for n ≤ 0; `inclusive n` is empty for n < 0 and visits 0 once for n = 0; `reverse a ‥ b` / `reverse a … b` walks `[a, b)` / `[a, b]` from the high end (`b - 1` or `b`) downward by `k` while `≥ a`. Empty `reduce via` reductions yield the identity for `sum`/`product`/`count`/`all`/`any`, and `none` for `max`/`min`/`first`. An explicit step and the bounds are each evaluated once at entry; the step must be positive even for an empty range, otherwise it traps with `range step must be positive`. Examples: `corpus/behavior/implied-range/`, `corpus/behavior/range-countdown/`.
  `x ∈ list` is collection membership and `x ∈ lo … hi` is the inclusive bounds check (`lo`
  and `hi` both count); `‥` is half-open; `x ∉ …` negates either. Membership over a
  range checks, emits on Rust, Go, Swift, and TS, and runs on `clif-jit` and in kernels (see
  `corpus/behavior/membership/inclusive-literal-range-includes-both-ends/` and
  `corpus/behavior/membership/range-membership-runs-inside-a-lane-loop-kernel/`).
  A character-range form such as `x ∈ '0' … '9'` is not supported: the bounds must be `signed` or `instant` (`E1177`), and the text operand is refused too (`E1235`), so convert first (`c ↦ signed ∈ 48 … 57`).
- `a ⊔ b` / `a ⊓ b` — max / min (additive tier, left-associative; chain `x ⊔ lo ⊓ hi` for inline scalar/list/vector/matrix/tensor clamping, or use `range.clamp(x)` for stored ranges). `↑` / `↓` — postfix increment / decrement
  statements (checked store of the slot's policy).
- `x ∷ T` — static ascription (compile-time fact; a numeric narrowing through `∷` is `E1392`); `x ↦ T` is the checked runtime conversion to a target type.
- `?` `?[` `?(` — optional chaining; `!` `![` `!(` — non-null assertion (`p?n`, `p!n` on `P ∪ none`). An optional call on an absent receiver skips its argument evaluation; the receiver is captured before the arguments, `mut` arguments work, and an optional result is flattened.
- Tensor glyph products `⋅ × ⊗ ⊙ ⊘`, postfix `⊺` and `∇` are covered in `references/idioms.md`.
- `trap { … }` (la `capta`) — expression block that reifies the error channel: the trailing expression is the
  success value and the result type is the success type united with every escaping error type
  (`let _ r ← trap { f() }`); success and error types that coincide are rejected.
- `reduce via max from t at?` / `reduce via min from t …` (la `reducta via maxima ex t apud?` / `reducta via minima ex t …`) — extrema over a shaped tensor or matrix, not a `list`. Over a source not proven non-empty the result is `T ∪ none`; a following `coalesce v` (`vel v`) is the ordinary operator on that result and `v` is used only for an empty source (ruling 2026-11-12). The reduction owns no fallback slot: `reduce via max from xs coalesce v`. A grouped max/min (`per [k[i]]`, data or coordinate keys) has per-bucket optional cells, `tensor<T ∪ none, [B]>`; `coalesce each v` (la `vel singula v`) fills only the buckets no element reached, in the same pass (ruling 2026-11-16).
- `reduce via first from t at? let x { return pred }` (la `reducta via prima ex t apud? sit x { redde pred }`) — first element of a shaped tensor or matrix whose predicate holds, as `T ∪ none` (none for no match or an empty source; `corpus/reference/concept/reducta-first-en/reducta-first-en.fab`); a `list` is not a source.
- Reduction glyph heads and compact body: `∑` (`U+2211` = `reduce via sum` / `reducta via summa`), `∏` (`U+220F` = `reduce via product` / `reducta via factum`), `∀` (`U+2200` = `reduce via all` / `reducta via omnia`), and `∃` (`U+2203` = `reduce via any` / `reducta via quilibet`); `∴ expr` rewrites to `{ return expr }` (`∑ from xs let x ∴ 2 * x`). All reduction glyphs live in the Mathematical Operators block (`U+2200–U+22FF`); Greek `Σ` and `Π` remain ordinary identifiers. `faber format` keeps `.sum()`/`.all()`/`.any()` for bare single-source calls and prefers `∑`/`∏`/`∀`/`∃` + `∴` for reductions.
- Mixing plain (`§`, `§{name}`) and numbered (`§0`) holes is legal but warns `W0056`; plain holes count from 0 independently (`"§0 and §"("a")` renders `a and a`), so number every hole.
- `"§"(a)` renders a template; `format("§!", x)` (la `scriptum`) is its explicit desugaring. `read` / `read line` (la `lege` / `lege lineam`) are builtin read expressions (a user binding of the same spelling wins).
- `#` comments sit on their own line or after a complete statement or `{` (`E0085` inside an unfinished expression); `//` and `/* */` are not comments.
- Commas are required between items and forbidden after the last (`E0175`); declaration
  blocks (`class` members, `interface` methods, `union` payload fields, `column` rows) carry no commas.
- `print` of a `class` shows its construction literal (`P { x = 1, name = "hi" }`), a `union` variant
  prints qualified (`N.Sig { x = 2 }`), a `list` as `[1, 2]`. A statement-initial `print(x)` is a call
  of an identifier `print`, not output.
- `axis` is a marker word beside `mut`/`own`/`copy`: `t.sum(axis 1)` and `t.mean(axis 0)` reduce a rank-2 tensor over a literal axis; `t.mean()` is sum / count, so an empty source is NaN (`corpus/reference/method/tensor/axis-builtins.fab`, `corpus/reference/concept/mean-sugar/mean-sugar.fab`).
- `x.logsumexp(axis k)` (English and Latin) reduces a static-shape `f32` tensor over one compile-time integer axis in `0..rank`. The stable result keeps every other dimension in order; `tf32[2, 3, 4]` with `axis 1` yields `tf32[2, 4]`. Its backward rule weights the axis softmax by the reduced-shape upstream cotangent.
- Collection reads: `xs[i]` out of range dies, `xs.get(i)` gives `none`, `xs.at(i)` reports an unproven bounds failure on the error channel (a statically proven access needs no handler; `do { } catch err { }`, la `fac { } cape err { }`, or `⊥ default`); integer guards, loop bounds and lengths prove accesses, and a mutation invalidates the proof; a function declaring the built-in family (`⇥ IndexFault`, or `⇥ MapFault` for a keyed read) receives the exact payload-free variant instead of the text; text indexes by Unicode character; an out-of-range range index dies (`corpus/reference/existing-home/lista/reads-three-ways.fab`).
- Binding and value-side markers follow three type kinds: (1) scalars and register-class `vector`/`matrix` copy the whole value on every bind and store and refuse `ref`/`copy`/`own` (`E0739`); (2) bounded buffers (`list<T, [N]>`, upper-bounded `list<T, [lo … hi]>`, `list<b8, [N]>`, `string[N]`, `ascii[N]`, `queue<T, [N]>`, `stack<T, [N]>`) are explicit values whose unmarked bind from a named place is refused (`E1666`) — write `copy` (deep duplicate), `own` (move), or `ref` (borrowed freezing read-only view); (3) aliasing containers (unbounded `list`, `queue`, `stack`, `map`, `ledger`, `set`, `tensor`, `sparse`, unbounded-max `list<T, [lo … ∞]>`, plus `pages`/`pages[N]`) and `class`/`genus` instances share on an unmarked `b ← c`, duplicate deeply on `mut _ b ← copy a`, take over on `mut _ b ← own a`, and accept `ref` as a re-pointable read-only name. Read-only is deep, so a `let` (or `ref`, or unmarked-parameter) aliasing container or class into a `mut` cell is `E1662`; `ref`/`mut` may hold `T ∪ none` when the non-none member is not a scalar/`vector`/`matrix` (`corpus/reference/concept/ref-optional-cursor/ref-optional-cursor.fab`, `corpus/reference/concept/mutabilitas/{copy-bind-deep,alias-on-bind,genus-alias-on-bind}.fab`, `corpus/reference/reject/mutabilitas/{const-share-into-var-reject,ref-scalar-reject}.fab`, `corpus/reference/reject/bounded-value-named-place/named-place-en.fab`). A shape- or order-changing method (including `insert` and `swap`), a potentially growing map bracket store (`m[k] ← v`), or a mutation through a tracked direct local alias on the collection a loop walks is `E1192`; list element writes (`xs[i] ← v`) and proven existing-key map updates (`m[k] ← v` for the loop's own key binder) stay allowed, while indirect map growth in a guarded loop traps `map changed size during iteration`.
- An immutable inferred bind of a bounded `ref` view (`let _ c ← b`, la `sit _ c ← b`) inherits the view's roots and freezes them until `c`'s last use; it is not an unmarked buffer copy. Storing the view into a non-ref destination is refused with `E1832` (`ref_view_escape_store`).
- `do device { … } catch e { … }` (la `fac machina`) is a checked device region: kernel launches, entry-known loops and guards, and no host effect, host call, allocation (`E0688`), direct lane loop (`E0690`), nested region (`E0622`), host read of a device value (`E0689`), or crossing `return`/`break`; a second modifier such as `do all device` is `E0363`. Tensor-only class bindings may pass device buffers directly between kernel launches. V0 lowers it exactly as `do batch` (`corpus/reference/keyword/machina/region.fab`, `region-reject.fab`).
- `thread group` (la `filum group`) admits a top-level, single-source full-rank group loop on clif-jit. A group inside a thread loop is refused as `E0883`; group-mode reductions and scans are refused as `E0628`. Lane loops, threaded reductions and scans inside a group remain unsupported.
- `for … at […] thread lane let value { … }` (la `itera … filum`) is shipped lane-loop syntax; a comma-separated head with one `thread` clause spans one lane domain, with the left clause outermost and range binders as coordinates. Kernel legality admits unranged `trapping<f16|bf16|f32|f64>` cells, subject to target support; `saturating<float>` and ranged float cells are refused with `E0691` and `E0684`. Superscript powers (`x²`) and general run-time container capacities remain unshipped (supported run-time tensor extents are a separate case, e.g. `tensor<f32, [2, size n]>`). See "Admitted, Not Shipped" in `grammar/sources/source.fg`.
- **Newline boundaries and return placement:** Newlines are not general trivia. Beyond bare `return` (a newline ends `return`, `return thread`, or `return await` — its payload must begin on the same line), the live parser enforces 10+ same-line continuation guards: `yield await`; same-line `throw`/`panic … if cond` guards; `assert` missing-particle string checks; unbraced output (`print`/`write`/`warn`/`debug`) and `from` extraction lists; conversion `via <hint>` clauses and trailing-`via` call checks; construction `from <source>` suffixes; dotless `?field`/`!field` (and retired `?.`/`!.`); math prefix words; `await`, implied-range, and retired prefix/ternary/ASCII-`is` lookaheads; compact `∴ expr` trailing-atom checks; bare/unbraced `@` annotations and `@ option … type <T>`; `schema` same-line `column`; and binding/field/import disambiguation. `return thread` would end only the current lane (no value, also from a nested ordinary loop); plain `return` cannot leave a lane. Correctly placed `return thread` is currently refused as `E1037` until lowering supports it. Outside a lane (`E1038`), with a value (`E1039`), or inside a nested closure or reduction body (`E1036`) each has a dedicated placement diagnostic.
- **Relational schemas (`schema`):** `schema S { column signed id }` permits a single inline column on the header line (no newline is required after `{` or before `}`). Columns carry no commas; `column column …` or a second `column` on the same line after `column T name` is rejected at parse time with `E1671` (`PARSE010:schema_nested_column`).
- **Ordered prefix scan:** `scan via op [total inclusive|exclusive] from source [at […]] [per key] [order asc|desc] thread lane let value { … }` (square-bracketed clauses optional; default inclusive, row-major; operators `sum product max min all any count`, exclusive extrema refused by name; lowers on `clif-jit` (the default run's CPU device), the runner, Metal and CUDA). The shape is the grammar's `scan_expr`; see `corpus/behavior/scan/inclusive-exclusive-and-descending-sum-scans-keep-source-order/`.
- `do pure`, `do readonly`, and `do static` (la `fac purus`, `fac immutata`, `fac generis`) compose in any order with at most one runtime modifier. Each discipline may appear once; repeats or a second runtime word are `E0363`. Nested disciplines accumulate; the `catch` handler does not inherit the block discipline. There is no `do free` or `static async`.
- `do batch { … } catch e { … }` (la `fac gregatim`; legacy `do all` stays accepted in the same modifier slot) defers kernel fault delivery to the block exit; `do device { … } catch e { … }` also checks device-region legality and currently lowers like `do batch`. `faber check --device cpu|metal|cuda` reports placement and synchronisation advice (`I0001`–`I0007`) without running.

### Math prefix words

`MATH_PREFIX_KEYS` (`crates/radix-lexer/src/lib.rs`) is the closed set of math methods whose reader spelling also reads as a prefix word: the circular `sin cos tan`, their inverses `asin acos atan`, the hyperbolics `sinh cosh tanh`, their inverses `asinh acosh atanh`, and the exponential, natural logarithm, absolute value, sigmoid and reciprocal square root. All seventeen keys are standard math names (`sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp ln abs sigmoid rsqrt`), untranslated in every locale pack, so en and la spell them alike (`sin x`, `exp x`, `ln x`, `abs x` in both). `word x` is exactly `x.word()` and binds like unary `-` and the radicals, so `sin x * y` is `(sin x) * y` and `sin(x * y)` takes the parenthesized operand. `abs` keeps the receiver's meaning: on an integer it is the integer `abs`.

A word is a prefix only in a unary slot, when the next token on the same line can only start an operand: a non-keyword name, a number, the math atom (`π`), `(`, a radical (`√ ∛ ∜`) or a rounding opener (`crates/radix-parser/src/expr.rs`, `math_prefix_word`; `grammar/sources/source.fg` `MATH_WORD`). Spacing before `(` never changes meaning: `sin(x)`, `sin (x)` and `sin x` are the same prefix, while a `(` on the next line is not an operand. `faber format` writes `sin x` for an atomic operand and a tight `sin(x + y)` / `sin(-x)` when the operand needs parentheses. It is never reserved, so a binding of the same spelling still works as an operand, but its prefix form (`cos x`, `cos(x)`) is refused with `E0504`. `cos -x` is rejected with `E1831`: write `cos(-x)` for the math form, or `cos - x` for subtraction from a binding named `cos` (`cos-x` is also subtraction). `atan2` takes two operands and stays the method `y.atan2(x)`. Exempla `corpus/reference/operator-group/math-word/` (`math-word.fab`, `math-word-la.fab`, `sigmoid.fab`).

## Capability Calls

`call 'route'` (la `ad`) is an expression that yields a `channel` (la `sermo`) conversation handle. The route is an `ascii` string. Optional opener `(expr)` is request data. Use postfix `↦ T` or `s.send<T>()` / `s.receive<T>()` on the handle. View methods in en: `finish` (la `fini`), `get` (la `accipe`), `drain` (la `exhauri`), `iterator` (la `cursor`); `da` is unchanged. Latin spellings are refused in en files.

`channel<O, R>` carries its types: `O` each item sent, `R` each item framed back; bare
`channel` means `channel<value, value>`. Types `frame` (la `scrinium`; opaque frame) and
`status`/`send`/`receive` cover the conversation surface. `@ answer 'prefix:name'` (la `@ ad`) on a
top-level function marks it as the Faber-served answerer for that route — a static table, built at
link time; duplicate routes across packages are a compile error. Served on Rust, Go, TypeScript and `clif-jit` (`faber run corpus/reference/annotation/ad/serve-plain.fab` prints its
answer).

## CLI Annotations

Structured CLI annotations parsed into AST/HIR metadata:

- `@ cli "name"` — CLI root on a `main`
- `@ command "cmd"` — command entry (la `@ imperium`)
- `@ option ...` — option declaration (la `@ optio`)
- `@ operand ...` — operand declaration (la `@ operandus`)
- `@ description`, `@ version`, `@ alias`, `@ global`, `@ args` (la `descriptio`, `versio`, `ubique`, `argumenta`)

Canonical tour: `corpus/reference/annotation/cli/cli.fab`.

Rust owns the full application CLI framework; other targets carry at most a fail-closed root-scalar subset —
see `faber targets` before promising another target runs a CLI program.

## Kernel declarations

The canonical head is `kernel` (la `nucleum`), replacing `fn` for a kernel:

```text
kernel name<T>(params) [relaxed|unsafe] [→ ret] [⇥ err] { … }
```

Here brackets denote optional clauses, not source tokens. The mode follows the
parameter list and any function modifiers, before the optional return/error
clauses; the body is required. Use at most one of `relaxed` or `unsafe` (la
`laxus`, `intutus`). Other annotations still precede the head:

```fab
@ public
kernel scale(f32 x) → f32 {
    return x * 2.0
}
```

`kernel` is claimed contextually only before a declaration-name/header shape;
ordinary identifier uses and `kernel(...)` calls are not reserved. There is no
`fn name(...) kernel` post-signature form. A kernel stays a function internally,
with the existing kernel flag, tier and ordinary function parameters; the head
adds no HIR family, launch form or capability.

- **Tiers:** `kernel name(...) { … }` is the default tier (IEEE-correct float math, every unproven index check kept), `kernel name(...) relaxed { … }` adds approximate `/` and `sqrt`, fast transcendentals, flush-to-zero and float reassociation, and `kernel name(...) unsafe { … }` includes `relaxed` and permits dropping unproven index checks (out-of-range is undefined behaviour). la `nucleum name(...)`, `nucleum name(...) laxus`, `nucleum name(...) intutus`. One ordered choice, never both tier words (`E0345`); an unknown word is `E0354`, a tier on anything but a kernel function is `E0352`. `faber run --safe`, `faber build --safe` and `safe = true` under `[device]` in `faber.toml` run every kernel at the default tier (they only lower a tier; no environment variable). Exemplars `corpus/reference/annotation/nucleum/tier.fab`, `tier-la.fab` still use accepted legacy annotations; tier checks: `crates/radix-semantic/src/passes/kernel_tier_test.rs`.
- **Retired fragment mode:** `fragment` on a kernel declaration or legacy kernel annotation is refused with `E0350` (`PARSE018:nucleum_fragment_mode_retired`).
- **Kernel composition:** `kernel` heads dispatchable entries and `fn` shared helpers. Graphics shader stages are not compiler built-ins: libraries declare annotation contracts (`@ annotation { target = fn } class Vertex { }`, `Fragment`, and `@ annotation { target = field } class Position { }`) and bind them in their target manifest `[annotations]` table; a standalone `@ vertex` or `@ fragment` without a contract is refused as `E1451`.
- **Constrained generic kernels:** the same constrained parameter words as `fn` are admitted in a `kernel` head and lower through kernel monomorphization — `kernel keep<float F>(F value) → F`, `kernel total<signed I>(…)` (witnesses concrete signed widths), `kernel mix<unsigned U>(…)` (witnesses concrete unsigned widths), and `kernel keep<bits B>(B value) → B`.
- **Kernel contracts:** Metal and CUDA select math from the tier, and CUDA GPU lowering honors `unsafe` by omitting unproven index guards (CUDA's default-tier transcendental expansions meet documented error bounds rather than a correctly-rounded guarantee, so `--safe` does not promise exact transcendentals). Explicit source checks stay and integer and decimal results stay exact. **Kernel numeric widths:** `i64`, `u64`, `wrapping<u64>`, `saturating<u64>` and `d64` are legal kernel values; Metal carries wide integer lanes and decimals (stores round half-even to eight fractional digits; overflow and division by zero are device faults); `d64` square root in kernels is supported on CPU, Metal, PTX/CUDA, and LLVM NVPTX/AMDGCN; unsupported operations or devices refuse by name. `f64` is legal, including inferred integer `÷` results at 32- and 64-bit widths: the CPU device and CUDA carry native binary64, while Metal and WGSL refuse it and AMD refuses it pending a verified native path. No target silently narrows or emulates it; explicitly `f32` destinations retain their rounding rules. Omitting `--device` defaults explicitly to `cpu` (`corpus/reference/kernel/f64-cpu/f64-cpu.fab`); GPU backends (`metal`, `cuda`, `amd`) are explicit opt-ins. A host-free kernel may declare `⇥ string`; another error type is `E0693`.

**Accepted legacy form:** `@ kernel` followed by `fn` (la `@ nucleum` followed
by `functio`) remains accepted in Edition Balbus, including tier annotations
(retired in Edition Hyginus with `E1801`). Ordinary formatting preserves it;
only explicit migration (`faber migrate --id normalize-kernel-heads`) rewrites
it to the keyword head. A declaration carrying both the kernel annotation and
the keyword head is a named error, never a silent merge.


## Annotations (general)

**Unbraced vs braced annotation parsing:** Braced records (`@ name { field = value }`) end at `}`. Unbraced annotations follow two live parser rules:
- Bare markers (`@ public`, `@ private`, `@ internal`, `@ protected`, `@ conversion`, `@ answer '…'`, bare `@ kernel [tier]`) and empty `@ name` annotations require a raw `NEWLINE` (or EOF) before the next token (rejecting same-line declarations).
- Payload-carrying unbraced annotations consume only the parser's `is_annotation_arg` token subset (identifiers, `_`, `"…"` strings, numbers, `π`, `∞`, `, ( ) → ⇥ < > : . = ←`, and payload keywords `rest`/`ref`/`from`/`false`/`in`/`null`/`if`/`coalesce`/`true`, la `ceteri`/`de`/`ex`/`falsum`/`in`/`nulla`/`si`/`vel`/`verum`, plus same-line `type <T>` / `typus <T>` on `@ option` and up to two same-line strings on `@ faber deprecated`) and stop at `NEWLINE`, `@`, or declaration/block-start lookahead (`{` or the 13 declaration-start keywords: `import`, `main`, `test`, `describe`, `union`, `const`, `fn`, `class`, `interface`, `enum`, `let`, `type`, `mut`; la `importa`, `incipit`, `proba`, `probandum`, `discretio`, `fixum`, `functio`, `genus`, `implendum`, `ordo`, `sit`, `typus`, `varia`).

Common annotations include:

- visibility: `@ public` exports, `@ private` is module-scoped for class members (defining file and co-located `+++ faber test` section) or
  makes a top-level declaration explicitly private, `@ internal` restricts to the declaring package —
  member/top-level privacy and construction-literal visibility are enforced (`E1643`–`E1651` / `E1642`), not decorative; `@ protected` (la `protecta`) is reserved/rejected
- compiler/runtime metadata: `@ faber lane "air" | "mir" | "hir-direct"`, `@ faber type ...`, `@ faber allow|warn|deny(...)`, `@ faber deprecated` (legacy `@ radix` emits `I0010`), `@ rename ...` (la `@ verte ...`)
- contracts/data: `@ annotation` (la `@ annotatio`; defaults to `target = fn`, opts in to `target = field` for class fields; a `target = fn` contract on a field is `E1443`), application `@ Contract { field = value }` (metadata only unless bound in the declaring library's target manifest), `@ json`, `@ json { name = "wire" }`
- testing: `test "name" skip "why" | only | tag "x" | timeout N | bench | repeat N | flaky N | todo "why" | expect_failure { … }` are `test`/`describe` modifiers, not annotations (la `proba "name" omitte "why" | solum | tag "x" | temporis N | metior | repete N | fragilis N | futurum "why" | erratur { … }`, `probandum`); `expect_failure` expects a failure captured from the body (such as an assertion failure or runtime fault), not an error-channel escape; clean completion fails, while timeout, step-budget exhaustion and blocked/capability outcomes are not expected body failures
- legacy compute annotations: `@ kernel fn`, `@ kernel relaxed fn` and `@ kernel unsafe fn` (la `@ nucleum` with `functio`, tiers `laxus` / `intutus`) stay accepted; these snippets abbreviate the annotation followed by a function declaration. Prefer the [kernel declaration head](#kernel-declarations) for new code; ordinary formatting does not normalize legacy heads.
- availability: `@ unstable [TARGET] ["reason"]` (la `@ nondum`) marks a declaration planned but unavailable; with no `TARGET` it is unavailable on every target. A top-level `fn` or a `class` method marked this way may omit its block (`nondum_functio_decl`, `nondum_method_decl`); a signature-only `fn` or method without it is `E0327`. The function or method may be declared and exported, but any use (call, call through an imported namespace or name, or taken as a value; for a method, a call through an instance, `self`, or an imported class) is `E1439` (interface methods: `E1440`). Corpus: `corpus/reference/annotation/nondum/nondum-function.fab`, `nondum-method.fab`, `nondum.fab`

Native calls are `call 'mod:op' (args) ↦ T`; do not add annotation-based native
routes to current Norma/Triga/Gradus/Tela/Pagina source.

Use flat `norma:*` imports; a nested `norma:hal/*` path is `E1739`.

## Constructs beyond the core scan

The highlight layer is selective rather than a second grammar. Read the
corresponding idiom entry for:

- shared union fields (`@ shared`, la `@ commune`)
- generic class and explicit call-site application, including the newly landed
  `size` (la `magnitudo`) kind
  manifest-bound stage contracts (`@ annotation { target = fn }` / `target = field`;
  `@ vertex` and `@ fragment` have no built-in meaning) are covered in the idioms
- tagged-union `variant` construction and `case` payload binding
- recoverable `require`
- its boolean opposite `reject` (throws when the condition holds)
- labeled tuples (`tuple`)
- precision-tagged instants (`instant`)
- annotation locale sealing and its `E0355` diagnostic

Tensor glyph operators and `sum` thread reductions are already covered
in `references/idioms.md`; do not restate their grammar here. The admitted
transpose suffix is `⊺` (U+22BA) on a matrix or a tensor of known rank 3 or more (batched: leading axes kept, last two swapped), and the settled precedence
form is `a ⋅ b ⊺ ∇ [x]` → `(a ⋅ b ⊺) ∇ [x]`. Rank-1 has no row/column distinction
and is refused (`E1162`).


## Validation Discipline

When asked whether syntax is valid:

1. Quote the construct shape from `grammar/sources/source.fg`, not from memory.
2. Confirm with one real exemplar under `corpus/`.
3. If behavior depends on parser reality, start in `crates/radix` and follow the live parser crate.
4. If behavior depends on codegen or CLI runtime, inspect the live driver and the relevant backend.
5. Probe small: write a `.fab` under the scratchpad (a file with no `locale` frontmatter reads as en), then
   `faber check f.fab` (message and help text; `check --no-diagnostics` prints only the flat `[EWI]nnnn` code),
   `faber explain <CODE>` for a diagnostic, and `faber run f.fab`. `faber debug parse` / `faber debug lex` print the AST/tokens.

**Command boundaries**

- `check`, `build`, `run`, `test`, `emit`, `format` and `convert` show diagnostic message and help by default; `--no-diagnostics` gives the compact form. JSON output is unchanged.
- `faber run --target python|go` builds/emits the package and runs it (`go` via the installed external `faber-emit-go` plugin), forwarding arguments, standard streams and the program's status; other external `faber-emit-*` plugins (`rust`, `ts`, `c`, `swift`, `wasm`) build via `faber build -t`. `--target clif-jit` compiles and runs in memory with the Cranelift language limits; `build` and `emit` refuse it.
- `faber run --device cpu --threads N` uses CPU workers (`[device] threads` is the default; `--threads` needs the CPU device); `--device interpreter` is sequential (requires `--features interpreter`); `--partitions N` requests CPU, Metal or CUDA partitions. `faber check --device cpu|metal|cuda` checks the device image and prints informational `I0001`–`I0007` advice without running it.
- Package kernel tests default to `--device cpu [--threads N]`; `--device interpreter` and GPU devices are refused; the environment selector is `--only-in`.
- `faber format --width N` opts into wrapping (`[format] width = N` is the package default; the flag wins; unwrapped otherwise).
- Tool failure statuses: `64` bad arguments, `65` source errors, `66` missing input, `69` unavailable compiled support, `70` internal failure, `73` unwritable output, `78` bad configuration; failed tests and formatting drift return `1` and a program's own status passes through, so do not assume every trap exits `1` or Rust's `101`.
- Emit-only IR document spellings (`hir`, `air`, `lir`, `mir`, `kir`) are image outputs, not inputs to `faber run`. A relative `--library-home` resolves against the working directory.
