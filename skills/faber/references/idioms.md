# Faber Idioms

Use this file when the task is about writing Faber naturally rather than merely legally. Default to application code, especially command-line applications and packages, before compiler-internal concerns.

The canonical review pass over existing source (evidence ladder, severities, procedure, library growth) is the last section of this file; the pattern library it walks is `patterns.md`.

Locale convention: prose names constructs by their en spellings (`class`, `const`, `return`);
the stable Latin key appears as a short `(la ...)` gloss where a reader will meet it in the corpus,
in diagnostics, or in `faber explain`.
Code blocks below use the **en** reader surface. A `fab` fence is a complete unit that passes
`faber check`; a `text` fence is a ✗/✓ pair, a schematic or a fragment that needs surrounding
declarations. A file with no `+++` frontmatter and no manifest `[locale]` reads as
en, and a Latin file declares `locale = "la"` in a `+++ toml` / `+++ faber` header. Spellings come from
`locale/en/pack.toml` and `locale/la/pack.toml`; never mix them in one file.

Primary stylistic authorities:

- `corpus` (frontmatter `explains` names the explain terms a file owns)
- `grammar/sources/source.fg` for legality
- `crates/radix`
- `crates/faber/src` for user CLI and package workflow
- `native/norma/src` for public `norma:*` style

## General Style

Faber code is explicit, mechanical, and keyword-forward.

Prefer:

- construct-leading keywords
- type-first declarations
- small direct blocks
- vocabulary already present in `corpus` and stdlib
- visible control flow over compressed cleverness
- `∴ expr` for valued returns in control-flow arms, named callables, anonymous functions, reduce, sort and scan; use `then return` (la `ergo redde`) for a void return
- `const T X = e` (la `fixum T X = e`) for a module constant, `=` because the value is a compile-time fact; run-time names are `let` (write-once, la `sit`), `mut` (writable, la `varia`) and `ref` (la `de`: re-pointable read-only name over aliasing containers — including `pages[N]` — and classes; borrowed freezing read-only view over bounded buffers; refused with `E0739` on scalars and register-class `vector`/`matrix`), never `const`
- bare width markers (`i32`, `u8`, `f32`, `inf`) in every type position
- the parameter's access marker at the call: `bump(mut a)`, `eat(own a)`, `dup(copy a)` (la `varia` / `penes` / `exemplum`), optional `ref`; a bare argument to a marked parameter is `E1550`
- record-field disjointness at kernel calls: sibling fields of one record with at least one `mut` and disjoint underlying storage are disjoint places for a launch, so `run(raw, mut p.a, mut p.b)` writes both in one call; the same field twice, a prefix path, or the whole record beside one of its fields overlap and is `E1559` (borrow conflict errors `E1532`–`E1535` apply the same rule)
- parameter trust at kernel calls: two distinct parameters overlap unless at least one is `mut`/`own` (la `varia`/`penes`); overlapping read-only parameters stay legal (`E1559`)
- parameters take no `let`/`mut`/`const`: `own` and `copy` parameters are writable by the callee, `mut` writes the caller's value, unmarked and `ref` are read-only; `own` takes only a whole local binding or a fresh value (`eat(own make())`), and `a` is dead after `eat(own a)` (`E1529`); to give away a field write `dup(copy b.xs)` instead
- distinct holes for distinct slots: `_` fills a type/shape slot (`let _ value ← expr`, `tf32[_]`), while `?` fills a positional name slot and binds nothing (`let signed ? ← expr`, a parameter `signed ?`, an array pattern element, or a loop binder). The name hole cannot be read, may repeat in one scope, and raises no unused warning. `_` remains the catch-all `case _`, but is refused as a loop binder and array-pattern element. Every written `for` binder opens with `let` or `mut` (omitting `let`/`mut` with a binder is `E0178`); the entire binder series may be omitted (`for from xs { … }`) to discard all loop values. A written binder series covers the complete head
- comments use `#` on their own line or after a complete statement or `{` (`#` inside an unfinished expression is `E0085`)
- `async` / `generator` / `stream` (la `fiet` / `fiunt` / `flumen`) for new async and stream code
- `readonly` (la `immutata`) after a parameter list explicitly protects its receiver, parameters, and (on closures) outer captures from mutation; local `mut` bindings, I/O, and `async` remain allowed. It is explicit-only: unlabeled callables are never inferred readonly, and a readonly closure may not declare `mut` parameters.
- `arena` (contextual postfix modifier in both `en` and `la`) after a concrete synchronous function or class method parameter list isolates scratch allocations (records, strings, lists, maps, regexes, `inf`) in a pooled child arena, promoting only exit values and error payloads back to the caller. It composes with `pure` and `readonly`: `fn summarize(signed seed) pure arena → signed`.
- closures and function types are capture-free by default; add `capture` (la `captura`) after `(...)` only when a closure captures outer bindings, and `pure` (la `purus`) when a callable must stay effect-free: `fn add(f32 a, f32 b) pure → f32`, `fn (signed x) capture → signed ∴ x + offset`
- the long type spellings (`list<f32>`, `tensor<f32, [2, 2]>`) in general code; the width sugar (`lf32`, `tf32[2, 2]`, bare `f32`) belongs in numeric and tensor code. Match the surrounding file
- capacity facts in brackets: `list<T, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`, `string[N]`, `ascii[N]`, `vector<f32, [4]>` (bare angle-list counts are `E0594` / `E0657` / `E0783`; `vf32[4]` and `[_]` holes are also available; explicit generic call sizes still use `size`: `mk<signed, size 4>(xs)`). `list<T, [N]>` is at most N elements; `[lo ‥ hi]` is a half-open length range (`[lo … hi]` includes `hi`); growth past the maximum or removal below the minimum reports on `⇥`, and a minimum of one or more makes `first()` / `last()` non-optional. A short list literal takes its destination's capacity (also in class fields); an over-long literal is refused. Sized and ranged lists keep their size contract across import and export. Bounded buffers (`list<T, [N]>`, upper-bounded `list<T, [lo…hi]>`, `list<b8, [N]>`, `string[N]`, `ascii[N]`, `queue<T, [N]>`, `stack<T, [N]>`) are explicit values whose unmarked bind from a named place is refused (`E1666`; spell `copy`, `own`, or `ref`), while register-class `vector`/`matrix` copy on every bind and refuse `ref`/`copy`/`own` (`E0739`), and `pages[N]` stay aliasing containers beside unbounded containers and classes. A `ref` view over a bounded buffer is read-only and freezes the buffer while the view is live: a write to the source is `E1535` and an `own` move of it is `E1537`, and the source is released after the view's last use. A bounded view cannot be stored or returned beyond its source (`E1832` on a store; a return is `E1539` unless all roots are `ref` parameters or the borrowed receiver and the return is `ref`-marked); closure capture is currently always refused (`E1538`), and re-pointing an existing `ref` view slot (`cur ← other`) is allowed if the new source lives at least as long as the slot
- **Size values:** `size` is the exact naturals (including zero), unlike possibly-negative `signed`. A type-usable run-time size is an initialized write-once witness, `let size N ← n` (la `sit magnitudo N ← n`), usable in tensor dimensions. Deferred `let size`, `mut size` and `ref size` are not witnesses. Static sizes are `const size N = 64` (la `fixum magnitudo N = 64`). The checked store rejects a negative lift; a bare value name is never an implicit lift. Reading a size as an ordinary value safely widens to read-only `signed` (`N + 1`). See `corpus/reference/concept/size-law/size-law.fab`.
- no `bytes` / `byte` type words (la `octeti` / `octetus`): use `list<b8>` / `list<b8, [N]>`, `b8` for raw byte bits and `u8` for a numeric byte
- a newline ends a bare `return`; a returned expression must begin on the `return` line
- no mixing plain and numbered template holes: it stays legal but warns `W0056`, and plain holes count from argument 0 independently of numbered ones; number every hole
- record-form import fields are locale-sealed: en `from`, `visibility`, `name`, `as`, `all`, as in `import { from = "norma:text", name = text, as = t }`; another locale's field word is `E0450`

Avoid:

- inventing synonyms
- JavaScript or Rust habits pasted through a Latin thesaurus
- hiding meaning behind dense helper layers
- mixing stylistic dialects in one file
- sugaring every type with `tf32` / `lf32` outside numeric and tensor code
- nullable or optional type spellings outside `grammar/sources/source.fg` (including `T?` and prefix `if` (la `si`) on types); the null type is `T ∪ none` in en and `T ∪ nihil` in la, and the null value is `null` (la `nulla`)
- `static` is not a declaration or class-member modifier; type-level constants are class members written `const T X = e`
- `var` is not a binding word (`E0324`); run-time bindings use `let` or `mut`, while `const` defines compile-time values with `=`. A type-usable run-time size witness is `let size N ← e` (la `sit magnitudo N ← e`).
- a posture annotation above a declaration; write `async` / `generator` after the parameters
- confusing JSON `{ "key": constant }` with runtime constructions: use `Type { field ← expr }` or bare `{ key ← expr }` (an inferred record without a destination type)

## CLI Application Style

For command-line applications, prefer:

- one clear `main` or `main args args` entry surface (la `incipit` / `incipit argumenta args`)
- command functions with typed parameters and direct names
- explicit validation before work begins
- Prefer `console.print(...)` / `console.warn_line(...)` from `norma:console`, or explicit sink output (`console.out ⇇ "§\n"(x)`, `console.err.sink("warning: §\n"(name))`). `console.out "text"` writes nothing and warns `W0066`: `console.out` is a sink value, not a print call. `print` of a `class` (la `genus`) shows its construction literal (`Click { x = 1, y = "hello" }`), and formatting goes through `"Total: §"(value ¶ ".2")`
- a failable `↦` needs `⊥ default`, a catch, or an enclosing `⇥ E`; `main` is exempt and panics
- small modules imported through canonical `import` forms (la `importa`)
- concrete error paths using `do` / `catch`, `throw`, and `panic` (la `fac` / `cape`, `iace`, `mori`)

Before using CLI annotations or argument-binding forms, verify current support in:

- `corpus/reference/annotation/cli/cli.fab`
- `crates/faber/src/cli/`
- `crates/faber/src/commands/`
- live compiler / driver code

`faber check` on `corpus/reference/annotation/cli/cli.fab` is the proof that the current annotation spellings are legal.

Without `--target`, `faber run` compiles and runs in memory on the Cranelift JIT
(`clif-jit`), and refuses interpreter fallback (`E0051`); pass `--device interpreter`
(requires a source build with `--features interpreter`) to select the MIR interpreter.
For packages, `faber run --target python` and `--target go` (`go` via the
installed external `faber-emit-go` plugin) emit/build and run the compiled
program, forwarding its arguments, standard streams and exit status; other
external `faber-emit-*` plugin targets (`rust`, `ts`, `c`, `swift`, `wasm`)
build via `faber build --target <target>`. `faber run --target clif-jit` compiles and runs in
memory, with the Cranelift target's language limits; `build` and `emit` refuse `clif-jit`.
Use `faber build --target <target>` when the compiled output is wanted rather than an
immediate run.

### CLI contracts for scripts

`check`, `build`, `run`, `test`, `emit`, `format` and `convert` show diagnostic message and help by default; use `--no-diagnostics` for compact text (JSON output is unchanged). Byte-list/tensor conversion diagnostics are `E1376`–`E1379` (`list<b8>` → tensor) and `E1426`–`E1427` (tensor → `list<b8>`).

`faber test --only-in NAME` is the flag. Kernel tests take `--device cpu --threads N` (a CPU device session per case); `--device interpreter`, Metal and CUDA are not served by `faber test`.

Tool failure statuses are 64 bad arguments, 65 source errors, 66 missing input, 69 unavailable support, 70 internal failure, 73 unwritable output, 78 bad configuration; failed tests and formatting drift return 1 and a program's own status passes through. Runner and Cranelift traps use their failure class, and Rust traps use their failure class rather than panic status 101.

Emit-only IR document spellings (`hir`, `air`, `lir`, `mir`, `kir`) are image outputs, not inputs to `faber run`; run the source package. A relative `--library-home` resolves against the working directory.

`faber format --width N` opts into wrapping at legal token boundaries (indentation counts; `[format] width = N` is the package default and the flag wins; unwrapped otherwise; an unbreakable string, comment or protected span may exceed the width). `[format] style = "preserve" | "canonical" | "compact" | "common"` (overridden by mutually exclusive `--canonical` / `--compact` / `--common`) selects the rewrite level: `preserve` (default) adjusts layout and vertical rhythm only (bare `class`/`enum`/`union`/`interface` members pack tightly unless commented or separated from methods/`@ shared`; block statements and nested function declarations get one empty line before and after except at a block edge; uncuddled `else`/`elif` and `catch` stay attached; leading comments carry the separator above them; runs of empty lines collapse to one); `--canonical` emits completely whitespace-irrelevant explicit Faber (compact `{}` on empty marker annotations, inline `#` comments promoted above their construct, always-braced bodies with explicit `pass` (`tacet`) in empty blocks, method-form math `x.sin()`, whitespace-invariant glyphs with receiver-type guards, `↤` on redundant typed conversions, safe `«…»` guillemets, expanded container/complex types with short scalar widths, and explicit `← await`); `--compact` is the lossless shorthand dual (bare annotations, inline comments preserved, empty and `pass`-only blocks collapsed to same-line `{}`, `∴`/`then` single-return/single-statement bodies on functions, conditionals, match arms, guards, closures, and reductions, fused type sugar `tf32[4, 2]`/`cf32`/`lb8`/`b8`, unshadowed math prefix words `sin x`, `↢` await, and integer `↑`/`↓`); `--common` is the idiomatic middle-ground style for standard libraries and ordinary packages (expanded container/complex types with bare scalar widths, bare valueless marker annotations with braced value annotations, same-line `{}` empty blocks, inline comments preserved, `"…"(x)` template sugar for eligible string-concat chains, keyword `then <stmt>` on standalone `if` guards and `guard` clauses only for simple-condition `return`/`throw`/`break`/`continue` exits that fit the wrap width, `then <stmt>` on `switch`/`match` arms, braced functions/methods and multi-branch `if`/`elif`/`else` chains, `∴ expr` on expression closures and single-return reductions, integer `↑`/`↓` updates, shared non-preserve glyphs, and author-preserved `← await`/`↢` and `sin x`/`x.sin()`). Formatting keeps authored range spellings.

## Package Style

Package-aware work uses:

- `faber.toml` for package authority; the accepted sections are the fields of `FaberManifest` in `crates/faber/src/package/manifest.rs` (`[package]`, `[paths]`, `[build]`, `[locale]`, `[library]`, `[device]`, `[product]`, `[target.*]`, `[dependencies]`, `[dispatch]`, `[check]`, `[format]`; unknown keys are rejected)
- optional `+++` frontmatter on `.fab` files for `locale`, `group`, `sectio`, `[probanda]`, and package-facing metadata
- `faber init`, `faber build`, `faber check`, `faber run`, `faber test`

Do not invent package manifest keys. Read a working package first, for example `native/norma/exempla/error-conversio/` (`faber check` on the directory), the fixtures under `corpus/product/`, and `crates/faber/src/package/`.

## Stdlib Style

Collection primitives (en `string`, `signed`, `float`, `list<T>`, `map<K,V>`, `set<T>`; la `textus`, `signatus`, `fractus`, `lista<T>`, `tabula<K,V>`, `copia<T>`) are compiler-owned.

User-facing `norma:*` modules live in `native/norma/src/` (flat, English-spelled module names: `norma:fs`, `norma:text`, `norma:json`, `norma:console`, `norma:time`; `native/norma/src/*.fab` is the module list). `norma:console` also exports a callable, failable `print(string)` (`import from "norma:console" let { print }`), distinct from the `print` statement; `print(...)` with no function in scope is `E0508`. Optional libraries live in their own repos and are not universal stdlib. Generated-code runtime types live under `runtime/`.

`norma:crypto` selects SHA-2 algorithms at compile time through `enum DigestAlg { sha256, sha384, sha512 }`: call `crypto.digest<via sha256>(data)` and `crypto.hmac<via sha256>(key, data)` (both share the bare algorithm words and retain `⇥ string` for the 64 MiB input / 1 MiB key bounds checks).

`norma:db` exposes SQLite `Connection`, `Transaction`, `PreparedWrite`, and owned
`RowCursor` (`db.query(...) → RowCursor ⇥ DbFault`, yielding `list<value> ∪ none`
rows) on the runner and generated Rust. Retained aliases share one native lease; `copy`
is refused transitively. Uncommitted transactions roll back on scope exit.
Use bound parameters and reuse `prepare(...).execute(...)`; `execute` returns
an affected-row count. `execute_returning_id` is transaction-only and requires
an explicit integer `INSERT ... RETURNING` result. Typed database rows,
finite Census collection and parallel record processing are separate work.

When calling methods such as `myList.append(x)` (la `appende`), check the live library source and the relevant Radix lowering path before assuming whether the method is native Faber, `call`-routed (la `ad`), deferred with `panic` (la `mori`), or runtime-backed.

## Naming Rhythm

The codebase commonly uses:

- Latin or Latinized nouns for data and types
- verbs for actions and transforms
- descriptive compound names in compiler internals such as `FuncDecl`, `HirProgram`, `parse_func_decl`

When writing user-facing Faber examples, keep names short and semantically sharp:

- `name`, `word`, `person`, `event`, `item`, `mem`

Optimize for semantic distinctness under repeated model use, not literal English-to-Latin translation.

When writing compiler-adjacent code, follow established names in `crates/` for AST nodes, parser helpers, semantic passes, HIR/MIR nodes, and codegen modules.

## Formatting Patterns

From exempla:

- opening brace on the same line (Stroustrup)
- one statement per line
- four-space indentation
- every class field declares exactly one of `let` / `mut` / `const` (la `sit` / `varia` / `fixum`), written `<modifier> <type> <name>`: `let` is per instance and set once in the construction literal, `mut` is per instance and reassignable, `const T X = e` is the type-level compile-time constant read as `Person.X` (a store is `E1498`; `ref` on a field is `E0305`); an unmarked field is `E0295`
- default field values written with `=`
- explicit `return` (la `redde`) for returned values inside blocks

```fab
class Person {
    mut string name
    mut signed age = 0
    const string city = "Rome"
}

fn name() → string {
    return "Mark Aurelius"
}
```

## Conversion-Directed Assignment (`↤`)

Prefer `place ↤ value` when the right side needs the `↦` route to reach the
place's type and the conversion is the point of the line:

```fab
import from "norma:console"

main {
    mut signed n ← 0
    n ↤ "42"
    let signed total ↤ "7"
    n ↤ "x" ⊥ 0
    mut signed a ← 0
    mut signed b ← 0
    a ↤ b ↤ "42"
    a ↤ b ↤ "x" ⊥ 0
    console.out ⇇ "§ § § §\n"(n, total, a, b)
}
```

`↤` binds at the same precedence as `←` and is right-associative
(`grammar/sources/source.fg`, "Conversion-directed assignment"): `a ↤ b ↤ "42"` is
`a ↤ (b ↤ "42")`. The failure default is `⊥ value` (`inline_default`).
In a right-associated chain the `⊥` attaches to the nearest `↤`: after
`a ↤ b ↤ "x" ⊥ 5` both `a` and `b` are 5.

A typed declaration whose initializer ends in `↦` to the declared type is the
long form of `↤`; write the short one. The declared type is the target, so
repeating it adds nothing — whether converting a variable or initializing a
tensor/vector directly from a list literal:

```fab
import from "norma:console"

main {
    let tensor<f32, [4]> weights ↤ [1.0, 1.5, 2.0, -3.0]
    let list<u8> xs ← [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    let tensor<u8, [3, 4]> t ↤ xs
    let list<f32> floats ← [1.0, 2.0, 3.0, 4.0]
    let list<b8> raw ↤ floats via le
    let tensor<f32, [4]> back ↤ raw via le
    console.out ⇇ "§ § §\n"(weights[[1]], t[[1, 2]], back[[2]])
}
```

Not `let tensor<f32, [4]> weights ← [1.0, 1.5, 2.0, -3.0] ↦ tensor<f32, [4]>`
or `let tensor<u8, [3, 4]> t ← xs ↦ tensor<u8, [3, 4]>`. Both forms run the
same conversion and the same checks; a `via` hint and a `⊥` default follow
`↤` exactly as they follow `↦`.

Keep ordinary `←` for plain stores, and keep explicit `↦` for conversions
whose destination is not an assignable place. `⊥` is legal only after a
failable call, a `↦ T`, or a `↤`; after ordinary `←` it is
`E0394`. Typed `let` / `mut` (la `sit` / `varia`) initializers
accept `↤` (`fixum_decl` in the EBNF). `↤` never appears on `mut _`, inferred `let`,
or untyped destructuring: they have no concrete destination and reject
`E0268`. Outside `main` an
unhandled failable `↤` / `↦` needs `⊥`, a catch, or an enclosing `⇥ E`.
A convert hint is a `via` clause, never a type argument: `"ff" ↦ i32 via hex`.

## Exact Big Integers: Opt In With `inf`

Nothing becomes `inf` by default. Declare a slot `inf` (or convert an operand `↦ inf`) where an exact
unbounded result is the point — a factorial, a 64-bit difference that must not trap, a number past `u64`
— and narrow back with a checked `↦` when the value has to fit a bounded slot:

```fab
import from "norma:console"

fn factorial(inf n) → inf {
    if n ≼ 1 then return 1

    return n * factorial(n - 1)
}

main {
    let u64 a ← 5
    let u64 b ← 7
    # host u64 - u64 widens to i128 (and a checked store into u64 would trap); opt in to unbounded inf with ↦ inf
    let inf delta ← (a ↦ inf) - b
    let inf big ← factorial(30)
    console.out ⇇ "§\n"(delta)
    console.out ⇇ "§\n"(big)
    # narrow back: 30! does not fit u64, so the default 0
    console.out ⇇ "§\n"(big ↦ u64 ⊥ 0)
}
```

Teaching exemplars: `corpus/reference/type/inf/inf.fab` (the whole surface), `corpus/reference/operator-group/inf-conversio/inf-conversio.fab`
(`list<b8> via be`/`le`, `value`), `corpus/reference/operator-group/fuzzy-eq/approx-integers.fab` (the exact integer `≈` rule). `inf` is host-only
(not a tensor element, not in a kernel or an AIR lane). The Rust emitter admits `inf`; external emitter plugins (`ts`, `go`, `swift`, `c`, `wasm`, `haskell`) fail closed at preflight with `inf_target_unsupported`. See "The unbounded integer `inf`" in `grammar/sources/source.fg` before promising a
target. Never write `∞` for it: `∞` is the float infinity.

## Numbers: Exact Values, Checked Stores

Short form of the "Numeric model" in `grammar/sources/source.fg`:

- Arithmetic computes the exact value; the **slot** applies its policy at the store. A bare marker
  (`u8`, `i32`) traps when the value does not fit; `wrapping<u8>` (la `modulus<u8>`) reduces;
  `saturating<u8>` (la `saturatus<u8>`) clamps. Policy words keep their `<W>`; the bare marker is the
  canonical width spelling. A range refines the policy: `saturating<u32, 0 ‥ 8>` clamps into 0 to 7,
  `trapping<i32, -2 ‥ 3>` traps outside -2 to 2, `wrapping<u32, 0 ‥ 5>` wraps around 5 slots (`‥` half open,
  `…` inclusive, both ends written, `∞` for no bound); the range applies at the store only. Cross-policy stores need no `↦` (ruling 51 is built: the destination's policy applies to the exact value; `↦` stays legal, and crossing number families still requires it). Ranged integer cells are admitted in kernels and enforced in device lowering; ranged *float* cells are refused there (`E0684`). Host ranged integer stores run in the MIR interpreter, on `clif-jit` and in Rust; host ranged float stores run on `clif-jit` and in Rust, but are refused by the interpreter. Other executable targets decline by name.
- `/` floors on integers and `%` takes the divisor's sign (`-7 / 2` is -4, `-7 % 2` is 1); `÷` is true
  division and yields a float. Writing `let f64 avg ← a / b` with integer operands is
  `E0904`; write `a ÷ b`.
- Crossing number families (integer, `d64`, float) always needs `↦`.
- On the host, integer intermediates widen across exact power-of-two static containers (`u64 + u64` is `u128`, `u64 - u64` is `i128`, up to the static width ceiling); `↦ inf` lifts any static bound. Device kernels remain capped at 64-bit integers. `d64` intermediates are as exact as possible, with limits
  only at the store.
- Floats differ between host and kernels (ruling 2026-11-21). On the host a float expression
  computes in `f64` and rounds once where it is stored; `f64` is the ceiling, so `f64` arithmetic
  rounds per operation, and literal-only expressions fold exactly. In kernels (every device,
  `--device cpu` included) floats round at their width after each operation, fused multiply-add and
  reduction reordering are allowed at the default tier (`--deterministic` pins both), and results
  are judged within the tolerance policy. A kernel result can differ from the host result for the
  same expression in the last bits: test it with a tolerance, not a byte-exact expected output.
  Host `f32` widening is built: a chain of two or more `f32` operations computes in `f64` and rounds once at the store (`corpus/behavior/host-float-round-once`); a single operation is unchanged.

```fab
import from "norma:console"

main {
    let u8 a ← 200
    let u8 b ← 100
    let _ sum ← a + b
    let signed q ← -7 / 2
    let f64 r ← 7 ÷ 2
    console.out ⇇ "§ § §\n"(sum, q, r)
}
```

## Exempla Comment Headers

Runnable exempla (`corpus/reference/<kind>/<term>/<name>.fab`, one file each, with an optional `+++ text stdout`
section for the expected stdout) open with a `+++ toml` header and a `#` banner:

```fab
+++ toml
term = "itera"
kind = "keyword"
category = "control-flow"
canonical = true
summary = "Cartesian walk of two ranges with two binders."
syntax = "for range <a> ‥ <b>, range <c> ‥ <d> let <i>, <j> { }"
related = ["ex", "de", "apud"]
locale = "en"

+++ faber
# =============================================================================
# <name> — one-line description.
# =============================================================================
#
# What this teaches:
#   • ...
#
# Common mistakes:
#   • ...
#
# See also: ...
# =============================================================================
```

The frontmatter `term` and `related` values are Latin registry keys, so `itera` is en `for`, `ex` is `from`,
`de` is `ref`, and `apud` is `at`. The frontmatter also carries `grammar = [...]` (EBNF production names) and feeds `faber explain`; the
`locale` key is mandatory for a non-default surface. Older files still carry `GRAMMAR:` / `EXPECTED OUTPUT:` /
`BACKEND:` comment blocks; new exempla use the shape above and put expected stdout in a `+++ text stdout` section (add `+++ text stdout` to pin output).

## Semantic Tone

Container and other type arguments are invariant: a named `list<u8>` is not a `list<signed>` (convert with `↦ list<signed>` or build a fresh destination; fresh literals, spreads and lifted results are built by element stores). A generic class method keeps its type parameters rigid, so handle or default `T ∪ none` before storing it in `T`. Integer guards, loop bounds and lengths can prove a list or text `at` / `slice` safe, so no handler is needed (mutation invalidates the proof). A function or module-level value may share a pack type word such as `list` or `tensor`. An optional call skips its arguments when the receiver is absent, captures the receiver before evaluating them, accepts `mut` arguments and flattens an optional result.

Preserve visible distinctions:

- `let` versus `mut` versus `ref` versus `const` (la `sit` / `varia` / `de` / `fixum`): write-once name, writable name, read-only `ref` (re-pointable name over aliasing containers/`pages`/classes, borrowed freezing view over bounded buffers, refused with `E0739` on scalars and register-class `vector`/`matrix`), compile-time constant
- `class` versus `interface` (la `genus` / `implendum`)
- `enum` versus `union` (la `ordo` / `discretio`)
- `switch` versus `match` (la `elige` / `discerne`): `match` matches a closed set only (variants of a `union`/`enum`, or members of a union), and a pattern outside it is `E0870` (`case u32` over an `signed`, `case list<signed, [4]>` over a `list<signed>`); an open scrutinee uses `switch`, and an integer's width or a length is asked with `⊨` or `.length()` in an `if`
- `ref` versus `mut` versus `from` (la `de` / `varia` / `ex`); a `ref` view over a sized buffer freezes the source while the view is live (`E1535` on a write, `E1537` on an `own` move) and releases it after the view's last use; the view cannot escape its source (`E1539` by return, `E1832` by storage, `E1538` by closure capture, which is always refused), and re-pointing an existing `ref` view slot (`cur ← other`) is accepted
- `T ∪ none` (la `T ∪ nihil`) versus `optional` (la `sponte`) class field slots (on parameters `optional` is retired with `E1889`)
- `async` / `generator` / `stream` (la `fiet` / `fiunt` / `flumen`) versus ordinary functions
- JSON `{ "key": constant }` versus `Type { field ← expr }`

Do not flatten these into generic “type”, “class”, or “match” language without naming the actual Faber construct.

## Practical Rule

When you need authentic Faber:

1. read one small exemplar under `corpus/`
2. read `grammar/sources/source.fg` for legality
3. read one nearby Radix implementation file if the feature is compiler-relevant
4. reuse the repository’s exact vocabulary and ordering

If your draft could plausibly be “Latin-flavored pseudo-code” rather than repo-authentic Faber, it is not done.

## Tensor and vector glyph operators

Canonical tensor/vector arithmetic goes through glyph operators, **not**
method-call spellings (`a.matmul(b)` is the non-preferred spelling; prefer
`a ⋅ b`):

| Glyph | Operation | Notes |
| --- | --- | --- |
| `⋅` | dot / matmul | **dispatches by rank**: rank-2 `⋅` rank-2 is matrix multiplication (inner-dim contract); vector `⋅` vector is the dot product |
| `⊗` | outer product | builds a matrix from two vectors (register matrices have no literal construction surface — this is it) |
| `⊙` | elementwise | Hadamard product; operands unify shapes at typecheck |
| `⊘` | elementwise divide | Hadamard divide; operands require identical shapes at typecheck |
| `×` | cross product | 3-vector cross |
| `⊺` | postfix transpose | a matrix or a tensor of known rank 3 or more: `[M,N] → [N,M]`, batched tensors keep their leading axes and swap the last two; rank-1 is refused (`E1162`); execution stays subject to target and rank limits |

The glyphs act on `tensor` / `vector` / `matrix` values (`vf32[3]`, `tf32[4]`, `matrix<f32, [2, 3]>`):

```fab
import from "norma:console"

main {
    let vf32[3] a ↤ [1.0, 2.0, 3.0]
    let vf32[3] b ↤ [4.0, 5.0, 6.0]
    let _ dot ← a ⋅ b
    let _ outer ← a ⊗ b
    let _ had ← a ⊙ b
    let _ quot ← a ⊘ b
    let _ cross ← a × b
    let _ gram ← outer ⋅ outer ⊺
    console.out ⇇ "§ § § § §\n"(dot, had, quot, cross, gram)
}
```

Scalar operators also lift elementwise over a `tensor` (`+ -` against a scalar or equal shape, `*`, `/`,
`%`, `÷` by a scalar, `⊔ ⊓`, the comparisons, `when … then … else` selects), so `a + b` and `a / 2.0` on `tf32[3]` need
no loop. `tensor * tensor` is rejected (`E1282`): write `⊙` for the elementwise
product or `⋅` for contraction. `length()` is the element count, `rank()` the number of axes and `norm()` the Euclidean norm (`rank` and `norm` are spelled so in every locale); English edge policy is `.edge<via clamp>()` (e.g. `base.shift([-1]).edge<via clamp>()`), and Latin keeps `.limes< … >()`, so do not copy `limes` into an English file. See "Tensor lifting" in `grammar/sources/source.fg`.

## Iteration and reduction — pick the construct, not the loop

Before writing any loop, check whether a dedicated construct states the intent:
- Ordered prefix results → `scan via`, not a manual accumulator: inside a kernel an inclusive sum is `scan via sum from xs at [i] thread lane let x { return x }` and an exclusive one adds `total exclusive` after `sum` (mode words `total inclusive` / `total exclusive`); grouping (`per`) and `order asc|desc` are available; lowers on `clif-jit` (the default run's CPU device), the runner, Metal and CUDA. Shape: `scan_expr` in `grammar/sources/source.fg`; exempla: `corpus/behavior/scan/`.
- First matching tensor or matrix element → `reduce via first from xs let x { return x ≻ 2.0 }`: always optional, row-major, the predicate runs for every element (a later error stays an error); lists are not reduction sources.
- First matching list element → `xs.find(pred)`: left to right, stops at the first match, returns an optional element (never nested; a found null and no match both read as null).
- Append a whole list in place → `xs.extend(ys)`: the receiver must be an unbounded `mut list<T>` (bounded and ranged receivers are refused), order is kept, and `xs.extend(xs)` appends the originals once.
- Element walk with coordinates → `for from x at [i]` (la `itera … apud`).
  Never hand-index with a counter loop when `at [...]` exists.
- Lockstep walk of N aligned lists → `for from a with b let x with y`
  (la `itera ex a cum b sit x cum y`). N sources carry N positional name slots;
  use `let ?` for any element you do not need, or omit the binder series
  completely (`for from a with b { … }`) to discard all values; written binders
  open with `let` or `mut`. An optional shared `at [i]` names the common index and never
  grows with N. An equal-length proof may be an exact static length, a common
  immutable source binding, a dominating `require a.length() ≡ b.length()` or
  `reject a.length() ≢ b.length()` on immutable bindings, or the adjacent
  windows `X[0 ‥ n - 1]` and `X[1 ‥ n]` of one immutable list. The guard itself
  remains in the program; lockstep adds no runtime length check. Calls or stores
  that can mutate an aliased list invalidate a flow equality. Lengths must be
  equal — statically known mismatches are refused at check and unproven lengths
  are refused (fail-closed, never truncated to the shorter list). Patterns stay
  on the single-source form. Authority: `corpus/reference/keyword/itera/lockstep-n2.fab`,
  `lockstep-n3.fab`, `corpus/reference/keyword/apud/lockstep-at-index.fab`, and
  `lockstep-proven-length.fab`; declines in `corpus/reference/reject/itera/lockstep-decline.fab`. Never keep
  aligned lists together with a hand-written counter — the lockstep series
  exists exactly for that index-free shape.
- Lockstep reduction over N aligned tensor or matrix sources → `reduce via sum from a with b let x with y { return x * y }`
  (la `reducta via summa ex a cum b sit x cum y { redde x * y }`). Same joining rule as a lockstep
  `for` head: every source is tight, `with` joins another source to the head, and every other
  operator after the last source applies to the result (`reduce via sum from xs + 1` is
  `(reduce via sum from xs) + 1`). A logical AND on the result requires parentheses:
  `(reduce via all from flags) and ready`.
  A body is required and binds exactly one name per
  source; sources need provably equal extents — the same equal-length proof as a lockstep
  `for` head, with a known mismatch refused at check and an unproven one refused too (never
  truncated). The optional shared `at [i]` names the one coordinate every source walks
  (`corpus/reference/keyword/apud/lockstep-at-index.fab`). A comma clause, `per` and `thread`
  are refused by name. Tensor/matrix heads desugar on compiling routes; remaining heads are
  refused with `E0734`. `clif` admits heads with a written-range primary and written-range or
  rank-1 non-optional-element tensor extras, as well as rank-1 tensor-primary heads with a
  written-range companion (rank-2+ tensor primaries with ranges are refused); Python, Swift,
  TypeScript, Rust, Go, and C also admit range lockstep subsets (see `crates/radix-module/src/driver/qualify_lockstep.rs`).
  Check-only tensor exemplar: `corpus/reference/concept/reducta-range-en/reducta-lockstep-check.fab`;
  CLIF rank-2 tensor-primary/range refusal: `corpus/reference/reject/reducta/reducta-lockstep-unsupported.fab`.

  ```fab
  fn total(tensor<signed, [4]> a, tensor<signed, [4]> b) → signed {
      return reduce via sum from a with b let x with y { return x * y }
  }
  ```
- **Nested and lockstep range walks** — `for range a ‥ b, range c ‥ d let i, j` opens a loop inward at each comma; `i` is outermost and `j` innermost. The same comma rule applies when a range and a `from` clause are mixed. `with` joins lockstep sources within one clause for both `from` (`for from a with b let x with y`) and range/implied-range clauses (`for range 0 ‥ 3 with exclusive 3 let i with j`, requiring equal lengths). Range walks visit the same product coordinates as the nested loops they spell, but the AST is clause-grouped. Reductions stay explicit (`reduce via sum` and its sibling operators). Authority: `corpus/reference/keyword/itera/range-product-n2.fab`, `range-product-n3.fab`, `corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab`.
- Sum/reduce over an axis → `reduce via sum from` (la `reducta via summa ex`).
  A body returns one term per element:
  `reduce via sum from a at [i] let s { return s }`
  (exemplar `corpus/reference/concept/summa/summa-en-no-thread.fab`); `thread lane` selects
  the distributed kernel-plan path inside a kernel entry. Never hand-accumulate.
  Zero-start ranges sugar the source: `reduce via sum inclusive 4` is
  `from 0 … 4` and `reduce via sum exclusive n` is `from 0 ‥ n` for positive n. Unlike explicit two-bound ranges, implied-zero ranges never descend: negative bounds and `exclusive 0` produce empty reductions, while `inclusive 0` visits 0 once. Empty `reduce via` reductions yield the operator identity, or `none` for `max`/`min`/`first`
  (`corpus/reference/concept/reducta-range-sugar-en/`). The glyph heads
  `∑ ∏ ∀ ∃` spell `reduce via sum/product/all/any`, `∴ expr` writes the compact
  body (`∑ from xs let x ∴ 2 * x`), and repeatable `if` guards after the binders
  let a false element contribute the operator identity
  (`corpus/reference/concept/reducta-glyph-en/`).
- Sequential state fold with early stop → carried-state `reduce <head> carry <init> as <carry> [let <bindings>] { … }`
  (la `reducta <head> fer <init> ut <carry> [sit <bindings>] { … }`). Prefer it
  over a `mut` accumulator plus `for` loop whenever a pure fold carries state
  across elements, lockstep sources, or comma-nested heads and may stop early:
  `return next` accepts the next state, `return carry` keeps the incoming state
  unchanged, `return null` advances a nullable state to `none`, and `stop`
  (la `siste`) exits immediately with the last accepted state (discarding any
  unreturned candidate). Every path must end in `return <value>` or `stop`;
  empty sources yield `<init>`; faults (`throw` / failable calls) propagate to
  the enclosing handler with no final state; host effects and writes outside
  the body's own locals are refused. For per-step host logging, wrap a step or
  `reduce` inside a `for` loop instead of putting effects in the carried body.
  Exempla: `corpus/reference/concept/reducta-carry-*-{en,la}/`.
- Minimum/maximum over a shaped tensor → `reduce via min from` / `reduce via
  max from` (la `reducta via minima` / `reducta via maxima`). The
  canonical form is bodiless — `reduce via max from values` on a statically
  non-empty `tf32[4]` is a plain `f32`
  (`corpus/reference/concept/summa/extrema-no-coalesce.fab`). An expression operand
  stays parenthesized: `reduce via max from (row ⊙ scale)`. A reduction
  body can use `at [...]` coordinates. Empty-possible shapes return `T ∪ none`;
  `coalesce v` after the finished reduction gives a plain value, and `v` is used
  only when the source is empty: it never seeds the fold
  (`corpus/behavior/reduction/coalesce-after-a-maximum-fills-only-an-empty-source/`).
  The reduction owns no fallback slot; `coalesce` is the ordinary operator on its
  result (ruling 2026-11-12): `reduce via max from xs coalesce v`. The source is
  tight (ruling 2026-11-16): one operand, a parenthesized expression or a written
  range, so `reduce via sum from xs + 1` is `(reduce via sum from xs) + 1`. Over a
  provably non-empty source the result is plain,
  so `coalesce` there is refused as on any plain value
  (`corpus/reference/reject/reducta-coalesce-en/`).
- Best index over a list → use the twin method instead of a hand-rolled scan.
  Library code now calls the twin directly (`logits.argmax() coalesce 0`);
  the scan it replaced looked like this:

  **Before — hand-rolled `_max_index` loop:**

  ```fab
  fn _max_index(list<f32> xs) → signed {
      mut signed best ← 0
      mut f32 best_val ← xs.get(0) coalesce 0.0 ∷ f32
      for range 1 ‥ xs.length() let i {
          let f32 v ← xs.get(i) coalesce 0.0 ∷ f32
          if v ≻ best_val {
              best_val ← v
              best ← i
          }
      }
      return best
  }
  ```

  **After — dedicated best-index method:**

  ```fab
  fn best_index(list<f32> xs) → signed {
      return xs.argmax() coalesce 0
  }
  ```

  `argmax()` and `argmin()` share the first-index tie law: among equal
  winners the least index wins. The same law is the parallel-combine law:
  partials pair as `(value desc, index asc)`, so sequential scan and
  tree-combine agree. An empty source yields the null (`signed ∪ none`), so
  compose `coalesce` (la `vel`) at the call site; never use a `−1` sentinel.
  NaN behavior is aligned with `reduce via max from`'s implemented fold: NaN
  never wins while a number participates, and an all-NaN source keeps index 0.
  `argmin()` mirrors `argmax()` for the least value.
- Empty-source fallback for a max → `reduce via max from xs at [i] coalesce -∞`.
  Use `-∞`, not `0.0`, when the result feeds a further max: `max(x, -∞) = x`. The
  fallback is used only for an empty source either way. For float classification,
  use `x.finite()`, `x.infinite()`, or `x.nan()`.
- Dot/matmul/outer/elementwise → the tensor glyphs (`⋅` `⊗` `⊙` `⊘` `×`, see the
  table above). Never hand-compose nested loops for these — including in
  device bodies, where the glyphs lower through plan recipes.

### Error-conversion seams: delete administrative wrappers

Each direct source-to-destination mapping is one named standalone conversion
function enrolled in the shared table. At an administrative boundary, declare
the conversion function and propagate the failable call; do not repeat the
same reconstruction in every wrapper. (A union is pure fields plus variants.)

**Bad — wrapper family that replays the boundary mapping:**

```fab
union WireError {
    @ shared
    string message

    Invalid
}

union BoundaryError {
    @ shared
    string message

    WireFailure { WireError inner }
}

fn read_wire() → string ⇥ WireError {
    throw variant Invalid { message ← "wire rejected" }
}

fn inspect_before() → string ⇥ BoundaryError {
    do {
        return read_wire()
    }
    catch err {
        throw variant WireFailure { message ← err.message, inner ← err }
    }
}
```

**Good — one declared conversion function plus direct propagation:**

```fab
union WireError {
    @ shared
    string message

    Invalid
}

union BoundaryError {
    @ shared
    string message

    WireFailure { WireError inner }
}

@ conversion
fn from_wire_error(WireError err) → BoundaryError {
    return variant WireFailure { message ← err.message, inner ← err }
}

fn read_wire() → string ⇥ WireError {
    throw variant Invalid { message ← "wire rejected" }
}

fn inspect_after() → string ⇥ BoundaryError {
    return read_wire()
}
```

The function's whole-source parameter binds the source value; name it `err` as
the cross-locale teaching spelling (`self` in `en` / `ego` in `la` is the method
receiver keyword, which participates in value-binding shadowing when explicitly
bound — warning `W0038` inside a method — and reports `E0615` when referenced
unbound outside a method).

This rule is only for administrative alias/re-export boundaries. At a trust
boundary, keep an explicit `match err` in the conversion-function body and
account for the source variants deliberately. The lookup is direct and
fail-closed: a missing pair reports `E1136`, never
an auto-composed chain. Review severity: `canon-violation` of the
error-conversion boundary rule in `operators.md`. One row per concrete pair; duplicates report both
spans, builtin rows cannot be shadowed, the declaring module must own an end
of the pair, and the body is a pure re-presentation. The live pair is
exercised by `native/norma/exempla/error-conversio/` (`faber check` on the directory).

## Container walks preserve the bound

`for exclusive rows` is the wrong construct when `rows` was re-derived from the
extent of the bounded or shaped container that the body then indexes. This is
a **LOST STATIC FACT**, not a style preference: the range form severs the loop
from the thing it iterates. The stride math is mechanically
unverifiable, and an out-of-bounds access stays writable when `get(...) coalesce …`
turns a failed lookup into a fallback value.

The anti-pattern has this shape (a hand-built extent plus stride indexing).
This review finding is specifically for range bounds that re-derive a container
extent and manually index that same container; genuinely count-like ranges stay
correct. This is a `canon-violation`: the lost static fact also blocks
compile-time unrolling (unrolling refuses non-literal extents rather than
guessing).

**Bad — re-derived extent plus stride indexing:**

```fab
fn sum_bad(list<f32> data, list<signed> shape) → f32 {
    let signed rows ← shape.get(0) coalesce 1
    let signed cols ← shape.get(1) coalesce 1
    mut f32 total ← 0.0
    for exclusive rows let i {
        for exclusive cols let j {
            total ← total + (data.get(i * cols + j) coalesce 0.0 ∷ f32)
        }
    }
    return total
}
```

**Good — walk the container and keep any condition in the body:**

```fab
import from "norma:console"

fn walk_good(matrix<f32, [2, 3]> grid) → void {
    for from grid at [r, c] let cell {
        if r ≼ c {
            console.out ⇇ "§ § §\n"(r, c, cell)
        }
    }
}
```

The good form keeps the container, its extent, and its coordinates in one
construct. `corpus/reference/keyword/itera/apud-rank2-matrix.fab` is the
rank-2 walk authority, and `corpus/reference/keyword/itera/apud-index-causal.fab`
spells out that the condition belongs in the body and the loop walks the full
grid. `corpus/reference/reject/itera/apud-decline.fab` records the matching
fail-closed boundaries: the `at` coordinate count must equal the iterable rank
(`E0910`, which also rejects a ragged `list<list<T>>`
walked with two coordinates), a `set` (la `copia`) has no index to name
(`E0914`), and generic dimensions decline at MIR
when they are not concrete at lowering.

This rule is specifically for range bounds that re-derive a container extent
and then manually index that same container. `for range` remains correct for a
genuinely count-like loop — repeat N times, protocol steps, or a numeric
sequence with no container being walked. LLM training priors push toward the
range-plus-index form because most languages lack this container iteration; in
Faber, the container walk **is** the default. When several index-aligned lists
walk together, the same rule reaches the lockstep series
(`for from a with b let x with y`) instead of a shared counter.

Mechanical enforcement is partial: a literal
index past a static bound is `E1167` at check
time, and a dynamic index past a bounded or exact-shape receiver is a hard
runtime error. Re-deriving an extent and indexing by arithmetic is still a
cultural rule, not a checked one.

A hand-rolled counter loop, manual accumulator, or guarded full-tensor scan in
place of one of these is non-idiomatic.

- Host exemplars: `corpus/reference/operator-group/middle-dot/glyph-matmul.fab`, `corpus/reference/operator-group/circled-times/glyph-outer.fab`,
  `corpus/reference/operator-group/circled-dot/glyph-elementwise.fab`, `corpus/reference/operator-group/circled-divide/glyph-hadamard-divide.fab`, `corpus/reference/operator-group/transpose/glyph-transpose.fab`
  (rank-dispatch WHY notes and expected outputs).
- **Device form**: glyph operators are legal in `kernel` (la `nucleum`) bodies
  and lower through the plan recipes — `out ⇇ a ⋅ b` (a kernel `mut` tensor param is a device buffer, so `←` there is `E1561`) is the glyph spelling of
  the tiled matmul recipe
  (likewise `⊗` `⊙` `×` and `⊺`). Kernel bodies are checked at
  `faber check` time for the host-free subset with dedicated kernel-legality
  diagnostics (`corpus/reference/reject/nucleum/legality-reject.fab`). Tensor/matrix iteration
  coordinates in a kernel use `i32`; host iteration coordinates remain `signed`
  (AIR retains its constant-extent narrowing). Kernel reduction coordinates,
  `count` results and `argmax`/`argmin` coordinates use the same `i32` carrier
  (including tuple, optional and grouped results); host reductions keep `signed`. Kernel launch requirements
  prove the coordinate extent and exact index arithmetic fit; an unproven
  tensor access still carries its runtime bounds guard and `W0053`. A kernel may call
  kernels, and a private kernel is not callable from host code. A kernel or
  thread-lane body may also call a same-module ordinary `fn` whose body the
  compiler verifies device-legal: it composes inline under the calling entry's
  tier and stays callable on the host
  (`corpus/reference/kernel/device-legal-helper.fab`); a helper that needs the
  host is refused at the device call with `E0677`, and a
  `fn` from another module is not inlined. The performance-warning
  family (`W0053` unproven kernel indices, `W0061` host reads inside `do batch`, and
  `W0062` guarded narrowing annotations) is scoped to device-intent bodies: kernels and
  `do device` / `do batch` regions; it is silent in ordinary host code. A `do batch` block
  that reads a tensor an earlier launch in the same block wrote synchronizes before the
  block exit; move the read after the block or pass the tensor on to the next kernel. Device execution is a
  product surface with target-specific admission: `faber run --device cpu --threads N <package>` runs kernels on CPU workers (`[device] threads` is the default; `--device interpreter` is sequential); Metal and CUDA are explicit device choices, not a promise that every operation is supported. `--partitions N` selects logical partitions on CPU or Metal and can span healthy CUDA GPUs (CUDA memory is still replicated). `faber check --device cpu|metal|cuda <package>` builds the device image without running it and reports informational `I0001`–`I0007` advice. Parallelism and performance guidance (including host `for … thread lane` / `thread group`, lane kernels, and current index-check behavior) is collected in [`performance.md`](performance.md). Prefer a corpus exemplar over a claim about execution.
  Kernel values may use `i64`, `u64`, `wrapping<u64>`, `saturating<u64>` and `d64` (support is per target, Metal carries them; decimal stores round half-even to eight fractional digits). `f64` is legal too, including inferred 32- and 64-bit integer `÷` results. The CPU device and CUDA carry native binary64; Metal and WGSL refuse it, and AMD refuses it pending a verified native path. There is no silent narrowing or float-format emulation, and explicit `f32` destinations keep their rounding rules. Run `corpus/reference/kernel/f64-cpu/f64-cpu.fab` with `--device cpu` (optionally `--threads N --partitions P`) and compare with `--device interpreter` (source builds with `--features interpreter`). Omitting `--device` defaults explicitly to `cpu`; GPU backends (`metal`, `cuda`, `amd`) are explicit opt-ins. `return thread` ends the current lane (no value; also from a nested loop), plain `return` cannot leave a lane, and a correctly placed lane return is refused as `E1037` until lowering supports it. `do batch { … } catch err { … }` (la `fac gregatim`; legacy `do all` stays accepted in the same modifier slot) defers kernel fault delivery to the block exit; `do device { … } catch err { … }` also checks the block as a device-resident region (host effects, allocations and control flow reading device values are refused by name) and lowers like `do batch`.
- GEMV is the rank-1 case: `(N,K) ⋅ (K,) → (N,)` reads naturally as
  `output ← weights ⋅ input`.

## Highlight layer: constructs beyond the core scan

This section is intentionally selective. It points at features that are easy
to miss in a scan of the core declarations or that have an active library
consumer. The grammar and corpus remain the authorities; these are authoring
reminders, not a second EBNF.

### Shared fields on tagged unions (`@ shared`, la `@ commune`)

- **What:** A shared-field region on a tagged union declares one field carried
  by every variant, so a union value can use direct member access such as
  `e.message`.
- **Why:** It avoids a handwritten match wrapper for a field that is present on
  every error shape. Variant arms still bind it, shared fields first:
  `case ElementMismatch let message, expected, actual { … }`.
- **Exemplar:** `corpus/reference/annotation/commune/commune.fab` (`locale = "en"`) uses
  `@ shared` on `ShapeError.message`, matches it in `case` arms, and reads
  `e.message` directly.
- **Wrong form:** Do not redeclare the shared field inside a variant, and do not
  put the annotation on an ordinary genus field (`E1463`). The current parser rejects
  the redeclaration with `E1670`.

**Bad — repeated match wrapper:**

```text
fn message(ShapeError e) → string {
    match e {
        case Incompatible let message { return message }
        case ElementMismatch let message, expected, actual { return message }
    }
}

return message(error)
```

**Good — direct shared-field member:**

```text
return error.message
```

### Generic class and call-site application

- **What:** A generic class puts its type parameter in fields and methods, then
  applies that parameter in a type such as `Box<tf32[4]>`; explicit function
  call-site arguments use the same angle-bracket slot, such as
  `identitas<string>("creata")`.
- **Why:** The declaration and the application are separate surfaces. A class
  scan can show `<T>` without making it obvious where a concrete type or a
  compile-time size is supplied.
- **Exemplar:** `native/norma/src/deque.fab` is a live `class Deque<T>` with `T` fields
  and methods; `corpus/reference/concept/generic-call-type-args/generic-call-type-args.fab` checks an
  explicit call-site type argument. The compact checked probe for the same
  shape is `class Box<T>` with `Box<tf32[4]>`.
- **Wrong form:** `tf32` is a shape-bearing tensor sugar, not a scalar. A bare
  `Box<tf32>` is rejected in the current check (`E0877`), so give a
  shape witness such as `Box<tf32[4]>`. `size` (la `magnitudo`) parameters
  follow the type parameters (`<T, size N>`, `max_dynamic<size Figura>` in
  `corpus/reference/concept/summa/max-min.fab`); an applied natural-number argument is a
  capacity fact, not a width marker. A call passes an explicit size behind
  the same word, as `axis` is passed: `mk<signed, size 4>(xs)`,
  `tensor.construct<signed, size [4]>(xs)`; a bare natural there is
  `E1570`.

### Kernel composition mode and manifest-bound graphics stages

- **Mode:** `kernel` heads dispatchable entries and `fn` shared helpers.
- **Retired mode:** `fragment` on a kernel declaration or legacy kernel annotation is refused with `E0350` (`PARSE018:nucleum_fragment_mode_retired`).
- **Graphics stages:** They are not compiler built-ins and inject no stage names.
  A library declares `@ annotation { target = fn } class Vertex { }`,
  `@ annotation { target = fn } class Fragment { }`, and
  `@ annotation { target = field } class Position { }` (la `@ annotatio`), then
  binds them in its target manifest `[annotations]` table. Stage functions take
  typed parameters and return their output (a vertex stage returns a record
  whose `@ Position` field carries the clip position; fragment parameters match
  vertex output fields by name). A standalone `@ vertex` or `@ fragment` without
  a contract is `E1451`; applying a `target = fn`
  contract to a class field is `E1443`.
- **Why:** Keeping graphics stages on library annotation contracts keeps stage
  grammar in the target backend rather than the core language.
- **Exemplar:** See `@ annotation` contract handling in `crates/radix-semantic` and target manifest `[annotations]` bindings in `crates/radix-program`.
- **Wrong form:** Do not use unbound `@ vertex` or `@ fragment`, rely on injected
  stage locals, or attach a `target = fn` contract to a class field. The existing
  tensor glyph and sum/thread guidance above still governs device arithmetic;
  this section does not replace it.

### Tagged-union construction and case binding

- **What:** Construct a payload variant with `variant Tag { field ← value }`
  and bind that payload in a match arm with `case Tag let field { … }`.
- **Why:** The `variant` marker distinguishes tagged-union construction from
  genus construction, JSON, and an anonymous object; the case binder exposes
  payload fields without a second unpacking helper.
- **Exemplar:** `corpus/reference/operator-group/cup/unio.fab` checks `variant Numerus { v ← 7 } ∷ Forma`
  and `case Numerus let v { … }` under `match`; the shared-field form is also exercised by
  `corpus/reference/annotation/commune/commune.fab`. A `union` with several payload variants separates them
  with commas.
- **Wrong form:** Do not write `Type { … }` when the target is a tagged variant,
  and do not treat `∪` as a set operator. `∪` in a type alias is an inline value
  union; the declared `union` (la `discretio`) is the tagged form.

### Recoverable `require` (la `requirit`)

- **What:** `require condition throw error` (la `requirit … iace …`)
  enters the function's declared `⇥ E` channel when the condition is false.
- **Why:** It is the recoverable twin of `assert` (la `adfirma`): the caller can
  catch or propagate the typed error instead of taking the fatal path. This
  is a real library idiom.
- **Exemplar:** `corpus/reference/keyword/requirit/requirit.fab` checks the success path, the
  catchable false path, and the required `⇥ GuardError` declaration.
- **Wrong form:** Do not use `require` in a function with no alternate exit,
  and do not substitute fatal `assert` when the API promises recovery.

### Reject (la `reice`)

- **What:** `reject condition throw error` (la `reice … iace …`) enters
  the function's declared `⇥ E` channel when the condition is **true** — the
  boolean opposite of `require`; `require ¬(p) throw e` is spelled
  `reject p throw e`.
- **Why:** It removes hand-rolled negation at guard sites; compound
  `require ¬A or B` forms become `reject (A and ¬(B))` by De Morgan.
- **Exemplar:** `corpus/reference/keyword/reice/reice.fab`.
- **Wrong form:** Do not read `reject` as `require` — it fails when the
  condition holds; and like `require`/`throw`, it is a compile error in a
  `⇥`-less function.

### Labeled tuple values (`tuple`, la `iuncta`)

- **What:** A tuple may label type slots (`tuple<gx: string, gw: signed>`),
  construct positionally, and read a labeled member (`pair.gx`) or a literal
  position (`pair[0]`).
- **Why:** Labels make multi-value API results readable without changing tuple
  identity or giving up positional access.
- **Exemplar:** `corpus/reference/keyword/iuncta/labeled-elements.fab` checks labels,
  construction, holes, by-label destructuring, rest binding, and identity
  erasure.
- **Wrong form:** Do not use `.0`, label a non-`tuple` type argument, or put
  the union hole `∪` in an element slot. Use a binary cup inside the slot when
  the element itself is a union.

### Precision-tagged instants (`instant`, la `instans`)

- **What:** `instant`, `instant<ms>`, `instant<us>`, and `instant<ns>` are the
  absolute-time carrier and its precision contract in the English surface.
- **Why:** Precision is part of the conversion contract: use `↦` to parse,
  narrow, widen, or emit the wire form, and keep sub-second equality explicit.
- **Exemplar:** `corpus/reference/keyword/instans/instans.fab` checks wall-clock precision,
  offset normalization, TOML provenance, and cross-precision conversion; the
  Norma `time`, `toml`, and `value` modules consume the same carrier.
- **Wrong form:** Do not use `∷` for datetime parsing or treat `instant<ms>`
  as a formatting alias. Static ascription and runtime conversion are distinct.

### Annotation locale sealing

- **What:** The canonical device declaration is `kernel name(...) { … }` (la
  `nucleum name(...) { … }`). Its head and mode words follow the file's reader
  locale. Annotation spellings are locale-selected too: the accepted legacy
  device annotation in an English file is `@ kernel`, not `@ nucleum` (la).
- **Why:** An annotation from another pack must fail closed instead of silently
  becoming a different compiler role. The current binary reports
  `E0355` for the mixed English form.
- **Exemplar:** English device sources such as
  `corpus/reference/kernel/vector/kernel.fab` still use accepted legacy `@ kernel` annotations
  (a la package spells that annotation `@ nucleum`); `references/locales.md`
  records the locale-diagnosis route.
- **Kernel tiers:** `kernel name(...) { … }` is the default tier: checked indexing and IEEE-correct float math (FMA contraction, reordered reductions and bounded library approximations allowed). `kernel name(...) relaxed { … }` permits approximate division and square root, fast transcendentals, denormal flushing and float reassociation. `kernel name(...) unsafe { … }` includes `relaxed` and may remove unproven index checks (out-of-range is then undefined). Source-written checks stay; integer and decimal results stay exact. la `nucleum name(...) laxus` / `nucleum name(...) intutus`; tier words follow the file's locale. Legacy `@ kernel relaxed` / `@ kernel unsafe` annotations before `fn` remain accepted in Edition Balbus. `faber run --safe`, `faber build --safe` or `[device] safe = true` lowers every kernel to the default tier and never raises one. Both Metal and CUDA select math from the tier, and CUDA GPU lowering honors `unsafe` by omitting unproven index guards (CUDA's default-tier transcendental expansions meet documented error bounds rather than a correctly-rounded guarantee, so `--safe` does not promise exact transcendentals; `corpus/reference/annotation/nucleum/tier.fab`, `tier-la.fab`, still using legacy annotations).
- **Wrong form:** Do not copy `@ nucleum` (la) into an `en` file, or mix `@ shared`
  with a locale's other annotation spellings. Resolve the pack before judging
  an annotation; see `references/locales.md`.

The tensor glyph table and the iteration/reduction section immediately above
are existing highlights, not grammar to repeat here. Keep their cross-links
when adding a library-specific example.

# Canonical review pass

This reference also owns the review pass over existing `.fab` source, used by
`faber-idiom-review` and by any review of a package, exemplum, library or
application. The pattern library in `patterns.md` grows with every review.
The pass is prescriptive: it says which patterns to follow and which to avoid,
and usage frequency alone is never why a pattern is preferred.

## Say the shape, not the accumulator

Language models have seen far more C and Python softmax, RoPE, matmul, and
stride-walk code, written without language-level tensor or collection
constructs, than Faber. That habit produces accumulator variables,
counter-guarded loops, guarded-iteration and range-loop pairs, nested counter walks, and folds
through a hand-managed binding, because those languages have no streamlined
forms. It is the wrong habit for Faber.
Faber puts the fold into the expression itself:
`reduce via sum from t at [i] let s { return term }` (the distributed
`thread lane` clause is admitted only inside a kernel entry;
`corpus/reference/concept/summa/summa-en.fab`).
`for exclusive m, exclusive n let i, j` nests two loops in one definition:
the comma opens the next loop inward, so `i` is outer and `j` inner. For a
zero-start single loop, prefer `for exclusive n` or `for inclusive n` over
writing the explicit zero endpoint. All ranges are strictly ascending intervals (empty when inverted); use `for reverse a ‥ b` / `for reverse a … b` (la `itera retro`) to walk an interval downward. Aligned
lists use lockstep `for from a with b let x with y`. It folds through closure
intrinsics, whose parameters are typed: `nums.reduce(fn (signed acc, signed x) ∴ acc + x, 0)`.
Prefer the construct that states the operation's shape instead of reproducing
its imperative scaffolding.

| Hand-rolled habit | Faber construct |
| --- | --- |
| counter-guarded / managed counter walks | nested `for range` clauses (the first is outermost); aligned collections use lockstep `for from a with b let x with y` (`corpus/reference/keyword/itera/lockstep-n2.fab`) |
| accumulator variable + loop | `.reduce(fn (signed acc, signed x) ∴ expr, init)` — no managed binding; closure parameters are typed |
| transform loop building a new list | `.map(fn (signed x) ∴ expr)` |
| predicate loop with appends | `.filter(fn (signed x) ∴ pred)` |
| tensor reduction loops | `reduce via sum from t at [i] let s { return s }`, `reduce via max from scores at [i, j]` (one `at` name per axis) |
| best-index scan loops | `.argmax() coalesce 0` / `.argmin() coalesce 0` twins (`signed ∪ none`; empty yields null) |

**Convert or record.** Hunt these families in existing source and convert
when a covering construct exists. If no construct covers the site, leave the
implementation in place with an in-code reason. Do not invent semantics or
force a conversion merely to remove a loop.

The mechanism is compiler lowering, not aesthetic compression. Language-level
constructs carry their shape into MIR (the compiler's mid-level intermediate representation) and per-target kernel plans; for
example, tensor `⋅` is a `CollectionKernelPlan::TiledMatMul` in `radix-kir-lower`
(`crates/radix-kir-lower/src/kernel_plan/`). A hand-rolled loop freezes one
imperative shape and cannot reach those recipes, so the compiler can optimize
the language construct for the target better than the hand can. A library may
mark the sites it deliberately keeps with `# legacy-L2:` / `# legacy-L3:`
comments stating the reason; those are recorded, not findings.

## Scope

- Input: existing `.fab` source — packages, exempla, library source, applications.
- Output: findings naming the non-idiomatic pattern, the preferred form, and
  the evidence behind it — plus a library note: patterns worth adding to the pattern library.
- Not this skill: grammar/type errors (compile findings), writing new code from
  scratch (the `faber` skill), compiler-source presentation (the `faberlang` skill, `../faberlang/SKILL.md`).

## What counts as canonical

Evidence ladder, strongest first:

1. **Documented rules** — the **Hard Rules** section of the parent skill (`SKILL.md`) and `idioms.md`.
2. **Corpus and library exemplars** — `corpus/` (find a term by its
   frontmatter `explains`) plus named library files cited per entry
   (`native/norma/src/…`).
3. **Library entries** — `patterns.md`, each with a severity and an
   `Evidence:` line.

A suspicion backed by none of these is an `observation`, never an asserted
finding. The live tree always wins over this library.

## Review procedure

1. **Locale first.** Resolve the code locale (CLI `--locale`, `+++`
   frontmatter, `faber.toml`, pack data) exactly as the `faber` skill requires. Never
   flag a spelling as non-idiomatic before locale resolution — surface
   spellings are pack facts, not style.
2. **Separate law from style.** Run `faber check <path>` on the target (from
   the repo root: `cargo run -p faber -- check <path>`; the default output carries the
   message and help; `--no-diagnostics` gives the compact form). Compile errors are reported separately as compile findings. Common mainstream forms that do not match Faber's rules include `static` module/class declarations, `var` or run-time `const` bindings, `?:` conditionals, `T ∪ null`, and `T?`; use the parent skill's current forms and diagnostics. Violations of the parent skill's hard rules that still compile (banned or invented forms)
   stay in scope.
3. **Mechanical pass.** Walk every entry in `patterns.md` against
   the target. Every entry is asserted at its stated severity.
4. **Ground novel suspects.** For a construct not covered by the library, look
   the term up by frontmatter `explains` in `corpus/`, read the nearby exemplar, and
   compare. Flag `non-preferred` only with a corpus citation; otherwise record
   an `observation`.
5. **Report.** For each finding: severity, `path:line`, offending snippet,
   preferred form rendered in the file's locale surface, and evidence (rule
   citation or exemplar path). Close with the library note.

## Severities

- `canon-violation` — violates a documented rule the compiler still accepts
  (banned or invented forms in library
  source, …). A form the compiler rejects is a compile finding, not
  a `canon-violation`.
- `non-preferred` — legal, but a documented preference or corpus-dominant form
  was not taken (block guard instead of the one-statement `then return`,
  Allman braces, a leading `_` on a private helper — `W0049`, …).
- `observation` — suspected non-idiom with no backing yet; stated as a
  question and queued for the pattern library.
- `preferred` — used only on library entries that document an endorsed form
  (for example the `⊺` glyph); a review reports the non-endorsed twin as
  `non-preferred`, never `preferred`.

## Construct-choice pairs

`idioms.md` (Semantic Tone) owns the distinctions — `match`
(la `discerne`) vs `switch` (la `elige`), `enum` (la `ordo`) vs `union` (la
`discretio`), `ref` / `mut` / `from` (la `de` / `varia` / `ex`), `let` / `mut` /
`ref` / `const` (la `sit` / `varia` / `de` / `fixum`), and `async` /
`generator` / `stream` (la `fiet` / `fiunt` / `flumen`). When a review finds the wrong member of a pair in
use, add the concrete code pair to the library rather than restating
the tone list here. Two pairs the compiler now enforces or hints at:

- `match` (la `discerne`) discriminates closed sets only — unions, enums, variant
  types. Literal and range dispatch is `switch` (la `elige`) or an `if` test; the
  pack help for `E0869` says "test values
  with `elige`".
- Module constants are `const T X = e` with `=` (compile-time value; a module-level `let`/`mut` binding there is `E1642`). A failable `↦` is covered by `⊥ default`, a local handler, or an enclosing `⇥ string` (`main` is exempt and traps): `E1138` otherwise.

## Growing the library

After each review, update `patterns.md`:

- **Add** an entry when a pattern recurs, a maintainer confirms a taste, or a
  documented rule backs it. One-off suspicions stay out.
- **Prescriptions, not inventories** — an entry carries the preferred form,
  the anti form, and its evidence. Usage counts and survey tables do not
  belong in this skill.
- **Entry shape**: `id`, one-line claim, severity, `Evidence:` line, bad/good
  pair, optional scope. The evidence names only things a reader can check in
  this repository: a diagnostic code, a `corpus/` file, `grammar/sources/source.fg`, or a
  plain sentence of reasoning.
- **Retire or fix** entries the live tree contradicts — verify cited exemplar
  paths still exist and still show the good form. Never keep a pattern the
  corpus rejects.
- **Do not add**: grammar facts (owned by `grammar/sources/source.fg`), locale surface
  differences (pack facts, not style), or rule prose already owned by parent
  references (add only the new code pair).

Keep library edits in a separate commit from any code under review.

## Fast checks

- Locale resolved before any finding?
- Compile findings separated from style findings?
- Every finding cites a rule or a live corpus path?
- Preferred forms rendered in the file's locale surface?
- Library updated for genuinely new recurring patterns — and left alone for
  one-offs?
