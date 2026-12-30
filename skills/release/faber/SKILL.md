---
name: faber
description: "Write, check, run, and review Faber source with the installed toolchain."
---

# Writing Faber

Use the installed compiler as the authority for its own language version.
Write a `.fab` file, then run `faber check program.fab` before building or
running it. Use `faber explain E####` to understand a diagnostic; do not guess
past an error. `faber check --help`, `faber run --help`, and `faber --help`
show the available options.

```fab
import from "norma:console"

main {
    console.out ⇇ "Hello, world!\n"
}
```

Faber has localized reader surfaces. Use one locale consistently per file:
English is the default; a Latin file declares `locale = "la"` in frontmatter.
Keywords, types, and methods from different locales cannot be freely mixed.

Declarations include a type slot: `let signed n ← 1` or `let _ n ← 1` to infer
the type. `mut` declares a mutable binding. `_` is a type hole, while `?` is a
name hole that discards a value. Runtime assignment uses `←`, conversion-directed
assignment uses `↤` (converts into the destination type without repeating it),
and `const` uses `=`. `pass` is both the explicit no-op statement and the unit
value literal of `void` (`flush() ⊥ pass`). Ranges use `‥` for an exclusive end
and `…` for an inclusive end, not ASCII periods. Optional values use `T ∪ none`,
not `T?`. For an optional `x`, `x?field` accesses safely and `x!field` asserts
non-null; `if x ≢ null` narrows `x` in the branch. `x coalesce 42` yields `x`
when non-null and `42` otherwise (Latin: `vel`, `T ∪ nihil` / `nulla`). Do not
use `??`.

Find examples shipped with this version using `faber corpus --help`, then
`faber corpus search <term>` and `faber corpus show <id>`. Adapt a complete
example and check your result. For an idiom review of existing source, read the
review section below; check each proposed replacement with the installed
compiler. The language reference and guides live at https://faberlang.org/.

## Console output and imports

A bare `import from "norma:console"` binds the namespace `console` implicitly
(same for any module: `import from "norma:fs"` binds `fs`; add `let name` only
to rename or `let { member }` for selective imports).

Choose the output contract deliberately:

- `console.out ⇇ "§\n"(x)` and `console.err ⇇ "§\n"(x)`: **preferred default**.
  Raw sink write (no automatic newline) that traps on write failure — requires
  no `⇥` channel, so it works directly inside infallible helper functions.
- `console.print("§"(x))`: appends `\n` and returns `void ⇥ fault.IoFault`
  (requires `⇥ fault.IoFault`, `do`/`catch`, or `⊥ pass` outside `main`).
- `console.out.sink("§\n"(x))`: raw write returning `void ⇥ fault.IoFault` when
  you want explicit broken-pipe handling.
- Bare `print x` is deprecated (`W0064`).

## Core syntax

Functions declare typed parameters and a return type: `fn double(signed n) → signed { return n * 2 }`.
Add the contextual `arena` modifier (`fn build(...) arena → T`) to run a
function or method in a pooled child arena and promote only its exit values.
Comments use `#` (on their own line or after a complete statement or `{`); `//`
is not a comment. Use `«…»` guillemets when text contains double quotes to avoid
unnecessary `\"` escapes (`W0055`). `"§"(value)` formats values into text.

Loops take optional head guards in order: `for from xs let x until stop(x) if keep(x) { … }`
(`until` breaks when true; `if` skips false iterations; `while` continues while
true). `for exclusive n let i`, `for inclusive n let i`, `for range a ‥ b let i`,
and `for reverse a ‥ b let i` walk integer spans. This complete example walks a
map and list, sorting and writing formatted rows:

```fab
import from "norma:console"

main {
    mut map<string, signed> stock ← empty
    stock["pear"] ← 3
    stock["apple"] ← 5
    stock["fig"] ← 1
    mut list<string> rows ← empty

    for from stock at [name] let count {
        rows.append("§=§"(name, count))
    }

    rows.sort()
    for from rows let row {
        console.out ⇇ "§\n"(row)
    }
}
```

## Computational spaces and typed points

Use a `space` to describe a finite domain and a `point<S>` to name one
member of `S`. Use a tensor when you need shaped storage. An axis takes an
ordered list or a bounded integer range. `with` keeps matching points and
`without` removes them.

```fab run
space Row {
    axis unsigned x ∈ [10, 20, 30, 40]
}

space Pixel = Row { without x ≡ 20 }

main {
    let point<Pixel> p ← Pixel[1]
    assert Pixel.capacity() ≡ 4
    assert Pixel.length() ≡ 3
    assert p.x ≡ 30
    assert Pixel.ordinal(p) ≡ 1
}
```

`Pixel[1]` selects the second admitted point. Its axis value is 30, its
original position is 2 and its compact ordinal is 1. In
`for from Pixel at [i] let p`, the positions `i` are 0, 2 and 3. Use
`Pixel.indices(p)` to recover the original positions from a point.

Combine spaces with product `×`, intersection `∩`, union `∪` and difference
`∖`. For a finite function space `D → C`, each member assigns one output
in `C` to every admitted input in `D`. With the three pixels above and
`space Bit { axis bool on ∈ [false, true] }`, `Pixel × Bit` has six pairs
and `Pixel → Bit` has eight complete images. The arrow groups to the right,
so `Frame → Pixel → Bit` assigns an image to each frame.

Use `faber debug spaces file.fab` to inspect counts without running the
program. Add `--numeric` to expand exact counts within the compiler's bit
budget. A symbolic count depends on unresolved sizes. A deferred predicate
means the member count is still unknown. Check the intended target before
using a mapping value or traversing the domain.

## Mainstream prior → Faber

| Prior | Faber |
| --- | --- |
| `let x = 1` | `let _ x ← 1` (type slot required) |
| `fn f(name: T)` | `fn f(T name)` (type-first parameters) |
| `class C { T x }` | `class C { let T x }` (`let`/`mut`/`const` required on fields) |
| `==`, `!=` | `≡`, `≢` |
| `<`, `>`, `<=`, `>=` | `≺`, `≻`, `≼`, `≽` |
| `&&`, `||`, `!` | `and`, `or`, `¬` |
| `condition ? a : b` | `when condition then a else b` (la `ubi … ergo … secus`) |
| `// comment` | `# comment` (own line or after complete statement or `{`) |
| `a..b`, `a..=b` | `a ‥ b` (exclusive), `a … b` (inclusive) |
| `T?`, `??` | `T ∪ none`, `coalesce` |
| `while c { … }` | `for ∞ while c { … }` (`while`/`until`/`if` are `for`-head guards) |
| `x = s as T` | `let T x ↤ s` (convert-then-store; `s ↦ T` in expressions) |
| `\"quoted\"` | `«quoted»` (`W0055`) |
| `()` unit / no-op | `pass` (`void` unit literal and no-op statement) |

Read `faber-types`, `faber-collections`, `faber-packages`, `faber-errors`,
`faber-norma`, `faber-kernels`, or `faber-ide` with `faber skill read <name>`.
`faber skill list` shows the installed menu.

## Scripts, tests, and tooling (`fsh`)

- **Run scripts directly with `fsh` (`faber shell`):** executes `.fab` or
  extensionless scripts directly on the Cranelift JIT with `#!/usr/bin/env fsh`
  on line 1 (before `+++ toml`), forwarding trailing CLI arguments verbatim to
  `process.argv()`. Use `fsh -c '<statements>'` for quick statements, `fsh -e '<program>'`
  for a complete snippet, or bare `fsh` on a TTY for the interactive paste
  sandbox.
- **Co-located tests:** place `test "name" { assert cond }` inside a
  `+++ faber test` section in the same `.fab` file and run `faber test`.
- **Format, convert, migrate:**
  - `faber format` checks drift (exit 1 on drift; `--write` applies). Styles:
    default preserve, `--common` (idiomatic middle ground), `--canonical`
    (explicit whitespace-irrelevant), `--compact` (maximum shorthand).
  - `faber convert --to <locale>` translates a complete file between reader
    locales (`--check`, `--stdout`, `--write`).
  - `faber migrate --list` / `--to-edition <ed>` applies verified upgrades.

## Performance essentials

Before benchmarking, optimizing or reporting performance, read
`faber skill read faber BENCHMARKS.md`. Choose production or research,
grade useful throughput against the theoretical hardware ceiling and
investigate results below yellow.

- **Scope scratch allocations with `arena`:** mark loop-called helpers
  `fn work(...) arena → T` so temporary records, strings, lists, and maps reset
  in a pooled child arena on return and only the returned/thrown graph is
  promoted (scalars and root-owned tensors promote with zero copies).
- **Use `unsigned` for counts, sizes, and indices:** `unsigned` expresses a
  non-negative domain invariant (never C wrapping) so the compiler elides
  negative-domain checks.
- **Avoid 3+-operator `signed` chains in hot expressions:** chaining 3+ `signed`
  arithmetic operators in one expression can widen intermediates into software
  `wide_limbs` calls. Keep hot arithmetic two-operand, narrow proven widths, or
  use `unsigned`.
- **Zero-copy text bytes & packed bytes:** borrow UTF-8 storage in O(1) with
  `s.bytes()` (`ref list<b8>`); store byte buffers in `list<b8>` (1 B/element
  packed storage); join string lists with `pieces.join(sep)` rather than loop `+`.
- **Choose the right backend & measure cleanly:** `clif` / `clif-jit` is the
  fast default for development, `faber run`, `faber test`, and `fsh`. For
  maximum native throughput (~2–3.8× faster than `clif`), build with
  `faber build -t llvm` and `[target.llvm] opt = "O3"` in `faber.toml`; use
  `-t isa` for fast zero-LLVM native builds. Audit static runtime cost classes
  with `faber cost <path>`, inspect generated code with
  `faber emit -t lir|llvm|isa|rust`, and pass `--no-ir-cache` for clean cold
  compile timings (`faber cache status|clean|gc|doctor` manages the default-on
  local IR cache).

## Working loop

1. Read the relevant topic skill (`faber-types`, `faber-collections`,
   `faber-packages`, `faber-errors`, `faber-norma`, `faber-kernels`, or
   `faber-ide`) and start writing `.fab` files immediately.
2. Run `faber check` early and often. Read diagnostics and run
   `faber explain <code|term|type>` on unfamiliar codes or methods; use
   `faber corpus search <term>` when you need a complete reference program.
3. Run with `faber run program.fab`, `fsh script.fab`, or `faber test`.
   Kernels default to `--device cpu` when `--device` is omitted; explicit GPU
   selections (`metal`, `cuda`, `amd`) never silently fall back.

For Norma standard-library modules, run `faber doc norma:<module>` rather than
guessing signatures. Unbounded lists live on the host heap and cannot be used
inside a kernel. Handle every failable call (`⇥ E`) with `do`/`catch`, `⊥`, or
a declared `⇥ E` channel.

## Common language traps and active lints

- Bindings require a type slot even when inferred: `let _ value ← 1`, not
  `let value ← 1`. `?` discards a name; it is not an inference type.
- `‥` excludes its end, `…` includes it. All two-bound ranges (`for range`,
  `for exclusive`, `for inclusive`) are strictly ascending and empty when
  inverted; use `for reverse a ‥ b` or `for reverse a … b` to walk downward.
- On lists and text, `xs[i]` traps out of range, `.get(i)` returns `T ∪ none`,
  and `.at(i)` reports on the error channel (`IndexFault`/`MapFault`). Read
  `faber corpus show reads-three-ways` for a complete example.
- Key warnings to keep clean: `W0039` (unbounded `string` scalar index walks
  UTF-8 and traps on non-ASCII; use `for from`, `string[N]`, or `s.bytes()`),
  `W0046` (nesting-weighted cognitive complexity, default budget 12), `W0055`
  (use `«…»` instead of `\"`), `W0070` (file-header comment <= 10 lines),
  `W0071` (put license headers in `+++ license`), `W0072` (replace unit-step
  `for ∞` counter loops with `for range`/`exclusive`), `W0073` (use `∈`/`∉`
  membership instead of repeated `≡`/`≢` chains).
- Numeric equality and conversion are typed; never assume implicit casts.
- For kernels, prefer shaped tensors over host collections; `faber targets`
  and `faber run --help` show available targets and device flags.

## Reviewing existing source

Review existing Faber source for clarity and idiomatic constructs without
changing behavior. First check the source with `faber check`; use
`faber explain E####` for diagnostics. For writing guidance, run
`faber skill read faber`; for the full idiom guide, run
`faber skill read faber IDIOMS.md`.

Prefer constructs that express intent: collection `map`, `filter`, and
`reduce` instead of manual accumulation when they preserve semantics; a range
or collection `for` (with `until`/`if` guards where appropriate) instead of a
managed counter; and tensor operations instead of scalar loops where their
shapes and behavior match. Do not force a rewrite when effects, ordering, empty
inputs, or error behavior would differ.

Find version-matched examples with `faber corpus --help` and
`faber corpus search <term>`, then inspect one with `faber corpus show <id>`.
Report each finding with its location, suggested change, and evidence. Check
any proposed replacement with the installed compiler.

## Review checklist

- Use `for exclusive n` or `for inclusive n` for zero-start ranges, `for reverse`
  for descending intervals, and `for from xs` for collection walks. Aligned
  collections walk together with `with`; nested ranges share one loop head.
  Search the corpus for `lockstep` before changing a loop.
- Use `.map`, `.filter`, or `.reduce` when operation and ordering match; Faber
  closure parameters are typed. For tensor reductions, use `reduce via sum` /
  `reduce via max` with matching `at` indices; mind empty-input behavior.
- Prefer range glyphs (`‥`/`…`), `T ∪ none`, `_` type holes, `↤` when the
  destination fixes the type, `console.out ⇇`, `«…»`, `pass`, and `unsigned`
  for non-negative counts/indices. Preserve error handling on failable calls.
- Pick one reader locale per file and keep keywords, types, and methods in that
  locale, including in proposed replacements.

A style finding is not a compiler error: distinguish invalid code from a legal
but less direct form. Classify each finding as invalid or non-preferred, cite
an installed corpus example or compiler diagnostic, and show the smallest
behavior-preserving change checked by the compiler. Do not flag a hand-written
loop solely for being a loop when ordering, mutation, early exit, or an error
boundary depends on it.
