---
name: faber
description: "Write, check, and run Faber source with the installed toolchain."
---

# Writing Faber

Use the installed compiler as the authority for its own language version.
Write a `.fab` file, then run `faber check program.fab` before building or
running it. Use `faber explain E####` to understand a diagnostic; do not guess
past an error. `faber check --help`, `faber run --help`, and `faber --help`
show the available options.

```fab
import from "norma:console" let console

main {
    console.print("hello")
}
```

Faber has localized reader surfaces. Use one locale consistently per file:
English is the default; a Latin file declares `locale = "la"` in frontmatter.
Keywords, types and methods from different locales cannot be freely mixed.

Declarations include a type slot: `let signed n ← 1` or `let _ n ← 1` to infer
the type. `mut` declares a mutable binding. `_` is a type hole, while `?`
is a name hole that discards a value. Assignment uses `←`; `const` uses `=`.
Ranges use `‥` for an exclusive end and `…` for an inclusive end, not ASCII
periods. Optional values use `T ∪ none`, not `T?`. For an optional `x`,
`x?field` accesses safely and `x!field` asserts non-null; `if x ≢ null`
narrows `x` in the branch. `x coalesce 42` yields `x` when non-null and `42`
otherwise. This is a general expression, not just a parameter default; Latin
spells it `vel` (and uses `T ∪ nihil` / `nulla`). Do not use `??`.

Find examples shipped with this version using `faber corpus --help`, then
`faber corpus search <term>` and `faber corpus show <id>`; check the command
help for supported options. Adapt a complete example and check your result.
For an idiom review of existing source, read the review section below; check each proposed replacement with the installed compiler. The language
reference and guides are also available at https://faberlang.org/.

## Core syntax

Functions are declared at top level as `fn double(signed n) → signed { return n * 2 }`;
parameters have types and `return` carries the value. `let` is write-once,
`mut` permits assignment with `←`, and `const` uses `=`. Comments use `#`
(on their own line or after a complete statement or `{`); `//` is not a comment. Conditions use `if`, `elif`,
`else`; `for from xs let x`, `for exclusive n let i`, and `for ∞ while cond` loop.
`"§"(value)` formats a value into text. This complete example walks a map
and a list, collecting and sorting formatted rows:

```fab
import from "norma:console" let console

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
        console.print(row)
    }
}
```

## Mainstream prior → Faber

| Prior | Faber |
| --- | --- |
| `let x = 1` | `let _ x ← 1` (type slot required) |
| `fn f(name: T)` | `fn f(T name)` (type-first parameters) |
| `class C { T x }` | `class C { let T x }` (`let`/`mut`/`const` required on fields) |
| `==`, `!=` | `≡`, `≢` |
| `<`, `>`, `<=`, `>=` | `≺`, `≻`, `≼`, `≽` |
| `&&`, `||`, `!` | `and`, `or`, `¬` |
| `condition ? a : b` | `when condition then a else b` (la `ubi condition ergo a secus b`) |
| `// comment` | `# comment` (on its own line or after a complete statement or `{`) |
| `a..b` | `a ‥ b` (exclusive) or `a … b` (inclusive) |
| `T?`, `??` | `T ∪ none`, `coalesce` |
| `while c { … }` | `for ∞ while c { … }` (`while` is a `for`-head guard) |

Read `faber-types`, `faber-collections`, `faber-packages`, `faber-errors`,
`faber-norma`, `faber-kernels`, or `faber-ide` with `faber skill read <name>`
for the task at hand. `faber skill list` shows the installed menu.

## Working loop

1. Read the relevant topic skill (`faber-types`, `faber-collections`,
   `faber-packages`, `faber-errors`, `faber-norma`, `faber-kernels`, or
   `faber-ide`) and
   start writing your `.fab` files immediately.
2. Run `faber check` early and often. Read the diagnostic and run
   `faber explain <code|term|type>` only when you hit an unfamiliar error or
   method; use `faber corpus search <term>` when you need a full reference
   program.
3. Run with `faber run program.fab` or `faber test`; use `--device cpu` when
   running kernels on a CPU. `faber format program.fab` reports formatting drift
   without writing; `faber format program.fab --write` applies formatting.

For Norma standard-library modules, run `faber doc norma:<module>` directly
rather than guessing signatures. Unbounded lists need the host heap and cannot
be used inside a kernel. Inspect the result of any operation that can fail and
handle its error with `do`/`catch`, `⊥`, or a declared `⇥ E` channel.

## Common language traps

- Bindings have an explicit type slot even when inferred: use `let _ value ← 1`,
  not `let value ← 1`. `?` discards a name; it is not the inference type.
  Parameters have declared types.
- `‥` excludes its end, while `…` includes it. All ranges (`for range`,
  `for exclusive`, `for inclusive`) are ascending; use `for reverse a ‥ b` or
  `for reverse a … b` to walk downward.
- On lists and text, bracket indexing terminates on an invalid index; `.get`
  returns an optional value, and `.at` reports a bounds error on the error channel.
  Read `faber corpus show reads-three-ways` (or `faber corpus search --reject reads-three-ways`) for a complete example.
- Numeric equality and conversion are typed. When a diagnostic reports a type
  mismatch, use the compiler's explanation and a matching corpus example;
  do not assume another language's implicit conversion rules.
- For kernels, prefer shaped tensor data over host-heap collections. Device
  support can vary; `faber targets` and `faber run --help` show available
  targets and options for the installed build.

## Reviewing existing source

Review existing Faber source for clarity and idiomatic constructs, without
changing behavior. First check the source with `faber check`; use
`faber explain E####` for diagnostics. For writing guidance, run
`faber skill read faber`.

Prefer constructs that express intent: collection `map`, `filter`, and
`reduce` instead of manual accumulation when they preserve semantics; a range
or collection `for` instead of a managed counter; and tensor operations instead
of scalar loops where their shapes and behavior match. Do not force a rewrite
when effects, ordering, empty inputs, or error behavior would differ.

Find version-matched examples with `faber corpus --help` and
`faber corpus search <term>`, then inspect one with `faber corpus show <id>`.
Report each finding with its location, suggested change, and evidence. Check
any proposed replacement with the installed compiler.

## Review checklist

- Use `for exclusive n` or `for inclusive n` for a zero-start range, and
  `for from xs` for a collection walk. Aligned collections can be walked with
  `with`; nested ranges can be expressed in one loop head. Search the corpus
  for `lockstep` and inspect the example before changing a loop.
- Use `.map`, `.filter`, or `.reduce` when the operation and its ordering are
  equivalent; Faber closure parameters are typed. For tensor reductions,
  investigate `reduce via sum` or `reduce via max` and use the appropriate
  number of `at` indices. Empty-input behavior matters.
- Prefer the language's range glyphs (`‥` exclusive, `…` inclusive), explicit
  optional union (`T ∪ none`), and inference type hole (`_`) over syntax from
  another language. For conversions and fallible calls, search the corpus for
  the operation and preserve its error handling rather than assuming a cast.
- Pick one reader locale per file. Keep its keywords, types, and methods in that
  locale, including in any proposed replacement.

A style finding is not a compiler error: distinguish invalid code from a legal
but less direct form. If the more direct construct cannot preserve the original
semantics, explain the constraint rather than proposing it as a mechanical fix.

For each finding, name the source location and classify it as invalid or
non-preferred; cite an installed corpus example or compiler diagnostic and
show the smallest behavior-preserving change. Check rewritten code rather than
assuming a proposed form compiles. Do not report a hand-written loop merely
because it is a loop: a deliberate ordering, mutation, early exit, or error
boundary can make a more compact expression inappropriate.
