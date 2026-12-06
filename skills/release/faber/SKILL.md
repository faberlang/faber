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

Declarations include a type slot: `let int n ← 1` or `let _ n ← 1` to infer
the type. `mut` declares a mutable binding. `_` is a type hole, while `?`
is a name hole that discards a value. Assignment uses `←`; `const` uses `=`.
Ranges use `‥` for an exclusive end and `…` for an inclusive end, not ASCII
periods. Optional values use `T ∪ none`, not `T?`. For an optional `x`,
`x?.field` accesses safely and `x!.field` asserts non-null; `if x ≢ null`
narrows `x` in the branch. `x coalesce 42` yields `x` when non-null and `42`
otherwise. This is a general expression, not just a parameter default; Latin
spells it `vel` (and uses `T ∪ nihil` / `nulla`). Do not use `??`.

Find examples shipped with this version using `faber corpus --help`, then
`faber corpus search <term>` and `faber corpus show <id>`; check the command
help for supported options. Adapt a complete example and check your result.
For idiomatic review, use `faber skill read canonical-faber`. The language
reference and guides are also available at https://faberlang.dev/.

## Core syntax

Functions are declared at top level as `fn double(int n) → int { return n * 2 }`;
parameters have types and `return` carries the value. `let` is write-once,
`mut` permits assignment with `←`, and `const` uses `=`. Comments start on
a new line with `#`; `//` is not a comment. Conditions use `if`, `elif`,
`else`; `while`, `for from xs let x`, and `for exclusive n let i` loop.
`"§"(value)` formats a value into text. This complete example walks a map
and a list, collecting and sorting formatted rows:

```fab
main {
    mut map<string, int> stock ← empty
    stock["pear"] ← 3
    stock["apple"] ← 5
    stock["fig"] ← 1
    mut list<string> rows ← empty

    for from stock at [name] let count {
        rows.append("§=§"(name, count))
    }

    rows.sort()
    for from rows let row {
        print row
    }
}
```

## Mainstream prior → Faber

| Prior | Faber |
| --- | --- |
| `let x = 1` | `let _ x ← 1` (type slot required) |
| `==`, `!=` | `≡`, `≢` |
| `<`, `>`, `<=`, `>=` | `≺`, `≻`, `≼`, `≽` |
| `&&`, `||`, `!` | `and`, `or`, `not` |
| `condition ? a : b` | `condition ✓ a ✗ b` |
| `// comment` | a separate line beginning `#` |
| `a..b` | `a ‥ b` (exclusive) or `a … b` (inclusive) |
| `T?`, `??` | `T ∪ none`, `coalesce` |

Read `faber-types`, `faber-collections`, `faber-packages`, `faber-errors`,
`faber-norma`, or `faber-kernels` with `faber skill read <name>` for the task
at hand. `faber skill list` shows the installed menu.

## Working loop

1. Search the embedded corpus for the construct you need, then inspect a
   complete example in the same locale. `faber explain --list` lists terms;
   `faber explain fn` explains a term.
2. Adapt the example to your program and run `faber check program.fab`.
   Read the diagnostic and use `faber explain` with its code or term. Check
   again after making a change.
3. Run with `faber run program.fab`; use `--device cpu` when running kernels
   on a CPU. `faber format program.fab` reports formatting drift without writing;
   `faber format program.fab --write` applies formatting.

For function declarations and their parameter and return types, search the
corpus for `function` and inspect complete examples. For collection and tensor code, search by
operation (`list`, `reduce`, `tensor`, or `kernel`) rather than guessing syntax.
Unbounded lists need the host heap and cannot be used inside a kernel; search
`kernel` for device-compatible examples. Inspect the result of any operation
that can fail and handle its error as shown by a checked example.

## Common language traps

- Bindings have an explicit type slot even when inferred: use `let _ value ← 1`,
  not `let value ← 1`. `?` discards a name; it is not the inference type.
  Parameters have declared types.
- `‥` excludes its end, while `…` includes it. Explicit two-ended ranges may
  descend. The zero-start `for exclusive n` and `for inclusive n` forms ascend.
- On lists and text, bracket indexing terminates on an invalid index; `.get`
  returns an optional value, and `.at` reports a bounds error on the error channel.
  Search `faber corpus search reads-three-ways` for a complete example.
- Numeric equality and conversion are typed. When a diagnostic reports a type
  mismatch, use the compiler's explanation and a matching corpus example;
  do not assume another language's implicit conversion rules.
- For kernels, prefer shaped tensor data over host-heap collections. Device
  support can vary; `faber targets` and `faber run --help` show available
  targets and options for the installed build.
