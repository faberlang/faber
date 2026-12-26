# Language Overview

Faber is a statically typed language that compiles to native executables and reviewable targets, and runs directly on the host through a Cranelift JIT. Its source is deliberately explicit: every binding names its type, every store uses one arrow, and every operator that changes meaning between mainstream languages has its own glyph. This chapter gives the mental model for reading and writing Faber; the chapters that follow take each area in depth, and `faber explain <term>` documents each individual construct.

> Faber 1.x is experimental. The language evolves between minor releases, so treat the installed compiler as the authority: when this chapter and `faber check` disagree, the compiler wins.

## A Program Is a Package of Declarations plus One Entry Block

A source file is a list of top-level declarations (`import`, `fn`, `class`, `enum`, `union`, `interface`, `const`) and at most one entry block, `main { ... }`. `main { ... }` is the canonical entry point (it cannot be mixed with top-level executable statements, and top-level `let`/`mut` runtime bindings are disallowed); a top-level function named `main` is not an entry point.

```fab run
+++ faber
import from "norma:console"

main {
    console.out ⇇ "Hello, world!\n"
}

+++ text stdout
Hello, world!
```

Standard-library modules are imported by their English names (`norma:console`, `norma:fs`, `norma:text`, ...) in every locale; a bare `import from "norma:console"` binds the namespace `console` automatically. Run `faber doc norma:<module>` to read live signatures rather than guessing them.

### Choosing a Console Output Form

`norma:console` offers three output forms with distinct contracts:

| Form | Newline | Error channel | Use it when |
| --- | --- | --- | --- |
| `console.out ⇇ "§\n"(x)` | raw (you write `\n`) | traps on failure (no `⇥`) | default output anywhere, including infallible helpers |
| `console.print("§"(x))` | appends `\n` | `⇥ fault.IoFault` | line output inside `main` or a `⇥ fault.IoFault` handler |
| `console.out.sink("§\n"(x))` | raw | `⇥ fault.IoFault` | raw output where broken-pipe errors must be caught |

`console.err ⇇ "§\n"(x)` writes raw text to standard error with the same trap-on-failure contract. The older bare `print x` statement is deprecated (`W0064`).

## Declarations: The Type Slot, Arrows, and `pass`

Every binding writes a type slot before its name. The slot is never optional, but it may be the inference hole `_`:

| Form | Meaning |
| --- | --- |
| `let signed n ← 1` | write-once run-time binding with an explicit type |
| `let _ n ← 1` | the same, with the type inferred from the initializer |
| `mut signed n ← 1` | writable binding; later stores use `n ← 2` |
| `let f64 x ↤ n` | conversion-directed store: converts into the destination type |
| `const signed N = 5` | compile-time value, written with `=` rather than `←` |

Two different holes fill two different slots. `_` is the *type* hole (`let _ n ← 1`). `?` is the *name* hole: it occupies a name position and binds nothing (`let signed ? ← compute()`, or a discarded loop binder `for from xs let ? { ... }`). They never substitute for each other, and `let n ← 1` with no type slot is a compile error (`E0288`).

The unit type `void` has one literal value: `pass`. `pass` also acts as the explicit no-op statement in an empty branch or fallback (`flush() ⊥ pass`, `let void done ← pass`).

The only plain run-time store is `←`, conversion-directed store is `↤`, and in-place write or sink delivery is `⇇`. Writing `=` for a store, `+=`, or `x++` is not Faber. Postfix `x ↑` and `x ↓` increment or decrement an integer in place, and `=` appears only where a value is a compile-time fact (constants, field defaults, enum members).

## Operators Are Glyphs and Words

Faber replaces overloaded ASCII symbols with distinct ones, so a reader never has to infer which meaning is intended:

| Concept | Faber | Mainstream habit |
| --- | --- | --- |
| store / convert-store / sink | `←` / `↤` / `⇇` | `=` / cast-assign / write |
| equal / not equal | `≡` / `≢` | `==` / `!=` |
| order | `≺` `≼` `≻` `≽` | `<` `<=` `>` `>=` |
| logic | `and`, `or`, `¬` | `&&`, `\|\|`, `!` |
| return type / error channel | `→ T` / `⇥ E` | `-> T` / exceptions, `Result` |
| half-open / closed range | `a ‥ b` / `a … b` | `a..b` / `a..=b` |
| optional type | `T ∪ none` | `T?` |
| conditional value | `when c then a else b` | `c ? a : b` |
| convert | `x ↦ T` | cast |
| quote-safe string | `«quoted "text"»` | `"quoted \"text\""` (`W0055`) |

`and` and `or` stay words because they short-circuit: they decide whether the right side runs at all, which makes them control flow rather than value operators. `¬` only computes a value, so it is a glyph like every other value operator, and `not` stays free as an ordinary name. Use `«…»` guillemets when a string contains double quotes rather than escaping `\"` (`W0055`).

Using `==` is diagnosed with a recovery to `≡` (`E0381`):

```fab reject=E0381
import from "norma:console"

main {
    let signed x ← 5
    if x == 5 {
        console.out ⇇ "§\n"(x)
    }
}
```

### Integer Arithmetic Is Mathematical

Integer division and remainder follow the mathematical floor convention rather than truncation toward zero. For integers $a$ and $b \ne 0$:

$$a \;/\; b = \left\lfloor \frac{a}{b} \right\rfloor, \qquad a \;\%\; b = a - b \left\lfloor \frac{a}{b} \right\rfloor.$$

So `-7 / 2` is $\lfloor -3.5 \rfloor = -4$ and `-7 % 2` is $-7 - 2 \cdot (-4) = 1$: the remainder takes the sign of the divisor. True division is a separate operator, `÷`, and `-7 ÷ 2` is the real value $-3.5$. Like any expression over literals it has no width until it is stored: `let f32 h ← -7 ÷ 2` and `let f64 h ← -7 ÷ 2` both hold $-3.5$, and storing it in an integer slot is refused (`E0877`). Because `/` never silently produces a fraction, whether a quotient is whole or real is visible from its operator.

The clearest case of a value with no width until it is stored is `π`. It is an exact real, rounded once, into whatever stores it: `f16` holds 3.140625, `f32` holds 3.1415927, `f64` holds 3.141592653589793, and `d64` holds 3.14159265.

```fab run
+++ faber
import from "norma:console"

fn describe(signed n) → string {
    if n ≺ 0 {
        return "negative"
    }
    elif n ≡ 0 {
        return "zero"
    }
    else {
        return "positive"
    }
}

main {
    let _ a ← -7
    let signed b ← 2
    console.out ⇇ "floor: §, rem: §, true: §\n"(a / b, a % b, a ÷ b)
    console.out ⇇ "§\n"(describe(a))

    let string size ← when b ≻ 1 then "big" else "small"
    console.out ⇇ "§\n"(size)

    mut signed total ← 0
    for inclusive 4 let i {
        total ← total + i
    }
    for range 2 ‥ 5 let i {
        total ← total + i
    }
    console.out ⇇ "total §\n"(total)
}

+++ text stdout
floor: -4, rem: 1, true: -3.5
negative
big
total 19
```

Text formatting has no interpolation. A string with `§` holes is applied to arguments, as in `"total §\n"(total)`; `+` joins strings only.

## Control Flow, Ranges, and Loop Guards

Conditions take no parentheses and normally take a block: `if c { } elif c { } else { }`. Standalone early-exit guards (`return`, `throw`, `break`, `continue`) may also use `if c then return x`, and `when c then a else b` is the value-producing conditional.

Loops are one family with a head, optional binders, and optional `while`/`until` and `if` guards:

| Head | Walks |
| --- | --- |
| `for from xs let x { }` | elements of a collection |
| `for from xs at [i] let x { }` | elements with their coordinates |
| `for from m at [key] let value { }` | a map's keys and values |
| `for exclusive n let i { }` | $0, 1, \dots, n-1$ |
| `for inclusive n let i { }` | $0, 1, \dots, n$ |
| `for range a ‥ b let i { }` | $a, a+1, \dots, b-1$ (ascending) |
| `for reverse a ‥ b let i { }` | $b-1, b-2, \dots, a$ (descending) |
| `for from xs let x until stop if keep { }` | breaks on `stop`, skips when `¬keep` |

For a two-bound range, `‥` excludes the upper end and `…` includes it; all ranges are strictly ascending and empty when $a \ge b$ (for `‥`) or $a > b$ (for `…`). Use `for reverse` to walk the same interval downward: `for reverse 1 … 5` yields `5, 4, 3, 2, 1`, and `for reverse 0 ‥ 5` yields `4, 3, 2, 1, 0`. The implied zero-start forms always ascend, and a negative bound runs zero times. ASCII `..` and `...` are not range operators.

## Functions, `arena`, Closures, and Collections

A function declares typed parameters, a return type after `→`, and a body that uses `return`. Adding the contextual `arena` modifier (`fn summary(...) arena → string`) runs the body inside a pooled child arena and promotes only its returned (or thrown) value on exit, reclaiming scratch collections without leaking memory across loops. Closures use `∴` to introduce a single returned expression:

```fab run
+++ faber
import from "norma:console"

fn double(signed n) → signed {
    return n * 2
}

fn format_stock(map<string, signed> stock) arena → string {
    mut list<string> rows ← empty
    for from stock at [name] let count {
        rows.append("§=§"(name, count))
    }
    rows.sort()
    return rows.join(", ")
}

main {
    let list<signed> xs ← [1, 2, 3, 4, 5, 6]
    let list<signed> evens ← xs.filter(fn (signed x) → bool ∴ x % 2 ≡ 0)
    let list<signed> doubled ← evens.map(fn (signed x) → signed ∴ double(x))
    let signed total ← doubled.reduce(fn (signed acc, signed x) → signed ∴ acc + x, 0)
    console.out ⇇ "§ §\n"(doubled, total)

    mut map<string, signed> stock ← empty
    stock["pear"] ← 3
    stock["apple"] ← 5
    console.out ⇇ "§\n"(format_stock(stock))
}

+++ text stdout
[4, 8, 12] 24
apple=5, pear=3
```

Closure parameters are typed, and `empty` initializes an empty collection of the declared type. Lists, maps, sets, heaps, tensors, and bounded buffers are covered in the collections chapter.

## Absence Is a Type

A value that may be missing has the union type `T ∪ none`, and the absent value is written `null`. The compiler refuses to use an optional as if it were present:

| Form | Meaning |
| --- | --- |
| `if x ≢ null { ... }` | tests absence and narrows `x` inside the branch |
| `x?field` | safe access, yielding an optional |
| `x!field` | asserts the value is present, then accesses the field |
| `x coalesce fallback` | `x` when present, otherwise `fallback` |

`coalesce` handles *absence* only. It is not an error handler; failure has its own channel, described in the errors chapter.

```fab run
+++ faber
import from "norma:console"

fn find_age(map<string, signed> ages, string name) → signed ∪ none {
    return ages.get(name)
}

main {
    mut map<string, signed> ages ← empty
    ages["ada"] ← 36

    let signed ∪ none missing ← find_age(ages, "bob")
    console.out ⇇ "bob: §\n"(missing coalesce -1)

    let signed ∪ none ada ← find_age(ages, "ada")
    if ada ≢ null {
        console.out ⇇ "ada next year: §\n"(ada + 1)
    }
}

+++ text stdout
bob: -1
ada next year: 37
```

Indexing makes the same distinction explicit. `xs[i]` out of range is fatal, `xs.get(i)` returns `T ∪ none`, and `xs.at(i)` reports a bounds failure on the error channel.

## One Locale per File

Faber has one grammar with several reader-localized *surfaces*. A locale pack maps each stable keyword identity to its spelling in that language: the identity for a function is spelled `fn` in English and `functio` in Latin. Only the selected pack's spellings are accepted, so a Latin type name in an English file is an error (`E0438`), and mixing `fn` with `functio` in one file is not a dialect, it is two foreign vocabularies. English is the default. A Latin file declares its locale in frontmatter:

```fab run
+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

functio duplica(signatus n) → signatus {
    redde n * 2
}

incipit {
    sit signatus x ← duplica(21)
    console.out ⇇ "§\n"(x)
}

+++ text stdout
42
```

Printed words follow the code locale as well: the same booleans format as `true` and `false` in English and `verum` and `falsum` in Latin. `faber convert --to <locale>` converts a complete source file cleanly from one reader locale to another.

## Scripts, Formatting, and the Working Loop

Faber ships with `fsh` (`faber shell`) for running `.fab` or extensionless scripts directly on the Cranelift JIT: put `#!/usr/bin/env fsh` on line 1 (before `+++ toml`), run `fsh script.fab --flag value`, evaluate quick statements with `fsh -c '<statements>'` or a complete program with `fsh -e '<program>'`, or start an interactive paste sandbox by running `fsh` on a TTY.

The reliable workflow is to let the toolchain verify every step:

1. Write a complete `.fab` file and run `faber check` immediately; read the diagnostic instead of guessing the next spelling.
2. Run `faber explain E####` for an unfamiliar diagnostic and `faber explain <term>` for a keyword, glyph, or type.
3. Run `faber corpus search <term>` for a version-matched, compiler-verified program to adapt, and `faber doc norma:<module>` for standard-library signatures.
4. Run with `faber run` or `fsh`, test co-located `+++ faber test` sections with `faber test`, audit static runtime cost classes with `faber cost`, and manage the local IR cache with `faber cache status|clean|gc|doctor`.
5. Format with `faber format --common --write` (or `--canonical` / `--compact` / default layout-preserving check) and upgrade across editions with `faber migrate`.

## Where to Go Next

| Topic | Chapter or skill |
| --- | --- |
| Types, conversions, ownership, numeric policies, `arena` | `faber-types` |
| Lists, maps, heaps, slices, text, ranges | `faber-collections` |
| Manifests, packages, scripts, targets, builds | `faber-packages` |
| Checked errors, prelude fault unions, recovery | `faber-errors` |
| The standard library (`norma:*`) | `faber-norma` |
| Compute kernels, devices, and clusters | `faber-kernels` |
| Editor LSP and read-only MCP server | `faber-ide` |
| Canonical idioms, lints, and performance habits | `faber` (`IDIOMS.md`) |

Read any of them from the binary with `faber skill read <name>`, its narrative chapter with `faber skill read <name> README.md`, or the idioms chapter with `faber skill read faber IDIOMS.md`.
