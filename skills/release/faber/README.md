# Language Overview

Faber is a statically typed language that compiles to reviewable output and runs on the host through a Cranelift JIT. Its source is deliberately explicit: every binding names its type, every store uses one arrow, and every operator that changes meaning between mainstream languages has its own glyph. This chapter gives the mental model for reading and writing Faber; the chapters that follow take each area in depth, and `faber explain <term>` documents each individual construct.

> Faber 1.x is experimental. The language changes between minor releases, so treat the installed compiler as the authority: when this chapter and `faber check` disagree, the compiler wins.

## A Program Is a Package of Declarations plus One Entry Block

A source file is a list of top-level declarations (`import`, `fn`, `class`, `enum`, `union`, `const`) and at most one entry block, `main { ... }`. `main { ... }` is the canonical entry point (it cannot be mixed with top-level executable statements, and top-level `let`/`mut` runtime bindings are disallowed); a top-level function named `main` is not an entry point.

```fab
import from "norma:console" let console

main {
    console.print("hello")
}
```

Program output goes through `norma:console`. Standard-library modules are imported by their English source names (`norma:console`, `norma:fs`, `norma:text`, and so on) in every locale; run `faber doc norma:<module>` to read live signatures rather than guessing them.

## Declarations: The Type Slot and Three Binding Words

Every binding writes a type slot before its name. The slot is never optional, but it may be the inference hole `_`:

| Form | Meaning |
| --- | --- |
| `let signed n ← 1` | write-once run-time binding with an explicit type |
| `let _ n ← 1` | the same, with the type inferred from the initializer |
| `mut signed n ← 1` | writable binding; later stores use `n ← 2` |
| `const signed N = 5` | compile-time value, written with `=` rather than `←` |

Two different holes fill two different slots. `_` is the *type* hole (`let _ n ← 1`). `?` is the *name* hole: it occupies a name position and binds nothing (`let signed ? ← compute()`, or a discarded loop binder `for from xs let ? { ... }`). They never substitute for each other, and `let n ← 1` with no type slot is a compile error (`E0288`).

The only run-time store is `←`. Writing `=` for a store, `+=`, or `x++` is not Faber. Postfix `x ↑` and `x ↓` exist as statements, and `=` appears only where a value is a compile-time fact (constants, field defaults, enum members).

## Operators Are Glyphs and Words

Faber replaces overloaded ASCII symbols with distinct ones, so a reader never has to infer which meaning is intended:

| Concept | Faber | Mainstream habit |
| --- | --- | --- |
| store | `←` | `=` |
| equal / not equal | `≡` / `≢` | `==` / `!=` |
| order | `≺` `≼` `≻` `≽` | `<` `<=` `>` `>=` |
| logic | `and`, `or`, `¬` | `&&`, `\|\|`, `!` |
| return type | `→ T` | `-> T`, `: T` |
| error channel | `⇥ E` | exceptions, `Result` |
| half-open / closed range | `a ‥ b` / `a … b` | `a..b` / `a..=b` |
| optional type | `T ∪ none` | `T?` |
| conditional value | `when c then a else b` | `c ? a : b` |
| convert | `x ↦ T` | cast |

`and` and `or` stay words because they short-circuit: they decide whether the right side runs at all, which makes them control flow rather than value operators. `¬` only computes a value, so it is a glyph like every other value operator, and `not` stays free as an ordinary name.

Using `==` is diagnosed with a recovery to `≡` (`E0381`):

```fab reject=E0381
main {
    let signed x ← 5
    if x == 5 {
        print x
    }
}
```

### Integer Arithmetic Is Mathematical

Integer division and remainder follow the mathematical floor convention rather than truncation toward zero. For integers $a$ and $b \ne 0$:

$$a \;/\; b = \left\lfloor \frac{a}{b} \right\rfloor, \qquad a \;\%\; b = a - b \left\lfloor \frac{a}{b} \right\rfloor.$$

So `-7 / 2` is $\lfloor -3.5 \rfloor = -4$ and `-7 % 2` is $-7 - 2 \cdot (-4) = 1$: the remainder takes the sign of the divisor. True division is a separate operator, `÷`, and `-7 ÷ 2` is the real value $-3.5$. Like any expression over literals it has no width until it is stored: `let f32 h ← -7 ÷ 2` and `let f64 h ← -7 ÷ 2` both hold $-3.5$, and storing it in an integer slot is refused (`E0877`). Because `/` never silently produces a fraction, whether a quotient is whole or real is visible from its operator.

The clearest case of a value with no width until it is stored is `π`. It is an exact real, rounded once, into whatever stores it: `f16` holds 3.140625, `f32` holds 3.1415927, `f64` holds 3.141592653589793, and `d64` holds 3.14159265.

```fab
import from "norma:console" let console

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
    console.print("floor: §, rem: §, true: §"(a / b, a % b, a ÷ b))
    console.print(describe(a))

    let string size ← when b ≻ 1 then "big" else "small"
    console.print(size)

    mut signed total ← 0
    for inclusive 4 let i {
        total ← total + i
    }
    for range 2 ‥ 5 let i {
        total ← total + i
    }
    console.print("total §"(total))
}
```

Text formatting has no interpolation. A string with `§` holes is applied to arguments, as in `"total §"(total)`; `+` joins strings only.

## Control Flow and Ranges

Conditions take no parentheses and normally take a block: `if c { } elif c { } else { }` (single-statement and return-expression arms may also use `then <stmt>` or `∴ <expr>`). The value-producing conditional is the expression `when c then a else b`.

Loops are one family with a head and an optional list of binders:

| Head | Walks |
| --- | --- |
| `for from xs let x { }` | the elements of a collection |
| `for from xs at [i] let x { }` | elements with their coordinates |
| `for from m at [key] let value { }` | a map's keys and values |
| `for exclusive n let i { }` | $0, 1, \dots, n-1$ |
| `for inclusive n let i { }` | $0, 1, \dots, n$ |
| `for range a ‥ b let i { }` | $a, a+1, \dots, b-1$ (ascending) |
| `for reverse a ‥ b let i { }` | $b-1, b-2, \dots, a$ (descending) |

For a two-bound range, `‥` excludes the upper end and `…` includes it; all ranges are ascending and empty when $a \ge b$ (for `‥`) or $a > b$ (for `…`). Use `for reverse` to walk the same interval downward: `for reverse 1 … 5` yields `5, 4, 3, 2, 1`, and `for reverse 0 ‥ 5` yields `4, 3, 2, 1, 0`. The implied zero-start forms always ascend, and a negative bound simply runs zero times. ASCII `..` and `...` are not range operators.

## Functions, Closures, and Collections

A function declares typed parameters, a return type after `→`, and a body that uses `return`. Closures use the same shape, with `∴` introducing a returned expression:

```fab
import from "norma:console" let console

fn double(signed n) → signed {
    return n * 2
}

main {
    let list<signed> xs ← [1, 2, 3, 4, 5, 6]
    let list<signed> evens ← xs.filter(fn (signed x) → bool ∴ x % 2 ≡ 0)
    let list<signed> doubled ← evens.map(fn (signed x) → signed ∴ double(x))
    let signed total ← doubled.reduce(fn (signed acc, signed x) → signed ∴ acc + x, 0)
    console.print("§ §"(doubled, total))

    mut map<string, signed> stock ← empty
    stock["pear"] ← 3
    stock["apple"] ← 5
    mut list<string> rows ← empty
    for from stock at [name] let count {
        rows.append("§=§"(name, count))
    }
    rows.sort()
    console.print("§"(rows))
}
```

Closure parameters are typed, and `empty` initializes an empty collection of the declared type. Lists, maps, sets, tensors, and bounded buffers are covered in the collections chapter.

## Absence Is a Type

A value that may be missing has the union type `T ∪ none`, and the absent value is written `null`. The compiler refuses to use an optional as if it were present:

| Form | Meaning |
| --- | --- |
| `if x ≢ null { ... }` | tests absence and narrows `x` inside the branch |
| `x?field` | safe access, yielding an optional |
| `x!field` | asserts the value is present, then accesses the field |
| `x coalesce fallback` | `x` when present, otherwise `fallback` |

`coalesce` handles *absence* only. It is not an error handler; failure has its own channel, described in the errors chapter.

```fab
import from "norma:console" let console

fn find_age(map<string, signed> ages, string name) → signed ∪ none {
    return ages.get(name)
}

main {
    mut map<string, signed> ages ← empty
    ages["ada"] ← 36

    let signed ∪ none missing ← find_age(ages, "bob")
    console.print("bob: §"(missing coalesce -1))

    let signed ∪ none ada ← find_age(ages, "ada")
    if ada ≢ null {
        console.print("ada next year: §"(ada + 1))
    }
}
```

Indexing makes the same distinction explicit. `xs[i]` out of range is fatal, `xs.get(i)` returns `T ∪ none`, and `xs.at(i)` reports a bounds failure on the error channel.

## One Locale per File

Faber has one grammar with several reader-localized *surfaces*. A locale pack maps each stable keyword identity to its spelling in that language: the identity for a function is spelled `fn` in English and `functio` in Latin. Only the selected pack's spellings are accepted, so a Latin type name in an English file is an error (`E0438`), and mixing `fn` with `functio` in one file is not a dialect, it is two foreign vocabularies. English is the default. A Latin file declares its locale in frontmatter:

```fab
+++ toml
locale = "la"

+++ faber
importa ex "norma:console" sit console

functio duplica(signatus n) → signatus {
    redde n * 2
}

incipit {
    sit signatus x ← duplica(21)
    console.scribe("§"(x))
}
```

Everything in this file, including the `console` method name, uses the Latin pack. Printed words follow the code locale as well: the same booleans print as `true` and `false` in English and `verum` and `falsum` in Latin.

## The Working Loop

Faber looks like other languages often enough to trigger wrong priors and differs mechanically often enough that those priors fail. The reliable workflow is to let the toolchain teach the language:

1. Write a complete `.fab` file and run `faber check` immediately; read the diagnostic instead of guessing the next spelling.
2. Run `faber explain E####` for an unfamiliar diagnostic and `faber explain <term>` for a keyword, glyph, or type.
3. Run `faber corpus search <term>` for a version-matched, compiler-verified program to adapt, and `faber doc norma:<module>` for standard-library signatures.
4. Run with `faber run`, test with `faber test`, and report formatting drift with `faber format` (`--write` applies it).

## Where to Go Next

| Topic | Chapter or skill |
| --- | --- |
| Types, conversions, ownership, numeric policies | `faber-types` |
| Lists, maps, tensors, slices, ranges | `faber-collections` |
| Manifests, packages, builds | `faber-packages` |
| Checked errors and recovery | `faber-errors` |
| The standard library | `faber-norma` |
| Compute kernels and devices | `faber-kernels` |
| Editor LSP and read-only MCP server | `faber-ide` |
| Canonical idioms and review style | `faber` (`IDIOMS.md`) |

Read any of them from the binary with `faber skill read <name>`, its narrative chapter with `faber skill read <name> README.md`, or the idioms chapter with `faber skill read faber IDIOMS.md`.
