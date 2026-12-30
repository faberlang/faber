# Canonical Idioms & Style

Faber source can be *invalid*, *legal but indirect*, or *canonical*. A compiler separates the first from the rest; this chapter is about telling the second from the third. Canonical Faber is code whose form states its intent: a reader can see that a loop walks a collection, that a value may be absent, or that a number is being converted, without reconstructing it from a hand-built counter, a sentinel, or a cast.

> The compiler is the referee. Every example here passes `faber check` (and runnable examples pass `faber run`), and every proposed rewrite should be checked with the installed compiler before it is recommended.

## Three Verdicts

When reviewing a line of Faber, classify it before suggesting anything:

| Verdict | Meaning | Typical evidence |
| --- | --- | --- |
| Invalid | the compiler rejects it | a diagnostic code (`faber explain E####`) |
| Non-preferred | legal, but a more direct construct exists with the same behavior | a corpus example, reference entry, or lint (`W####`) |
| Deliberate | legal and shaped by ordering, mutation, early exit, or error handling | a behavior the rewrite would change |

Only the first two produce findings. A hand-written loop is not a defect merely because it is a loop: if the order of effects, an early `return`, or an error boundary is the point, a more compact expression would change the program and the right report is an explanation, not a rewrite.

The standard for a rewrite is *behavior preservation*. For a function $f$ and its proposed replacement $g$ over the same inputs $X$, the rewrite is acceptable only if

$$\forall x \in X:\quad f(x) = g(x) \quad\text{and}\quad \mathrm{effects}(f, x) = \mathrm{effects}(g, x),$$

including the empty input, the order of side effects, and which failures are reported on which channel. Check both sides with the compiler and, where output is observable, with `faber run`.

## Invalid Habits from Other Languages

These look natural and are refused. Treat each as a finding with a definite code, not a style preference:

| Habit | Faber | Diagnostic |
| --- | --- | --- |
| `let x ← 5` (no type slot) | `let _ x ← 5` | `E0288` |
| `x = 6` as a store | `x ← 6` | `E1917` |
| `a == b` | `a ≡ b` | `E0381` |
| `c ? a : b` | `when c then a else b` | `E0383` |
| `T?` | `T ∪ none` | `E0428` |
| Latin type name (`signatus`) in an English file | `signed`; one locale pack per file | `E0438` |

```fab reject=E0288
import from "norma:console"

main {
    let x ← 5
    console.out ⇇ "§\n"(x)
}
```

```fab reject=E1917
import from "norma:console"

main {
    mut signed x ← 1
    x = 6
    console.out ⇇ "§\n"(x)
}
```

The type slot is the most common omission: the fix is the inference hole `_`, not deleting the slot. Likewise, an unused name is discarded with `?`, not `_`, because `_` fills *type* slots only.

## Prefer the Construct That Names the Intent

### Loops and Guards

The loop family encodes what is being walked, which a counter and `for ∞ while` hide. Unit-step `for ∞` counter loops whose counter is not read afterward are flagged by `W0072` — replace them with a bounded range loop:

| Intent | Canonical form |
| --- | --- |
| walk elements | `for from xs let x { }` |
| walk elements and indices | `for from xs at [i] let x { }` |
| repeat $n$ times, counting from zero | `for exclusive n let i { }` |
| zero through $n$ inclusive | `for inclusive n let i { }` |
| an explicit ascending span | `for range a ‥ b let i { }` |
| an explicit descending span | `for reverse a ‥ b let i { }` |
| stop early or filter in the head | `for from xs let x until stop if keep { }` |
| fold a shaped value | `reduce via sum from t let x ∴ x` |

A fold over a list is `xs.reduce(fn, init)`, and over a tensor is a `reduce via` expression (with `∴ expr` for single-return bodies). For a sum $\sum_{i=0}^{n-1} x_i$ an empty input yields the identity $0$, and the canonical forms preserve that identity, so the rewrite is safe without a special case.

```fab run
+++ faber
import from "norma:console"

fn total_manual(list<signed> xs) → signed {
    mut signed i ← 0
    mut signed acc ← 0
    for ∞ while i ≺ xs.length() {
        acc ← acc + xs[i]
        i ← i + 1
    }
    return acc
}

fn total_direct(list<signed> xs) → signed {
    return xs.reduce(fn (signed acc, signed x) → signed ∴ acc + x, 0)
}

fn dot(tensor<f32, [3]> a, tensor<f32, [3]> b) → f32 {
    return reduce via sum from a with b at [i] let x with y ∴ x * y
}

main {
    let list<signed> xs ← [3, 1, 4, 1, 5]
    console.out ⇇ "§ §\n"(total_manual(xs), total_direct(xs))

    let tensor<f32, [3]> u ↤ [1.0, 2.0, 3.0]
    let tensor<f32, [3]> v ↤ [4.0, 5.0, 6.0]
    console.out ⇇ "§\n"(dot(u, v))

    mut list<string> rows ← empty
    for from xs at [i] let x {
        rows.append("§:§"(i, x))
    }
    console.out ⇇ "§\n"(rows.join(" "))

    mut list<signed> squares ← empty
    for exclusive 4 let j {
        squares.append(j * j)
    }
    console.out ⇇ "§\n"(squares)
}

+++ text stdout
14 14
32.0
0:3 1:1 2:4 3:1 4:5
[0, 1, 4, 9]
```

`total_manual` and `total_direct` agree on every list, including the empty one, so replacing the first with the second is a valid finding. Not every loop converts so cleanly: a loop that stops at the first match while tracking side effects, mutates a second structure in step, or needs the counter value after the loop (`W0072` stays silent when code after the loop reads the counter) keeps its shape. A list is *not* a reduction source for `reduce via`; use the `.reduce` method there.

### Conditionals, Optional Values, `↤`, and `pass`

A branch whose only job is to pick a value is an expression (`when c then a else b`), standalone early-exit guards use `if c then return x`, a fallback for absence uses `coalesce`, and a discarded failable `void` call uses `⊥ pass`:

```fab run
+++ faber
import from "norma:console"

fn label(signed n) → string {
    return when n ≻ 0 then "positive" else "non-positive"
}

fn port(signed ∪ none configured) → signed {
    return configured coalesce 8080
}

fn positive_half(signed n) → signed {
    if n ≼ 0 then return 0
    return n / 2
}

main {
    console.out ⇇ "§ §\n"(label(3), label(-1))
    console.out ⇇ "§ §\n"(port(null), port(9000))
    console.out ⇇ "§ §\n"(positive_half(-4), positive_half(10))

    let string raw ← "42"
    let signed after ↤ raw ⊥ 0
    console.out ⇇ "§\n"(after)
}

+++ text stdout
positive non-positive
8080 9000
0 5
42
```

When a typed destination exists, `let signed after ↤ raw ⊥ 0` states the target type once instead of repeating `raw ↦ signed`. Keep `↦` where there is no typed destination (an argument, sub-expression, or `let _`). Do not substitute `coalesce` for `⊥`: `coalesce` replaces *absence* (`T ∪ none`), while `⊥` handles a *failure* on a `⇥ E` channel.

### Console Output and Quotes

Import `norma:console` bare (`import from "norma:console"`) and default to `console.out ⇇ "§\n"(x)` (and `console.err ⇇ "§\n"(x)` for stderr): it writes raw text and traps on write failure, so infallible helpers never need to add `⇥ fault.IoFault`. Reach for `console.print("…")` (`\n`, `⇥ fault.IoFault`) or `console.out.sink("…")` (raw, `⇥ fault.IoFault`) only when you specifically want checked broken-pipe recovery.

When a string contains double quotes, write guillemets `«he said "hi"»` instead of escaping `\"` (`W0055`).

## Style Defaults (`faber format --common`)

`faber format --common --write` is the idiomatic middle-ground formatter for packages and standard libraries:

| Area | Canonical `--common` choice |
| --- | --- |
| Types | expanded container and complex types (`list<f32>`, `tensor<f32, [4, 2]>`, `complex<f32>`) with bare scalar widths (`f32`, `i32`, `u8`, `b8`, `d64`) |
| Guards & arms | `if cond then return x` on standalone early-exit guards (`return`/`throw`/`break`/`continue`); `then <stmt>` on `case` arms; braced functions, methods, and multi-branch `if`/`elif`/`else` |
| Closures & reductions | `∴ expr` on expression closures and single-return reductions |
| Annotations & blocks | bare valueless markers (`@ public`), braced value annotations (`@ json { name = "x" }`), same-line `{}` for empty blocks |
| Quotes & ranges | `«…»` when containing `"` (`W0055`); `‥` half-open and `…` closed |
| Holes & constants | `_` for inferred types, `?` for discarded names; `const signed N = 5` with `=` |
| Scripts & tests | `fsh` (`#!/usr/bin/env fsh`) for standalone scripts; co-located `+++ faber test` sections run via `faber test` |
| Layout & names | 4 spaces, `snake_case` functions/fields/locals, `PascalCase` types/variants; run `faber format --common --write` separately from semantic edits |

### Active Lints Worth Keeping Clean

| Code | What it catches | Canonical fix |
| --- | --- | --- |
| `W0039` | Unbounded `string` scalar index walks UTF-8 and traps on non-ASCII | Walk with `for from`, use `string[N]`, or borrow bytes with `s.bytes()` |
| `W0046` | Nesting-weighted cognitive complexity exceeds budget (default `12`) | Split helper functions (or tune `[check] complexity-budget`; `0` disables) |
| `W0055` | String literal escapes `\"` unnecessarily | Use `«…»` guillemets |
| `W0064` | Deprecated bare `print` / `read line` statement | Import `"norma:console"` and use `console.out ⇇` / `console.read_line()` |
| `W0070` | Top-of-file header comment exceeds 10 lines | Keep header comments concise; move prose/math into `+++ latex explain` |
| `W0071` | License boilerplate in `#` comments | Place it in a `+++ license <spdx>` section above `+++ faber` |
| `W0072` | Unit-step `for ∞` counter loop over a known range | Replace with `for exclusive` / `for range` when the counter is dead after the loop |
| `W0073` | Repeated `≡`/`≢` comparisons against one value | Replace with `x ∈ [a, b, c]` or `x ∉ [a, b, c]` |

## Performance Habits

Good Faber style avoids silent runtime cliffs without fighting the language:

- **Use `unsigned` for counts, sizes, and indices:** the non-negative domain invariant lets lowering drop negative-domain checks automatically.
- **Mark scratch-building helpers `arena`:** `fn parse_row(...) arena → Record` recycles temporary strings, lists, and maps in a pooled child arena and promotes only the return value.
- **Keep hot `signed` arithmetic to two operands:** chaining 3+ `signed` operators in one expression can widen intermediates into software `wide_limbs` calls. Break hot chains, use `unsigned`, or audit with `faber cost`.
- **Avoid unnecessary copies:** use `s.bytes()` for O(1) zero-copy UTF-8 byte reads (`ref list<b8>`), `list<b8>` for byte buffers (1 B/element), and `pieces.join(sep)` instead of concatenating strings in a loop.
- **Inspect emitted target code on hot paths:** `faber emit -t lir|llvm|isa|rust` reveals unintended widening, runtime calls, or redundant checks that green unit tests alone can hide.

## Reporting a Finding

A useful finding names its location, its verdict, the smallest behavior-preserving change, and its evidence:

1. **Where:** file and line of the construct.
2. **Verdict:** invalid (with the diagnostic code) or non-preferred.
3. **Change:** the smallest rewrite that keeps behavior, not a redesign.
4. **Evidence:** a compiler diagnostic, or an installed corpus example found with `faber corpus search <term>` and read with `faber corpus show <id>`.
5. **Check:** the rewritten code passes `faber check`, and `faber run` agrees where output is observable.

If the direct construct cannot preserve semantics, say why (an effect order, an empty-input rule, a failure channel) instead of proposing it as mechanical. The reference entries in Part II (`faber explain <term>`) give the exact grammar and recommended patterns for each construct named here.
