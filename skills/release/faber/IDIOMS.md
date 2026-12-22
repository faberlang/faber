# Canonical Idioms & Style

Faber source can be *invalid*, *legal but indirect*, or *canonical*. A compiler separates the first from the rest; this chapter is about telling the second from the third. Canonical Faber is code whose form states its intent: a reader can see that a loop walks a collection, that a value may be absent, or that a number is being converted, without reconstructing it from a hand-built counter, a sentinel, or a cast.

> The compiler is the referee. Every example here passes `faber check`, and every proposed rewrite should be checked with the installed compiler before it is recommended.

## Three Verdicts

When reviewing a line of Faber, classify it before suggesting anything:

| Verdict | Meaning | Typical evidence |
| --- | --- | --- |
| Invalid | the compiler rejects it | a diagnostic code (`faber explain E####`) |
| Non-preferred | legal, but a more direct construct exists with the same behavior | a corpus example or reference entry for the direct form |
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
import from "norma:console" let console

main {
    let x ← 5
    console.print("§"(x))
}
```

```fab reject=E1917
import from "norma:console" let console

main {
    mut signed x ← 1
    x = 6
    console.print("§"(x))
}
```

The type slot is the most common omission: the fix is the inference hole `_`, not deleting the slot. Likewise, an unused name is discarded with `?`, not `_`, because `_` fills *type* slots only.

## Prefer the Construct That Names the Intent

### Loops

The loop family encodes what is being walked, which a counter and `for ∞ while` hide:

| Intent | Canonical form |
| --- | --- |
| walk elements | `for from xs let x { }` |
| walk elements and indices | `for from xs at [i] let x { }` |
| repeat $n$ times, counting from zero | `for exclusive n let i { }` |
| zero through $n$ inclusive | `for inclusive n let i { }` |
| an explicit ascending span | `for range a ‥ b let i { }` |
| an explicit descending span | `for reverse a ‥ b let i { }` |
| fold a shaped value | `reduce via sum from t let x { return x }` |

A fold over a list is `xs.reduce(fn, init)`, and over a tensor is a `reduce via` expression. For a sum $\sum_{i=0}^{n-1} x_i$ an empty input yields the identity $0$, and the canonical forms preserve that identity, so the rewrite is safe without a special case.

```fab
import from "norma:console" let console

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
    return reduce via sum from a with b at [i] let x with y { return x * y }
}

main {
    let list<signed> xs ← [3, 1, 4, 1, 5]
    console.print("§ §"(total_manual(xs), total_direct(xs)))

    let tensor<f32, [3]> u ↤ [1.0, 2.0, 3.0]
    let tensor<f32, [3]> v ↤ [4.0, 5.0, 6.0]
    console.print("§"(dot(u, v)))

    mut list<string> rows ← empty
    for from xs at [i] let x {
        rows.append("§:§"(i, x))
    }
    console.print("§"(rows))

    mut signed k ← 0
    mut list<signed> squares ← empty
    for ∞ while k ≺ 4 {
        squares.append(k * k)
        k ← k + 1
    }
    for exclusive 4 let j {
        squares.append(j * j)
    }
    console.print("§"(squares))
}
```

`total_manual` and `total_direct` agree on every list, including the empty one, so replacing the first with the second is a valid finding. The two `squares` loops likewise produce the same elements; the second names the count directly. Not every loop converts so cleanly: a loop that stops at the first match, mutates a second structure in step, or interleaves output keeps its shape, and a list is *not* a reduction source for `reduce via`; use the method form there.

Closure parameters are always typed, and `map`, `filter`, and `reduce` are canonical when the operation is a pure per-element transformation, a selection, or a fold. When the loop body does something else (prints, writes, exits early), keep the loop.

### Conditionals and Optional Values

A branch whose only job is to pick a value is an expression, and a fallback for absence has its own operator:

```fab
import from "norma:console" let console

fn label_before(signed n) → string {
    mut string out ← ""
    if n ≻ 0 {
        out ← "positive"
    }
    else {
        out ← "non-positive"
    }
    return out
}

fn label_after(signed n) → string {
    return when n ≻ 0 then "positive" else "non-positive"
}

fn port_before(signed ∪ none configured) → signed {
    if configured ≢ null {
        return configured
    }
    return 8080
}

fn port_after(signed ∪ none configured) → signed {
    return configured coalesce 8080
}

main {
    console.print("§ §"(label_before(3), label_after(-1)))
    console.print("§ §"(port_before(null), port_after(9000)))

    let string text ← "42"
    let signed before ← text ↦ signed ⊥ 0
    let signed after ↤ text ⊥ 0
    console.print("§ §"(before, after))
}
```

The pairs differ only in directness. The last two lines show the conversion idiom: when a typed destination exists, `let signed after ↤ text ⊥ 0` states the target type once, where `text ↦ signed` repeats it. Keep `↦` where there is no typed destination to convert into (an argument, a sub-expression, or a `let _`).

Do not substitute `coalesce` for error handling. It replaces *absence*; a failing conversion or a failable call is handled on the error channel (`⊥`, `do ... catch`, or a declared `⇥ E`), and swapping one for the other changes which failures are silently absorbed.

## Style Defaults

| Area | Canonical choice |
| --- | --- |
| Names | `snake_case` functions, fields, and locals; `PascalCase` types, unions, and variants (convention, not compiler-enforced) |
| Layout | four spaces, opening brace on the same line, one statement per line |
| Comments | a `#` on its own line or after a complete statement or `{`; a `#` inside an unfinished expression is `E0085` |
| Constants | `const signed N = 5` with `=`; run-time names are `let` or `mut` |
| Types | long names (`list<f32>`) in general code; width sugar (`tf32[2, 2]`) in numeric and tensor code |
| Ranges | `‥` half-open and `…` closed, never ASCII `..` |
| Holes | `_` for an inferred type, `?` for a discarded name |
| Locale | one pack per file; default `en`, a Latin file declares `locale = "la"` |

Prefer `console.print(...)` from `norma:console` for line output, and let `faber format` settle layout: formatter output is intentional, and `faber format --write` applies it. Run it separately from semantic edits so a style change never hides a behavior change.

## Reporting a Finding

A useful finding names its location, its verdict, the smallest behavior-preserving change, and its evidence:

1. **Where:** file and line of the construct.
2. **Verdict:** invalid (with the diagnostic code) or non-preferred.
3. **Change:** the smallest rewrite that keeps behavior, not a redesign.
4. **Evidence:** a compiler diagnostic, or an installed corpus example found with `faber corpus search <term>` and read with `faber corpus show <id>`.
5. **Check:** the rewritten code passes `faber check`, and `faber run` agrees where output is observable.

If the direct construct cannot preserve semantics, say why (an effect order, an empty-input rule, a failure channel) instead of proposing it as mechanical. The reference entries in Part II (`faber explain <term>`) give the exact grammar and recommended patterns for each construct named here.
