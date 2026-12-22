# Types, Ownership & Numeric Policies

Faber's type system answers three questions at every declaration: *what shape is this value*, *who may change it*, and *what happens when a number does not fit*. This chapter covers the data-definition forms (`class`, `enum`, `union`, records), optional values, explicit conversion, numeric storage policies, and the three ownership behaviors that decide whether `b ← a` copies or aliases.

> The per-construct grammar lives in Part II (`faber explain class`, `faber explain union`, `faber explain ↦`, ...). This chapter explains how the pieces fit together.

## Data Definitions

### Classes: Fields Declare Their Mutability

A `class` is a named product of fields. Every field carries exactly one modifier, because mutability is part of the type's contract:

| Modifier | Per | Set | Meaning |
| --- | --- | --- | --- |
| `let` | instance | once, in the construction literal | write-once field |
| `mut` | instance | any time | reassignable field |
| `const` | type | at compile time with `=` | read as `Counter.LIMIT` |

An unmarked field (`class P { signed x }`) is a compile error (`E0295`). An instance is built with `Type { field ← value }`; a missing required field is `E0536`. Fields are public unless annotated otherwise.

### Records: Structure Without a Name

A record is an anonymous product built with the same construction syntax and no type name. The destination may supply the shape, or `let _` may infer an inferred record type. A record and a class with exactly the same labels and field types convert field by field in either direction; any mismatch is `E1404`. Record fields are immutable.

### Enums and Unions: Closed Sets

An `enum` is a closed set of named values. A `union` is a closed set of *variants*, each of which may carry its own fields. Both are consumed by `match`, which takes only closed sets. `match all` additionally requires every variant to be covered, so adding a variant turns every incomplete `match all` into a compile error rather than a latent bug. `switch` is the counterpart for **open** scrutinees such as integers and strings, and therefore needs a `default` arm.

```fab
import from "norma:console" let console

enum Color {
    red,
    green,
    blue
}

class Counter {
    let string label
    mut signed hits
    const signed LIMIT = 3
}

fn name_of(Color c) → string {
    match all c {
        case red {
            return "red"
        }
        case green {
            return "green"
        }
        case blue {
            return "blue"
        }
    }
}

fn bucket(signed n) → string {
    switch n {
        case 0 {
            return "none"
        }
        case 1 {
            return "one"
        }
        default {
            return "many"
        }
    }
}

main {
    mut Counter c ← Counter { label ← "clicks", hits ← 0 }
    c.hits ← c.hits + 1
    console.print("§ § §"(c.label, c.hits, Counter.LIMIT))
    console.print(name_of(Color.green))
    console.print(bucket(5))

    let _ r ← { name ← "Ada", age ← 36 }
    console.print("§ §"(r.name, r.age))
}
```

Variant payloads are bound positionally with a single `let` before the comma-separated names (`case Add let left, right`). A `match` is a statement, not an expression: each arm acts or returns.

```fab
import from "norma:console" let console

union Expr {
    Num {
        signed value
    },
    Add {
        signed left
        signed right
    }
}

fn eval(Expr e) → signed {
    match all e {
        case Num let value {
            return value
        }
        case Add let left, right {
            return left + right
        }
    }
}

main {
    let Expr sum ← variant Add { left ← 3, right ← 4 }
    console.print("sum: §"(eval(sum)))
}
```

## Optional Values

Absence is part of the type, not a property of every reference. A value that may be missing has type $T \cup \texttt{none}$, written `T ∪ none`, and the absent value in source is `null`. Each consumer must decide what absence means:

- `if x ≢ null { ... }` narrows `x` to `T` inside the branch.
- `x?field` yields an optional; `x!field` asserts presence.
- `x coalesce fallback` chooses a replacement only for absence.

The spelling `T?` is refused (`E0428`). `signed ?` with a space in a *name* slot is the name hole, which is unrelated to optionality.

## Conversion Is Always Explicit

Faber has no implicit casts between numeric families (integer, decimal, float). A mismatch is an error rather than a silent coercion:

```fab reject=E0905
import from "norma:console" let console

main {
    let signed n ← 3
    let f64 f ← n
    console.print("§"(f))
}
```

The conversion operator `x ↦ T` converts to `T`, and the conversion-directed store `place ↤ x` converts to the destination's own type, so the type is not repeated. Several conversions can fail or need a policy, and Faber makes the choice visible:

| Conversion | Rule |
| --- | --- |
| integer → float | explicit: `let f64 f ↤ n` |
| float → integer | needs a rounding policy: `via floor`, `via ceil`, `via trunc`, `via half_even` |
| text → number | failable: needs `⊥ fallback`, a `catch`, or an enclosing `⇥ E` channel |

A bare `x ↦ signed` from a float is refused (`E1367`) because rounding is a decision, not a default. For a float $x$, the policies are the usual integer-valued functions:

$$\texttt{via floor} \mapsto \lfloor x \rfloor, \qquad \texttt{via ceil} \mapsto \lceil x \rceil, \qquad \texttt{via trunc} \mapsto \operatorname{sign}(x)\,\lfloor |x| \rfloor.$$

```fab
import from "norma:console" let console

main {
    let f64 x ← 2.75
    let signed down ← x ↦ signed via floor
    let signed up ← x ↦ signed via ceil
    let signed cut ← x ↦ signed via trunc
    console.print("§ § §"(down, up, cut))

    let signed parsed ← "x" ↦ signed ⊥ 0
    console.print("parsed: §"(parsed))

    let signed n ← 3
    let f64 half ↤ n
    console.print("§"(half ÷ 2))
}
```

The `⊥ fallback` form belongs to the error channel described in the errors chapter; it handles a failed conversion, whereas `coalesce` handles an absent optional.

## Numeric Policies: Exact Arithmetic, Checked Stores

Integer types are written by width (power-of-two shorthands `i8`, `i16`, `i32`, `i64`, `i128`, `i256`, `i512` and `u8` ... `u512`, parameterized `signed[W]` / `unsigned[W]`, plus `signed`). Arithmetic is performed on the exact mathematical value and the *destination* decides what to do if the result does not fit. Intermediate results never wrap on their own: the sum of two `u8` values is typed `u16`, because the exact result of $x + y$ over $0 \le x, y \le 255$ lies in $[0, 510]$. A host integer expression is therefore checked once, at its store.

The store policy is a property of the destination's type:

| Destination | Result of storing a value $v$ outside $[lo, hi]$ |
| --- | --- |
| plain `u8` (trapping) | the program traps: `400 does not fit in u8` |
| `wrapping<u8>` | reduced modulo the width: $v \bmod 2^{8}$ |
| `saturating<u8>` | clamped: $\min(\max(v, lo), hi)$ |

For `wrapping`, $400 \bmod 256 = 144$; for `saturating`, the stored value is $255$. Clamping happens **once, at the store**, not after each operation: with `x` holding $250$ and a `saturating<u8>` destination, `x + 200 - 100` is evaluated exactly as $350$ and then clamped to $255$, never to $155$.

A *ranged* type bounds the values a cell may hold. Write the policy word and both ends: `saturating<u8, 0 ‥ 8>` (`‥` excludes the high end, `…` includes it). With a saturating policy, a store of $v$ keeps the cell inside the range:

$$\operatorname{store}(v) = \min\bigl(\max(v,\, lo),\; hi'\bigr), \qquad hi' = \begin{cases} hi - 1 & \text{for } lo \texttt{ ‥ } hi \\ hi & \text{for } lo \texttt{ … } hi. \end{cases}$$

```fab
import from "norma:console" let console

main {
    let u8 a ← 200
    let u8 b ← 200
    let _ wide ← a + b
    console.print("exact: §"(wide))

    mut wrapping<u8> w ← 250
    w ← a + b
    console.print("wrapping: §"(w))

    mut saturating<u8> s ← 0
    s ← a + b
    console.print("saturating: §"(s))

    let saturating<u8, 0 ‥ 8> level ← 100
    console.print("ranged: §"(level))
}
```

The program prints `exact: 400`, `wrapping: 144`, `saturating: 255`, and `ranged: 7`. Using a range without a policy word (`u8<0 ‥ 8>`) is `E0730`. Floats have their own width markers (`f16`, `bf16`, `f32`, `f64`) and, on the host, are computed in `f64` and rounded once at the store; kernels have different float rules, covered in the kernels chapter.

## Ownership: Three Kinds of Type

Whether `b ← a` shares or duplicates depends on the *kind* of type, and the compiler enforces the distinction instead of leaving it to convention.

| Kind | Types | Plain bind `mut b ← a` |
| --- | --- | --- |
| Scalars | integers, floats, `bool`, register-class `vector` / `matrix` | copies every time; `ref`, `copy`, `own` are refused (`E0739`) |
| Bounded buffers | `list<T, [N]>`, `string[N]`, `queue<T, [N]>`, `stack<T, [N]>` | **refused** from a named place (`E1666`); you must choose a marker |
| Aliasing containers | unbounded `list`, `map`, `set`, `queue`, `stack`, `tensor`, class instances | aliases the same storage |

The ownership markers at binds and calls are:

| Form | Meaning |
| --- | --- |
| `copy a` (bind RHS or call arg) | deep duplicate; the two are independent |
| `own a` (bind RHS or call arg) | move; `a` is dead afterwards |
| `ref T b ← a` (bind) / `f(ref a)` (call arg) | read-only view that freezes the source while the view is live |

A parameter's access marker also appears at the call: `grow(mut a)` lets the callee write the caller's value, and an unmarked bare argument to a marked parameter is an error. Read-only is deep: a `let` container cannot be mutated (`xs.append(3)` on a `let` list is `E1503`), and a `let` aliasing container cannot be placed into a `mut` cell without a `copy` or `own`.

```fab
import from "norma:console" let console

fn grow(mut list<signed> xs) → void {
    xs.append(99)
}

main {
    mut list<signed> a ← [1, 2]
    mut list<signed> alias ← a
    alias.append(3)
    console.print("a after alias: §"(a))

    mut list<signed> dup ← copy a
    dup.append(4)
    console.print("a after copy: § dup: §"(a, dup))

    grow(mut a)
    console.print("a after grow: §"(a))

    let signed n ← 5
    mut signed m ← n
    m ← 6
    console.print("§ §"(n, m))

    let list<signed, [4]> buf ← [1, 2, 3]
    mut list<signed, [4]> own_buf ← copy buf
    own_buf.append(4)
    console.print("§ §"(buf, own_buf))
}
```

Bounded buffers exist so that fixed-capacity data never aliases by accident, which is what makes them usable in kernels. Binding one from a named place without a marker is rejected:

```fab reject=E1666
import from "norma:console" let console

main {
    let list<signed, [4]> a ← [1, 2, 3]
    let list<signed, [4]> b ← a
    console.print("§"(b))
}
```

A `list<T, [N]>` holds *at most* $N$ elements: growth past the maximum is reported on the error channel rather than reallocating. A `ref` view over a bounded buffer cannot outlive its source, and writing the source while the view is live is refused.

## Summary

| Question | Faber's answer |
| --- | --- |
| Is this field writable? | the field's `let` / `mut` / `const` modifier |
| Can this value be absent? | only if its type is `T ∪ none` |
| Can this number change family or lose precision? | only through `↦` / `↤`, with a rounding policy where needed |
| What if a stored number does not fit? | the destination's policy: trap, wrap, or saturate |
| Does this bind copy or alias? | by type kind; bounded buffers force an explicit `copy`, `own`, or `ref` |

See `faber explain` for each form and the collections chapter for the container types named here.
