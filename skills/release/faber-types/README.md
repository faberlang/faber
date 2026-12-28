# Types, Ownership & Numeric Policies

Faber's type system answers four questions at every declaration: *what shape is this value*, *who may change or alias it*, *what happens when a number does not fit*, and *where temporary allocations live*. This chapter covers data definitions (`class`, `interface`, `enum`, `union`, records), generics, optional values, async postures, explicit conversion, numeric families and store policies, ownership kinds, and scoped `arena` execution.

> The per-construct grammar lives in Part II (`faber explain class`, `faber explain union`, `faber explain arena`, `faber explain ↦`, ...). This chapter explains how the pieces fit together.

## Data Definitions

### Classes, Records, and Interfaces

A `class` is a named product of fields. Every field carries exactly one modifier, because mutability is part of the type's contract:

| Modifier | Per | Set | Meaning |
| --- | --- | --- | --- |
| `let` | instance | once, in the construction literal | write-once field |
| `mut` | instance | any time | reassignable field |
| `const` | type | at compile time with `=` | read as `Counter.LIMIT` |

An unmarked field (`class P { signed x }`) is a compile error (`E0295`). Construct an instance with `Type { field ← value }` (missing required field: `E0536`), convert-initialize a field with `Type { field ↤ expr }`, or copy an existing value while overriding selected fields with `Type { field ← next } from base` (omitted collection fields duplicate rather than aliasing). Fields are public unless annotated otherwise.

A **record** is an anonymous immutable product built with `{ name ← "Ada", age ← 36 }`. A record and a class with identical field names and types convert field-by-field in either direction (`E1404` on mismatch).

An **`interface`** declares methods and optional associated **`const size`** requirements. A class satisfies it with `implements`, supplying each associated `const size` from an integer literal or one of its own `size` parameters:

```fab run
+++ faber
import from "norma:console"

interface TileShape {
    const size LANES
    fn lane_count() → signed
}

class Counter implements TileShape {
    const size LANES = 4
    let string label
    mut f64 weight
    mut signed hits
    const signed LIMIT = 3

    fn lane_count() → signed {
        return Counter.LANES
    }
}

main {
    mut Counter c ← Counter { label ← "clicks", weight ↤ 2, hits ← 0 }
    c.hits ← c.hits + 1
    let Counter next ← Counter { hits ← 2 } from c
    console.out ⇇ "§ § § § lanes=§\n"(next.label, next.weight, next.hits, Counter.LIMIT, next.lane_count())

    let _ r ← { name ← "Ada", age ← 36 }
    console.out ⇇ "§ §\n"(r.name, r.age)
}

+++ text stdout
clicks 2.0 2 3 lanes=4
Ada 36
```

### Enums and Tagged Unions (with `@ shared` Fields)

An `enum` is a closed set of named values. A `union` is a closed set of *variants*, each optionally carrying payload fields. Marking fields `@ shared` on a union declares fields present on every variant, readable directly on the union value (`e.source`) without matching first.

Both `enum` and `union` are consumed by `match` (`match all` requires every variant to be covered). `switch` is the counterpart for **open** scrutinees such as integers and strings, and requires a `default` arm. Variant payloads bind positionally with a single `let`, with `@ shared` fields listed first (`case Add let ?, left, right`). `match` is a statement, not an expression:

```fab run
+++ faber
import from "norma:console"

enum Color {
    red,
    green,
    blue
}

union Expr {
    @ shared
    let string tag
    Num {
        signed value
    },
    Add {
        signed left
        signed right
    }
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

fn eval(Expr e) → signed {
    match all e {
        case Num let ?, value {
            return value
        }
        case Add let ?, left, right {
            return left + right
        }
    }
}

main {
    let Expr sum ← variant Add { tag ← "total", left ← 3, right ← 4 }
    console.out ⇇ "§ §=§\n"(name_of(Color.green), sum.tag, eval(sum))
}

+++ text stdout
green total=7
```

### Generics, Unit `void`, Optionals, and Async Postures

- **Generics:** functions, classes, and kernels take type, size, policy, and numeric-family parameters: `<T, size N, via V>`, plus constrained family parameters `<float F>`, `<signed I>`, `<unsigned U>`, `<decimal D>`, and `<bits B>`. Always name the parameter after the family keyword; writing a bare family keyword such as `<float>` triggers `W0068`.
- **Unit `void` and `pass`:** `void` has one literal value, `pass` (which is also the explicit no-op statement: `let void unit ← pass`, `flush() ⊥ pass`).
- **Optional values:** absence is `T ∪ none`, written `null` in source (`T?` is refused, `E0428`). Narrow with `if x ≢ null`, access safely with `x?field`, assert presence with `x!field`, and supply absence fallbacks with `x coalesce fallback` (never for `⇥ E` errors).
- **Async postures:** inside `main async` or an `async` function, await a `promise` with `let T x ↢ fut` (declaration-only await binding), `let T x ← await fut`, statement `await fut` (discarding the value), or `return await fut`. `await` is not a nested expression operator.

## Conversion Is Always Explicit

Faber has no implicit casts between numeric families (integer, decimal, float, bits). A mismatch is a compile error rather than a silent coercion:

```fab reject=E0905
import from "norma:console"

main {
    let signed n ← 3
    let f64 f ← n
    console.out ⇇ "§\n"(f)
}
```

Use `x ↦ T` in expressions or conversion-directed `place ↤ x` when the destination already names the type:

| Conversion | Rule |
| --- | --- |
| integer → float | explicit: `let f64 f ↤ n` |
| float / `d64` → integer | requires a rounding policy: `via floor`, `via ceil`, `via trunc`, `via half_even` (bare is `E1367`) |
| text → number | failable: requires `⊥ fallback`, `do`/`catch`, or an enclosing `⇥ E` channel |
| `bits[W]` ↔ scalar | exact-width bitcast with `signed[W]`, `unsigned[W]`, `float[S, E, M]`, or `decimal[W, S]` |

For a float $x$, the core rounding policies are:

$$\texttt{via floor} \mapsto \lfloor x \rfloor, \qquad \texttt{via ceil} \mapsto \lceil x \rceil, \qquad \texttt{via trunc} \mapsto \operatorname{sign}(x)\,\lfloor |x| \rfloor.$$

```fab run
+++ faber
import from "norma:console"

main {
    let f64 x ← 2.75
    let signed down ← x ↦ signed via floor
    let signed up ← x ↦ signed via ceil
    let signed cut ← x ↦ signed via trunc
    console.out ⇇ "§ § §\n"(down, up, cut)

    let signed parsed ↤ "x" ⊥ 0
    console.out ⇇ "parsed: §\n"(parsed)

    let signed n ← 3
    let f64 half ↤ n
    console.out ⇇ "§\n"(half ÷ 2)
}

+++ text stdout
2 3 2
parsed: 0
1.5
```

## Numeric Families and Store Policies

### Sign Domains, Widths, and Specialized Scalars

- **Integer domains (`signed`, `unsigned`, `inf`):** `signed` admits negative integers; `unsigned` admits only non-negative integers ($n \ge 0$) and is the canonical choice for counts, sizes, indices, and extents. `int`/`numerus` are retired (`E1980`). Crucially, `unsigned` is a non-negative domain invariant — **never** C-style modular wrapping — which lets lowering elide negative-domain checks. Widths are separate: `signed[W]`, `unsigned[W]`, `i8`..`i512`, `u8`..`u512`, and arbitrary-precision `inf`.
- **Raw bits (`bits[W]`, `b8`..`b512`):** widths $1 \le W \le 65535$ are non-numeric bit vectors whose shifts and bitwise `∼` always operate strictly at width $W$ (`(b ⇐ 4)` on `b8` drops high bits).
- **Parameterized floats (`float[E, M]`, `float[S, E, M]`):** `f16` (`float[5, 10]`), `bf16` (`float[8, 7]`), `f32` (`float[8, 23]`), and `f64` (`float[11, 52]`) are aliases; `S ∈ {0, 1}`, $M = 0$ selects exponent-only OCP formats. On the host, float expressions evaluate in `f64` and round once at the store; kernels round per operation.
- **Decimals (`decimal[W, S]`, `d64`):** `decimal[S]` is `decimal[64, S]` and `d64` is `decimal[64, 8]` (8 fractional digits). On `d64`, `√ x` rounds half-even at scale 8 and faults on negatives.
- **Complex numbers (`complex<T>`, `cf32`, `cf64`):** pairs bare signed IEEE float components (`cf32 { re ← a, im ← b }` or `a + b ⅈ`), with `.re`, `.im`, `.conj()`, `.abs()`, `.norm()`, and arithmetic/transcendental methods.

### Store Policies and Ranged Types

Integer arithmetic is exact and checked once at the destination store (`u8 + u8` widens to `u16` because $0 \le x + y \le 510$). The store policy belongs to the destination type:

| Destination | Integer store outside $[lo, hi]$ | Float store |
| --- | --- | --- |
| plain `u8` / `trapping<W, lo … hi>` | traps | traps outside range **and on NaN** |
| `saturating<W>` / `saturating<W, lo … hi>` | clamps once at the store | clamps into range; **traps on NaN** |
| `wrapping<W>` / `wrapping<W, lo ‥ hi>` | reduces modulo width or span | refused on floats (`E0666`) |

With a saturating range `saturating<u8, lo ‥ hi>` or `saturating<u8, lo … hi>`:

$$\operatorname{store}(v) = \min\bigl(\max(v,\, lo),\; hi'\bigr), \qquad hi' = \begin{cases} hi - 1 & \text{for } lo \texttt{ ‥ } hi \\ hi & \text{for } lo \texttt{ … } hi. \end{cases}$$

Range endpoints accept literals, `const size`, or runtime `let size` witnesses; writing a range without a policy word (`u8<0 ‥ 8>`) is `E0730`.

```fab run
+++ faber
import from "norma:console"

main {
    let u8 a ← 200
    let u8 b ← 200
    let _ wide ← a + b
    console.out ⇇ "exact: §\n"(wide)

    mut wrapping<u8> w ← 250
    w ← a + b
    console.out ⇇ "wrapping: §\n"(w)

    mut saturating<u8> s ← 0
    s ← a + b
    console.out ⇇ "saturating: §\n"(s)

    let saturating<u8, 0 ‥ 8> level ← 100
    let saturating<f32, 0.0 … 1.0> unit ← 1.5
    let d64 price ← 12.50
    let cf32 z ← cf32 { re ← 3.0, im ← 4.0 }
    console.out ⇇ "ranged: § float: § dec: § norm: §\n"(level, unit, price, z.norm())
}

+++ text stdout
exact: 400
wrapping: 144
saturating: 255
ranged: 7 float: 1.0 dec: 12.5 norm: 5.0
```

> **Host performance note:** Because host integer arithmetic tracks exact intervals, chaining **3 or more `signed` operators** in one hot expression can widen intermediates into software `wide_limbs` calls. Keep hot integer expressions two-operand, use `unsigned` for non-negative quantities, or narrow proven widths, and audit hot modules with `faber cost`.

## Ownership Kinds and Scoped `arena` Allocation

Whether `mut b ← a` copies, refuses, or aliases depends on the *kind* of type:

| Kind | Types | Plain bind `mut b ← a` |
| --- | --- | --- |
| Scalars & immutable fixed-length text | integers, floats, `bool`, `bits[W]`, `decimal`, `complex`, register `vector`/`matrix`; immutable `string[N]` & `ascii[N]` | value semantics; scalars/registers refuse `ref`/`copy`/`own` (`E0739`); `string[N]`/`ascii[N]` widen losslessly to `string`/`ascii` (not `E1666` buffers) |
| Bounded buffers | `list<T, [N]>`, `queue<T, [N]>`, `stack<T, [N]>` | **refused** from a named place (`E1666`); write `copy`, `own`, or `ref` |
| Aliasing containers & classes | unbounded `list`, `map`, `ledger`, `set`, `queue`, `stack`, `tensor`, `class` instances | aliases the same storage |

Ownership markers work at binds and calls: `copy a` deep-duplicates, `own a` moves (`a` is dead afterwards), `ref T b ← a` / `f(ref a)` borrows read-only (freezing the source while live), and `grow(mut a)` passes write access explicitly. Read-only is deep: mutating through a `let` name is `E1503`, and binding a `let` aliasing container into a `mut` cell requires `copy` or `own`.

```fab run
+++ faber
import from "norma:console"

fn grow(mut list<signed> xs) → void {
    xs.append(99)
}

main {
    mut list<signed> a ← [1, 2]
    mut list<signed> alias ← a
    alias.append(3)
    console.out ⇇ "a after alias: §\n"(a)

    mut list<signed> dup ← copy a
    dup.append(4)
    console.out ⇇ "a after copy: § dup: §\n"(a, dup)

    grow(mut a)
    console.out ⇇ "a after grow: §\n"(a)

    let list<signed, [4]> buf ← [1, 2, 3]
    mut list<signed, [4]> own_buf ← copy buf
    own_buf.append(4)
    console.out ⇇ "§ §\n"(buf, own_buf)
}

+++ text stdout
a after alias: [1, 2, 3]
a after copy: [1, 2, 3] dup: [1, 2, 3, 4]
a after grow: [1, 2, 3, 99]
[1, 2, 3] [1, 2, 3, 4]
```

Binding a bounded buffer from a named place without `copy`, `own`, or `ref` is rejected:

```fab reject=E1666
import from "norma:console"

main {
    let list<signed, [4]> a ← [1, 2, 3]
    let list<signed, [4]> b ← a
    console.out ⇇ "§\n"(b)
}
```

### Scoped Scratch Memory with `arena`

Long-running loops that build temporary strings, records, lists, or maps can bound their memory footprint with the contextual `arena` function/method modifier (`fn step(...) arena → T`). Each call executes inside a pooled child arena attached to the run's root arena, resets all scratch chunks on exit, and promotes only the returned value (or `⇥` error payload) into the caller's active arena. Scalars and root-owned tensor handles promote with zero copies.

`arena` applies to concrete synchronous functions and methods; it is refused on `interface` methods (`E1964`) and cannot combine with `static`, `async`, or `generator` (`E1969`):

```fab run
+++ faber
import from "norma:console"

fn summarize_words(string line) arena → signed {
    let list<string> parts ← line.trim().split(" ")
    mut list<string> non_empty ← empty
    for from parts let p if p ≢ "" {
        non_empty.append(p)
    }
    return non_empty.length()
}

main {
    mut signed total ← 0
    for exclusive 3 let i {
        total ← total + summarize_words("  alpha   beta gamma  ")
    }
    console.out ⇇ "words: §\n"(total)
}

+++ text stdout
words: 9
```

## Summary

| Question | Faber's answer |
| --- | --- |
| Is this field writable? | the field's `let` / `mut` / `const` modifier |
| How do I share fields across union variants? | `@ shared` on the union declaration |
| Can this value be absent? | only if its type is `T ∪ none` |
| How do I convert or round? | `↦` / `↤`, with `via floor|ceil|trunc|half_even` from floats |
| What if a store does not fit? | the destination's policy: `trapping`, `saturating`, or `wrapping` (integers only) |
| Does this bind copy or alias? | by type kind; bounded buffers (`list<T, [N]>`) force `copy`/`own`/`ref`; `string[N]`/`ascii[N]` are immutable text values |
| How do I reclaim loop scratch allocations? | mark the helper `fn work(...) arena → T` |
