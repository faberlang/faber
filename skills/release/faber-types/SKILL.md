---
name: faber-types
description: "Construct types, interfaces, unions, ownership markers, numeric policies, and arena scopes."
---

# Types, ownership, and numeric policies

Read `faber` first. Declarations are top-level; bindings always carry a type
slot (`_` infers). For formal grammar rules run `faber explain --grammar <id>`,
or read `faber skill read faber README.md` for the language overview.

## Numeric domains, widths, and store policies

- **Integer sign domains:** `signed` may be negative; `unsigned` admits only
  non-negative values and is the right choice for counts, sizes, indices, and
  extents (allowing targets to elide negative-domain checks). `int`/`numerus`
  are retired (`E1980`). `unsigned` is a domain invariant, never C-style
  modular wrapping. Widths are separate: `signed[W]`, `unsigned[W]`, `i8`..`i512`,
  `u8`..`u512`, and arbitrary-precision `inf`.
- **Other scalar families:**
  - `bits[W]` (`1..=65535`, shorthands `b8`..`b512`): raw width-masked bits
    (not numbers); exact-width bitcasts pair `bits[W]` with `signed[W]`,
    `unsigned[W]`, `float[S, E, M]`, and `decimal[W, S]`.
  - `float[E, M]` / `float[S, E, M]`: parameterized IEEE floats (`f16`, `bf16`,
    `f32`, `f64` are aliases; `M = 0` uses exponent-only encoding).
  - `decimal[W, S]` (`decimal[S]` ≡ `decimal[64, S]`, `d64` ≡ `decimal[64, 8]`):
    fixed-scale base-10 decimals (`√ x` rounds half-even on `d64`).
  - `complex<T>` (`cf32`, `cf64`): bare signed IEEE float pairs constructed with
    `cf32 { re ← a, im ← b }` or `a + b ⅈ` (`.re`, `.im`, `.conj()`, `.abs()`, `.norm()`).
  - `void` has one unit literal: `pass` (`let void u ← pass`, `flush() ⊥ pass`).
- **Store policies and ranges:** `trapping`, `saturating`, and `wrapping` (with
  optional ranges like `saturating<u8, 0 ‥ 8>` or `trapping<f32, 0.0 … 1.0>`)
  apply once at the destination store. Ranged floats (`trapping`/`saturating`)
  **trap on NaN**; `wrapping` over any float width is refused (`E0666`). Range
  endpoints accept literals, `const size`, or `let size` witnesses.
- **Hot-loop integer tip:** chaining 3+ `signed` operators in one hot expression
  can widen intermediates into software `wide_limbs` calls. Keep hot arithmetic
  two-operand, use `unsigned`, or narrow proven widths, and audit with
  `faber cost`.

## Classes, records, interfaces, enums, and unions

- **Classes:** every field declares `let` (write-once), `mut` (writable), or
  `const` (type-level, `=`). Construct with `Type { f ← v }`, convert-assign
  fields with `Type { f ↤ expr }`, or copy-with-changes via `Type { f ← v } from base`.
  Records `{ name ← "Ada" }` are anonymous immutable products.
- **Interfaces:** declare contracts with `interface Name { … }` and satisfy them
  with `class C implements Name`. An interface can require an associated
  `const size N` which implementing classes supply as a literal or `size` param.
- **Enums & unions:** `enum` is a closed set of named values; `union` carries
  per-variant fields plus optional `@ shared` fields present on every variant
  (readable directly as `e.field`, and bound first in positional `case` patterns:
  `case Add let ?, left, right`). Consume closed sets with `match` /
  `match all` (statement, not expression) and open values with `switch` + `default`.
  Multi-field patterns write `let` once (`case Add let left, right`).
- **Generics:** `<T, size N, via V>` and numeric-family constraints
  `<float F>`, `<signed I>`, `<unsigned U>`, `<decimal D>`, `<bits B>`. Always
  name the parameter after the family keyword (`W0068` warns on bare `<float>`).

```fab
import from "norma:console"

interface Fixed {
    const size WIDTH
    fn width() → signed
}

class Point implements Fixed {
    const size WIDTH = 2
    let string label
    mut f64 x
    mut f64 y

    fn width() → signed {
        return Point.WIDTH
    }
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

fn eval(Expr e) arena → signed {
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
    mut Point p ← Point { label ← "origin", x ↤ 3, y ← 0.0 }
    let Point moved ← Point { y ← 4.0 } from p
    let Expr sum ← variant Add { tag ← "sum", left ← 3, right ← 4 }
    console.out ⇇ "§: § (§, w=§)\n"(moved.label, eval(sum), sum.tag, moved.width())
}
```

## Ownership, `arena`, optionals, async, and conversions

- **Three ownership kinds:**
  1. **Value scalars & immutable fixed-length text:** integers, floats, `bool`,
     register `vector`/`matrix` copy on every bind and refuse `ref`/`copy`/`own`
     (`E0739`). `string[N]` and `ascii[N]` are immutable fixed-length text
     values (not `E1666` bounded buffers); they widen losslessly (`string[N] → string`,
     `ascii[1] → ascii | string`, `ascii[N]` for $N > 1$ → `ascii` only).
  2. **Bounded buffers:** `list<T, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`
     never alias — an unmarked bind from a named place is `E1666`; choose
     `copy`, `own`, or `ref`.
  3. **Aliasing containers & classes:** unbounded `list`, `map`, `ledger`,
     `set`, `queue`, `stack`, `tensor`, and `class` instances alias on plain
     binds; duplicate with `copy a`, move with `own a`, or borrow with `ref`.
- **Contextual `arena` modifier:** `fn work(...) arena → T` (concrete sync
  functions and methods; refused on `interface` methods `E1964` and on
  `static`/`async`/`generator` `E1969`) runs in a pooled child arena, resets
  scratch chunks on exit, and promotes only the return or `⇥` error graph
  (zero copies for scalars and root-owned tensors).
- **Optionals:** `T ∪ none` and `null`; narrow with `if x ≢ null`, access with
  `x?field` / `x!field`, supply absence defaults with `x coalesce fallback`
  (never for `⇥ E` errors).
- **Async postures:** inside `main async` or `async` functions, await a
  `promise` via `let T x ↢ fut`, `let T x ← await fut`, statement `await fut`,
  or `return await fut` (`↢` is a declaration initializer only).
- **Conversions:** `x ↦ T` or conversion-directed `let T n ↤ x`. Float or `d64`
  to integer requires a rounding policy (`via floor`, `via ceil`, `via trunc`,
  `via half_even`; bare is `E1367`). Handle failable conversions with `⊥`,
  `do`/`catch`, or `⇥ E`. Read `faber skill read faber-errors` for failures.
