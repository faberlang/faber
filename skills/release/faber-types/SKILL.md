---
name: faber-types
description: "Construct types, match variants, and convert values."
---

# Types and dispatch

Read `faber` first. Declarations are top-level; use a type slot on bindings.

Integer types name the sign domain: `signed` may be negative; `unsigned` admits
only nonnegative values and is the right choice for counts, sizes, indices, and
extents, letting targets omit negative-domain checks. `int`/`numerus` are
retired (`E1980`). Width is separate (`signed[W]`, `unsigned[W]`, `i64`, `u32`,
`inf`), and `trapping`, `saturating`, and `wrapping` (with optional ranges) are
destination store policies, not sign domains; `unsigned` does not wrap like C
unsigned. See `faber skill read faber` and `references/grammar.md` in that skill.
A class has per-instance `let` (write-once) and `mut` fields, and type-level
`const` fields. Construct with `Person { name ← "Ada", age ← 3 }`;
fields are public unless annotated otherwise. An inferred record can be
constructed with `{ name ← "Ada" }`; an expected record type may provide its
shape. An `enum` is a closed set of named values; a `union` can carry fields.
Use `match` for closed enum/union sets, `match all` to require exhaustiveness,
and `switch` for open values such as strings or numbers. Match is a statement,
not a value expression. In multi-field variant patterns, write `let` once
before the comma-separated binding list (`case Add let left, right`). This
complete example covers `class` fields, `←` construction, and a multi-field
`union` matched exhaustively:

```fab
import from "norma:console" let console

class Point {
    let string label
    mut signed x
    mut signed y
}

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
    mut Point p ← Point { label ← "origin", x ← 0, y ← 0 }
    p.x ← 3
    let Expr sum ← variant Add { left ← p.x, right ← 4 }
    console.print("§: §"(p.label, eval(sum)))
}
```

## Optional values

`T ∪ none` is the type, `null` is the absent value in source. Test with
`x ≢ null` to narrow; `x?field` safely accesses and `x!field` asserts
presence. `x coalesce fallback` selects a fallback only for absence; it is
not an error handler. Optional calls skip argument evaluation when absent.

## Conversions

`x ↦ T` converts to T; `let T n ↤ x` is conversion-directed assignment.
Failable conversions need an error channel, `catch`, or `⊥ fallback`.
Float-to-signed conversion requires a policy such as `via floor` or `via trunc`;
conversion and ordinary assignment are not implicit casts. Check the exact
operation with `faber explain ↦` and `faber corpus search conversion`.
For recoverable errors read `faber skill read faber-errors`.

