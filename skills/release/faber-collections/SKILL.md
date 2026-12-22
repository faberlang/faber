---
name: faber-collections
description: "Work with strings, lists, maps, sets, ranges, and indexing."
---

# Collections and text

Read `faber` first. Use `list<T>`, `map<K, V>`, `set<T>` and ranges;
`empty` supplies an empty collection in a typed context. A mutable collection
needs a `mut` binding for mutations such as `xs.append(value)` or `xs.sort()`.
`sort via asc from xs` produces a sorted list without changing its source;
`desc` reverses the order. For custom keys search the corpus for `ordina-clavis`.

Strings provide `.length()`, `.split(separator)`, `.trim()`, `.uppercase()`,
`.lowercase()`, `.starts_with(prefix)` and `.replace(old, new)`. Join a
`list<string>` with `pieces.join(", ")`, or use `norma:text`'s
`join(segments, separator)`; consult `faber doc norma:text` for the live API. Text indexing counts
Unicode characters, not bytes. Single-scalar reads return `string[1]` (or `ascii[1]` on ASCII
receivers); convert deliberately rather than assuming byte indexing. Maps provide `.keys()` and `.values()`; membership
`x ∈ xs` works for lists, sets, map keys and ranges, not text (use `.contains`).

## Three reads

`xs[i]` terminates on a missing index; `.get(i)` returns an optional and
`.at(i)` reports a bounds error on the error channel. A proven access may not
need a handler. The same distinction applies to text:

```fab
import from "norma:console" let console

main {
    let list<signed> xs ← [10, 20, 30]
    let string s ← "héj"
    mut signed far ← 2
    far ← far + 5

    # bracket read: in range only (out of range would end the run)
    console.print("§"(xs[1]))
    console.print("§"(s[1]))

    # get: the element, or none
    console.print("§"(xs.get(1) coalesce 0))
    console.print("§"(xs.get(far) coalesce 0))
    console.print("§"(s.get(1) coalesce "?"))
    console.print("§"(s.get(far) coalesce "?"))

    # at: the element, or a report that a default or a handler takes
    console.print("§"(xs.at(1) ⊥ 0))
    console.print("§"(xs.at(far) ⊥ 0))
    console.print("§"(s.at(1) ⊥ "?"))
    console.print("§"(s.at(far) ⊥ "?"))

    mut string list_status ← ""
    do {
        let signed v ← xs.at(far)
        list_status ← "§"(v)
    }
    catch err {
        list_status ← "list at reported"
    }
    console.print(list_status)

    mut string text_status ← ""
    do {
        let string[1] c ← s.at(far)
        text_status ← "§"(c)
    }
    catch err {
        text_status ← "text at reported"
    }
    console.print(text_status)
}
```

## Maps and defaults

On a `map<K, V>`, bracket indexing `counts[k]` traps when `k` is absent and is
non-optional. Use `.get(k) coalesce default` to read a possibly-missing key,
and reserve `⊥` strictly for failable calls (`⇥ E`) or conversions:

| Need | Form |
| --- | --- |
| Optional value (`T ∪ none`), e.g. `map.get(k)`, `list.get(i)` | `counts.get(k) coalesce 0` |
| Failable call or conversion (`⇥ E`), e.g. `s ↦ signed`, `xs.at(i)` | `s ↦ signed ⊥ 0` |

```fab
import from "norma:console" let console

main {
    mut map<string, signed> counts ← empty
    for from ["auth", "api", "auth"] let svc {
        let signed cur ← counts.get(svc) coalesce 0
        counts[svc] ← cur + 1
    }
    console.print("auth=§"(counts.get("auth") coalesce 0))
}
```

Use `a ‥ b` for an exclusive-end range and `a … b` for inclusive; two-ended
ranges may descend. `for exclusive n let i` starts at zero and ascends. A
mutation that changes the shape of the collection being walked is not allowed.
Convert string to integer with `text ↦ signed` or `let signed n ↤ text`, and handle
failure with `⊥`, `catch`, or a declared error channel. Render a number to text
with `"§"(n)`. See `faber skill read faber-errors` for failures.

