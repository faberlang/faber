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
Unicode characters, not bytes. `char` represents a character; convert deliberately rather than
assuming byte indexing. Maps provide `.keys()` and `.values()`; membership
`x ∈ xs` works for lists, sets, map keys and ranges, not text (use `.contains`).

## Three reads

`xs[i]` terminates on a missing index; `.get(i)` returns an optional and
`.at(i)` reports a bounds error on the error channel. A proven access may not
need a handler. The same distinction applies to text:

```fab
main {
    let list<int> xs ← [10, 20, 30]
    let string s ← "héj"
    mut int far ← 2
    far ← far + 5

    # bracket read: in range only (out of range would end the run)
    print xs[1]
    print s[1]

    # get: the element, or none
    print xs.get(1)
    print xs.get(far)
    print s.get(1)
    print s.get(far)

    # at: the element, or a report that a default or a handler takes
    print xs.at(1) ⊥ 0
    print xs.at(far) ⊥ 0
    print s.at(1) ⊥ '?'
    print s.at(far) ⊥ '?'

    do {
        print xs.at(far)
    }
    catch err {
        print "list at reported"
    }

    do {
        print s.at(far)
    }
    catch err {
        print "text at reported"
    }
}
```

Use `a ‥ b` for an exclusive-end range and `a … b` for inclusive; two-ended
ranges may descend. `for exclusive n let i` starts at zero and ascends. A
mutation that changes the shape of the collection being walked is not allowed.
Convert string to integer with `text ↦ int` or `let int n ↤ text`, and handle
failure with `⊥`, `catch`, or a declared error channel. Render a number to text
with `"§"(n)`. See `faber skill read faber-errors` for failures.

