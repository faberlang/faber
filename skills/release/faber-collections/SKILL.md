---
name: faber-collections
description: "Work with strings, ASCII, bytes, lists, maps, ledgers, sets, heaps, ranges, and indexing."
---

# Collections, text, and ranges

Read `faber` first. Use `list<T>`, bounded `list<T, [N]>` / `list<T, [lo … hi]>`,
`map<K, V>`, `ledger<K, V>` (insertion-ordered map), `set<T>`, `queue<T>`,
`stack<T>`, `heap<T[, size N][, via asc | desc]>`, and `range<T>`. `empty`
supplies an empty collection in a typed context. Mutating methods (`append`,
`sort`, `push`, `add`) require a `mut` binding (`E1503` on `let`).

- **Sorting & selection:** `sort via asc from xs` / `sort via desc from xs`
  return a stable sorted copy without mutating `xs`; add `let x { return key }`
  for custom keys (`faber corpus search sort`). `xs.argsort()` /
  `xs.argsort<via desc>()` return the stable permutation of source indices;
  `xs.topk(k)` / `xs.topk<via asc>(k)` return `[values, indices]` (default `desc`).
- **Priority queue (`heap<T>`):** construct with `mut heap<signed> h ← empty`
  or `heap<signed, via desc> {}`; insert via `h.push(v)` or `h ⇇ v`, read via
  `h.peek()` and `h.pop()` (both `T ∪ none`), query `h.length()` / `h.isempty()`
  (currently runs on the Rust host target).
- **Membership & loops:** `x ∈ xs` works for lists, sets, map keys, and ranges,
  not text (use `.contains`). Walk aligned collections with `with` (`for from xs with ys at [i] let x with y`),
  and stop or filter in the head with `until <cond>` and `if <cond>`.
  Mutating the shape of a walked collection is `E1192`.

## Text, ASCII, and zero-copy bytes

- **Literals:** `"..."` is `string` (Unicode), `'...'` is `ascii` (`'?'` has
  type `ascii[1]`), and `«...»` guillemets hold double quotes without `\"`
  escapes (`W0055`).
- **Fixed-length text (`string[N]`, `ascii[N]`):** immutable text values (not
  `E1666` bounded buffers). `string[N]` widens to `string`, `ascii[1]` widens to
  `ascii` or `string`, and `ascii[N]` ($N > 1$) widens to `ascii` only (`E0846`
  into `string`). Single-character reads return `string[1]` or `ascii[1]`, which
  provide classification methods: `.digit()`, `.letter()`, `.space()`,
  `.upper()`, `.lower()`, `.control()`, and `.ascii()`.
- **Performance & `W0039`:** `string` uses chunked UTF-8 `TextView` storage
  (`<= 64 B` inline, zero-copy slices, O(1) `length()`). Unbounded `string`
  scalar indexing warns `W0039` because it walks UTF-8 and **traps on non-ASCII
  scalars** — prefer `for from s let c`, fixed-length `string[N]`, or
  **`s.bytes()`**, which borrows UTF-8/ASCII storage in O(1) as `ref list<b8>`
  with zero allocation (keep `s` alive and unmutated while the view is live).
  Store binary data in `list<b8>` (`PackedByteList`, 1 B/element — 16× smaller
  than polymorphic list cells) and join strings with `pieces.join(", ")`.

## Three reads and prelude faults

`xs[i]` traps out of range; `.get(i)` returns `T ∪ none`; `.at(i)` and
`.slice(a, b)` report unproven bounds errors on the error channel (delivering
typed **`IndexFault`** variants for lists/text/bytes and **`MapFault`** for
keyed map/ledger reads — no import needed). Statically proven accesses need no
handler.

```fab
import from "norma:console"

main {
    let list<signed> xs ← [10, 20, 30]
    let string s ← "héj"
    mut signed far ← 2
    far ← far + 5

    console.out ⇇ "§\n"(xs[1])
    console.out ⇇ "§ §\n"(xs.get(1) coalesce 0, xs.get(far) coalesce 0)
    console.out ⇇ "§ §\n"(s.get(1) coalesce "?", s.get(far) coalesce "?")
    console.out ⇇ "§ §\n"(xs.at(1) ⊥ 0, xs.at(far) ⊥ 0)
    console.out ⇇ "§ §\n"(s.at(1) ⊥ "?", s.at(far) ⊥ "?")

    let ref list<b8> raw ← s.bytes()
    console.out ⇇ "chars=§ bytes=§\n"(s.length(), raw.length())

    mut string status ← ""
    do {
        let signed v ← xs.at(far)
        status ← "§"(v)
    }
    catch err {
        status ← "at reported"
    }
    console.out ⇇ "§\n"(status)
}
```

## Maps, defaults, and ranges

On `map<K, V>`, `counts[k]` traps on missing keys. Use `.get(k) coalesce default`
for absence (`T ∪ none`) and reserve `⊥` strictly for failable calls (`⇥ E`):

```fab
import from "norma:console"

main {
    mut map<string, signed> counts ← empty
    for from ["auth", "api", "auth"] let svc {
        let signed cur ← counts.get(svc) coalesce 0
        counts[svc] ← cur + 1
    }
    console.out ⇇ "auth=§\n"(counts.get("auth") coalesce 0)

    for reverse 0 … 10 step 4 let i {
        console.out ⇇ "down §\n"(i)
    }
}
```

Use `a ‥ b` for exclusive end and `a … b` for inclusive end. **All two-bound
`for range` intervals are strictly ascending and empty when inverted**; use
`for reverse 0 … 10 step 4 let i` to walk downward (`10, 6, 2`). `for exclusive n`
and `for inclusive n` start at zero and ascend. Convert text to integer with
`let signed n ↤ text ⊥ 0`; see `faber skill read faber-errors` for fault handling.
