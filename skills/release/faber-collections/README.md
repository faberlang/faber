# Collections, Slices & Ranges

Every program that handles more than one value has to answer three questions about its container: *what shape is it*, *what happens when I read a position that is not there*, and *how do I take a part of it*. Faber answers each one in the source text. A list, a map, a set and a range are different types with different guarantees, a read names how it fails, and a part of a collection is either a checked operation or an explicitly fatal one.

> The per-construct grammar lives in Part II (`faber explain list`, `faber explain ‥`, ...). This chapter explains how the containers fit together. Whether `b ← a` copies or aliases is covered in the types chapter; here it is enough to know that unbounded containers alias and bounded buffers do not.

## The Container Family

| Type | Holds | Order | Notes |
| --- | --- | --- | --- |
| `list<T>` | a growable sequence | insertion | indexed from $0$; the workhorse |
| `list<T, [N]>` | at most $N$ elements | insertion | a capacity contract; growth past $N$ is reported, never silent |
| `map<K, V>` | key to value | **unspecified** | never print or compare a whole map expecting a stable order |
| `ledger<K, V>` | key to value | insertion | order is part of the value: the same entries in another order are unequal |
| `set<T>` | distinct values | **unspecified** | set algebra and inclusion tests |
| `queue<T>`, `stack<T>` | FIFO and LIFO buffers | by discipline | `append`, then `remove_first` (queue) or `remove_last` (stack) |
| `range<T>` | a span of values | ascending | `a ‥ b` or `a … b`; carries its step in its type |
| `string`, `ascii`, `string[N]`, `ascii[N]` | Unicode and ASCII text and exact-length slices | sequence | indexed by character, not by byte |

An empty collection needs a type, because nothing else could say what it holds. Write `empty` where the destination supplies it: `mut map<string, signed> counts ← empty`. With no destination type, `let _ xs ← []` has no element type to infer and is refused (`E1328`); a typed destination such as `let list<signed> xs ← []` is fine.

```fab
import from "norma:console" let console

main {
    let list<signed> xs ← [5, 3, 9, 1]
    let list<signed, [4]> fixed ← [1, 2, 3]
    mut map<string, signed> counts ← empty
    mut set<string> seen ← empty
    mut ledger<string, signed> journal ← empty
    let range<signed> window ← 2 ‥ 6

    counts["a"] ← 1
    seen.add("x")
    seen.add("x")
    journal["z"] ← 1

    console.print("§ § § § § §"(xs.length(), fixed.length(), counts.length(), seen.length(), journal.length(), window.length()))
}
```

The program prints `4 3 1 1 1 4`: the bounded list holds three of its four slots, adding `"x"` twice leaves one member, and the range `2 ‥ 6` spans four values. `length()` means *element count* on every collection.

## Reading a Position: Three Forms

A position can be missing, and Faber makes the author pick what a miss means. For a list $xs$ of length $n$ and an index $i$, a read is *in range* when $0 \le i < n$. The three read forms differ only in what happens outside that range:

| Form | In range | Out of range | Type |
| --- | --- | --- | --- |
| `xs[i]` | the element | the run **ends** (a fatal trap) | `T` |
| `xs.get(i)` | the element | `none` | `T ∪ none` |
| `xs.at(i)` | the element | a failure on the error channel | `T ⇥ string` |

Use `xs[i]` only when the index is known to be valid, `get` when absence is an ordinary answer, and `at` when absence is an error someone must handle. The same three forms read text, where each position is one character. `at` is failable, so it follows the rules of the errors chapter: handle it with `⊥ default`, with `do { } catch`, or by declaring `⇥ E` on the enclosing function. When the compiler can prove the index is valid (a literal index on a literal list, or a loop bound it has seen), the access is discharged and needs no handler.

```fab
import from "norma:console" let console

main {
    let list<signed> xs ← [10, 20, 30]
    let string word ← "héj"
    mut signed far ← 2
    far ← far + 5

    # get: the element, or none; coalesce supplies the fallback for absence
    console.print("§ §"(xs.get(1) coalesce 0, xs.get(far) coalesce 0))
    console.print("§ §"(word.get(1) coalesce '?', word.get(far) coalesce '?'))

    # at: a failable read; ⊥ supplies the fallback for a failure
    console.print("§ §"(xs.at(1) ⊥ 0, xs.at(far) ⊥ 0))

    mut string status ← "in range"
    do {
        let signed v ← xs.at(far)
        status ← "§"(v)
    }
    catch err {
        status ← "list at reported"
    }
    console.print(status)

    # bracket: fine while the index is valid
    console.print("§"(xs[1]))
}
```

Two different fallbacks appear above, and they must not be confused. `coalesce` answers *absence* (`T ∪ none`, as produced by `get` and map lookups). `⊥` answers a *failure* on a `⇥` channel (as produced by `at` and by conversions). Using `⊥` on a call that cannot fail is an error (`E1115`).

A function that takes an index it cannot prove must say so in its signature, or the compiler refuses it:

```fab reject=E1137
import from "norma:console" let console

fn pick(list<signed> xs, signed i) → signed {
    return xs.at(i)
}

main {
    let list<signed> xs ← [1, 2, 3]
    console.print("§"(pick(xs, 1)))
}
```

Declaring `→ signed ⇥ string` makes the function failable, and every caller then has to handle that. This is the intended pressure: a bounds question that cannot be answered locally travels to the code that can answer it.

## Ranges

A range is written with one of two glyphs and is a value in its own right:

$$\texttt{a ‥ b} = \{\, a,\, a+1,\, \dots,\, b-1 \,\}, \qquad \texttt{a … b} = \{\, a,\, a+1,\, \dots,\, b \,\}.$$

Counting the members gives $\lvert\texttt{a ‥ b}\rvert = b - a$ and $\lvert\texttt{a … b}\rvert = b - a + 1$ (for $a \le b$). The half-open `‥` is the right default for lengths and indexes, because adjacent ranges meet without overlapping (`0 ‥ 5` then `5 ‥ 10`). The closed `…` includes its end, which is what a human usually means by "1 to 6".

A stored `range<signed>` is ascending; building one whose start is above its end ends the run with `interval bounds must be monotonic`. A loop head is more permissive: `for range 5 ‥ 0` and `for range 3 … 0` count downward. A `step` is part of the range's type (`range<signed, 3>`), and a loop can carry its own step. For the common zero-based walk, `for exclusive n` and `for inclusive n` start at $0$ and ascend.

A range supports membership (`x ∈ r`), `length()`, `contains`, algebra that may produce no result (`intersect` and `union` return `range ∪ none`), and the inclusion glyphs `⊂ ⊆ ⊃ ⊇`, which compare the sets of points the ranges represent. Two ranges are equal as point sets even when their endpoints are written differently: `1 ‥ 5` and `1 … 4` hold the same members.

```fab
import from "norma:console" let console

main {
    let range<signed> morning ← 0 ‥ 6
    let range<signed> afternoon ← 4 ‥ 10
    let range<signed> shared ← morning.intersect(afternoon) coalesce 0 ‥ 0
    console.print("§ §"(shared, shared.length()))
    console.print("§ §"(5 ∈ morning, 6 ∈ morning))
    console.print("§"(2 … 4 ⊆ morning))

    let range<signed, 3> thirds ← 0 … 9 step 3
    console.print("§"(thirds ↦ list<signed>))

    for range 10 ‥ 0 step 4 let i {
        console.print("down §"(i))
    }
    for exclusive 3 let i {
        console.print("zero-based §"(i))
    }
}
```

The program prints `4‥6 2`, then `true false`, then `true`, then `[0, 3, 6, 9]`, then `down 10`, `down 6`, `down 2`, and the three zero-based lines. A written `step` must be positive; a non-positive step ends the run rather than looping forever.

## Slices: Windows Over a Collection

A *window* is a contiguous part of a list or a text. Faber has two ways to take one, and they differ in the same way the three reads do:

| Form | Window $[a, b)$ out of bounds | Use it when |
| --- | --- | --- |
| `xs[a ‥ b]` or `xs[a … b]` | fatal | the bounds are known to be valid |
| `xs.slice(a, b)` | failure on the error channel | bounds come from data; the proof $0 \le a \le b \le n$ discharges the handler |
| `xs.take(k)`, `xs.take_last(k)`, `xs.drop(k)` | failure on a negative or past-length count | you want a prefix, a suffix or the remainder |

A descending window (`xs[3 ‥ 1]`) is also fatal, for the same reason a stored descending range is. To take *up to* five elements without a failure, clamp the count: `xs.take(5 ⊓ xs.length())`, where `⊓` is the minimum.

```fab
import from "norma:console" let console

main {
    let list<signed> xs ← [10, 20, 30, 40, 50]
    let string text ← "hello world"

    console.print("§ §"(xs[1 ‥ 3], xs[1 … 3]))
    console.print("§ §"(text[0 ‥ 5], text[6 ‥ 11]))

    mut signed want ← 9
    want ← want - 3
    console.print("§"(xs.take_last(2) ⊥ []))
    console.print("§"(xs.take(want) ⊥ []))
    console.print("§"(xs.take(want ⊓ xs.length()) ⊥ []))
    console.print("§"(text.slice(0, want) ⊥ "slice failed"))
}
```

This prints `[20, 30] [20, 30, 40]`, then `hello world`, then `[40, 50]`, then `[]` (a count of six is past the length of five, so the failure takes the `⊥` default), then the clamped `[10, 20, 30, 40, 50]`, and finally `hello ` (the first six characters of the text, followed by a space).

## Lists: Mutation, Order and Search

A mutating method needs a `mut` binding. Calling `xs.append(4)` on a `let` list is refused (`E1503`), because read-only is deep: the list cannot change through that name at all.

| Task | Form |
| --- | --- |
| add / remove | `xs.append(v)`, `xs.insert(i, v)`, `xs.extend(ys)`, `xs.remove_first()`, `xs.remove_last()` |
| exchange | `xs.swap(i, j)` (both indices below the length) |
| copy, sorted | `sort via asc from xs`, `sort via desc from xs`, `xs.sorted()` |
| in place | `xs.sort()`, `xs.reverse()` |
| find | `xs.find(pred)` (the element or `none`), `xs.position(pred)` (an index or `none`), `xs.contains(v)` |
| sorted-list search | `xs.bisect(v)` (lower bound), `xs.bisect<via upper>(v)` (upper bound) |

The sort *expression* builds a new list and leaves its source unchanged. It is stable, and a body after `let` names the key. A key that returns a bracket tuple literal, such as `return [r.last, r.first]`, sorts lexicographically (general `list<T>` values are not orderable keys). Sorting is an expression, so a bare `sort via asc from xs` cannot be a loop source: bind it first.

For a sorted list of length $n$, `bisect` returns the lower-bound insertion index $\min\{\, i : xs[i] \ge v \,\}$, and the `upper` form returns $\min\{\, i : xs[i] > v \,\}$. The difference between the two is the number of elements equal to $v$.

```fab
import from "norma:console" let console

class Entry {
    let string name
    let signed score
}

main {
    mut list<signed> xs ← [5, 3, 9, 3, 1]
    xs.append(7)
    xs.insert(0, 100)
    xs.swap(0, 1)
    console.print("§"(xs))

    let list<signed> ascending ← sort via asc from xs
    let list<signed> descending ← sort via desc from xs
    console.print("§ §"(ascending, descending))
    console.print("§"(xs))

    console.print("§ §"(ascending.bisect(3), ascending.bisect<via upper>(3)))
    console.print("§ §"(xs.position(fn (signed x) → bool ∴ x ≡ 9), 9 ∈ xs))

    let list<Entry> entries ← [Entry { name ← "b", score ← 30 }, Entry { name ← "a", score ← 25 }]
    let list<Entry> ranked ← sort via asc from entries let e {
        return e.score
    }
    for from ranked let e {
        console.print("§ §"(e.name, e.score))
    }

    mut list<signed, [3]> slots ← empty
    mut string outcome ← "all added"
    do {
        slots.append(1)
        slots.append(2)
        slots.append(3)
        slots.append(4)
    }
    catch err {
        outcome ← "§"(err)
    }
    console.print("§ §"(outcome, slots))
}
```

The program prints the list after the append, insert and swap (`[5, 100, 3, 9, 3, 1, 7]`), then the ascending and descending copies, then the source again to show it did not change. `ascending.bisect(3)` is `1` and the `upper` form is `3`: two elements equal $3$, so the bounds differ by two. The last block shows a bounded list refusing its fourth element on the error channel; the list keeps the three it accepted.

`list<T, [N]>` is a capacity contract, not a length: `length()` reports how many slots are in use, and `[0 … N]` is the range of lengths it admits. Because `append` on a bounded list can fail, it needs the same handling as any other failable call.

## Maps, Ledgers and Sets

A map is read with the optional form, because a key may be absent. Bracket indexing, `counts[k]`, ends the run for a missing key, exactly as `xs[i]` does for a missing index. Use `get` with `coalesce`:

| Need | Form |
| --- | --- |
| a possibly-missing value | `counts.get(k) coalesce 0` |
| test, store, remove | `counts.has(k)`, `counts[k] ← v` (or `put`), `counts.delete(k)` |
| all keys, all values | `counts.keys()`, `counts.values()` |
| walk entries | `for from counts at [key] let value { ... }` |

A `map` promises no iteration order. If output must be stable, walk `counts.keys()` after sorting them, or choose a `ledger`, which keeps insertion order as part of its value. A `set` is the same story for membership: `add`, `∈`, `length()`, and algebra that returns a *new* set (`union`, `intersection`, `difference`, `difference_symmetric`). The inclusion glyphs `⊂ ⊆ ⊃ ⊇` work on sets as they do on ranges.

```fab
import from "norma:console" let console

fn sorted_of(set<signed> members) → list<signed> {
    mut list<signed> out ← members ↦ list<signed>
    out.sort()
    return out
}

main {
    mut map<string, signed> counts ← empty
    for from ["auth", "api", "auth", "db", "auth"] let service {
        let signed current ← counts.get(service) coalesce 0
        counts[service] ← current + 1
    }
    console.print("auth=§ db=§ cache=§"(counts.get("auth") coalesce 0, counts.get("db") coalesce 0, counts.get("cache") coalesce 0))

    mut ledger<string, signed> journal ← empty
    journal["z"] ← 1
    journal["a"] ← 2
    journal["z"] ← 3
    for from journal at [key] let value {
        console.print("§=§"(key, value))
    }

    mut set<signed> evens ← empty
    mut set<signed> small ← empty
    for exclusive 6 let n {
        small.add(n)
        if n % 2 ≡ 0 {
            evens.add(n)
        }
    }
    console.print("§ §"(sorted_of(small.union(evens)), sorted_of(small.difference(evens))))
    console.print("§ §"(evens ⊂ small, small ⊆ evens))
}
```

The ledger prints `z=3` before `a=2`: updating `z` kept its slot, so insertion order is `z`, `a`. The program also prints `auth=3 db=1 cache=0`, then the union `[0, 1, 2, 3, 4, 5]` and difference `[1, 3, 5]`, then `true false`. The helper sorts before printing precisely because a set's own order is unspecified.

## Text Is a Sequence of Characters

A `string` is Unicode text. `length()` counts characters, not bytes, and an index or window names characters too, so `"héllo"` has length $5$ and `text[1]` is `é`. The consequence is that an unbounded string cannot jump to a position in constant time: the compiler warns (`W0039`) that an indexed read walks the encoding. Prefer one of these:

- `for from text let c` visits each character once, in order.
- `text.get(i)` and `text.at(i)` give the optional and failable reads described above.
- `string[N]` (a bounded string) when you need constant-time positions.

Text methods include `length`, `split`, `trim`, `uppercase`, `lowercase`, `starts_with`, `ends_with`, `replace`, `contains`, `find` (which returns the character index or `none`) and `slice`. A `list<string>` joins with `pieces.join(", ")`, which is linear in the total length; folding `+` over a list in a loop is quadratic. Membership with `∈` works for lists, sets, map keys and ranges, but not for text: `"ab" ∈ "cab"` is refused (`E0964`), and the substring test is `.contains`.

```fab
import from "norma:console" let console
import from "norma:text" let text

main {
    let string line ← "héllo wörld"
    console.print("§ §"(line.length(), line.uppercase()))

    mut signed letters ← 0
    for from line let c {
        if c.letter() {
            letters ← letters + 1
        }
    }
    console.print("letters: §"(letters))

    let list<string> words ← line.split(" ")
    console.print("§"(words))
    console.print(words.join("-"))
    console.print("§ §"(line.find("w", 0) coalesce -1, line.find("z") coalesce -1))
    console.print("§ §"(line.contains("wör"), line.starts_with("hé")))
    console.print(text.reverse("abc"))
}
```

The module `norma:text` adds helpers that are not methods, such as `join`, `reverse`, `chars` and `count`; `faber doc norma:text` lists the live signatures.

## Mutating a Collection While Walking It

Walking a collection and changing its shape in the same loop is refused at compile time. Appending to, inserting into, or swapping within the list being walked is `E1192`, and so is a map store that could add a key. The check follows direct aliases of the walked collection too. Element writes (`xs[i] ← v`) and updates to the key the loop is currently visiting stay legal. When a loop needs to produce new elements, build them in a different collection:

```fab reject=E1192
main {
    mut list<signed> xs ← [1, 2, 3]
    for from xs let x {
        xs.append(x)
    }
}
```

## Summary

| Question | Faber's answer |
| --- | --- |
| Which container? | by guarantee: `list` for order, `list<T, [N]>` for a capacity, `map` or `set` for lookup, `ledger` for ordered lookup |
| What if the position is missing? | `xs[i]` ends the run, `get` yields `none`, `at` reports on the `⇥` channel |
| Which fallback? | `coalesce` for absence (`T ∪ none`), `⊥` for failure (`⇥ E`) |
| How do I take a part? | `xs[a ‥ b]` if valid by construction, `slice` or `take` if it can fail |
| Half-open or closed? | `a ‥ b` stops before `b` (length $b - a$); `a … b` includes it (length $b - a + 1$) |
| Is map and set order stable? | no; sort before showing, or use a `ledger` |
| Can I grow a list while walking it? | no (`E1192`); write to another collection |

See `faber explain` for each form, the types chapter for aliasing and ownership of these containers, and the kernels chapter for `tensor`, the shaped container used on devices.
