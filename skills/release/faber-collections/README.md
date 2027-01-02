# Collections, Slices & Ranges

Every program that handles more than one value answers three questions about its container: *what shape and guarantee does it carry*, *what happens when a position is missing*, and *how do I take a part without copying needlessly*. Faber answers each in the source text. Lists, maps, ledgers, sets, heaps, and ranges are distinct types; reads name how they fail; and text separates Unicode characters from zero-copy UTF-8 bytes.

> The per-construct grammar lives in Part II (`faber explain list`, `faber explain ‥`, ...). Aliasing vs. bounded-buffer ownership is covered in the types chapter.

## The Container Family

| Type | Holds | Order | Notes |
| --- | --- | --- | --- |
| `list<T>` | growable sequence | insertion | indexed from $0$; `list<b8>` uses packed 1 B/element storage |
| `list<T, [N]>` / `list<T, [lo … hi]>` | bounded length contract | insertion | growth past capacity fails on the error channel, never reallocates |
| `map<K, V>` | key to value | **unspecified** | sort keys or use `ledger` when order matters |
| `ledger<K, V>` | key to value | insertion | order is part of the value |
| `set<T>` | distinct values | **unspecified** | set algebra and inclusion glyphs `⊂ ⊆ ⊃ ⊇` |
| `queue<T>`, `stack<T>` | FIFO and LIFO buffers | by discipline | `append`, then `remove_first` / `remove_last` |
| `heap<T[, size N][, via asc \| desc]>` | priority queue | min (`asc`) or max (`desc`) | `push` / `⇇`, `peek`, `pop` (Rust host target) |
| `range<T>` | arithmetic span | ascending | `a ‥ b` or `a … b`; carries its step in its type |
| `string`, `ascii`, `string[N]`, `ascii[N]` | Unicode / ASCII text | sequence | immutable values; `s.bytes()` borrows UTF-8 bytes in O(1) |

An empty collection needs a type, supplied via `empty` (`mut map<string, signed> counts ← empty`). With no destination type, `let _ xs ← []` is refused (`E1328`).

```fab run
+++ faber
import from "norma:console"

main {
    let list<signed> xs ← [5, 3, 9, 1]
    let list<signed, [4]> fixed ← [1, 2, 3]
    let list<signed, [2 … 4]> bounded ← [10, 20, 30]
    mut map<string, signed> counts ← empty
    mut set<string> seen ← empty
    mut ledger<string, signed> journal ← empty
    let range<signed> window ← 2 ‥ 6

    counts["a"] ← 1
    seen.add("x")
    seen.add("x")
    journal["z"] ← 1

    console.out ⇇ "§ § § § § § §\n"(xs.length(), fixed.length(), bounded.length(), counts.length(), seen.length(), journal.length(), window.length())
}

+++ text stdout
4 3 3 1 1 1 4
```

`length()` means *element count* on every collection. `list<b8>` uses a dedicated packed representation (**1 byte per element**, 16× smaller than polymorphic 16-byte list cells), making `list<b8>` the right container for binary payloads and wire codecs.

## Reading a Position: Three Forms and Prelude Faults

For a list $xs$ of length $n$ and index $i$, a read is in range when $0 \le i < n$. The three read forms differ in how they handle misses:

| Form | In range | Out of range | Channel / type |
| --- | --- | --- | --- |
| `xs[i]` | element | fatal trap | `T` |
| `xs.get(i)` | element | `none` | `T ∪ none` |
| `xs.at(i)` | element | checked failure | `T ⇥ IndexFault` (`MapFault` for keyed `map.at(k)`) |

The built-in fault unions `IndexFault` and `MapFault` live in the implicit prelude (no import needed). A function declaring `→ signed ⇥ IndexFault` receives exact payload-free variants (`IndexFault.NegativeIndex`, `IndexFault.ListIndexOutOfBounds`, `IndexFault.ListWindowOutOfBounds`, `IndexFault.TextIndexOutOfBounds`, `IndexFault.TextWindowOutOfBounds`), while `map.at(k)` under `⇥ MapFault` delivers `MapFault.MissingKey`. When the compiler proves the index is valid (from a literal, a loop bound, or a guard), the check is discharged and needs no handler.

Single-quoted `'...'` literals are **ASCII** (`'?'` has type `ascii[1]`), while double-quoted `"..."` literals are Unicode `string` (`"?"` has type `string[1]`). When coalescing `word.get(1)` on a `string`, write `"?"` (mixing `string[1]` and `ascii[1]` is `E0855`):

```fab run
+++ faber
import from "norma:console"

fn safe_at(list<signed> xs, signed i) → signed ⇥ IndexFault {
    return xs.at(i)
}

main {
    let list<signed> xs ← [10, 20, 30]
    let string word ← "héj"
    mut signed far ← 2
    far ← far + 5

    # get: T ∪ none; coalesce supplies the fallback for absence
    console.out ⇇ "§ §\n"(xs.get(1) coalesce 0, xs.get(far) coalesce 0)
    console.out ⇇ "§ §\n"(word.get(1) coalesce "?", word.get(far) coalesce "?")

    # at: failable read; ⊥ supplies the fallback for a failure
    console.out ⇇ "§ §\n"(xs.at(1) ⊥ 0, xs.at(far) ⊥ 0)

    mut string status ← "in range"
    do {
        let signed v ← safe_at(xs, far)
        status ← "§"(v)
    }
    catch err {
        match err {
            case IndexFault.ListIndexOutOfBounds {
                status ← "out of bounds"
            }
            default {
                status ← "other index fault"
            }
        }
    }
    console.out ⇇ "§\n"(status)
    console.out ⇇ "§\n"(xs[1])
}

+++ text stdout
20 0
é ?
20 0
out of bounds
20
```

Never confuse `coalesce` (handles absence on `T ∪ none`) with `⊥` (handles failure on `⇥ E`; using `⊥` on an infallible call is `E1115`). Leaving an unproven `.at(i)` unhandled in a function without a compatible `⇥` channel is `E1137`:

```fab reject=E1137
import from "norma:console"

fn pick(list<signed> xs, signed i) → signed {
    return xs.at(i)
}

main {
    let list<signed> xs ← [1, 2, 3]
    console.out ⇇ "§\n"(pick(xs, 1))
}
```

## Ranges and Loop Guards

A range is written with one of two glyphs and is a first-class value:

$$\texttt{a ‥ b} = \{\, a,\, a+1,\, \dots,\, b-1 \,\}, \qquad \texttt{a … b} = \{\, a,\, a+1,\, \dots,\, b \,\}.$$

Counting the members gives $\lvert\texttt{a ‥ b}\rvert = b - a$ and $\lvert\texttt{a … b}\rvert = b - a + 1$ (for $a \le b$). Half-open `‥` is the default for lengths and indices because adjacent spans abut cleanly (`0 ‥ 5` then `5 ‥ 10`).

Every two-bound `for range` interval is **strictly ascending** and runs zero times when inverted ($a \ge b$ for `‥`, $a > b$ for `…`). To walk downward, write `for reverse`: `for reverse 0 … 10 step 4 let i` yields `10, 6, 2`. A `step` must be positive and is part of a stored range's type (`range<signed, 3>`). Ranges support `∈`, `length()`, `intersect`/`union` (returning `range ∪ none`), and set inclusion (`⊂ ⊆ ⊃ ⊇`).

Loop heads also compose lockstep iteration (`with`) and inline guards (`until <cond>` breaks when true; `if <cond>` skips false iterations):

```fab run
+++ faber
import from "norma:console"

main {
    let range<signed> morning ← 0 ‥ 6
    let range<signed> afternoon ← 4 ‥ 10
    let range<signed> shared ← morning.intersect(afternoon) coalesce 0 ‥ 0
    console.out ⇇ "§ §\n"(shared, shared.length())
    console.out ⇇ "§ §\n"(5 ∈ morning, 6 ∈ morning)
    console.out ⇇ "§\n"(2 … 4 ⊆ morning)

    let range<signed, 3> thirds ← 0 … 9 step 3
    console.out ⇇ "§\n"(thirds ↦ list<signed>)

    for reverse 0 … 10 step 4 let i {
        console.out ⇇ "down §\n"(i)
    }

    let list<signed> xs ← [1, 2, 3, 4, 5, 6]
    let list<signed> ys ← [10, 20, 30, 40, 50, 60]
    mut list<signed> picked ← empty
    for from xs with ys let x with y until x ≻ 4 if x % 2 ≡ 0 {
        picked.append(x + y)
    }
    console.out ⇇ "picked §\n"(picked)
}

+++ text stdout
4‥6 2
true false
true
[0, 3, 6, 9]
down 10
down 6
down 2
picked [22, 44]
```

## Slices: Windows Over a Collection

| Form | Window $[a, b)$ out of bounds | Use it when |
| --- | --- | --- |
| `xs[a ‥ b]` or `xs[a … b]` | fatal | bounds are known valid |
| `xs.slice(a, b)` | failure (`⇥ IndexFault`) | bounds come from data; proven $0 \le a \le b \le n$ discharges the handler |
| `xs.take(k)`, `xs.take_last(k)`, `xs.drop(k)` | failure on negative or past-length count | taking a prefix, suffix, or remainder |

Clamp a count with minimum `⊓` (`xs.take(want ⊓ xs.length())`) to take up to `want` items safely:

```fab run
+++ faber
import from "norma:console"

main {
    let list<signed> xs ← [10, 20, 30, 40, 50]
    let string text ← "hello world"

    console.out ⇇ "§ §\n"(xs[1 ‥ 3], xs[1 … 3])
    console.out ⇇ "§ §\n"(text[0 ‥ 5], text[6 ‥ 11])

    mut signed want ← 9
    want ← want - 3
    console.out ⇇ "§\n"(xs.take_last(2) ⊥ [])
    console.out ⇇ "§\n"(xs.take(want) ⊥ [])
    console.out ⇇ "§\n"(xs.take(want ⊓ xs.length()) ⊥ [])
    console.out ⇇ "§\n"(text.slice(0, want) ⊥ "slice failed")
}

+++ text stdout
[20, 30] [20, 30, 40]
hello world
[40, 50]
[]
[10, 20, 30, 40, 50]
hello 
```

## Lists, Sorting, Selection, and Heaps

A mutating method requires a `mut` binding (`E1503` on `let`).

| Task | Form |
| --- | --- |
| add / remove / swap | `append(v)`, `insert(i, v)`, `extend(ys)`, `remove_first()`, `remove_last()`, `swap(i, j)` |
| sorted copy / in place | `sort via asc from xs`, `sort via desc from xs`, `xs.sorted()`, `xs.sort()`, `xs.reverse()` |
| selection | `xs.argsort()`, `xs.argsort<via desc>()`, `xs.topk(k)` / `xs.topk<via asc>(k)` → `[values, indices]` |
| find & bisect | `find(pred)`, `position(pred)`, `contains(v)`, `bisect(v)` (lower bound), `bisect<via upper>(v)` |

`sort via` is stable and leaves its source unchanged; add `let e { return key }` (or a bracket tuple literal `[e.a, e.b]` for lexicographic keys). For a sorted list, `bisect` returns $\min\{\, i : xs[i] \ge v \,\}$ and `bisect<via upper>` returns $\min\{\, i : xs[i] > v \,\}$, so their difference counts occurrences of $v$.

```fab run
+++ faber
import from "norma:console"

class Entry {
    let string name
    let signed score
}

main {
    mut list<signed> xs ← [5, 3, 9, 3, 1]
    xs.append(7)
    xs.insert(0, 100)
    xs.swap(0, 1)

    let list<signed> ascending ← sort via asc from xs
    console.out ⇇ "§\n"(ascending)
    console.out ⇇ "bisect § §\n"(ascending.bisect(3), ascending.bisect<via upper>(3))

    let [top_vals, top_idxs] ← xs.topk(2)
    console.out ⇇ "topk § @ §\n"(top_vals, top_idxs)
    console.out ⇇ "argsort §\n"([40, 10, 30, 20].argsort())

    let list<Entry> entries ← [Entry { name ← "b", score ← 30 }, Entry { name ← "a", score ← 25 }]
    let list<Entry> ranked ← sort via asc from entries let e {
        return e.score
    }
    for from ranked let e {
        console.out ⇇ "§ §\n"(e.name, e.score)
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
        outcome ← "capacity reached"
    }
    console.out ⇇ "§ §\n"(outcome, slots)
}

+++ text stdout
[1, 3, 3, 5, 7, 9, 100]
bisect 1 3
topk [100, 9] @ [1, 3]
argsort [1, 3, 2, 0]
a 25
b 30
capacity reached [1, 2, 3]
```

For priority-queue workloads, `heap<T[, size N][, via asc | desc]>` keeps the minimum (default) or maximum (`via desc`) at the front (currently supported on the Rust host target):

```fab
import from "norma:console"

main {
    mut heap<signed, via desc> scores ← empty
    scores.push(10)
    scores ⇇ 42
    scores.push(25)
    console.out ⇇ "top=§ pop=§ len=§\n"(scores.peek() coalesce 0, scores.pop() coalesce 0, scores.length())
}
```

## Maps, Ledgers, and Sets

On `map<K, V>`, bracket lookup `counts[k]` traps on missing keys; use `.get(k) coalesce default` for absence or `.at(k)` for a `MapFault.MissingKey` failure. A `map` promises no iteration order — sort `counts.keys()` or choose `ledger<K, V>`, which preserves insertion order as part of its value. `set<T>` provides `add`, `∈`, `union`, `intersection`, `difference`, `difference_symmetric`, and `⊂ ⊆ ⊃ ⊇`:

```fab run
+++ faber
import from "norma:console"

fn sorted_of(set<signed> members) → list<signed> {
    mut list<signed> out ↤ members
    out.sort()
    return out
}

main {
    mut map<string, signed> counts ← empty
    for from ["auth", "api", "auth", "db", "auth"] let service {
        let signed current ← counts.get(service) coalesce 0
        counts[service] ← current + 1
    }
    let signed auth ← counts.get("auth") coalesce 0
    let signed db ← counts.get("db") coalesce 0
    let signed cache ← counts.get("cache") coalesce 0
    console.out ⇇ "auth=§ db=§ cache=§\n"(auth, db, cache)

    mut ledger<string, signed> journal ← empty
    journal["z"] ← 1
    journal["a"] ← 2
    journal["z"] ← 3
    for from journal at [key] let value {
        console.out ⇇ "§=§\n"(key, value)
    }

    mut set<signed> evens ← empty
    mut set<signed> small ← empty
    for exclusive 6 let n {
        small.add(n)
        if n % 2 ≡ 0 {
            evens.add(n)
        }
    }
    console.out ⇇ "§ §\n"(sorted_of(small.union(evens)), sorted_of(small.difference(evens)))
    console.out ⇇ "§ §\n"(evens ⊂ small, small ⊆ evens)
}

+++ text stdout
auth=3 db=1 cache=0
z=3
a=2
[0, 1, 2, 3, 4, 5] [1, 3, 5]
true false
```

## Text, ASCII, `string[N]`, and Zero-Copy `s.bytes()`

A `string` is chunked UTF-8 (`TextView`): strings up to 64 bytes live inline (short substrings never pin giant parents), slices are zero-copy views with O(1) `length()`, and `pieces.join(", ")` runs in linear time. Use `«…»` guillemets when a string contains double quotes (`W0055`), and single-quoted `'...'` literals for `ascii` text (`'a'` has type `ascii[1]`).

Because UTF-8 scalars vary in byte width, indexing an unbounded `string` by scalar position warns **`W0039`** — it walks UTF-8 and **traps on non-ASCII scalars**. Choose one of three fast, safe patterns instead:

1. Walk Unicode scalars in order with `for from text let c` (each `c` has type `string[1]`, with classification methods `.digit()`, `.letter()`, `.space()`, `.upper()`, `.lower()`, `.control()`, `.ascii()`).
2. Borrow raw UTF-8/ASCII storage in O(1) with **`s.bytes()`** (`ref list<b8>`), allocating nothing (keep `s` alive and unmutated while the view is live).
3. Use fixed-length **`string[N]`** / **`ascii[N]`** (immutable text values, not `E1666` buffers).

Membership `∈`/`∉` and reverse membership `∋`/`∌` accept literal contiguous substring containment on text (`"bird" ∈ "Bluebird"`, `"Bluebird" ∋ "bird"`), matching `.contains` while keeping lists of strings whole-element.

```fab run
+++ faber
import from "norma:console"
import from "norma:text"

main {
    let string line ← "héllo wörld"
    let string quoted ← «she said "ok"»
    let ascii tag ← 'ok'
    console.out ⇇ "chars=§ bytes=§ upper=§\n"(line.length(), line.bytes().length(), line.uppercase())
    console.out ⇇ "§ §\n"(quoted, tag)

    mut signed letters ← 0
    for from line let c {
        if c.letter() {
            letters ← letters + 1
        }
    }
    let list<string> words ← line.split(" ")
    console.out ⇇ "letters=§ joined=§ rev=§\n"(letters, words.join("-"), text.reverse("abc"))
}

+++ text stdout
chars=11 bytes=13 upper=HÉLLO WÖRLD
she said "ok" ok
letters=10 joined=héllo-wörld rev=cba
```

## Mutating a Collection While Walking It

Changing the shape of a collection while iterating over it is refused at compile time (`E1192`), including through direct aliases. Updating existing elements (`xs[i] ← v`) stays legal; to build new elements, write into a separate collection:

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
| Which container? | `list` (order), `list<b8>` (1 B/elem packed bytes), `list<T, [N]>` (capacity), `map`/`set` (lookup), `ledger` (ordered lookup), `heap` (priority queue) |
| What if a position is missing? | `xs[i]` traps, `get` yields `T ∪ none`, `at` reports `IndexFault` / `MapFault` |
| Which fallback? | `coalesce` for absence (`T ∪ none`), `⊥` for failure (`⇥ E`) |
| How do I walk downward? | `for reverse a … b step k` (`for range` is strictly ascending) |
| How do I inspect UTF-8 bytes fast? | `s.bytes()` (`ref list<b8>`, O(1) zero-copy); avoid scalar indexing on unbounded `string` (`W0039`) |
| Can I grow a list while walking it? | no (`E1192`); build into another collection |
