# Standard Library (`norma:*`)

Norma is Faber's standard library: a flat set of modules for talking to the outside world (console, files, processes, clocks, networks), for reading and writing common wire formats (text, JSON, CSV, TOML), and for a few data structures the core language leaves out. It is written in Faber itself and is **embedded in the `faber` binary**, so an import of `norma:...` needs no installation, no network and no version file: the library you compile against is the library of the compiler you are running.

> Per-module signatures change between releases, so this chapter teaches the *shape* of the library rather than listing every function. `faber doc norma` lists the modules, `faber doc norma:<module>` prints the live signatures with their doc comments, and `faber corpus search norma:<module>` finds verified runnable programs.

## Modules Are Flat, English-Named and Locale-Neutral

A module is addressed as `norma:name` (or `norma:name/part` for a facade split into files, such as `norma:fs/path` or `norma:json/cursor`). The names are English in **every** reader locale: a Latin or `hal` spelling of a module name is refused (`E1739`). What follows the locale is the member names, so a Latin file calls a translated method while importing the same `norma:text`.

There are two binding forms, the same ones used for any import:

- a namespace, `import from "norma:fs" let fs`, used as `fs.read_file<string>(path)`;
- selected members, `import from "norma:console" let { print }`, used bare.

| Family | Modules | Character |
| --- | --- | --- |
| **Devices** (cross the host boundary) | `console`, `fs`, `process`, `time`, `random`, `net`, `http`, `websocket`, `db`, `machine` | I/O, databases, and clocks; most calls fail with `IoFault` (`db` uses `DbFault`) |
| **Wire formats & crypto** (pure Faber) | `text`, `json`, `csv`, `toml`, `sexp`, `encoding`, `crypto` | strings, bytes, wire formats, and native SHA-2/HMAC/Ed25519 with no host routes |
| **Data structures** | `sorted_map`, `deque` | collections the core types do not provide |
| **Contracts** | `sink`, `order`, `fault`, `value` | interfaces and unions other modules build on |
| **Compute support** | `tensor`, `vector`, `kernel` | helpers for the kernels chapter |

Two names you may expect to find are not modules. Scalar math is built into the language (below), and `norma:math` is retired (`E1873`). The `hal` spellings and Latin module names from older releases are gone for the same reason: one English name per module.

## The Boundary: Failure Is a Typed Union

Device modules cross into the host, where files vanish, networks drop and pipes close. Most failing host I/O calls declare `⇥ fault.IoFault`, a closed union with one variant per failure kind (`NotFound`, `Permission`, `TimedOut`, `ConnectionRefused`, `Closed`, ...), each carrying the offending path or address (`norma:db` declares `⇥ DbFault` and `fs.glob` declares `⇥ string`). The rules are the ones from the errors chapter, applied at the edge of the library:

- A failable call must be handled: `do { } catch`, a `⊥ default`, or an enclosing `⇥ E` (`E1137`). Do not assume every module shares one error type; read the signature.
- Inside `main`, an unhandled failable call is allowed and aborts the run if it fails. Inside any other function it is a compile error until the function declares its own channel.
- `console.print` itself is failable (`⇥ fault.IoFault`), because a closed pipe is a real condition. A helper that prints must therefore declare `⇥ fault.IoFault`, or catch the call.
- To name `fault.IoFault` in a signature, import the module: `import from "norma:fault" let fault`.

```fab
import from "norma:console" let console
import from "norma:fault" let fault

fn banner(string title) → void ⇥ fault.IoFault {
    console.print("== §"(title))
    console.out ⇇ "§\n"("-----")
}

main {
    mut string note ← "printed"
    do {
        banner("report")
    }
    catch err {
        note ← "console failed"
    }
    console.print(note)
}
```

The same fault type appears across `fs`, `process`, `net` and `http`, so a program can handle I/O uniformly at one boundary. Handle a failure at the place that knows what to do about it. Replacing a failed read with an empty document silently turns a missing file into data; do that only when "no file means no records" is genuinely the application's policy.

## Output: `console.print` and the Sink

`console.print(message)` writes a line; `console.write_partial` writes without a newline, `console.warn_line` writes to standard error, and `console.read_line()` returns `string ∪ none` (absence marks the end of input). The module also exposes `console.out` and `console.err` as *sinks*, values of a Norma contract with two operations (`sink(item)` and `flush()`), and the into operator `⇇` appends one value to a sink:

```
console.out ⇇ "§\n"(count)
console.err ⇇ "warning: §\n"(reason)
```

A sink is anything that can accept items, so the same operator also fills `sink.Collector`, an in-memory sink that a test can read back. The keyword statements `print x` and `read line` are Faber 1.x compatibility syntax and report `W0064`; new code imports `norma:console`.

## Wire Formats: Text, CSV and JSON

The wire-format modules are ordinary Faber with no host dependency, so they behave identically on every target. `norma:text` complements the string methods of the collections chapter (`join`, `reverse`, `chars`, `count`, `split_n`, and encode and decode between text and bytes). `norma:csv` splits a document into rows of strings and writes rows back. `norma:json` offers three entry points whose names say how they fail:

| Call | Result | Use it when |
| --- | --- | --- |
| `json.parse(wire)` | `json ⇥ string` | malformed input is an error to report |
| `json.try_parse(wire)` | `json ∪ none` | malformed input is merely absent |
| `json.stringify(document)` | `string` | rendering; object keys come out in sorted order |

A class marked `@ json` converts to and from the `json` type with `↦`, and `@ json { name = "wire_name" }` on a field renames it on the wire. The conversion from `json` to a class is checked: a missing or mistyped field fails the conversion, never yielding a silently defaulted value. The next program reads CSV rows, turns each into a JSON document and reports rows that do not convert without stopping at the first one:

```fab
import from "norma:console" let console
import from "norma:csv" let csv
import from "norma:json" let json
import from "norma:text" let text

@ json
class Person {
    mut string name
    mut signed age
}

fn encode(list<string> row) → string ⇥ string {
    let signed age ← row[1] ↦ signed ⊥ (-1)
    reject age ≺ 0 throw "bad age for §"(row[0])
    let Person person ← Person { name ← row[0], age ← age }
    return json.stringify(person ↦ json)
}

main {
    let list<list<string>> rows ← csv.parse("ada,36\ngrace,45\nlin,x")
    mut list<string> documents ← []
    for from rows let row {
        do {
            documents.append(encode(row))
        }
        catch err {
            console.print("skipped: §"(err))
        }
    }
    console.print(text.join(documents, "\n"))
    console.print(csv.stringify([["a", "b"], ["c", "d"]]))
}
```

It prints `skipped: bad age for lin`, then the two JSON documents (`{"age":36,"name":"ada"}` and `{"age":45,"name":"grace"}`, with sorted keys), then the CSV `a,b` and `c,d`. The failure is a `string` here because `encode` declares `⇥ string`; the `do` block shares one error type, so the whole sequence is handled by one `catch`.

A parse failure and an absent value are different facts, and the two JSON entry points keep them apart:

```fab
import from "norma:console" let console
import from "norma:json" let json

main {
    let json ∪ none maybe ← json.try_parse("{ not json")
    console.print("§"(maybe))

    mut string outcome ← ""
    do {
        let json document ← json.parse("{ not json")
        outcome ← json.stringify(document)
    }
    catch err {
        outcome ← "parse failed: §"(err)
    }
    console.print(outcome)
}
```

This prints `none` followed by a `parse failed:` line that names the position of the first bad character.

## Files, Processes, Time and Randomness

`norma:fs` reads and writes whole files (`read_file<string>`, `read_lines`, `read_bytes`, `write_file`, `append`), inspects them (`exists`, `is_directory`, `stat`, `list_dir`, `glob`) and manipulates them (`copy`, `rename`, `delete`, `create_dir`). The type argument of `read_file<T>` chooses the result, so `fs.read_file<string>(path)` returns text. Path helpers (`join`, `parent`, `file_name`, `extension`, `temp_dir`) are infallible host-backed path helpers and also live in `norma:fs/path`. Nearly every call that touches the disk fails with `IoFault` (the existence and kind predicates, the path helpers and `glob`, which fails with a `string`, are the exceptions), so the program shape is the one in the boundary section: a `do`/`catch` around a block of file work, with the policy for failure decided once.

`norma:process` exposes the environment of the running program: `argv()`, `read_env(name)` returning `string ∪ none`, `cwd()`, `pid()`, `exit_process(code)` (which returns `never`), and spawn, wait and capture for child processes. `norma:time` is built on the `instant` type, with `parse` and `construct` (both failable, `⇥ string`), accessors such as `year` and `hour`, `render`, `now`, and `sleep`. `norma:random` supplies `random_int(min, max)`, `random_float`, `random_bytes`, `uuid`, and `seed(n)` for repeatable runs.

```fab
import from "norma:console" let console
import from "norma:process" let process
import from "norma:random" let random
import from "norma:time" let time

main {
    console.print(process.read_env("FABER_DEMO_UNSET") coalesce "unset")

    mut string stamp ← ""
    do {
        let instant moment ← time.parse("2026-12-09T08:30:00Z")
        stamp ← "§ §"(time.year(moment), time.render(moment))
    }
    catch err {
        stamp ← "bad time: §"(err)
    }
    console.print(stamp)

    mut string rejected ← ""
    do {
        let instant moment ← time.parse("not a time")
        rejected ← time.render(moment)
    }
    catch err {
        rejected ← "bad time: §"(err)
    }
    console.print(rejected)

    random.seed(7)
    let signed roll ← random.random_int(1, 6)
    console.print("§"(roll ≽ 1 and roll ≼ 6))
}
```

An environment variable is optional by nature, so `read_env` returns an optional and `coalesce` supplies the default; a time string is parsed data, so `parse` is failable and the failure is caught. Choosing the right absence-or-failure form at each call is most of what using Norma well means.

## Math Is in the Language, Not in a Module

Scalar math has no import. Float methods (`x.sin()`, `x.power(y)`, `x.atan2(y)`), the glyph forms (`√ x`), the constant `π`, the operators, and clamping with `x.maximum(lo).minimum(hi)` are all built in, and they work the same on the host and inside kernels. An import of `norma:math` is an error that says so:

```fab reject=E1873
import from "norma:math" let math

main {
    let f64 root ← 2.0
}
```

```fab
import from "norma:console" let console

main {
    let f64 x ← 2.0
    let f64 root ← √ x
    let f32 half_turn ← π
    console.print("§ §"(root, half_turn))
    console.print("§ §"(x.power(10.0), (3.7).maximum(0.0).minimum(1.0)))
}
```

Note how `π` rounds once into the width of the destination it is stored in: `half_turn` is an `f32`, so it holds the `f32` nearest the true value, rather than a rounded `f64` that is rounded again.

## Data Structures and Contracts

`norma:sorted_map` offers `SortedMap<K, V>`, a key-ordered map whose `keys()` come back sorted (`asc` by default, or `desc` through a policy argument), with O(1) lookup. `norma:deque` offers a double-ended queue with `append` and `prepend`. Both are ordinary Faber classes built over the core collections, so they show how a library extends the language without special support.

```fab
import from "norma:console" let console
import from "norma:sorted_map" let sorted_map

main {
    mut map<string, signed> counts ← empty
    counts["pear"] ← 3
    counts["apple"] ← 5
    counts["fig"] ← 1

    let sorted_map.SortedMap<string, signed> ordered ← sorted_map.from_map(counts)
    for from ordered.keys() let key {
        console.print("§=§"(key, ordered.get(key) coalesce 0))
    }
}
```

The loop prints `apple=5`, `fig=1`, `pear=3`, in key order regardless of insertion order, which a plain `map` never promises. The contract modules (`sink`, `order`, `fault`, `value`) define the interfaces and unions that the others share, such as `Sink<T>` for `⇇` and `IoFault` for the boundary; read them with `faber doc` when you implement your own device-like type.

## Finding What You Need

| Need | Command |
| --- | --- |
| list the modules | `faber doc norma` |
| signatures and doc comments for one module | `faber doc norma:fs` |
| runnable examples using a module | `faber corpus search norma:json` |
| what a diagnostic means | `faber explain E1137` |
| which targets support which host features | `faber targets` |

## Summary

| Question | Norma's answer |
| --- | --- |
| How do I import it? | `import from "norma:name" let name`, English module names in every locale |
| Where does it live? | embedded in the binary; the library always matches the compiler |
| How do I/O failures surface? | `⇥ fault.IoFault`, one union across device modules |
| Do I have to handle them? | yes: `do`/`catch`, `⊥ default`, or an enclosing `⇥ E` (`E1137`) |
| Absent versus failed? | `coalesce` for `T ∪ none` (`read_env`, `try_parse`), `⊥` or `catch` for `⇥ E` |
| Where is math? | in the language; `norma:math` is retired (`E1873`) |
| Which formats are built in? | text, JSON, CSV, TOML, S-expressions, encodings |
