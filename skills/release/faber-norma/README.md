# Standard Library (`norma:*`)

Norma is Faber's standard library: a flat set of modules for talking to the host (console, files, processes, clocks, networks, SQLite, machine snapshots), for reading and writing wire formats and cryptography (text, JSON, CSV, TOML, S-expressions, encodings, SHA-2/HMAC/Ed25519), and for additional containers and contracts. It is written in Faber itself and **embedded in the `faber` binary**, so `norma:...` imports (and their equivalent `faber:...` provider alias) need no installation or network access.

> Per-module signatures evolve between releases, so treat `faber doc norma` and `faber doc norma:<module>` as the live reference, and `faber corpus search norma:<module>` for verified runnable programs.

## Modules Are Flat, English-Named, and Locale-Neutral

A module is addressed as `norma:name` (or `norma:name/part` for submodules such as `norma:fs/lock`, `norma:fs/path`, `norma:net/unix`, `norma:http/sse`), and `faber:<module>` is an accepted provider alias for the same embedded library. Module paths stay English in every reader locale (`E1739` rejects translated module paths).

A bare `import from "norma:fs"` binds the implicit namespace `fs` automatically; write `import from "norma:fs" let files` only to rename it, or `import from "norma:console" let { print }` to import selected members.

| Family | User-facing modules (26) | Character |
| --- | --- | --- |
| **Devices** (host boundary) | `console`, `fs` (`fs/path`, `fs/lock`), `process`, `time`, `random`, `net` (`net/unix`), `http` (`http/sse`), `websocket`, `db`, `machine` | Host I/O, databases, clocks, and telemetry; most fail with `fault.IoFault` (`db` uses **`class DbFault`**, not a union) |
| **Wire formats & crypto** | `text`, `json`, `csv`, `toml`, `sexp`, `encoding`, `crypto` | Pure Faber; SHA-2/HMAC/`verify_ed25519`, streaming CSV, pretty JSON |
| **Data structures** | `sorted_map`, `deque` | Key-ordered map and double-ended queue |
| **Contracts** | `sink`, `order`, `fault`, `value` | Shared interfaces (`Sink<T>`) and fault/value types |
| **Compute support** | `tensor`, `vector`, `kernel` | Bridges for shaped compute kernels |

Scalar math is built into the core language, so `norma:math` is retired (`E1873`).

> **Compiler, IR, and emitter namespaces in `faber doc norma`:** Running `faber doc norma` also lists 9 compiler-tooling namespaces — `emitter`, `ir/*`, `hir`, `mir`, `air`, `kir`, `lir`, `isa`, and `object/*` (ELF/Mach-O object writers). Those modules exist for authoring external emitters, IR analyzers, and code-generation tools in Faber itself; ordinary applications only need the 26 user-facing modules above.

## The Boundary: Typed Faults and Console Sinks

Most host I/O modules fail with `fault.IoFault` (`import from "norma:fault"`), a closed union with one variant per failure kind (`NotFound`, `Permission`, `TimedOut`, `ConnectionRefused`, `Closed`, ...), each carrying the offending path or address. `norma:db` instead throws `DbFault`, which is a **`class`** (carrying `kind`, `operation`, and optional `source`, `row`, `column`, `message` fields — read fields directly rather than `match`ing variants).

Choose the `norma:console` output form that fits the function's error contract:

| Form | Newline | Error channel | Notes |
| --- | --- | --- | --- |
| `console.out ⇇ "§\n"(x)` | raw | traps on failure (no `⇥`) | preferred default; works inside infallible helpers (`console.err ⇇` for stderr) |
| `console.print("§"(x))` | appends `\n` | `⇥ fault.IoFault` | checked line write (`console.warn_line` for stderr) |
| `console.out.sink("§\n"(x))` | raw | `⇥ fault.IoFault` | checked raw write for explicit broken-pipe recovery |

`norma:console` also provides `read_line()` (`string ∪ none`), `read_bytes(n)`, and TTY helpers (`stdin_is_tty`, `stdout_is_tty`, `stderr_is_tty`, `tty_size`, `tty_raw`, `tty_key`). The same `⇇` operator delivers items to any `Sink<T>`, including `sink.Collector` for capturing output in tests.

```fab run
+++ faber
import from "norma:console"
import from "norma:fault"

fn emit_banner(string title) → void {
    console.out ⇇ "== § ==\n"(title)
}

fn checked_line(string text) → void ⇥ fault.IoFault {
    console.print(text)
}

main {
    emit_banner("report")
    mut string status ← "ok"
    do {
        checked_line("written with IoFault check")
    }
    catch err {
        status ← "console failed"
    }
    console.out ⇇ "status: §\n"(status)
}

+++ text stdout
== report ==
written with IoFault check
status: ok
```

## Wire Formats and Cryptography

- **`norma:json`:** `parse(wire)` (`json ⇥ string`), `try_parse(wire)` (`json ∪ none`), `stringify(doc)` (sorted object keys), and `stringify_pretty(doc, indent)`. Mark classes `@ json` (with optional `@ json { name = "wire_name" }` field renames) to convert with `↦` / `↤`.
- **`norma:csv`:** `parse(wire)`, `stringify(rows)`, plus streaming `csv.Decoder` (byte-by-byte `.push(b)` / `.finish()`) and `csv.Reader` (`csv.reader(fs.Reader, chunk_size)`).
- **`norma:text`, `norma:toml`, `norma:sexp`, `norma:encoding`:** text helpers (`reverse`, `chars`, `count`, `split_n` — note joining a `list<string>` uses the built-in `documents.join("\n")` method), TOML/S-expression codecs, and binary/text encodings.
- **`norma:crypto`:** native `digest<via Alg>(bytes)`, `hmac<via Alg>(key, bytes)`, and `verify_ed25519(public_key, message, signature) → bool`.

```fab run
+++ faber
import from "norma:console"
import from "norma:csv"
import from "norma:json"

@ json
class Person {
    mut string name
    mut signed age
}

fn encode(list<string> row) → string ⇥ string {
    let signed age ↤ row[1] ⊥ (-1)
    reject age ≺ 0 throw "bad age for §"(row[0])
    let Person person ← Person { name ← row[0], age ← age }
    let json doc ↤ person
    return json.stringify(doc)
}

main {
    let list<list<string>> rows ← csv.parse("ada,36\ngrace,45\nlin,x")
    mut list<string> documents ← empty
    for from rows let row {
        do {
            documents.append(encode(row))
        }
        catch err {
            console.out ⇇ "skipped: §\n"(err)
        }
    }
    console.out ⇇ "§\n"(documents.join("\n"))
    console.out ⇇ "§\n"(csv.stringify([["a", "b"], ["c", "d"]]))
}

+++ text stdout
skipped: bad age for lin
{"age":36,"name":"ada"}
{"age":45,"name":"grace"}
a,b
c,d
```

## Files, Processes, Networking, Time, and Telemetry

- **`norma:fs` (+ `fs/path`, `fs/lock`):** `read_file<string|list<string>|list<b8>>`, `read_bytes`, `read_lines`, streaming `fs.Reader` (`fs.reader(path)`), `write_file`, crash-safe atomic `write_file_durably` / `write_bytes_durably`, `digest_file`, `create_temp_dir`, `stat`, `list_dir`, `glob` (`⇥ string`), path helpers (`join`, `parent`, `file_name`, `extension`, `temp_dir`), and advisory locking in `norma:fs/lock` (`acquire`, `release`, `with_lock`).
- **`norma:process`:** `argv()`, `script_path()` (`string ∪ none` for `fsh` scripts), `read_env(name)` (`string ∪ none`), `cwd()`, `chdir`, `pid()`, `exit_process(code)` (`→ never`), plus `spawn`/`spawn_with` and `capture`/`capture_with`.
- **`norma:time`:** `now() → instant<ns>`, periodic `Ticker` via `time.interval(ms)`, `parse` / `construct` (`⇥ string`), `render`, calendar accessors (`year`, `month`, `day`, `hour`, ...), `monotonic()`, and `sleep(ms)`.
- **`norma:net` & `norma:http`:** TCP listeners/connections, Unix-domain streams in `norma:net/unix` (`listen_unix`, `connect_unix`), HTTP/1.1 client/server, and Server-Sent Events in `norma:http/sse` (`Event`, `parse`, `stringify`).
- **`norma:machine` & `norma:random`:** `machine.sample(deadline_ms)` snapshots CPU core intervals, host memory, and top processes; `random` supplies `random_int`, `random_float`, `random_bytes`, `uuid`, and `seed`.

```fab run
+++ faber
import from "norma:console"
import from "norma:process"
import from "norma:random"
import from "norma:time"

main {
    console.out ⇇ "§\n"(process.read_env("FABER_DEMO_UNSET") coalesce "unset")

    mut string stamp ← ""
    do {
        let instant moment ← time.parse("2026-12-09T08:30:00Z")
        stamp ← "§ §"(time.year(moment), time.render(moment))
    }
    catch err {
        stamp ← "bad time: §"(err)
    }
    console.out ⇇ "§\n"(stamp)

    random.seed(7)
    let signed roll ← random.random_int(1, 6)
    console.out ⇇ "§\n"(roll ≽ 1 and roll ≼ 6)
}

+++ text stdout
unset
2026 2026-12-09T08:30:00Z
true
```

## Math Is in the Language, Not in a Module

Scalar math needs no import (`√ x`, `x.sin()`, `x.power(y)`, `π`, `x.maximum(lo).minimum(hi)`). Importing `norma:math` is rejected:

```fab reject=E1873
import from "norma:math"

main {
    let f64 root ← 2.0
}
```

```fab run
+++ faber
import from "norma:console"

main {
    let f64 x ← 2.0
    let f64 root ← √ x
    let f32 half_turn ← π
    console.out ⇇ "§ §\n"(root, half_turn)
    console.out ⇇ "§ §\n"(x.power(10.0), (3.7).maximum(0.0).minimum(1.0))
}

+++ text stdout
1.4142135623730951 3.1415927
1024.0 1.0
```

## Data Structures and Contracts

`norma:sorted_map` provides `SortedMap<K, V>` (key-ordered iteration with O(1) lookup), and `norma:deque` provides `Deque<T>` (`deque.empty<T>()`, `.append()`, `.prepend()`). Contract modules (`sink`, `order`, `fault`, `value`) define `Sink<T>` for `⇇` and `IoFault` for device boundaries.

```fab run
+++ faber
import from "norma:console"
import from "norma:sorted_map"

main {
    mut map<string, signed> counts ← empty
    counts["pear"] ← 3
    counts["apple"] ← 5
    counts["fig"] ← 1

    let sorted_map.SortedMap<string, signed> ordered ← sorted_map.from_map(counts)
    for from ordered.keys() let key {
        console.out ⇇ "§=§\n"(key, ordered.get(key) coalesce 0)
    }
}

+++ text stdout
apple=5
fig=1
pear=3
```

## Summary

| Question | Norma's answer |
| --- | --- |
| How do I import it? | bare `import from "norma:name"` (or `faber:name`), English module names in every locale |
| How do I print safely anywhere? | `console.out ⇇ "§\n"(x)` (raw, traps, no `⇥`); `console.print` returns `⇥ fault.IoFault` |
| How do I/O and DB errors surface? | `⇥ fault.IoFault` union on device modules; `⇥ DbFault` **class** on `norma:db` |
| Why are `hir`/`mir`/`isa`/`object/*` in `faber doc norma`? | 9 compiler/IR/emitter namespaces for tooling alongside the 26 user-facing modules |
| Where is math? | built into the language (`√`, `π`, float methods); `norma:math` is retired (`E1873`) |
