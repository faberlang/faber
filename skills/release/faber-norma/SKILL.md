---
name: faber-norma
description: "Find and use all Norma standard-library modules with version-matched signatures."
---

# Norma standard library

Use `faber doc norma` for the module index and `faber doc norma:<module>` for
live signatures of the installed version. Module paths stay English in every
locale (`norma:fs`, `norma:json`, ...); `faber:` is an alias for the same
embedded standard library (`faber:fs` ≡ `norma:fs`). A bare
`import from "norma:fs"` binds `fs` implicitly; add `let alias` to rename or
`let { member }` for selective imports.

## Console output contract

- `console.out ⇇ "§\n"(x)` and `console.err ⇇ "§\n"(x)`: **preferred default**.
  Raw sink write (no newline) that traps on write failure — requires no `⇥`
  channel, so it works directly in infallible helpers.
- `console.print("§"(x))`: appends `\n` and returns `void ⇥ fault.IoFault`.
- `console.out.sink("§\n"(x))`: raw write returning `void ⇥ fault.IoFault`.
- TTY helpers: `stdin_is_tty()`, `stdout_is_tty()`, `stderr_is_tty()`,
  `tty_size()`, `tty_raw(bool)`, `tty_key()`.

## User-facing modules (26)

| Family | Module | Key entry points |
| --- | --- | --- |
| Devices | `norma:console` | `out`/`err` sinks (`⇇`), `print`, `read_line`, `read_bytes`, TTY helpers |
| Devices | `norma:fs` (+ `fs/path`, `fs/lock`) | `read_file<T>`, `read_bytes`, `Reader`/`reader`, `write_file_durably`, `digest_file`, `create_temp_dir`, `fs/lock.with_lock`, `stat`, `glob` |
| Devices | `norma:process` | `argv`, `script_path`, `read_env`, `cwd`, `exit_process`, `capture`/`capture_with`, `spawn`/`spawn_with` |
| Devices | `norma:time` | `now() → instant<ns>`, `Ticker`/`interval`, `parse`, `render`, `construct`, `sleep`, `monotonic` |
| Devices | `norma:random` | `random_int`, `random_float`, `random_bytes`, `uuid`, `seed` |
| Devices | `norma:net` (+ `net/unix`) | TCP `listen`/`connect`; Unix-domain `net/unix` (`listen_unix`, `connect_unix`) |
| Devices | `norma:http` (+ `http/sse`) | HTTP client/server, headers, chunked codec, `http/sse` (`Event`, `parse`, `stringify`) |
| Devices | `norma:websocket` | WebSocket client and HTTP-upgrade accept |
| Devices | `norma:db` | SQLite `open`, `query`, `Connection`, `Transaction`, `RowCursor`; errors use **`class DbFault`** (not a union) |
| Devices | `norma:machine` | `sample(deadline_ms) → Sample ⇥ fault.IoFault` (CPU cores, memory, top procs) |
| Wire & crypto | `norma:text` | `reverse`, `chars`, `count`, `split_n`, UTF-8 byte encode/decode (use `list.join(sep)` for joining) |
| Wire & crypto | `norma:json` | `parse` (`⇥ string`), `try_parse` (`json ∪ none`), `stringify`, `stringify_pretty(doc, indent)` |
| Wire & crypto | `norma:csv` | `parse`, `stringify`, streaming `Decoder` and `Reader`/`reader(fs.Reader, chunk_size)` |
| Wire & crypto | `norma:toml`, `norma:sexp`, `norma:encoding` | TOML/S-expr codecs; base64/hex/URL encodings |
| Wire & crypto | `norma:crypto` | `digest<via Alg>`, `hmac<via Alg>`, `verify_ed25519(pk, msg, sig)` |
| Containers | `norma:sorted_map`, `norma:deque` | Key-ordered `SortedMap<K, V>`; double-ended `Deque<T>` (`deque.empty<T>()`, `append`, `prepend`) |
| Contracts | `norma:sink`, `norma:order`, `norma:fault`, `norma:value` | `Sink<T>`, `Order`, `IoFault` union, dynamic `value` helpers |
| Compute | `norma:tensor`, `norma:vector`, `norma:kernel` | Native tensor/vector/kernel helper bridges (scalar math is built-in; `norma:math` is retired `E1873`) |

`faber doc norma` also lists 9 compiler/IR/emitter namespaces (`emitter`, `ir/*`,
`hir`, `mir`, `air`, `kir`, `lir`, `isa`, `object/*`) for building emitters and
IR tooling. Handle failable calls (`E1137`) with `do`/`catch`, `⊥`, or `⇥ E`;
most device modules fail with `fault.IoFault` (`norma:db` uses `DbFault`).

## Reading a file

```fab
import from "norma:console"
import from "norma:fs"

main {
    mut string output ← ""
    do {
        output ← fs.read_file<string>("input.txt")
    }
    catch err {
        output ← "§"(err)
    }
    console.out ⇇ "§\n"(output)
}
```

## JSON roundtrip with local recovery

```fab
import from "norma:console"
import from "norma:json"

@ json
class Payload {
    @ json { name = "wire_name" }
    mut string name
}

main {
    let json literal ← { "wire_name": "Ada", "items": [1, { "ok": true }] }
    let value broad ↤ literal
    let json narrowed ↤ broad
    let Payload payload ↤ narrowed
    let json encoded ↤ payload
    let string wire ← json.stringify(encoded)
    let json ∪ none maybe ← json.try_parse(wire)
    console.out ⇇ "§ § §\n"(payload.name, wire, maybe)

    mut string roundtrip_name ← ""
    do {
        let json reparsed ← json.parse(wire)
        let Payload roundtrip ↤ reparsed
        roundtrip_name ← roundtrip.name
    }
    catch err {
        roundtrip_name ← "§"(err)
    }
    console.out ⇇ "§\n"(roundtrip_name)
}
```
