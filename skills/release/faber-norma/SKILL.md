---
name: faber-norma
description: "Find and use common Norma modules with version-matched signatures."
---

# Norma quick start

Use `faber doc norma` for the module index and `faber doc norma:<module>`
for the live signatures of the installed version. Module paths stay English
in all reader locales; member names follow the locale. Import a namespace with
`import from "norma:fs" let fs`, or individual members with
`import from "norma:console" let { print }`. The core guide has a complete
console example. Handle failable calls (`E1137`) with `do`/`catch`, `⊥`, or a
compatible `⇥` channel; do not assume every module uses the same error type.
In particular, `console.print` fails with `fault.IoFault` — calling it inside a
helper function outside `main` requires `⇥ fault.IoFault`, `do`/`catch`, or `⊥`.

| Module | Starting point |
| --- | --- |
| `norma:console` | `console.print(...)` / `write_line(...)` output (`⇥ fault.IoFault`); `read_line()` returns optional input. |
| `norma:fs` | `read_file` into a typed `string`, `read_bytes`, `read_lines`, and write operations. File operations can fail. |
| `norma:process` | `argv()` for arguments, `exit_process(code)` for exit status, `read_env(name)` for optional env, `cwd()` for working directory. |
| `norma:text` | `join(segments, separator)`, `reverse`, `chars`; string methods cover trim/split/case. |
| `norma:json` | `parse(wire)` is failable; `try_parse(wire)` returns an optional; `stringify(document)` renders JSON. |
| `norma:csv` | `parse(wire)` yields rows of strings; `stringify(rows)` renders them. |
| `norma:time` | `now()`, `parse(wire)` and `render(instant)`; parsing may fail. |
| Scalar math | Built-in float methods, `π`, operators, and `x.maximum(lo).minimum(hi)`. |

For complete examples, search `faber corpus search norma:fs` or the relevant
module. File formats and I/O errors matter: never silently replace a failed read
with an empty document unless that is the application's intended policy.

## Reading a file

Read text with `read_file<string>` and handle the I/O error at the boundary:

```fab
import from "norma:console" let console
import from "norma:fs" let fs

main {
    mut string output ← ""
    do {
        output ← fs.read_file<string>("input.txt")
    }
    catch err {
        output ← "§"(err)
    }
    console.print(output)
}
```

## JSON with local recovery

This complete example serializes a document, parses it back and handles a
parse or conversion error without confusing it with an optional:

```fab
import from "norma:console" let console
import from "norma:json" let json

@ json
class Payload {
    @ json { name = "wire_name" }
    mut string name
}

main {
    let json literal ← { "wire_name": "Ada", "items": [1, { "ok": true }] }
    let value broad ← literal ↦ value
    let json narrowed ← broad ↦ json
    let Payload payload ← narrowed ↦ Payload
    let json encoded ← payload ↦ json
    let string wire ← json.stringify(encoded)
    let json ∪ none tentativa ← json.try_parse(wire)
    console.print(payload.name)
    console.print(wire)
    console.print("§"(tentativa))

    mut string roundtrip_name ← ""
    do {
        let json reparsed ← json.parse(wire)
        let Payload roundtrip ← reparsed ↦ Payload
        roundtrip_name ← roundtrip.name
    }
    catch err {
        roundtrip_name ← "§"(err)
    }
    console.print(roundtrip_name)
}
```
