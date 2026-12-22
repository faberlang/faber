---
name: faber-errors
description: "Handle failable calls, error channels, defaults, and fatal errors."
---

# Errors and recovery

A function declares `→ T ⇥ E` for its success value and recoverable error
type. It can `throw` a value of E. A caller can propagate through a compatible
error channel or handle the call locally. `do { ... } catch err { ... }`
handles a block; `call() ⊥ fallback` handles one call and yields the fallback
only on failure. Do not confuse `⊥` with optional `coalesce`: the latter
handles absence, not a thrown error. A missing handler in a function without a compatible error channel is
reported as E1137; add a handler, default, or compatible channel. An unhandled
failable call directly in `main` aborts instead; handle it for recovery. This example covers both recovery forms:

```fab
import from "norma:console" let console

class Acct {
    mut signed bal

    fn withdraw(signed n) → signed ⇥ string {
        if n ≻ self.bal {
            throw "insufficient"
        }

        self.bal ← self.bal - n
        return self.bal
    }
}

main {
    mut Acct a ← Acct { bal ← 10 }
    mut string msg ← ""

    do {
        let signed first ← a.withdraw(3)
        let signed second ← a.withdraw(30)
        msg ← "§, §"(first, second)
    }
    catch e {
        msg ← "caught §"(e)
    }

    console.print(msg)
    console.print("§"(a.withdraw(1) ⊥ (-1)))
    console.print("§"(a.withdraw(99) ⊥ (-1)))
}
```

Do not mix failable calls with **different** error types inside a single
`do { ... } catch err { ... }` block (`E0879`): for example, `a.withdraw(...)`
throws `string` while `console.print(...)` throws `fault.IoFault`. Compute or
bind inside `do`/`catch`, then print outside (or handle each call separately).

`panic` and a failed `assert` terminate execution; `catch` does not recover
them. `require condition throw error` and `reject condition throw error`
are recoverable checks and need a `⇥` channel. The error type is not a
fallback value. Norma operations such as file I/O can fail; check their live
signatures with `faber doc norma:fs` and account for the declared error type.

