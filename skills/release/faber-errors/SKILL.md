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
class Acct {
    mut int bal

    fn withdraw(int n) → int ⇥ string {
        if n ≻ self.bal {
            throw "insufficient"
        }

        self.bal ← self.bal - n
        return self.bal
    }
}

main {
    mut Acct a ← Acct { bal = 10 }

    do {
        print a.withdraw(3)
        print a.withdraw(30)
    }
    catch e {
        print "caught §"(e)
    }

    print a.withdraw(1) ⊥ (-1)
    print a.withdraw(99) ⊥ (-1)
}
```

`panic` and a failed `assert` terminate execution; `catch` does not recover
them. `require condition throw error` and `reject condition throw error`
are recoverable checks and need a `⇥` channel. The error type is not a
fallback value. Norma operations such as file I/O can fail; check their live
signatures with `faber doc norma:fs` and account for the declared error type.

