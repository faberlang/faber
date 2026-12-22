# Errors and Recovery

Faber separates **recoverable failure** from **fatal defects** at the type level. A recoverable failure is part of a function's contract and must be accounted for at every call site; a fatal defect (`panic` or a failed `assert`) signals a violated invariant and terminates execution without unwinding through recovery handlers.

## The Dual-Channel Model

A failable function declares both its normal return type and its checked error channel:

$$f : A \longrightarrow (R \;\mid\; E), \qquad \text{written} \quad \texttt{fn } f(A\ x) \;\texttt{→}\; R \;\texttt{⇥}\; E.$$

Evaluating $f(x)$ exits along exactly one of two disjoint channels:

- **Normal return** (`→ R`): returns a value of type $R$ via `return`.
- **Checked error** (`⇥ E`): exits with a value of type $E$ via `throw`, `require ... throw`, or `reject ... throw`.

Unlike wrapper types in languages that encode failure inside the return slot, the two channels remain distinct until a caller explicitly decides how to handle the error channel. Leaving a failable call unhandled in a function without a compatible `⇥ E` channel is a compile-time error (`E1137`); an unhandled failable call directly inside `main` aborts at runtime unless handled locally.

## Choosing a Handling Form

At any call site of a function returning `→ R ⇥ E`, four recovery forms are available, ordered from lightest to most explicit:

| Form | Syntax | Result | When to use |
| --- | --- | --- | --- |
| Propagate | Enclosing `→ R' ⇥ E` | Forwards $E$ upward | Caller cannot meaningfully recover locally |
| Inline fallback | `call() ⊥ fallback` | Value of type $R$ | Single call with a clean default value |
| Scoped handler | `do { ... } catch e { ... }` | Runs recovery block | Multi-step sequence sharing one error type $E$ |
| Value capture | `trap { ... }` | `trapped<R, E>` | Need to store, return, or match both exits as data |

Do not confuse `⊥` with optional `coalesce`: `⊥` intercepts a thrown error on the `⇥` channel, whereas `coalesce` handles an absent optional value.

## Recoverable Guards, Scoped Recovery, and Defaults

Preconditions that callers can reasonably violate belong on the checked error channel using `require cond throw err` or `reject cond throw err`. Inside a `do { ... } catch e { ... }` block, every failable call must share the same error type (`E0879`): compute or bind results inside the block, then perform I/O (which carries its own fault type, such as `IoFault` from `norma:fault`) outside.

```fab
import from "norma:console" let console

class Account {
    mut signed balance

    fn withdraw(signed amount) → signed ⇥ string {
        reject amount ≼ 0 throw "amount must be positive"
        require amount ≼ self.balance throw "insufficient funds"

        self.balance ← self.balance - amount
        return self.balance
    }
}

main {
    mut Account account ← Account { balance ← 100 }
    mut string summary ← ""

    do {
        let signed after_first ← account.withdraw(35)
        let signed after_second ← account.withdraw(90)
        summary ← "balances: §, §"(after_first, after_second)
    }
    catch err {
        summary ← "declined: §"(err)
    }

    console.print(summary)
    console.print("fallback ok: §"(account.withdraw(15) ⊥ (-1)))
    console.print("fallback err: §"(account.withdraw(200) ⊥ (-1)))
}
```

## Reifying Exits as Values with `trap`

When a caller needs to inspect, store, or return both outcomes as ordinary data, `trap { ... }` collapses the dual-channel exit into a tagged sum (coproduct):

$$(\to R \mid \texttt{⇥}\ E) \;\leadsto\; \mathrm{trapped}\langle R, E \rangle = \mathrm{returned}(R) \;\sqcup\; \mathrm{thrown}(E).$$

Because the sum is tagged by variant (`returned` vs. `thrown`) rather than an untagged type union, $R = E$ is completely unambiguous. Destructure a `trapped<R, E>` value exhaustively with `match` on its variant tags:

```fab
import from "norma:console" let console

fn parse_even(signed n) → signed ⇥ string {
    reject n % 2 ≢ 0 throw "expected an even integer"
    return n / 2
}

main {
    let _ result ← trap {
        parse_even(7)
    }

    match result {
        case returned let half {
            console.print("half: §"(half))
        }
        case thrown let reason {
            console.print("rejected: §"(reason))
        }
    }
}
```

## Checked Recovery vs. Fatal Invariants

- Use `require` / `reject` / `throw` (with `⇥ E`) for expected failure modes — invalid input, missing files, depleted balances, or network timeouts. Standard-library fault types live in `norma:fault` (inspect live module signatures with `faber doc norma:fs` or `faber doc norma:fault`).
- Use `assert` and `panic` only for impossible internal states. Neither `catch` nor `trap` intercepts them.
- See the reference entries for `throw`, `catch`, `trap`, `trapped`, `require`, `reject`, and `⊥` in Part II for exact grammar productions, recommended patterns, and diagnostic codes (`E0870`, `E0879`, `E1137`).
