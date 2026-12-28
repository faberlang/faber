# Errors and Recovery

Faber separates **recoverable failure** from **fatal defects** at the type level. A recoverable failure is part of a function's contract and must be accounted for at every call site; a fatal defect (`panic` or a failed `assert`) signals a violated invariant and terminates execution without unwinding through recovery handlers.

## The Dual-Channel Model

A failable function declares both its normal return type and its checked error channel:

$$f : A \longrightarrow (R \;\mid\; E), \qquad \text{written} \quad \texttt{fn } f(A\ x) \;\texttt{→}\; R \;\texttt{⇥}\; E.$$

Evaluating $f(x)$ exits along exactly one of two disjoint channels:

- **Normal return** (`→ R`): returns a value of type $R$ via `return`.
- **Checked error** (`⇥ E`): exits with a value of type $E$ via `throw`, same-line guarded `throw err if cond`, `require ... throw`, or `reject ... throw`.

Leaving a failable call unhandled in a function without a compatible `⇥ E` channel is a compile-time error (`E1137`); an unhandled failable call directly inside `main` aborts at runtime unless handled locally.

## Choosing a Handling Form

At any call site of a function returning `→ R ⇥ E`, four recovery forms are available, ordered from lightest to most explicit:

| Form | Syntax | Result | When to use |
| --- | --- | --- | --- |
| Propagate | Enclosing `→ R' ⇥ E` (or `@ conversion`) | Forwards $E$ upward | Caller delegates recovery to its caller |
| Inline fallback | `call() ⊥ fallback` / `call() ⊥ pass` | Value of type $R$ (or `void`) | Single call with a clean default or `pass` discard |
| Scoped handler | `do { ... } catch e { ... }` or `if c { ... } catch e { ... }` | Runs recovery block | Multi-step sequence; collects distinct error types into a union |
| Value capture | `trap { ... }` | `trapped<R, E>` | Need to store, return, or match both exits as data |

Never confuse `⊥` with optional `coalesce`: `⊥` intercepts a thrown error on `⇥ E`, whereas `coalesce` handles an absent optional `T ∪ none`. For a failable `void` call whose error you intentionally ignore, write `call() ⊥ pass`.

## Union-Collecting `do / catch` and Prelude Fault Unions

A `do { ... } catch err { ... }` block (and its `if cond { ... } catch err { ... }` shorthand) uses a **union-collecting catch slot**: if the body calls one function throwing `string` and another throwing `IndexFault` (or `fault.IoFault`), `err` receives the merged union type `string ∪ IndexFault` and can be dispatched directly with `match err`. (`E0879` occurs only at monomorphic error sinks that require one exact error type, not in multi-error `do`/`catch`.)

Five built-in fault unions live in the implicit prelude (no import required) and can be named in `⇥` signatures and matched with `match`:

| Prelude union | Variants |
| --- | --- |
| `ConversionFault` | `Failed { string from, string to }`, `OutOfRange { string from, string to }` |
| `IndexFault` | `NegativeIndex`, `ListIndexOutOfBounds`, `ListWindowOutOfBounds`, `TextIndexOutOfBounds`, `TextWindowOutOfBounds`, `BytesIndexOutOfBounds`, `TensorStoreOutOfBounds` |
| `MapFault` | `MissingKey`, `ChangedDuringIteration`, `PushAtCapacity` |
| `RangeFault` | `RangeStep`, `IntervalStep`, `IntervalBoundsMonotonic`, `IntervalClampEmpty` *(currently fatal traps at runtime)* |
| `ArithmeticFault` | `DivideByZero`, `Overflow`, `ModulusDivideByZero`, `NegativeShiftCount`, `ShiftCountTooLarge`, `NegativeExponent` |

```fab run
+++ faber
import from "norma:console"

class Account {
    mut signed balance

    fn withdraw(signed amount) → signed ⇥ string {
        reject amount ≼ 0 throw "amount must be positive"
        require amount ≼ self.balance throw "insufficient funds"

        self.balance ← self.balance - amount
        return self.balance
    }
}

fn read_limit(list<signed> limits, signed tier) → signed ⇥ IndexFault {
    return limits.at(tier)
}

fn audit_flush(bool broken) → void ⇥ string {
    throw "audit pipe closed" if broken
}

main {
    mut Account account ← Account { balance ← 100 }
    let list<signed> limits ← [35, 90]
    mut string summary ← ""

    # Union-collecting do/catch merges string and IndexFault into string ∪ IndexFault
    do {
        let signed first ← account.withdraw(read_limit(limits, 0))
        let signed second ← account.withdraw(read_limit(limits, 5))
        summary ← "balances: §, §"(first, second)
    }
    catch err {
        match err {
            case string let reason {
                summary ← "declined: §"(reason)
            }
            case IndexFault let fault_err {
                summary ← "bad tier: §"(fault_err)
            }
        }
    }

    audit_flush(true) ⊥ pass
    console.out ⇇ "§\n"(summary)
    console.out ⇇ "fallback ok: §\n"(account.withdraw(15) ⊥ (-1))
    console.out ⇇ "fallback err: §\n"(account.withdraw(200) ⊥ (-1))
}

+++ text stdout
bad tier: [ERR019] array index out of bounds
fallback ok: 50
fallback err: -1
```

## Automatic Error Translation with `@ conversion`

When a function declares a domain error union `⇥ AppError` and calls helpers throwing narrower error types (`⇥ IndexFault`, `⇥ fault.IoFault`), declare a direct `@ conversion` function from the narrower error to `AppError`. The compiler inserts the conversion on propagation automatically (without one, propagating a different error type fails with `E1136`):

```fab run
+++ faber
import from "norma:console"

union AppError {
    BadIndex {
        string detail
    },
    Rejected {
        string detail
    }
}

@ conversion
fn from_index(IndexFault f) → AppError {
    return variant BadIndex { detail ← "§"(f) }
}

fn read_slot(list<signed> xs, signed i) → signed ⇥ IndexFault {
    return xs.at(i)
}

fn load_item(list<signed> xs, signed i) → signed ⇥ AppError {
    return read_slot(xs, i)
}

main {
    let list<signed> xs ← [10, 20]
    mut string note ← "ok"

    if xs.length() ≻ 0 {
        let signed v ← load_item(xs, 9)
        note ← "§"(v)
    }
    catch err {
        match err {
            case BadIndex let detail {
                note ← "app index: §"(detail)
            }
            case Rejected let detail {
                note ← detail
            }
        }
    }
    console.out ⇇ "§\n"(note)
}

+++ text stdout
app index: [ERR019] array index out of bounds
```

## Reifying Exits as Values with `trap`

When a caller needs to inspect, store, or return both outcomes as ordinary data, `trap { ... }` collapses the dual-channel exit into a tagged sum:

$$(\to R \mid \texttt{⇥}\ E) \;\leadsto\; \mathrm{trapped}\langle R, E \rangle = \mathrm{returned}(R) \;\sqcup\; \mathrm{thrown}(E).$$

Because the sum is tagged (`returned` vs. `thrown`), $R = E$ is completely unambiguous:

```fab run
+++ faber
import from "norma:console"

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
            console.out ⇇ "half: §\n"(half)
        }
        case thrown let reason {
            console.out ⇇ "rejected: §\n"(reason)
        }
    }
}

+++ text stdout
rejected: expected an even integer
```

## Deferred Kernel Faults (`do batch` / `do device`)

Device kernels launched asynchronously inside `do batch { ... } catch err { ... }` or `do device { ... } catch err { ... }` defer recoverable kernel faults to the owning `catch` handler at the block's exit (or earlier if a host read synchronizes device memory). Fatal device faults remain uncatchable. See the kernels chapter for complete device-region rules.

## Checked Recovery vs. Fatal Invariants

- Use `require` / `reject` / `throw` (and `throw err if cond`) with `⇥ E` for expected failure modes — invalid input, missing files (`fault.IoFault` from `norma:fault`), database faults (`DbFault` from `norma:db`), or index/conversion errors.
- Use `assert` and `panic` (or `panic "msg" if cond`) only for impossible internal states. Neither `catch` nor `trap` intercepts them.
- See Part II (`faber explain throw`, `catch`, `trap`, `require`, `reject`, `⊥`) for exact grammar productions and diagnostic codes (`E0870`, `E0879`, `E1136`, `E1137`).
