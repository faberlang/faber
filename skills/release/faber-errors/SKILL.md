---
name: faber-errors
description: "Handle failable calls, error channels, union-collecting do/catch, prelude faults, and fatal errors."
---

# Errors and recovery

A function declares `→ T ⇥ E` for its success value and checked recoverable
error type, and raises with `throw err` (or guarded `throw err if cond`,
`require cond throw err`, `reject cond throw err`). Leaving a failable call
unhandled in a function without a compatible `⇥` channel is `E1137`; directly
in `main`, an unhandled failable call aborts at runtime.

## Four recovery forms

- **Propagate:** declare `→ R ⇥ E` on the enclosing function (or declare a
  direct `@ conversion fn adapt(E1 e) → E2` so `⇥ E1` calls propagate
  automatically into `⇥ E2`; missing conversion is `E1136`).
- **Inline fallback (`⊥`):** `call() ⊥ fallback` yields `fallback` only on
  failure; for failable `void` calls use `⊥ pass` (`flush() ⊥ pass`). Never
  confuse `⊥` (error channel `⇥ E`) with `coalesce` (optional `T ∪ none`).
- **Scoped union-collecting handler (`do / catch` or `if / catch`):**
  `do { … } catch err { … }` (and `if cond { … } catch err { … }`) catches
  failures from the block. Mixing failable calls with **distinct** error types
  inside one `do`/`catch` merges them into a matchable union (e.g.
  `string ∪ IndexFault` or `string ∪ fault.IoFault`) — match variants directly
  with `match err`. (`E0879` applies only to monomorphic error sinks, not
  multi-error `do`/`catch`.)
- **Reify as data (`trap`):** `let _ r ← trap { call() }` returns
  `trapped<R, E>` with variants `returned` and `thrown`.
- **Deferred kernel faults:** `do batch { … } catch e { … }` and
  `do device { … } catch e { … }` defer recoverable kernel faults to `catch`.

## Five built-in prelude fault unions (no import needed)

| Union | Covers | Example variants |
| --- | --- | --- |
| `ConversionFault` | `↦` / `↤` failures | `Failed { from, to }`, `OutOfRange { from, to }` |
| `IndexFault` | `.at(i)`, `.slice(a, b)` on lists/text/bytes | `NegativeIndex`, `ListIndexOutOfBounds`, `ListWindowOutOfBounds`, `TextIndexOutOfBounds` |
| `MapFault` | keyed/bounded container errors | `MissingKey`, `ChangedDuringIteration`, `PushAtCapacity` |
| `RangeFault` | invalid range bounds/steps | `RangeStep`, `IntervalBoundsMonotonic` (fatal at runtime today) |
| `ArithmeticFault` | integer arithmetic traps | `DivideByZero`, `Overflow`, `ModulusDivideByZero`, `NegativeShiftCount` |

Norma I/O modules use `fault.IoFault` (`import from "norma:fault"`), and
`norma:db` uses class `DbFault`; check live signatures with `faber doc norma:<mod>`.

```fab
import from "norma:console"

class Acct {
    mut signed bal

    fn withdraw(signed n) → signed ⇥ string {
        throw "insufficient" if n ≻ self.bal
        self.bal ← self.bal - n
        return self.bal
    }
}

fn read_slot(list<signed> xs, signed i) → signed ⇥ IndexFault {
    return xs.at(i)
}

fn log_flush(bool broken) → void ⇥ string {
    throw "closed" if broken
}

main {
    mut Acct a ← Acct { bal ← 10 }
    let list<signed> limits ← [5, 10]
    mut string msg ← ""

    do {
        let signed cap ← read_slot(limits, 9)
        let signed left ← a.withdraw(cap)
        msg ← "left=§"(left)
    }
    catch err {
        match err {
            case string let reason {
                msg ← "acct: §"(reason)
            }
            case IndexFault let fault_err {
                msg ← "index: §"(fault_err)
            }
        }
    }

    log_flush(true) ⊥ pass
    console.out ⇇ "§\n"(msg)
    console.out ⇇ "§ §\n"(a.withdraw(1) ⊥ (-1), a.withdraw(99) ⊥ (-1))
}
```

`panic` (or `panic "msg" if cond`) and failed `assert` terminate execution
immediately; neither `catch` nor `trap` intercepts them.
