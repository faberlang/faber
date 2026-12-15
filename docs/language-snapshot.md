# Language snapshot

```fab
import from "norma:console"

class Point {
    let int x
    let int y
}

fn divide(int a, int b) → int ⇥ string {
    if b ≡ 0 then throw "division by zero"

    return a / b
}

@ public
kernel halve(tf32[4] x) relaxed → tf32[4] {
    return x / 2.0
}

main {
    let Point p ← Point { x ← 10, y ← 20 }
    let int q ← divide(p.y, p.x) ⊥ 0
    console.print("quotient = §"(q))
    let tf32[4] x ← [1.0, 2.0, 3.0, 4.0] ↦ tf32[4]
    console.print("§"(halve(x)))
}
```
