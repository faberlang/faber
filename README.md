<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/faber-hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/faber-hero-light.svg" />
  <img alt="Faber — Written by models, read by people" src="assets/faber-hero-light.svg" width="100%" />
</picture>

<p><strong>A programming language designed to be written by language models and read by people — built on uniform mechanical rules and compiling cleanly across CPUs, GPUs, and host languages.</strong></p>

<p>
  <a href="https://faberlang.org/papers/00-introducing-faber/"><img alt="Paper 00: Introducing Faber (PDF)" src="https://img.shields.io/badge/paper-Introducing%20Faber%20(PDF)-1f4e79?style=flat-square" /></a>
  <a href="https://github.com/faberlang/faber/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/faberlang/faber/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/faberlang/releases/releases/latest"><img alt="Latest Release" src="https://img.shields.io/github/v/release/faberlang/releases?style=flat-square&label=release&color=c48a3a" /></a>
  <a href="https://faberlang.org"><img alt="Docs" src="https://img.shields.io/badge/docs-faberlang.org-0284c7?style=flat-square" /></a>
  <a href="#license-and-authorship"><img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-334155?style=flat-square" /></a>
</p>

<p>
  <a href="https://faberlang.org/papers/00-introducing-faber/"><strong>Paper 00</strong></a> ·
  <a href="#what-it-looks-like"><strong>Tour</strong></a> ·
  <a href="https://faberlang.org/examples/"><strong>Examples (14 locales)</strong></a> ·
  <a href="#design-tenets"><strong>Design Tenets</strong></a> ·
  <a href="#targets"><strong>Targets</strong></a> ·
  <a href="#install"><strong>Install</strong></a> ·
  <a href="#what-is-in-this-repository"><strong>Repo Map</strong></a> ·
  <a href="#status"><strong>Status</strong></a> ·
  <a href="#contributing"><strong>Contributing</strong></a>
</p>

</div>

---

> [!TIP]
> **Read the introductory technical paper:** [**Paper 00 — *Introducing Faber: A Post-Keyboard Language for Automated Authorship and Human Review* (PDF)**](https://faberlang.org/papers/00-introducing-faber/) · [All technical papers](https://faberlang.org/papers/) · [LaTeX source & verified examples](https://github.com/faberlang/proof/tree/main/papers/00-introducing-faber)

> [!WARNING]
> **Experimental through version 1.** The language changes constantly, and
> breaking changes ship in minor releases. Pin an exact version and see
> [Status](#status) before upgrading.

This README is written for people who design and implement languages. The short
version of what is different:

<table>
<tr>
<td width="50%" valign="top">
<img src="assets/icon-glyphs.svg" width="28" height="28" align="left" alt="" />

**&nbsp; One Glyph, One Meaning**

<br/>

`←` stores, `→` returns, `⇥` is the error channel, `↦` converts, `≡`/`≢` compare, `⋅` is the matrix product. `=` is never assignment and never a run-time comparison.

</td>
<td width="50%" valign="top">
<img src="assets/icon-math.svg" width="28" height="28" align="left" alt="" />

**&nbsp; Ether Math, Store Width**

<br/>

Arithmetic is exact for the whole expression; width policy (`wrapping`, `saturating`, `trapping`) applies once at the store. `/` and `%` floor, ties round to even, and raw bits are never numbers.

</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="assets/icon-errors.svg" width="28" height="28" align="left" alt="" />

**&nbsp; Explicit Everything**

<br/>

Type-first declarations, nullability as a union (`signed ∪ none`), conversions that name how they round or recover (`⊥`), and failure as a typed second return channel (`⇥`).

</td>
<td width="50%" valign="top">
<img src="assets/icon-targets.svg" width="28" height="28" align="left" alt="" />

**&nbsp; Many Targets, One Language**

<br/>

Targets implement Faber; Faber does not bend to its targets. A target that cannot express a feature rejects it by name, never approximates it.

</td>
</tr>
</table>

## What it looks like

Every program below is self-contained and runs out of the box with `faber run`,
`faber test`, or `faber run --device cpu`; the output is shown after each. For
the full 10-program showcase rendered across all **14 bundled reader locales**
(`en`, `de`, `es`, `fr`, `la`, `pt-BR`, `ru`, `ar`, `he`, `hi`, `th-TH`, `vi`,
`zh-Hans`, `zh-Hant`) — plus multi-section IR/Lean proofs, Triga WGSL shaders,
and Cloudflare/Pagina WebAssembly workers — see
**[faberlang.org/examples/](https://faberlang.org/examples/)**.

### Type-first declarations and error channels

Types precede names everywhere, runtime assignment uses `←`, integer division
floors mathematically (`-7 / 2 ≡ -4`), and failable functions declare a typed
error channel after `⇥`. Callers recover inline with `⊥` or handle the union
exhaustively with `do` / `catch` / `match`. Here `signed[32]` is identical to
`i32` and generalizes to arbitrary bit widths up to 65,535 bits.

```fab
import from "faber:console"

union DivError {
    ByZero { i32 numerator },
    Negative { i32 divisor }
}

fn divide(signed[32] dividend, signed[32] divisor) → signed[32] ⇥ DivError {
    if divisor ≡ 0 then throw variant ByZero { numerator = dividend }

    if divisor ≺ 0 then throw variant Negative { divisor = divisor }

    return dividend / divisor
}

fn report(i32 a, i32 b) → string {
    do {
        return "§ / § = §"(a, b, divide(a, b))
    }
    catch err {
        match err {
            case ByZero let n { return "cannot divide § by zero"(n) }
            case Negative let d { return "negative divisor §"(d) }
        }
    }
}

main {
    let signed[32] quotient ← divide(10, 2) ⊥ 0
    let signed[32] fallback ← divide(10, 0) ⊥ -1
    console.out ⇇ "quotient = § · fallback = § · floor = §\n"(quotient, fallback, -7 / 2)
    console.out ⇇ "§\n"(report(84, 2))
    console.out ⇇ "§\n"(report(7, 0))
    console.out ⇇ "§\n"(report(7, -3))
}
```

```text
quotient = 5 · fallback = -1 · floor = -4
84 / 2 = 42
cannot divide 7 by zero
negative divisor -3
```

### Classes and co-located tests (`+++` sections)

Beyond bare scripts, a `.fab` file organizes metadata, source, and unit tests
into explicit `+++` sections. `+++ toml` declares the file locale, `+++ faber`
holds the implementation, and `+++ faber test` runs co-located tests via
Cranelift JIT with `faber test` (a single `.fab` file can also embed licenses,
LaTeX docs, expected stdout, compiler IR snapshots, and Lean proofs — see
[the `.fab` document format](https://faberlang.org/examples/#s03)).

```fab
+++ toml
locale = "en"

+++ faber
@ public
class Bounds {
    let i32 low
    let i32 high
    mut u32 clamped = 0

    fn clamp(i32 value) → i32 {
        if value ≺ self.low {
            self.clamped ↑
            return self.low
        }

        if value ≻ self.high {
            self.clamped ↑
            return self.high
        }

        return value
    }
}

+++ faber test
describe "bounds and list methods" {
    test "clamps values and tracks out-of-range hits" {
        mut Bounds window ← Bounds { low ← 0, high ← 10 }
        assert window.clamp(5) ≡ 5
        assert window.clamp(-3) ≡ 0
        assert window.clamp(42) ≡ 10
        assert window.clamped ≡ 2
        window.clamped ← 0
        assert window.clamped ≡ 0
    }

    test "sorts and sums a mutable list" {
        mut list<u32> scores ← [9, 3, 6]
        scores.append(1)
        assert scores.length() ≡ 4
        assert scores.sorted().sum() ≡ 19
    }
}
```

```sh
faber test bounds.fab
```

```text
2 passed; 0 failed
```

### Mathematical notation and shaped tensors

Mathematical notation is built into the compiler across every reader locale:
exact `π`, complex numbers (`ⅈ`), prefix trig, radicals (`√`, `∛`), true
division (`÷`), infix clamps (`⊔`, `⊓`), rounding brackets (`⌊x⌋`, `⌈x⌉`,
`⌊x⌉`), reduction and quantifier glyphs (`∑`, `∏`, `∀`, `∃`), linear algebra
(`⋅`, `⊺`, `⊙`), fused all-element comparisons (`⊑`), and range inclusion
(`∈`, `⊂`). Tensor shapes are part of the type: a mismatch is a compile error
(`E1154`), not a run-time surprise.

```fab
+++ toml
locale = "en"

+++ faber
import from "faber:console"

main {
    # Exact π, Euler's identity with complex `ⅈ`, prefix trig, and fuzzy equality `≈`.
    let cf64 euler ← (0.0 + π ⅈ).exp() + 1.0
    let bool euler_ok ← euler.abs() ≺ 1e-12
    let bool trig_ok ← cos π ≈ -1.0

    # Radicals (`√`, `∛`), true division (`÷`), infix clamp (`⊔` max, `⊓` min),
    # and rounding brackets (`⌊x⌋` floor, `⌈x⌉` ceil, `⌊x⌉` nearest half-even).
    let f64 hyp ← √ (3.0 * 3.0 + 4.0 * 4.0)
    let f64 cube ← ∛ 27.0
    let f64 half ← 7 ÷ 2
    let f64 clamped ← half ⊔ 0.0 ⊓ 3.0
    let i32 lo ← ⌊half⌋
    let i32 hi ← ⌈half⌉
    let i32 near ← ⌊half⌉

    # Mathematical reduction glyphs: summation (`∑`), product (`∏`),
    # universal quantifier (`∀`), and existential quantifier (`∃`).
    let u32 sum_sq ← ∑ from 1 … 5 let k ∴ k * k
    let u32 fact5 ← ∏ from 1 … 5
    let bool all_pos ← ∀ from 1 … 5 let k ∴ k * k ≻ 0
    let bool has_sixteen ← ∃ from 1 … 5 let k ∴ k * k ≡ 16

    # Linear algebra (`⋅` matmul, `⊺` transpose, `⊙` Hadamard), fused lattice
    # comparison (`⊑`), range membership (`∈`), and range inclusion (`⊂`).
    let tf32[2, 2] mat ↤ [[1.0, 2.0], [3.0, 4.0]]
    let tf32[2, 2] gram ← mat ⋅ mat⊺
    let tf32[2, 2] sq ← mat ⊙ mat
    let bool lattice ← (0.0 ⊑ gram) and (sq ⊑ 20.0)
    let i32 total ← lo + hi + near
    let bool in_bounds ← (total ∈ 1 … 20) and ((1 … 4) ⊂ (0 … 5))

    console.out ⇇ "euler=§ · trig=§ · hyp=§ · cube=§ · clamp=§ · ∑k²=§ · 5!=§ · ∀=§ · ∃=§ · lattice=§ · range=§\n"(euler_ok, trig_ok, hyp, cube, clamped, sum_sq, fact5, all_pos, has_sixteen, lattice, in_bounds)
}
```

```text
euler=true · trig=true · hyp=5.0 · cube=3.0 · clamp=3.0 · ∑k²=55 · 5!=120 · ∀=true · ∃=true · lattice=true · range=true
```

<details>
<summary><strong>Numeric policies, ranges, and infinity</strong> — exact ether math; width and range policy at the store</summary>

Host integer arithmetic computes the exact intermediate value and applies the
destination cell's policy once at the store — never mid-expression (`(200 + 100) / 2`
in a `wrapping<u8>` is `150`, not `44`). Declare `saturating`, `wrapping`, or
`trapping` over inclusive (`…`), half-open (`‥`), or open-ended (`0.0 … ∞`)
ranges, classify IEEE `∞` and `NaN`, or opt into arbitrary-precision integers
with `inf`.

```fab
+++ toml
locale = "en"

+++ faber
import from "faber:console"

main {
    # Exact intermediate arithmetic: overflow policies apply once at the destination store.
    let wrapping<u8> a ← 200
    let wrapping<u8> b ← 100
    let wrapping<u8> mean ← (a + b) / 2

    let u8 lhs ← 90
    let u8 rhs ← 40
    let saturating<u8, 0 … 100> clamped ← lhs + rhs
    let saturating<u8, 0 ‥ 100> half_open ← lhs + rhs
    let wrapping<u8> wrapped ← lhs + rhs + 200
    let trapping<u8, 0 … 100> checked ↤ lhs + rhs ⊥ 100

    # Ranged floats clamp into [lo, hi] (including `0.0 … ∞`) and classify ∞ / NaN.
    let saturating<f64, 0.0 … 1.0> prob ← 1.5
    let saturating<f64, 0.0 … ∞> nonneg ← -2.5
    let f64 unit ← prob
    let f64 pos_inf ← 1.0 ÷ 0.0
    let f64 not_num ← 0.0 ÷ 0.0
    let bool ieee ← unit.finite() and pos_inf.infinite() and not_num.nan()

    # Opt-in unbounded integer `inf` (no silent overflow); narrow back with `↦` + `⊥`.
    let inf huge ← 1000000000000000000000000 + 42
    let u64 narrowed ← huge ↦ u64 ⊥ 0

    console.out ⇇ "mean=§ · clamped=§ · half_open=§ · wrapped=§ · checked=§ · prob=§ · nonneg=§ · ieee=§ · huge=§ · narrowed=§\n"(mean, clamped, half_open, wrapped, checked, prob, nonneg, ieee, huge, narrowed)
}
```

```text
mean=150 · clamped=100 · half_open=99 · wrapped=74 · checked=100 · prob=1.0 · nonneg=0.0 · ieee=true · huge=1000000000000000000000042 · narrowed=0
```

</details>

<details>
<summary><strong>GPU compute kernels and <code>pure static</code> helpers</strong> — one source on <code>--device cpu</code>, <code>--device metal</code>, and <code>--device cuda</code></summary>

Shaped tensors (`tf32[4]`), parallel `kernel` declarations, allocation-free
`pure static` functions and non-capturing closures, and structured reductions
are built into the language. The same source runs on CPU threads with
`--device cpu`, and on Apple Metal or NVIDIA CUDA with `--device metal` /
`--device cuda`. Overlapping writable kernel arguments are rejected at compile
time (`E1559`).

```fab
+++ toml
locale = "en"

+++ faber
import from "faber:console"

# `tf32[4]` is shorthand for `tensor<f32, [4]>` — a 4-element float32 tensor.
# This kernel computes `max(scale * input[i] + bias[i], 0)` across parallel lanes,
# targeting CPU threads, Apple Metal, or NVIDIA CUDA from the same source.
@ public
kernel affine_relu(tf32[4] input, tf32[4] bias, mut tf32[4] output, f32 scale) → void {
    for from input at [idx] thread lane let elem {
        let f32 linear ← scale * elem + bias[idx]
        output[idx] ← when linear ≻ 0.0 then linear else 0.0
    }
}

# `pure static` guarantees no side effects and zero heap allocation.
# Closures are non-capturing by default; `∑` folds the tensor directly.
@ public
fn l2_energy(tf32[4] values) pure static → f32 {
    let (f32) pure static → f32 square ← fn (f32 v) pure static → f32 ∴ v * v
    return ∑ from values let v ∴ square(v)
}

main {
    let tf32[4] input ↤ [-1.0, 0.5, 2.0, -0.25]
    let tf32[4] bias ↤ [0.5, -0.5, 1.0, 0.25]
    mut tf32[4] output ← empty
    affine_relu(input, bias, mut output, 2.0)

    let f32 energy ← l2_energy(output)
    console.out ⇇ "activations = § · energy = §\n"(output.flatten(), energy)
}
```

```sh
faber run --device cpu affine_relu.fab
```

```text
activations = [0.0, 0.5, 5.0, 0.0] · energy = 25.25
```

</details>

<details>
<summary><strong>Systems, binary framing, and typed routes</strong> — endian decoding, <code>words[N]</code>, <code>pages[N]</code>, and <code>call</code> / <code>answer</code></summary>

Faber pairs explicit endian binary decoding (`via be`, `via hex`), raw
bit-words (`words[N]`), and 4 KiB page-aligned buffers (`pages[N]`) with typed
`call` / `answer` routes and built-in standard libraries such as `faber:crypto`.

```fab
+++ toml
locale = "en"

+++ faber
import from "faber:console"
import from "faber:crypto"

class FrameHeader {
    let u16 magic
    let words[1] flags
    let saturating<u8> priority
}

# Parse a big-endian binary header: `via be` decodes network byte order,
# `words[1]` holds 32 raw flag bits, and `saturating<u8>` clamps overflow at the store.
fn parse_header(list<b8> frame) → FrameHeader ⇥ string {
    if frame.length() ≺ 7 then throw "truncated frame"

    let u16 magic ← frame.slice(0, 2) ↦ u16 via be
    let words[1] flags ← (frame.slice(2, 6) ↦ u32 via be) ↦ b32
    let saturating<u8> priority ↤ (frame[6] ↦ u8) + 200
    return FrameHeader { magic ← magic, flags ← flags, priority ← priority }
}

# Typed route handler: callers send raw bytes and receive a formatted summary.
answer '@demo/frame:inspect' (list<b8> raw) → string {
    let FrameHeader hdr ← parse_header(raw) ⊥ FrameHeader { magic ← 0, flags ← 0, priority ← 0 }
    return "magic=§ · flags=§ · prio=§"(hdr.magic, hdr.flags ↦ ascii[8] via hex, hdr.priority)
}

main {
    # Allocate a 4 KiB page-aligned buffer (`pages[1]` = 32 blocks of `words[32]`).
    mut list<words[32]> blocks ← []

    for exclusive 32 {
        blocks.append(0)
    }

    let pages[1] page ↤ blocks
    let b32 first_word ← page[0][0]

    # 7-byte big-endian frame: magic 0xFA01, flags 0x0000000F, priority 100 (+ 200 → 255).
    let list<b8> wire ← [0xFA, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x64]
    let string summary ← call '@demo/frame:inspect' (wire)

    let list<b8> sha ← crypto.digest<via sha256>(wire) ⊥ []
    console.out ⇇ "§ · page0=§ · sha256=§B\n"(summary, first_word ≡ 0x00000000, sha.length())
}
```

```text
magic=64001 · flags=0000000f · prio=255 · page0=true · sha256=32B
```

</details>

<details>
<summary><strong>Declarative, compiler-checked CLIs</strong> — typed flags, operands, and auto-generated <code>--help</code></summary>

`@ cli`, `@ version`, `@ description`, `@ option`, and `@ operand` generate
typed argument records, `--help`, and `--version` automatically, rejecting
duplicate flags or mismatched bindings at compile time.

```fab
+++ toml
locale = "en"

+++ faber
import from "faber:console"

@ cli { name = "salve" }
@ version "0.1.0"
@ description "Declarative, compiler-checked CLI tool in Faber"
@ option { binding = shout, short = "s", long = "shout", type = bool, description = "Print in uppercase" }
@ option { binding = greeting, short = "g", long = "greeting", type = string, description = "Greeting word", coalesce = "Hello" }
@ operand { rest = true, type = list<string>, binding = names, description = "Names to greet" }
main args cli {
    let list<string> targets ← when cli.names.length() ≻ 0 then cli.names else ["world"]

    for from targets let name {
        let string line ← "§, §!"(cli.greeting, name)
        console.out ⇇ "§\n"(when cli.shout then line.uppercase() else line)
    }
}
```

```sh
faber run salve.fab -- -s -g Salve Ada
```

```text
SALVE, ADA!
```

</details>

<details>
<summary><strong>Bits, rounding modes, and optionality</strong> — width-exact <code>b8</code>…<code>b64</code>, named rounding, and <code>T ∪ none</code></summary>

Raw bits (`b8` … `b64`) are a separate domain from numbers: shifts act at the
type's width, and a float's bit pattern is reached by explicit conversion. A
float reaches an integer only through a named rounding mode (`E1367` otherwise),
and absence is a union (`T ∪ none`), never a nullable sigil.

```fab
+++ toml
locale = "en"

+++ faber
import from "faber:console"

main {
    let b8 pattern ← 0xf3
    let b8 left ← pattern ⇐ 4
    let b8 cleared ← (pattern ⇐ 4) ⇒ 4
    let signed number ← 0xf3
    let f32 one ← 1.0
    let b32 bits ← one ↦ b32
    console.out ⇇ "left=§ · cleared=§ · inv=§ · arith=§ · f32bits=§\n"(left, cleared, ∼pattern, number ⇐ 4, bits)

    let float x ← 2.5
    let float y ← -2.5
    console.out ⇇ "2.5: § § § · -2.5: § §\n"(x ↦ signed via half_even, x ↦ signed via floor, x ↦ signed via ceil, y ↦ signed via half_even, y ↦ signed via trunc)

    let signed parsed ← "4x" ↦ signed ⊥ -1
    let list<signed> xs ← [10, 20, 30]
    let signed ∪ none tenth ← xs.get(9)
    console.out ⇇ "parsed=§ · tenth=§ · coalesced=§\n"(parsed, tenth, tenth coalesce 0)
}
```

```text
left=0x30 · cleared=0x03 · inv=0x0c · arith=3888 · f32bits=0x3f800000
2.5: 2 2 3 · -2.5: -2 -2
parsed=-1 · tenth=none · coalesced=0
```

</details>

> **More examples:** Explore [faberlang.org/examples/](https://faberlang.org/examples/)
> to switch every program across all 14 reader locales (`faber convert --to <locale>`
> and `faber check --diagnostics-locale <locale>`), inspect the full
> [multi-section `.fab` format](https://faberlang.org/examples/#s03) (LaTeX, IR
> snapshots, Lean proofs), or see domain guides for
> [Graphics & Shaders (Triga)](https://faberlang.org/domains/graphics/) and
> [Web & Edge (Pagina · Cloudflare)](https://faberlang.org/domains/web/).

## Design tenets

Faber is its own language — not a layer over Rust or a blend of the languages it
compiles to. Where a choice trades familiarity for mechanical consistency, Faber
takes consistency.

### Glyph reference

Operators are single glyphs, and each does exactly one thing in every context.
Arrows are run-time effects; `=` is never assignment and never a run-time
comparison. Every negation glyph mirrors the glyph it negates (`≡`/`≢`, `≅`/`≇`,
`≈`/`≉`), with no synonyms (`≠` is a compile error pointing at `≢`).

| Glyph | Meaning |
| --- | --- |
| `←` `↤` | store a value at run time (`↤` converts into the destination's type) |
| `→` | return / result type |
| `⇥` `⊥` | the error channel (what a function can fail with) and inline recovery |
| `↦` | explicit conversion |
| `⇇` | write into a sink or existing writable storage (`console.out ⇇ …`) |
| `≡` `≢` | equality and its negation (whole values, every type) |
| `∈` `∉` | membership (`⊂` `⊆` `⊃` `⊇` for set and range inclusion) |
| `⊙` `⋅` `⊗` `⊺` | element-wise product, matrix/dot product, outer product, transpose |
| `∑` `∏` `∀` `∃` | summation, product, universal and existential quantifiers |
| `⌊x⌋` `⌈x⌉` `⌊x⌉` | floor, ceiling, and round-to-nearest-even (`⊔` / `⊓` for max / min) |
| `=` `:` | compile-time facts only: defaults, aliases, enum members, labels |

<details>
<summary>Full design tenets (predictability, types, math, sugar, errors, locales)</summary>

- **Written by models, read by people.** Most Faber code is expected to be
  written by language models. That makes predictability the first requirement:
  a model should be able to work out what a program means from a small set of
  uniform rules, without importing the habits of whatever language it saw most
  in training.
- **Explicit types, explicit conversions.** Declarations are type-first, and
  four binding words say how a name is bound: `let` (fixed), `mut` (writable),
  `ref` (re-pointable, read-only) and `const` (a compile-time fact, set with
  `=`). Each writes its type slot (`let signed count ← 0`, `mut list<string> names ← []`);
  `_` in the slot asks for inference (`E0288`
  otherwise). Nullability is a union (`string ∪ none`), not a sigil. Crossing
  number families requires `↦`, lossy conversions name their rounding
  (`x ↦ signed via floor`), and fallible conversions take `⊥` or propagate on `⇥`.
- **Math happens in the ether; width applies at the store.** Arithmetic is
  exact (or plain IEEE for floats) for the whole expression, and a width limit
  is applied once, where the value lands in a sized cell (`wrapping<u8>`,
  `saturating<u8>`, `trapping<u8>`). Nothing traps, wraps or saturates in the
  middle of an expression.
- **Mathematics over hardware tradition.** `/` and `%` floor, rounding to
  nearest sends ties to even everywhere, floats follow IEEE 754 including NaN
  and infinities, and raw bits (`b8` … `b64`) are a separate domain that shifts
  at width and converts to numbers only via explicit `↦`.
- **Sugar expands to one explicit form.** No hidden defaults: `tf32[3, 2]` is
  `tensor<f32, [3, 2]>`; `t.sum()` is `reduce via sum from t`.
- **Methods check; operators do what was written.** `m.get(k)` returns
  `V ∪ none`; `m[k]` on a missing key stops the program because that direct
  spelling was chosen.
- **The language owns the bookkeeping.** Iterate over elements rather than
  counters, reduce over axes rather than hand-writing loops, and let ownership
  markers decide copies.
- **Errors are data.** Run-time errors and compiler diagnostics carry a stable
  code/kind and structured data, never prose — so programs behave identically in
  every locale.
- **Keywords are a locale, not the language.** Keywords, type names, printed
  words and diagnostics come from 14 bundled locale packs (`en`, `de`, `es`,
  `fr`, `la`, `pt-BR`, `ru`, `ar`, `he`, `hi`, `th-TH`, `vi`, `zh-Hans`,
  `zh-Hant`; see [faberlang.org/examples/](https://faberlang.org/examples/)).
  Every pack compiles to the same program, `faber convert --to <locale>`
  translates between them, and packs never mix within one file.

</details>

## Targets

One front end and **four purpose-built IRs** — **HIR** (typed canonical AST),
**AIR** (shaped tensors and compile-time AD), **MIR** (checked host IR), and
**KIR** (device kernel IR), plus **LIR** (`radix-lir`) — feed native execution,
in-process GPU runtimes, and external emitter plugins. A construct a target
cannot express is rejected by name, never approximated.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/pipeline-light.svg" />
  <img alt="Faber Compilation Architecture: Front End into HIR, AIR, MIR, and KIR feeding host-language emitters, native Cranelift, WebAssembly, and GPU kernels" src="assets/pipeline-light.svg" width="100%" />
</picture>

> [!NOTE]
> Plain `faber run` compiles and executes in memory with Cranelift (`clif-jit`)
> with full native stdlib I/O (`fs`, `stdio`, `process`, `clock`, `entropy`,
> `tcp`, `http`, `websocket`, `machine`). `faber build` produces native host
> executables via Cranelift (`--target clif`), `faber test` runs co-located
> `+++ faber test` suites on the JIT, and `fsh -c '<statements>'` /
> `fsh -e '<program>'` runs inline snippets.

### Built into `faber`

| Target | Flag / Command | Output & Role |
| --- | --- | --- |
| **Cranelift** | `faber run`, `faber test`, `faber build` (`-t clif`) | Default native AOT executable (linked against `runtime/clif`) and in-memory JIT (`clif-jit`), with full native stdlib leaves |
| **CPU Kernels** | `faber run --device cpu` | In-process multi-threaded CPU kernel dispatch via Cranelift KIR (`crates/radix-device-cpu`) |
| **Apple Metal** | `faber run --device metal`, `-t metal` | In-process Apple Silicon GPU execution (`crates/radix-device-metal`) and Metal Shading Language emission (`emitters/metal/`) |
| **NVIDIA CUDA** | `faber run --device cuda` | In-process NVIDIA GPU execution (`crates/radix-device-cuda`): prints PTX directly from KIR and loads `libcuda` at run time (no LLVM or CUDA toolkit required; multi-GPU via `--partitions N`) |
| **AMD HIP** | `faber run --device amd` | In-process AMD GPU device runtime (`crates/radix-device-amd`, in progress) |
| **Faber** | `faber format`, `faber convert` (`-t faber`) | Canonical Faber re-emission in any of the 14 bundled reader locales |
| **Portable IRs** | `-t fhir`, `+++ sexp hir\|air\|mir\|kir\|lir` | Versioned S-expression and package IR envelopes consumed by tooling and external emitter plugins |

### Pure-Faber emitter plugins in this repository (`emitters/`)

| Target | `-t` | Output & Role |
| --- | --- | --- |
| **WebAssembly** | `wasm` | `emitters/wasm/` (`faber-emit-wasm`): direct `.wasm` 1.0 binary emission plus unified JS/browser host (`instantiateFaber` / `host.mjs`) |
| **GPU shaders** | `metal`, `wgsl` | `emitters/metal/` (MSL from KIR) and `emitters/wgsl/` (WebGPU compute and graphics shaders from HIR) |
| **Host & specialist** | `python`, `haskell`, `sexp`, `fortran`, `cobol`, `pascal`, `odin`, `basic`, `evm`, `isa`, `stablehlo` | Standalone pure-Faber plugins in `emitters/` (see [emitters/README.md](emitters/README.md) for per-target tier and status) |

### External host-language emitter plugins

**Rust** (`rust`), **C** (`c`), **Go** (`go`), **TypeScript** (`ts`),
**Swift** (`swift`), and **Python** (`python`) are served by external
`faber-emit-<target>` plugins speaking the versioned IR protocol
(`crates/faber-emitter-protocol`). Install or update plugins alongside `faber`:

```sh
faber update --with-emitters rust,ts,go   # or `all`
faber targets                             # live built-in targets, installed plugins, and capabilities
```

<details>
<summary>Target notes &amp; plugin discovery</summary>

- **Live capabilities (`faber targets`):** Run `faber targets` to inspect every
  built-in target and discovered external plugin in your environment, including
  supported commands (`check`, `build`, `run`, `package`) and wired native I/O
  leaves. Missing targets fail closed with `PKG001:target_not_in_this_build`;
  there is no silent fallback.
- **Host vs. device execution:** Ordinary host tensors and matrices execute
  directly under plain `faber run` (Cranelift JIT); `kernel` dispatch uses
  `--device cpu`, `--device metal`, `--device cuda`, or `--device amd`.
- **Building in-tree pure-Faber plugins:** Any emitter under `emitters/` can be
  built natively from a local checkout with
  `faber build --target clif --out-dir target/plugins emitters/<target>` and
  discovered via `~/.faber/emitters` or `PATH` (see
  [emitters/README.md](emitters/README.md)).

</details>

## Install

Prebuilt `faber` binaries for **macOS (Apple silicon)** and **Linux (x86-64)**
are published on the
[releases page](https://github.com/faberlang/releases/releases); this release is
[Faber 1.38.0](https://github.com/faberlang/releases/releases/tag/faber-v1.38.0).
All package-manager channels below expose the `faber` command on `PATH` (and the
npm and PyPI `faberlang` packages ship the official prebuilt binaries with
build provenance from `faberlang/releases`).

**Shell installer** *(verifies SHA-256, installs `<prefix>/bin/faber-<version>`,
default prefix `~/.faber` — add `~/.faber/bin` to `PATH`)*

```sh
curl -fsSL https://raw.githubusercontent.com/faberlang/faber/main/install.sh | sh
```

**Homebrew** *(macOS Apple silicon / Linux x86-64)*

```sh
brew install faberlang/tap/faber
```

**npm** *(Node.js / TypeScript — zero postinstall scripts)*

```sh
npx faberlang --version
npm install -g faberlang
```

**PyPI** *(Python — `uv`, `pipx`, or `pip`)*

```sh
uvx faberlang --version
pipx install faberlang
pip install faberlang
```

**Cargo** *(Rust — prebuilt official binary via `cargo-binstall`, or build from source)*

```sh
cargo binstall --git https://github.com/faberlang/faber faber
cargo install --git https://github.com/faberlang/faber faber
```

<details>
<summary>Version pinning, updates, and manual tarball install</summary>

**Pin an exact release or custom prefix**
```sh
curl -fsSL https://raw.githubusercontent.com/faberlang/faber/main/install.sh \
  | sh -s -- --version 1.38.0 --prefix "$HOME/.local"
```

**Check, update, or switch installed versions**
```sh
faber update --check
faber update
faber update --edge          # latest corpus-verified rolling build of main
faber update --danger-zone   # latest unverified hourly build of main
faber versions
```

Every released version stays in `<prefix>/bin/faber-<version>`, and each
downloaded rolling build is cached at `<prefix>/bin/faber-<channel>-<hash>` with
`<prefix>/bin/faber-edge` or `<prefix>/bin/faber-danger-zone` symlinked to the
latest download for that channel (so you can flip a channel link back to an
earlier local binary if needed). `faber update` moves the `faber` symlink
(`faber update --version 1.37.0` switches back). If you installed with an
earlier installer, run `install.sh` once to adopt the versioned layout.

**Manual tarball install**

The tarball holds a single file, `bin/faber`. Download the archive and its
`.sha256` file into one directory, verify it, and put `faber` on `PATH` (on
Linux the platform name is `x86_64-unknown-linux-gnu`):

```sh
shasum -a 256 -c faber-v1.38.0-aarch64-apple-darwin.tar.gz.sha256   # Linux: sha256sum -c
tar -xzf faber-v1.38.0-aarch64-apple-darwin.tar.gz
sudo mv bin/faber /usr/local/bin/faber
faber --version
```

</details>

<details>
<summary>Build open-source core from a local checkout (Rust toolchain)</summary>

Requires Rust 1.96 or later (a recent stable Rust toolchain is recommended). The
default build runs programs with Cranelift (`clif-jit`):

```sh
cargo build --release --locked -p faber
target/release/faber run program.fab
target/release/faber check program.fab
target/release/faber format program.fab
```

The Stage 2 build links one Rust library generated from `native/norma/`.
The Fortran, Haskell, ISA, WASM and WGSL emitters use that shared library.
From a clean checkout, generate the native bootstrap sources first.

```sh
./scripta/generate-native
cargo build --release --locked -p faber-bundle --bin faber-stage1 --no-default-features --features emit-rust
./scripta/generate-fab-emitters --faber target/release/faber-stage1
cargo build --release --locked -p faber-bundle --bin faber-all --features all-emitters,prebuilt-clif-runtime
```

The generator writes `norma.rs` and one Rust file per emitter under
`target/generated-emitters` (or the selected output directory). Explicit
target selections still generate Norma. To reuse generated files, set
`FABER_GENERATED_EMITTERS_DIR` to their absolute directory for the Stage-2
build. Missing files and emitters without external Norma reexports are refused.
Regenerate after changing Stage 1, Norma, or an emitter. Generation can refuse
constructs the Rust emitter does not yet support. Successful generation alone
does not verify the resulting emitters. With no generated files in the default
directory, development builds use unavailable-emitter stubs. The ISA provider
is registered only when its generated source is present, allowing discovery of
an external ISA plugin otherwise.

The generator stamps `norma.rs` with the Stage 1 input fingerprint and a
digest of the generated Rust. Both the generated library and the Rust package
builder verify this stamp before using the source. To recover from a stale or
unstamped file, unset `FABER_GENERATED_EMITTERS_DIR`, rebuild Stage 1, and
rerun the generator as above. Directly redirecting `faber emit` produces an
unstamped file. To generate only Norma, pass `norma` as the target.

Rust package builds use the verified library through the content-keyed Rust
dependency cache. Explicit provider overrides retain their own implementation.

The full clean-checkout quick check, the supported test suites, and the
external emitter plugins are listed in [CONTRIBUTING.md](CONTRIBUTING.md).

</details>

## What is in this repository

The compiler, Cranelift and GPU/CPU device runtimes, Norma standard library, IR
interfaces, and pure-Faber emitters live in this repository. Additional
host-language emitters install as external plugins.

| Path | Component | Role |
| --- | --- | --- |
| `crates/radix-*` | Front end, IRs & IDE | Lexer, parser, semantic analysis, HIR, AIR, MIR, KIR, LIR, built-in LSP (`radix-lsp`), and MCP (`radix-mcp`) |
| `crates/radix-mir-clif`, `crates/radix-kir-clif`, `runtime/clif` | Cranelift backend | Native AOT executables (`--target clif`), in-memory `clif-jit` (`faber run` / `faber test`), and CPU kernel codegen |
| `crates/radix-device-*`, `crates/faber-device-runtime` | Device runtimes | In-process CPU, Apple Metal, NVIDIA CUDA (PTX), AMD, and cluster session dispatch |
| `crates/faber`, `crates/proba`, `crates/faber-leaf` | `faber` CLI & runtime leaves | `init`, `check`, `build`, `run`, `shell`/`fsh`, `test`, `format`, `convert`, `emit`, `doc`, `explain`, `skill`, `lsp`, `mcp`, `corpus`, `perf`, `targets`, `doctor`, `debug`, `update`, `versions` |
| `emitters/` | Pure-Faber emitters | In-tree external emitter plugins (`wasm`, `metal`, `wgsl`, `python`, `haskell`, `sexp`, `fortran`, `cobol`, `pascal`, `odin`, `basic`, `evm`, `isa`, `stablehlo`) |
| `native/norma` | Standard library | 68 `faber:*` / `norma:*` modules: console, files, processes, time, text, JSON, TOML, crypto, SQLite, HTTP, and more |
| `grammar/`, `locale/` | Grammar & locales | Canonical EBNF grammar and 14 bundled reader-locale packs |
| `corpus/` | Conformance corpus | 9,000+ programs across reference, behavior, product, device, and stdlib suites |
| [faberlang/proof](https://github.com/faberlang/proof) | Papers & benchmarks | Technical papers, simulations, workloads, stencils, and reproducible benchmarks |

## Status

**Faber is experimental through version 1.** The language, the standard library,
and the commands change from one minor release to the next, and the changes are
often breaking: syntax is retired and replaced outright, with no compatibility
layer. No 1.x release carries a stability promise. Pin an exact version, and
read the release notes before you upgrade.

A 2.0 release is planned for when
the language is largely stable.

## Contributing

This is the canonical Faber compiler repository. We welcome issues and questions. We currently do not accept external pull requests. Report bugs
(with a minimal `.fab` reproduction and the output of `faber --version`), request
features, and ask questions at
[github.com/faberlang/faber/issues](https://github.com/faberlang/faber/issues).
Plugin problems belong to the plugin's own repository; release and install
problems to [faberlang/releases](https://github.com/faberlang/releases).

To work on the compiler locally, follow the clean-checkout build and quick check
in [CONTRIBUTING.md](CONTRIBUTING.md).


## License and authorship

Faber is written by Ian Zepp and dual-licensed under either the MIT license or
the Apache License, Version 2.0, at your option (`LICENSE-MIT`,
`LICENSE-APACHE`). This repository does not accept pull requests; see
[Contributing](#contributing).

Documentation, language reference, and agent guides:
[faberlang.org](https://faberlang.org) ·
[`llms.txt`](https://faberlang.org/llms.txt)
