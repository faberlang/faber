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
  <a href="#performance-and-memory"><strong>Performance</strong></a> ·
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
`faber test`, or `fsh` (`faber shell`); `--device cpu` is the default when
omitted, and the output is shown after each. For the full 10-program showcase
rendered across all **14 bundled reader locales** (`en`, `de`, `es`, `fr`, `la`,
`pt-BR`, `ru`, `ar`, `he`, `hi`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`) — plus
multi-section IR/Lean proofs, Triga WGSL shaders, and Cloudflare/Pagina
WebAssembly workers — see
**[faberlang.org/examples/](https://faberlang.org/examples/)**.

### Type-first declarations and error channels

Types precede names everywhere, runtime assignment uses `←`, integer division
floors mathematically (`-7 / 2 ≡ -4`), and failable functions declare a typed
error channel after `⇥`. Callers recover inline with `⊥` or handle errors
exhaustively with union-collecting `do` / `catch` / `match` (five built-in
prelude fault unions — `ConversionFault`, `IndexFault`, `MapFault`,
`RangeFault`, and `ArithmeticFault` — ship without imports). Standard output
sinks formatted text with `console.out ⇇ "§\n"(…)` via `norma:console` (aliased
as `faber:console`), trapping on write failure so infallible helpers need no `⇥`
channel. Here `signed[32]` is identical to `i32` and generalizes to arbitrary
bit widths up to 65,535 bits.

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
LaTeX docs, expected stdout, compiler IR snapshots, Lean proofs, and terminal
`+++ signature` sections — see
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

#### Computational spaces and typed points

A `space` describes a finite set of possibilities. A `point` selects one
member. Suppose a display has three pixels, each either off or on. Changing
one operator takes you from choosing a color for one pixel to describing
every possible image.

| Space declaration | One point represents | Members |
| --- | --- | ---: |
| `space Pixel { axis unsigned x ∈ 0 ‥ 3 }` | A pixel position | 3 |
| `space Bit { axis bool on ∈ [false, true] }` | A color | 2 |
| `space Pair = Pixel × Bit` | One position and one color | 3 × 2 = 6 |
| `space Image = Pixel → Bit` | A color for every position | 2³ = 8 |
| `space Transition = Image → Image` | A rule assigning a next image to every image | 8⁸ = 16,777,216 |

The compiler can [inspect these counts](docs/spaces/count-inspection.md)
without generating the images or running the rules. For larger domains it
can keep the exact answer in factored form. A 1,024-pixel binary display
has 2¹⁰²⁴ possible images, yet one image takes just 1,024 bits to encode.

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
<summary><strong>GPU compute kernels and <code>pure static</code> helpers</strong> — one source on CPU (default), Apple Metal, NVIDIA CUDA, and AMD HIP</summary>

Shaped tensors (`tf32[4]`), parallel `kernel` declarations, allocation-free
`pure static` functions and non-capturing closures, and structured reductions
are built into the language. The same source runs on CPU threads by default
(`--device cpu`), or explicitly on Apple Metal, NVIDIA CUDA, or AMD HIP via
`--device metal`, `--device cuda`, or `--device amd` (with `do device` checking
device residency for zero steady-loop host allocation). Overlapping writable
kernel arguments are rejected at compile time (`E1559`).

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
bit-words (`words[N]`), and 4 KiB page-aligned buffers (`pages[N]`) with scoped
typed routes (`answer` / `call`, streaming `open` returning `channel<O, R>`,
and `external` host contracts) and built-in standard libraries (`norma:*`,
aliased as `faber:*`, such as `faber:crypto`).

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
<summary><strong>Bits, rounding modes, and optionality</strong> — width-exact <code>b8</code>…<code>b512</code>, named rounding, and <code>T ∪ none</code></summary>

Raw bits (`bits[1..=65535]`, with shorthands `b8` … `b512`) are a separate
domain from numbers: shifts act at the type's width, and a float's bit pattern
is reached by explicit conversion. A float reaches an integer only through a
named rounding mode (`E1367` otherwise), and absence is a union (`T ∪ none`),
never a nullable sigil.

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
| `←` `↤` `↢` | store a value at run time (`↤` converts into destination type; `↢` awaits into a binding) |
| `→` | return / result type |
| `⇥` `⊥` | the error channel (what a function can fail with) and inline recovery (`⊥ pass` for `void`) |
| `↦` `⁇` | explicit conversion (`↦`) and `T ∪ none` coalesce (`⁇` / `coalesce`) |
| `⇇` | write into a sink or existing writable storage (`console.out ⇇ …`, `out ⇇ a ⋅ b`) |
| `≡` `≢` | equality and its negation (whole values, every type) |
| `∈` `∉` | membership (`⊂` `⊆` `⊃` `⊇` inclusion; `⊏` `⊑` `⊐` `⊒` fused whole-shape comparisons) |
| `⊙` `⋅` `⊗` `⊺` | element-wise product, matrix/dot product, outer product, transpose |
| `∑` `∏` `∀` `∃` | summation, product, universal and existential quantifiers |
| `⌊x⌋` `⌈x⌉` `⌊x⌉` | floor, ceiling, and round-to-nearest-even (`⊔` / `⊓` for max / min) |
| `=` `:` `∷` | compile-time facts only: defaults, aliases, enums, labels, static type ascription (`∷`) |

<details>
<summary>Full design tenets (predictability, types, math, memory, control flow, errors, locales)</summary>

- **Written by models, read by people.** Most Faber code is expected to be
  written by language models. That makes predictability the first requirement:
  a model should be able to work out what a program means from a small set of
  uniform rules, without importing the habits of whatever language it saw most
  in training.
- **Explicit types, explicit conversions.** Declarations are type-first, and
  four binding words say how a name is bound: `let` (fixed), `mut` (writable),
  `ref` (re-pointable, read-only) and `const` (a compile-time fact, set with
  `=`). Each writes its type slot (`let signed count ← 0`,
  `mut list<string> names ← []`); `_` in the slot asks for inference (`E0288`
  otherwise), while `?` discards an unused positional name. Nullability is a
  union (`string ∪ none`), not a sigil, and `pass` is the unit value of `void`.
  Crossing number families requires `↦` or `↤`, lossy conversions name their
  rounding (`x ↦ signed via floor`), and fallible conversions take `⊥` or
  propagate on `⇥`.
- **Math happens in the ether; width applies at the store.** Sign domains are
  explicit (`signed` / `unsigned`, where `unsigned` enforces a non-negative
  domain without C wrapping; arbitrary bit widths `signed[2..=65535]` and
  `unsigned[1..=65535]`). Host arithmetic is exact (or `f64` IEEE for floats)
  for the whole expression, and width/range policy (`wrapping`, `saturating`,
  `trapping`) applies once at the store. Parameterized `float[E, M]` (`f16`,
  `bf16`, `f32`, `f64`), `decimal[W, S]` / `d64`, `complex<T>` (`cf32`/`cf64`),
  opt-in unbounded `inf`, and exact host `rational` are built in.
- **Mathematics over hardware tradition.** `/` and `%` floor, rounding to
  nearest sends ties to even everywhere, floats follow IEEE 754 including NaN
  and infinities, and raw bits (`bits[1..=65535]`, `b8` … `b512`, `words[N]`,
  `pages[N]`) are a separate domain that shifts at width and converts to
  numbers only via explicit `↦`.
- **Explicit memory and zero-copy text.** Bounded buffers (`list<T, [N]>`,
  `queue<T, [N]>`, `stack<T, [N]>`) never alias implicitly (`copy`, `own`, or
  `ref`), while `string[N]` / `ascii[N]` are immutable exact-length text values
  that share storage cheaply and borrow UTF-8 bytes in O(1) via `s.bytes()`
  (`ref list<b8>`). Raw guillemet strings (`«…»`) avoid backslash escapes.
  Synchronous scratch builders opt into scoped child arenas with postfix
  `arena` (`fn build(...) arena → T`), promoting only their returned value.
- **Sugar expands to one explicit form.** No hidden defaults: `tf32[3, 2]` is
  `tensor<f32, [3, 2]>`; `t.sum()` is `reduce via sum from t`.
- **Methods check; operators do what was written.** `m.get(k)` returns
  `V ∪ none`; `m.at(k)` fails on `⇥` (and discharges automatically when
  `flow_range` proves bounds); `m[k]` on a missing key stops the program
  because that direct spelling was chosen.
- **Structured control flow and routes.** `for range a ‥ b` / `a … b` are
  strictly ascending, `for reverse` walks downward, loops support `while` /
  `until` termination guards plus `if` filters, and folds include carried-state
  `reduce … carry` and ordered `scan via`. Scoped routes (`answer` / `call` /
  `open`, including `external` host contracts and `channel<O, R>`) express
  typed request/stream boundaries.
- **Errors are data.** Run-time errors and compiler diagnostics carry a stable
  code/kind and structured data, never prose — so programs behave identically in
  every locale. `do` / `catch` automatically collects distinct thrown types into
  a matchable union, five prelude fault unions (`ConversionFault`, `IndexFault`,
  `MapFault`, `RangeFault`, `ArithmeticFault`) ship without imports, and
  `@ conversion` registers explicit single-hop error propagation seams.
- **Keywords are a locale, not the language.** Keywords, type names, printed
  words and diagnostics come from **14** bundled locale packs (2 core: `en`,
  `la`; 12 translated: `ar`, `de`, `es`, `fr`, `he`, `hi`, `pt-BR`, `ru`,
  `th-TH`, `vi`, `zh-Hans`, `zh-Hant`; see
  [faberlang.org/examples/](https://faberlang.org/examples/)). Every pack
  compiles to the same program, `faber convert --to <locale>` translates
  between them, packs never mix within one file, and `faber format` ships four
  explicit styles (`preserve`, `--common`, `--canonical`, `--compact`) alongside
  a nesting-weighted cognitive-complexity gate (`W0046`, default budget 12).

</details>

## Performance and memory

Faber exposes performance-critical facts in source — sign domains, ranges,
shapes, ownership, and arena boundaries — so lowering and codegen can eliminate
checks and allocations without relying on ad-hoc pragmas.

- **Root-arena runtime & scoped `arena` functions:** The Cranelift host runtime
  (`runtime/clif`, `runtime/rt-v1-core`) runs inside a stack-owned root arena
  with a lock-free recyclable tensor region, displaced integer-list buffer
  recycling, and 256 MiB byte-volume `TensorRegistry` collection (~2× faster on
  allocation-churn workloads). Loop-called scratch builders can add postfix
  `arena` (`fn f(...) arena → T`) to run in a pooled child arena (≤ 1 MiB warm)
  and promote only the return value or `⇥` error payload in O(1) — zero copy
  for scalars and tensors.
- **Proven-range elisions (`LIR`) & `faber cost`:** Flow-sensitive interval
  narrowing (`flow_range`) feeds proven integer bounds into `radix-lir-lower`,
  automatically eliding fitting overflow traps, division/modulo zero and
  overflow guards, power-of-two shifts, narrowing checks, double zero-fills,
  and `.at()` / `.slice()` bounds checks. `faber cost` statically audits MIR
  cost classes to catch multi-op expressions that widen into multi-limb integer
  helpers in hot loops.
- **Compact text and byte carriers:** Model A chunked UTF-8 text inlines
  strings ≤ 64 B, interns static ASCII singletons, indexes long strings lazily,
  joins lists in `O(total_len)`, and borrows UTF-8 bytes in O(1) via
  `s.bytes()`. Byte buffers (`list<b8>`) store 1 B/elem in `PackedByteList`
  with direct decode into dense/packed tensors.
- **Native backend choice (`clif`, `llvm`, `isa`):** Cranelift (`clif` /
  `clif-jit`) gives the fastest edit-check-run turnaround. Opt-in
  **`faber build -t llvm`** (LLVM 18+ from LIR) runs **2.0×–3.85× faster** than
  `clif` with **~30% smaller binaries** and lower resident memory, while
  **`faber build -t isa`** emits single-file native executables with zero LLVM
  dependency via `norma:isa` and `norma:object`.
- **GPU & distributed cluster execution:** `--device cpu` is always the default
  (no hidden auto-switching); `--device metal`, `--device cuda` (`sm_80+`), and
  `--device amd` are explicit opt-ins. Shared-input GEMV (`out ⇇ w ⋅ x`) fuses
  `f32`, `f16`, and `bf16` weights over native 2 B/elem `f16`/`bf16` tensors;
  `do device` eliminates steady-loop host allocation; Apple Metal supports up
  to 65,536 partitions; and `crates/radix-device-cluster` scales across N-D
  `DeviceMesh` topologies up to 16,384 partitions / 2,048 workers with
  collective operations.
- **Default-on v2 IR cache:** Package builds automatically cache Zstd-compressed
  IR artifacts in `target/faber/ir/v2` (256 MiB unified budget, zero-write warm
  hits) for **7.6×–77.9× warm compile speedups**. Manage with
  `faber cache status|clean|gc|doctor` and pass `--no-ir-cache` when measuring
  cold builds.

## Targets

One front end and **five purpose-built IRs** — **HIR** (typed canonical AST),
**AIR** (shaped tensors and compile-time reverse-mode AD), **MIR** (checked
host/device IR with proven integer ranges), **LIR** (target-free typed SSA CPU
IR with interval elisions), and **KIR** (typed structured device-kernel IR) —
plus **`norma:isa`** (30 pure-Faber virtual ISA modules) and **`norma:object`**
(Mach-O, ELF, COFF object writers) feed native execution, in-process GPU and
cluster runtimes, and in-tree or external emitters. A construct a target cannot
express is rejected by name, never approximated.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/pipeline-light.svg" />
  <img alt="Faber Compilation Architecture: Front End into HIR, AIR, MIR, LIR, and KIR feeding host-language emitters, native Cranelift/LLVM/ISA, WebAssembly, and GPU kernels" src="assets/pipeline-light.svg" width="100%" />
</picture>

> [!NOTE]
> Plain `faber run` compiles and executes in memory with Cranelift (`clif-jit`)
> with full native stdlib I/O (`fs`, `stdio`, `process`, `clock`, `entropy`,
> `db`, `tcp`, `http`, `websocket`, `machine`). `faber build` defaults to
> native Cranelift executables (`-t clif`) and also supports opt-in LLVM 18+
> (`-t llvm`) and zero-LLVM native ISA (`-t isa`) builds. `faber test` runs
> co-located `+++ faber test` suites on the JIT, and `fsh` (`faber shell`) runs
> `#!/usr/bin/env fsh` scripts, `-c` / `-e` snippets, or a paste-first TTY
> sandbox.

### Built into `faber`

| Target | Flag / Command | Output & Role |
| --- | --- | --- |
| **Cranelift** | `faber run`, `faber test`, `faber build` (`-t clif`), `fsh` | Default native AOT executable (linked against `runtime/clif`) and in-memory JIT (`clif-jit`), with full native stdlib leaves |
| **CPU Kernels** | `faber run` (`--device cpu`, default) | In-process multi-threaded CPU kernel dispatch via Cranelift KIR (`crates/radix-device-cpu`; `--threads N`, `--partitions N`, `--safe`, `--deterministic`) |
| **Apple Metal** | `faber run --device metal`, `-t metal` | In-process Apple Silicon GPU execution (`crates/radix-device-metal`) and Metal Shading Language emission (`emitters-rs/metal`, `emitters/metal`) |
| **NVIDIA CUDA** | `faber run --device cuda`, `-t cuda` | In-process NVIDIA GPU execution (`crates/radix-device-cuda`): prints PTX directly from KIR (`sm_80+`) and loads `libcuda` at run time (no LLVM or CUDA toolkit required) |
| **AMD HIP** | `faber run --device amd`, `-t amd` | In-process AMD GPU device runtime (`crates/radix-device-amd`) with LLVM IR and direct gfx942 HSACO emission (`emitters-rs/amd`) |
| **GPU Cluster** | `faber worker`, `crates/radix-device-cluster` | Authenticated distributed execution over N-D `DeviceMesh` topologies with collective operations |
| **Faber** | `faber format`, `faber convert` (`-t faber`) | Canonical Faber re-emission (`preserve`, `--common`, `--canonical`, `--compact`) in any of the 14 bundled reader locales |
| **Portable IRs** | `-t fhir`, `+++ sexp hir\|air\|mir\|lir\|kir` | Versioned S-expression IR envelopes, opt-in BFAB v1 binary framing (`--experimental-bfab`), and `faber ir export-dual\|strip-dual\|export-standalone` |

### In-tree Rust emitters (`emitters-rs/`)

Nine Rust emitters — **Rust** (`rust`), **C** (`c`), **Go** (`go`),
**TypeScript** (`ts`), **Swift** (`swift`), **Python** (`python`), **Apple
Metal** (`metal`), **NVIDIA CUDA** (`cuda`), and **AMD** (`amd`, LLVM IR +
direct gfx942 HSACO) — live in-tree under [`emitters-rs/`](emitters-rs/README.md)
with a strict IR-only dependency boundary (`crates/faber-emitter-protocol`).
They link **in-process** into `faber-bundle` (`faber-full`) via
`crates/faber-emitter-api` (including zero-serialization sealed IR handoff) or
build as standalone `faber-emit-<target>` plugins (`./scripta/build-emitters`).

### Pure-Faber emitters (`emitters/`) & Stage-2 bundled libraries (`emitters-gen/`)

Twenty standalone pure-Faber packages live in [`emitters/`](emitters/README.md)
and consume versioned S-expression IR via `norma:sexp` and `norma:{hir,air,mir,lir,kir}`.
Five of them (`fortran`, `haskell`, `isa`, `wasm`, `wgsl`) also compile during
Stage-2 bootstrap into in-process Rust libraries under `emitters-gen/` (with
`emitters-gen/isa` projecting LIR directly via `crates/faber-lir-bridge`
without S-expression serialization):

| Group | `-t` targets | Output & Role |
| --- | --- | --- |
| **Native CPU (LIR)** | `llvm`, `isa`, `aarch64`, `x86_64` | `emitters/llvm` (opt-in LLVM 18+ `.ll`/`.bc`/ThinLTO/`.o`/`.s`), `emitters/isa` (zero-LLVM native objects via `norma:isa` + `norma:object`; Stage-2 `emitters-gen/isa`), and direct `aarch64` / `x86_64` emitters |
| **WebAssembly** | `wasm`, `wasm32` | `emitters/wasm` (HIR → `.wasm` 1.0 + unified JS/browser host `instantiateFaber`; Stage-2 `emitters-gen/wasm`) and `emitters/wasm32` (greenfield LIR + `norma:isa` Wasm 1.0 emitter) |
| **GPU & ML IR** | `metal`, `cuda`, `wgsl`, `stablehlo` | `emitters/metal` (MSL from KIR), `emitters/cuda` (PTX from KIR), `emitters/wgsl` (WebGPU shaders from HIR; Stage-2 `emitters-gen/wgsl`), `emitters/stablehlo` (AIR → StableHLO) |
| **Host & specialist** | `fortran`, `haskell`, `python`, `odin`, `blood`, `basic`, `evm`, `cobol`, `pascal`, `sexp` | Standalone pure-Faber plugins (`fortran`, `haskell`, and `basic` also Stage-2 bundled in `emitters-gen/`; see [emitters/README.md](emitters/README.md) for per-target status) |

Inspect live capabilities, discover HIR pass plugins, or sync optional external emitters:

```sh
faber targets                             # live built-in targets, in-process/external plugins, and capabilities
faber passes                              # discovered HIR transformation passes (faber-pass-*) and host compatibility
faber update --with-emitters rust,ts,go   # optionally sync external emitter plugins alongside an update
```

<details>
<summary>Target notes &amp; plugin discovery</summary>

- **Live capabilities (`faber targets`):** Run `faber targets` to inspect every
  built-in target, in-process provider, and discovered external plugin in your
  environment, including supported commands (`check`, `build`, `run`, `package`)
  and wired native I/O leaves. Missing targets fail closed with
  `PKG001:target_not_in_this_build`; there is no silent fallback.
- **Host vs. device execution:** Ordinary host tensors and matrices execute
  directly under plain `faber run` (Cranelift JIT); `kernel` dispatch uses
  `--device cpu` (default), `--device metal`, `--device cuda`, or `--device amd`.
- **HIR transformation passes (`faber emit -p <name>`):** Run ordered HIR-to-HIR
  passes before `--target hir` or any single-HIR-input emitter via repeatable
  `-p, --pass <NAME>` flags (no-op when omitted). Discover passes with
  `faber passes [--json]`, and see [native/passes/README.md](native/passes/README.md)
  (and [docs/design/hir-passes.md](docs/design/hir-passes.md)) for building,
  authoring, and running `faber-pass-*` plugins.
- **Building in-tree plugins locally:** Build Rust plugins into
  `target/emitters/` with `./scripta/build-emitters [--release] [<target>...]`
  (discovered automatically from `<exe_dir>/../emitters/`), or build any
  pure-Faber plugin under `emitters/` with
  `faber build --target clif --out-dir target/plugins emitters/<target>` and
  place it in `~/.faber/emitters` or `PATH` (see
  [emitters/README.md](emitters/README.md) and
  [emitters-rs/README.md](emitters-rs/README.md)).

</details>

## Install

Prebuilt `faber` binaries for **macOS (Apple silicon)** and **Linux (x86-64)**
are published on the
[releases page](https://github.com/faberlang/releases/releases); the latest
tagged release is
[Faber 1.42.0](https://github.com/faberlang/releases/releases/tag/faber-v1.42.0).
All package-manager channels below expose `faber` on `PATH` (and the npm and
PyPI `faberlang` packages ship the official prebuilt binaries with build
provenance from `faberlang/releases`).

**Shell installer** *(verifies SHA-256, installs into
`<prefix>/toolchains/<version>/`, atomically flips `<prefix>/current`, exposes
`<prefix>/bin/faber` and `<prefix>/bin/fsh`, and installs
`faber-device-runtime` when published — default prefix `~/.faber`; add
`~/.faber/bin` to `PATH`)*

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
<summary>Quick start: scripts (<code>fsh</code>), embedded agent skills, LSP/MCP, and diagnostics</summary>

```sh
# Run scripts, inline snippets, or open the interactive paste-first TTY sandbox
fsh -c 'import from "norma:console"
console.out ⇇ "§\n"(6 * 7)'
fsh script.fab --flag value                # supports line-1 `#!/usr/bin/env fsh` shebang

# Read or install the 8 embedded agent & reference skills shipped inside `faber`
faber skill list
faber skill read faber                     # also: faber-types, faber-collections, faber-errors,
                                           # faber-packages, faber-norma, faber-kernels, faber-ide
faber skill install --dest <dir> all       # install all 8 skills into a coding-agent skills directory

# Explore the stdlib, grammar, diagnostics, cost classes, and IR cache
faber doc norma                            # list all 122 embedded Norma modules (`faber doc norma:fs`)
faber explain E1137                        # explain any keyword, glyph, built-in method, or code
faber format --common --write src/         # format in idiomatic common mode
faber check --deny W0046 src/              # enforce the cognitive-complexity budget (default 12)
faber cost src/                            # audit static MIR cost classes
faber cache status                         # inspect package-local v2 IR cache (`target/faber/ir/v2`)

# Start built-in editor and agent servers over stdio
faber lsp                                  # Language Server Protocol server
faber mcp serve                            # read-only Model Context Protocol server
```

For shared modules across `fsh` script directories, use a library provider rather
than `../`: parent traversal is rejected even within a package root. For example:

```text
scripts/
  faber.toml
  stage/run.fab
  libhome/shared/faber.toml
  libhome/shared/src/helper.fab
```

In `scripts/faber.toml`, set `[paths]` `library_home = "libhome"`. Give the
library its own manifest with `[package]` name and version, `[library]`
`provider = "shared"`, `[paths]` `source = "src"`, and `[build]` `kind = "lib"`.
Then `stage/run.fab` can use `import from "shared:helper"`; public declarations
in `helper.fab` are available to it. `--library-home` can override the manifest
setting. A kebab-case script imported from its co-located `+++ faber test`
section needs an explicit binding: `import from "./review-history" review_history`.

</details>

<details>
<summary>Version pinning, updates, and manual tarball install</summary>

**Pin an exact release or custom prefix**
```sh
curl -fsSL https://raw.githubusercontent.com/faberlang/faber/main/install.sh \
  | sh -s -- --version 1.42.0 --prefix "$HOME/.local"
```

**Check, update, verify, or switch installed versions**
```sh
faber update --check
faber update
faber update --edge          # latest corpus-verified rolling build of main
faber update --danger-zone   # latest unverified hourly build of main
faber versions               # list installed versions and active toolchain
faber uninstall --version 1.41.0  # remove an unused installed version (or `--edge` / `--all`)
faber --version --verify     # verify binary commit against release tags/channels
```

`install.sh` installs each release side by side under
`<prefix>/toolchains/<version>/`, atomically points `<prefix>/current` at the
active toolchain, and links `<prefix>/bin/faber` and `<prefix>/bin/fsh` through
`current` so `PATH` never changes (`faber update --version 1.41.0` switches
back; pass `--no-device` to skip installing `faber-device-runtime`). Rolling
builds downloaded with `faber update --edge` or `--danger-zone` are cached
alongside releases so you can switch back at any time.

**Manual tarball install**

Download the archive and its `.sha256` file into one directory, verify it, and
put `faber` on `PATH` (on Linux the platform name is `x86_64-unknown-linux-gnu`):

```sh
shasum -a 256 -c faber-v1.42.0-aarch64-apple-darwin.tar.gz.sha256   # Linux: sha256sum -c
tar -xzf faber-v1.42.0-aarch64-apple-darwin.tar.gz
sudo mv bin/faber /usr/local/bin/faber
faber --version
```

</details>

<details>
<summary>Build open-source core from a local checkout (Rust toolchain)</summary>

Requires a recent stable Rust toolchain (edition 2024; 1.96 or later). The
default build runs programs with Cranelift (`clif-jit`):

```sh
cargo build --release --locked -p faber
target/release/faber-bare run program.fab
target/release/faber-bare check program.fab
target/release/faber-bare format --common --check program.fab
```

The Stage 2 build links one Rust library generated from `native/norma/`.
The Fortran, Haskell, ISA, WASM and WGSL emitters use that shared library.
From a clean checkout, generate the native bootstrap sources first.

```sh
./scripta/generate-native
cargo build --release --locked -p faber-bundle --bin faber-thin --no-default-features --features emit-rust,prebuilt-clif-runtime
./scripta/generate-fab-emitters --faber target/release/faber-thin
cargo build --release --locked -p faber-bundle --bin faber-full --features all-emitters,prebuilt-clif-runtime
```

The generator writes `norma.rs` and one Rust file per emitter under
`target/generated-emitters` (or the selected output directory). Explicit
target selections still generate Norma. To reuse generated files, set
`FABER_GENERATED_EMITTERS_DIR` to their absolute directory for the Stage-2
build. Missing files and emitters without external Norma reexports are refused.
Regenerate after changing Stage 1, Norma, or an emitter. Generation can refuse
constructs the Rust emitter does not yet support. Successful generation alone
does not verify the resulting emitters. The full build requires all five
generated providers and refuses placeholder implementations.

Cargo names the development, bootstrap and complete executables `faber-bare`,
`faber-thin` and `faber-full`. Managed Unix installations default to
`bin/faber -> faber-full`. Windows uses a hard link or copy. The release
archive keeps its regular `bin/faber` or `bin/faber.exe` entry.
For a local release build, `./scripta/use` selects `faber-full` in
`~/.local/bin`. Pass `bare` or `thin` to select another built variant.
For a debug bundle, run `./scripta/build-faber-full`. The bare compiler
ignores installed first-party emitters. Tests can explicitly set
`FABER_BARE_PLUGIN_DIR` to the directory containing their fixture plugins.

The generator stamps `norma.rs` with the Stage 1 input fingerprint and a
digest of the generated Rust. Both the generated library and the Rust package
builder verify this stamp before using the source. To recover from a stale or
unstamped file, unset `FABER_GENERATED_EMITTERS_DIR`, rebuild Stage 1, and
rerun the generator as above. Directly redirecting `faber emit` produces an
unstamped file. To generate only Norma, pass `norma` as the target.

Rust package builds use the verified library through the content-keyed Rust
dependency cache. Explicit provider overrides retain their own implementation.

The full clean-checkout quick check and test suites are listed in
[CONTRIBUTING.md](CONTRIBUTING.md).

</details>

## What is in this repository

This repository is a self-contained **80-member Rust workspace** (`crates/`,
`runtime/`, `emitters-rs/`, `emitters-gen/`) paired with pure-Faber libraries
(`native/`), pure-Faber emitters (`emitters/`), pure-Faber developer tools
(`tools/`), embedded skills (`skills/`), grammar sources (`grammar/`), sealed
locale packs (`locale/`), and verification suites (`corpus/`).

| Path | Component | Role |
| --- | --- | --- |
| `crates/radix-*` | Front end, Five IRs & IDE | Lexer, parser, semantic analysis (`flow_range`), HIR, AIR, MIR, LIR, KIR, Stage-0 target core (`radix-target-fab`), built-in LSP (`radix-lsp`), and MCP (`radix-mcp`) |
| `crates/radix-mir-clif`, `crates/radix-kir-clif`, `runtime/clif`, `runtime/rt-v1-core` | Cranelift backend & host runtime | Root-arena host runtime, native AOT executables (`-t clif`), in-memory `clif-jit` (`faber run` / `faber test` / `fsh`), recyclable tensor regions, and CPU KIR codegen |
| `crates/radix-device-*`, `crates/faber-device-runtime` | Device, GPU & cluster runtimes | In-process CPU, Apple Metal, NVIDIA CUDA (PTX), AMD HIP, and authenticated distributed cluster (`DeviceMesh`) execution |
| `crates/faber`, `crates/faber-bundle`, `crates/proba`, `crates/faber-leaf` | `faber` CLI & native leaves | `init`, `check`, `build`, `cache`, `run`, `shell`/`fsh`, `test`, `format`, `convert`, `migrate`, `emit`, `ir`, `doc`, `explain`, `skill`, `lsp`, `mcp`, `cost`, `corpus`, `perf`, `targets`, `doctor`, `debug`, `worker`, `update`, `versions`, `uninstall`, and native I/O leaves |
| `emitters/` | Pure-Faber emitters (20) | Standalone pure-Faber packages (`isa`, `llvm`, `wasm`, `wasm32`, `metal`, `cuda`, `wgsl`, `stablehlo`, `aarch64`, `x86_64`, `python`, `blood`, `odin`, `basic`, `evm`, `cobol`, `pascal`, `fortran`, `haskell`, `sexp`) |
| `emitters-rs/` | In-tree Rust emitters (9) | IR-only Rust emitter plugins (`amd`, `c`, `cuda`, `go`, `metal`, `python`, `rust`, `swift`, `ts`), AMD wavefront subcrates, and `faber-rt-rust` |
| `emitters-gen/` | Stage-2 generated emitters (5) | In-process Rust emitter libraries compiled from `emitters/` (`fortran`, `haskell`, `isa`, `wasm`, `wgsl`) plus `crates/faber-gen-norma` and `crates/faber-lir-bridge` |
| `native/norma`, `native/radix-target` | Standard library & Stage-0 core | **125** Norma `.fab` files across 35 active namespaces (**122** modules in `faber doc norma`: 26 user-facing namespaces + 9 compiler/IR/ISA/object namespaces including `norma:isa` and `norma:object`, aliased as `faber:*`) plus Stage-0 target policy library |
| `tools/` | Pure-Faber tools (5) | `charon-extract`, `charon-import`, `charon-diff`, `rust-import`, and `backend-bench` |
| `skills/` | Embedded & repo skills | **8** release skills embedded in `faber` (`skills/release/`, served via `faber skill read` and compiled into *The Faber Language Reference* PDF; see [skills/README.md](skills/README.md)) plus repository skills |
| `grammar/`, `locale/` | Grammar & locales | Canonical EBNF grammar (`grammar/sources/source.fg`) and **14** bundled reader-locale packs (2 core `en`/`la` + 12 translated) |
| `corpus/` | Conformance corpus | **9,300+** programs across **9** suites (`reference`, `behavior`, `product`, `device`, `norma`, and more) |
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
Third-party plugin problems belong to the plugin's own repository; release and
install problems to [faberlang/releases](https://github.com/faberlang/releases).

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
