<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/faber-hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/faber-hero-light.svg" />
  <img alt="Faber — Written by models, read by people" src="assets/faber-hero-light.svg" width="100%" />
</picture>

<p><strong>A programming language designed to be written by language models and read by people — built on uniform mechanical rules and compiling cleanly across CPUs, GPUs, and host languages.</strong></p>

<p>
  <a href="https://faberlang.github.io/proof/papers/00-introducing-faber.pdf"><img alt="Paper 00: Introducing Faber (PDF)" src="https://img.shields.io/badge/paper-Introducing%20Faber%20(PDF)-1f4e79?style=flat-square" /></a>
  <a href="https://github.com/faberlang/faber/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/faberlang/faber/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/faberlang/releases/releases/latest"><img alt="Latest Release" src="https://img.shields.io/github/v/release/faberlang/releases?style=flat-square&label=release&color=c48a3a" /></a>
  <a href="https://faberlang.org"><img alt="Docs" src="https://img.shields.io/badge/docs-faberlang.org-0284c7?style=flat-square" /></a>
  <a href="#license-and-authorship"><img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-334155?style=flat-square" /></a>
</p>

<p>
  <a href="https://faberlang.github.io/proof/papers/00-introducing-faber.pdf"><strong>Paper 00 (PDF)</strong></a> ·
  <a href="#what-it-looks-like"><strong>Tour</strong></a> ·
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
> **Read the introductory technical paper:** [**Paper 00 — *Introducing Faber: A Post-Keyboard Language for Automated Authorship and Human Review* (PDF)**](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) · [All technical papers](https://faberlang.github.io/proof/) · [LaTeX source & verified examples](https://github.com/faberlang/proof/tree/main/papers/00-introducing-faber)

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

Type-first declarations, nullability as a union (`int ∪ none`), conversions that name how they round or recover (`⊥`), and failure as a typed second return channel (`⇥`).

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

Every program below runs with `faber run`, and the kernel example with
`faber run --device cpu`; the output is shown after each.

### Tensors and shapes in the type

Outer product `⊗`, matrix product `⋅`, element-wise product `⊙` and transpose
`⊺` are glyphs, and shapes are part of the type: a mismatch is a compile error
(`SEM011 glyph_hadamard_shapes_mismatch`), not a run-time surprise.

```fab
import from "norma:console"

main {
    let vf32[3] a ← [1.0, 2.0, 3.0] ↦ vf32[3]
    let vf32[2] p ← [1.0, 1.0] ↦ vf32[2]
    let vf32[4] s ← [1.0, 2.0, 3.0, 4.0] ↦ vf32[4]

    let matrix<f32, [3, 2]> left ← a ⊗ p
    let matrix<f32, [2, 4]> right ← p ⊗ s
    let matrix<f32, [3, 4]> product ← left ⋅ right
    console.out ⇇ "§\n"(product)

    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, 3] m ← flat ↦ tf32[2, 3]
    let tf32[3, 2] t ← m ⊺.materialize()
    let tf32[2, 2] gram ← m ⋅ t
    let tf32[2, 3] squares ← m ⊙ m
    console.out ⇇ "§\n"(gram.flatten())
    console.out ⇇ "§\n"(squares.sum())
}
```

```text
[[2.0, 4.0, 6.0, 8.0], [4.0, 8.0, 12.0, 16.0], [6.0, 12.0, 18.0, 24.0]]
[14.0, 32.0, 32.0, 77.0]
91.0
```

### Errors are a typed channel

A function declares what it can fail with after `⇥`. A caller either supplies a
recovery value with `⊥` or handles the error, matching its variants and their
data.

```fab
import from "norma:console"

union DivError {
    ByZero { int numerator },
    Negative { int divisor }
}

fn divide(int a, int b) → int ⇥ DivError {
    if b ≡ 0 then throw variant ByZero { numerator = a }

    if b ≺ 0 then throw variant Negative { divisor = b }

    return a / b
}

fn report(int a, int b) → string {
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
    console.out ⇇ "§\n"(divide(84, 2) ⊥ -1)
    console.out ⇇ "§\n"(divide(84, 0) ⊥ -1)
    console.out ⇇ "§\n"(report(84, 2))
    console.out ⇇ "§\n"(report(7, 0))
    console.out ⇇ "§\n"(report(7, -3))
}
```

```text
42
-1
84 / 2 = 42
cannot divide 7 by zero
negative divisor -3
```

<details>
<summary><strong>The store rule</strong> — exact math in the ether; width policy at the store</summary>

Arithmetic is exact in the expression; the cell's policy applies once, at the
store. `(200 + 100) / 2` in a `wrapping<u8>` is `150`, not `44`. A plain `u8`
cell traps, and only the store that does not fit traps.

```fab
import from "norma:console"

main {
    let wrapping<u8> a ← 200
    let wrapping<u8> b ← 100
    let wrapping<u8> mean ← (a + b) / 2
    console.out ⇇ "§\n"(mean)

    let saturating<u8> hi ← 250
    let saturating<u8> chain ← hi + 200 - 100
    console.out ⇇ "§\n"(chain)

    let int big ← 300
    let wrapping<u8> wrapped ← big ↦ wrapping<u8>
    let saturating<u8> clamped ← big ↦ saturating<u8>
    console.out ⇇ "§\n"(wrapped)
    console.out ⇇ "§\n"(clamped)

    let u8 x ← 255
    let int exact ← x + x
    console.out ⇇ "§\n"(exact)
    let u8 y ← x + 1
    console.out ⇇ "§\n"(y)
}
```

```text
150
255
44
255
510
error: 256 does not fit in `u8` (declaration of `y`)      (stderr, exit 70)
```

</details>

<details>
<summary><strong>Loops and reductions</strong> — directional ranges, lockstep <code>with</code>, and <code>reduce via</code></summary>

Ranges are ascending; use `for reverse` to walk a two-bound range downward. Nested `for range` clauses compose by comma:
each comma opens the next loop inward, outermost first. `with` joins sources in
a single lockstep `from` clause (`for from a with b let x with y`); commas never
join sources. `at [...]` coordinates follow clause order, outer first. A
reduction is an expression with an optional body.

```fab
import from "norma:console"

main {
    for reverse 0…10 step 4 let i {
        console.out ⇇ "§\n"(i)
    }

    for range 1…2, range 1…3 let row, col {
        console.out ⇇ "§\n"(row * col)
    }

    let list<int> price ← [4, 9, 2]
    let list<int> count ← [3, 1, 5]
    mut int bill ← 0

    for from price with count let p with n {
        bill ← bill + p * n
    }

    console.out ⇇ "§\n"(bill)

    let tf32[5] x ← [3.0, 1.0, 4.0, 1.0, 5.0] ↦ tf32[5]
    console.out ⇇ "§\n"(reduce via max from x)
    console.out ⇇ "§\n"(reduce via argmax from x at [i] let s { return s })
    console.out ⇇ "§\n"(reduce via count from x at [i] let s { return s ≻ 2.0 })
}
```

```text
10
6
2
1
2
3
2
4
6
31
5.0
4
3
```

</details>

<details>
<summary><strong>Bits are not numbers</strong> — width-exact <code>b8</code>…<code>b64</code> and explicit float bit views</summary>

`b8` … `b64` are exactly N bits: a shift acts at the type's width, and a float's
bit pattern is reached by an explicit conversion, never a cast. The same shift
on an `int` is arithmetic.

```fab
import from "norma:console"

main {
    let b8 pattern ← 0xf3
    let b8 left ← pattern ⇐ 4
    let b8 cleared ← (pattern ⇐ 4) ⇒ 4
    console.out ⇇ "§\n"(left)
    console.out ⇇ "§\n"(cleared)
    console.out ⇇ "§\n"(∼pattern)

    let int number ← 0xf3
    console.out ⇇ "§\n"(number ⇐ 4)

    let f32 one ← 1.0
    let b32 bits ← one ↦ b32
    console.out ⇇ "§\n"(bits)
}
```

```text
0x30
0x03
0x0c
3888
0x3f800000
```

</details>

<details>
<summary><strong>Conversions, rounding, and optionality</strong> — named rounding modes and union absence</summary>

A float reaches an integer only through a named rounding mode
(`SEM016 float_to_integer_requires_rounding` otherwise). Absence is a type.

```fab
import from "norma:console"

main {
    let float x ← 2.5
    let float y ← -2.5
    console.out ⇇ "§\n"("§ § §"(x ↦ int via half_even, x ↦ int via floor, x ↦ int via ceil))
    console.out ⇇ "§\n"("§ §"(y ↦ int via half_even, y ↦ int via trunc))

    let int parsed ← "4x" ↦ int ⊥ -1
    console.out ⇇ "§\n"(parsed)

    let list<int> xs ← [10, 20, 30]
    let int ∪ none tenth ← xs.get(9)
    console.out ⇇ "§\n"(tenth)
    console.out ⇇ "§\n"(tenth coalesce 0)
}
```

```text
2 2 3
-2 -2
-1
none
0
```

</details>

<details>
<summary><strong>Kernels</strong> — one kernel running on <code>--device cpu</code>, <code>--device metal</code>, and <code>--device cuda</code></summary>

A kernel has its own declaration head, with its tier after the parameter list,
and `@ public` makes it callable from host code. The same source runs on the
CPU with `--device cpu`, and on a GPU with `--device metal` or `--device cuda`
in the released binary. Writable kernel arguments must not overlap
(`SEM057 kernel_argument_overlap`).

```fab
import from "norma:console"

@ public
kernel halve(tf32[4] a) relaxed → tf32[4] {
    return a / 2.0
}

main {
    let tf32[4] x ← [1.0, 2.0, 3.0, 4.0] ↦ tf32[4]
    console.out ⇇ "§\n"(halve(x))
}
```

Save it as `halve.fab` and run it on the CPU:

```sh
faber run --device cpu halve.fab
```

```text
[0.5, 1.0, 1.5, 2.0]
```

</details>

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
| `←` | store a value at run time (assignment) |
| `→` | return / result type |
| `⇥` | the error channel: what a function can fail with |
| `↦` | explicit conversion |
| `≡` `≢` | equality and its negation (whole values, every type) |
| `∈` `∉` | membership |
| `⊙` `⋅` `⊗` `⊺` | element-wise product, matrix/dot product, outer product, transpose |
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
  `=`). Each writes its type slot (`let int count ← 0`, `mut list<string> names ← []`);
  `_` in the slot asks for inference (`PARSE010 binding_type_slot_required`
  otherwise). Nullability is a union (`string ∪ none`), not a sigil. Crossing
  number families requires `↦`, lossy conversions name their rounding
  (`x ↦ int via floor`), and fallible conversions take `⊥` or propagate on `⇥`.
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
  words and diagnostics come from locale packs (English, Latin, Arabic, Hindi,
  Thai, Vietnamese, Simplified and Traditional Chinese, and more). Every pack
  compiles to the same program, `faber convert` translates between them, and
  packs never mix within one file.

</details>

## Targets

One front end and two intermediate representations (**Typed HIR** and **Checked
MIR**) feed about two dozen code generators. A construct a target cannot express
yet is rejected by name (`unsupported on target <t>: <construct>`), never
approximated.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/pipeline-light.svg" />
  <img alt="Faber Compilation Architecture: Front End into Typed HIR and Checked MIR feeding host languages, native Cranelift, MIR oracle, and GPU kernels" src="assets/pipeline-light.svg" width="100%" />
</picture>

> [!NOTE]
> Plain `faber run` compiles in memory with Cranelift (`clif-jit`). Run inline
> snippets with `fsh -c '<statements>'` / `fsh -e '<program>'` on the Cranelift
> JIT.

<!-- target-maturity:begin -->
How mature each target is, measured on the corpus (906 programs the suite runs, each with expected output; 306 more are meant to be refused). "Suite" counts are cases that pass in the corpus suites (`faber corpus`) out of the cases the suite applies to; the rest are pinned expected failures. A library file with no entry function has nothing to run, so it counts on a compiled target when it emits and builds, and on the runner when it checks and lowers to valid MIR. C and Haskell are measured outside the suite: each single-file program the runner executes and passes was emitted, built with the real toolchain, and its output and exit status compared with the runner's.

| Target | `-t` | Output | Evidence | Source |
| --- | --- | --- | --- | --- |
| **Reference** | | | | |
| MIR runner | (`faber run --device interpreter`) | executes the program; the oracle | suite 901 / 906 (the rest are pinned expected failures); 53 of the passes are library files with no entry function, which count when they check and lower to valid MIR | source build only (`interpreter` feature); not in the official binary |
| Faber | `faber` | canonical Faber in the source's locale (`format`, `convert`) | round-trip 872 / 876 | public |
| FMIR / FHIR | `fmir`, `fhir` | serialized MIR and analyzed HIR artifacts | no corpus lane (exercised by the package build and run tests) | public |
| **Application languages** | | | | |
| Rust | `rust` | Rust source, or a full Cargo project | suite 864 / 898 | official binary |
| Go | `go` | Go source | suite 741 / 905 | official binary |
| TypeScript | `ts` | TypeScript source | suite 812 / 905 | official binary |
| Swift | `swift` | Swift source | suite 469 / 905 | official binary |
| Python | `python` | self-contained Python | suite 642 / 877 | official binary |
| Haskell | `haskell` | Haskell source | 91 of 818 single-file programs emit; 33 of those match the runner | official binary |
| **Systems and native** | | | | |
| C | `c` | C11 with a header-only runtime | preview: 394 of 818 single-file programs emit; 359 of those match the runner | public |
| LLVM | `llvm-text` | LLVM IR text (emit only; no native executable lane) | emit only | official binary |
| WebAssembly | `wasm`, `wasm-text` | WebAssembly text | suite 611 / 905 assemble (no host runtime yet) | official binary |
| Cranelift | `clif`, `clif-jit` | native objects with no external toolchain, or in-memory code for `faber run` | preview: suite 666 / 876 | public |
| **GPU kernels** (kernel functions only) | | | | |
| Metal | `metal-text` | Metal Shading Language | kernel programs only | official binary |
| WGSL | `wgsl-text` | WebGPU compute shaders | kernel programs only | official binary |
| CUDA | (`--device cuda`) | PTX built at run time from NVVM IR (needs `clang` with the NVPTX target) | kernel programs only: `faber run --device cuda` runs whole-tensor and lane-form kernels on NVIDIA GPUs | official binary |
| **Validation** | | | | |
| Racket | `sexp` | Racket s-expressions (a validation target) | suite 680 / 887 | official binary |
| **Experimental** (not in the released `faber`) | | | | |
| Fortran, COBOL, Pascal, Odin, BASIC | `fortran`, `cobol`, `pascal`, `odin`, `basic` | historical languages, a deliberate subset | default-off features; no corpus lane | private source |
<!-- target-maturity:end -->

<details>
<summary>Target notes &amp; measurement methodology</summary>

- **"Match" vs "emit":** "Match" counts compare the emitted program's output
  and exit status with the runner's for the single-file programs the runner
  passes; "emit" alone means source was produced, not that it built.
- **C and Cranelift previews:** both are in the default `faber` build and reject
  unsupported constructs by name. `--target clif-jit` selects the in-memory
  Cranelift route with no fallback (also the default for plain `faber run`);
  tensors, matrices and other device values require a device run
  (`--device cpu|metal|cuda|amd`).
- **Historical targets:** Fortran, COBOL, Pascal, Odin, and BASIC cover a
  deliberate subset (scalars, text, simple collections) and reject the rest by
  name — partly as a test of the rule that targets implement Faber and never the
  reverse. They are default-off features not shipped in released `faber`.
- **Standard-library I/O:** wired in full on Rust and the MIR runner (Go has
  standard I/O, clocks and randomness; WebAssembly has standard I/O; Cranelift
  has clocks). Other targets reject I/O programs, which accounts for much of the
  gap vs Rust. Run `faber targets` to inspect each target's I/O support.
- **Public vs official binary:** "Public" means the generator's source lives in
  this repository; "Official binary" means it ships in the released `faber`
  binary. Missing targets are rejected with `PKG001 target_not_in_this_build`.
- **External emitter plugins:** `rust` and `wasm` are not compiled into this
  repository's build. Each is served by an external emitter plugin
  (`faber-emit-rust`, `faber-emit-wasm`), discovered in `~/.faber/emitters` or
  on `PATH` and installed with `faber library install @faberlang/faber-emit-<target>`.
  Without a compatible plugin the target is refused by name with
  `PKG001 target_not_in_this_build`; there is no fallback. `faber targets`
  lists what the current build and installed plugins provide.
- **Generated table:** the table above is measured from the corpus suite at
  release time, not edited by hand. TypeScript's integer-carrier capability is
  tracked separately (`i64`, `u64`, and default `int` use `number` in the
  safe-integer interval and `bigint` outside it; narrower widths remain
  `number`; see [faberlang.org](https://faberlang.org)).

</details>

## Install

Prebuilt `faber` binaries for **macOS (Apple silicon)** and **Linux (x86-64)**
are published on the
[releases page](https://github.com/faberlang/releases/releases); this release is
[Faber 1.37.0](https://github.com/faberlang/releases/releases/tag/faber-v1.37.0).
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
  | sh -s -- --version 1.37.0 --prefix "$HOME/.local"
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
(`faber update --version 1.17.0` switches back). If you installed with an
earlier installer, run `install.sh` once to adopt the versioned layout.

**Manual tarball install**

The tarball holds a single file, `bin/faber`. Download the archive and its
`.sha256` file into one directory, verify it, and put `faber` on `PATH` (on
Linux the platform name is `x86_64-unknown-linux-gnu`):

```sh
shasum -a 256 -c faber-v1.37.0-aarch64-apple-darwin.tar.gz.sha256   # Linux: sha256sum -c
tar -xzf faber-v1.37.0-aarch64-apple-darwin.tar.gz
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

The full clean-checkout quick check, the supported test suites, and the
external emitter plugins are listed in [CONTRIBUTING.md](CONTRIBUTING.md).

</details>

## What is in this repository

The compiler, Norma and the IR interfaces are open source. External plugins provide additional emitters and device runtimes.

| Path | Component | Role |
| --- | --- | --- |
| `crates/radix-*` | Front end & middle | Lexer, parser, semantic analysis, typed HIR & MIR, and compiler checks |
| `crates/radix-mir-clif`, `runtime/clif` | Cranelift codegen *(preview)* | Native objects (`--target clif`) and in-memory `clif-jit` for `faber run` |
| `crates/radix-hir-fhir`, `crates/radix-mir-fmir` | Artifact formats | Serialized analyzed HIR and MIR images |
| `crates/faber` | `faber` CLI | `init`, `check` (`--lower`), `run`, `shell` / `fsh`, `test`, `build`, `format`, `doc`, `convert`, `explain`, `corpus`, `doctor`, `targets` |
| `lib/norma` | Norma standard library | Files, processes, time, text, JSON, TOML, HTTP, and more |
| `grammar/`, `locale/` | Grammar & locales | Canonical grammar and multi-language locale packs |
| `corpus/` | Conformance corpus | ~1,200 small programs with expected output or refusal diagnostics |
| [faberlang/proof](https://github.com/faberlang/proof) | Simulations and workloads | Public home for simulations, workloads, stencils and benchmarks |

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
