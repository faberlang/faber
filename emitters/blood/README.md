# Faber to Blood

`faber-emit-blood` translates one checked [Faber](../../README.md) module into
[Blood](https://github.com/anomalyco/blood) source. The plugin is written in
Faber. It consumes typed HIR and produces one `.blood` file. This preview
supports scalar helpers, integer operations, counted loops, selected data
structures, and one integer line of output. Building, running, and packaging
remain separate Blood toolchain operations.

## How the languages fit together

Faber lets readers write the same language in different locales. The compiler
resolves those spellings, names and types before the emitter sees the program.
Its HIR can distinguish an exact integer calculation from a value stored in a
fixed-width cell. That distinction matters even when both languages spell
the final type `i64`.

Blood is a systems language with native and WebAssembly targets. Its
[ownership model](https://github.com/anomalyco/blood/blob/dev/docs/guide/ownership.md)
distinguishes reading, mutating and moving values at a call. Its
[effect system](https://github.com/anomalyco/blood/blob/dev/docs/guide/effects.md)
makes services and failures explicit in function signatures. A small program
that prints an integer already exercises both language designs. Faber resolves
a console sink and a format expression. Blood asks the entry point to declare
the standard I/O service and how write errors leave the function.

The Faber examples here use the English reader locale. The right column
describes the implemented subset.

| Faber source or HIR | Generated Blood and limits |
| --- | --- |
| A single `main` block | A public `main()` in namespace `trial`. Helpers are private. |
| A synchronous helper with ordinary scalar parameters | A typed `fn` with positional arguments. The callee reads the scalar values. A single mutable i64 argument must name a writable local. A consuming text parameter accepts a literal. |
| Resolved definitions | Functions use `f_`, parameters `p_`, and locals `l_` followed by a definition index. Two bindings can share a source spelling without capturing one another. |
| Fixed integer cells and booleans | Signed and unsigned widths of 8, 16, 32 and 64 bits. Literal validation includes both endpoints. |
| Integer arithmetic | Checked addition, subtraction and multiplication for qualified i64 stores. Signed division floors and remainder follows the divisor. |
| Integer conversions | Identity and value-preserving widening. An i64 source can narrow to an 8-, 16- or 32-bit cell with a checked fallback, wrapping or saturation. |
| Counted ranges | Exclusive and inclusive endpoints, forward and reverse traversal, positive literal steps, guards, filtering, and local break and continue. |
| Initialized `let` and `mut` locals | Blood uses `let` for both. The emitter checks the original mutability before allowing reassignment. |
| Integer comparisons and boolean equality | Typed, parenthesized comparisons. A condition must be boolean. |
| `if` with optional `else` | Nested blocks with separate local scopes. A helper ends in a direct return or a supported exhaustive match. |
| Records | A fresh local record becomes a Blood struct with scalar fields. Initializers preserve source order. Writes check both local and field mutability. |
| Closed variants | A Blood enum with checked alternatives. An exhaustive match may return a scalar literal or a bound payload from each arm. |
| Optional scalar | `Option<T>` separates absence from present zero and false. Presence checks and lazy defaults preserve that distinction. |
| Text | Owned literals escape interpolation markers. Equality and inequality compare text without introducing normalization. |
| Scalar list | A local literal becomes a `Vec` of i64 or bool. Its known length and constant in-bounds element reads and writes are supported. |
| One integer line written directly in `main` | A typed temporary and `std.sys.Stdio.write_out`. The entry point declares `needs` and `fails`, and `?` propagates the write failure. The older `print` shape is also recognized. |

### Which numeric rules matter?

Faber [integer division](../../grammar/sources/source.fg) floors. Dividing
−7 by 3 gives −3, with remainder 2. Blood's signed division truncates toward
zero, so the emitter adjusts inexact quotients when the signs differ. This
rule is independent of [nearest rounding](../../corpus/reference/operator-group/round-nearest/rounding-glyphs.fab),
which sends a halfway value to the even neighbor. Floating-point and decimal
operations are outside this preview.

Blood [checks arithmetic and wraps integer conversions](https://github.com/anomalyco/blood/blob/dev/docs/guide/traps.md).
Faber can require a wider intermediate before checking a store. For instance,
the square of 4,000,000,000 exceeds i64, but its remainder modulo 1009 is
213. The [wide product helper](src/wide.fab) computes that remainder without
storing the square in a machine integer. Other unproved wide expression
trees are refused. Source and target can report different diagnostics on
a failing operation.

For a product immediately consumed by remainder, the emitter can use direct
i64 multiplication when both operands are resolved parameters whose full
declared domains fit: signed or unsigned widths through 32 bits, except two
u32 operands. It widens both operands before multiplying and retains the
divisor-signed remainder and zero-divisor trap. For example, the
[signed endpoint fixture](tests/fixtures/numeric/bounded_product_positive.fab)
prints `600`; the [u32 by u16 fixture](tests/fixtures/numeric/bounded_unsigned.fab)
prints `504`. The emitter validates parameter identities and types; it does
not infer bounds from callers, locals or loop binders. Unproved supported i64
products use the exact helper; unsupported widths, including a full-domain
u32 by u32 product, are refused.

### Ownership boundaries

Faber class bindings can share storage. Assigning one mutable record to
another and then changing a field can affect reads through the first binding.
An ordinary Blood struct copy would lose that behavior. The emitter accepts
fresh scalar records and rejects [record aliases](tests/fixtures/aggregates/alias.fab),
including aliases introduced inside a branch.

A [list slice](tests/fixtures/aggregates/sliced_copy.fab) can retain the
original element after the source is updated. A Blood borrowed view has
different mutation and lifetime rules. The preview refuses this copy case
and [returned views with multiple possible owners](tests/fixtures/aggregates/returned_view.fab).
It also refuses dynamic indexes, container replacement, general partial
moves, and nonliteral transfers without sufficient ownership evidence.

Dynamic strides, unbounded loops, generic calls, additional imports,
user-defined failure handling and device code remain outside this subset. See the [Blood emitter epic](https://github.com/faberlang/faber/issues/1511).

## A complete translation

The [example fixture](tests/fixtures/preview/example.fab) chooses the smaller
of two integers. The test suite checks that both CLIF and Blood print `7`
followed by a newline.

```faber
+++ toml
locale = "en"

+++ latex explain
The README example selects the smaller of two integers and writes it once.

+++ faber
import from "norma:console"

fn smaller(i64 a, i64 b) → i64 {
    mut i64 result ← b

    if a ≺ b {
        result ← a
    }

    return result
}

main {
    console.out ⇇ "§\n"(smaller(7, 20))
}
```

The generated helper keeps the mutable local. Only the entry point acquires
the console service.

```blood
namespace trial

fn f_1(p_1: i64, p_2: i64) -> i64 {
    let l_3: i64 = p_2
    if (p_1 < p_2) {
        l_3 = p_1
    }
    return l_3
}

pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } {
    let output_value: i64 = f_1(7, 20)
    std.sys.Stdio.write_out("${output_value}\n")?
}
```

## Build and try it

Run from the Faber repository root with a matching compiler on PATH. The
preview was verified with Faber 1.42.0, HIR schema 169 and
[Blood 0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19).
Blood is pre-alpha. Its [language guide](https://github.com/anomalyco/blood/blob/dev/docs/guide/language.md)
tracks development and may differ from the pinned compiler.

```sh
export FABER="$(command -v faber)"
export PLUGIN="$PWD/target/plugins/faber-emit-blood"
"$FABER" build -t clif --out-dir target/plugins emitters/blood
export PATH="$PWD/target/plugins:$PATH"
"$PLUGIN" capabilities
"$FABER" emit -t blood emitters/blood/tests/fixtures/preview/example.fab
```

For a standalone test, create a new disposable Blood package named `trial`.
Its manifest selects `trial.main`. Only the test harness and this step need
the Blood compiler.

```sh
export BLOOD="$(command -v blood)"
demo="$(mktemp -d)"
(cd "$demo" && "$BLOOD" new trial)
"$FABER" emit -t blood emitters/blood/tests/fixtures/preview/example.fab > "$demo/trial/main.blood"
(cd "$demo/trial" && "$BLOOD" check && "$BLOOD" run)
```

## Inspect and verify

```sh
"$FABER" explain --path emitters/blood/src
"$FABER" test emitters/blood
"$FABER" run --target clif-jit emitters/blood/tests/protocol.fab
"$FABER" run --target clif-jit emitters/blood/tests/ownership.fab
"$FABER" run --target clif-jit emitters/blood/tests/verify.fab
```

The [verification suite](tests/README.md) compares actual output and checks
that rejected programs leave stdout empty. To isolate a failure, save the
HIR and pass it to the plugin directly.

```sh
"$FABER" emit -t hir emitters/blood/tests/fixtures/preview/example.fab > target/example.hir
"$PLUGIN" emit target/example.hir
```

A direct invocation exits with 65 for invalid input and 2 for unsupported
lowering. The Faber host wraps these statuses in its own diagnostic.
Every implementation file carries both `+++ latex explain` and
`+++ faber test`. The integration runners require `trash` on PATH for
their disposable directories.

| Question | Start here |
| --- | --- |
| What does the host negotiate and how does a refusal travel? | [Entry point](src/main.fab), [protocol](src/protocol.fab) |
| How is the document checked and how do node IDs work? | [Artifact](src/artifact.fab), [HIR navigation](src/hir.fab) |
| How are helpers and the entry point assembled? | [Module lowering](src/lower.fab), [signatures](src/functions.fab) |
| How do types, names and calls resolve? | [Scalars](src/scalar.fab), [expressions](src/expr.fab) |
| Where are branches, writes and console origins checked? | [Statements](src/statements.fab), [output](src/output.fab) |
| How are intermediate widths and storage decisions checked? | [Widths](src/widths.fab), [arithmetic](src/arithmetic.fab), [evaluation order](src/evaluation.fab) |
| Where are conversions and numeric policies implemented? | [Conversions](src/conversions.fab), [policies](src/policy.fab) |
| What corrects signed division and handles wide products? | [Division](src/division.fab), [product remainder](src/wide.fab) |
| How are range bounds and control flow decoded? | [Range decoding](src/ranges.fab), [statement emission](src/statements.fab) |
| How do binding and argument modes constrain writes? | [Bindings](src/bindings.fab), [ownership](src/ownership.fab), [value types](src/value_types.fab) |
| Which aggregate representations are supported? | [Records](src/records.fab), [optional values](src/optional.fab), [text](src/blood_text.fab) |
| How does a match resolve its alternatives? | [Definition lookup](src/nominal.fab), [variants](src/variants.fab), [matching](src/matching.fab) |
| What makes a list index safe? | [Sequence literals](src/sequence.fab), [checked access](src/sequence_access.fab) |
