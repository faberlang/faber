"""Exercise the executable contract with fresh HIR, including failure paths."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FABER = os.environ.get("FABER", "faber")
PLUGIN = Path(os.environ.get("PYTHON_EMITTER", ROOT / "target/faber-emit-python"))


def invoke(*args, stdin=b"", status=0):
    result = subprocess.run(args, input=stdin, capture_output=True, timeout=90)
    assert result.returncode == status, (args, result.returncode, result.stderr)
    return result


def build(root, name, source):
    unit = root / (name + ".fab")
    unit.write_text('import from "norma:console"\n' + source)
    document = invoke(FABER, "emit", "--target", "hir", unit).stdout
    script = root / (name + ".py")
    script.write_bytes(invoke(PLUGIN, "emit", stdin=document).stdout)
    return script


def check(script, stdout, *args, stderr=b"", status=0):
    result = invoke(sys.executable, script, *args, status=status)
    assert (result.stdout, result.stderr) == (stdout, stderr), (script, args, result)


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    check(build(root, "promise_local", r"""
fn pair() async → list<signed> { return [3, 12] }
main async {
    let _ task ← pair()
    let [left, right] ← await task
    console.out ⇇ "§\n"(left * right)
}
"""), b"36\n")

    check(build(root, "pow_and_compare", r"""
main {
    let float base ← 4.0
    console.out ⇇ "§ § § §\n"(-base, base.power(-1.0), 9 ≅ 9.0, 9.0 ≈ 9.000000001)
}
"""), b"-4.0 0.25 true true\n")

    check(build(root, "text_bounds", r"""
import from "norma:text"
fn cap(string word, string ∪ none lower) → string {
    if lower ⊨ none { return text.reverse(word) }
    return text.keep_between(word, "c", "z")
}
main {
    console.out ⇇ "§ § §\n"(cap("雪ab", null), cap("bmd", "c"), text.drop_between("xyz!", "x", "z"))
}
"""), "ba雪 md !\n".encode())

    check(build(root, "sparse_matrix", r"""
main {
    let tf32[2, 3] grid ← [[0.0, 2.0, 0.0], [3.5, 0.0, 4.0]] ↦ tensor<f32, [2, 3]>
    let sf32[2, 3] compressed ← grid ↦ sparse<f32, [2, 3]>
    let tf32[2, 3] unpacked ← compressed ↦ tensor<f32, [2, 3]>
    console.out ⇇ "§ § § §\n"(compressed.count_nonzero(), unpacked.rank(), unpacked[[1, 0]], unpacked[[0, 2]])
}
"""), b"3 2 3.5 0.0\n")

    latin = root / "display.fab"
    latin.write_text('''+++ toml
locale = "la"
+++ faber
importa ex "norma:console"
incipit {
    sit textus name ← "abc"
    sit textus[1] ∪ nihil x ← name.accipe(9)
    console.out ⇇ "§ § §\\n"(x, 2 ≅ 2, 3 ≅ 4)
}
''')
    script = root / "display.py"
    script.write_bytes(invoke(PLUGIN, "emit", stdin=invoke(FABER, "emit", "-t", "hir", latin).stdout).stdout)
    check(script, b"nihil verum falsum\n")

    check(build(root, "sorted_copy", r'''
fn same<T>(T item) → T { return item }
main {
    let list<f64> numbers ← [0.0, -0.0, -4.5, 3.0]
    console.out ⇇ "§\n"(sort via asc from numbers)
    console.out ⇇ "§\n"(sort via desc from numbers)
    console.out ⇇ "§\n"(numbers)
    console.out ⇇ "§\n"(same<string>("kept"))
}
'''), b"[-4.5, -0.0, 0.0, 3.0]\n[3.0, 0.0, -0.0, -4.5]\n[0.0, -0.0, -4.5, 3.0]\nkept\n")

    check(build(root, "choices", r'''
union Choice {
    Value { signed amount },
    Missing
}
fn amount_of(record<cost: signed> ∪ Choice choice) → signed {
    match choice {
        case record as row { return row.cost }
        case Value let amount { return amount }
        case Missing { return -1 }
    }
    return 0
}
main {
    let Choice full ← variant Value { amount = 9 } ∷ Choice
    let Choice absent ← variant Missing ∷ Choice
    let record<cost: signed> row ← record<cost: signed> { cost = 18 }
    console.out ⇇ "§ § §\n"(amount_of(full), amount_of(absent), amount_of(row))
}
'''), b"9 -1 18\n")

    check(build(root, "captures", r'''
class Meter {
    mut signed level
}
fn tick(mut Meter meter, mut signed total, mut list<signed> log) → void {
    meter.level ← meter.level + 2
    total ← total + meter.level
    log.append(total)
}
main {
    mut Meter meter ← Meter { level = 1 }
    mut signed total ← 0
    mut list<signed> log ← []
    let () capture → signed action ← fn () capture → signed {
        tick(mut meter, mut total, mut log)
        return log.length()
    }
    console.out ⇇ "§ §\n"(action(), action())
    console.out ⇇ "§ § §\n"(meter.level, total, log)
}
'''), b"1 2\n5 8 [3, 8]\n")

    check(build(root, "recovery", r'''
class Bin {
    mut signed left
    fn take(signed n) → signed ⇥ string {
        if self.left ≺ n { throw "empty" }
        self.left ← self.left - n
        return self.left
    }
}
main {
    mut Bin bin ← Bin { left = 6 }
    do {
        console.out ⇇ "§\n"(bin.take(2))
        console.out ⇇ "§\n"(bin.take(8))
    }
    catch reason { console.err ⇇ reason }
    console.out ⇇ "§ §\n"(bin.take(1) ⊥ 0, bin.take(9) ⊥ -2)
}
'''), b"4\n3 -2\n", stderr=b"empty")

    check(build(root, "decimal", r'''
fn grows(bool active, d64 n) → bool ⇥ string {
    return active and ((n + 1.0) ↦ d64) ≻ n
}
main {
    let d64 n ← 92233720368.54775807
    do {
        console.out ⇇ "§\n"(grows(false, n))
        console.out ⇇ "§\n"(grows(true, n))
    }
    catch error { console.out ⇇ "overflow" }
}
'''), b"false\noverflow")

    check(build(root, "elementwise", r'''
main {
    let list<f32> values ← [1.5, 2.0, 3.0, 0.5]
    mut tf32[2, 2] x ← values ↦ tensor<f32, [2, 2]>
    let tf32[2, 2] doubled ← x + x
    let tf32[2, 2] original ← doubled - x
    let tf32[2, 2] squared ← original ⊙ x
    console.out ⇇ "§\n"(squared.flatten())
}
'''), b"[2.25, 4.0, 9.0, 0.25]\n")

    check(build(root, "widths", r'''
fn expand(u8 value) → u16 { return value + value }
fn small(signed value) → i8 {
    let i8 result ← value
    return result
}
main {
    let u8 input ← 140
    let wrapping<u8> wrapped ← input + input
    let saturating<u8> limited ← input + input
    console.out ⇇ "§ § §\n"(expand(input), wrapped, limited)
    console.out ⇇ "§\n"(small(-129))
}
'''), b"280 24 255\n", status=70,
          stderr=b"error: -129 does not fit in `i8` (declaration of `result`) (integer overflow)\n")

    check(build(root, "paths", r'''
main {
    let list<signed> lhs ← [1, 4, 7]
    let list<signed> rhs ← [9, 3, 2]
    mut list<signed> kept ← []
    for from lhs with rhs let a with b if a ≻ b {
        kept.append(a)
    }
    kept[0] ← 5
    for reverse 0 … 3 let n {
        console.out ⇇ "§"(n)
    }
    console.out ⇇ " §\n"(kept)
}
'''), b"3210 [5, 7]\n")

    check(build(root, "awaited", r'''
fn require_positive(signed n) async → signed ⇥ string {
    if n ≺ 1 { throw "positive required" }
    return n
}
main async {
    do {
        let signed first ↢ require_positive(8)
        console.out ⇇ "§"(first)
        let signed next ↢ require_positive(0)
        console.out ⇇ "§"(next)
    }
    catch reason { console.err ⇇ reason }
}
'''), b"8", stderr=b"positive required")

    check(build(root, "async_forward", r"""
fn next_value(signed n) async → signed { return n + 3 }
fn forward(signed n) async → signed { return await next_value(n) }
main async {
    let signed answer ↢ forward(9)
    console.out ⇇ "§\n"(answer)
}
"""), b"12\n")

    check(build(root, "optional_lookup", r"""
fn fallback() → signed {
    console.err ⇇ "missing"
    return 9
}
main {
    let list<signed> values ← [0, 3]
    let signed first ← values.get(0) coalesce fallback()
    let signed last ← values.get(4) coalesce fallback()
    console.out ⇇ "§ § §\n"(first, last, values.slice(0, 1) ⊥ [7])
}
"""), b"0 9 [0]\n", stderr=b"missing")

    check(build(root, "optional_character", r"""
main {
    let string word ← "az"
    let string[1] ∪ none present ← word.get(1)
    let string[1] ∪ none absent ← word.get(3)
    console.out ⇇ "§ § § §\n"(present ≡ null, present ≢ null, absent ≡ null, absent ≢ null)
}
"""), b"false true true false\n")

    check(build(root, "aggregate_display", r"""
main {
    let tuple<i16, u8> pair ← tuple<i16, u8> [19, 2]
    let _ entry ← { title ← "snow", depth ← 2.5, flags ← [true, false] }
    console.out ⇇ "§\n§\n"(pair, entry)
}
"""), b'tuple [19, 2]\n{ title = "snow", depth = 2.5, flags = [true, false] }\n')

    check(build(root, "indexed_pairs", r"""
main {
    let list<signed> left ← [5, 7]
    let list<signed> right ← [4, 9]
    for from left with right at [i] let mut a with b {
        a ← a + b
        console.out ⇇ "§=§ "(i, a)
    }
    console.out ⇇ "§\n"(left)
}
"""), b"0=9 1=16 [5, 7]\n")

    check(build(root, "windows", r'''
main {
    let string text ← "aø🌿yz"
    let signed stride ← 2
    let list<signed> data ← [8, 6, 4, 2]
    console.out ⇇ "§ § §\n"(text[1 … 4 step stride], text[2 ‥ 3], data[1 ‥ 3])
}
'''), "øy 🌿 [6, 4]\n".encode())

    check(build(root, "bad_window", r'''
main {
    let string text ← "world"
    console.out ⇇ text[4 ‥ 2]
}
'''), b"", status=70, stderr="error: text range 4‥2 outside 0‥5\n".encode())

    check(build(root, "typed_cells", r'''
fn add_once(mut tf32[3] samples) {
    samples ← samples + samples
}
main {
    let list<f32> raw ← [3.0, 0.5, -2.0]
    mut tf32[3] samples ← raw ↦ tensor<f32, [3]>
    add_once(mut samples)
    for from samples let item { console.out ⇇ "§ "(item) }
    mut ti32[2, 2] counts ← ti32[2, 2] {}
    counts[[1, 0]] ← 16777217
    console.out ⇇ "§\n"(counts[[1, 0]])
}
'''), b"6.0 1.0 -4.0 16777217\n")

    check(build(root, "byte_windows", r"""
main {
    let list<b8> sample ← [0, 11, 255]
    console.out ⇇ "§ §\n"(sample.slice(1, 3) ⊥ [7], sample.slice(2, 1) ⊥ [7])
}
"""), b"[0x0b, 0xff] [0x07]\n")

    check(build(root, "decimal_text", r"""
fn decode(string raw) → i64 {
    do { return raw ↦ i64 }
    catch reason { console.err ⇇ "§\n"(reason) return 0 }
}
main {
    for from ["+009", "-9223372036854775808", "9223372036854775808", "1_0", " 2"] let raw {
        console.out ⇇ "§\n"(decode(raw))
    }
}
"""), b"9\n-9223372036854775808\n0\n0\n0\n",
          stderr=b"[ERR017] text to integer conversion out of range\n" +
                 b"[ERR016] text to integer conversion failed\n" * 2)

    check(build(root, "invalid_decimal", r"""
main {
    let string raw ← "-"
    let i64 result ↤ raw
    console.out ⇇ "§\n"(result)
}
"""), b"", stderr=b"error[ERR016]: text to integer conversion failed\n", status=65)

    check(build(root, "text_index", r'''
main {
    let string word ← "naïve"
    let signed index ← -1
    console.out ⇇ "§\n"(word[index])
}
'''), b"", stderr=b"error: expected non-negative integer index\n", status=70)

    check(build(root, "matrix", r'''
main {
    mut tf32[1, 2] row ← tf32[1, 2] {}
    mut tf32[2, 1] column ← tf32[2, 1] {}
    row[[0, 0]] ← 2.0
    row[[0, 1]] ← 3.5
    column[[0, 0]] ← 4.0
    column[[1, 0]] ← 2.0
    let tf32[1, 1] answer ← row ⋅ column
    console.out ⇇ "§\n"(answer[[0, 0]])
}
'''), b"15.0\n")

    check(build(root, "nested", r'''
union Shade {
    Tint { signed level },
    Clear
}
class Sample {
    let Shade paint
    let f32 factor
}
main {
    let Shade tone ← variant Tint { level = 5 } ∷ Shade
    let Shade blank ← variant Clear ∷ Shade
    let list<Shade> shades ← [tone, blank]
    let Sample sample ← Sample { paint = tone, factor = 0.1 }
    let list<f32> narrow ← [0.1, -0.1, 1.0]
    let list<f64> wide ← [0.1, 100000000000000000000.0]
    console.out ⇇ "§\n"(narrow)
    console.out ⇇ "§\n"(wide)
    console.out ⇇ "§\n"(shades)
    console.out ⇇ "§\n"(sample)
}
'''), (
        b"[0.1, -0.1, 1.0]\n"
        b"[0.1, 100000000000000000000.0]\n"
        b"[Shade.Tint { level = 5 }, Shade.Clear]\n"
        b"Sample { paint = Shade.Tint { level = 5 }, factor = 0.1 }\n"
    ))

    typed_cli = build(root, "typed_cli", r'''
@ cli { name = "typed" }
@ option { binding = data, long = "data", type = list<b8> }
@ operand { binding = count, type = signed }
@ operand { binding = payload, type = list<b8> }
main args args {
    console.out ⇇ "§ § §"(args.count, args.data.length(), args.payload.length())
}
''')
    check(typed_cli, b"-42 3 2", "--data", "abc", "-42", "xy")

    cli = build(root, "commands", r'''
@ command { name = "show" }
@ alias "s"
@ operand { type = string, binding = text, description = "Input" }
fn show() args args → void {
    if args.loud { console.out ⇇ "!" }
    console.out ⇇ args.text
}
@ cli { name = "demo" }
@ version "2.1"
@ option { binding = loud, short = "l", long = "loud", type = bool, description = "Add prefix", global = true }
main args args {}
''')
    check(cli, b"!hello", "-l", "s", "hello")
    check(cli, b"!hello", "show", "--loud", "hello")
    check(cli, b"-l", "show", "--", "-l")
    check(cli, b"2.1\n", "--version")
    check(cli, b"", "show", stderr=b"error: missing operand 'text'\nUsage: demo show [OPTIONS] <text>\n", status=2)
    check(cli, b"", "--bad", stderr=b"error: unknown option '--bad'\nUsage: demo [OPTIONS] <COMMAND>\n", status=2)
    print("Collection, generic, union, capture, recovery, decimal, tensor and CLI probes passed")
