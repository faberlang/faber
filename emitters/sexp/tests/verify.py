"""Compile fresh inputs, capture package transport, and execute generated Racket."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

PLUGIN = Path(os.environ.get("PLUGIN", Path(__file__).resolve().parents[1] / "target/faber-emit-sexp"))
FABER = os.environ.get("FABER", "faber")


def run(*cmd, data=None, status=0, env=None):
    result = subprocess.run(cmd, text=True, input=data, capture_output=True,
                            timeout=30, env=env)
    assert result.returncode == status, (cmd, result.returncode, result.stderr)
    return result


def execute(code, status, *args):
    assert code.startswith("#lang racket\n")
    program = root / "test.rkt"
    program.write_text(code)
    result = run("racket", program, *args, status=status)
    if status == 2 and args:
        assert result.stderr.startswith("error:"), result
    else:
        assert not result.stderr, result
    return result.stdout


def refuse(doc, issue="sexp_unsupported"):
    result = run(PLUGIN, "emit", data=doc, status=2)
    assert not result.stdout and json.loads(result.stderr)["issue"] == issue, result


def capture(name, source, sibling=None, build=False):
    package = root / name
    src = package / "src"
    src.mkdir(parents=True)
    (package / "faber.toml").write_text(
        '[package]\nname = "sample"\n[paths]\nsource = "src"\nentry = "main.fab"\n')
    (src / "main.fab").write_text(source)
    if sibling:
        (src / "util.fab").write_text(sibling)
    directory = root / (name + "-bundle")
    action = ["build", "--out-dir", root] if build else ["emit", "--package"]
    dispatched = run(FABER, *action, "--target", "rktprobe", package,
        env=dict(env, CAPTURE=str(directory)))
    code = run(PLUGIN, "emit", directory).stdout
    if build:
        artifact = root / (name + ".rkt")
        assert artifact.read_text() == code
    else:
        assert dispatched.stdout == code
    entry = (directory / "module-0.fab").read_text()
    if sibling is None and not json.loads((directory / "package.json").read_text())["mir_providers"]:
        assert run(PLUGIN, "emit", data=entry).stdout == code
        assert run(PLUGIN, "build", directory).stdout == code
    return code, entry


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    caps = json.loads(run(PLUGIN, "capabilities").stdout)
    assert caps["target"] == "sexp" and caps["output_extension"] == "rkt"
    assert caps["supports_build"] and caps["supports_package"]
    assert caps["schema_versions"] == {"hir": 169, "mir": 4}
    # A separate probe name keeps the test independent of target registration.
    # Older compilers can provide schema 4 only through a package.
    hir = run(FABER, "emit", "--target", "hir", "-", data="main {}\n").stdout
    version = int(re.search(r"\(header (\d+)", hir)[1])
    assert version == caps["schema_versions"]["hir"], version
    caps["target"] = "rktprobe"
    probe = root / "faber-emit-rktprobe"
    probe.write_text("""#!/bin/sh
set -eu
if [ "$1" = capabilities ]; then
    echo "$CAPABILITIES"
elif [ "$#" = 2 ]; then
    cp -R "$2" "$CAPTURE"
    exec "$PLUGIN" emit "$2"
else
    exec "$PLUGIN" emit
fi
""")
    probe.chmod(0o755)
    env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
               CAPABILITIES=json.dumps(caps), PLUGIN=str(PLUGIN))
    print(f"Testing HIR {version} and MIR 4")
    cli = '''@ cli { name = "tool" }
@ option { binding = count, short = "c", long = "count", type = int, coalesce = 2 }
main args args exit args.count {}
'''
    code, doc = capture("options", cli, build=True)
    execute(code, 2)
    execute(code, 7, "--count=7")
    execute(code, 9, "-c", "9")
    assert "Usage: tool" in execute(code, 0, "--help")
    for bad in ["--count", "--count=abc", "--unknown", "--count=9223372036854775808"]:
        execute(code, 2, bad)
    mir2 = run(FABER, "emit", "--target", "mir", "-", data="main { assert 1 + 1 ≡ 2 }\n").stdout
    execute(run(PLUGIN, "emit", data=mir2).stdout, 0)
    refuse(mir2.replace("(schema 2)", "(schema 99)"))
    for snippet in [
        "main { let d64 d ← 1.5 }\n",
        "main { let list<signed> xs ← [1, 2] }\n",
        "fn inc(signed n) → signed { return n + 1 }\nmain { assert inc(1) ≡ 2 }\n",
    ]:
        bad_mir2 = run(FABER, "emit", "--target", "mir", "-", data=snippet).stdout
        refuse(bad_mir2)
    refuse(doc.replace("(schema 4)", "(schema 99)"))
    refuse(doc.replace(f"(header {version}", "(header 999"))
    refuse(doc + doc)
    refuse(doc.split("+++ sexp mir")[0])
    refuse(doc.replace("(int +2)", '(expr "x")'), "sexp_cli_operand_default_unsupported")
    refuse(re.sub(r'("count"\s+"count"\s+)int', r'\1bytes', doc),
           "sexp_cli_operand_type_unsupported")

    counter = """class Counter {
    mut int n = 1
    fn set_five() → void {
        self.n ← 5
    }
}
fn change(copy Counter c) → void {
    mut Counter mine ← c
    mine.set_five()
}
fn check() → int {
    mut Counter c ← Counter {}
    change(copy c)
    return c.n
}
@ cli { name = "receiver" }
main args args exit check() {}
"""
    execute(capture("copy", counter)[0], 1)
    mutated, receiver_doc = capture("method", counter.replace("change(copy c)", "c.set_five()"))
    execute(mutated, 5)
    # This negative control proves that parameter mode alone cannot trigger writeback.
    ordinary = re.sub(r"\(method_defs\s+\([0-9 ]+\)\)", "(method_defs ())", receiver_doc)
    assert ordinary != receiver_doc
    execute(run(PLUGIN, "emit", data=ordinary).stdout, 1)
    execute(capture("loop", """fn count(int limit) → int {
    mut int x ← 0
    for ∞ while x ≺ limit {
        x ← x + 1
    }
    return x
}
@ cli { name = "loop" }
main args args exit count(6) {}
""")[0], 6)
    ranges, _ = capture("ranges", r'''import from "norma:console"
main {
    mut int total ← 0
    for range 5 ‥ 0 let i {
        total ← total + i
    }
    for reverse 0 ‥ 5 let i {
        total ← total + i
    }
    console.out ⇇ "§\n"(total)
}
''')
    assert execute(ranges, 0) == "10\n"
    linked, _ = capture("linked", '''import from "./util" util as u
@ cli { name = "linked" }
main args args exit u.twice(21) {}
''', "@ public\nfn twice(int n) → int { return n * 2 }\n")
    execute(linked, 42)
    metadata = root / "linked-bundle/package.json"
    package = json.loads(metadata.read_text())
    edge = next(iter(package["modules"][0]["mir_links"].values()))
    edge["definition"] += 1
    metadata.write_text(json.dumps(package))
    assert not run(PLUGIN, "emit", metadata.parent, status=2).stdout

    cmd, cmd_doc = capture("commands", """@ command { name = "greet" }
@ operand { type = int, binding = n }
fn greet() args args → void {
    let int result ← args.n
}
@ cli { name = "example" }
@ version "1.0"
@ option { binding = verbose, short = "v", long = "verbose", type = bool, global = true }
main args args {}
""")
    execute(cmd, 0, "-v", "greet", "10")
    execute(cmd, 2, "greet")
    execute(cmd, 2, "unknown")
    assert "1.0" in execute(cmd, 0, "--version")
    alias = cmd_doc.replace("(aliases)", '(aliases "hello")')
    execute(run(PLUGIN, "emit", data=alias).stdout, 0, "hello", "4")
    refuse(re.sub(r'(\(path "greet"\)\s+)#nil', r'\1(module-path "foo")', cmd_doc),
           "sexp_cli_mounted_command_unsupported")
    console, _ = capture("output", r'''import from "norma:console"
class Counter {
    mut int n = 1
    fn increment() → void {
        self.n ← self.n + 1
    }
}
fn private_change(copy Counter c) → void {
    c.n ← 9
    console.out ⇇ "§\n"(c.n)
}
main {
    mut Counter c ← Counter {}
    console.out ⇇ "§\n"(c.n)
    private_change(copy c)
    c.increment()
    console.out ⇇ "§1 -> §0\n"(10, 12)
    console.out ⇇ "n = §\n"(c.n)
}
''')
    assert execute(console, 0) == "1\n9\n12 -> 10\nn = 2\n"
    console_cli, _ = capture("consolecli", r'''import from "norma:console"
@ cli { name = "tool" }
@ option { binding = count, long = "count", type = int, coalesce = 2 }
main args args {
    console.out ⇇ "§\n"(args.count)
}
''')
    assert execute(console_cli, 0) == "2\n"
    assert execute(console_cli, 0, "--count=7") == "7\n"
    projected, _ = capture("projected", r'''import from "norma:console"
class Cell {
    mut int n = 0
    fn increment() → void {
        self.n ← self.n + 1
    }
}
main {
    mut list<Cell> cells ← [Cell {}, Cell {}]
    cells[1].increment()
    console.out ⇇ "§,§\n"(cells[0].n, cells[1].n)
}
''')
    assert execute(projected, 0) == "0,1\n"
    rest, _ = capture("rest", r'''import from "norma:console"
@ cli { name = "items" }
@ operand { type = int, binding = offset }
@ operand { type = string, binding = words, rest = true }
main args args {
    console.out ⇇ "§:§:§\n"(args.offset, args.words.length(), args.words[1])
}
''')
    assert execute(rest, 0, "-7", "one", "two") == "-7:2:two\n"
    mutation, _ = capture("writeback", r'''import from "norma:console"
fn set(mut int n) → void {
    n ← 8
}
fn fail_after_write(mut int n) → void ⇥ string {
    n ← 13
    throw "failure"
}
main {
    mut list<int> values ← [0, 0]
    set(mut values[0])
    do {
        fail_after_write(mut values[1])
    }
    catch reason {
        console.out ⇇ "§ §\n"(reason, values)
    }
}
''')
    assert execute(mutation, 0) == "failure [8, 13]\n"
    numbers, _ = capture("numbers", r'''import from "norma:console"
main {
    let d64 amount ← 12.345
    console.out ⇇ "§\n"(amount ¶ ".3e")
    let trapping<f16> high ← 65504.0
    let trapping<f16> near ← high + 15.0
    console.out ⇇ "§\n"(near ↦ f64)
    let trapping<f16> over ← high + 16.0
    console.out ⇇ "§\n"(over)
}
''')
    program = root / "numbers.rkt"
    program.write_text(numbers)
    trapped = run("racket", program, status=70)
    assert trapped.stdout == "1.234e1\n65504.0\n", trapped
    assert "inf does not fit in `f16` (declaration of `over`)" in trapped.stderr
    signed, _ = capture("signed", r'''import from "norma:console"
main {
    console.out ⇇ "§\n"(-3.5)
}
''')
    assert execute(signed, 0) == "-3.5\n"
    for name, declaration in [("list", "list<int> xs ← [3]"), ("tensor", "ti32[1] xs ← ti32[1] {}")]:
        bad, _ = capture("bounds" + name, f"""fn index() → int {{ return 9 }}
main {{
    mut {declaration}
    xs[index()] ← 4
}}
""")
        program.write_text(bad)
        assert "index out of bounds" in run("racket", program, status=70).stderr
    conversions, _ = capture("conversions", r'''import from "norma:console"
@ json
class Point {
    mut int x
    mut int ∪ none y
}
main {
    let json data ← { "x": 7 }
    let Point p ← data ↦ Point
    console.out ⇇ "§,§\n"(p.x, p.y)
    let d64 amount ← "0.123456785" ↦ d64 ⊥ 9.0
    console.out ⇇ "§\n"(amount)
    let list<value> bad ← ["5"]
    let list<int> nums ← bad ↦ list<int> ⊥ [0]
    console.out ⇇ "§\n"(nums)
}
''')
    assert execute(conversions, 0) == "7,none\n0.12345678\n[0]\n"
    # Differential check against the Faber host engine. The decimal grammar
    # specifies round-to-even division at max(lhs scale, rhs scale).
    division, _ = capture("scales", r'''import from "norma:console"
main {
    let d64 one ← 1.0
    let d64 three ← 3.0
    let d64 stored ← one / three * three
    console.out ⇇ "§\n"(stored)
    console.out ⇇ "§\n"(one / three * three)
    console.out ⇇ "§\n"((one / three) ¶ ".12")
}
''')
    reference = run(FABER, "run", root / "scales").stdout
    assert reference == "0.99999999\n0.99999999\n0.333333330000\n", reference
    assert execute(division, 0) == reference
    numeric, _ = capture("division", r'''import from "norma:console"
main {
    let d64 one ← 1.0
    let d64 three ← 3.0
    console.out ⇇ "§\n"(one / three * three)
    let float bad ← ∞
    let d64 recovered ← bad ↦ d64 ⊥ 9.0
    console.out ⇇ "§\n"(recovered)
    let d64 trapped ← bad ↦ d64
    console.out ⇇ "§\n"(trapped)
}
''')
    program.write_text(numeric)
    result = run("racket", program, status=70)
    # Faber decimal division rounds to the larger operand scale.
    assert result.stdout == "0.99999999\n9\n", result
    assert "inf does not fit in `d64`" in result.stderr
    record, _ = capture("sized", r'''import from "norma:console"
@ json
class Point {
    mut i32 x
    mut d64 amount
    mut f64 ratio
}
main {
    let json data ← { "x": 7, "amount": 2, "ratio": 1.5 }
    let Point p ← data ↦ Point
    console.out ⇇ "§,§,§\n"(p.x, p.amount, p.ratio)
}
''')
    assert execute(record, 0) == "7,2,1.5\n"
    if os.environ.get("TEST_SINGLE_MIR"):
        single = run(FABER, "emit", "--target", "rktprobe", "-", data=cli, env=env)
        execute(single.stdout, 2)
        execute(single.stdout, 7, "--count=7")
        source = root / "single.fab"
        source.write_text(cli)
        run(FABER, "build", "--target", "rktprobe", "--out-dir", root, source, env=env)
        built = (root / "single.rkt").read_text()
        execute(built, 2)
        execute(built, 7, "--count=7")
    print("Racket execution and refusal tests passed")
