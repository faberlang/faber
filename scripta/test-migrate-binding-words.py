#!/usr/bin/env python3
"""Fixture tests for scripta/migrate-binding-words."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "migrate-binding-words"


def run(*args: str, root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), "--root", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
    )


_scratch: list[tempfile.TemporaryDirectory[str]] = []


def scratch_tree() -> Path:
    directory = tempfile.TemporaryDirectory(prefix="migtest-")
    _scratch.append(directory)
    return Path(directory.name)


def make_tree() -> Path:
    root = scratch_tree()
    (root / "pkg").mkdir()
    (root / "pkg" / "a.fab").write_text(
        '+++\nlocale = "la"\n+++\n\n'
        "functio f(Nodus caput) → numerus {\n"
        "    fixum numerus limen = 10\n"
        "    fixum numerus x ← 3\n"
        "    fixum magnitudo L ← 2\n"
        "    in numerus z ← 0\n"
        "    redde x\n"
        "}\n\n"
        "functio g(in lista<u8> output, numerus n) → vacuum {\n"
        "    output.push(n)\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "pkg" / "b.fab").write_text(
        "class Cell { mut int value }\n"
        "fn h(var Cell c) → int {\n"
        "    const Cell cur ← c\n"
        "    const size N ← 2\n"
        "    const [a, b] ← [1, 2]\n"
        "    for from xs const x {\n"
        "    }\n"
        "    for range 0‥3 const i, j {\n"
        "    }\n"
        "    discerne s {\n"
        "        case Circle const r and Square const s {\n"
        "        }\n"
        "    }\n"
        "    from p const x, y\n"
        "    sit lista<int> ys ← sort via asc from xs const e { return e }\n"
        "    sit int total ← reduce via sum from t at [i] const s { return s }\n"
        "    return cur.value\n"
        "}\n"
        'import from "norma:order" const Orderable\n'
        "const int LIMIT = 4\n"
        "main { print h(Cell { value = 1 }) }\n",
        encoding="utf-8",
    )
    # Genus member words: at member level of a genus body, a read-only
    # `const T x` without `=` becomes `let`, and `static T X = e` becomes the
    # constant `const T X = e` (a `const` member WITH `=` is that constant
    # already); method-body constants, strings, comments and discretio variant
    # fields keep their spelling.
    (root / "pkg" / "fields.fab").write_text(
        "class P {\n"
        "    # a comment with a brace {\n"
        "    const int x\n"
        "    @ privata\n"
        "    const string name = \"a{b\"\n"
        "    mut int y\n"
        "    static int Z = 3\n"
        "    fn m() → int {\n"
        "        const int K = 4\n"
        "        return K\n"
        "    }\n"
        "}\n"
        "const int TOP = 1\n",
        encoding="utf-8",
    )
    (root / "pkg" / "fields_la.fab").write_text(
        '+++\nlocale = "la"\n+++\n\n'
        "genus P {\n    fixum numerus x\n    varia numerus y\n    generis numerus Z = 3\n}\n"
        "fixum numerus TOP = 1\n",
        encoding="utf-8",
    )
    # A reject exemplar keeps its retired declaration spellings but its
    # binders migrate.
    (root / "pkg" / "reject.fab").write_text(
        '+++\nkind = "reject"\nlocale = "en"\n+++\n\n'
        "main {\n    const int x ← 5\n    for from xs const x {\n    }\n    print x\n}\n",
        encoding="utf-8",
    )
    # The exemplar that teaches the retired static member keeps it.
    (root / "pkg" / "static-reject.fab").write_text(
        '+++\nkind = "reject"\nlocale = "en"\ndiagnostic = "PARSE010:static_member_retired"\n+++\n\n'
        "class P {\n    static int Z = 3\n}\n",
        encoding="utf-8",
    )
    # The exemplar that teaches the retired binder keeps it.
    (root / "pkg" / "binder-reject.fab").write_text(
        '+++\nkind = "reject"\nlocale = "en"\ndiagnostic = "PARSE010:binder_fixum_retired"\n+++\n\n'
        "main {\n    for from xs const x {\n    }\n}\n",
        encoding="utf-8",
    )
    (root / "t.rs").write_text(
        "/// Facts, in program order, keep the English word `in`.\n"
        "pub(in crate::expr) fn keep() {}\n"
        "fn embed() {\n"
        '    check("var int x ← 3\\nfixum numerus y ← 4");\n'
        '    check("itera ex xs fixum x { nota x }");\n'
        '    check("genus P {\\n    fixum numerus x\\n    varia numerus y\\n    generis numerus Z = 3\\n    fixum numerus K = 4\\n}\\nfixum numerus T = 1\\n");\n'
        '    emit("for (const [k, v] of entries) { export const {x} = 1; }");\n'
        "}\n",
        encoding="utf-8",
    )
    (root / "doc.md").write_text(
        "Prose with var and const stays.\n\n"
        "```fab\nfn f() {\n    var int x ← 1\n    const int y ← 2\n}\n```\n\n"
        "```rust\nlet mut r = 3;\n```\n",
        encoding="utf-8",
    )
    return root


def test_fab_rewrite_and_idempotence() -> None:
    root = make_tree()
    result = run("--mode", "fab", root=root)
    assert result.returncode == 0, result.stdout + result.stderr
    la = (root / "pkg" / "a.fab").read_text("utf-8")
    assert "fixum numerus x ← 3" not in la
    assert "sit numerus x ← 3" in la
    assert "sit magnitudo L ← 2" in la
    # compile-time const with `=` keeps its spelling
    assert "fixum numerus limen = 10" in la
    # la local `varia` sites need no rewrite; the old param word does
    assert "varia lista<u8> output" in la
    en = (root / "pkg" / "b.fab").read_text("utf-8")
    assert "let Cell cur ← c" in en
    assert "mut Cell c" not in en  # `var` was never a parameter word
    # initialized run-time sizes migrate to the write-once witness word
    assert "let size N ← 2" in en
    assert "const size N ← 2" not in en
    # binder positions (destructuring head, iteration, match arm, sort and
    # reduce bodies, extraction) take the let word
    assert "let [a, b] ← [1, 2]" in en
    assert "for from xs let x {" in en
    assert "for range 0‥3 let i, j {" in en
    assert "case Circle let r and Square let s {" in en
    assert "from p let x, y" in en
    assert "sort via asc from xs let e { return e }" in en
    assert "reduce via sum from t at [i] let s { return s }" in en
    # a selective import and a compile-time const keep `const`
    assert 'import from "norma:order" const Orderable' in en
    assert "const int LIMIT = 4" in en
    # the reject exemplar keeps the retired spelling
    reject = (root / "pkg" / "reject.fab").read_text("utf-8")
    assert "const int x ← 5" in reject
    assert "for from xs let x {" in reject
    kept = (root / "pkg" / "binder-reject.fab").read_text("utf-8")
    assert "for from xs const x {" in kept
    # field modifiers
    fields = (root / "pkg" / "fields.fab").read_text("utf-8")
    assert "    let int x\n" in fields
    assert '    const string name = "a{b"\n' in fields  # a constant, not a field
    assert "    const int Z = 3\n" in fields  # static becomes the constant
    assert "static" not in fields
    assert "    mut int y\n" in fields
    assert "        const int K = 4\n" in fields  # compile-time constant in a method
    assert "const int TOP = 1\n" in fields
    fields_la = (root / "pkg" / "fields_la.fab").read_text("utf-8")
    assert "    sit numerus x\n" in fields_la
    assert "    fixum numerus Z = 3\n" in fields_la
    kept_static = (root / "pkg" / "static-reject.fab").read_text("utf-8")
    assert "    static int Z = 3\n" in kept_static
    assert "fixum numerus TOP = 1\n" in fields_la
    # re-run: nothing left
    again = run("--mode", "fab", "--check", root=root)
    assert again.returncode == 0, again.stdout
    assert "TOTAL 0 " in again.stdout


def test_rust_rewrite_leaves_prose_and_visibility_alone() -> None:
    root = make_tree()
    result = run("--mode", "rust", root=root)
    assert result.returncode == 0, result.stdout + result.stderr
    text = (root / "t.rs").read_text("utf-8")
    assert '"mut int x ← 3' in text
    assert '\\nsit numerus y ← 4"' in text
    # a Latin iteration binder migrates; other languages' `const` stays
    assert '"itera ex xs sit x { nota x }"' in text
    # a field modifier migrates; the module constant after the genus does not
    assert (
        "genus P {\\n    sit numerus x\\n    varia numerus y\\n    fixum numerus Z = 3\\n    fixum numerus K = 4\\n}\\nfixum numerus T = 1"
        in text
    )
    assert "for (const [k, v] of entries) { export const {x} = 1; }" in text
    # English prose `in` in doc comments stays
    assert "in program order" in text
    # Rust visibility `pub(in crate::…)` stays
    assert "pub(in crate::expr)" in text
    assert run("--mode", "rust", "--check", root=root).returncode == 0


def test_markdown_fences_only() -> None:
    root = make_tree()
    result = run("--mode", "md", root=root)
    assert result.returncode == 0, result.stdout + result.stderr
    text = (root / "doc.md").read_text("utf-8")
    assert "mut int x ← 1" in text
    assert "let int y ← 2" in text
    assert "Prose with var and const stays." in text
    assert "let mut r = 3;" in text
    assert run("--mode", "md", "--check", root=root).returncode == 0


def test_check_reports_leftovers_with_nonzero_exit() -> None:
    root = make_tree()
    result = run("--check", root=root)
    assert result.returncode == 1
    assert "TOTAL " in result.stdout
    assert "TOTAL 0 " not in result.stdout.splitlines()[-1]
    # --check wrote nothing
    assert "const Cell cur ← c" in (root / "pkg" / "b.fab").read_text("utf-8")


def test_compound_declared_types_rewrite() -> None:
    root = scratch_tree()
    (root / "c.fab").write_text(
        "main {\n"
        "    const list<int> xs ← [1]\n"
        "    const string ∪ none s ← none\n"
        "    const tensor<f32, [2, 2]> m ← z\n"
        '    const "quoted" q ← 1\n'
        "}\n",
        encoding="utf-8",
    )
    assert run(root=root).returncode == 0
    text = (root / "c.fab").read_text("utf-8")
    assert "let list<int> xs ← [1]" in text
    assert "let string ∪ none s ← none" in text
    assert "let tensor<f32, [2, 2]> m ← z" in text
    assert 'const "quoted" q ← 1' in text


def test_rust_parameter_named_like_the_extraction_head_is_left_alone() -> None:
    root = scratch_tree()
    (root / "r.rs").write_text(
        "pub fn f(\n    from: *const u8,\n    to: *const u8,\n) {}\n",
        encoding="utf-8",
    )
    assert run("--mode", "rust", root=root).returncode == 0
    assert "from: *const u8," in (root / "r.rs").read_text("utf-8")


def test_retired_mutable_field_word_rewrites_in_genus_bodies() -> None:
    root = scratch_tree()
    (root / "f.fab").write_text(
        "class P {\n    var int n\n    const int m = 1\n    fn f() → int {\n"
        "        var int z ← 1\n        return z\n    }\n}\n",
        encoding="utf-8",
    )
    assert run(root=root).returncode == 0
    text = (root / "f.fab").read_text("utf-8")
    assert "    mut int n\n" in text
    assert "    const int m = 1\n" in text  # type-level constant, never a field
    assert "        mut int z ← 1" in text
    assert run("--check", root=root).returncode == 0


def fresh(files: dict[str, str]) -> Path:
    root = scratch_tree()
    for name, body in files.items():
        (root / name).write_text(body, encoding="utf-8")
    return root


def test_locale_detected_without_frontmatter_or_manifest() -> None:
    root = fresh(
        {
            "la.fab": "functio f(numerus n) → numerus {\n    fixum numerus x ← n\n    redde x\n}\n",
            "en.fab": "fn f(int n) → int {\n    const int x ← n\n    return x\n}\n",
            "plain.fab": "main {\n    const int x ← 1\n}\n",
        }
    )
    assert run(root=root).returncode == 0
    assert "sit numerus x ← n" in (root / "la.fab").read_text("utf-8")
    assert "let int x ← n" in (root / "en.fab").read_text("utf-8")
    assert "let int x ← 1" in (root / "plain.fab").read_text("utf-8")


def test_deferred_declarations_rewrite() -> None:
    root = fresh(
        {
            "d.fab": (
                "fn f() → int {\n    const int pending\n    var string label  \n"
                "    let size N\n    const A, B\n    pending ← 1\n    return pending\n}\n"
                "const int TOP = 1\n"
            ),
            "d_la.fab": (
                '+++\nlocale = "la"\n+++\n\nfunctio f() → numerus {\n'
                "    fixum numerus pending\n    varia numerus y\n    pending ← 1\n    redde pending\n}\n"
            ),
        }
    )
    assert run(root=root).returncode == 0
    en = (root / "d.fab").read_text("utf-8")
    assert "    let int pending\n" in en
    assert "    mut string label  \n" in en
    assert "    let size N\n" in en  # size declarations use the write-once word
    assert "    const A, B\n" in en  # not a declaration
    assert "const int TOP = 1\n" in en
    la = (root / "d_la.fab").read_text("utf-8")
    assert "    sit numerus pending\n" in la
    assert "    varia numerus y\n" in la
    assert run("--check", root=root).returncode == 0


def test_in_call_site_marker_rewrites() -> None:
    root = fresh(
        {
            "m_la.fab": (
                '+++\nlocale = "la"\n+++\n\nfunctio g(in lista<u8> o, numerus n) → vacuum { }\n'
                "main {\n    g(in n)\n    g(in n, in m)\n    h(x, in ñ)\n"
                '    nota "salve, in mundo"\n}\n'
            ),
            "m_en.fab": "main {\n    g(in n)\n    g(mut m)\n}\n",
        }
    )
    assert run(root=root).returncode == 0
    la = (root / "m_la.fab").read_text("utf-8")
    assert "g(varia lista<u8> o, numerus n)" in la
    assert "    g(varia n)\n" in la
    assert "    g(varia n, varia m)\n" in la
    assert "h(x, varia ñ)" in la  # a non-ASCII argument name
    assert 'nota "salve, in mundo"' in la  # a string literal is prose
    en = (root / "m_en.fab").read_text("utf-8")
    assert "    g(mut n)\n" in en
    assert "    g(mut m)\n" in en


def test_english_in_inside_la_comments_stays() -> None:
    root = fresh(
        {
            "c.fab": (
                '+++\nlocale = "la"\n+++\n\n'
                "# Facts (in n items), listed (in order) and, (in a pinch), kept.\n"
                "functio f(in numerus n) → numerus {\n    redde n\n}\n"
            )
        }
    )
    assert run(root=root).returncode == 0
    text = (root / "c.fab").read_text("utf-8")
    assert "# Facts (in n items), listed (in order) and, (in a pinch), kept." in text
    assert "functio f(varia numerus n)" in text
    # comment mode does not touch the English asides either
    assert run("--comments", root=root).returncode == 0
    assert "(in n items)" in (root / "c.fab").read_text("utf-8")


def test_alignment_padding_survives() -> None:
    root = fresh(
        {
            "a.fab": (
                "main {\n"
                "    const int    alpha   ← 1\n"
                "    const string b       ← \"x\"\n"
                "    var   int    c       ← 2\n"
                "    const _ d ← 3\n"
                "}\n"
            )
        }
    )
    assert run(root=root).returncode == 0
    text = (root / "a.fab").read_text("utf-8")
    assert "    let int    alpha   ← 1\n" in text
    assert '    let string b       ← "x"\n' in text
    assert "    mut   int    c       ← 2\n" in text
    assert "    let _ d ← 3\n" in text


def test_comments_mode_rewrites_code_in_comments_and_frontmatter() -> None:
    root = fresh(
        {
            "k.fab": (
                '+++\nlocale = "en"\nsyntax = "var int x ← 1"\n'
                'summary = "needs a `var` binding"\n+++\n'
                "# A `var` list: `const Cell c ← d`, `for from xs const x { }`.\n"
                "# Grammar: <const|var> binder, ('fixum' | 'varia') ident (in n items)\n"
                "#   fixum numerus count ← 0\n"
                "#   itera ex xs fixum item { }\n"
                "main {\n    mut int z ← 1\n}\n"
            ),
            "keep.fab": (
                '+++\nkind = "reject"\nlocale = "en"\nsyntax = "const int x ← 5"\n+++\n'
                "# `const` states a compile-time fact; `const int x ← 5` is retired.\n"
                "main {\n    const int x ← 5\n}\n"
            ),
        }
    )
    # default mode never touches comment lines
    assert run(root=root).returncode == 0
    assert "# A `var` list:" in (root / "k.fab").read_text("utf-8")
    assert run("--comments", "--check", root=root).returncode == 1
    assert run("--comments", root=root).returncode == 0
    text = (root / "k.fab").read_text("utf-8")
    assert 'syntax = "mut int x ← 1"' in text
    assert 'summary = "needs a `mut` binding"' in text
    assert "# A `mut` list: `let Cell c ← d`, `for from xs let x { }`." in text
    assert "<let|mut> binder, ('sit' | 'varia') ident (in n items)" in text
    assert "#   sit numerus count ← 0\n" in text
    assert "#   itera ex xs sit item { }\n" in text
    keep = (root / "keep.fab").read_text("utf-8")
    assert "`const int x ← 5` is retired" in keep  # a retirement exemplar keeps its words
    assert 'syntax = "const int x ← 5"' in keep
    assert run("--comments", "--check", root=root).returncode == 0


def test_short_form_gets_the_explicit_inference_slot() -> None:
    root = fresh(
        {
            "en.fab": (
                "fn f() → int {\n"
                "    let x ← 5\n"
                "    let   y   ← 6\n"
                "    let z\n"
                "    let _ w ← 7\n"
                "    let int v ← 8\n"
                "    let [a, b] ← [1, 2]\n"
                "    for range 0‥4 let j {\n"
                "        let k ← j\n"
                "    }\n"
                "    from p let q, r\n"
                "    return x\n"
                "}\n"
            ),
            "la.fab": (
                '+++\nlocale = "la"\n+++\n'
                "functio f() → numerus {\n"
                "    sit x ← 5\n"
                "    sit y\n"
                "    sit _ z ← 1\n"
                "    itera ex xs sit i {\n"
                "    }\n"
                "    ex p sit a, b\n"
                "    redde x\n"
                "}\n"
            ),
            "reject.fab": (
                '+++\nkind = "reject"\ndiagnostic = "PARSE010:binding_type_slot_required"\n'
                'locale = "en"\n+++\n'
                "main {\n    let x ← 5\n}\n"
            ),
        }
    )
    assert run(root=root).returncode == 0
    en = (root / "en.fab").read_text("utf-8")
    assert "    let _ x ← 5\n" in en
    assert "    let   _ y   ← 6\n" in en
    assert "    let _ z\n" in en
    assert "    let _ w ← 7\n" in en
    assert "    let int v ← 8\n" in en
    # binders and destructuring heads are not declarations: untouched
    assert "    let [a, b] ← [1, 2]\n" in en
    assert "    for range 0‥4 let j {\n" in en
    assert "        let _ k ← j\n" in en
    assert "    from p let q, r\n" in en
    la = (root / "la.fab").read_text("utf-8")
    assert "    sit _ x ← 5\n" in la
    assert "    sit _ y\n" in la
    assert "    sit _ z ← 1\n" in la
    assert "    itera ex xs sit i {\n" in la
    assert "    ex p sit a, b\n" in la
    # the exemplar that teaches the short form keeps it
    assert "    let x ← 5\n" in (root / "reject.fab").read_text("utf-8")
    again = run("--check", root=root)
    assert again.returncode == 0, again.stdout
    # the old inferred const keeps its slot through the const -> let move
    old = fresh({"o.fab": "main {\n    const _ c ← 1\n    var _ d ← 2\n}\n"})
    assert run(root=old).returncode == 0
    text = (old / "o.fab").read_text("utf-8")
    assert "    let _ c ← 1\n" in text and "    mut _ d ← 2\n" in text


def test_short_form_rewrites_in_rust_markdown_and_comments() -> None:
    root = fresh(
        {
            "t.rs": 'const SRC: &str = "fn f() {\\n    let x ← 1\\n    itera ex xs sit i { }\\n    sit y ← 2\\n}";\n',
            "d.md": "```fab\nfn f() {\n    let x ← 1\n    for range 0‥2 let j { }\n}\n```\n",
            "c.fab": (
                "# Shown: `let x ← e` and `sit n ← 5`, binder `for from xs let x { }`.\n"
                "main {\n    let y ← 1\n}\n"
            ),
        }
    )
    assert run("--mode", "rust", root=root).returncode == 0
    rs = (root / "t.rs").read_text("utf-8")
    assert "let _ x ← 1" in rs and "sit _ y ← 2" in rs and "itera ex xs sit i { }" in rs
    assert run("--mode", "md", root=root).returncode == 0
    md = (root / "d.md").read_text("utf-8")
    assert "    let _ x ← 1\n" in md and "for range 0‥2 let j { }" in md
    assert run("--comments", root=root).returncode == 0
    fab = (root / "c.fab").read_text("utf-8")
    assert "`let _ x ← e` and `sit _ n ← 5`, binder `for from xs let x { }`." in fab
    assert "    let _ y ← 1\n" in fab


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for index, test in enumerate(tests):
        try:
            test()
            print(f"ok  {test.__name__}")
            if index == 0 and os.environ.get("MIGTEST_FORCE_FAILURE"):
                raise RuntimeError("forced failure for cleanup regression test")
        finally:
            while _scratch:
                _scratch.pop().cleanup()
    print(f"{len(tests)} fixture tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
