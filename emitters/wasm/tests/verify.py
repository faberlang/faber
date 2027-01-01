#!/usr/bin/env python3
"""End-to-end verification suite for faber-emit-wasm and its unified JS host."""

import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
RUNTIME_DIR = WASM_DIR / "runtime"
FIX_DIR = HERE / "fixtures"

FABER = os.environ.get("FABER", "faber")
PLUGIN = os.environ.get(
    "FABER_EMIT_WASM_BIN",
    os.environ.get("WASM_PLUGIN", "faber-emit-wasm"),
)
NODE = os.environ.get("NODE", "node")

# Every Wasm refusal carries exactly one of these categories. An issue code
# ending `_not_yet` is a feature gap (category `not_yet`); every other code is
# a permanent target limit or a malformed/unknown/invalid input (category
# `unsupported`) and must be listed here.
REFUSAL_CATEGORIES = {"not_yet", "unsupported"}
UNSUPPORTED_ISSUES = {
    # Permanent target limits.
    "wasm_unsupported_kernel",
    "wasm_unsupported_range",
    # Handshake: package transport, input read, HIR schema.
    "wasm_package_error",
    "wasm_io_error",
    "wasm_schema_error",
    # Package unit graph.
    "wasm_missing_import",
    "wasm_ambiguous_import",
    "wasm_ambiguous_unit",
    # Malformed or invalid HIR.
    "wasm_missing_module",
    "wasm_malformed_module",
    "wasm_malformed_function",
    "wasm_malformed_for",
    "wasm_malformed_range",
    "wasm_malformed_sink",
    "wasm_invalid_break",
    "wasm_invalid_continue",
    "wasm_invalid_literal",
    # Names the HIR does not resolve.
    "wasm_unknown_local",
    "wasm_unknown_struct",
    "wasm_unknown_field",
    "wasm_unknown_variant",
    "wasm_unknown_path",
    "wasm_unknown_callee",
}


def expected_refusal_category(issue: str) -> str:
    if issue.endswith("_not_yet"):
        return "not_yet"
    assert issue in UNSUPPORTED_ISSUES, (
        f"refusal issue {issue!r} has no category: end it with `_not_yet` for a feature gap "
        f"or add it to UNSUPPORTED_ISSUES in verify.py"
    )
    return "unsupported"


def check_refusal_category(refusal: dict) -> None:
    assert refusal["category"] in REFUSAL_CATEGORIES, refusal
    assert refusal["category"] == expected_refusal_category(refusal["issue"]), refusal


def test_refusal_categories_source():
    """Every refusal site in src/ names a literal issue code that maps to exactly one category."""
    import re

    sources = {p.name: p.read_text(encoding="utf-8") for p in sorted((WASM_DIR / "src").glob("*.fab"))}
    issues: set[str] = set()
    problems: list[str] = []
    call_patterns = [
        (r"\bset_err\(", r'set_err\(\s*"(wasm_[a-z0-9_]+)"'),
        (r"\bset_graph_err\(", r'set_graph_err\(\s*mut \w+,\s*"(wasm_[a-z0-9_]+)"'),
    ]
    for name, text in sources.items():
        for line_no, line in enumerate(text.splitlines(), 1):
            if re.match(r"\s*fn ", line):
                continue
            for call_re, literal_re in call_patterns:
                for _ in re.finditer(call_re, line):
                    m = re.search(literal_re, line)
                    if m is None:
                        problems.append(f"{name}:{line_no}: refusal issue is not a string literal: {line.strip()}")
                    else:
                        issues.add(m.group(1))
            if re.search(r"\bwrite_refusal\(", line):
                m = re.search(r'write_refusal\(\s*"refusal",\s*"([a-z_]+)",\s*"(wasm_[a-z0-9_]+)"', line)
                if m is not None:
                    if m.group(1) != expected_refusal_category(m.group(2)):
                        problems.append(f"{name}:{line_no}: category {m.group(1)!r} for {m.group(2)}")
                    issues.add(m.group(2))
                elif "write_refusal(\"refusal\", cat, em.err_issue," not in line:
                    problems.append(f"{name}:{line_no}: unrecognized write_refusal call: {line.strip()}")

    derive = 'let string cat ← when em.err_issue.ends_with("_not_yet") then "not_yet" else "unsupported"'
    if derive not in sources["main.fab"]:
        problems.append("main.fab: emitter refusal category is no longer derived from the `_not_yet` suffix")
    for issue in sorted(issues):
        if not issue.endswith("_not_yet") and issue not in UNSUPPORTED_ISSUES:
            problems.append(f"{issue}: no category (end it with `_not_yet` or add it to UNSUPPORTED_ISSUES)")
    for issue in sorted(UNSUPPORTED_ISSUES):
        if issue.endswith("_not_yet"):
            problems.append(f"{issue}: UNSUPPORTED_ISSUES entry ends with `_not_yet`")
        if issue not in issues:
            problems.append(f"{issue}: UNSUPPORTED_ISSUES entry has no refusal site in src/")
    assert not problems, "refusal category guard:\n" + "\n".join(problems)
    not_yet = sum(1 for i in issues if i.endswith("_not_yet"))
    print(
        f"[PASS] refusal categories: {len(issues)} issue codes "
        f"({not_yet} not_yet, {len(issues) - not_yet} unsupported)"
    )


def run_node_wasm(host_mjs: pathlib.Path, wasm_path: pathlib.Path) -> str:
    script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_mjs.as_uri())};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const {{ exports }} = instantiateFaber(bytes, {{ onDiagnostic: (l) => lines.push(l) }});
(exports.incipit ?? exports.main)();
process.stdout.write(lines.join("\\n") + (lines.length ? "\\n" : ""));
"""
    r = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if r.returncode != 0:
        raise RuntimeError(f"node failed ({host_mjs.name} on {wasm_path.name}):\n{r.stderr}")
    return r.stdout


def expected_hir_schema() -> int:
    envelope = (WASM_DIR.parent.parent / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


def test_capabilities():
    r = subprocess.run(
        [PLUGIN, "capabilities"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    cap = json.loads(r.stdout)
    assert cap["target"] == "wasm", cap
    assert cap["output_extension"] == "wasm", cap
    assert cap["supports_package"] is True, cap
    assert cap["supports_build"] is True, cap
    assert cap["package_omit_local_providers"] is True, cap
    assert cap["package_compact_hir"] is True, cap
    assert cap["package_module_digests"] is True, cap
    assert cap["input_tiers"] == ["hir"], cap
    assert cap["schema_versions"]["hir"] == expected_hir_schema(), cap
    print("[PASS] capabilities handshake")


def test_fixtures_parity():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for name in [
            "console_sink",
            "arithmetic",
            "arena_noop",
            "floor_div_mod",
            "range_sum",
            "step_and_desc_range",
            "records",
            "strings_and_lists",
            "short_circuit_and_strings",
            "float_lists",
            "float_math",
            "list_text_slice",
            "maps_sets_text",
            "option_format_assert",
            "leftovers_inf_diag",
            "control_for_escapes",
            "lang_coverage",
            "encoding",
            "crypto",
            "ed25519",
            "wide",
            "words",
            "string_parse_float",
            "narrowed_option",
            "mut_ref_collections",
            "list_handle_slice",
            "string_methods_and_iter",
            "wide_when_join",
            "set_methods_and_iter",
            "membership",
            "closures",
            "reject_inf_bigint",
            "reject_inf_arith",
            "inf_and_float_specials",
            "regex_ops",
            "reject_interface",
            "interfaces_and_policies",
            "list_map_float_options",
            "reject_float_option",
            "reject_record_eq",
            "operators_and_scalars",
            "sort_keyed_and_via",
            "loops_and_stmts",
            "higher_order_and_reduce",
            "reject_unsupported_type",
            "json_and_instant",
            "patterns_optchain_assign",
            "tuples_and_extra_types",
            "copy_containers",
            "defaults_spread_copyfrom",
            "unsigned_primitive_wide",
        ]:
            fab = FIX_DIR / f"{name}.fab"
            # 1. Ground-truth stdout from `faber run`
            ref = subprocess.run(
                [FABER, "run", str(fab)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            expected = ref.stdout

            # 2. Emit HIR and compile to .wasm via faber-emit-wasm
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            if em.returncode != 0:
                raise RuntimeError(f"emit failed for {name}: rc={em.returncode}\n{em.stderr.decode()}")

            wasm_bytes = em.stdout
            assert wasm_bytes[:8] == b"\x00asm\x01\x00\x00\x00", f"bad wasm header for {name}"
            wasm_path = tmp_dir / f"{name}.wasm"
            wasm_path.write_bytes(wasm_bytes)

            # 3. Execute live in Node via BOTH host.mjs and browser.mjs
            out_host = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_path)
            out_browser = run_node_wasm(RUNTIME_DIR / "browser.mjs", wasm_path)

            assert out_host == expected, f"{name} host.mjs mismatch:\nGOT:\n{out_host!r}\nEXP:\n{expected!r}"
            assert out_browser == expected, f"{name} browser.mjs mismatch:\nGOT:\n{out_browser!r}\nEXP:\n{expected!r}"
            print(f"[PASS] {name}.fab -> {len(wasm_bytes)}B .wasm (exact parity on host.mjs & browser.mjs)")


def test_refusal():
    for name, expected_issue in [
        # `tensor<f32, [2]>` is now supported, while `array ↤ tensor` conversion-assign
        # remains fail-closed as `wasm_unsupported_conversion_not_yet`.
        ("reject_tensor", "wasm_unsupported_conversion_not_yet"),
    ]:
        fab = FIX_DIR / f"{name}.fab"
        hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
        em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
        assert em.returncode == 2, f"expected exit 2 for {name}, got {em.returncode}"
        refusal = json.loads(em.stderr.decode().strip().splitlines()[-1])
        assert refusal["kind"] == "refusal", refusal
        assert refusal["target"] == "wasm", refusal
        assert refusal["issue"] == expected_issue, refusal
        assert refusal["category"] == "not_yet", refusal
        check_refusal_category(refusal)
        print(
            f"[PASS] {name}.fab refused cleanly "
            f"(exit 2, issue={refusal['issue']}, category={refusal['category']})"
        )

    # Decimal types must be refused explicitly rather than lowered as binary f64 (#579).
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for label, body in [
            ("decimal_bits_32_4", "main {\n    let decimal[32, 4] x ← 1.5\n}\n"),
            ("decimal_bits_64_4", "main {\n    let decimal[64, 4] x ← 1.5\n}\n"),
            ("decimal_bits_field", "class Box {\n    let decimal[32, 4] val\n}\nmain {\n    let signed y ← 0\n}\n"),
        ]:
            fab = tmp_dir / f"reject_{label}.fab"
            fab.write_text(f'+++ toml\nlocale = "en"\n\n+++ faber\n{body}', encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True)
            if hir.returncode != 0:
                raise RuntimeError(f"hir failed for {label}: rc={hir.returncode}\n{hir.stderr.decode()}")
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 2, f"expected exit 2 for {label}, got {em.returncode}"
            refusal = json.loads(em.stderr.decode().strip().splitlines()[-1])
            assert refusal["kind"] == "refusal", (label, refusal)
            assert refusal["target"] == "wasm", (label, refusal)
            assert refusal["issue"] == "wasm_unsupported_type_not_yet", (label, refusal)
            assert refusal["category"] == "not_yet", (label, refusal)
            check_refusal_category(refusal)
            print(
                f"[PASS] {label} refused cleanly "
                f"(exit 2, issue={refusal['issue']}, category={refusal['category']})"
            )


def test_browser_seams_and_fail_closed():
    """GAP-HOST-2: closed seam install, content shapes, missing-provider, faber_external."""
    script = WASM_DIR / "tests" / "seams_host.mjs"
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
    )
    if r.returncode != 0:
        raise RuntimeError(f"seam test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_call_answer_routes():
    """Verify `call 'route'` and `@ answer 'route'` lowering across sync/async hosts."""
    script = WASM_DIR / "tests" / "call_answer_host.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"call/answer test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_session_equality():
    """Verify session isolation and cyclic aggregate equality in the JS host runtime."""
    script = WASM_DIR / "tests" / "session_equality_test.mjs"
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
    )
    if r.returncode != 0:
        raise RuntimeError(f"session/equality test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_console_io():
    """Verify sync norma:console methods, read-all, browser stdin queue, and async refusals (#285)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)

        def compile_src(name: str, src: str) -> tuple[pathlib.Path, pathlib.Path]:
            fab = tmp_dir / f"{name}.fab"
            fab.write_text(src, encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True)
            if hir.returncode != 0:
                raise RuntimeError(f"hir failed for {name}: rc={hir.returncode}\n{hir.stderr.decode()}")
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            if em.returncode != 0:
                raise RuntimeError(f"emit failed for {name}: rc={em.returncode}\n{em.stderr.decode()}")
            wasm = tmp_dir / f"{name}.wasm"
            wasm.write_bytes(em.stdout)
            return fab, wasm

        def run_cli(wasm: pathlib.Path, stdin_text: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                [NODE, str(RUNTIME_DIR / "host.mjs"), str(wasm)],
                input=stdin_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )

        def run_host_on_stdout(wasm: pathlib.Path, stdin_text: str | None = None) -> tuple[str, str]:
            # Pipe stdin through fd 0 (not options.stdin) so withNodeDefaults
            # exercises createNodeConsoleIO with options.onStdout and no onDiagnostic.
            cap_file = tmp_dir / "captured_stdout.txt"
            script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps((RUNTIME_DIR / "host.mjs").as_uri())};
const bytes = fs.readFileSync({json.dumps(str(wasm))});
let out = "";
const {{ exports }} = instantiateFaber(bytes, {{ onStdout: (s) => {{ out += s; }} }});
(exports.incipit ?? exports.main)();
fs.writeFileSync({json.dumps(str(cap_file))}, out, "utf8");
"""
            r = subprocess.run(
                [NODE, "--input-type=module", "-e", script],
                input=stdin_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            return cap_file.read_text(encoding="utf-8"), r.stdout

        def run_browser_stdin(wasm: pathlib.Path, stdin_text: str | None) -> str:
            stdin_opt = "" if stdin_text is None else f", stdin: {json.dumps(stdin_text)}"
            script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps((RUNTIME_DIR / "browser.mjs").as_uri())};
const bytes = fs.readFileSync({json.dumps(str(wasm))});
let out = "";
const {{ exports }} = instantiateFaber(bytes, {{ onStdout: (s) => {{ out += s; }}{stdin_opt} }});
(exports.incipit ?? exports.main)();
process.stdout.write(out);
"""
            r = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
            return r.stdout

        # 1. read_line loop (CRLF, blank line distinct from EOF, unterminated tail)
        echo_fab, echo_wasm = compile_src(
            "echo_lines",
            '+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n\n'
            'main {\n'
            '    mut signed idx ← 0\n'
            '    for ∞ {\n'
            '        let string ∪ none next ← console.read_line()\n'
            '        if next ⊨ none then break\n'
            '        let string line ↤ next\n'
            '        console.write_line("§:[§]"(idx, line))\n'
            '        idx ← idx + 1\n'
            '    }\n'
            '    console.write_line("eof=§"(idx))\n'
            '}\n',
        )
        echo_input = "hello\nworld\r\n\nlast"
        echo_ref = subprocess.run([FABER, "run", str(echo_fab)], input=echo_input, capture_output=True, text=True, encoding="utf-8", check=True).stdout
        echo_host = run_cli(echo_wasm, echo_input).stdout
        echo_browser = run_browser_stdin(echo_wasm, echo_input)
        assert echo_host == echo_ref, f"echo_lines host mismatch:\nGOT:{echo_host!r}\nEXP:{echo_ref!r}"
        assert echo_browser == echo_ref, f"echo_lines browser mismatch:\nGOT:{echo_browser!r}\nEXP:{echo_ref!r}"
        assert run_browser_stdin(echo_wasm, None) == "eof=0\n"

        # 2. read_bytes (0-length, full read, short read, EOF) + write_bytes
        bytes_fab, bytes_wasm = compile_src(
            "bytes_io",
            '+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n\n'
            'main {\n'
            '    let list<b8> empty_b ← []\n'
            '    let list<b8> ∪ none z ← console.read_bytes(0)\n'
            '    let bool z_ok ← ¬(z ⊨ none)\n'
            '    let list<b8> ∪ none c1 ← console.read_bytes(4)\n'
            '    let list<b8> ∪ none c2 ← console.read_bytes(4)\n'
            '    let list<b8> ∪ none c3 ← console.read_bytes(4)\n'
            '    console.write_bytes(c1 coalesce empty_b)\n'
            '    console.write_partial("|")\n'
            '    console.write_bytes(c2 coalesce empty_b)\n'
            '    console.write_line("|z=§|eof=§"(z_ok, c3 ⊨ none))\n'
            '}\n',
        )
        bytes_input = "ABCDEF"
        bytes_ref = subprocess.run([FABER, "run", str(bytes_fab)], input=bytes_input, capture_output=True, text=True, encoding="utf-8", check=True).stdout
        bytes_host = run_cli(bytes_wasm, bytes_input).stdout
        bytes_browser = run_browser_stdin(bytes_wasm, bytes_input)
        assert bytes_host == bytes_ref, f"bytes_io host mismatch:\nGOT:{bytes_host!r}\nEXP:{bytes_ref!r}"
        assert bytes_browser == bytes_ref, f"bytes_io browser mismatch:\nGOT:{bytes_browser!r}\nEXP:{bytes_ref!r}"

        # 2b. host.mjs must honor options.onStdout even without options.onDiagnostic (#579)
        captured_bytes, leaked_bytes = run_host_on_stdout(bytes_wasm, bytes_input)
        assert leaked_bytes == "", f"host.mjs leaked stdout when onStdout was set: {leaked_bytes!r}"
        assert captured_bytes == bytes_ref, f"host.mjs onStdout mismatch:\nGOT:{captured_bytes!r}\nEXP:{bytes_ref!r}"

        # 2c. host.mjs CLI write_partial / write_bytes / write_line ordering (#579)
        order_fab, order_wasm = compile_src(
            "stdout_order",
            '+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n\n'
            'main {\n'
            '    let list<b8> b_tag ← [66, 58]\n'
            '    for exclusive 20 let i {\n'
            '        console.write_partial("P:§|"(i))\n'
            '        console.write_bytes(b_tag)\n'
            '        console.write_line("§"(i))\n'
            '    }\n'
            '}\n',
        )
        order_ref = subprocess.run([FABER, "run", str(order_fab)], capture_output=True, text=True, encoding="utf-8", check=True).stdout
        order_cli = run_cli(order_wasm, "").stdout
        order_cap, order_leaked = run_host_on_stdout(order_wasm)
        assert order_cli == order_ref, f"stdout_order CLI mismatch:\nGOT:{order_cli!r}\nEXP:{order_ref!r}"
        assert order_leaked == "", f"stdout_order leaked stdout when onStdout was set: {order_leaked!r}"
        assert order_cap == order_ref, f"stdout_order onStdout mismatch:\nGOT:{order_cap!r}\nEXP:{order_ref!r}"

        # 3. write_partial without trailing newline + console.err ⇇ goes to stderr
        partial_fab, partial_wasm = compile_src(
            "partial_io",
            '+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n\n'
            'main {\n'
            '    console.write_partial("alpha")\n'
            '    console.write_partial("-")\n'
            '    console.write_partial("beta")\n'
            '    console.err ⇇ "warn-msg\\n"\n'
            '}\n',
        )
        partial_ref = subprocess.run([FABER, "run", str(partial_fab)], capture_output=True, text=True, encoding="utf-8", check=True).stdout
        partial_cli = run_cli(partial_wasm, "")
        assert partial_cli.stdout == partial_ref == "alpha-beta", f"partial_io mismatch:\nGOT:{partial_cli.stdout!r}\nEXP:{partial_ref!r}"
        assert partial_cli.stderr == "warn-msg\n", f"console.err stderr mismatch: {partial_cli.stderr!r}"
        assert run_browser_stdin(partial_wasm, "") == "alpha-beta"
        partial_cap, partial_leaked = run_host_on_stdout(partial_wasm)
        assert partial_leaked == "", f"partial_io leaked stdout when onStdout was set: {partial_leaked!r}"
        assert partial_cap == "alpha-beta", f"partial_io onStdout mismatch: {partial_cap!r}"

        # 4. TTY predicates + tty_size + tty_raw + tty_key
        tty_fab, tty_wasm = compile_src(
            "tty_io",
            '+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n\n'
            'main {\n'
            '    let bool a ← console.stdin_is_tty()\n'
            '    let bool b ← console.stdout_is_tty()\n'
            '    let bool c ← console.stderr_is_tty()\n'
            '    let list<signed> sz ← console.tty_size()\n'
            '    console.tty_raw(false)\n'
            '    let string ∪ none k ← console.tty_key()\n'
            '    console.write_line("§:§:§:§:§:§"(a, b, c, sz[0], sz[1], k ⊨ none))\n'
            '}\n',
        )
        tty_ref = subprocess.run([FABER, "run", str(tty_fab)], input="", capture_output=True, text=True, encoding="utf-8", check=True).stdout
        tty_host = run_cli(tty_wasm, "").stdout
        tty_browser = run_browser_stdin(tty_wasm, "")
        assert tty_host == tty_ref, f"tty_io host mismatch:\nGOT:{tty_host!r}\nEXP:{tty_ref!r}"
        assert tty_browser == tty_ref, f"tty_io browser mismatch:\nGOT:{tty_browser!r}\nEXP:{tty_ref!r}"

        # 5. read (read-all expression)
        rall_fab, rall_wasm = compile_src(
            "read_all_io",
            '+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n\n'
            'main {\n'
            '    let string ∪ none x ← read\n'
            '    console.write_line("[§]:§"(x coalesce "<EMPTY>", x ⊨ none))\n'
            '}\n',
        )
        for sample in ["", "one\ntwo\n"]:
            rall_ref = subprocess.run([FABER, "run", str(rall_fab)], input=sample, capture_output=True, text=True, encoding="utf-8", check=True).stdout
            assert run_cli(rall_wasm, sample).stdout == rall_ref
            assert run_browser_stdin(rall_wasm, sample) == rall_ref

        # 6. Async console variants remain refused as wasm_unsupported_async_not_yet
        for main_kw, mcall in [
            ("main", "console.read_line_async()"),
            ("main", "console.read_bytes_async(4)"),
            ("main", 'console.write_line_async("x")'),
            ("main", 'console.write_partial_async("x")'),
            ("main async", "let list<b8> empty_b ← []\n    await console.write_bytes_async(empty_b)"),
            ("main", 'console.warn_line_async("x")'),
            ("main", 'console.debug_line_async("x")'),
        ]:
            fab = tmp_dir / "async_reject.fab"
            fab.write_text(
                f'+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\n\n{main_kw} {{\n    {mcall}\n}}\n',
                encoding="utf-8",
            )
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True)
            if hir.returncode != 0:
                raise RuntimeError(f"hir failed for {mcall}: rc={hir.returncode}\n{hir.stderr.decode()}")
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 2, f"expected exit 2 for {mcall}, got {em.returncode}"
            refusal = json.loads(em.stderr.decode().strip().splitlines()[-1])
            assert refusal["issue"] == "wasm_unsupported_async_not_yet", (mcall, refusal)
            assert refusal["category"] == "not_yet", (mcall, refusal)
            check_refusal_category(refusal)

        print("[PASS] console I/O: read_line, read_bytes, write_bytes, write_partial, console.err, TTY, read-all, browser stdin, async refusals")


def test_pair_elision():
    """Verify #244 fail-closed immutable integer pair eligibility analysis."""
    script = WASM_DIR / "tests" / "pair_elision_test.py"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"pair elision test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_pair_elision_runtime():
    """Verify #245 runtime execution of elided pairs (0 struct/field imports, order, fallible, negatives, host boundary)."""
    script = WASM_DIR / "tests" / "pair_elision_runtime_host.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"pair elision runtime test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_host_counters():
    """Verify host-import counters, static call-site scan, session isolation, and callbacks (#242)."""
    script = WASM_DIR / "tests" / "host_counters_host.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"host counters test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_display_tokens():
    """Verify display token setup elimination across locales, sessions, and mixed packages (#243)."""
    script = WASM_DIR / "tests" / "display_tokens_host.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"display tokens test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_arena_memory():
    """Verify Wasm `arena` memory reclamation and return/error promotion."""
    script = WASM_DIR / "tests" / "arena_memory_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"arena memory test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_memory_probe_smoke():
    """Smoke-test the 1,024-element list memory probe with deterministic (non-GC) checks (#242)."""
    script = WASM_DIR / "tests" / "memory_probe.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script), "--batches", "2", "--list-len", "1024"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"memory probe smoke test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_checked_i64_arith():
    """Verify overflow-checked pure-Wasm i64 add/sub narrowing (#260)."""
    script = WASM_DIR / "tests" / "checked_i64_arith_host.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"checked i64 arith test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def run_node_linked_wasm(host_mjs: pathlib.Path, wasm_path: pathlib.Path, answer_arg: str | None = None) -> dict:
    ans_line = (
        f"const ans = inst.answer('ui:double', {json.dumps(answer_arg)});"
        if answer_arg is not None
        else "const ans = null;"
    )
    init_line = "const exportedInit = typeof inst.exports.init === 'function' ? String(inst.exports.init()) : null;"
    script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_mjs.as_uri())};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const called = [];
const inst = instantiateFaber(bytes, {{
  onDiagnostic: (l) => lines.push(l),
  routes: {{
    "runtime:dom_set_text": (opener) => {{
      called.push(opener);
      return "ok";
    }},
  }},
}});
(inst.exports.incipit ?? inst.exports.main)();
{ans_line}
{init_line}
console.log(JSON.stringify({{ lines, called, ans, exportedInit }}));
"""
    r = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if r.returncode != 0:
        raise RuntimeError(f"node linked wasm failed ({host_mjs.name}):\n{r.stderr}\n{r.stdout}")
    return json.loads(r.stdout)


def test_package_and_library_linking():
    """Verify multi-module package transport (package.json) and pure-Faber library linking."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)

        # 1. Pure-Faber external library `mylib:dom` (with unused enum/async to verify demand-driven linking)
        lib_dir = root / "libhome" / "mylib"
        (lib_dir / "src").mkdir(parents=True)
        (lib_dir / "faber.toml").write_text(
            '[package]\nname = "mylib"\nversion = "0.1.0"\n\n'
            '[library]\nprovider = "mylib"\n\n'
            '[paths]\nsource = "src"\n\n'
            '[build]\nkind = "lib"\ntargets = ["clif"]\n',
            encoding="utf-8",
        )
        (lib_dir / "src" / "dom.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            "@ public\nconst signed VERSION = 2\n\n"
            "@ public\nenum UnusedMode {\n    Fast,\n    Slow\n}\n\n"
            "@ public\nunion Status {\n    Idle,\n    Ready { signed code string label }\n}\n\n"
            "@ public\nfn make_ready(signed code, string label) → Status {\n    return variant Ready { code ← code, label ← label }\n}\n\n"
            "@ public\nclass NodeRef {\n    let string id\n    mut string text\n}\n\n"
            'fn format_pair(string id, string text) → string {\n    return "§=§"(id, text)\n}\n\n'
            "@ public\nfn make_ref(string id, string text) → NodeRef {\n    return NodeRef { id ← id, text ← text }\n}\n\n"
            "@ public\nfn describe(NodeRef r) → string {\n    return format_pair(r.id, r.text)\n}\n\n"
            "@ public\nfn set_text(string id, string text) → void {\n"
            "    let string ? ← call 'runtime:dom_set_text' ([id, text]) ↦ string\n}\n\n"
            "@ public\nfn unused_async() async → signed {\n    return 99\n}\n",
            encoding="utf-8",
        )

        # 2. Multi-file consumer package importing sibling modules + external library
        app = root / "app"
        (app / "src").mkdir(parents=True)
        (app / "faber.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            '[routes]\nui = "@demo/ui"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n',
            encoding="utf-8",
        )
        (app / "src" / "shared.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            "@ public\nconst signed BASE = 10\n\n"
            "@ public\nclass Box {\n    mut signed val\n}\n\n"
            "@ public\nfn wrap(signed x) → Box {\n    return Box { val ← x + BASE }\n}\n",
            encoding="utf-8",
        )
        (app / "src" / "helper.fab").write_text(
            '+++ toml\nlocale = "en"\n\n[routes]\nui = "@demo/ui"\n\n+++ faber\n'
            'import from "./shared"\n'
            'import from "mylib:dom"\n\n'
            "@ public\nconst signed FACTOR = 3\n\n"
            "@ public\nclass Pair {\n    mut signed a\n    let signed b\n}\n\n"
            "@ public\nfn init() → signed {\n    return FACTOR * shared.BASE\n}\n\n"
            "@ public\nfn make_pair(signed x) → Pair {\n"
            "    let shared.Box bx ← shared.wrap(x)\n"
            "    return Pair { a ← bx.val * FACTOR, b ← dom.VERSION }\n}\n\n"
            "@ public\nfn make_greeting(string name) → dom.NodeRef {\n"
            '    return dom.make_ref("#greet", "hi " + name)\n}\n\n'
            "@ answer 'ui:double'\n"
            "fn handle_double(signed x) → signed {\n    return x * 2 + shared.BASE\n}\n",
            encoding="utf-8",
        )
        (app / "src" / "main.fab").write_text(
            '+++ toml\nlocale = "en"\n\n[routes]\nui = "@demo/ui"\n\n+++ faber\n'
            'import from "norma:console"\n'
            'import from "./helper" let h\n'
            'import from "mylib:dom" let dom\n'
            'import from "mylib:dom" let { VERSION, NodeRef, describe, set_text }\n\n'
            "fn init() → signed {\n    return h.init() + 1\n}\n\n"
            "main {\n"
            "    mut h.Pair p ← h.make_pair(2)\n"
            "    p.a ← p.a + h.FACTOR\n"
            '    let NodeRef nr ← h.make_greeting("wasm")\n'
            '    let dom.Status st ← dom.make_ready(200, "ok")\n'
            '    let dom.Status idle ← variant dom.Idle\n'
            '    mut string status_txt ← "none"\n'
            "    match st {\n"
            '        case dom.Idle { status_txt ← "idle" }\n'
            '        case dom.Ready let code, label { status_txt ← "§:§"(code, label) }\n'
            "    }\n"
            "    let signed doubled ← call 'ui:double' (7) ↦ signed\n"
            "    let signed total ← init() + p.a + p.b + VERSION + doubled\n"
            '    console.write_line("total=§ desc=§ st=§ eq=§"(total, describe(nr), status_txt, st ≡ idle))\n'
            '    set_text("#out", "§"(total))\n}\n',
            encoding="utf-8",
        )

        # Build a version 1 package transport directory directly using `faber emit --target hir`
        transport = root / "transport"
        transport.mkdir()
        lib_home_args = ["--library-home", str(root / "libhome")]
        mod_specs = [
            ("src/main.fab", [], "module-0.fab", [{"binding": "h", "source": "src/helper.fab"}]),
            ("src/helper.fab", ["helper"], "module-1.fab", [{"binding": "shared", "source": "src/shared.fab"}]),
            ("src/shared.fab", ["shared"], "module-2.fab", []),
        ]
        mod_records = []
        for src_rel, segs, doc_name, imports in mod_specs:
            hir = subprocess.run(
                [FABER, "emit", "--target", "hir", *lib_home_args, str(app / src_rel)],
                capture_output=True,
            )
            if hir.returncode != 0:
                raise RuntimeError(
                    f"HIR emit failed for {src_rel}: rc={hir.returncode}\n"
                    f"{hir.stderr.decode()}"
                )
            (transport / doc_name).write_bytes(hir.stdout)
            mod_records.append(
                {
                    "source": src_rel,
                    "segments": segs,
                    "document": doc_name,
                    "imports": imports,
                    "providers": [],
                }
            )
        (transport / "package.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "manifest": (app / "faber.toml").read_text(encoding="utf-8"),
                    "entry": "src/main.fab",
                    "modules": mod_records,
                    "device": None,
                }
            ),
            encoding="utf-8",
        )

        # Invoke plugin directly on the package transport directory
        em_pkg = subprocess.run([PLUGIN, "emit", str(transport)], capture_output=True)
        if em_pkg.returncode != 0:
            raise RuntimeError(f"package emit failed: rc={em_pkg.returncode}\n{em_pkg.stderr.decode()}")
        assert em_pkg.stdout[:8] == b"\x00asm\x01\x00\x00\x00", "bad wasm header for package"
        pkg_wasm = root / "pkg.wasm"
        pkg_wasm.write_bytes(em_pkg.stdout)

        # Invoke plugin on single-file HIR carrying both local and library providers
        em_single = subprocess.run([PLUGIN, "emit", str(transport / "module-0.fab")], capture_output=True)
        if em_single.returncode != 0:
            raise RuntimeError(f"single-file linked emit failed: rc={em_single.returncode}\n{em_single.stderr.decode()}")
        assert em_single.stdout[:8] == b"\x00asm\x01\x00\x00\x00", "bad wasm header for single-file linked"
        single_wasm = root / "single.wasm"
        single_wasm.write_bytes(em_single.stdout)

        # Verify live execution in Node across both host.mjs and browser.mjs
        # init()=31, p.a=36+3=39, p.b=2, VERSION=2, doubled=24 -> total=98
        for label, wpath in [("package-transport", pkg_wasm), ("single-carried", single_wasm)]:
            for host_name in ["host.mjs", "browser.mjs"]:
                res = run_node_linked_wasm(RUNTIME_DIR / host_name, wpath, answer_arg="15")
                assert res["lines"] == ["total=98 desc=#greet=hi wasm st=200:ok eq=false"], (label, host_name, res)
                assert res["called"] == [["#out", "98"]], (label, host_name, res)
                assert res["ans"] == "40", (label, host_name, res)
                assert res["exportedInit"] == "31", (label, host_name, res)

        # Verify malformed package.json (path traversal) is refused cleanly
        bad_transport = root / "bad_transport"
        bad_transport.mkdir()
        (bad_transport / "package.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "manifest": None,
                    "entry": "src/main.fab",
                    "modules": [
                        {
                            "source": "src/main.fab",
                            "segments": [],
                            "document": "../escape.fab",
                            "imports": [],
                            "providers": [],
                        }
                    ],
                    "device": None,
                }
            ),
            encoding="utf-8",
        )
        bad_em = subprocess.run([PLUGIN, "emit", str(bad_transport)], capture_output=True)
        assert bad_em.returncode == 65, f"expected exit 65 for traversal package.json, got {bad_em.returncode}"
        refusal = json.loads(bad_em.stderr.decode().strip().splitlines()[-1])
        assert refusal["kind"] == "refusal" and refusal["issue"] == "wasm_package_error", refusal
        check_refusal_category(refusal)

        print(
            f"[PASS] package + library linking: {len(em_pkg.stdout)}B pkg .wasm & "
            f"{len(em_single.stdout)}B single .wasm (host.mjs & browser.mjs + confinement refusal)"
        )


def _build_diamond_fixture(root: pathlib.Path, fan_out: int = 2, cross_links: int = 0) -> tuple[pathlib.Path, pathlib.Path]:
    """Generate the small shared-import diamond fixture matching #227."""
    vendor_home = root / "vendor"
    extlib_dir = vendor_home / "extlib"
    consumer_dir = root / "consumer"
    (extlib_dir / "src").mkdir(parents=True)
    (consumer_dir / "src" / "core").mkdir(parents=True)
    (consumer_dir / "src" / "alt").mkdir(parents=True)

    (extlib_dir / "faber.toml").write_text(
        '[package]\nname = "extlib"\nversion = "0.1.0"\n\n'
        '[library]\nprovider = "extlib"\n\n'
        '[paths]\nsource = "src"\n\n'
        '[build]\nkind = "lib"\ntargets = ["rust"]\n',
        encoding="utf-8",
    )
    (extlib_dir / "src" / "badge.fab").write_text(
        '+++\nlocale = "en"\n+++\n\n@ public\nfn tag() → signed {\n    return 7001\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "faber.toml").write_text(
        '[package]\nname = "shared-import-diamond"\nversion = "0.1.0"\nedition = "balbus"\n\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
        '[paths.templates]\ncore = "src/core"\nalt = "src/alt"\nmid = "src/mid"\n\n'
        '[locale]\nlocale = "en"\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "core" / "leaf.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule leaf\n\n'
        '@ public\nfn leaf_base(signed x) → signed {\n    return x + 11\n}\n\n'
        '@ public\nfn leaf_sel() → signed {\n    return 13\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "core" / "util.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule util\n\n'
        'import from "./leaf" let core_leaf\n\n'
        '@ public\nfn code() → signed {\n    return 201 + core_leaf.leaf_base(0)\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "alt" / "util.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule util\n\n'
        'import from "§core/leaf" let alt_leaf\n'
        'import from "extlib:badge" let ext_badge\n\n'
        '@ public\nfn code() → signed {\n    return 307 + alt_leaf.leaf_base(0) + ext_badge.tag()\n}\n',
        encoding="utf-8",
    )

    main_imports = [
        'import from "norma:console"',
        'import from "§core/leaf" let tpl_leaf',
        'import from "./core/leaf" let rel_leaf',
        'import from "./core/util" let core_util',
        'import from "./alt/util" let alt_util',
        'import from "extlib:badge" let ext_badge',
    ]
    main_terms = [
        "tpl_leaf.leaf_base(1)",
        "rel_leaf.leaf_base(2)",
        "core_util.code()",
        "alt_util.code()",
        "ext_badge.tag()",
    ]

    for branch in range(fan_out):
        bdir = consumer_dir / "src" / "mid" / f"branch_{branch}"
        bdir.mkdir(parents=True)
        helper_val = 500 + branch * 13
        (bdir / "helper.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\nmodule helper\n\n'
            'import from "§core/leaf" let helper_leaf\n\n'
            f'@ public\nfn helper_val() → signed {{\n    return {helper_val} + helper_leaf.leaf_base(0)\n}}\n',
            encoding="utf-8",
        )
        node_imports = [
            'import from "§core/leaf" let core_leaf',
            'import from "§core/leaf" let { leaf_sel }',
            'import from "§core/util" let core_util',
            'import from "§alt/util" let alt_util',
            'import from "./helper" let local_helper',
            'import from "extlib:badge" let ext_badge',
        ]
        tag = 1000 + branch * 17
        node_terms = [
            "branch_tag()",
            f"core_leaf.leaf_base({branch})",
            "leaf_sel()",
            "core_util.code()",
            "alt_util.code()",
            "local_helper.helper_val()",
            "ext_badge.tag()",
        ]
        for prev in range(max(0, branch - cross_links), branch):
            node_imports.append(f'import from "§mid/branch_{prev}/node" let prev_{prev}')
            node_terms.append(f"prev_{prev}.branch_tag()")
        (bdir / "node.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\nmodule node\n\n'
            + "\n".join(node_imports)
            + f"\n\n@ public\nfn branch_tag() → signed {{\n    return {tag}\n}}\n\n"
            + f'@ public\nfn eval() → signed {{\n    return {" + ".join(node_terms)}\n}}\n',
            encoding="utf-8",
        )
        main_imports.append(f'import from "./mid/branch_{branch}/node" let branch_{branch}')
        main_terms.append(f"branch_{branch}.eval()")

    (consumer_dir / "src" / "main.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        + "\n".join(main_imports)
        + f'\n\nmain {{\n    let signed total ← {" + ".join(main_terms)}\n    console.out ⇇ "§\\n"(total)\n}}\n',
        encoding="utf-8",
    )
    return vendor_home, consumer_dir


def _expected_diamond_checksum(fan_out: int = 2, cross_links: int = 0) -> int:
    leaf_base = lambda x: x + 11
    core_util = 201 + leaf_base(0)
    extlib_tag = 7001
    alt_util = 307 + leaf_base(0) + extlib_tag
    total = leaf_base(1) + leaf_base(2) + core_util + alt_util + extlib_tag
    for branch in range(fan_out):
        tag = 1000 + branch * 17
        helper_val = 500 + branch * 13 + leaf_base(0)
        total += tag + leaf_base(branch) + 13 + core_util + alt_util + helper_val + extlib_tag
        for prev in range(max(0, branch - cross_links), branch):
            total += 1000 + prev * 17
    return total


def _capture_package_transport(
    vendor_home: pathlib.Path,
    consumer_dir: pathlib.Path,
    capture_dir: pathlib.Path,
    *,
    target: str = "capture",
    extra_caps: dict | None = None,
) -> dict:
    """Capture the compiler-prepared package.json + HIR documents via a temporary shim emitter."""
    shim_dir = capture_dir.parent / f"capture_shim_{capture_dir.name}"
    shim_dir.mkdir(exist_ok=True)
    caps = {
        "protocol_version": 1,
        "target": target,
        "description": "test-only package transport capture",
        "output_extension": "wasm" if target == "wasm" else "cap",
        "supports_package": True,
        "supports_build": True,
        "supports_run": False,
        "input_tiers": ["hir"],
        "schema_versions": {"hir": 169},
    }
    if extra_caps:
        caps.update(extra_caps)
    caps_file = shim_dir / "caps.json"
    caps_file.write_text(json.dumps(caps), encoding="utf-8")
    shim = shim_dir / f"faber-emit-{target}"
    shim.write_text(
        f'#!/bin/sh\nif [ "$1" = capabilities ]; then cat "{caps_file}"; '
        f'else cp -R "$2" "{capture_dir}"; echo ok; fi\n',
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    fake_home = capture_dir.parent / f"capture_home_{capture_dir.name}"
    fake_home.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(fake_home)
    env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"
    r = subprocess.run(
        [FABER, "emit", "--target", target, "--library-home", str(vendor_home), str(consumer_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"diamond package transport capture failed: rc={r.returncode}\n{r.stderr}")
    return json.loads((capture_dir / "package.json").read_text(encoding="utf-8"))


def _sexp_skip_ws(s: str, i: int, end: int) -> int:
    while i < end and s[i].isspace():
        i += 1
    return i


def _sexp_read_atom(s: str, i: int) -> tuple[str, int]:
    if s[i] == '"':
        i += 1
        out: list[str] = []
        while i < len(s):
            ch = s[i]
            if ch == "\\":
                out.append(s[i + 1])
                i += 2
            elif ch == '"':
                return "".join(out), i + 1
            else:
                out.append(ch)
                i += 1
        raise ValueError("unterminated sexp string")
    j = i
    while j < len(s) and not s[j].isspace() and s[j] not in "()":
        j += 1
    return s[i:j], j


def _sexp_span(s: str, start: int) -> int:
    depth = 0
    in_str = False
    esc = False
    i = start
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise ValueError("unbalanced sexp")


def _sexp_children(s: str, start: int, end: int) -> tuple[str, list[tuple[int, int]]]:
    i = _sexp_skip_ws(s, start + 1, end - 1)
    head, i = _sexp_read_atom(s, i)
    children: list[tuple[int, int]] = []
    while i < end - 1:
        i = _sexp_skip_ws(s, i, end - 1)
        if i >= end - 1:
            break
        if s[i] == "(":
            ce = _sexp_span(s, i)
            children.append((i, ce))
            i = ce
        else:
            _, ce = _sexp_read_atom(s, i)
            children.append((i, ce))
            i = ce
    return head, children


def _strip_embedded_providers(text: str, should_strip) -> str:
    """Recursively omit matching (provider ...) rows from top-level and nested (unit ...) forms."""
    def rewrite_unit(s: str, u_start: int, u_end: int) -> str:
        _, kids = _sexp_children(s, u_start, u_end)
        edits: list[tuple[int, int, str]] = []
        for cs, ce in kids:
            if s[cs] != "(":
                continue
            kh, pkids = _sexp_children(s, cs, ce)
            if kh != "providers":
                continue
            kept: list[str] = []
            for rs, re_ in pkids:
                _, rkids = _sexp_children(s, rs, re_)
                if not rkids:
                    continue
                key, _ = _sexp_read_atom(s, rkids[0][0])
                if should_strip(key):
                    continue
                if len(rkids) >= 2 and s[rkids[1][0]] == "(":
                    ch, _ = _sexp_children(s, rkids[1][0], rkids[1][1])
                    if ch == "unit":
                        new_u = rewrite_unit(s, rkids[1][0], rkids[1][1])
                        kept.append(s[rs : rkids[1][0]] + new_u + s[rkids[1][1] : re_])
                        continue
                kept.append(s[rs:re_])
            repl = "(providers\n  " + "\n  ".join(kept) + "\n)" if kept else "(providers)"
            edits.append((cs, ce, repl))
        if not edits:
            return s[u_start:u_end]
        out = s[u_start:u_end]
        for cs, ce, repl in reversed(edits):
            out = out[: cs - u_start] + repl + out[ce - u_start :]
        return out

    marker = "+++ sexp hir\n"
    idx = text.find(marker)
    if idx < 0:
        raise ValueError("missing +++ sexp hir section")
    art_start = _sexp_skip_ws(text, idx + len(marker), len(text))
    art_end = _sexp_span(text, art_start)
    return text[:art_start] + rewrite_unit(text, art_start, art_end) + text[art_end:]


def _normalize_unit_key(parent_key: str, raw_path: str) -> str:
    """Mirror emitters/wasm/src/hir.fab:normalize_unit_key."""
    if ":" in raw_path:
        return raw_path
    clean = raw_path[:-4] if raw_path.endswith(".fab") and len(raw_path) > 4 else raw_path
    if clean.startswith("./") or clean.startswith("../"):
        parts = parent_key.split("/")
        parent_dir = "/".join(parts[:-1]) if len(parts) > 1 else ""
        raw = f"{parent_dir}/{clean}" if parent_dir else clean
    else:
        raw = clean
    stack: list[str] = []
    for seg in raw.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if stack:
                stack.pop()
            continue
        stack.append(seg)
    return "/".join(stack)


def _trace_unit_graph(transport_dir: pathlib.Path, pkg: dict) -> tuple[list[dict], list[dict]]:
    """Mirror emitters/wasm/src/units.fab:build_unit_graph and resolve_unit_imports."""
    entry_src = pkg["entry"]
    ordered = [m for m in pkg["modules"] if m["source"] == entry_src] + [
        m for m in pkg["modules"] if m["source"] != entry_src
    ]
    units: list[dict] = []
    for m in ordered:
        raw = (transport_dir / m["document"]).read_text(encoding="utf-8")
        idx = raw.find("+++ sexp hir\n")
        art_start = _sexp_skip_ws(raw, idx + len("+++ sexp hir\n"), len(raw))
        art_end = _sexp_span(raw, art_start)
        units.append(
            {
                "uid": len(units),
                "canonical_key": _normalize_unit_key("", m["source"]),
                "source": m["source"],
                "is_local_module": True,
                "local_edges": m["imports"],
                "doc_text": raw,
                "root_span": (art_start, art_end),
                "ns_imports": [],
                "sel_imports": [],
            }
        )

    def find_unit(key: str) -> int:
        if not key:
            return -1
        for i, u in enumerate(units):
            if u["canonical_key"] == key:
                return i
        return -1

    def find_unique_unit(key: str) -> int:
        if not key:
            return -1
        hit = -1
        for i, u in enumerate(units):
            if u["canonical_key"] == key:
                if hit >= 0:
                    return -2
                hit = i
        return hit

    def has_valid_local_edge(u: dict, lookup_key: str) -> bool:
        if not lookup_key or ":" in lookup_key:
            return False
        matched = 0
        resolved = -1
        for edge in u["local_edges"]:
            if edge["binding"] != lookup_key:
                continue
            matched += 1
            ek = _normalize_unit_key("", edge["source"])
            hit = find_unique_unit(ek)
            if hit < 0 or hit >= pkg_count:
                return False
            if resolved >= 0 and resolved != hit:
                return False
            resolved = hit
        return matched > 0 and resolved >= 0

    def is_satisfied_by_package_edges(raw_key: str) -> bool:
        if pkg_count == 0 or ":" in raw_key:
            return False
        total = 0
        for pi in range(pkg_count):
            pu = units[pi]
            for bname, rpath in pu["ns_imports"]:
                if rpath == raw_key:
                    if not has_valid_local_edge(pu, bname):
                        return False
                    total += 1
            for _ename, rpath in pu["sel_imports"]:
                if rpath == raw_key:
                    if not has_valid_local_edge(pu, rpath):
                        return False
                    total += 1
        return total > 0

    def index_unit_imports(u: dict) -> None:
        s = u["doc_text"]
        _, kids = _sexp_children(s, u["root_span"][0], u["root_span"][1])
        for cs, ce in kids:
            if s[cs] != "(":
                continue
            kh, sub = _sexp_children(s, cs, ce)
            if kh == "module" and sub:
                _, items = _sexp_children(s, sub[0][0], sub[0][1])
                for is_, ie in items:
                    _, ik = _sexp_children(s, is_, ie)
                    if len(ik) >= 4 and s[ik[3][0]] == "(":
                        ph, pk = _sexp_children(s, ik[3][0], ik[3][1])
                        if ph == "import" and len(pk) >= 4:
                            path, _ = _sexp_read_atom(s, pk[0][0])
                            is_sel = s[pk[3][0] : pk[3][1]] in ("#t", "#true", "true")
                            _, iks = _sexp_children(s, pk[2][0], pk[2][1])
                            for es, ee in iks:
                                _, ek = _sexp_children(s, es, ee)
                                if len(ek) >= 2 and path != "norma:console":
                                    bname, _ = _sexp_read_atom(s, ek[1][0])
                                    bucket = "sel_imports" if is_sel else "ns_imports"
                                    u[bucket].append((bname, path))

    is_package = bool(pkg["entry"]) or len(units) > 1
    initial_count = len(units)
    pkg_count = initial_count if is_package else 0

    for pi in range(initial_count):
        index_unit_imports(units[pi])

    ui = 0
    while ui < len(units):
        u = units[ui]
        if ui >= initial_count:
            index_unit_imports(u)
        s = u["doc_text"]
        _, kids = _sexp_children(s, u["root_span"][0], u["root_span"][1])
        for cs, ce in kids:
            if s[cs] != "(":
                continue
            kh, sub = _sexp_children(s, cs, ce)
            if kh == "providers":
                for rs, re_ in sub:
                    _, rkids = _sexp_children(s, rs, re_)
                    if len(rkids) < 2:
                        continue
                    raw_key, _ = _sexp_read_atom(s, rkids[0][0])
                    if raw_key == "norma:console":
                        continue
                    ch, _ = _sexp_children(s, rkids[1][0], rkids[1][1])
                    if ch != "unit":
                        continue
                    if u["uid"] < pkg_count and is_satisfied_by_package_edges(raw_key):
                        continue
                    canon = _normalize_unit_key(u["canonical_key"], raw_key)
                    if find_unit(canon) >= 0:
                        continue
                    units.append(
                        {
                            "uid": len(units),
                            "canonical_key": canon,
                            "source": f"embedded:{raw_key}@{u['canonical_key']}",
                            "is_local_module": ":" not in raw_key,
                            "local_edges": [],
                            "doc_text": s,
                            "root_span": rkids[1],
                            "ns_imports": [],
                            "sel_imports": [],
                        }
                    )
        ui += 1

    def resolve_import_target(u: dict, raw_path: str, lookup_key: str) -> tuple[int, str]:
        if lookup_key and ":" not in lookup_key:
            matched = 0
            resolved = -1
            for edge in u["local_edges"]:
                if edge["binding"] != lookup_key:
                    continue
                matched += 1
                ek = _normalize_unit_key("", edge["source"])
                hit = find_unique_unit(ek)
                if hit < 0:
                    return -1, f"missing_edge:{ek}"
                if resolved >= 0 and resolved != hit:
                    return -1, f"ambiguous_edge:{lookup_key}"
                resolved = hit
            if matched > 0:
                return resolved, "local_edge"
        canon = _normalize_unit_key(u["canonical_key"], raw_path)
        return find_unique_unit(canon), f"fallback:{canon}"

    edges: list[dict] = []
    for u in units:
        if not u["is_local_module"] or u["source"].startswith("embedded:"):
            continue
        for bname, rpath in u["ns_imports"]:
            tgt, via = resolve_import_target(u, rpath, bname)
            edges.append(
                {
                    "unit": u["uid"],
                    "source": u["source"],
                    "kind": "ns",
                    "name": bname,
                    "raw_path": rpath,
                    "target_unit": tgt,
                    "target_key": units[tgt]["canonical_key"] if tgt >= 0 else None,
                    "target_source": units[tgt]["source"] if tgt >= 0 else None,
                    "via": via,
                }
            )
        for ename, rpath in u["sel_imports"]:
            tgt, via = resolve_import_target(u, rpath, rpath)
            edges.append(
                {
                    "unit": u["uid"],
                    "source": u["source"],
                    "kind": "sel",
                    "name": ename,
                    "raw_path": rpath,
                    "target_unit": tgt,
                    "target_key": units[tgt]["canonical_key"] if tgt >= 0 else None,
                    "target_source": units[tgt]["source"] if tgt >= 0 else None,
                    "via": via,
                }
            )
    return units, edges


def test_diamond_import_resolution(strict_reduced_local: bool = False):
    """Pin #227 diamond import resolution across full and provider-stripped transports (#228)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        vendor_home, consumer_dir = _build_diamond_fixture(root, fan_out=2, cross_links=0)
        expected_out = f"{_expected_diamond_checksum(fan_out=2, cross_links=0)}\n"

        # 1. Full-transport compiler oracle (`faber run`)
        ref = subprocess.run(
            [FABER, "run", "--library-home", str(vendor_home), str(consumer_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        assert ref.stdout == expected_out, f"diamond faber run mismatch: {ref.stdout!r} != {expected_out!r}"

        # 2. Capture full package.json + per-module HIR transport
        full_dir = root / "full"
        pkg = _capture_package_transport(vendor_home, consumer_dir, full_dir)
        by_source = {m["source"]: m for m in pkg["modules"]}
        assert not any("extlib" in s or s.endswith("badge.fab") for s in by_source), (
            "library provider must not have a standalone local document"
        )
        edge_map = lambda s: {e["binding"]: e["source"] for e in by_source[s]["imports"]}
        assert edge_map("src/main.fab")["tpl_leaf"] == "src/core/leaf.fab"
        assert edge_map("src/main.fab")["rel_leaf"] == "src/core/leaf.fab"
        assert edge_map("src/main.fab")["core_util"] == "src/core/util.fab"
        assert edge_map("src/main.fab")["alt_util"] == "src/alt/util.fab"
        assert edge_map("src/main.fab")["core_util"] != edge_map("src/main.fab")["alt_util"]
        assert any(
            p["provider"] == "extlib" and p["module"] == ["badge"]
            for p in by_source["src/main.fab"]["providers"]
        )
        assert edge_map("src/core/util.fab")["core_leaf"] == "src/core/leaf.fab"
        assert edge_map("src/alt/util.fab")["alt_leaf"] == "src/core/leaf.fab"
        for branch in range(2):
            node_src = f"src/mid/branch_{branch}/node.fab"
            helper_src = f"src/mid/branch_{branch}/helper.fab"
            ne = edge_map(node_src)
            assert ne["core_leaf"] == "src/core/leaf.fab"
            assert ne["§core/leaf"] == "src/core/leaf.fab"
            assert ne["core_util"] == "src/core/util.fab"
            assert ne["alt_util"] == "src/alt/util.fab"
            assert ne["local_helper"] == helper_src

        # 3. Full-transport Wasm emit + execution oracle (MUST stay strictly green)
        em_full = subprocess.run([PLUGIN, "emit", str(full_dir)], capture_output=True)
        if em_full.returncode != 0:
            raise RuntimeError(
                f"full diamond wasm emit failed: rc={em_full.returncode}\n"
                f"{em_full.stderr.decode('utf-8', 'replace')}"
            )
        assert em_full.stdout[:8] == b"\x00asm\x01\x00\x00\x00", "bad wasm header for full diamond"
        full_wasm = root / "full.wasm"
        full_wasm.write_bytes(em_full.stdout)
        for host_name in ["host.mjs", "browser.mjs"]:
            got = run_node_wasm(RUNTIME_DIR / host_name, full_wasm)
            assert got == expected_out, f"full diamond {host_name} mismatch: {got!r} != {expected_out!r}"
        print(
            f"[PASS] diamond full-transport oracle (#228): {len(em_full.stdout)}B .wasm "
            f"(checksum={expected_out.strip()}, host.mjs & browser.mjs)"
        )

        # 4. Build test-only reduced transports:
        #    - reduced_local: strip embedded duplicated local bodies (no ':'), keep external providers
        #    - reduced_blanket: strip all embedded provider bodies (prior blanket removal)
        reduced_local_dir = root / "reduced_local"
        reduced_blanket_dir = root / "reduced_blanket"
        shutil.copytree(full_dir, reduced_local_dir)
        shutil.copytree(full_dir, reduced_blanket_dir)
        full_doc_bytes = 0
        local_stripped_bytes = 0
        for m in pkg["modules"]:
            doc = m["document"]
            raw = (full_dir / doc).read_text(encoding="utf-8")
            full_doc_bytes += len(raw.encode("utf-8"))
            no_local = _strip_embedded_providers(raw, lambda k: ":" not in k)
            local_stripped_bytes += len(no_local.encode("utf-8"))
            (reduced_local_dir / doc).write_text(no_local, encoding="utf-8")
            (reduced_blanket_dir / doc).write_text(
                _strip_embedded_providers(raw, lambda _k: True), encoding="utf-8"
            )

        # 5. Trace UnitGraph + resolve_unit_imports across full / reduced_local / reduced_blanket
        full_units, full_edges = _trace_unit_graph(full_dir, pkg)
        local_units, local_edges = _trace_unit_graph(reduced_local_dir, pkg)
        blanket_units, blanket_edges = _trace_unit_graph(reduced_blanket_dir, pkg)
        expected_local_keys = {_normalize_unit_key("", s) for s in by_source}
        assert {u["canonical_key"] for u in full_units if not u["source"].startswith("embedded:")} == expected_local_keys
        assert any(u["canonical_key"] == "extlib:badge" for u in full_units)
        assert any(u["canonical_key"] == "extlib:badge" for u in local_units)
        assert not any(
            u["source"].startswith("embedded:") and ":" not in u["canonical_key"]
            for u in local_units
        ), "reduced_local must omit all embedded local provider units recursively"
        assert not any(
            u["source"].startswith("embedded:") for u in blanket_units
        ), "reduced_blanket must omit all embedded provider units recursively"
        dup_hits = [
            e
            for e in full_edges
            if e["target_source"] and e["target_source"].startswith("embedded:") and ":" not in e["raw_path"]
        ]
        print(
            f"[INFO] diamond UnitGraph counts: full={len(full_units)} "
            f"reduced_local={len(local_units)} reduced_blanket={len(blanket_units)}"
        )
        print(
            f"[INFO] diamond HIR size: full={full_doc_bytes}B reduced_local={local_stripped_bytes}B "
            f"(delta=-{full_doc_bytes - local_stripped_bytes}B)"
        )
        assert not any(
            u["source"].startswith("embedded:") and ":" not in u["canonical_key"]
            for u in full_units
        ), "full transport must skip embedded local duplicate units satisfied by package.json"
        assert len(full_units) == len(local_units) == 9, (
            f"expected 9 units in both full and reduced_local, got full={len(full_units)} local={len(local_units)}"
        )
        assert not dup_hits, f"unexpected local imports hitting embedded duplicate units: {dup_hits}"
        assert all(
            e["via"] == "local_edge" and e["target_unit"] >= 0
            for e in full_edges
            if ":" not in e["raw_path"]
        ), "all local imports must resolve through package.json coordinates"
        assert all(
            e["via"] == "local_edge" and e["target_unit"] >= 0
            for e in local_edges
            if ":" not in e["raw_path"]
        ), "all local imports in reduced_local must resolve through package.json coordinates"
        assert full_edges == local_edges, "full and reduced_local import edge resolutions must match identically"

        # 6. Compare emitted Wasm & runtime behavior strictly for reduced_local, and verify reduced_blanket fails explicitly
        em_local = subprocess.run([PLUGIN, "emit", str(reduced_local_dir)], capture_output=True)
        if em_local.returncode != 0:
            raise AssertionError(
                f"diamond reduced_local emit failed: rc={em_local.returncode}\n"
                f"{em_local.stderr.decode('utf-8', 'replace')}"
            )
        local_wasm = root / "reduced_local.wasm"
        local_wasm.write_bytes(em_local.stdout)
        for host_name in ["host.mjs", "browser.mjs"]:
            got = run_node_wasm(RUNTIME_DIR / host_name, local_wasm)
            assert got == expected_out, (
                f"reduced_local diamond {host_name} returned wrong output: {got!r} != {expected_out!r}"
            )
        assert em_local.stdout == em_full.stdout, (
            f"diamond reduced_local diverged in wasm bytes: "
            f"full={len(em_full.stdout)}B vs reduced_local={len(em_local.stdout)}B"
        )
        print(f"[PASS] diamond reduced_local parity (#230): {len(em_local.stdout)}B exact match with full")

        em_blanket = subprocess.run([PLUGIN, "emit", str(reduced_blanket_dir)], capture_output=True)
        assert em_blanket.returncode != 0, "reduced_blanket (missing extlib:badge) must fail explicitly"
        blanket_err = em_blanket.stderr.decode("utf-8", "replace").strip().splitlines()[-1]
        blanket_refusal = json.loads(blanket_err)
        assert blanket_refusal["kind"] == "refusal", blanket_refusal
        check_refusal_category(blanket_refusal)
        print(
            f"[PASS] diamond reduced_blanket explicit refusal (#230): "
            f"rc={em_blanket.returncode} issue={blanket_refusal['issue']}"
        )


def test_cli_reduced_package_dispatch():
    """Exercise real `faber emit`/`faber build -t wasm` carriage negotiation and edge checks (#232)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        totals = {"full": [], "reduced": []}
        plugin_abs = str(pathlib.Path(PLUGIN).resolve())

        for fan_out in (2, 4):
            case_root = root / f"f{fan_out}"
            case_root.mkdir()
            vendor_home, consumer_dir = _build_diamond_fixture(case_root, fan_out=fan_out, cross_links=0)
            expected_out = f"{_expected_diamond_checksum(fan_out=fan_out, cross_links=0)}\n"

            # 1. Capture what real CLI sends to legacy wasm, compatible wasm, and non-wasm consumers.
            full_dir = case_root / "legacy_wasm"
            reduced_dir = case_root / "compat_wasm"
            nonwasm_dir = case_root / "nonwasm"
            full_pkg = _capture_package_transport(vendor_home, consumer_dir, full_dir, target="wasm")
            reduced_pkg = _capture_package_transport(
                vendor_home,
                consumer_dir,
                reduced_dir,
                target="wasm",
                extra_caps={"package_omit_local_providers": True},
            )
            nonwasm_pkg = _capture_package_transport(vendor_home, consumer_dir, nonwasm_dir, target="other")

            full_units, _ = _trace_unit_graph(full_dir, full_pkg)
            reduced_units, _ = _trace_unit_graph(reduced_dir, reduced_pkg)
            nonwasm_units, _ = _trace_unit_graph(nonwasm_dir, nonwasm_pkg)
            full_embedded = [u for u in full_units if u["source"].startswith("embedded:")]
            nonwasm_embedded = [u for u in nonwasm_units if u["source"].startswith("embedded:")]
            reduced_embedded = [u for u in reduced_units if u["source"].startswith("embedded:")]

            full_bytes = sum((full_dir / m["document"]).stat().st_size for m in full_pkg["modules"])
            reduced_bytes = sum((reduced_dir / m["document"]).stat().st_size for m in reduced_pkg["modules"])
            totals["full"].append(full_bytes)
            totals["reduced"].append(reduced_bytes)

            def direct_provider_keys(tdir: pathlib.Path, pkg_meta: dict) -> list[str]:
                keys: list[str] = []
                for m in pkg_meta["modules"]:
                    raw = (tdir / m["document"]).read_text(encoding="utf-8")
                    marker = raw.find("+++ sexp hir")
                    assert marker >= 0, m["document"]
                    root_start = raw.find("(", marker)
                    assert root_start >= 0, m["document"]
                    root_end = _sexp_span(raw, root_start)
                    _, root_children = _sexp_children(raw, root_start, root_end)
                    for cs, ce in root_children:
                        if raw[cs] != "(":
                            continue
                        kh, pchildren = _sexp_children(raw, cs, ce)
                        if kh != "providers":
                            continue
                        for ps, pe in pchildren:
                            if raw[ps] != "(":
                                continue
                            _, entry_children = _sexp_children(raw, ps, pe)
                            if entry_children:
                                ks, _ = entry_children[0]
                                key, _ = _sexp_read_atom(raw, ks)
                                keys.append(key)
                return keys

            full_keys = direct_provider_keys(full_dir, full_pkg)
            nonwasm_keys = direct_provider_keys(nonwasm_dir, nonwasm_pkg)
            reduced_keys = direct_provider_keys(reduced_dir, reduced_pkg)
            assert any(":" not in k for k in full_keys), f"legacy wasm must receive local providers: {full_keys}"
            assert any(":" not in k for k in nonwasm_keys), f"non-wasm must receive local providers: {nonwasm_keys}"
            assert "extlib:badge" in reduced_keys, f"compatible wasm must keep extlib:badge: {reduced_keys}"
            assert "norma:console" in reduced_keys, f"compatible wasm must keep norma:console: {reduced_keys}"
            assert all(":" in k for k in reduced_keys), (
                f"compatible wasm must omit all local providers: {reduced_keys}"
            )
            assert any(u["canonical_key"] == "extlib:badge" for u in full_embedded)
            assert any(u["canonical_key"] == "extlib:badge" for u in nonwasm_embedded)
            assert any(u["canonical_key"] == "extlib:badge" for u in reduced_embedded)
            assert not any(":" not in u["canonical_key"] for u in reduced_embedded), (
                f"compatible wasm must not carry embedded local provider units: {reduced_embedded}"
            )
            assert reduced_bytes < full_bytes, (fan_out, full_bytes, reduced_bytes)

            # 2. Real PLUGIN must accept BOTH full and reduced packages with byte-identical wasm and output.
            em_full = subprocess.run([PLUGIN, "emit", str(full_dir)], capture_output=True)
            assert em_full.returncode == 0, em_full.stderr.decode("utf-8", "replace")
            em_reduced = subprocess.run([PLUGIN, "emit", str(reduced_dir)], capture_output=True)
            assert em_reduced.returncode == 0, em_reduced.stderr.decode("utf-8", "replace")
            assert em_reduced.stdout == em_full.stdout, (
                f"real CLI reduced package diverged for fan_out={fan_out}: "
                f"full={len(em_full.stdout)}B vs reduced={len(em_reduced.stdout)}B"
            )

            # 3. Run real `faber emit -t wasm` and `faber build -t wasm` directly against the real plugin.
            real_home = case_root / "real_home"
            bin_dir = real_home / ".faber" / "emitters"
            bin_dir.mkdir(parents=True)
            os.symlink(plugin_abs, bin_dir / "faber-emit-wasm")
            real_env = os.environ.copy()
            real_env["HOME"] = str(real_home)

            emit_out = case_root / "cli_emit.wasm"
            r_emit = subprocess.run(
                [
                    FABER,
                    "emit",
                    "--target",
                    "wasm",
                    "--library-home",
                    str(vendor_home),
                    "-o",
                    str(emit_out),
                    str(consumer_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=real_env,
            )
            assert r_emit.returncode == 0, r_emit.stderr
            assert emit_out.read_bytes() == em_full.stdout

            build_dir = case_root / "cli_build"
            build_dir.mkdir()
            r_build = subprocess.run(
                [
                    FABER,
                    "build",
                    "--target",
                    "wasm",
                    "--library-home",
                    str(vendor_home),
                    "-o",
                    str(build_dir),
                    str(consumer_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=real_env,
            )
            assert r_build.returncode == 0, r_build.stderr
            built_wasm = pathlib.Path(r_build.stdout.strip())
            assert built_wasm.read_bytes() == em_full.stdout
            for host_name in ("host.mjs", "browser.mjs"):
                got = run_node_wasm(RUNTIME_DIR / host_name, built_wasm)
                assert got == expected_out, f"CLI build {host_name} mismatch: {got!r} != {expected_out!r}"

            print(
                f"[INFO] CLI diamond fan_out={fan_out}: full={full_bytes}B reduced={reduced_bytes}B "
                f"(delta=-{full_bytes - reduced_bytes}B, wasm={len(em_full.stdout)}B, out={expected_out.strip()})"
            )

        full_growth = totals["full"][1] - totals["full"][0]
        reduced_growth = totals["reduced"][1] - totals["reduced"][0]
        assert reduced_growth < full_growth, (
            f"expected reduced growth < full growth: full={totals['full']} reduced={totals['reduced']}"
        )

        # 4. Real CLI compile diagnostic inside a package fails cleanly.
        diag_root = root / "diag"
        diag_root.mkdir()
        diag_vendor, diag_consumer = _build_diamond_fixture(diag_root, fan_out=2, cross_links=0)
        (diag_consumer / "src" / "core" / "leaf.fab").write_text(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base(signed x) → signed {\n    return \"not-an-int\"\n}\n",
            encoding="utf-8",
        )
        diag_home = diag_root / "home"
        diag_bin = diag_home / ".faber" / "emitters"
        diag_bin.mkdir(parents=True)
        os.symlink(plugin_abs, diag_bin / "faber-emit-wasm")
        diag_env = os.environ.copy()
        diag_env["HOME"] = str(diag_home)
        r_diag = subprocess.run(
            [FABER, "emit", "--target", "wasm", "--library-home", str(diag_vendor), str(diag_consumer)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=diag_env,
        )
        assert r_diag.returncode != 0, "compile error in package must fail"
        assert "error[" in r_diag.stderr, r_diag.stderr

        # 5. Real CLI schema mismatch fails closed even with package_omit_local_providers: true.
        bad_home = root / "bad_schema_home"
        bad_bin = bad_home / ".faber" / "emitters"
        bad_bin.mkdir(parents=True)
        bad_caps = bad_home / "caps.json"
        bad_caps.write_text(
            json.dumps(
                {
                    "protocol_version": 1,
                    "target": "wasm",
                    "output_extension": "wasm",
                    "supports_package": True,
                    "supports_build": True,
                    "package_omit_local_providers": True,
                    "input_tiers": ["hir"],
                    "schema_versions": {"hir": 999},
                }
            ),
            encoding="utf-8",
        )
        invoked_flag = bad_home / "invoked"
        bad_plugin = bad_bin / "faber-emit-wasm"
        bad_plugin.write_text(
            f'#!/bin/sh\nif [ "$1" = capabilities ]; then cat "{bad_caps}"; else touch "{invoked_flag}"; fi\n',
            encoding="utf-8",
        )
        bad_plugin.chmod(bad_plugin.stat().st_mode | stat.S_IXUSR)
        bad_env = os.environ.copy()
        bad_env["HOME"] = str(bad_home)
        ok_root = root / "ok"
        ok_root.mkdir()
        good_vendor, good_consumer = _build_diamond_fixture(ok_root, fan_out=2, cross_links=0)
        r_schema = subprocess.run(
            [FABER, "emit", "--target", "wasm", "--library-home", str(good_vendor), str(good_consumer)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=bad_env,
        )
        assert r_schema.returncode != 0 and not invoked_flag.exists(), r_schema.stderr
        assert "schema version" in r_schema.stderr, r_schema.stderr

        # 6. Real CLI structured refusal fails closed without writing output.
        ref_home = root / "refusal_home"
        ref_bin = ref_home / ".faber" / "emitters"
        ref_bin.mkdir(parents=True)
        ref_caps = ref_home / "caps.json"
        ref_caps.write_text(
            json.dumps(
                {
                    "protocol_version": 1,
                    "target": "wasm",
                    "output_extension": "wasm",
                    "supports_package": True,
                    "supports_build": True,
                    "package_omit_local_providers": True,
                    "input_tiers": ["hir"],
                    "schema_versions": {"hir": 169},
                }
            ),
            encoding="utf-8",
        )
        ref_plugin = ref_bin / "faber-emit-wasm"
        ref_plugin.write_text(
            f'#!/bin/sh\nif [ "$1" = capabilities ]; then cat "{ref_caps}"; '
            'else printf \'%s\\n\' \'{"kind":"refusal","category":"unsupported","issue":"wasm_cli_refusal","target":"wasm","shape":"test","message":"cli refusal check"}\' >&2; exit 2; fi\n',
            encoding="utf-8",
        )
        ref_plugin.chmod(ref_plugin.stat().st_mode | stat.S_IXUSR)
        ref_out = ref_home / "out.wasm"
        ref_env = os.environ.copy()
        ref_env["HOME"] = str(ref_home)
        r_ref = subprocess.run(
            [
                FABER,
                "emit",
                "--target",
                "wasm",
                "--library-home",
                str(good_vendor),
                "-o",
                str(ref_out),
                str(good_consumer),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=ref_env,
        )
        assert r_ref.returncode != 0 and not ref_out.exists(), r_ref.stderr
        assert "cli refusal check" in r_ref.stderr, r_ref.stderr

        print(
            f"[PASS] CLI reduced package dispatch (#232): "
            f"full={totals['full']}B reduced={totals['reduced']}B "
            f"(growth full={full_growth}B vs reduced={reduced_growth}B)"
        )


def _run_node_answers(host_mjs: pathlib.Path, wasm_path: pathlib.Path, routes: list[str]) -> dict:
    routes_js = json.dumps(routes)
    script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_mjs.as_uri())};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const inst = instantiateFaber(bytes, {{ onDiagnostic: (l) => lines.push(l) }});
(inst.exports.incipit ?? inst.exports.main)();
const answers = {{}};
for (const r of {routes_js}) {{
  answers[r] = inst.answer(r, "0");
}}
console.log(JSON.stringify({{ lines, answers }}));
"""
    r = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if r.returncode != 0:
        raise RuntimeError(f"node answers failed ({host_mjs.name}):\n{r.stderr}\n{r.stdout}")
    return json.loads(r.stdout)


def _expect_refusal(transport_dir: pathlib.Path, expected_rc: int, expected_issue: str, label: str) -> None:
    em = subprocess.run([PLUGIN, "emit", str(transport_dir)], capture_output=True)
    assert em.returncode == expected_rc, (
        f"{label}: expected rc={expected_rc}, got rc={em.returncode}\n"
        f"{em.stderr.decode('utf-8', 'replace')}"
    )
    line = em.stderr.decode("utf-8", "replace").strip().splitlines()[-1]
    refusal = json.loads(line)
    assert refusal["kind"] == "refusal" and refusal["issue"] == expected_issue, (label, refusal)
    check_refusal_category(refusal)


def test_diamond_exported_answers_and_refusals():
    """Verify exported @ answer parity, distinct same-name modules, fallback, and explicit refusals (#230)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        vendor_home, consumer_dir = _build_diamond_fixture(root, fan_out=2, cross_links=0)
        expected_out = f"{_expected_diamond_checksum(fan_out=2, cross_links=0)}\n"

        # Add [routes] + @ answer handlers across local modules (including distinct same-name modules)
        (consumer_dir / "faber.toml").write_text(
            '[package]\nname = "shared-import-diamond"\nversion = "0.1.0"\nedition = "balbus"\n\n'
            '[routes]\ndia = "@demo/dia"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
            '[paths.templates]\ncore = "src/core"\nalt = "src/alt"\nmid = "src/mid"\n\n'
            '[locale]\nlocale = "en"\n',
            encoding="utf-8",
        )
        for rel in ["src/main.fab", "src/mid/branch_0/node.fab", "src/mid/branch_1/node.fab"]:
            p = consumer_dir / rel
            txt = p.read_text(encoding="utf-8")
            txt = txt.replace(
                '+++ toml\nlocale = "en"\n\n+++ faber\n',
                '+++ toml\nlocale = "en"\n\n[routes]\ndia = "@demo/dia"\n\n+++ faber\n',
                1,
            )
            p.write_text(txt, encoding="utf-8")
        main_p = consumer_dir / "src" / "main.fab"
        main_p.write_text(
            main_p.read_text(encoding="utf-8")
            + "\n@ answer 'dia:core_util'\nfn ans_core_util(signed x) → signed {\n    return core_util.code() + x\n}\n"
            + "\n@ answer 'dia:alt_util'\nfn ans_alt_util(signed x) → signed {\n    return alt_util.code() + x\n}\n",
            encoding="utf-8",
        )
        for branch in range(2):
            np = consumer_dir / "src" / "mid" / f"branch_{branch}" / "node.fab"
            extra = (
                f"\n@ answer 'dia:branch_{branch}'\n"
                f"fn ans_branch_{branch}(signed x) → signed {{\n    return eval() + x\n}}\n"
            )
            if branch == 0:
                extra += (
                    "\n@ answer 'dia:leaf_sel'\n"
                    "fn ans_leaf_sel(signed x) → signed {\n    return leaf_sel() + x\n}\n"
                )
            np.write_text(np.read_text(encoding="utf-8") + extra, encoding="utf-8")

        full_dir = root / "full"
        pkg = _capture_package_transport(vendor_home, consumer_dir, full_dir)
        reduced_local_dir = root / "reduced_local"
        shutil.copytree(full_dir, reduced_local_dir)
        for m in pkg["modules"]:
            doc = m["document"]
            raw = (full_dir / doc).read_text(encoding="utf-8")
            (reduced_local_dir / doc).write_text(
                _strip_embedded_providers(raw, lambda k: ":" not in k), encoding="utf-8"
            )

        em_full = subprocess.run([PLUGIN, "emit", str(full_dir)], capture_output=True)
        assert em_full.returncode == 0, em_full.stderr.decode("utf-8", "replace")
        em_local = subprocess.run([PLUGIN, "emit", str(reduced_local_dir)], capture_output=True)
        assert em_local.returncode == 0, em_local.stderr.decode("utf-8", "replace")
        assert em_local.stdout == em_full.stdout, (
            f"answers diamond bytes diverged: full={len(em_full.stdout)}B local={len(em_local.stdout)}B"
        )

        full_wasm = root / "ans_full.wasm"
        local_wasm = root / "ans_local.wasm"
        full_wasm.write_bytes(em_full.stdout)
        local_wasm.write_bytes(em_local.stdout)

        expected_answers = {
            "dia:core_util": str(201 + 11),
            "dia:alt_util": str(307 + 11 + 7001),
            "dia:leaf_sel": "13",
            "dia:branch_0": str(1000 + 11 + 13 + 212 + 7319 + 511 + 7001),
            "dia:branch_1": str(1017 + 12 + 13 + 212 + 7319 + 524 + 7001),
        }
        assert expected_answers["dia:core_util"] != expected_answers["dia:alt_util"]
        assert expected_answers["dia:branch_0"] != expected_answers["dia:branch_1"]
        route_names = list(expected_answers.keys())
        for label, wpath in [("full", full_wasm), ("reduced_local", local_wasm)]:
            for host_name in ["host.mjs", "browser.mjs"]:
                res = _run_node_answers(RUNTIME_DIR / host_name, wpath, route_names)
                assert res["lines"] == [expected_out.strip()], (label, host_name, res)
                assert res["answers"] == expected_answers, (label, host_name, res, expected_answers)

        def mutate_pkg(name: str, base_dir: pathlib.Path, fn) -> pathlib.Path:
            d = root / name
            shutil.copytree(base_dir, d)
            meta = json.loads((d / "package.json").read_text(encoding="utf-8"))
            fn(meta)
            (d / "package.json").write_text(json.dumps(meta), encoding="utf-8")
            return d

        # Missing local target (no provider)
        def set_missing_sel(meta):
            for m in meta["modules"]:
                if m["source"] == "src/mid/branch_0/node.fab":
                    for e in m["imports"]:
                        if e["binding"] == "§core/leaf":
                            e["source"] = "src/core/missing.fab"

        _expect_refusal(
            mutate_pkg("missing_local_reduced", reduced_local_dir, set_missing_sel),
            2,
            "wasm_missing_import",
            "missing local target (reduced_local)",
        )
        # Missing local target must refuse even if an embedded provider exists
        _expect_refusal(
            mutate_pkg("missing_local_full", full_dir, set_missing_sel),
            2,
            "wasm_missing_import",
            "missing local target (full with embedded provider)",
        )

        # Ambiguous namespace local_edges
        def add_ambig_ns(meta):
            for m in meta["modules"]:
                if m["source"] == "src/mid/branch_0/node.fab":
                    m["imports"].append({"binding": "core_leaf", "source": "src/alt/util.fab"})

        _expect_refusal(
            mutate_pkg("ambig_ns", reduced_local_dir, add_ambig_ns),
            2,
            "wasm_ambiguous_import",
            "ambiguous namespace local_edges",
        )

        # Ambiguous selective local_edges
        def add_ambig_sel(meta):
            for m in meta["modules"]:
                if m["source"] == "src/mid/branch_0/node.fab":
                    m["imports"].append({"binding": "§core/leaf", "source": "src/alt/util.fab"})

        _expect_refusal(
            mutate_pkg("ambig_sel", reduced_local_dir, add_ambig_sel),
            2,
            "wasm_ambiguous_import",
            "ambiguous selective local_edges",
        )

        # Duplicate package module key (normalized collision)
        def add_dup_unit(meta):
            leaf = next(m for m in meta["modules"] if m["source"] == "src/core/leaf.fab")
            dup = dict(leaf)
            dup["source"] = "src/core/leaf"
            meta["modules"].append(dup)

        _expect_refusal(
            mutate_pkg("dup_unit", reduced_local_dir, add_dup_unit),
            2,
            "wasm_ambiguous_unit",
            "duplicate package module key",
        )

        # Split-brain: dropping only the selective edge while keeping core_leaf -> src/core/leaf.fab
        # makes `§core/leaf` resolve to both the package unit and the embedded provider, so refuse.
        def drop_only_sel_edge(meta):
            for m in meta["modules"]:
                if m["source"] == "src/mid/branch_0/node.fab":
                    m["imports"] = [e for e in m["imports"] if e["binding"] != "§core/leaf"]

        _expect_refusal(
            mutate_pkg("split_brain_fallback", full_dir, drop_only_sel_edge),
            2,
            "wasm_ambiguous_import",
            "split-brain selective fallback vs namespace local_edge",
        )

        # Valid existing embedded provider fallback when no local_edge remains for `§core/leaf` in node.fab
        def drop_all_leaf_edges(meta):
            for m in meta["modules"]:
                if m["source"] == "src/mid/branch_0/node.fab":
                    m["imports"] = [
                        e for e in m["imports"] if e["binding"] not in ("§core/leaf", "core_leaf")
                    ]

        fallback_dir = mutate_pkg("provider_fallback", full_dir, drop_all_leaf_edges)
        em_fb = subprocess.run([PLUGIN, "emit", str(fallback_dir)], capture_output=True)
        assert em_fb.returncode == 0, em_fb.stderr.decode("utf-8", "replace")
        fb_wasm = root / "fallback.wasm"
        fb_wasm.write_bytes(em_fb.stdout)
        for host_name in ["host.mjs", "browser.mjs"]:
            res = _run_node_answers(RUNTIME_DIR / host_name, fb_wasm, route_names)
            assert res["lines"] == [expected_out.strip()], (host_name, res)
            assert res["answers"] == expected_answers, (host_name, res)

        # Malformed import edge row in package.json
        def corrupt_edge(meta):
            meta["modules"][0]["imports"].append({"binding": "bad", "source": 123})

        _expect_refusal(
            mutate_pkg("corrupt_edge", reduced_local_dir, corrupt_edge),
            65,
            "wasm_package_error",
            "malformed import edge in package.json",
        )

        print(
            f"[PASS] diamond exported answers + refusals (#230): "
            f"{len(em_full.stdout)}B exact match full==reduced_local, 5 routes, 6 refusals, 1 provider fallback"
        )


def test_multifile_sibling_class_export():
    """Verify multi-file sibling @ public class exports imported both by namespace and selectively (#149)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "schema.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            "@ public\nclass Item {\n    let string name\n}\n\n"
            "@ public\nfn make_item(string n) → Item {\n"
            "    return Item { name ← n }\n}\n",
            encoding="utf-8",
        )
        (root / "worker.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            'import from "./schema" let schema\n'
            'import from "./schema" let { Item }\n\n'
            "@ public\nfn run() → string {\n"
            '    let Item it ← schema.make_item("alpha")\n'
            "    return it.name\n}\n",
            encoding="utf-8",
        )
        (root / "main.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            'import from "norma:console"\n'
            'import from "./worker" let worker\n\n'
            "main {\n"
            '    let string got ← worker.run()\n'
            '    assert got ≡ "alpha"\n'
            '    console.write_line("got=§"(got))\n}\n',
            encoding="utf-8",
        )
        main_fab = root / "main.fab"
        ref = subprocess.run(
            [FABER, "run", str(main_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        hir = subprocess.run([FABER, "emit", "--target", "hir", str(main_fab)], capture_output=True)
        if hir.returncode != 0:
            raise RuntimeError(f"multifile HIR emit failed: rc={hir.returncode}\n{hir.stderr.decode()}")
        em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
        if em.returncode != 0:
            raise RuntimeError(f"multifile wasm emit failed: rc={em.returncode}\n{em.stderr.decode()}")
        assert em.stdout[:8] == b"\x00asm\x01\x00\x00\x00", "bad wasm header for multifile sibling class"
        wasm_path = root / "multifile.wasm"
        wasm_path.write_bytes(em.stdout)
        for host_name in ["host.mjs", "browser.mjs"]:
            out = run_node_wasm(RUNTIME_DIR / host_name, wasm_path)
            assert out == ref.stdout, f"multifile {host_name} mismatch:\nGOT:\n{out!r}\nEXP:\n{ref.stdout!r}"
        print(f"[PASS] multifile sibling class export (#149): {len(em.stdout)}B .wasm (host.mjs & browser.mjs)")


def _measure_command_rss_mb(cmd: list[str]) -> tuple[subprocess.CompletedProcess, float | None]:
    """Run cmd and return (CompletedProcess, peak RSS in MiB) on macOS/Linux."""
    import re

    time_bin = pathlib.Path("/usr/bin/time")
    if time_bin.exists() and sys.platform == "darwin":
        r = subprocess.run([str(time_bin), "-l", *cmd], capture_output=True)
        m = re.search(r"(\d+)\s+maximum resident set size", r.stderr.decode("utf-8", "replace"))
        return r, (int(m.group(1)) / (1024 * 1024) if m else None)
    if time_bin.exists() and sys.platform.startswith("linux"):
        r = subprocess.run([str(time_bin), "-v", *cmd], capture_output=True)
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", r.stderr.decode("utf-8", "replace"))
        return r, (int(m.group(1)) / 1024.0 if m else None)
    return subprocess.run(cmd, capture_output=True), None


def test_rss_budget_multifile():
    """Verify multi-file HIR emission stays within a bounded peak RSS budget (#150)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "common.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            "@ public\nclass Item {\n    let signed id\n    mut string label\n    let f64 score\n}\n"
            "@ public\nfn make_item(signed id, string label, f64 score) → Item {\n"
            "    return Item { id ← id, label ← label, score ← score }\n}\n",
            encoding="utf-8",
        )
        num_mods = 6
        fns_per_mod = 30
        for m in range(num_mods):
            lines = [
                "+++ toml",
                'locale = "en"',
                "",
                "+++ faber",
                'import from "./common" let common',
                'import from "./common" let { Item }',
            ]
            for f in range(fns_per_mod):
                lines.append(f"@ public\nfn compute_{m}_{f}(signed x, string tag) → signed {{")
                lines.append(
                    f'    let Item r ← common.make_item(x + {f}, tag + ":{m}:{f}", (x ↦ f64) * 1.5)'
                )
                lines.append("    mut signed acc ← r.id")
                lines.append("    for range 0 ‥ 4 let i {")
                lines.append(
                    "        if (acc + i) % 2 ≡ 0 { acc ← acc + i * 3 + r.label.length() } else { acc ← acc + i + 1 }"
                )
                lines.append("    }")
                lines.append("    return acc\n}")
            (root / f"mod{m}.fab").write_text("\n".join(lines) + "\n", encoding="utf-8")
        main_lines = ["+++ toml", 'locale = "en"', "", "+++ faber", 'import from "norma:console"']
        for m in range(num_mods):
            main_lines.append(f'import from "./mod{m}" let m{m}')
        main_lines.append("main {\n    mut signed total ← 0")
        for m in range(num_mods):
            for f in range(fns_per_mod):
                main_lines.append(f'    total ← total + m{m}.compute_{m}_{f}({m + f}, "k{m}")')
        main_lines.append('    console.write_line("total=§"(total))\n}')
        main_fab = root / "main.fab"
        main_fab.write_text("\n".join(main_lines) + "\n", encoding="utf-8")

        hir_path = root / "main.hir"
        hir = subprocess.run(
            [FABER, "emit", "--target", "hir", str(main_fab), "-o", str(hir_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if hir.returncode != 0:
            raise RuntimeError(f"RSS fixture HIR emit failed: rc={hir.returncode}\n{hir.stderr}")

        em, rss_mb = _measure_command_rss_mb([PLUGIN, "emit", str(hir_path)])
        if em.returncode != 0:
            raise RuntimeError(
                f"RSS fixture wasm emit failed: rc={em.returncode}\n{em.stderr.decode('utf-8', 'replace')}"
            )
        assert em.stdout[:8] == b"\x00asm\x01\x00\x00\x00", "bad wasm header for RSS multifile fixture"
        hir_mb = hir_path.stat().st_size / (1024 * 1024)
        budget_mb = 512.0
        if rss_mb is not None:
            assert rss_mb < budget_mb, (
                f"faber-emit-wasm peak RSS {rss_mb:.1f} MiB exceeded {budget_mb:.0f} MiB budget "
                f"on {hir_mb:.1f} MiB HIR"
            )
            print(
                f"[PASS] multifile RSS budget (#150): {hir_mb:.1f} MiB HIR -> "
                f"{len(em.stdout)}B .wasm in {rss_mb:.1f} MiB peak RSS (budget < {budget_mb:.0f} MiB)"
            )
        else:
            print(f"[PASS] multifile RSS fixture (#150): {hir_mb:.1f} MiB HIR -> {len(em.stdout)}B .wasm")


# Host rows intentionally never admitted by emit (device/memory specialized).
HOST_ONLY_ALLOWLIST = {
    "__faber_rt_v1_f64_slice_write",
}


def _corpus_expected_stdout(fab_path: pathlib.Path) -> str:
    text = fab_path.read_text(encoding="utf-8")
    marker = "+++ text stdout\n"
    idx = text.find(marker)
    assert idx >= 0, f"missing +++ text stdout section in {fab_path}"
    body = text[idx + len(marker):]
    next_sec = body.find("\n+++ ")
    if next_sec >= 0:
        body = body[:next_sec + 1]
    return body


def test_json_genus_corpus():
    """Verify all 12 runtime corpus/behavior/json-genus cases on host.mjs & browser.mjs."""
    corpus_dir = WASM_DIR.parent.parent / "corpus" / "behavior" / "json-genus"
    cases = [
        ("backslash-wire-key-keeps-one-backslash", "native"),
        ("collection-field-conversion", "corpus"),
        ("genus-instant-field-renders-as-wire-text", "native"),
        ("json-genus-wire-key-ignores-non-json-annotation-nomen", "native"),
        ("json-to-genus-rejects-missing-required-primitive-fields", "trap"),
        ("nested-genus-fields-decode-through-aliases-options-and-sponte", "native"),
        ("nullable-collection-slots", "corpus"),
        ("primitive-kind-failures-propagate-through-nested-records", "native"),
        ("valor-to-genus-fills-missing-primitives-with-natural-defaults", "native"),
        ("wire-keys-with-quote-brace-and-breakout-text-decode", "native"),
        ("wire-keys-with-quote-brace-and-breakout-text-encode", "native"),
        ("wire-keys-with-quote-brace-and-breakout-text-stringify", "native"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for case_name, mode in cases:
            fabs = sorted((corpus_dir / case_name).glob("*.fab"))
            assert len(fabs) == 1, f"expected 1 .fab in {case_name}, found {fabs}"
            fab = fabs[0]

            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            if em.returncode != 0:
                raise RuntimeError(f"emit failed for {case_name}: rc={em.returncode}\n{em.stderr.decode()}")

            wasm_bytes = em.stdout
            assert wasm_bytes[:8] == b"\x00asm\x01\x00\x00\x00", f"bad wasm header for {case_name}"
            wasm_path = tmp_dir / f"{case_name}.wasm"
            wasm_path.write_bytes(wasm_bytes)

            if mode == "trap":
                ref = subprocess.run([FABER, "run", str(fab)], capture_output=True, text=True, encoding="utf-8")
                assert ref.returncode != 0, f"expected native nonzero exit for {case_name}"
                assert "value to record conversion failed" in ref.stderr, ref.stderr
                for runner in ("host.mjs", "browser.mjs"):
                    r = subprocess.run(
                        [
                            "node",
                            "--input-type=module",
                            "-e",
                            (
                                f"import {{ instantiateFaber }} from {json.dumps(str(RUNTIME_DIR / runner))};\n"
                                f"import fs from 'node:fs';\n"
                                f"const inst = instantiateFaber(fs.readFileSync({json.dumps(str(wasm_path))}), {{ onDiagnostic: () => {{}} }});\n"
                                f"(inst.exports.incipit ?? inst.exports.main)();\n"
                            ),
                        ],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                    )
                    assert r.returncode != 0, f"expected nonzero exit on {runner} for {case_name}"
                    assert "value to record conversion failed" in r.stderr, (runner, r.stderr)
                print(f"[PASS] json-genus/{case_name} -> trap parity on host.mjs & browser.mjs")
                continue

            if mode == "native":
                ref = subprocess.run(
                    [FABER, "run", str(fab)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=True,
                )
                expected = ref.stdout
            else:
                expected = _corpus_expected_stdout(fab)

            out_host = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_path)
            out_browser = run_node_wasm(RUNTIME_DIR / "browser.mjs", wasm_path)
            assert out_host == expected, f"{case_name} host.mjs mismatch:\nGOT:\n{out_host!r}\nEXP:\n{expected!r}"
            assert out_browser == expected, f"{case_name} browser.mjs mismatch:\nGOT:\n{out_browser!r}\nEXP:\n{expected!r}"
            print(f"[PASS] json-genus/{case_name} -> {len(wasm_bytes)}B .wasm ({mode} parity on host.mjs & browser.mjs)")


def test_extra_types_corpus():
    """Verify #284 corpus parity for tuples, complex, queue/stack, and heap."""
    corpus_root = WASM_DIR.parent.parent / "corpus"
    cases = [
        ("reference/keyword/iuncta/labeled-elements.fab", "native"),
        ("behavior/tuple-display/a-tuple-prints-with-typed-elements/main.fab", "expected"),
        ("reference/type/complex/complex.fab", "native"),
        ("reference/concept/queue-stack/conversio-from-list.fab", "native"),
        ("behavior/queue-stack/queue-iteration-is-fifo-and-stack-iteration-is-top-first-lifo/main.fab", "native"),
        ("behavior/queue-stack/queue-stack-elementwise-uses-live-window-kind-and-both-broadcast-directions/main.fab", "native"),
        ("behavior/heap/priority/main.fab", "expected"),
        ("behavior/heap/overflow/main.fab", "expected"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for rel_path, mode in cases:
            fab = corpus_root / rel_path
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            if mode == "refuse_decimal":
                assert em.returncode == 2, f"expected exit 2 for {rel_path}, got {em.returncode}"
                refusal = json.loads(em.stderr.decode().strip().splitlines()[-1])
                assert refusal["kind"] == "refusal", (rel_path, refusal)
                assert refusal["target"] == "wasm", (rel_path, refusal)
                assert refusal["issue"] == "wasm_unsupported_type_not_yet", (rel_path, refusal)
                assert refusal["category"] == "not_yet", (rel_path, refusal)
                check_refusal_category(refusal)
                print(
                    f"[PASS] extra-types/{rel_path} refused cleanly "
                    f"(exit 2, issue={refusal['issue']}, category={refusal['category']})"
                )
                continue
            if em.returncode != 0:
                raise RuntimeError(f"emit failed for {rel_path}: rc={em.returncode}\n{em.stderr.decode()}")

            wasm_bytes = em.stdout
            assert wasm_bytes[:8] == b"\x00asm\x01\x00\x00\x00", f"bad wasm header for {rel_path}"
            wasm_path = tmp_dir / f"{pathlib.Path(rel_path).parent.name}_{fab.stem}.wasm"
            wasm_path.write_bytes(wasm_bytes)

            if mode == "native":
                ref = subprocess.run(
                    [FABER, "run", str(fab)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=True,
                )
                expected = ref.stdout
            else:
                expected = _corpus_expected_stdout(fab)

            out_host = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_path)
            out_browser = run_node_wasm(RUNTIME_DIR / "browser.mjs", wasm_path)
            assert out_host == expected, f"{rel_path} host.mjs mismatch:\nGOT:\n{out_host!r}\nEXP:\n{expected!r}"
            assert out_browser == expected, f"{rel_path} browser.mjs mismatch:\nGOT:\n{out_browser!r}\nEXP:\n{expected!r}"
            print(f"[PASS] extra-types/{rel_path} -> {len(wasm_bytes)}B .wasm ({mode} parity on host.mjs & browser.mjs)")


def test_regex_replace_failable_closure():
    """Verify emit_replace_loop emits post-failable unwinding for throwing closures (#574).

    `radix-semantic` currently types `regex.replace` callbacks as infallible
    (`simple_callback_sig`), so we emit HIR from a valid program calling a
    failable helper under `⊥ ""`, patch the closure signature/body to propagate
    the error directly, and assert both hosts unwind to `catch`.
    """
    import re

    def find_matching_paren(s: str, open_idx: int) -> int:
        depth = 0
        in_str = False
        esc = False
        for idx in range(open_idx, len(s)):
            ch = s[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return idx
        raise AssertionError("unmatched '(' in HIR")

    def top_level_children(s: str, start: int, end: int) -> list[tuple[int, int]]:
        kids: list[tuple[int, int]] = []
        idx = start
        while idx < end:
            while idx < end and s[idx].isspace():
                idx += 1
            if idx >= end:
                break
            if s[idx] == "(":
                close_idx = find_matching_paren(s, idx)
                kids.append((idx, close_idx + 1))
                idx = close_idx + 1
            elif s[idx] == '"':
                close_idx = idx + 1
                while close_idx < end:
                    if s[close_idx] == "\\":
                        close_idx += 2
                    elif s[close_idx] == '"':
                        close_idx += 1
                        break
                    else:
                        close_idx += 1
                kids.append((idx, close_idx))
                idx = close_idx
            else:
                close_idx = idx
                while close_idx < end and not s[close_idx].isspace() and s[close_idx] not in "()":
                    close_idx += 1
                kids.append((idx, close_idx))
                idx = close_idx
        return kids

    src = """import from "norma:console"
fn maybe_boom(string s) → string ⇥ string {
    if s ≡ "cd" {
        throw "replace-boom"
    }
    return s
}
main {
    let regex w ← "[a-z]+" ↦ regex
    do {
        let string dummy ← maybe_boom("ok")
        let string s ← w.replace("ab cd", fn (_ m) → string ∴ maybe_boom(m.text()) ⊥ "")
        console.out ⇇ "ok: § §\\n"(dummy, s)
    } catch err {
        console.out ⇇ "caught: §\\n"(err)
    }
}
"""
    with tempfile.TemporaryDirectory() as td:
        fab = pathlib.Path(td) / "failable_replace.fab"
        fab.write_text(src, encoding="utf-8")
        hir = subprocess.run(
            [FABER, "emit", "--target", "hir", str(fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout

        fn_re = re.compile(
            r"(\(\s*func\s+\(\s*type-params\s*\)\s+\(\s*params\s+\(\s*param-type\s+\d+\s+owned\s+#false\s+#false\s*\)\s*\)\s+)(\d+)(\s+)#nil(\s+#false\s+#false\s+#true\s+#false)"
        )
        m = fn_re.search(hir)
        assert m is not None, "closure func type not found in HIR"
        str_ty = m.group(2)
        hir = hir[:m.start()] + m.group(1) + str_ty + m.group(3) + str_ty + m.group(4) + hir[m.end():]

        cm = re.search(r"\(\s*closure\s+\(\s*parameters\b", hir)
        assert cm is not None, "closure node not found in HIR"
        c_end = find_matching_paren(hir, cm.start())
        ckids = top_level_children(hir, cm.start() + 1, c_end)
        err_s, err_e = ckids[3]
        assert hir[err_s:err_e] == "#nil", hir[err_s:err_e]
        body_s, body_e = ckids[4]
        bkids = top_level_children(hir, body_s + 1, body_e - 1)
        cd_s, cd_e = bkids[4]
        cdkids = top_level_children(hir, cd_s + 1, cd_e - 1)
        assert hir[cdkids[0][0]:cdkids[0][1]] == "call-default"
        bl_s, bl_e = cdkids[1]
        blkids = top_level_children(hir, bl_s + 1, bl_e - 1)
        inner_expr = hir[blkids[2][0]:blkids[2][1]]
        hir = hir[:body_s] + inner_expr + hir[body_e:]
        hir = hir[:err_s] + str_ty + hir[err_e:]

        em = subprocess.run([PLUGIN, "emit", "-"], input=hir.encode("utf-8"), capture_output=True)
        if em.returncode != 0:
            raise RuntimeError(f"emit failed for failable_replace: rc={em.returncode}\n{em.stderr.decode()}")
        wasm_path = pathlib.Path(td) / "failable_replace.wasm"
        wasm_path.write_bytes(em.stdout)
        expected = "caught: replace-boom\n"
        out_host = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_path)
        out_browser = run_node_wasm(RUNTIME_DIR / "browser.mjs", wasm_path)
        assert out_host == expected, f"failable_replace host.mjs mismatch: got {out_host!r}, exp {expected!r}"
        assert out_browser == expected, f"failable_replace browser.mjs mismatch: got {out_browser!r}, exp {expected!r}"
        print(f"[PASS] failable regex.replace closure (#574) -> {len(em.stdout)}B .wasm (host.mjs & browser.mjs)")


def test_copy_heap_and_text_store_read():
    """Verify heap copy semantics (kind/order/cap) and invalid createTextStore.read handles (#575)."""
    heap_src = """+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn overflow_h(heap<signed, size 2> h0) → void ⇥ string {
    mut heap<signed, size 2> h ← copy h0
    h.push(2)
    h.push(3)
}

main {
    mut heap<signed, via desc> h ← empty
    h.push(1)
    h.push(5)
    mut heap<signed, via desc> h2 ← copy h
    h2.push(9)
    console.out ⇇ "heap: § § | § §\\n"(h.length(), h.pop(), h2.length(), h2.pop())

    mut heap<signed, size 2> bh ← empty
    bh.push(1)

    do {
        overflow_h(bh)
    }
    catch err {
        console.out ⇇ "hcap: §\\n"(err)
    }

    console.out ⇇ "bh_len: §\\n"(bh.length())
}
"""
    expected = "heap: 2 5 | 3 9\nhcap: bounded collection push at capacity\nbh_len: 1\n"
    with tempfile.TemporaryDirectory() as td:
        fab = pathlib.Path(td) / "copy_heap.fab"
        fab.write_text(heap_src, encoding="utf-8")
        hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
        em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
        if em.returncode != 0:
            raise RuntimeError(f"emit failed for copy_heap: rc={em.returncode}\n{em.stderr.decode()}")
        wasm_path = pathlib.Path(td) / "copy_heap.wasm"
        wasm_path.write_bytes(em.stdout)
        out_host = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_path)
        out_browser = run_node_wasm(RUNTIME_DIR / "browser.mjs", wasm_path)
        assert out_host == expected, f"copy_heap host.mjs mismatch: got {out_host!r}, exp {expected!r}"
        assert out_browser == expected, f"copy_heap browser.mjs mismatch: got {out_browser!r}, exp {expected!r}"
        print(f"[PASS] heap copy (order/cap/independence) (#575) -> {len(em.stdout)}B .wasm (host.mjs & browser.mjs)")

    js_check = f"""
import assert from "node:assert/strict";
import {{ buildFaberHost }} from {json.dumps((RUNTIME_DIR / "core.mjs").as_uri())};
const host = buildFaberHost({{}});
// Invalid handles must return "" rather than throwing ReferenceError in createTextStore.read.
for (const bad of [-1, 1, 999999]) {{
  assert.equal(host.texts.read(bad), "", `texts.read(${{bad}})`);
}}
assert.equal(host.texts.read(0), "");
const id = host.texts.intern("hello");
assert.equal(host.texts.read(id), "hello");
assert.equal(host.texts.read(id + 1), "");
// Verify __faber_rt_v1_collection_copy preserves metadata and handles 0 via a minimal wasm wrapper.
const enc = (s) => [s.length, ...Buffer.from(s)];
const sec = (t, b) => [t, b.length, ...b];
const wasm = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...sec(1, [1, 0x60, 1, 0x7f, 1, 0x7f]),
  ...sec(2, [1, ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_collection_copy"), 0x00, 0x00]),
  ...sec(7, [1, ...enc("copy"), 0x00, 0x00]),
]);
const inst = host.instantiate(wasm);
const copy = (inst.exports ?? inst.instance.exports).copy;
assert.equal(copy(0), 0);
const arrH = host.handles.alloc({{ kind: "array", elemKind: 1, items: [1n, 2n] }});
const arrC = copy(arrH);
assert.notEqual(arrC, arrH);
assert.deepEqual(host.handles.get(arrC), {{ kind: "array", elemKind: 1, items: [1n, 2n] }});
const mapH = host.handles.alloc({{ kind: "map", keyKind: 4, valKind: 1, entries: new Map([[1, 10n]]) }});
const mapC = copy(mapH);
assert.notEqual(mapC, mapH);
assert.equal(host.handles.get(mapC).kind, "map");
assert.equal(host.handles.get(mapC).keyKind, 4);
assert.equal(host.handles.get(mapC).valKind, 1);
assert.deepEqual(Array.from(host.handles.get(mapC).entries), [[1, 10n]]);
const setH = host.handles.alloc({{ kind: "set", elemKind: 4, items: new Set([1, 2]) }});
const setC = copy(setH);
assert.notEqual(setC, setH);
assert.equal(host.handles.get(setC).kind, "set");
assert.equal(host.handles.get(setC).elemKind, 4);
assert.deepEqual(Array.from(host.handles.get(setC).items), [1, 2]);
const stH = host.handles.alloc({{ kind: "struct", genusId: 7, fields: [3n, arrH], fieldKinds: "ih" }});
const stC = copy(stH);
assert.notEqual(stC, stH);
const stObj = host.handles.get(stC);
assert.equal(stObj.kind, "struct");
assert.equal(stObj.genusId, 7);
assert.equal(stObj.fieldKinds, "ih");
assert.notEqual(stObj.fields[1], arrH);
const qH = host.handles.alloc({{ kind: "queue", elemKind: 1, cap: 4, items: [1n] }});
const qC = copy(qH);
assert.deepEqual(host.handles.get(qC), {{ kind: "queue", elemKind: 1, cap: 4, items: [1n] }});
const sH = host.handles.alloc({{ kind: "stack", elemKind: 2, cap: 3, items: [1.5] }});
const sC = copy(sH);
assert.deepEqual(host.handles.get(sC), {{ kind: "stack", elemKind: 2, cap: 3, items: [1.5] }});
const hH = host.handles.alloc({{ kind: "heap", elemKind: 1, cmpKind: 0, cap: 5, desc: true, items: [9n, 3n] }});
const hC = copy(hH);
assert.deepEqual(host.handles.get(hC), {{ kind: "heap", elemKind: 1, cmpKind: 0, cap: 5, desc: true, items: [9n, 3n] }});
console.log("ok");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js_check], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "ok", f"text_store_read check failed: {res.stdout!r} {res.stderr!r}"
    print("[PASS] createTextStore.read invalid handles & collection_copy metadata (#575)")


def test_json_struct_map_and_option_some_null():
    """Verify JSON-decoded struct fieldKinds, map keyKind, and Some(Value::Null) (#577)."""
    fab_src = """+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "norma:json"

@ json
class Inner {
    let signed code
}

@ json
class Item {
    let signed id
    let f64 score
    let bool ok
    let string label
    let Inner inner
}

main {
    let signed ∪ none n1 ← null
    let signed ∪ none n2 ← null
    console.out ⇇ "nulls: § §\\n"(n1 ⊨ none, n2 ⊨ none)

    let value v_null ← null
    let value ∪ none ov_null ← v_null
    let value ∪ none ov_abs ← null
    console.out ⇇ "val_null: § § §\\n"(ov_null ⊨ none, ov_null ⊭ none, ov_null ≡ ov_abs)

    let json doc1 ← json.parse(«{"id":1,"score":1.5,"ok":true,"label":"a","inner":{"code":7}}») ⊥ {}
    let json doc1_copy ← json.parse(«{"id":1,"score":1.5,"ok":true,"label":"a","inner":{"code":7}}») ⊥ {}
    let json doc2 ← json.parse(«{"id":2,"score":1.5,"ok":true,"label":"a","inner":{"code":7}}») ⊥ {}
    let json doc_score ← json.parse(«{"id":1,"score":2.5,"ok":true,"label":"a","inner":{"code":7}}») ⊥ {}
    let json doc_bool ← json.parse(«{"id":1,"score":1.5,"ok":false,"label":"a","inner":{"code":7}}») ⊥ {}
    let json doc_label ← json.parse(«{"id":1,"score":1.5,"ok":true,"label":"b","inner":{"code":7}}») ⊥ {}
    let json doc_inner ← json.parse(«{"id":1,"score":1.5,"ok":true,"label":"a","inner":{"code":8}}») ⊥ {}

    let Item fallback ← Item { id ← -1, score ← 0.0, ok ← false, label ← "", inner ← Inner { code ← -1 } }
    let Item a ← doc1 ↦ Item ⊥ fallback
    let Item b ← doc1_copy ↦ Item ⊥ fallback
    let Item c ← doc2 ↦ Item ⊥ fallback
    let Item d_score ← doc_score ↦ Item ⊥ fallback
    let Item d_bool ← doc_bool ↦ Item ⊥ fallback
    let Item d_label ← doc_label ↦ Item ⊥ fallback
    let Item d_inner ← doc_inner ↦ Item ⊥ fallback
    let Item lit_same ← Item { id ← 1, score ← 1.5, ok ← true, label ← "a", inner ← Inner { code ← 7 } }

    console.out ⇇ "eq_same: §\\n"(a ≡ b)
    console.out ⇇ "eq_lit: §\\n"(a ≡ lit_same)
    console.out ⇇ "eq_diff_id: §\\n"(a ≡ c)
    console.out ⇇ "eq_diff_score: §\\n"(a ≡ d_score)
    console.out ⇇ "eq_diff_bool: §\\n"(a ≡ d_bool)
    console.out ⇇ "eq_diff_label: §\\n"(a ≡ d_label)
    console.out ⇇ "eq_diff_inner: §\\n"(a ≡ d_inner)

    let json mdoc ← json.parse(«{"zeta":3,"alpha":1,"middle":2}») ⊥ {}
    let map<string, signed> m ← mdoc ↦ map<string, signed> ⊥ empty
    let list<string> ks ← m.keys()
    let list<signed> order ← ks.argsort()
    console.out ⇇ "keys: § § §\\n"(ks[order[0]], ks[order[1]], ks[order[2]])
}
"""
    expected = (
        "nulls: true true\n"
        "val_null: true false true\n"
        "eq_same: true\n"
        "eq_lit: true\n"
        "eq_diff_id: false\n"
        "eq_diff_score: false\n"
        "eq_diff_bool: false\n"
        "eq_diff_label: false\n"
        "eq_diff_inner: false\n"
        "keys: alpha middle zeta\n"
    )
    with tempfile.TemporaryDirectory() as td:
        fab = pathlib.Path(td) / "json_577.fab"
        fab.write_text(fab_src, encoding="utf-8")
        hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
        em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
        if em.returncode != 0:
            raise RuntimeError(f"emit failed for json_577: rc={em.returncode}\n{em.stderr.decode()}")
        wasm_path = pathlib.Path(td) / "json_577.wasm"
        wasm_path.write_bytes(em.stdout)
        out_host = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_path)
        out_browser = run_node_wasm(RUNTIME_DIR / "browser.mjs", wasm_path)
        assert out_host == expected, f"json_577 host.mjs mismatch: got {out_host!r}, exp {expected!r}"
        assert out_browser == expected, f"json_577 browser.mjs mismatch: got {out_browser!r}, exp {expected!r}"
        print(f"[PASS] JSON struct ≡ & map.keys().argsort() (#577) -> {len(em.stdout)}B .wasm (host.mjs & browser.mjs)")

    js_check = f"""
import assert from "node:assert/strict";
import {{ buildFaberHost }} from {json.dumps((RUNTIME_DIR / "core.mjs").as_uri())};
const host = buildFaberHost({{}});
const enc = (s) => [s.length, ...Buffer.from(s)];
const uleb = (n) => {{ const o = []; do {{ let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; o.push(b); }} while (n); return o; }};
const sec = (t, b) => [t, ...uleb(b.length), ...b];
const wasm = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...sec(1, [
    7,
    0x60, 0, 1, 0x7f,                   // 0: () -> i32
    0x60, 2, 0x7e, 0x7f, 1, 0x7f,       // 1: (i64, i32) -> i32
    0x60, 1, 0x7f, 1, 0x7f,             // 2: (i32) -> i32
    0x60, 1, 0x7f, 1, 0x7e,             // 3: (i32) -> i64
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,       // 4: (i32, i32) -> i32
    0x60, 3, 0x7f, 0x7f, 0x7f, 0,       // 5: (i32, i32, i32) -> ()
    0x60, 3, 0x7f, 0x7f, 0x7f, 1, 0x7e, // 6: (i32, i32, i32) -> i64
  ]),
  ...sec(2, [
    8,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_val_null"), 0x00, 0,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_option_some"), 0x00, 1,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_option_none"), 0x00, 2,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_option_is_present"), 0x00, 2,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_option_get"), 0x00, 3,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_aggregate_eq"), 0x00, 4,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_schema_register"), 0x00, 5,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_val_to_desc"), 0x00, 6,
  ]),
  ...sec(7, [
    8,
    ...enc("val_null"), 0x00, 0,
    ...enc("opt_some"), 0x00, 1,
    ...enc("opt_none"), 0x00, 2,
    ...enc("opt_present"), 0x00, 3,
    ...enc("opt_get"), 0x00, 4,
    ...enc("agg_eq"), 0x00, 5,
    ...enc("schema_reg"), 0x00, 6,
    ...enc("val_to_desc"), 0x00, 7,
  ]),
]);
const inst = host.instantiate(wasm);
const ex = inst.exports ?? inst.instance.exports;

// 1. Allocate two equal option(none) handles at slots 1 and 2 BEFORE decoding structs.
const none1 = ex.opt_none(1);
const none2 = ex.opt_none(1);
assert.equal(none1, 1);
assert.equal(none2, 2);
assert.equal(ex.agg_eq(none1, none2), 1);

// Register schema with (int, f64, bool, str, opt:int, rec:99) fields.
const nameH = host.texts.intern("Item");
const specH = host.texts.intern(
  [
    "id\\tid\\t0\\ti64",
    "score\\tscore\\t0\\tf64",
    "ok\\tok\\t0\\tbool",
    "label\\tlabel\\t0\\tstr",
    "extra\\textra\\t1\\ti64",
    "inner\\tinner\\t0\\trec:99",
  ].join("\\n")
);
const innerNameH = host.texts.intern("Inner");
const innerSpecH = host.texts.intern("code\\tcode\\t0\\ti64");
ex.schema_reg(99, innerNameH, innerSpecH);
ex.schema_reg(42, nameH, specH);

const mkDoc = (id) =>
  host.handles.alloc({{
    kind: "json",
    v: {{
      tag: "map",
      v: new Map([
        ["id", {{ tag: "int", v: BigInt(id) }}],
        ["score", {{ tag: "float", v: 1.5 }}],
        ["ok", {{ tag: "bool", v: true }}],
        ["label", {{ tag: "string", v: "a" }}],
        ["extra", {{ tag: "null" }}],
        ["inner", {{ tag: "map", v: new Map([["code", {{ tag: "int", v: 7n }}]]) }}],
      ]),
    }},
  }});

const descH = host.texts.intern("rec:42");
const st1 = Number(ex.val_to_desc(mkDoc(1), descH, 1));
const st2 = Number(ex.val_to_desc(mkDoc(2), descH, 1));
const st1Copy = Number(ex.val_to_desc(mkDoc(1), descH, 1));
assert.equal(host.handles.get(st1).fieldKinds, "ifbshh");
assert.equal(host.handles.get(st2).fieldKinds, "ifbshh");
// Without fieldKinds, id=1n and id=2n collide with none1 (slot 1) and none2 (slot 2) -> false positive!
assert.equal(ex.agg_eq(st1, st2), 0);
assert.equal(ex.agg_eq(st1, st1Copy), 1);

// 2. JSON-decoded map must have keyKind === 4 (string).
const mapDoc = host.handles.alloc({{
  kind: "json",
  v: {{
    tag: "map",
    v: new Map([
      ["zeta", {{ tag: "int", v: 3n }}],
      ["alpha", {{ tag: "int", v: 1n }}],
    ]),
  }},
}});
const mapH = Number(ex.val_to_desc(mapDoc, host.texts.intern("map:i64"), 1));
assert.equal(host.handles.get(mapH).keyKind, 4);

// 3. __faber_rt_v1_option_some collapses value(null) to none (matching clif-jit Value::Nil parity)
// while keeping non-null value payloads present.
const nullVal = ex.val_null();
const someNull = ex.opt_some(BigInt(nullVal), 3);
const noneVal = ex.opt_none(3);
assert.equal(host.handles.get(someNull).present, false);
assert.equal(ex.opt_present(someNull), 0);
assert.equal(ex.opt_present(noneVal), 0);
assert.equal(ex.agg_eq(someNull, noneVal), 1);
assert.equal(ex.agg_eq(noneVal, someNull), 1);
const nonNullVal = host.handles.alloc({{ kind: "value", v: {{ tag: "int", v: 7n }} }});
const someNonNull = ex.opt_some(BigInt(nonNullVal), 3);
assert.equal(host.handles.get(someNonNull).present, true);
assert.equal(ex.opt_present(someNonNull), 1);
assert.equal(Number(ex.opt_get(someNonNull)), nonNullVal);
assert.equal(ex.agg_eq(someNonNull, noneVal), 0);
console.log("ok");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js_check], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "ok", f"json_577 runtime check failed: {res.stdout!r} {res.stderr!r}"
    print("[PASS] struct fieldKinds slot-collision, map keyKind=4, and value(null)≡none parity (#577)")


def test_issue_576_regressions():
    """Regressions for #576: struct type-test genus_id and negative/neg-zero float-text option literals."""
    import re

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)

        # Fix 4: emit_type_test_pattern_cond must compare genus_id for distinct struct types.
        src_tt = """+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Alpha {
    let signed a
}

class Beta {
    let signed b
}

fn classify(Alpha x) → string {
    match x {
        case Alpha { return "matched" }
        case _ { return "missed" }
    }
}

main {
    let Alpha a ← Alpha { a ← 1 }
    let Beta b ← Beta { b ← 2 }
    console.write_line(«§,§»(classify(a), b.b))
}
"""
        tt_fab = tmp_dir / "tt.fab"
        tt_fab.write_text(src_tt, encoding="utf-8")
        hir_tt = subprocess.run(
            [FABER, "emit", "--target", "hir", str(tt_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        m_alpha = re.search(r'\(form\s+(\d+)\s+\(named\s+\(def\s+user\s+\d+\)\s+\(path\s+"Alpha"\)\)', hir_tt)
        m_beta = re.search(r'\(form\s+(\d+)\s+\(named\s+\(def\s+user\s+\d+\)\s+\(path\s+"Beta"\)\)', hir_tt)
        assert m_alpha and m_beta, "could not find Alpha/Beta type ids in HIR"
        alpha_ty, beta_ty = m_alpha.group(1), m_beta.group(1)

        # Same struct type matches.
        wasm_same = tmp_dir / "tt_same.wasm"
        r_same = subprocess.run([PLUGIN, "emit", "-"], input=hir_tt.encode("utf-8"), capture_output=True)
        assert r_same.returncode == 0, r_same.stderr.decode("utf-8", "replace")
        wasm_same.write_bytes(r_same.stdout)
        out_same = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_same)
        assert out_same == "matched,2\n", f"expected same-struct match, got {out_same!r}"

        # Distinct struct type MUST NOT match.
        pat_alpha = f"(patterns (type-test {alpha_ty} #nil #nil))"
        pat_beta = f"(patterns (type-test {beta_ty} #nil #nil))"
        assert pat_alpha in hir_tt, f"missing {pat_alpha!r} in HIR"
        hir_diff = hir_tt.replace(pat_alpha, pat_beta, 1)
        wasm_diff = tmp_dir / "tt_diff.wasm"
        r_diff = subprocess.run([PLUGIN, "emit", "-"], input=hir_diff.encode("utf-8"), capture_output=True)
        assert r_diff.returncode == 0, r_diff.stderr.decode("utf-8", "replace")
        wasm_diff.write_bytes(r_diff.stdout)
        out_diff = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_diff)
        assert out_diff == "missed,2\n", f"distinct struct type-test falsely matched: {out_diff!r}"

        # Fix 5: emit_option_some_literal_op must decode float-text with parse_u64_bits_atom.
        src_flt = """+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let float ∪ none a ← 0.0
    let float ∪ none b ← 0.0
    let float fa ← a ⁇ 9.0
    let float fb ← b ⁇ 9.0
    console.write_line(«§,§,§»(fa, fb, 1.0 / fb))
}
"""
        flt_fab = tmp_dir / "flt.fab"
        flt_fab.write_text(src_flt, encoding="utf-8")
        hir_flt = subprocess.run(
            [FABER, "emit", "--target", "hir", str(flt_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        import struct

        neg25_bits = struct.unpack("<Q", struct.pack("<d", -2.5))[0]
        neg0_bits = struct.unpack("<Q", struct.pack("<d", -0.0))[0]
        needle = '(literal (float-text (f64-bits 0) "0.0"))'
        assert hir_flt.count(needle) >= 2, f"expected >=2 float-text 0.0 literals, found {hir_flt.count(needle)}"
        hir_flt = hir_flt.replace(needle, f'(literal (float-text (f64-bits {neg25_bits}) "-2.5"))', 1)
        hir_flt = hir_flt.replace(needle, f'(literal (float-text (f64-bits {neg0_bits}) "-0.0"))', 1)
        wasm_flt = tmp_dir / "flt.wasm"
        r_flt = subprocess.run([PLUGIN, "emit", "-"], input=hir_flt.encode("utf-8"), capture_output=True)
        assert r_flt.returncode == 0, r_flt.stderr.decode("utf-8", "replace")
        wasm_flt.write_bytes(r_flt.stdout)
        out_flt = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_flt)
        assert out_flt == "-2.5,-0.0,-inf\n", f"negative/-0.0 option float-text corrupted: {out_flt!r}"

    print("[PASS] issue #576 regressions (struct type-test genus_id & negative/-0.0 option float-text)")


def test_issue_578_regressions():
    """Regressions for #578: queue/stack/heap is_empty, qstack/wide/inf traps, interval_new check, UTF-8 ordering, aggregateEq & emit_range_count."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)

        # 1. queue/stack/heap `is_empty` (in addition to `inanis` / `isempty`)
        qsh_src = """import from "norma:console"

main {
    mut queue<signed> q ← empty
    mut stack<signed> s ← empty
    mut heap<signed> h ← empty
    console.out ⇇ "§ § §\\n"(q.length(), s.length(), h.isempty())
    q.append(1)
    s.append(2)
    h.push(3)
    console.out ⇇ "§ § §\\n"(q.length(), s.length(), h.isempty())
}
"""
        qsh_fab = tmp_dir / "qsh.fab"
        qsh_fab.write_text(qsh_src, encoding="utf-8")
        hir_qsh = subprocess.run(
            [FABER, "emit", "--target", "hir", str(qsh_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        # Patch `h.isempty()` ("inanis") and `q.length()`/`s.length()` ("longitudo") to `is_empty`
        # (and `isempty`) with `bool` return type, matching the `h.isempty()` node's type id.
        import re

        m_bool_ty = re.search(
            r"\(\s*expression\s+\d+\s+\(span \d+ \d+\)\s+(\d+)\s+\(\s*method-call\s+\(\s*expression\s+\d+\s+\(span \d+ \d+\)\s+\d+\s+\(path\s+\(def hir-synthetic \d+\)\)\s*\)\s+\"inanis\"",
            hir_qsh,
        )
        assert m_bool_ty is not None, "could not find heap.isempty (\"inanis\") method-call in HIR"
        bool_ty = m_bool_ty.group(1)

        def patch_qsh_hir(src_hir: str, method_name: str) -> str:
            patched = re.sub(
                r"(\(\s*expression\s+\d+\s+\(span \d+ \d+\)\s+)\d+(\s+\(\s*method-call\s+\(\s*expression\s+\d+\s+\(span \d+ \d+\)\s+\d+\s+\(path\s+\(def hir-synthetic \d+\)\)\s*\)\s+)\"(?:inanis|longitudo)\"",
                rf'\g<1>{bool_ty}\g<2>"{method_name}"',
                src_hir,
            )
            count = len(re.findall(
                r"\(\s*method-call\s+\(\s*expression\s+\d+\s+\(span \d+ \d+\)\s+\d+\s+\(path\s+\(def hir-synthetic \d+\)\)\s*\)\s+\"" + re.escape(method_name) + r"\"",
                patched,
            ))
            assert count == 6, f"expected 6 patched {method_name!r} calls, got {count}"
            return patched

        for label in ("isempty", "is_empty"):
            wasm_path = tmp_dir / f"qsh_{label}.wasm"
            em = subprocess.run(
                [PLUGIN, "emit", "-"],
                input=patch_qsh_hir(hir_qsh, label).encode("utf-8"),
                capture_output=True,
            )
            assert em.returncode == 0, f"qsh {label} emit failed: {em.stderr.decode('utf-8', 'replace')}"
            wasm_path.write_bytes(em.stdout)
            out = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_path)
            assert out == "true true true\nfalse false false\n", f"qsh {label} mismatch: got {out!r}"
        print("[PASS] queue/stack/heap is_empty & isempty (#578)")

        # 3. interval_new error unwinding inside do/catch (no handle 0 leak)
        rng_src = """import from "norma:console"

main {
    do {
        let signed lo ← 5
        let signed hi ← 2
        let _ r ← lo ‥ hi
        console.out ⇇ "no-err: §\\n"(r)
    } catch e {
        console.out ⇇ "caught\\n"
    }
}
"""
        rng_fab = tmp_dir / "rng.fab"
        rng_fab.write_text(rng_src, encoding="utf-8")
        wasm_rng = tmp_dir / "rng.wasm"
        em_rng = subprocess.run([PLUGIN, "emit", str(rng_fab)], capture_output=True)
        # Emit via faber HIR -> plugin
        hir_rng = subprocess.run(
            [FABER, "emit", "--target", "hir", str(rng_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        em_rng = subprocess.run([PLUGIN, "emit", "-"], input=hir_rng.encode("utf-8"), capture_output=True)
        assert em_rng.returncode == 0, em_rng.stderr.decode("utf-8", "replace")
        wasm_rng.write_bytes(em_rng.stdout)
        out_rng = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_rng)
        assert out_rng == "caught\n", f"interval_new error was not caught cleanly: {out_rng!r}"
        print("[PASS] interval_new error check unwinds cleanly in do/catch (#578)")

        # 4. UTF-8 / Unicode scalar ordering parity with clif-jit
        utf8_src = """import from "norma:console"

main {
    let string a ← "😀"
    let string b ← "\\u{E000}"
    console.out ⇇ "lt=§ gt=§\\n"(a ≺ b, a ≻ b)
    let list<string> xs ← ["\\u{E000}", "😀", "z"]
    let list<string> ss ← xs.sorted()
    console.out ⇇ "sorted=§,§,§\\n"(ss[0], ss[1], ss[2])
    console.out ⇇ "argsort=§\\n"(xs.argsort())
    console.out ⇇ "bisect_emoji=§ bisect_pua=§\\n"(ss.bisect("😀"), ss.bisect("\\u{E000}"))
}
"""
        utf8_fab = tmp_dir / "utf8.fab"
        utf8_fab.write_text(utf8_src, encoding="utf-8")
        clif_utf8 = subprocess.run([FABER, "run", str(utf8_fab)], capture_output=True, text=True, check=True)
        exp_utf8 = "\n".join(line for line in clif_utf8.stdout.splitlines() if not line.startswith("engine: ")) + "\n"
        hir_utf8 = subprocess.run(
            [FABER, "emit", "--target", "hir", str(utf8_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        wasm_utf8 = tmp_dir / "utf8.wasm"
        em_utf8 = subprocess.run([PLUGIN, "emit", "-"], input=hir_utf8.encode("utf-8"), capture_output=True)
        assert em_utf8.returncode == 0, em_utf8.stderr.decode("utf-8", "replace")
        wasm_utf8.write_bytes(em_utf8.stdout)
        out_utf8 = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_utf8)
        assert out_utf8 == exp_utf8, f"UTF-8 ordering mismatch: got {out_utf8!r}, exp {exp_utf8!r}"
        print("[PASS] UTF-8 / code-point ordering parity with clif-jit (#578)")

        # 5b. emit_range_count overflow safety (end == i64::MIN, full i64 span)
        rc_src = """import from "norma:console"

fn count_pair(signed lo, signed hi, signed stride, bool incl, list<signed> xs) → signed {
    mut signed c ← 0
    if incl {
        for from xs with lo … hi step stride let a with b {
            c ↑
        }
    } else {
        for from xs with lo ‥ hi step stride let a with b {
            c ↑
        }
    }
    return c
}

main {
    let signed lo_min ← -9223372036854775807 - 1
    let signed hi_max ← 9223372036854775807
    console.out ⇇ "§ § § §\\n"(
        count_pair(0, lo_min, 1, false, []),
        count_pair(lo_min, lo_min, 1, true, [0]),
        count_pair(lo_min, hi_max, hi_max, false, [0, 1, 2]),
        count_pair(lo_min, hi_max, hi_max, true, [0, 1, 2])
    )
}
"""
        rc_fab = tmp_dir / "rc.fab"
        rc_fab.write_text(rc_src, encoding="utf-8")
        hir_rc = subprocess.run(
            [FABER, "emit", "--target", "hir", str(rc_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        wasm_rc = tmp_dir / "rc.wasm"
        em_rc = subprocess.run([PLUGIN, "emit", "-"], input=hir_rc.encode("utf-8"), capture_output=True)
        assert em_rc.returncode == 0, em_rc.stderr.decode("utf-8", "replace")
        wasm_rc.write_bytes(em_rc.stdout)
        out_rc = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_rc)
        assert out_rc == "0 1 3 3\n", f"emit_range_count overflow mismatch: got {out_rc!r}"
        print("[PASS] emit_range_count signed i64 overflow guards (#578)")

        # 2b. End-to-end wide_op error unwinding inside do/catch
        wide_src = """import from "norma:console"

main {
    let i128 a ← 42
    let i128 z ← 0
    let i128 neg ← -1
    let i128 huge ← 1000000000000
    console.out ⇇ "shr_pos=§ shr_neg=§\\n"(a ⇒ huge, neg ⇒ huge)
    do {
        let i128 ? ← a / z
        console.out ⇇ "no-div-err\\n"
    } catch e {
        console.out ⇇ "div-caught\\n"
    }
    do {
        let i128 ? ← a % z
        console.out ⇇ "no-mod-err\\n"
    } catch e {
        console.out ⇇ "mod-caught\\n"
    }
    do {
        let i128 ? ← a ⇐ neg
        console.out ⇇ "no-shl-err\\n"
    } catch e {
        console.out ⇇ "shl-caught\\n"
    }
}
"""
        wide_fab = tmp_dir / "wide.fab"
        wide_fab.write_text(wide_src, encoding="utf-8")
        hir_wide = subprocess.run(
            [FABER, "emit", "--target", "hir", str(wide_fab)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        wasm_wide = tmp_dir / "wide.wasm"
        em_wide = subprocess.run([PLUGIN, "emit", "-"], input=hir_wide.encode("utf-8"), capture_output=True)
        assert em_wide.returncode == 0, em_wide.stderr.decode("utf-8", "replace")
        wasm_wide.write_bytes(em_wide.stdout)
        out_wide = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm_wide)
        assert out_wide == "shr_pos=0 shr_neg=-1\ndiv-caught\nmod-caught\nshl-caught\n", (
            f"wide_op trap handling mismatch: {out_wide!r}"
        )
        print("[PASS] wide_op div/mod-by-zero, negative shift & huge right shift (#578)")

    # Direct host runtime checks for items 2, 4, and 5
    js_check = f"""
import assert from "node:assert/strict";
import {{ buildFaberHost }} from {json.dumps((RUNTIME_DIR / "core.mjs").as_uri())};
const host = buildFaberHost({{}});
const enc = (s) => [s.length, ...Buffer.from(s)];
const uleb = (n) => {{ const o = []; do {{ let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; o.push(b); }} while (n); return o; }};
const sec = (t, b) => [t, ...uleb(b.length), ...b];
const f64Bits = (x) => {{
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, x, true);
  return new DataView(buf).getBigInt64(0, true);
}};
const wasm = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...sec(1, [
    10,
    0x60, 0, 0,                                     // 0: () -> ()
    0x60, 0, 1, 0x7f,                               // 1: () -> i32
    0x60, 0, 1, 0x7e,                               // 2: () -> i64
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,                   // 3: (i32, i32) -> i32
    0x60, 6, 0x7f, 0x7e, 0x7e, 0x7f, 0x7f, 0x7f, 1, 0x7f, // 4: qstack_arith
    0x60, 4, 0x7e, 0x7e, 0x7f, 0x7f, 1, 0x7e,       // 5: wide_op
    0x60, 3, 0x7f, 0x7f, 0x7f, 1, 0x7f,             // 6: inf_binop
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,                   // 7: text_cmp
    0x60, 3, 0x7f, 0x7e, 0x7f, 1, 0x7e,             // 8: array_bisect
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,                   // 9: arg_extremum / argsort
  ]),
  ...sec(2, [
    12,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_err_enter"), 0x00, 0,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_err_leave"), 0x00, 0,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_err_is_set"), 0x00, 1,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_err_take"), 0x00, 2,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_qstack_arith"), 0x00, 4,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_wide_op"), 0x00, 5,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_inf_binop"), 0x00, 6,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_text_cmp"), 0x00, 7,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_array_arg_extremum"), 0x00, 9,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_array_bisect"), 0x00, 8,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_array_argsort"), 0x00, 9,
    ...enc("faber_rt_v1"), ...enc("__faber_rt_v1_aggregate_eq"), 0x00, 3,
  ]),
  ...sec(7, [
    12,
    ...enc("err_enter"), 0x00, 0,
    ...enc("err_leave"), 0x00, 1,
    ...enc("err_is_set"), 0x00, 2,
    ...enc("err_take"), 0x00, 3,
    ...enc("qstack_arith"), 0x00, 4,
    ...enc("wide_op"), 0x00, 5,
    ...enc("inf_binop"), 0x00, 6,
    ...enc("text_cmp"), 0x00, 7,
    ...enc("arg_ext"), 0x00, 8,
    ...enc("bisect"), 0x00, 9,
    ...enc("argsort"), 0x00, 10,
    ...enc("agg_eq"), 0x00, 11,
  ]),
]);
const ex = host.instantiate(wasm).exports;
const expectHostErr = (fn, label) => {{
  ex.err_enter();
  const r = fn();
  const isSet = ex.err_is_set();
  ex.err_take();
  ex.err_leave();
  assert.equal(isSet, 1, `expected catchable host error for ${{label}}`);
  assert.equal(Number(r), 0, `expected 0 return on host error for ${{label}}`);
}};

// qstack_arith: op === 6 returns float even when elemIsFloat === 0
const qi = host.handles.alloc({{ kind: "queue", elemKind: 1, cap: -1, items: [7n, -9223372036854775808n] }});
const qTrueDiv = ex.qstack_arith(6, BigInt(qi), 2n, 1, 0, 0);
assert.equal(host.handles.get(qTrueDiv).elemKind, 2);
assert.equal(host.handles.get(qTrueDiv).items[0], 3.5);

// qstack_arith: I64_MIN / -1 wraps into signed i64
const qWrap = ex.qstack_arith(3, BigInt(qi), -1n, 1, 0, 0);
assert.equal(host.handles.get(qWrap).items[1], -9223372036854775808n);

// qstack_arith: float op === 4 uses floored remainder matching clif-jit
const qf = host.handles.alloc({{ kind: "queue", elemKind: 2, cap: -1, items: [-7.0, 7.0, -4.0] }});
const qfModPos = ex.qstack_arith(4, BigInt(qf), f64Bits(2.0), 1, 0, 1);
assert.deepEqual(host.handles.get(qfModPos).items, [1.0, 1.0, 0.0]);
assert.equal(Object.is(host.handles.get(qfModPos).items[2], 0), true);
const qfModNeg = ex.qstack_arith(4, BigInt(qf), f64Bits(-2.0), 1, 0, 1);
assert.deepEqual(host.handles.get(qfModNeg).items, [-1.0, -1.0, -0.0]);
assert.equal(Object.is(host.handles.get(qfModNeg).items[2], -0), true);

// qstack_arith: div/mod by zero and length mismatch raise catchable host errors
expectHostErr(() => ex.qstack_arith(3, BigInt(qi), 0n, 1, 0, 0), "qstack div 0");
expectHostErr(() => ex.qstack_arith(4, BigInt(qi), 0n, 1, 0, 0), "qstack mod 0");
const qi1 = host.handles.alloc({{ kind: "queue", elemKind: 1, cap: -1, items: [1n] }});
expectHostErr(() => ex.qstack_arith(0, BigInt(qi), BigInt(qi1), 1, 1, 0), "qstack len mismatch");

// wide_op: div/mod by zero, negative shift, huge right shift
const pack = (v) => v << 1n;
expectHostErr(() => ex.wide_op(pack(42n), pack(0n), 0x7f, 128), "wide div 0");
expectHostErr(() => ex.wide_op(pack(42n), pack(0n), 0x81, 128), "wide mod 0");
expectHostErr(() => ex.wide_op(pack(42n), pack(-1n), 0x86, 128), "wide shl -1");
expectHostErr(() => ex.wide_op(pack(42n), pack(-1n), 0x87, 128), "wide shr -1");
assert.equal(ex.wide_op(pack(42n), pack(1000000n), 0x87, 128) >> 1n, 0n);
assert.equal(ex.wide_op(pack(-5n), pack(1000000n), 0x87, 128) >> 1n, -1n);

// inf_binop: huge left/right shift bounds
const inf0 = host.handles.alloc({{ kind: "inf", value: 0n }});
const inf42 = host.handles.alloc({{ kind: "inf", value: 42n }});
const infNeg = host.handles.alloc({{ kind: "inf", value: -5n }});
const infHuge = host.handles.alloc({{ kind: "inf", value: 10n ** 18n }});
assert.equal(host.handles.get(ex.inf_binop(inf0, infHuge, 8)).value, 0n);
expectHostErr(() => ex.inf_binop(inf42, infHuge, 8), "inf shl huge");
assert.equal(host.handles.get(ex.inf_binop(inf42, infHuge, 9)).value, 0n);
assert.equal(host.handles.get(ex.inf_binop(infNeg, infHuge, 9)).value, -1n);

// UTF-8 ordering across text_cmp, arg_extremum, bisect, argsort
const tEmoji = host.texts.intern("😀");
const tPua = host.texts.intern("\\uE000");
assert.equal(ex.text_cmp(tEmoji, tPua), 1);
assert.equal(ex.text_cmp(tPua, tEmoji), -1);
const sArr = host.handles.alloc({{ kind: "array", elemKind: 4, items: [BigInt(tPua), BigInt(tEmoji)] }});
const maxOpt = ex.arg_ext(sArr, 1);
const minOpt = ex.arg_ext(sArr, 0);
assert.equal(host.handles.get(maxOpt).value, 1n);
assert.equal(host.handles.get(minOpt).value, 0n);
assert.equal(ex.bisect(sArr, BigInt(tEmoji), 0), 1n);
assert.equal(ex.bisect(sArr, BigInt(tPua), 0), 0n);
assert.deepEqual(host.handles.get(ex.argsort(sArr, 0)).items, [0n, 1n]);

// aggregateEq: heap equality (order-independent, respects desc/cmpKind)
const h1 = host.handles.alloc({{ kind: "heap", elemKind: 1, cmpKind: 0, cap: -1, desc: false, items: [1n, 2n, 3n] }});
const h2 = host.handles.alloc({{ kind: "heap", elemKind: 1, cmpKind: 0, cap: -1, desc: false, items: [1n, 3n, 2n] }});
const h3 = host.handles.alloc({{ kind: "heap", elemKind: 1, cmpKind: 0, cap: -1, desc: true, items: [3n, 2n, 1n] }});
const h4 = host.handles.alloc({{ kind: "heap", elemKind: 1, cmpKind: 0, cap: -1, desc: false, items: [1n, 2n, 4n] }});
assert.equal(ex.agg_eq(h1, h2), 1);
assert.equal(ex.agg_eq(h1, h3), 0);
assert.equal(ex.agg_eq(h1, h4), 0);

// aggregateEq: set<inf> and set<wide> value equality
const iA1 = host.handles.alloc({{ kind: "inf", value: 123456789012345678901234567890n }});
const iA2 = host.handles.alloc({{ kind: "inf", value: 123456789012345678901234567890n }});
const iB1 = host.handles.alloc({{ kind: "inf", value: 999n }});
const iB2 = host.handles.alloc({{ kind: "inf", value: 999n }});
const si1 = host.handles.alloc({{ kind: "set", elemKind: 3, items: new Set([BigInt(iA1), BigInt(iB1)]) }});
const si2 = host.handles.alloc({{ kind: "set", elemKind: 3, items: new Set([BigInt(iB2), BigInt(iA2)]) }});
const si3 = host.handles.alloc({{ kind: "set", elemKind: 3, items: new Set([BigInt(iA1), BigInt(iA2)]) }});
assert.equal(ex.agg_eq(si1, si2), 1);
assert.equal(ex.agg_eq(si1, si3), 0);

const wBig = 123456789012345678901234567890n;
const wA1 = (BigInt(host.handles.alloc({{ kind: "wide", value: wBig }})) << 1n) | 1n;
const wA2 = (BigInt(host.handles.alloc({{ kind: "wide", value: wBig }})) << 1n) | 1n;
const wB1 = 7n << 1n;
const sw1 = host.handles.alloc({{ kind: "set", elemKind: 5, items: new Set([wA1, wB1]) }});
const sw2 = host.handles.alloc({{ kind: "set", elemKind: 5, items: new Set([wB1, wA2]) }});
assert.equal(ex.agg_eq(sw1, sw2), 1);

console.log("ok");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js_check], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "ok", f"issue #578 host check failed: {res.stdout!r} {res.stderr!r}"
    print("[PASS] qstack_arith, wide_op, inf_binop, UTF-8 ordering, and aggregateEq host checks (#578)")


def test_host_diagnostics():
    """Verify host.mjs CLI diagnostics, exit codes, start-section traps, and Compile/LinkError passthrough."""
    script = WASM_DIR / "tests" / "host_diagnostics_test.mjs"
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
    )
    if r.returncode != 0:
        raise RuntimeError(f"host diagnostics test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_radix_traps_wide():
    """Verify radix integer parsing, rounding modes, store traps, negative shifts, and wide_op width=0."""
    script = WASM_DIR / "tests" / "radix_traps_wide_test.mjs"
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
    )
    if r.returncode != 0:
        raise RuntimeError(f"radix/traps/wide test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_display_valor():
    """Verify anonymous record display, bool map/set keys, valor/Genus round-trips, enum optionals, and mori exit codes."""
    script = WASM_DIR / "tests" / "display_valor_test.mjs"
    env = os.environ.copy()
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"display/valor test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_bulk_bits_and_generics():
    """Verify bulk bits/numeric/float list conversions and uncalled generic skipping vs called generic refusal."""
    script = WASM_DIR / "tests" / "bulk_bits_and_generics_test.mjs"
    env = os.environ.copy()
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"bulk bits and generics test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_cli_and_exit():
    """Verify @cli/@commands/argumenta parsing, main exit codes, bytes_to_scalar, u64 arrays, and Genus/record conv."""
    script = WASM_DIR / "tests" / "cli_and_exit_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"cli_and_exit test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_ascii_pack_and_numerus():
    """Verify ascii[N] packing, text/bytes-ascii validation, bits comparisons, narrowing traps, and reductions."""
    script = WASM_DIR / "tests" / "ascii_pack_and_numerus_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ascii_pack_and_numerus test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_slices_modular_conv():
    """Verify Wave 6 PR 2 range slicing, exact-length string/ascii conv, and stepped loop bounds."""
    script = WASM_DIR / "tests" / "slices_modular_conv_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"slices_modular_conv test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_signed_wrapping_list_conv():
    """Verify signed wrapping list conversions preserve sign through the real Wasm emitter and host."""
    src = """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let list<i32> a ← [-2147483648, -1, 0, 2147483647]
    let list<wrapping<i32>> wa ← a ↦ list<wrapping<i32>>
    let list<i32> ra ← wa ↦ list<i32>
    let list<i64> b ← [-9223372036854775807, -1, 0, 9223372036854775807]
    let list<wrapping<i64>> wb ← b ↦ list<wrapping<i64>>
    let list<i64> rb ← wb ↦ list<i64>
    console.out ⇇ "§\\n"(wa)
    console.out ⇇ "§\\n"(ra)
    console.out ⇇ "§\\n"(wb)
    console.out ⇇ "§\\n"(rb)
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        fab = pathlib.Path(tmp) / "signed_wrapping.fab"
        wasm = pathlib.Path(tmp) / "signed_wrapping.wasm"
        fab.write_text(src, encoding="utf-8")
        hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
        em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
        assert em.returncode == 0, f"emit failed: {em.stderr.decode()}"
        wasm.write_bytes(em.stdout)
        out = run_node_wasm(RUNTIME_DIR / "host.mjs", wasm)
        expected = (
            "[-2147483648, -1, 0, 2147483647]\n"
            "[-2147483648, -1, 0, 2147483647]\n"
            "[-9223372036854775807, -1, 0, 9223372036854775807]\n"
            "[-9223372036854775807, -1, 0, 9223372036854775807]\n"
        )
        assert out == expected, out
    print("[PASS] signed wrapping list conversions")


def test_decimal_and_wide():
    """Verify Wave 6 PR 1 exact d64 decimal and unsigned wide-integer semantics."""
    script = WASM_DIR / "tests" / "decimal_and_wide_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"decimal_and_wide test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_d64_ranged_and_fixes():
    """Verify Wave 7 PR 1 exact d64, ranged-int, val_is, and scalar fixes."""
    script = WASM_DIR / "tests" / "d64_ranged_and_fixes_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"d64_ranged_and_fixes test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave7_collections_loops():
    """Verify Wave 7 PR 2 reverse ranges, strided slices, d64 collections, and unsigned traps."""
    script = WASM_DIR / "tests" / "wave7_collections_loops_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave7_collections_loops test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave8_abi_aggregates():
    """Verify Wave 8 PR 3 d64 option handles, val_test_desc unions, non-pow2 rotates, and genus schemas."""
    script = WASM_DIR / "tests" / "wave8_abi_aggregates_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave8_abi_aggregates test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave8_core_and_fixes():
    """Verify Wave 8 PR 1 runtime tests and corpus regressions."""
    script = WASM_DIR / "tests" / "wave8_core_and_fixes_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave8_core_and_fixes test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave8_loops_math():
    """Verify Wave 8 PR 2 float/word conversions, string->bool, value->ascii, and complex lists."""
    script = WASM_DIR / "tests" / "wave8_loops_math_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave8_loops_math test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave9_sinks_and_ops():
    """Verify Wave 9 PR 3 negative word-rotate traps, modular remainder-by-zero, and fail-closed refusals."""
    script = WASM_DIR / "tests" / "wave9_sinks_and_ops_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave9_sinks_and_ops test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave9_ops_and_collections():
    """Verify Wave 9 PR 2 float remainder, int->bool, endian list<u8>, bytes->inf, and bounded ascii trap."""
    script = WASM_DIR / "tests" / "wave9_ops_and_collections_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave9_ops_and_collections test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave10_range_and_ops():
    """Verify Wave 10 PR 2 f16/bf16 rounding, via code, bounded text/ascii checks, float NaN reductions, and option<wide>->option<int>."""
    script = WASM_DIR / "tests" / "wave10_range_and_ops_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave10_range_and_ops test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave10_ops_and_verify():
    """Verify Wave 10 PR 3 inf/wide/int methods, const field exclusion, and fail-closed generic refusals."""
    script = WASM_DIR / "tests" / "wave10_ops_and_verify_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave10_ops_and_verify test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave11_ops_and_graph():
    """Verify Wave 11 PR 3 signed floor div/mod methods, u128 high-bit ops, JSON key escapes, and const field checks."""
    script = WASM_DIR / "tests" / "wave11_ops_and_graph_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave11_ops_and_graph test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave10_vector_polish_and_hooks():
    """Verify Wave 10 PR 1 emit/core split, vector/matrix polish, and emitter hooks."""
    script = WASM_DIR / "tests" / "wave10_vector_polish_and_hooks_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave10_vector_polish_and_hooks test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave11_lists_and_burndown():
    """Verify Wave 11 PR 2 complex vector guards and strict decimal text-to-int parsing."""
    script = WASM_DIR / "tests" / "wave11_lists_and_burndown_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wave11_lists_and_burndown test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_vector_and_matrix():
    """Verify Wave 9 PR 1 remainder-by-zero fixes and fixed-size vector/matrix runtime and corpus tests."""
    script = WASM_DIR / "tests" / "vector_and_matrix_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"vector_and_matrix test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_vector_matrix_host_abi():
    """Verify shaped values and their list element kind across the host ABI."""
    script = WASM_DIR / "tests" / "vector_matrix_host_abi_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, cwd=str(WASM_DIR), env=env)
    if r.returncode != 0:
        raise RuntimeError(f"vector/matrix host ABI test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_display_and_inf():
    """Pin user-enum and list<f32> display and runaway inf multiplication."""
    script = WASM_DIR / "tests" / "display_and_inf_test.mjs"
    env = os.environ.copy()
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, cwd=str(WASM_DIR), env=env)
    if r.returncode != 0:
        raise RuntimeError(f"display and inf test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_tensor_support():
    """Verify Wave 11 PR 1 CPU N-D tensor support, word-boundary fix, enum display, and u128 width."""
    script = WASM_DIR / "tests" / "tensor_support_test.mjs"
    env = os.environ.copy()
    env["FABER"] = FABER
    env["FABER_BIN"] = FABER
    env["FABER_EMIT_WASM"] = PLUGIN
    env["FABER_EMIT_WASM_BIN"] = PLUGIN
    r = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(WASM_DIR),
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"tensor_support test failed:\n{r.stderr}\n{r.stdout}")
    print(r.stdout.strip())


def test_wave7_pr3_regressions():
    """Verify Wave 7 PR 3 fixes: non-byte int aliases, non-native fields, d64 display, wide unsigned gating, and bits.inverte."""
    parity_cases = [
        (
            "param_int_non_byte_aliases",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
const size HALF = 6
fn take_i2(signed[2] x) → signed[2] { return x }
fn take_i12(signed[HALF + HALF] x) → signed[12] { return x }
fn take_u1(unsigned[1] x) → unsigned[1] { return x }
fn take_u12(unsigned[12] x) → unsigned[12] { return x }
main {
    let signed[2] a ← -2
    let signed[12] b ← -1024
    let unsigned[1] c ← 1
    let unsigned[HALF + 6] d ← 4095
    console.out ⇇ "§\\n"(take_i2(a))
    console.out ⇇ "§\\n"(take_i12(b))
    console.out ⇇ "§\\n"(take_u1(c))
    console.out ⇇ "§\\n"(take_u12(d))
}
""",
            "-2\n-1024\n1\n4095\n",
        ),
        (
            "non_native_int_fields",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class Meter {
    mut unsigned[6] hour
    mut signed[24] delta
    mut list<unsigned[6]> samples
}
main {
    mut Meter m ← Meter { hour = 21, delta = -100000, samples = [1, 2, 3] }
    console.out ⇇ "§\\n"(m.hour)
    console.out ⇇ "§\\n"(m.delta)
    console.out ⇇ "§\\n"(m.samples[2])
    m.hour ← 63
    m.delta ← 8388607
    m.delta ← -8388608
    console.out ⇇ "§\\n"(m.hour)
    console.out ⇇ "§\\n"(m.delta)
    m.samples[1] ← 42
    console.out ⇇ "§\\n"(m.samples[1])
}
""",
            "21\n-100000\n3\n63\n-8388608\n42\n",
        ),
        (
            "d64_struct_opt_display",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class Item {
    mut d64 price
    mut d64 ∪ none discount
}
main {
    let d64 d ← 0.5
    let Item a ← Item { price ← 1.25, discount ← d }
    let Item b ← Item { price ← 2.0, discount ← null }
    console.out ⇇ "§\\n"(a)
    console.out ⇇ "§\\n"(b)
}
""",
            "Item { price = 1.25, discount = 0.5 }\nItem { price = 2, discount = none }\n",
        ),
        (
            "unsigned_wide_not_u64",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let unsigned[65] big65 ← 18446744073709551616
    let unsigned[128] big128 ← 340282366920938463463374607431768211455
    console.out ⇇ "§\\n"(big65)
    console.out ⇇ "§\\n"(big128)
}
""",
            "18446744073709551616\n340282366920938463463374607431768211455\n",
        ),
        (
            "word_bit_inverte",
            """+++ toml
locale = "la"
+++ faber
importa ex "norma:console"
incipit {
    sit bits[13] c ← (1 ↦ insignatus[13]) ↦ bits[13]
    sit bits[13] r3 ← c.inverte()
    console.out ⇇ "§\\n"(r3 ↦ insignatus[13])
}
""",
            "4096\n",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for name, src, expected in parity_cases:
            fab = tmp_dir / f"{name}.fab"
            fab.write_text(src, encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 0, f"emit failed for {name}: {em.stderr.decode()}"
            wasm_path = tmp_dir / f"{name}.wasm"
            wasm_path.write_bytes(em.stdout)
            for host_mjs in [RUNTIME_DIR / "host.mjs", RUNTIME_DIR / "browser.mjs"]:
                out = run_node_wasm(host_mjs, wasm_path)
                assert out == expected, f"{name} ({host_mjs.name}) expected {expected!r}, got {out!r}"
    print(f"[PASS] wave7 pr3 regressions ({len(parity_cases)} cases × 2 hosts)")


def test_wave6_shifts_divisa_and_bytes_display():
    """Verify int sinistrata/dextrata/divisa/modulata, bounded-bytes hex display, and list<value>->list<int>."""
    parity_cases = [
        (
            "checked_shifts",
            """+++ toml
locale = "la"
+++ faber
importa ex "norma:console"
incipit {
    sit u64 one ← 1
    sit u64 zero ← 0
    console.out ⇇ "§\\n"(one.sinistrata(63))
    console.out ⇇ "§\\n"(one.sinistrata(1))
    console.out ⇇ "§\\n"(zero.sinistrata(64) ⊥ 72)
    console.out ⇇ "§\\n"(one.sinistrata(64) ⊥ 73)
    sit u64 two ← 2
    console.out ⇇ "§\\n"(two.sinistrata(63) ⊥ 77)
    sit i64 signed ← 4611686018427387904
    console.out ⇇ "§\\n"(signed.sinistrata(1) ⊥ 74)
    sit i64 minus ← -8
    console.out ⇇ "§\\n"(minus.dextrata(-1) ⊥ 71)
    console.out ⇇ "§\\n"(minus.dextrata(2) ⊥ 75)
    console.out ⇇ "§\\n"(minus.dextrata(64) ⊥ 76)
}
""",
            "9223372036854775808\n2\n0\n73\n77\n74\n71\n-2\n-1\n",
        ),
        (
            "divisa_modulata",
            """+++ toml
locale = "la"
+++ faber
importa ex "norma:console"
incipit {
    sit i32 a ← 21
    sit i32 b ← 4
    sit i32 z ← 0
    console.out ⇇ "§\\n"(a.divisa(b) ⊥ 99)
    console.out ⇇ "§\\n"(a.divisa(z) ⊥ 99)
    console.out ⇇ "§\\n"(a.modulata(b) ⊥ 88)
    console.out ⇇ "§\\n"(a.modulata(z) ⊥ 88)
    sit i8 min8 ← -128
    console.out ⇇ "§\\n"(min8.divisa(2) ⊥ 0)
    sit u8 u ← 100
    console.out ⇇ "§\\n"(u.sinistrata(1) ⊥ 0)
}
""",
            "5\n99\n1\n88\n-64\n200\n",
        ),
        (
            "bounded_bytes_hex_display",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let list<b8> w ← |de ad be ef|
    let f32 one ← w ↦ f32 via le
    let list<b8, [4]> back ← one ↦ list<b8, [4]> via le
    console.out ⇇ "§ § § §\\n"(back[0], back[1], back[2], back[3])
    let list<b8, [4]> swapped ← one ↦ list<b8, [4]> via be
    console.out ⇇ "§ § § §\\n"(swapped[0], swapped[1], swapped[2], swapped[3])
}
""",
            "0xde 0xad 0xbe 0xef\n0xef 0xbe 0xad 0xde\n",
        ),
        (
            "lists_to_value_and_json",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let list<signed> ints ← [5, 7]
    let list<string> strings ← ["hello", "world"]
    let list<value> iv ← ints ↦ list<value>
    let list<json> ij ← ints ↦ list<json>
    let list<value> sv ← strings ↦ list<value>
    let list<json> sj ← strings ↦ list<json>
    console.out ⇇ "§\\n§\\n§\\n§\\n"(iv, ij, sv, sj)
}
""",
            '[5, 7]\n[5, 7]\n[hello, world]\n["hello", "world"]\n',
        ),
        (
            "valor_list_to_int_list_strict",
            """+++ toml
locale = "la"
+++ faber
importa ex "norma:console"
incipit {
    sit lista<valor> raw ← ["5"]
    sit lista<signatus> parsed ← raw ↦ lista<signatus> ⊥ [0]
    console.out ⇇ "§\\n"(parsed)
    sit lista<valor> ok_raw ← [5, 7]
    sit lista<signatus> ok_parsed ← ok_raw ↦ lista<signatus> ⊥ [0]
    console.out ⇇ "§\\n"(ok_parsed)
}
""",
            "[0]\n[5, 7]\n",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for name, src, expected in parity_cases:
            fab = tmp_dir / f"{name}.fab"
            fab.write_text(src, encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 0, f"emit failed for {name}: {em.stderr.decode()}"
            wasm_path = tmp_dir / f"{name}.wasm"
            wasm_path.write_bytes(em.stdout)
            for host_mjs in [RUNTIME_DIR / "host.mjs", RUNTIME_DIR / "browser.mjs"]:
                out = run_node_wasm(host_mjs, wasm_path)
                assert out == expected, f"{name} ({host_mjs.name}) expected {expected!r}, got {out!r}"
    print(f"[PASS] wave6 shifts/divisa/modulata, bounded-bytes hex display, list<value>->list<int> ({len(parity_cases)} cases × 2 hosts)")


def test_wave5_generics_copy_conv_wrapping():
    """Regression tests for handle-erased generics, wider list conversions, and signed wrapping<i64>."""
    parity_cases = [
        (
            "generic_complex",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
fn add_complex<T>(complex<T> a, complex<T> b) → complex<T> {
    return a + b
}
fn conj_param<size E, size M>(complex<float[E, M]> z) → complex<float[E, M]> {
    return z.conj()
}
main {
    let cf32 r32 ← add_complex<f32>(cf32 { re ← 1.0, im ← 2.0 }, cf32 { re ← 3.0, im ← -1.0 })
    let cf64 r64 ← add_complex<f64>(cf64 { re ← 2.5, im ← 0.5 }, cf64 { re ← -0.5, im ← 1.5 })
    let complex<float[4, 3]> rp ← conj_param<size 4, size 3>(complex<float[4, 3]> { re ← 1.5, im ← 2.0 })
    console.out ⇇ "§\\n"(r32)
    console.out ⇇ "§\\n"(r64)
    console.out ⇇ "§\\n"(rp)
}
""",
            "4.0 + 1.0i\n2.0 + 2.0i\n1.5 - 2.0i\n",
        ),
        (
            "plain_list_wider",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    mut list<i32> t ← [1, 2, 3]
    mut list<i32> b ← t
    let list<i64> o ← b ↦ list<i64>
    console.out ⇇ "§\\n"(o)
}
""",
            "[1, 2, 3]\n",
        ),
        (
            "copy_list_wider",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let list<i32> t ← [1, 2, 3]
    mut list<i32> b ← copy t
    let list<i64> o ← b ↦ list<i64>
    console.out ⇇ "§\\n"(o)
}
""",
            "[1, 2, 3]\n",
        ),
        (
            "wrapping_i64_bulk_bits",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let list<wrapping<i64>> values ← [-1, 0, 1]
    let list<b64> bits ← values ↦ list<b64>
    let list<b64> expected ← |ff ff ff ff ff ff ff ff 00 00 00 00 00 00 00 00 01 00 00 00 00 00 00 00| ↦ list<b64> via le
    console.out ⇇ "§\\n"(bits ≡ expected)
}
""",
            "true\n",
        ),
        (
            "wrapping_i64_dec",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class Cell {
    mut wrapping<i64> mw
}
main {
    mut Cell p ← Cell { mw = -9223372036854775808 }
    p.mw ↓
    console.out ⇇ "§\\n"(p.mw)
}
""",
            "9223372036854775807\n",
        ),
        (
            "wrapping_i64_inc",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class Cell {
    mut wrapping<i64> mw
}
main {
    mut Cell p ← Cell { mw = 9223372036854775807 }
    p.mw ↑
    console.out ⇇ "§\\n"(p.mw)
}
""",
            "-9223372036854775808\n",
        ),
    ]
    emit_only_cases = [
        (
            "generic_bounded_queue_stack",
            """+++ toml
locale = "la"
+++ faber
functio peek_bounded_queue<T>(queue<T, [4]> q) → signatus {
    redde 0
}
functio peek_bounded_stack<T>(stack<T, [4]> s) → signatus {
    redde 0
}
functio caller(queue<signatus, [4]> bq, stack<signatus, [4]> bs) → signatus {
    redde peek_bounded_queue(bq) + peek_bounded_stack(bs)
}
""",
        ),
        (
            "generic_ledger",
            """+++ toml
locale = "la"
+++ faber
functio peek_ledger<T>(tabulae<textus, T> m) → signatus {
    redde 0
}
functio caller(tabulae<textus, signatus> m) → signatus {
    redde peek_ledger(m)
}
""",
        ),
        (
            "generic_queue_stack",
            """+++ toml
locale = "la"
+++ faber
functio peek_lista<T>(lista<T> xs) → signatus {
    redde 0
}
functio peek_queue<T>(queue<T> q) → signatus {
    redde 0
}
functio peek_stack<T>(stack<T> s) → signatus {
    redde 0
}
functio caller(lista<signatus> l, queue<signatus> q, stack<signatus> s) → signatus {
    redde peek_lista(l) + peek_queue(q) + peek_stack(s)
}
""",
        ),
        (
            "generic_heap_alias",
            """+++ toml
locale = "en"
+++ faber
type Priority<T, size N> = heap<T, size N, via desc>
fn preserve<T, size N>(heap<T, size N, via desc> value) → heap<T, size N, via desc> {
    return value
}
fn concrete(Priority<signed, size 4> value) → heap<signed, size 4, via desc> {
    return preserve(value)
}
fn canonical(heap<signed, size 4> value) → heap<signed, size 4, via asc> {
    return value
}
fn alias_ops(mut Priority<signed, size 4> h) → signed ∪ none ⇥ string {
    h.push(3)
    h ⇇ 4
    return h.peek()
}
""",
        ),
        (
            "generic_size_default_unify_queue_stack",
            """+++ toml
locale = "la"
+++ faber
functio peek_lista<T>(lista<T> q) → signatus {
    redde 0
}
functio peek_queue<T>(queue<T> q) → signatus {
    redde 0
}
functio peek_stack<T>(stack<T> s) → signatus {
    redde 0
}
functio peek_bounded_queue<T>(queue<T, [4]> q) → signatus {
    redde 0
}
functio peek_bounded_stack<T>(stack<T, [4]> s) → signatus {
    redde 0
}
functio caller(lista<signatus> l, queue<signatus> q, stack<signatus> s, queue<signatus, [4]> bq, stack<signatus, [4]> bs) → signatus {
    sit signatus a ← peek_lista<signatus>(l)
    sit signatus b ← peek_queue<signatus>(q)
    sit signatus c ← peek_stack<signatus>(s)
    sit signatus d ← peek_bounded_queue<signatus>(bq)
    sit signatus e ← peek_bounded_stack<signatus>(bs)
    redde a + b + c + d + e
}
""",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for label, src, expected in parity_cases:
            fab = tmp_dir / f"{label}.fab"
            fab.write_text(src, encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 0, f"emit failed for {label}: {em.stderr.decode()}"
            wasm_path = tmp_dir / f"{label}.wasm"
            wasm_path.write_bytes(em.stdout)
            for host_mjs in [RUNTIME_DIR / "host.mjs", RUNTIME_DIR / "browser.mjs"]:
                out = run_node_wasm(host_mjs, wasm_path)
                assert out == expected, f"{label} ({host_mjs.name}) mismatch: {out!r} != {expected!r}"
        for label, src in emit_only_cases:
            fab = tmp_dir / f"{label}.fab"
            fab.write_text(src, encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 0, f"emit failed for {label}: {em.stderr.decode()}"
            wasm_path = tmp_dir / f"{label}.wasm"
            wasm_path.write_bytes(em.stdout)
            r = subprocess.run(
                [NODE, "--input-type=module", "-e", f'import fs from "node:fs"; new WebAssembly.Module(fs.readFileSync({json.dumps(str(wasm_path))}));'],
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, f"wasm validation failed for {label}: {r.stderr}"
    print(f"[PASS] wave5 handle-erased generics, wider list convs, and wrapping<i64> ({len(parity_cases)} parity + {len(emit_only_cases)} emit-only)")


def test_wave4_traps_coalesce_convassign_loops():
    """Regression tests for lazy coalesce, !/? chains, conversion-assign, store/shift traps, inc-dec policy, stepped ranges, wide extrema/reductions, and checked list conversions."""
    cases = [
        (
            "lazy_coalesce",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
fn fb() → signed {
    console.out ⇇ "fb\\n"
    return 7
}
main {
    let list<signed> xs ← [1]
    console.out ⇇ "§\\n"(xs.get(0) coalesce fb())
    console.out ⇇ "§\\n"(xs.get(9) coalesce fb())
}
""",
            0,
            "1\nfb\n7\n",
            "",
        ),
        (
            "nonnull_and_optchain",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class P {
    mut string name
    mut string city optional
}
main {
    let P ∪ none p ← P { name = "Marcus", city = "Roma" }
    console.out ⇇ "§ §\\n"(p!name, p!city)
    let list<string, [2]> ls ← ["a", "b"]
    console.out ⇇ "§ § §\\n"(ls![0], ls?[1], ls?[9])
}
""",
            0,
            "Marcus Roma\na b none\n",
            "",
        ),
        (
            "conv_assign_places_and_recovery",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class C {
    mut signed n
}
main {
    mut C c ← C { n = 0 }
    c.n ↤ "37"
    mut list<signed> xs ← [0]
    xs[0] ↤ "bad" ⊥ 9
    mut signed h ← 0
    h ↤ "ff" via hex
    mut signed a ← 0
    mut signed b ← 0
    a ↤ (b ↤ "42")
    console.out ⇇ "§ § § § §\\n"(c.n, xs[0], h, a, b)
}
""",
            0,
            "37 9 255 42 42\n",
            "",
        ),
        (
            "store_site_trap_decl",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let list<trapping<u8>> ts ← [100, 100, 100]
    console.out ⇇ "§\\n"(ts.sum())
    let trapping<u8> stored ← ts.sum()
    console.out ⇇ "§\\n"(stored)
}
""",
            70,
            "300\n",
            "300 does not fit in `u8` (declaration of `stored`)",
        ),
        (
            "neg_bits_and_int_shift",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let signed n ← 0 - 1
    let signed a ← 5
    console.out ⇇ "§\\n"(a ⇒ n)
}
""",
            70,
            "",
            "error[ERR035]: negative shift count",
        ),
        (
            "neg_bits_shift",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let b8 a ← 243
    let signed n ← 0 - 1
    console.out ⇇ "§\\n"(a ⇐ n)
}
""",
            70,
            "",
            "error[ERR035]: negative shift count",
        ),
        (
            "wrapping_u64_div_rem",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let wrapping<u64> h ← 16294208416658607535
    console.out ⇇ "§ §\\n"(h % 200000001 ↦ signed, h / 4000000000000 ↦ signed)
}
""",
            0,
            "187565860 4073552\n",
            "",
        ),
        (
            "inc_dec_policy",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class Cell {
    mut wrapping<u8> w
    mut saturating<u8> s
}
main {
    mut Cell p ← Cell { w = 255, s = 255 }
    p.w ↑
    p.s ↑
    mut list<saturating<u8>> ys ← [0]
    ys[0] ↓
    console.out ⇇ "§ § §\\n"(p.w, p.s, ys[0])
}
""",
            0,
            "0 255 0\n",
            "",
        ),
        (
            "inc_dec_trap_field",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class Cell {
    mut i8 k
}
main {
    mut Cell p ← Cell { k = -128 }
    p.k ↓
}
""",
            70,
            "",
            "-129 does not fit in `i8` (assignment to `k`)",
        ),
        (
            "stepped_range_and_wide_extrema",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
fn small(signed a, signed b) → signed {
    return (a + 1).minimum(b)
}
main {
    mut signed c1 ← 0
    for range 9223372036854775806 … 9223372036854775807 step 2 let x {
        c1 ← c1 + 1
    }
    mut signed c2 ← 0
    for reverse 0 ‥ -9223372036854775808 step 1 let x {
        c2 ← c2 + 1
    }
    console.out ⇇ "§ § §\\n"(c1, c2, small(10, 20))
}
""",
            0,
            "1 0 11\n",
            "",
        ),
        (
            "checked_list_conv_and_inf",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
type Pair = list<signed, [2]>
main {
    let list<signed> vals ← [1, 127, 128]
    let list<i8> narrow ← vals ↦ list<i8> ⊥ [0]
    let Pair over ← [1, 2, 3] ↦ Pair ⊥ [7, 8]
    let list<b8> raw ← |ff 80 7f 01|
    let list<i8> signed ← raw ↦ list<i8>
    let list<inf> wide ← [-2.9, 3.8] ↦ list<inf>
    console.out ⇇ "§ § § §\\n"(narrow, over, signed, wide)
}
""",
            0,
            "[0] [7, 8] [-1, -128, 127, 1] [-2, 3]\n",
            "",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for label, src, exp_rc, exp_out, exp_err in cases:
            fab = tmp_dir / f"{label}.fab"
            fab.write_text(src, encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 0, f"emit failed for {label}: {em.stderr.decode()}"
            wasm_path = tmp_dir / f"{label}.wasm"
            wasm_path.write_bytes(em.stdout)
            r = subprocess.run(
                [NODE, str(RUNTIME_DIR / "host.mjs"), str(wasm_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=5,
            )
            assert r.returncode == exp_rc, f"{label}: rc {r.returncode} != {exp_rc}, err={r.stderr!r}"
            assert r.stdout == exp_out, f"{label}: stdout {r.stdout!r} != {exp_out!r}"
            if exp_err:
                assert exp_err in r.stderr, f"{label}: stderr {r.stderr!r} missing {exp_err!r}"
    print(f"[PASS] wave 4 regressions ({len(cases)} cases)")


def test_bounded_array_capacity_traps():
    """Verify bounded list<T, [N]> capacity traps for direct push, field push, and conversion."""
    cases = [
        (
            "direct_push",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    mut list<signed, [2]> xs ← [1, 2]
    console.out ⇇ "before\\n"
    xs.append(3)
    console.out ⇇ "after\\n"
}
""",
            "before\n",
            "bounded collection push at capacity",
        ),
        (
            "field_push",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
class Box {
    mut list<signed, [1]> values
}
main {
    mut Box b ← Box { values ← [1] }
    console.out ⇇ "before\\n"
    b.values.append(2)
    console.out ⇇ "after\\n"
}
""",
            "before\n",
            "bounded collection push at capacity",
        ),
        (
            "conversion_overflow",
            """+++ toml
locale = "en"
+++ faber
import from "norma:console"
main {
    let list<signed> raw ← [1, 2, 3]
    let list<signed, size 2> b ← raw ↦ list<signed, size 2>
    console.out ⇇ "§\\n"(b.length())
}
""",
            "",
            "list to bounded list conversion failed",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for label, src, expected_out, expected_err in cases:
            fab = tmp_dir / f"{label}.fab"
            fab.write_text(src, encoding="utf-8")
            hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
            em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
            assert em.returncode == 0, f"emit failed for {label}: {em.stderr.decode()}"
            wasm_path = tmp_dir / f"{label}.wasm"
            wasm_path.write_bytes(em.stdout)
            for host_mjs in [RUNTIME_DIR / "host.mjs", RUNTIME_DIR / "browser.mjs"]:
                script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_mjs.as_uri())};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const {{ exports }} = instantiateFaber(bytes, {{ onDiagnostic: (l) => lines.push(l) }});
try {{
  (exports.incipit ?? exports.main)();
  process.stdout.write(lines.join("\\n") + (lines.length ? "\\n" : ""));
}} catch (e) {{
  process.stdout.write(lines.join("\\n") + (lines.length ? "\\n" : ""));
  process.stderr.write(String(e?.message ?? e) + "\\n");
  process.exit(1);
}}
"""
                r = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, encoding="utf-8")
                assert r.returncode != 0, f"{label} ({host_mjs.name}) expected trap, got rc=0"
                assert r.stdout == expected_out, f"{label} ({host_mjs.name}) stdout mismatch: {r.stdout!r} != {expected_out!r}"
                assert expected_err in r.stderr, f"{label} ({host_mjs.name}) stderr missing {expected_err!r}: {r.stderr!r}"
    print(f"[PASS] bounded-array capacity traps ({len(cases)} cases × 2 hosts)")


def test_spread_copy_param_isolation():
    """Verify spread collection elements passed to `copy` parameters are cloned before callee mutation."""
    import re

    src = """+++ toml
locale = "en"
+++ faber
import from "norma:console"

fn bump_two(copy list<signed> a, copy list<signed> b) → signed {
    a.append(77)
    b.append(88)
    return a.length() * 10 + b.length()
}

fn sink_lists(list<list<signed>> xs) → signed {
    return xs.length()
}

main {
    let list<signed> orig ← [1, 2]
    let list<signed> other ← [3]
    let list<list<signed>> pair ← [orig, other]
    let signed ? ← sink_lists(pair)
    let signed res ← bump_two(copy orig, copy other)
    console.out ⇇ "§ § §\\n"(res, orig.length(), other.length())
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        fab = tmp_dir / "spread_copy.fab"
        fab.write_text(src, encoding="utf-8")
        hir_res = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, text=True, check=True)
        hir_text = hir_res.stdout
        def find_balanced(text: str, start: int) -> int:
            depth = 0
            in_str = False
            esc = False
            i = start
            while i < len(text):
                c = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                        if depth == 0:
                            return i + 1
                i += 1
            raise AssertionError("unbalanced sexp")

        def iter_tagged(text: str, tag: str):
            idx = 0
            pat = re.compile(rf"\(\s*{re.escape(tag)}\b")
            while True:
                m = pat.search(text, idx)
                if not m:
                    break
                end = find_balanced(text, m.start())
                yield m.start(), end, text[m.start() : end]
                idx = m.start() + 1

        # Extract the `(expression ...)` for `pair` from the 1-arg `sink_lists(pair)` call
        # and splice it as `(argument <pair_expr> #true #nil)` into the 2-arg `bump_two(...)` call.
        pair_expr = None
        for _, _, block in iter_tagged(hir_text, "arguments"):
            args = list(iter_tagged(block, "argument"))
            if len(args) == 1 and "copy" not in block and "(path" in block:
                exprs = list(iter_tagged(args[0][2], "expression"))
                if exprs:
                    pair_expr = exprs[0][2]
                    break
        assert pair_expr is not None, "could not locate pair argument expression in HIR"

        replaced = False
        for start, end, block in iter_tagged(hir_text, "arguments"):
            args = list(iter_tagged(block, "argument"))
            if len(args) == 2 and "copy" in block:
                hir_text = hir_text[:start] + f"(arguments (argument #nil #true #nil {pair_expr} (span 0 0)))" + hir_text[end:]
                replaced = True
                break
        assert replaced, "could not locate bump_two copy arguments in HIR"

        em = subprocess.run([PLUGIN, "emit", "-"], input=hir_text.encode("utf-8"), capture_output=True)
        assert em.returncode == 0, f"emit failed for spread_copy: {em.stderr.decode()}"
        wasm_path = tmp_dir / "spread_copy.wasm"
        wasm_path.write_bytes(em.stdout)
        for host_mjs in [RUNTIME_DIR / "host.mjs", RUNTIME_DIR / "browser.mjs"]:
            out = run_node_wasm(host_mjs, wasm_path)
            assert out == "32 2 1\n", f"spread_copy ({host_mjs.name}) expected '32 2 1\\n', got {out!r}"
    print("[PASS] spread copy-param isolation (2 hosts)")


def test_host_emit_import_contract():
    """Every __faber_rt_v1_* import registered in module_builder.fab must exist on core.mjs."""
    builder = (WASM_DIR / "src" / "module_builder.fab").read_text(encoding="utf-8")
    host = (RUNTIME_DIR / "core.mjs").read_text(encoding="utf-8")
    import re

    admitted = sorted(set(re.findall(r'"(__faber_rt_v1_[A-Za-z0-9_]+)"', builder)))
    implemented = set(re.findall(r"(__faber_rt_v1_[A-Za-z0-9_]+)\s*\(", host))
    missing = [s for s in admitted if s not in implemented]
    host_only = sorted(s for s in implemented if s not in admitted)
    unexpected_host_only = [s for s in host_only if s not in HOST_ONLY_ALLOWLIST]
    assert admitted, "no emit-admitted faber_rt_v1 imports found in module_builder.fab"
    assert not missing, f"host missing emit-admitted imports: {missing}"
    assert not unexpected_host_only, (
        f"host-only rows not on allowlist (admit or document): {unexpected_host_only}"
    )
    print(
        f"[PASS] host↔emit contract: {len(admitted)} admitted, "
        f"{len(host_only)} host-only allowlisted ({', '.join(host_only) or 'none'})"
    )


if __name__ == "__main__":
    args = set(sys.argv[1:])
    strict_reduced_local = "--strict-reduced-local" in args
    if "--only-diamond" in args:
        test_diamond_import_resolution(strict_reduced_local=strict_reduced_local)
        test_diamond_exported_answers_and_refusals()
        test_cli_reduced_package_dispatch()
        print("DIAMOND IMPORT RESOLUTION CHECK COMPLETED!")
        sys.exit(0)
    test_host_emit_import_contract()
    test_refusal_categories_source()
    test_capabilities()
    test_fixtures_parity()
    test_bounded_array_capacity_traps()
    test_spread_copy_param_isolation()
    test_regex_replace_failable_closure()
    test_json_genus_corpus()
    test_extra_types_corpus()
    test_copy_heap_and_text_store_read()
    test_json_struct_map_and_option_some_null()
    test_issue_576_regressions()
    test_issue_578_regressions()
    test_refusal()
    test_browser_seams_and_fail_closed()
    test_host_diagnostics()
    test_display_valor()
    test_bulk_bits_and_generics()
    test_cli_and_exit()
    test_ascii_pack_and_numerus()
    test_slices_modular_conv()
    test_signed_wrapping_list_conv()
    test_decimal_and_wide()
    test_wave6_shifts_divisa_and_bytes_display()
    test_d64_ranged_and_fixes()
    test_wave7_collections_loops()
    test_wave7_pr3_regressions()
    test_wave8_abi_aggregates()
    test_wave8_core_and_fixes()
    test_wave8_loops_math()
    test_wave9_sinks_and_ops()
    test_wave9_ops_and_collections()
    test_wave10_range_and_ops()
    test_wave10_ops_and_verify()
    test_wave11_ops_and_graph()
    test_wave10_vector_polish_and_hooks()
    test_wave11_lists_and_burndown()
    test_vector_and_matrix()
    test_vector_matrix_host_abi()
    test_display_and_inf()
    test_tensor_support()
    test_radix_traps_wide()
    test_wave4_traps_coalesce_convassign_loops()
    test_wave5_generics_copy_conv_wrapping()
    test_call_answer_routes()
    test_session_equality()
    test_console_io()
    test_pair_elision()
    test_pair_elision_runtime()
    test_host_counters()
    test_display_tokens()
    test_arena_memory()
    test_memory_probe_smoke()
    test_checked_i64_arith()
    test_package_and_library_linking()
    test_diamond_import_resolution(strict_reduced_local=strict_reduced_local)
    test_diamond_exported_answers_and_refusals()
    test_cli_reduced_package_dispatch()
    test_multifile_sibling_class_export()
    test_rss_budget_multifile()
    print("ALL WASM VERIFICATION TESTS PASSED!")
