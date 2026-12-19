#!/usr/bin/env python3
"""End-to-end verification suite for faber-emit-wasm and its unified JS host."""

import json
import os
import pathlib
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
    assert cap["input_tiers"] == ["hir"], cap
    assert cap["schema_versions"]["hir"] == 168, cap
    print("[PASS] capabilities handshake")


def test_fixtures_parity():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        for name in [
            "console_sink",
            "arithmetic",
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
            "wide_when_join",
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
        ("reject_interface", "wasm_unsupported_item"),
        ("reject_record_eq", "wasm_unsupported_binop"),
        ("reject_float_option", "wasm_unsupported_option"),
        ("reject_inf_bigint", "wasm_unsupported_inf"),
        ("reject_inf_arith", "wasm_unsupported_inf"),
        ("reject_unsupported_type", "wasm_unsupported_type"),
    ]:
        fab = FIX_DIR / f"{name}.fab"
        hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab)], capture_output=True, check=True)
        em = subprocess.run([PLUGIN, "emit", "-"], input=hir.stdout, capture_output=True)
        assert em.returncode == 2, f"expected exit 2 for {name}, got {em.returncode}"
        refusal = json.loads(em.stderr.decode().strip().splitlines()[-1])
        assert refusal["kind"] == "refusal", refusal
        assert refusal["target"] == "wasm", refusal
        assert refusal["issue"] == expected_issue, refusal
        print(f"[PASS] {name}.fab refused cleanly (exit 2, issue={refusal['issue']})")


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
            "@ public\nconst int VERSION = 2\n\n"
            "@ public\nenum UnusedMode {\n    Fast,\n    Slow\n}\n\n"
            "@ public\nunion Status {\n    Idle,\n    Ready { int code string label }\n}\n\n"
            "@ public\nfn make_ready(int code, string label) → Status {\n    return variant Ready { code ← code, label ← label }\n}\n\n"
            "@ public\nclass NodeRef {\n    let string id\n    mut string text\n}\n\n"
            'fn format_pair(string id, string text) → string {\n    return "§=§"(id, text)\n}\n\n'
            "@ public\nfn make_ref(string id, string text) → NodeRef {\n    return NodeRef { id ← id, text ← text }\n}\n\n"
            "@ public\nfn describe(NodeRef r) → string {\n    return format_pair(r.id, r.text)\n}\n\n"
            "@ public\nfn set_text(string id, string text) → void {\n"
            "    let string ? ← call 'runtime:dom_set_text' ([id, text]) ↦ string\n}\n\n"
            "@ public\nfn unused_async() async → int {\n    return 99\n}\n",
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
            "@ public\nconst int BASE = 10\n\n"
            "@ public\nclass Box {\n    mut int val\n}\n\n"
            "@ public\nfn wrap(int x) → Box {\n    return Box { val ← x + BASE }\n}\n",
            encoding="utf-8",
        )
        (app / "src" / "helper.fab").write_text(
            '+++ toml\nlocale = "en"\n\n[routes]\nui = "@demo/ui"\n\n+++ faber\n'
            'import from "./shared"\n'
            'import from "mylib:dom"\n\n'
            "@ public\nconst int FACTOR = 3\n\n"
            "@ public\nclass Pair {\n    mut int a\n    let int b\n}\n\n"
            "@ public\nfn init() → int {\n    return FACTOR * shared.BASE\n}\n\n"
            "@ public\nfn make_pair(int x) → Pair {\n"
            "    let shared.Box bx ← shared.wrap(x)\n"
            "    return Pair { a ← bx.val * FACTOR, b ← dom.VERSION }\n}\n\n"
            "@ public\nfn make_greeting(string name) → dom.NodeRef {\n"
            '    return dom.make_ref("#greet", "hi " + name)\n}\n\n'
            "@ answer 'ui:double'\n"
            "fn handle_double(int x) → int {\n    return x * 2 + shared.BASE\n}\n",
            encoding="utf-8",
        )
        (app / "src" / "main.fab").write_text(
            '+++ toml\nlocale = "en"\n\n[routes]\nui = "@demo/ui"\n\n+++ faber\n'
            'import from "norma:console"\n'
            'import from "./helper" let h\n'
            'import from "mylib:dom" let dom\n'
            'import from "mylib:dom" let { VERSION, NodeRef, describe, set_text }\n\n'
            "fn init() → int {\n    return h.init() + 1\n}\n\n"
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
            "    let int doubled ← call 'ui:double' (7) ↦ int\n"
            "    let int total ← init() + p.a + p.b + VERSION + doubled\n"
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

        print(
            f"[PASS] package + library linking: {len(em_pkg.stdout)}B pkg .wasm & "
            f"{len(em_single.stdout)}B single .wasm (host.mjs & browser.mjs + confinement refusal)"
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
            "@ public\nclass Item {\n    let int id\n    mut string label\n    let f64 score\n}\n"
            "@ public\nfn make_item(int id, string label, f64 score) → Item {\n"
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
                lines.append(f"@ public\nfn compute_{m}_{f}(int x, string tag) → int {{")
                lines.append(
                    f'    let Item r ← common.make_item(x + {f}, tag + ":{m}:{f}", (x ↦ f64) * 1.5)'
                )
                lines.append("    mut int acc ← r.id")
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
        main_lines.append("main {\n    mut int total ← 0")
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
    test_host_emit_import_contract()
    test_capabilities()
    test_fixtures_parity()
    test_refusal()
    test_browser_seams_and_fail_closed()
    test_call_answer_routes()
    test_host_counters()
    test_memory_probe_smoke()
    test_package_and_library_linking()
    test_multifile_sibling_class_export()
    test_rss_budget_multifile()
    print("ALL WASM VERIFICATION TESTS PASSED!")
