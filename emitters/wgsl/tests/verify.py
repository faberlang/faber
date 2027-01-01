#!/usr/bin/env python3
"""Verification suite for faber-emit-wgsl."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FABER = os.environ.get("FABER", "faber")
LIBRARY_HOME = os.environ.get("FABER_LIBRARY_HOME", "native")
PLUGIN = os.environ.get("FABER_EMIT_WGSL_BIN", "faber-emit-wgsl")
NAGA = shutil.which("naga")

KIR_FIXTURES = (
    ("flat_copy", 64, False),
    ("nondiv_transform", 70, True),
)

TOKEN_RE = re.compile(r'\s*(?:([()])|"((?:\\.|[^"\\])*)"|([^\s()"]+))')


def expected_hir_schema() -> int:
    envelope = (ROOT.parents[1] / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


def run(cmd, stdin_text=None):
    return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True)


def emit_hir(fab_path: Path) -> str:
    res = run([FABER, "emit", "--target", "hir", str(fab_path)])
    assert res.returncode == 0, f"faber emit hir failed for {fab_path}: {res.stderr}"
    return res.stdout


def emit_kir(fab_path: Path) -> str:
    cmd = [FABER, "emit"]
    if LIBRARY_HOME:
        cmd.extend(["--library-home", LIBRARY_HOME])
    cmd.extend(["-t", "kir", "--kir-target", "wgsl", str(fab_path)])
    res = run(cmd)
    assert res.returncode == 0, f"faber emit kir failed for {fab_path}: {res.stderr}"
    return res.stdout


def emit_wgsl(hir_text: str):
    res = run([PLUGIN, "emit"], stdin_text=hir_text)
    return res.returncode, res.stdout, res.stderr


def parse_sexp(text: str):
    tokens = []
    pos = 0
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m:
            raise ValueError(f"unexpected character in sexp at offset {pos}")
        pos = m.end()
        if m.group(1):
            tokens.append(m.group(1))
        elif m.group(2) is not None:
            tokens.append(("str", json.loads('"' + m.group(2) + '"')))
        elif m.group(3):
            tokens.append(("sym", m.group(3)))

    idx = 0

    def read_form():
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        if tok == "(":
            out = []
            while tokens[idx] != ")":
                out.append(read_form())
            idx += 1
            return out
        if tok == ")":
            raise ValueError("unexpected ')'")
        return tok

    form = read_form()
    if idx != len(tokens):
        raise ValueError("trailing tokens in sexp")
    return form


def decode_kir_value(form):
    if isinstance(form, tuple):
        kind, val = form
        if kind == "sym" and val == "null":
            return None
        return val
    head = form[0][1]
    if head == "object":
        return {entry[0][1]: decode_kir_value(entry[1]) for entry in form[1:]}
    if head == "array":
        return [decode_kir_value(item) for item in form[1:]]
    if head == "string":
        return form[1][1]
    if head == "number":
        raw = form[1][1]
        return float(raw) if "." in raw or "e" in raw.lower() else int(raw)
    if head == "null":
        return None
    raise ValueError(f"unexpected KIR wire head: {head}")


def extract_kir_programs(doc_text: str):
    marker = "+++ sexp kir"
    assert marker in doc_text, "missing +++ sexp kir section header"
    section = doc_text.split(marker, 1)[1].strip()
    root = parse_sexp(section)
    assert root and root[0] == ("sym", "kir-programs"), "expected (kir-programs ...) root"
    programs = []
    for entry in root[1:]:
        assert entry[0] == ("sym", "kir"), "expected (kir ...) entry"
        programs.append(decode_kir_value(entry[1]))
    return programs


def walk_kir_body(node, flags):
    if isinstance(node, dict):
        if "Load" in node and isinstance(node["Load"], dict):
            src = node["Load"].get("from")
            if isinstance(src, dict) and "Buffer" in src:
                flags["load"] = True
        if "Store" in node and isinstance(node["Store"], dict):
            dst = node["Store"].get("target")
            if isinstance(dst, dict) and "Buffer" in dst:
                flags["store"] = True
        if "If" in node:
            flags["guard"] = True
        for val in node.values():
            walk_kir_body(val, flags)
    elif isinstance(node, list):
        for item in node:
            walk_kir_body(item, flags)


def verify_kir_doc(doc_text: str, name: str, min_elements: int, expect_guard: bool):
    programs = extract_kir_programs(doc_text)
    assert len(programs) == 1, f"{name}: expected 1 KIR program, got {len(programs)}"
    prog = programs[0]
    descriptor = json.loads(prog["target"])
    assert descriptor["id"] == "wgsl" and descriptor["kind"] == "wgsl", f"{name}: wrong target descriptor"
    assert prog["program"]["target"] == "wgsl", f"{name}: expected target wgsl, got {prog['program']['target']}"
    stages = prog["program"]["stages"]
    assert len(stages) == 1, f"{name}: expected 1 stage, got {len(stages)}"
    stage = stages[0]

    work = stage["work"]
    assert "Kernel" in work, f"{name}: expected Kernel stage"
    kernel = work["Kernel"]
    assert kernel["domain"] == "Lane", f"{name}: expected Lane domain, got {kernel['domain']}"

    launch = stage["launch"]
    grid = [dim["Literal"] for dim in launch["grid"]]
    workgroup = [dim["Literal"] for dim in launch["workgroup"]]
    assert len(grid) == 3 and all(isinstance(d, int) and d > 0 for d in grid), f"{name}: invalid grid {grid}"
    assert len(workgroup) == 3 and all(isinstance(d, int) and d > 0 for d in workgroup), f"{name}: invalid workgroup {workgroup}"
    launched = grid[0] * workgroup[0]
    if expect_guard:
        assert launched > min_elements, f"{name}: expected partial tail launch > {min_elements}, got {launched}"
    else:
        assert launched == min_elements, f"{name}: expected exact launch == {min_elements}, got {launched}"

    accesses = {p["Buffer"]["access"] for p in kernel["params"] if isinstance(p, dict) and "Buffer" in p}
    assert "Read" in accesses, f"{name}: missing Read buffer param"
    assert accesses & {"ReadWrite", "Write"}, f"{name}: missing writable buffer param"

    flags = {"load": False, "store": False, "guard": False}
    walk_kir_body(kernel["body"], flags)
    assert flags["load"], f"{name}: missing buffer Load operation"
    assert flags["store"], f"{name}: missing buffer Store operation"
    if expect_guard:
        assert flags["guard"], f"{name}: expected partial-workgroup If guard"


def check_kir_fixtures():
    kir_dir = ROOT / "tests" / "fixtures" / "kir"
    for name, min_elements, expect_guard in KIR_FIXTURES:
        fab_path = kir_dir / f"{name}.fab"
        kir_path = kir_dir / f"{name}.kir"
        verify_kir_doc(kir_path.read_text(), name, min_elements, expect_guard)
        live = emit_kir(fab_path)
        verify_kir_doc(live, f"{name} (live)", min_elements, expect_guard)
        print(f"PASS kir fixture: {name}")


def check_hir_plugin():
    # 1. Capabilities handshake
    cap = run([PLUGIN, "capabilities"])
    assert cap.returncode == 0, f"capabilities failed: {cap.stderr}"
    meta = json.loads(cap.stdout)
    assert meta["protocol_version"] == 1
    assert meta["target"] == "wgsl"
    assert meta["output_extension"] == "wgsl"
    assert meta["input_tiers"] == ["hir"]
    assert meta["schema_versions"] == {"hir": expected_hir_schema()}, meta
    assert "kir" not in meta["input_tiers"]
    assert "kir_target" not in meta
    print("PASS capabilities handshake")

    # 1a. Default HIR route refuses a KIR document without guessing
    kir_sample = ROOT / "tests" / "fixtures" / "kir" / "flat_copy.kir"
    rc, out, err = emit_wgsl(kir_sample.read_text())
    assert rc == 65, f"expected section error rc=65 for KIR on default HIR route, got {rc}"
    assert out == "", f"expected empty stdout on refusal, got {out!r}"
    payload = json.loads(err.strip().splitlines()[-1])
    assert payload["kind"] == "refusal"
    assert payload["target"] == "wgsl"
    assert payload["issue"] == "wgsl_section_error"
    assert payload["shape"] == "hir-section"
    print("PASS default HIR route refuses KIR document")

    # 1b. Host-to-plugin dispatch via `faber emit --target wgsl`
    sample = sorted((ROOT / "tests" / "fixtures" / "run").glob("*.fab"))[0]
    plugin_path = shutil.which(PLUGIN) if not os.path.isabs(PLUGIN) else PLUGIN
    if plugin_path:
        env = dict(os.environ)
        env["PATH"] = f"{Path(plugin_path).parent}:{env.get('PATH', '')}"
        host = subprocess.run([FABER, "emit", "--target", "wgsl", str(sample)], text=True, capture_output=True, env=env)
        assert host.returncode == 0, f"faber emit --target wgsl failed: {host.stderr}"
        assert "@compute @workgroup_size(1)" in host.stdout
        print(f"PASS host dispatch: faber emit --target wgsl {sample.name}")

    # 2. Valid WGSL shader fixtures
    for fab in sorted((ROOT / "tests" / "fixtures" / "run").glob("*.fab")):
        hir_text = emit_hir(fab)
        rc, wgsl_code, err = emit_wgsl(hir_text)
        assert rc == 0, f"{fab.name} failed rc={rc}: {err}"
        assert "@compute @workgroup_size(1)" in wgsl_code
        assert "fn main()" in wgsl_code
        if NAGA:
            with tempfile.TemporaryDirectory() as td:
                wg_file = Path(td) / "shader.wgsl"
                wg_file.write_text(wgsl_code)
                v = run([NAGA, str(wg_file)])
                assert v.returncode == 0, f"naga validation failed on {fab.name}: {v.stderr}\n{wgsl_code}"
        print(f"PASS run fixture: {fab.name}")

    # 2b. Helper-only WGSL shader fixtures (no main entry block)
    for fab in sorted((ROOT / "tests" / "fixtures" / "helper").glob("*.fab")):
        hir_text = emit_hir(fab)
        rc, wgsl_code, err = emit_wgsl(hir_text)
        assert rc == 0, f"{fab.name} failed rc={rc}: {err}"
        assert "fn scale_bias(" in wgsl_code
        assert "@compute @workgroup_size(1)" not in wgsl_code
        assert "fn main()" not in wgsl_code
        if NAGA:
            with tempfile.TemporaryDirectory() as td:
                wg_file = Path(td) / "shader.wgsl"
                wg_file.write_text(wgsl_code)
                v = run([NAGA, str(wg_file)])
                assert v.returncode == 0, f"naga validation failed on {fab.name}: {v.stderr}\n{wgsl_code}"
        print(f"PASS helper fixture: {fab.name}")

    # 3. Fail-closed refusal fixtures (including 64-bit int and 64-bit float)
    for fab in sorted((ROOT / "tests" / "fixtures" / "reject").glob("*.fab")):
        hir_text = emit_hir(fab)
        rc, _, err = emit_wgsl(hir_text)
        assert rc == 2, f"expected refusal rc=2 for {fab.name}, got {rc}"
        payload = json.loads(err.strip().splitlines()[-1])
        assert payload["kind"] == "refusal"
        assert payload["target"] == "wgsl"
        print(f"PASS reject fixture: {fab.name} -> {payload['shape']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kir-only", action="store_true", help="only verify WGSL-target KIR lane fixtures")
    args = parser.parse_args()

    check_kir_fixtures()
    if args.kir_only:
        print("ALL PASS (kir fixtures verified)")
        return 0

    check_hir_plugin()
    print(f"ALL PASS (naga={'verified' if NAGA else 'skipped - not installed'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
