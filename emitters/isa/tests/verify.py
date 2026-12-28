#!/usr/bin/env python3
"""Smoke- and native-entry-test real ISA object generation from schema-1 LIR documents."""

import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = Path(os.environ.get("ISA", ROOT / "target" / "faber-emit-isa"))
FIXTURE = ROOT / "tests" / "fixtures" / "add-checked.lir"

ENTRY_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int32_t __faber_program_entry_v1(void *arena);

static void *g_expected_arena = NULL;
static char g_tok_true[256];
static char g_tok_false[256];
static char g_tok_none[256];
static char g_tok_tuple[256];
static int64_t g_len_true = -1;
static int64_t g_len_false = -1;
static int64_t g_len_none = -1;
static int64_t g_len_tuple = -1;
static int g_tokens_installed = 0;

static void copy_tok(char *dst, size_t cap, int64_t *out_len, const uint8_t *ptr, int64_t len) {
    *out_len = len;
    if (len == 0) {
        if (ptr != NULL) {
            fprintf(stderr, "harness: expected null pointer for empty token\n");
            exit(91);
        }
        dst[0] = '\0';
        return;
    }
    if (len < 0 || (size_t)len >= cap || ptr == NULL) {
        fprintf(stderr, "harness: invalid token slice len=%lld ptr=%p\n", (long long)len, (void *)ptr);
        exit(92);
    }
    memcpy(dst, ptr, (size_t)len);
    dst[len] = '\0';
}

void __faber_clif_v1_set_display_tokens(
    void *arena,
    const uint8_t *t_ptr, int64_t t_len,
    const uint8_t *f_ptr, int64_t f_len,
    const uint8_t *n_ptr, int64_t n_len,
    const uint8_t *u_ptr, int64_t u_len
) {
    if (arena != g_expected_arena) {
        fprintf(stderr, "harness: set_display_tokens arena mismatch\n");
        exit(90);
    }
    copy_tok(g_tok_true, sizeof(g_tok_true), &g_len_true, t_ptr, t_len);
    copy_tok(g_tok_false, sizeof(g_tok_false), &g_len_false, f_ptr, f_len);
    copy_tok(g_tok_none, sizeof(g_tok_none), &g_len_none, n_ptr, n_len);
    copy_tok(g_tok_tuple, sizeof(g_tok_tuple), &g_len_tuple, u_ptr, u_len);
    g_tokens_installed = 1;
}

void __faber_clif_v1_trap(void *arena, const uint8_t *msg, int64_t len) {
    if (arena != g_expected_arena) {
        fprintf(stderr, "harness: trap arena mismatch\n");
        exit(93);
    }
    if (g_tokens_installed) {
        printf("tokens=%s|%s|%s|%s\n", g_tok_true, g_tok_false, g_tok_none, g_tok_tuple);
        fflush(stdout);
    }
    if (msg != NULL && len > 0) {
        fprintf(stderr, "error: ");
        fwrite(msg, 1, (size_t)len, stderr);
        fprintf(stderr, "\n");
    }
    fflush(stderr);
    exit(70);
}

int main(int argc, char **argv) {
    uintptr_t arena_val = 42;
    if (argc > 1) {
        arena_val = (uintptr_t)strtoull(argv[1], NULL, 10);
    }
    g_expected_arena = (void *)arena_val;
    int32_t status = __faber_program_entry_v1(g_expected_arena);
    if (!g_tokens_installed) {
        fprintf(stderr, "harness: display tokens were not installed\n");
        return 94;
    }
    printf("tokens=%s|%s|%s|%s\n", g_tok_true, g_tok_false, g_tok_none, g_tok_tuple);
    fflush(stdout);
    return status;
}
"""


def run(*args, input_bytes=None, expected=0):
    payload = FIXTURE.read_bytes() if input_bytes is None else input_bytes
    result = subprocess.run(args, input=payload, capture_output=True, timeout=30)
    assert result.returncode == expected, (
        args,
        result.returncode,
        result.stdout[:200],
        result.stderr.decode(errors="replace"),
    )
    return result


def lir_main(name, params_sig, block_params, ret_spec, body="", extra_fns="", extra_entries=""):
    return (
        f"+++ sexp lir\n"
        f'(lir (schema 1) (name "{name}")\n'
        f'  (entries (entry main "main" fn0){extra_entries})\n'
        f"  (functions\n"
        f'    (fn fn0 "main" (sig (cc fast) (params{params_sig}) (rets{ret_spec}))\n'
        f"      (block bb0{block_params}\n"
        f"{body}"
        f"      ))\n"
        f"{extra_fns}"
        f"  ))\n"
    ).encode()


def parse_nm(tool, obj_path):
    out = subprocess.check_output([tool, str(obj_path)], text=True, timeout=30)
    syms = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            syms[parts[1]] = parts[0]
        elif len(parts) >= 3:
            syms[parts[2]] = parts[1]
    return syms


def check_entry_symbols(obj_path, arch, expect_trap_ref, expect_user_main_mangled=False):
    nm_tool = shutil.which("llvm-nm") or shutil.which("nm")
    assert nm_tool is not None, "missing llvm-nm / nm"
    syms = parse_nm(nm_tool, obj_path)
    if arch == "aarch64-apple-darwin":
        assert "_main" not in syms, f"Mach-O object must not define _main: {syms}"
        assert "main" not in syms, f"Mach-O object must not define main: {syms}"
        assert syms.get("___faber_program_entry_v1") == "T", syms
        assert syms.get("___faber_entry_body") == "t", syms
        assert syms.get("___faber_clif_v1_set_display_tokens") == "U", syms
        if expect_trap_ref:
            assert syms.get("___faber_clif_v1_trap") == "U", syms
        if expect_user_main_mangled:
            assert syms.get("_faber_user_main") == "T", syms
    else:
        assert "main" not in syms, f"ELF64 object must not define main: {syms}"
        assert syms.get("__faber_program_entry_v1") == "T", syms
        assert syms.get("__faber_entry_body") == "t", syms
        assert syms.get("__faber_clif_v1_set_display_tokens") == "U", syms
        if expect_trap_ref:
            assert syms.get("__faber_clif_v1_trap") == "U", syms
        if expect_user_main_mangled:
            assert syms.get("faber_user_main") == "T", syms

    objdump = shutil.which("llvm-objdump")
    if objdump is not None:
        dis = subprocess.check_output([objdump, "-dr", str(obj_path)], text=True, timeout=30)
        if arch == "aarch64-apple-darwin":
            assert "ARM64_RELOC_BRANCH26\t___faber_clif_v1_set_display_tokens" in dis, dis
            assert "ARM64_RELOC_BRANCH26\t___faber_entry_body" in dis, dis
            if expect_trap_ref:
                assert "ARM64_RELOC_BRANCH26\t___faber_clif_v1_trap" in dis, dis
        else:
            assert "R_X86_64_PLT32\t__faber_clif_v1_set_display_tokens-0x4" in dis, dis
            assert "R_X86_64_PLT32\t__faber_entry_body-0x4" in dis, dis
            if expect_trap_ref:
                assert "R_X86_64_PLT32\t__faber_clif_v1_trap-0x4" in dis, dis
                assert "cmpq\t$0xff, %rax" in dis, dis
                assert "ja\t" in dis, dis
                assert "ud2" in dis, dis


def test_entry_contracts(tmpdir):
    nm_tool = shutil.which("llvm-nm") or shutil.which("nm")
    cases = [
        ("void_no_arena", lir_main("void_no_arena", "", "", "", "        (ret)\n"), False, 0, None, []),
        ("void_arena", lir_main("void_arena", " ptr", " (params (v0 ptr))", "", "        (ret)\n"), False, 0, None, []),
        (
            "exit_i64_0",
            lir_main(
                "exit_i64_0",
                " ptr",
                " (params (v0 ptr))",
                " i64",
                "        (inst (res (v1 i64)) (const (i64 +0)))\n        (ret v1)\n",
            ),
            True,
            0,
            None,
            [],
        ),
        (
            "exit_i64_42",
            lir_main(
                "exit_i64_42",
                " ptr",
                " (params (v0 ptr))",
                " i64",
                "        (inst (res (v1 i64)) (const (i64 +42)))\n        (ret v1)\n",
            ),
            True,
            42,
            None,
            [],
        ),
        (
            "exit_i64_255",
            lir_main(
                "exit_i64_255",
                " ptr",
                " (params (v0 ptr))",
                " i64",
                "        (inst (res (v1 i64)) (const (i64 +255)))\n        (ret v1)\n",
            ),
            True,
            255,
            None,
            [],
        ),
        (
            "exit_i64_neg1",
            lir_main(
                "exit_i64_neg1",
                " ptr",
                " (params (v0 ptr))",
                " i64",
                "        (inst (res (v1 i64)) (const (i64 -1)))\n        (ret v1)\n",
            ),
            True,
            70,
            "error: main exit code outside 0..255",
            [],
        ),
        (
            "exit_i64_256",
            lir_main(
                "exit_i64_256",
                " ptr",
                " (params (v0 ptr))",
                " i64",
                "        (inst (res (v1 i64)) (const (i64 +256)))\n        (ret v1)\n",
            ),
            True,
            70,
            "error: main exit code outside 0..255",
            [],
        ),
        (
            "exit_i32_42",
            lir_main(
                "exit_i32_42",
                " ptr",
                " (params (v0 ptr))",
                " i32",
                "        (inst (res (v1 i32)) (const (i32 +42)))\n        (ret v1)\n",
            ),
            True,
            42,
            None,
            [],
        ),
        (
            "exit_i32_neg1",
            lir_main(
                "exit_i32_neg1",
                " ptr",
                " (params (v0 ptr))",
                " i32",
                "        (inst (res (v1 i32)) (const (i32 -1)))\n        (ret v1)\n",
            ),
            True,
            70,
            "error: main exit code outside 0..255",
            [],
        ),
        (
            "exit_i32_256",
            lir_main(
                "exit_i32_256",
                " ptr",
                " (params (v0 ptr))",
                " i32",
                "        (inst (res (v1 i32)) (const (i32 +256)))\n        (ret v1)\n",
            ),
            True,
            70,
            "error: main exit code outside 0..255",
            [],
        ),
        (
            "arena_threaded_to_body",
            lir_main(
                "arena_threaded_to_body",
                " ptr",
                " (params (v0 ptr))",
                " i64",
                "        (inst (res (v1 i64)) (convert bitcast v0 i64))\n        (ret v1)\n",
            ),
            True,
            73,
            None,
            [],
        ),
        (
            "user_export_named_main",
            lir_main(
                "user_export_named_main",
                "",
                "",
                "",
                "        (ret)\n",
                extra_fns='    (fn fn1 "main" (sig (cc fast) (params) (rets i32))\n      (block bb0\n        (inst (res (v0 i32)) (const (i32 +7)))\n        (ret v0)))\n',
                extra_entries=' (entry export "main" fn1)',
            ),
            False,
            0,
            None,
            [],
        ),
        (
            "user_fn_named_write",
            lir_main(
                "user_fn_named_write",
                "",
                "",
                "",
                "        (inst (res (v0 i32)) (call fn1))\n        (ret)\n",
                extra_fns='    (fn fn1 "write" (sig (cc fast) (params) (rets i32))\n      (block bb0\n        (inst (res (v0 i32)) (const (i32 +9)))\n        (ret v0)))\n',
                extra_entries=' (entry export "write" fn1)',
            ),
            False,
            0,
            None,
            [],
        ),
    ]

    token_cases = [
        ("default_en", [], "true|false|none|tuple"),
        (
            "latin",
            ["--token-true", "verum", "--token-false", "falsum", "--token-none", "nihil", "--token-tuple", "iuncta"],
            "verum|falsum|nihil|iuncta",
        ),
        (
            "utf8_ja",
            ["--token-true", "真", "--token-false", "仮", "--token-none", "無", "--token-tuple", "組"],
            "真|仮|無|組",
        ),
        (
            "empty_token",
            ["--token-true", "", "--token-false", "f", "--token-none", "n", "--token-tuple", "t"],
            "|f|n|t",
        ),
    ]

    host_arch = None
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        host_arch = "aarch64-apple-darwin"
    elif platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64"):
        host_arch = "x86_64-unknown-linux-gnu"
    can_run_native = host_arch is not None and shutil.which("cc") is not None
    harness_obj = None
    if can_run_native:
        harness_c = tmpdir / "entry_harness.c"
        harness_c.write_text(ENTRY_HARNESS_C)
        harness_obj = tmpdir / "entry_harness.o"
        subprocess.run(["cc", "-c", "-O2", "-o", str(harness_obj), str(harness_c)], check=True, timeout=30)

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        for opt in ("none", "basic"):
            for name, payload, has_ret, expected_rc, expected_err, extra_flags in cases:
                res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, *extra_flags, input_bytes=payload)
                obj_path = tmpdir / f"{name}-{arch}-{opt}.o"
                obj_path.write_bytes(res.stdout)
                check_entry_symbols(
                    obj_path,
                    arch,
                    expect_trap_ref=has_ret,
                    expect_user_main_mangled=(name == "user_export_named_main"),
                )
                if name == "user_fn_named_write":
                    syms = parse_nm(nm_tool, obj_path)
                    if arch == "aarch64-apple-darwin":
                        assert "_write" not in syms and "write" not in syms, syms
                        assert syms.get("_faber_fn_write") == "t", syms
                    else:
                        assert "write" not in syms, syms
                        assert syms.get("faber_fn_write") == "t", syms
                if can_run_native and arch == host_arch:
                    exe_path = tmpdir / f"{name}-{opt}"
                    subprocess.run(["cc", "-o", str(exe_path), str(obj_path), str(harness_obj)], check=True, timeout=30)
                    arena_arg = "73" if name == "arena_threaded_to_body" else "42"
                    proc = subprocess.run([str(exe_path), arena_arg], capture_output=True, text=True, timeout=30)
                    assert proc.returncode == expected_rc, (name, opt, proc.returncode, proc.stdout, proc.stderr)
                    assert "tokens=true|false|none|tuple" in proc.stdout, (name, opt, proc.stdout)
                    if expected_err is not None:
                        assert proc.stderr.strip() == expected_err, (name, opt, proc.stderr)
                    else:
                        assert proc.stderr == "", (name, opt, proc.stderr)

            for tok_name, tok_flags, expected_tokens in token_cases:
                payload = lir_main(
                    "tok_test",
                    " ptr",
                    " (params (v0 ptr))",
                    " i64",
                    "        (inst (res (v1 i64)) (const (i64 +19)))\n        (ret v1)\n",
                )
                res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, *tok_flags, input_bytes=payload)
                obj_path = tmpdir / f"tok-{tok_name}-{arch}-{opt}.o"
                obj_path.write_bytes(res.stdout)
                check_entry_symbols(obj_path, arch, expect_trap_ref=True)
                if can_run_native and arch == host_arch:
                    exe_path = tmpdir / f"tok-{tok_name}-{opt}"
                    subprocess.run(["cc", "-o", str(exe_path), str(obj_path), str(harness_obj)], check=True, timeout=30)
                    proc = subprocess.run([str(exe_path), "42"], capture_output=True, text=True, timeout=30)
                    assert proc.returncode == 19, (tok_name, opt, proc.returncode, proc.stdout, proc.stderr)
                    assert proc.stdout.strip() == f"tokens={expected_tokens}", (tok_name, opt, proc.stdout)
                    assert proc.stderr == "", (tok_name, opt, proc.stderr)

    # Confirm non-main export fixture keeps its export symbol and does not synthesize the adapter.
    for arch, exp_sym in [("aarch64-apple-darwin", "_add_checked"), ("x86_64-unknown-linux-gnu", "add_checked")]:
        res = run(str(PLUGIN), "emit", "--arch", arch)
        obj_path = tmpdir / f"add-checked-syms-{arch}.o"
        obj_path.write_bytes(res.stdout)
        syms = parse_nm(nm_tool, obj_path)
        assert syms.get(exp_sym) == "T", syms
        assert "main" not in syms and "_main" not in syms, syms
        assert "__faber_program_entry_v1" not in syms and "___faber_program_entry_v1" not in syms, syms

    # Confirm standalone unexported function named like an imported libc symbol is prefixed and local.
    import_collide_doc = (
        b'+++ sexp lir\n'
        b'(lir (schema 1) (name "import_collide")\n'
        b'  (imports\n'
        b'    (import imp0 "write" (sig (cc c) (params i32 ptr i64) (rets i64))))\n'
        b'  (entries (entry export "call_both" fn1))\n'
        b'  (functions\n'
        b'    (fn fn0 "write" (sig (cc fast) (params) (rets i64))\n'
        b'      (block bb0\n'
        b'        (inst (res (v0 i64)) (const (i64 +1)))\n'
        b'        (ret v0)))\n'
        b'    (fn fn1 "call_both" (sig (cc fast) (params i32 ptr i64) (rets i64))\n'
        b'      (block bb0 (params (v0 i32) (v1 ptr) (v2 i64))\n'
        b'        (inst (res (v3 i64)) (call.import imp0 v0 v1 v2))\n'
        b'        (inst (res (v4 i64)) (call fn0))\n'
        b'        (inst (res (v5 i64)) (int add v3 v4))\n'
        b'        (ret v5)))))\n'
    )
    for arch, imp_sym, local_sym, exp_sym in [
        ("aarch64-apple-darwin", "_write", "_faber_fn_write", "_call_both"),
        ("x86_64-unknown-linux-gnu", "write", "faber_fn_write", "call_both"),
    ]:
        res = run(str(PLUGIN), "emit", "--arch", arch, input_bytes=import_collide_doc)
        obj_path = tmpdir / f"import-collide-{arch}.o"
        obj_path.write_bytes(res.stdout)
        syms = parse_nm(nm_tool, obj_path)
        assert syms.get(imp_sym) == "U", syms
        assert syms.get(local_sym) == "t", syms
        assert syms.get(exp_sym) == "T", syms

    # Confirm generated names avoid colliding with an import named `faber_fn_write`
    # both with `main` (executable) and without `main` (standalone).
    prefixed_import_main_doc = (
        b'+++ sexp lir\n'
        b'(lir (schema 1) (name "prefixed_import_main")\n'
        b'  (imports\n'
        b'    (import imp0 "faber_fn_write" (sig (cc c) (params i32) (rets i64))))\n'
        b'  (entries (entry main "main" fn0) (entry export "write" fn1))\n'
        b'  (functions\n'
        b'    (fn fn0 "main" (sig (cc fast) (params) (rets))\n'
        b'      (block bb0\n'
        b'        (inst (res (v0 i32)) (const (i32 +1)))\n'
        b'        (inst (res (v1 i64)) (call.import imp0 v0))\n'
        b'        (inst (res (v2 i64)) (call fn1))\n'
        b'        (ret)))\n'
        b'    (fn fn1 "write" (sig (cc fast) (params) (rets i64))\n'
        b'      (block bb0\n'
        b'        (inst (res (v0 i64)) (const (i64 +2)))\n'
        b'        (ret v0)))))\n'
    )
    prefixed_import_lib_doc = (
        b'+++ sexp lir\n'
        b'(lir (schema 1) (name "prefixed_import_lib")\n'
        b'  (imports\n'
        b'    (import imp0 "faber_fn_write" (sig (cc c) (params i32) (rets i64)))\n'
        b'    (import imp1 "write" (sig (cc c) (params i32) (rets i64))))\n'
        b'  (entries (entry export "call_both" fn1))\n'
        b'  (functions\n'
        b'    (fn fn0 "write" (sig (cc fast) (params) (rets i64))\n'
        b'      (block bb0\n'
        b'        (inst (res (v0 i64)) (const (i64 +2)))\n'
        b'        (ret v0)))\n'
        b'    (fn fn1 "call_both" (sig (cc fast) (params i32) (rets i64))\n'
        b'      (block bb0 (params (v0 i32))\n'
        b'        (inst (res (v1 i64)) (call.import imp0 v0))\n'
        b'        (inst (res (v2 i64)) (call.import imp1 v0))\n'
        b'        (inst (res (v3 i64)) (call fn0))\n'
        b'        (inst (res (v4 i64)) (int add v1 v2))\n'
        b'        (inst (res (v5 i64)) (int add v4 v3))\n'
        b'        (ret v5)))))\n'
    )
    objdump = shutil.which("llvm-objdump")
    for label, doc, cases in [
        (
            "prefixed-import-main",
            prefixed_import_main_doc,
            [
                ("aarch64-apple-darwin", "_faber_fn_write", "_faber_fn_write_fn1", ["_write", "write"], "___faber_program_entry_v1"),
                ("x86_64-unknown-linux-gnu", "faber_fn_write", "faber_fn_write_fn1", ["write"], "__faber_program_entry_v1"),
            ],
        ),
        (
            "prefixed-import-lib",
            prefixed_import_lib_doc,
            [
                ("aarch64-apple-darwin", "_faber_fn_write", "_faber_fn_write_fn0", [], "_call_both"),
                ("x86_64-unknown-linux-gnu", "faber_fn_write", "faber_fn_write_fn0", [], "call_both"),
            ],
        ),
    ]:
        for arch, imp_sym, local_sym, absent_syms, exp_sym in cases:
            res = run(str(PLUGIN), "emit", "--arch", arch, input_bytes=doc)
            obj_path = tmpdir / f"{label}-{arch}.o"
            obj_path.write_bytes(res.stdout)
            syms = parse_nm(nm_tool, obj_path)
            assert syms.get(imp_sym) == "U", (label, arch, syms)
            assert syms.get(local_sym) == "t", (label, arch, syms)
            assert syms.get(exp_sym) == "T", (label, arch, syms)
            for sym in absent_syms:
                assert sym not in syms, (label, arch, sym, syms)
            if objdump is not None:
                dis = subprocess.check_output([objdump, "-dr", str(obj_path)], text=True, timeout=30)
                if arch == "aarch64-apple-darwin":
                    assert f"ARM64_RELOC_BRANCH26\t{imp_sym}" in dis, (label, arch, dis)
                    assert f"ARM64_RELOC_BRANCH26\t{local_sym}" in dis, (label, arch, dis)
                else:
                    assert f"R_X86_64_PLT32\t{imp_sym}-0x4" in dis, (label, arch, dis)
                    assert f"R_X86_64_PLT32\t{local_sym}-0x4" in dis, (label, arch, dis)

    # Confirm explicit export names are reserved before allocating helper symbols:
    # helper `fn1 "write"` (prefixed because `write` is imported) appears BEFORE
    # direct export `fn2 "faber_fn_write"` and must not claim or duplicate `faber_fn_write`.
    helper_before_export_doc = (
        b'+++ sexp lir\n'
        b'(lir (schema 1) (name "helper_before_export")\n'
        b'  (imports\n'
        b'    (import imp0 "write" (sig (cc c) (params i32) (rets i64))))\n'
        b'  (entries (entry export "faber_fn_write" fn2))\n'
        b'  (functions\n'
        b'    (fn fn1 "write" (sig (cc fast) (params) (rets i64))\n'
        b'      (block bb0\n'
        b'        (inst (res (v0 i64)) (const (i64 +3)))\n'
        b'        (ret v0)))\n'
        b'    (fn fn2 "faber_fn_write" (sig (cc fast) (params i32) (rets i64))\n'
        b'      (block bb0 (params (v0 i32))\n'
        b'        (inst (res (v1 i64)) (call.import imp0 v0))\n'
        b'        (inst (res (v2 i64)) (call fn1))\n'
        b'        (inst (res (v3 i64)) (int add v1 v2))\n'
        b'        (ret v3)))))\n'
    )
    for arch, imp_sym, exp_sym, helper_sym in [
        ("aarch64-apple-darwin", "_write", "_faber_fn_write", "_faber_fn_write_fn1"),
        ("x86_64-unknown-linux-gnu", "write", "faber_fn_write", "faber_fn_write_fn1"),
    ]:
        res = run(str(PLUGIN), "emit", "--arch", arch, input_bytes=helper_before_export_doc)
        obj_path = tmpdir / f"helper-before-export-{arch}.o"
        obj_path.write_bytes(res.stdout)
        nm_out = subprocess.check_output([nm_tool, str(obj_path)], text=True, timeout=30)
        seen_names = []
        for line in nm_out.splitlines():
            parts = line.split()
            if len(parts) == 2:
                seen_names.append(parts[1])
            elif len(parts) >= 3:
                seen_names.append(parts[2])
        assert seen_names.count(exp_sym) == 1, (arch, exp_sym, nm_out)
        assert seen_names.count(helper_sym) == 1, (arch, helper_sym, nm_out)
        syms = parse_nm(nm_tool, obj_path)
        assert syms.get(imp_sym) == "U", (arch, syms)
        assert syms.get(exp_sym) == "T", (arch, syms)
        assert syms.get(helper_sym) == "t", (arch, syms)
        if objdump is not None:
            dis = subprocess.check_output([objdump, "-dr", str(obj_path)], text=True, timeout=30)
            if arch == "aarch64-apple-darwin":
                assert f"ARM64_RELOC_BRANCH26\t{imp_sym}" in dis, (arch, dis)
                assert f"ARM64_RELOC_BRANCH26\t{helper_sym}" in dis, (arch, dis)
            else:
                assert f"R_X86_64_PLT32\t{imp_sym}-0x4" in dis, (arch, dis)
                assert f"R_X86_64_PLT32\t{helper_sym}-0x4" in dis, (arch, dis)


def test_trap_symbols(tmpdir):
    nm_tool = shutil.which("llvm-nm") or shutil.which("nm")
    assert nm_tool is not None, "missing llvm-nm / nm"
    trap_doc = lir_main("trap_store_overflow", "", "", "", "        (trap store-overflow 7)\n")
    for arch, expected_sym, forbidden_sym in [
        ("aarch64-apple-darwin", "___faber_rt_v1_trap_kind_site", "_faber_rt_v1_trap"),
        ("x86_64-unknown-linux-gnu", "__faber_rt_v1_trap_kind_site", "faber_rt_v1_trap"),
    ]:
        res = run(str(PLUGIN), "emit", "--arch", arch, input_bytes=trap_doc)
        obj_path = tmpdir / f"trap-{arch}.o"
        obj_path.write_bytes(res.stdout)
        syms = parse_nm(nm_tool, obj_path)
        assert syms.get(expected_sym) == "U", (arch, syms)
        assert forbidden_sym not in syms, (arch, syms)


ABI_SPILLED_INT_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>

typedef struct { int64_t sum; int32_t tag; } Pair;
extern Pair spilled_int_callee(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, uint16_t, int32_t, int64_t
);
extern Pair spilled_int_caller(void);

int main(void) {
    int64_t exp =
        101LL * 1 + 202LL * 2 + 4660LL * 3 + 90LL * 4 + 268443648LL * 5 +
        606LL * 6 + 707LL * 7 + 13398LL * 8 + 126LL * 9 + 11085LL * 10 +
        324478056LL * 11 + 72623859790382856LL * 12;
    Pair p_call = spilled_int_caller();
    Pair p_c = spilled_int_callee(
        101, 202, 4660, 90, (void *)268443648ULL, 606, 707, 13398,
        126, 11085, 324478056, 72623859790382856LL
    );
    if (p_call.sum != exp || p_call.tag != 23130) {
        fprintf(stderr, "caller fail: got=(%lld,%d) exp=(%lld,23130)\n", (long long)p_call.sum, p_call.tag, (long long)exp);
        return 1;
    }
    if (p_c.sum != exp || p_c.tag != 23130) {
        fprintf(stderr, "callee fail: got=(%lld,%d) exp=(%lld,23130)\n", (long long)p_c.sum, p_c.tag, (long long)exp);
        return 2;
    }
    return 0;
}
"""

ABI_LARGE_FRAMES_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>

extern int64_t frame_8k(int64_t x);
extern int64_t frame_128k(int64_t x);
extern int64_t frame_1m(int64_t x);

int main(void) {
    int64_t exp = 42LL + 1234605616436508552LL + 72623859790382856LL;
    if (frame_8k(42) != exp) { fprintf(stderr, "8k fail\n"); return 1; }
    if (frame_128k(42) != exp) { fprintf(stderr, "128k fail\n"); return 2; }
    if (frame_1m(42) != exp) { fprintf(stderr, "1m fail\n"); return 3; }
    return 0;
}
"""


ABI_SPILLED_MIXED_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { int64_t sum; int32_t tag; } Pair;
extern Pair call_with_out_param(void *arena);
extern Pair fill_out_param(
    void *arena, void *out_buf, void *err_out,
    int64_t, int32_t, uint16_t, uint8_t,
    double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);

static uint64_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint64_t)b; }
static uint64_t f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

int main(void) {
    uint64_t expected_sum =
        101ULL + 202ULL + 4660ULL + 90ULL +
        f64_bits(1.25) + f32_bits(2.5f) +
        f32_bits(9.75f) + 11085ULL + f64_bits(10.625) +
        60ULL + 324478056ULL + 244837814042640ULL + 72623859790382856ULL;

    Pair p = call_with_out_param(NULL);
    if ((uint64_t)p.sum != expected_sum * 2ULL || p.tag != 7) {
        fprintf(stderr, "call_with_out_param fail: got=(%llu,%d) exp=(%llu,7)\n",
                (unsigned long long)p.sum, p.tag, (unsigned long long)(expected_sum * 2ULL));
        return 1;
    }

    uint64_t out_buf[2] = { 0xdeadbeefULL, 0xdeadbeefULL };
    int32_t err_out = 99;
    Pair pc = fill_out_param(
        NULL, out_buf, &err_out,
        101, 202, 4660, 90,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 11085, 10.625, 60, 324478056, (void *)244837814042640ULL, 72623859790382856LL
    );
    if ((uint64_t)pc.sum != expected_sum || pc.tag != 7 ||
        out_buf[0] != expected_sum || out_buf[1] != f64_bits(10.625) || err_out != 0) {
        fprintf(stderr, "fill_out_param C->ISA fail: sum=%llu out0=%llu out1=%llu err=%d\n",
                (unsigned long long)pc.sum, (unsigned long long)out_buf[0],
                (unsigned long long)out_buf[1], err_out);
        return 2;
    }
    return 0;
}
"""

ABI_C_INTEROP_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef int64_t (*MixedFn)(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);
extern int64_t call_c_import(void);
extern int64_t call_c_indirect(MixedFn fn);

static uint64_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint64_t)b; }
static uint64_t f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

int64_t c_mixed_sum(
    int64_t g0, int32_t g1, uint16_t g2, uint8_t g3, void *g4, int64_t g5, int32_t g6, uint16_t g7,
    uint8_t s_g8,
    double f0, float f1, double f2, float f3, double f4, float f5, double f6, float f7,
    float s_f8, uint16_t s_g9, double s_f9, uint8_t s_g10, int32_t s_g11, void *s_ptr, int64_t s_g12
) {
    uint64_t vals[24] = {
        (uint64_t)g0, (uint64_t)(uint32_t)g1, (uint64_t)g2, (uint64_t)g3, (uint64_t)(uintptr_t)g4,
        (uint64_t)g5, (uint64_t)(uint32_t)g6, (uint64_t)g7, (uint64_t)s_g8,
        f64_bits(f0), f32_bits(f1), f64_bits(f2), f32_bits(f3),
        f64_bits(f4), f32_bits(f5), f64_bits(f6), f32_bits(f7),
        f32_bits(s_f8), (uint64_t)s_g9, f64_bits(s_f9), (uint64_t)s_g10,
        (uint64_t)(uint32_t)s_g11, (uint64_t)(uintptr_t)s_ptr, (uint64_t)s_g12
    };
    uint64_t acc = 0;
    for (int i = 0; i < 24; i++) acc += vals[i] * (uint64_t)(i + 1);
    return (int64_t)acc;
}

int main(void) {
    int64_t exp = c_mixed_sum(
        101, 202, 4660, 90, (void *)268443648ULL, 606, 707, 13398, 126,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 11085, 10.625, 60, 324478056, (void *)244837814042640ULL, 72623859790382856LL
    );
    int64_t r_imp = call_c_import();
    int64_t r_ind = call_c_indirect(c_mixed_sum);
    if (r_imp != exp) {
        fprintf(stderr, "call_c_import fail: got=%lld exp=%lld\n", (long long)r_imp, (long long)exp);
        return 1;
    }
    if (r_ind != exp) {
        fprintf(stderr, "call_c_indirect fail: got=%lld exp=%lld\n", (long long)r_ind, (long long)exp);
        return 2;
    }
    return 0;
}
"""


def test_abi_spilled_and_large_frames(tmpdir):
    host_arch = None
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        host_arch = "aarch64-apple-darwin"
    elif platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64"):
        host_arch = "x86_64-unknown-linux-gnu"
    can_run_native = host_arch is not None and shutil.which("cc") is not None
    objdump = shutil.which("llvm-objdump")

    spilled_fixture = (ROOT / "tests" / "fixtures" / "abi-spilled-int.lir").read_bytes()
    mixed_fixture = (ROOT / "tests" / "fixtures" / "abi-spilled-mixed.lir").read_bytes()
    frames_fixture = (ROOT / "tests" / "fixtures" / "abi-large-frames.lir").read_bytes()
    c_interop_fixture = (ROOT / "tests" / "fixtures" / "abi-c-interop.lir").read_bytes()

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        for opt in ("none", "basic"):
            sp_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=spilled_fixture)
            sp_obj = tmpdir / f"spilled-int-{arch}-{opt}.o"
            sp_obj.write_bytes(sp_res.stdout)

            mx_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=mixed_fixture)
            mx_obj = tmpdir / f"spilled-mixed-{arch}-{opt}.o"
            mx_obj.write_bytes(mx_res.stdout)

            lf_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=frames_fixture)
            lf_obj = tmpdir / f"large-frames-{arch}-{opt}.o"
            lf_obj.write_bytes(lf_res.stdout)
            # Compact zero-init loop keeps object tiny even for 8KB + 128KB + 1MiB frames.
            assert len(lf_res.stdout) < 8192, (arch, opt, len(lf_res.stdout))

            ci_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=c_interop_fixture)
            ci_obj = tmpdir / f"c-interop-{arch}-{opt}.o"
            ci_obj.write_bytes(ci_res.stdout)

            if arch == "x86_64-unknown-linux-gnu" and objdump is not None:
                dis = subprocess.check_output([objdump, "-d", str(sp_obj)], text=True, timeout=30)
                for off in ("0x10(%rbp)", "0x18(%rbp)", "0x20(%rbp)", "0x28(%rbp)", "0x30(%rbp)", "0x38(%rbp)"):
                    assert off in dis, (opt, off, dis)
                assert "(%rsp)" in dis and "0x28(%rsp)" in dis, (opt, dis)

                ci_dis = subprocess.check_output([objdump, "-dr", str(ci_obj)], text=True, timeout=30)
                assert "R_X86_64_PLT32\tc_mixed_sum-0x4" in ci_dis, (opt, ci_dis)
                assert "callq\t*%r11" in ci_dis, (opt, ci_dis)
                assert "movl\t$0x8, %eax" in ci_dis, (opt, ci_dis)
                for off in ("(%rsp)", "0x8(%rsp)", "0x10(%rsp)", "0x48(%rsp)"):
                    assert off in ci_dis, (opt, off, ci_dis)

            if can_run_native and arch == host_arch:
                for label, obj_path, harness_src in [
                    ("spilled-int", sp_obj, ABI_SPILLED_INT_HARNESS_C),
                    ("spilled-mixed", mx_obj, ABI_SPILLED_MIXED_HARNESS_C),
                    ("large-frames", lf_obj, ABI_LARGE_FRAMES_HARNESS_C),
                    ("c-interop", ci_obj, ABI_C_INTEROP_HARNESS_C),
                ]:
                    c_path = tmpdir / f"{label}.c"
                    c_path.write_text(harness_src)
                    exe_path = tmpdir / f"{label}-{opt}"
                    subprocess.run(["cc", "-o", str(exe_path), str(obj_path), str(c_path)], check=True, timeout=30)
                    proc = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
                    assert proc.returncode == 0, (label, opt, proc.returncode, proc.stderr)


FMA_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern float fma_f32(float a, float b, float c);
extern double fma_f64(double a, double b, double c);

static float f32_from_bits(uint32_t b) { float v; memcpy(&v, &b, 4); return v; }
static uint32_t f32_to_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static double f64_from_bits(uint64_t b) { double v; memcpy(&v, &b, 8); return v; }
static uint64_t f64_to_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

int main(void) {
    /* Single-rounding discriminator: (1 + 2^-12)^2 - 1 */
    float a32 = f32_from_bits(0x3f800800u);
    uint32_t got32 = f32_to_bits(fma_f32(a32, a32, -1.0f));
    uint32_t unfused32 = f32_to_bits(a32 * a32 + (-1.0f));
    if (got32 == unfused32 || got32 != 0x3a000400u) {
        fprintf(stderr, "fma_f32 fail: got=0x%08x unfused=0x%08x\n", got32, unfused32);
        return 1;
    }
    /* Overflow avoidance: FLT_MAX * 2.0 - FLT_MAX == FLT_MAX */
    float m32 = f32_from_bits(0x7f7fffffu);
    if (f32_to_bits(fma_f32(m32, 2.0f, -m32)) != 0x7f7fffffu) return 2;

    /* Single-rounding discriminator: (1 + 2^-27)^2 - 1 */
    double a64 = f64_from_bits(0x3ff0000002000000ull);
    uint64_t got64 = f64_to_bits(fma_f64(a64, a64, -1.0));
    uint64_t unfused64 = f64_to_bits(a64 * a64 + (-1.0));
    if (got64 == unfused64 || got64 != 0x3e50000001000000ull) {
        fprintf(stderr, "fma_f64 fail: got=0x%016llx unfused=0x%016llx\n",
                (unsigned long long)got64, (unsigned long long)unfused64);
        return 3;
    }
    /* Overflow avoidance: DBL_MAX * 2.0 - DBL_MAX == DBL_MAX */
    double m64 = f64_from_bits(0x7fefffffffffffffull);
    if (f64_to_bits(fma_f64(m64, 2.0, -m64)) != 0x7fefffffffffffffull) return 4;
    return 0;
}
"""

ATOMIC_HARNESS_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern uint8_t at_load_i8_rlx(uint8_t *p);
extern void at_store_i16_rel(uint16_t *p, uint16_t v);
extern uint32_t at_add_i32_acqrel(uint32_t *p, uint32_t v);
extern uint64_t at_xchg_i64_seqcst(uint64_t *p, uint64_t v);
extern uint64_t at_cas_i64_acq(uint64_t *p, uint64_t v, uint64_t exp);
extern void at_cas_loop_i64(int64_t *counter, int64_t iters);

#define NTHREADS 4
#define ADD_ITERS 50000
#define CAS_ITERS 20000
#define XCHG_ITERS 20000

static uint32_t g_add_i32 = 0;
static int64_t g_cas_i64 = 0;
static uint64_t g_lock = 0;
static int64_t g_protected = 0;

static void *worker_add(void *arg) {
    (void)arg;
    for (int i = 0; i < ADD_ITERS; i++) at_add_i32_acqrel(&g_add_i32, 1U);
    return NULL;
}

static void *worker_cas(void *arg) {
    (void)arg;
    at_cas_loop_i64(&g_cas_i64, CAS_ITERS);
    return NULL;
}

static void *worker_xchg(void *arg) {
    (void)arg;
    for (int i = 0; i < XCHG_ITERS; i++) {
        while (at_xchg_i64_seqcst(&g_lock, 1ULL) != 0ULL) {}
        g_protected += 1;
        at_xchg_i64_seqcst(&g_lock, 0ULL);
    }
    return NULL;
}

int main(void) {
    uint8_t b = 0x5A;
    if (at_load_i8_rlx(&b) != 0x5A) return 1;
    uint16_t h = 0;
    at_store_i16_rel(&h, 0xBEEF);
    if (h != 0xBEEF) return 2;
    uint64_t cell = 10;
    if (at_xchg_i64_seqcst(&cell, 42) != 10 || cell != 42) return 3;
    if (at_cas_i64_acq(&cell, 99, 11) != 42 || cell != 42) return 4;
    if (at_cas_i64_acq(&cell, 99, 42) != 42 || cell != 99) return 5;

    pthread_t ts[NTHREADS];
    for (int i = 0; i < NTHREADS; i++) pthread_create(&ts[i], NULL, worker_add, NULL);
    for (int i = 0; i < NTHREADS; i++) pthread_join(ts[i], NULL);
    if (g_add_i32 != (uint32_t)(NTHREADS * ADD_ITERS)) return 6;

    for (int i = 0; i < NTHREADS; i++) pthread_create(&ts[i], NULL, worker_cas, NULL);
    for (int i = 0; i < NTHREADS; i++) pthread_join(ts[i], NULL);
    if (g_cas_i64 != (int64_t)(NTHREADS * CAS_ITERS)) return 7;

    for (int i = 0; i < NTHREADS; i++) pthread_create(&ts[i], NULL, worker_xchg, NULL);
    for (int i = 0; i < NTHREADS; i++) pthread_join(ts[i], NULL);
    if (g_protected != (int64_t)(NTHREADS * XCHG_ITERS)) return 8;
    return 0;
}
"""

V128_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef int32_t v4i32 __attribute__((vector_size(16)));
typedef int64_t v2i64 __attribute__((vector_size(16)));
typedef float v4f32 __attribute__((vector_size(16)));
typedef double v2f64 __attribute__((vector_size(16)));
typedef struct { v4i32 first; v4i32 second; } VPair;

extern void v128_copy_unaligned(const uint8_t *src, uint8_t *dst);
extern VPair v128_select_and_swap(v4i32 a, v4i32 b, uint8_t cond, int64_t swaps);
extern v2f64 v128_spilled_caller(
    v2f64 a0, v2f64 a1, v4f32 a2, v2i64 a3, int32_t sel,
    v2f64 a4, v2f64 a5, v2f64 a6, v2f64 a7, v2f64 sp0, v2f64 sp1
);
extern v2i64 v128_large_frame(v2i64 x);

static int eq16(const void *a, const void *b) { return memcmp(a, b, 16) == 0; }

int main(void) {
    uint8_t src[32], dst[32];
    for (int i = 0; i < 32; i++) { src[i] = (uint8_t)(i * 7 + 13); dst[i] = 0xAA; }
    v128_copy_unaligned(src, dst);
    if (memcmp(src + 3, dst + 5, 16) != 0 || dst[4] != 0xAA || dst[21] != 0xAA) return 1;

    v4i32 a = { 10, -20, 30, -40 };
    v4i32 b = { 100, 200, 300, 400 };
    VPair p_odd = v128_select_and_swap(a, b, 1, 3);
    if (!eq16(&p_odd.first, &b) || !eq16(&p_odd.second, &a)) return 2;
    VPair p_even = v128_select_and_swap(a, b, 0, 4);
    if (!eq16(&p_even.first, &b) || !eq16(&p_even.second, &b)) return 3;

    v2f64 z = { 0.0, 0.0 };
    v4f32 zf = { 0.0f, 0.0f, 0.0f, 0.0f };
    v2i64 zi = { 0, 0 };
    v2f64 sp0 = { 123.5, -456.25 };
    v2f64 sp1 = { 789.125, -0.0625 };
    v2f64 r0 = v128_spilled_caller(z, z, zf, zi, 0, z, z, z, z, sp0, sp1);
    v2f64 r1 = v128_spilled_caller(z, z, zf, zi, 1, z, z, z, z, sp0, sp1);
    if (!eq16(&r0, &sp0) || !eq16(&r1, &sp1)) return 4;

    v2i64 big = { 0x0123456789ABCDEFLL, -0x0FEDCBA987654321LL };
    v2i64 got_big = v128_large_frame(big);
    if (!eq16(&got_big, &big)) return 5;
    return 0;
}
"""

CALL_INDIRECT_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef float v4f32 __attribute__((vector_size(16)));
typedef struct { int64_t a; int32_t b; } Pair;
typedef struct { v4f32 v; int32_t tag; } VecPair;
typedef int64_t (*UnaryFn)(int64_t);

extern Pair fast_pair_target(int64_t a, int32_t b);
extern Pair call_ind_fast_pair(void *fp, int64_t a, int32_t b);
extern VecPair call_ind_fast_v128_ret(void *fp, v4f32 v, int32_t tag);
extern int64_t call_ind_table_loop(UnaryFn *table, int64_t count, int64_t x);

static VecPair vec_pair_target(v4f32 v, int32_t tag) {
    VecPair out;
    out.v = (v4f32){ v[3], v[2], v[1], v[0] };
    out.tag = tag + 100;
    return out;
}

static int64_t op_add3(int64_t x) { return x + 3; }
static int64_t op_mul5(int64_t x) { return x * 5; }
static int64_t op_sub1(int64_t x) { return x - 1; }

int main(void) {
    Pair p = call_ind_fast_pair((void *)fast_pair_target, 1000, -42);
    if (p.a != 958 || p.b != -49) return 1;

    v4f32 in = { 1.0f, 2.0f, 3.0f, 4.0f };
    v4f32 exp_v = { 4.0f, 3.0f, 2.0f, 1.0f };
    VecPair vp = call_ind_fast_v128_ret((void *)vec_pair_target, in, 7);
    if (memcmp(&vp.v, &exp_v, 16) != 0 || vp.tag != 107) return 2;

    UnaryFn tbl[3] = { op_add3, op_mul5, op_sub1 };
    if (call_ind_table_loop(tbl, 3, 10) != 64) return 3;
    return 0;
}
"""


def test_m1_3b_ops(tmpdir):
    host_arch = None
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        host_arch = "aarch64-apple-darwin"
    elif platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64"):
        host_arch = "x86_64-unknown-linux-gnu"
    can_run_native = host_arch is not None and shutil.which("cc") is not None
    objdump = shutil.which("llvm-objdump")

    cases = [
        ("fma", "fma.lir", FMA_HARNESS_C, ["-ffp-contract=off"], ("vfmadd213ss", "vfmadd213sd")),
        ("atomic", "atomic.lir", ATOMIC_HARNESS_C, ["-pthread"], ("xaddl", "xchgq", "cmpxchgq")),
        ("v128", "v128.lir", V128_HARNESS_C, [], ("movdqu",)),
        ("call-indirect-matrix", "call-indirect-matrix.lir", CALL_INDIRECT_HARNESS_C, [], ("callq\t*%r11",)),
    ]

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        for opt in ("none", "basic"):
            for label, fname, harness_src, cc_flags, x86_needles in cases:
                payload = (ROOT / "tests" / "fixtures" / fname).read_bytes()
                res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=payload)
                obj_path = tmpdir / f"{label}-{arch}-{opt}.o"
                obj_path.write_bytes(res.stdout)

                if arch == "x86_64-unknown-linux-gnu" and objdump is not None:
                    dis = subprocess.check_output([objdump, "-dr", str(obj_path)], text=True, timeout=30)
                    for needle in x86_needles:
                        assert needle in dis, (label, opt, needle, dis[:2000])

                if can_run_native and arch == host_arch:
                    c_path = tmpdir / f"{label}.c"
                    c_path.write_text(harness_src)
                    exe_path = tmpdir / f"{label}-{opt}"
                    subprocess.run(
                        ["cc", *cc_flags, "-o", str(exe_path), str(obj_path), str(c_path)],
                        check=True,
                        timeout=30,
                    )
                    proc = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
                    assert proc.returncode == 0, (label, opt, proc.returncode, proc.stderr)


FUNC_ADDR_GLOBALS_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>

extern int64_t run_func_addr_globals(int64_t x);

int main(void) {
    /* Call 1: rw_counter 7+5=12; add_bias(12)=22; double_val(22)=44; bss_accum 0+44=44; +1 = 45 */
    int64_t r1 = run_func_addr_globals(5);
    if (r1 != 45) {
        fprintf(stderr, "func-addr-globals call 1 fail: got=%lld exp=45\n", (long long)r1);
        return 1;
    }
    /* Call 2 verifies persistent writable .data and .bss state across calls:
     * rw_counter 12+3=15; add_bias(15)=25; double_val(25)=50; bss_accum 44+50=94; +1 = 95 */
    int64_t r2 = run_func_addr_globals(3);
    if (r2 != 95) {
        fprintf(stderr, "func-addr-globals call 2 fail: got=%lld exp=95\n", (long long)r2);
        return 2;
    }
    return 0;
}
"""

ALIGNED_DATA_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>

extern const void *get_ro32(void);
extern void *get_rw32(void);
extern void *get_bss64(void);

int main(void) {
    const uint64_t *ro = (const uint64_t *)get_ro32();
    uint64_t *rw = (uint64_t *)get_rw32();
    uint64_t *bss = (uint64_t *)get_bss64();
    if (((uintptr_t)ro & 31) != 0) { fprintf(stderr, "ro32 misaligned: %p\n", (const void *)ro); return 1; }
    if (((uintptr_t)rw & 31) != 0) { fprintf(stderr, "rw32 misaligned: %p\n", (void *)rw); return 2; }
    if (((uintptr_t)bss & 63) != 0) { fprintf(stderr, "bss64 misaligned: %p\n", (void *)bss); return 3; }
    if (*ro != 0x0102030405060708ULL) { fprintf(stderr, "ro value mismatch\n"); return 4; }
    if (*rw != 0x1112131415161718ULL) { fprintf(stderr, "rw value mismatch\n"); return 5; }
    if (*bss != 0ULL) { fprintf(stderr, "bss non-zero\n"); return 6; }
    *rw = 0xCAFEBABEULL;
    *bss = 0xDEADBEEFULL;
    if (*rw != 0xCAFEBABEULL || *bss != 0xDEADBEEFULL) { fprintf(stderr, "rw/bss write fail\n"); return 7; }
    return 0;
}
"""

DATA_RELOCS_PROBE_FAB = """+++ toml
locale = "en"

+++ faber
import from "norma:fs"
import from "norma:process"
import from "./src/macho"
import from "./src/elf"

main {
    let list<string> args ← process.argv()
    let string out_macho ← args[0]
    let string out_elf ← args[1]

    # AArch64: mov x0, #77; ret
    let list<int> arm_words ← [0xd28009a0, 0xd65f03c0]
    let list<int> ro_bytes ← [0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]
    let list<int> rw_bytes ← [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    let list<macho.DefinedSym> m_syms ← [
        macho.DefinedSym { name ← "_ret77", section ← macho.SectionKind.Text, offset ← 0, global ← true },
        macho.DefinedSym { name ← "Lfaber_ro_val", section ← macho.SectionKind.Const, offset ← 0, global ← false },
        macho.DefinedSym { name ← "_ptr_table", section ← macho.SectionKind.Data, offset ← 0, global ← true },
        macho.DefinedSym { name ← "_bss_slot", section ← macho.SectionKind.Bss, offset ← 0, global ← true }
    ]
    let list<macho.DataReloc> m_drelocs ← [
        macho.DataReloc { offset ← 0, symbol ← "Lfaber_ro_val" },
        macho.DataReloc { offset ← 8, symbol ← "_ret77" }
    ]
    let macho.MachOInput m_in ← macho.MachOInput {
        text_words ← arm_words,
        const_data ← ro_bytes,
        const_align ← 16,
        rw_data ← rw_bytes,
        rw_data_align ← 16,
        bss_size ← 16,
        bss_align ← 16,
        defined ← m_syms,
        text_relocs ← [],
        data_relocs ← m_drelocs
    }
    fs.write_bytes(out_macho, macho.to_b8_list(macho.emit_arm64_object(m_in)))

    # x86-64: mov eax, 77; ret
    let list<int> x86_bytes ← [0xb8, 0x4d, 0x00, 0x00, 0x00, 0xc3]
    let list<elf.DefinedSym> e_syms ← [
        elf.DefinedSym { name ← "ret77", section ← elf.SectionKind.Text, offset ← 0, size ← 6, global ← true },
        elf.DefinedSym { name ← ".Lfaber_ro_val", section ← elf.SectionKind.Rodata, offset ← 0, size ← 8, global ← false },
        elf.DefinedSym { name ← "ptr_table", section ← elf.SectionKind.Data, offset ← 0, size ← 16, global ← true },
        elf.DefinedSym { name ← "bss_slot", section ← elf.SectionKind.Bss, offset ← 0, size ← 16, global ← true }
    ]
    let list<elf.TextReloc> e_drelocs ← [
        elf.TextReloc { offset ← 0, symbol ← ".Lfaber_ro_val", kind ← elf.X86_64RelocKind.Abs64, addend ← 0 },
        elf.TextReloc { offset ← 8, symbol ← "ret77", kind ← elf.X86_64RelocKind.Abs64, addend ← 0 }
    ]
    let elf.ElfInput e_in ← elf.ElfInput {
        text_bytes ← x86_bytes,
        rodata ← ro_bytes,
        rodata_align ← 16,
        rw_data ← rw_bytes,
        rw_data_align ← 16,
        bss_size ← 16,
        bss_align ← 16,
        defined ← e_syms,
        text_relocs ← [],
        data_relocs ← e_drelocs
    }
    fs.write_bytes(out_elf, macho.to_b8_list(elf.emit_x86_64_object(e_in)))
}
"""

DATA_RELOCS_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>

typedef int64_t (*Fn)(void);
typedef struct { const uint64_t *ro_ptr; Fn fn_ptr; } PtrTable;
extern PtrTable ptr_table;
extern uint64_t bss_slot[2];

int main(void) {
    if (((uintptr_t)&ptr_table & 15) != 0) return 1;
    if (((uintptr_t)ptr_table.ro_ptr & 15) != 0) return 2;
    if (((uintptr_t)bss_slot & 15) != 0) return 3;
    if (*ptr_table.ro_ptr != 0x1122334455667788ULL) return 4;
    if (ptr_table.fn_ptr() != 77) return 5;
    if (bss_slot[0] != 0 || bss_slot[1] != 0) return 6;
    bss_slot[0] = 999;
    if (bss_slot[0] != 999) return 7;
    return 0;
}
"""


def find_repo_faber():
    env_bin = os.environ.get("FABER") or os.environ.get("FABER_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    repo_root = ROOT.parents[1]
    for candidate in (
        repo_root / "target" / "release" / "faber-full",
        repo_root / "target" / "debug" / "faber-full",
    ):
        if candidate.is_file():
            return candidate
    return None


def test_func_addr_and_data_sections(tmpdir):
    host_arch = None
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        host_arch = "aarch64-apple-darwin"
    elif platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64"):
        host_arch = "x86_64-unknown-linux-gnu"
    can_run_native = host_arch is not None and shutil.which("cc") is not None
    objdump = shutil.which("llvm-objdump")

    fa_fixture = (ROOT / "tests" / "fixtures" / "func-addr-globals.lir").read_bytes()
    fa_canon = fa_fixture.replace(
        b"(schema 1)",
        b"(format 1) (requires (func-addr-v1 int-64-v1))",
        1,
    )
    aligned_lir = (
        b'+++ sexp lir\n'
        b'(lir (schema 1) (name "aligned_data")\n'
        b'  (data\n'
        b'    (obj data0 "ro_pad" (align 1) (readonly #true) (bytes 1))\n'
        b'    (obj data1 "ro32" (align 32) (readonly #true) (bytes 8 7 6 5 4 3 2 1))\n'
        b'    (obj data2 "rw_pad" (align 1) (readonly #false) (bytes 2))\n'
        b'    (obj data3 "rw32" (align 32) (readonly #false) (bytes 24 23 22 21 20 19 18 17))\n'
        b'    (obj data4 "bss_pad" (align 1) (readonly #false) (bytes 0))\n'
        b'    (obj data5 "bss64" (align 64) (readonly #false) (bytes 0 0 0 0 0 0 0 0)))\n'
        b'  (entries\n'
        b'    (entry export "get_ro32" fn0)\n'
        b'    (entry export "get_rw32" fn1)\n'
        b'    (entry export "get_bss64" fn2))\n'
        b'  (functions\n'
        b'    (fn fn0 "get_ro32" (sig (cc fast) (params) (rets ptr))\n'
        b'      (block bb0 (inst (res (v0 ptr)) (data.addr data1)) (ret v0)))\n'
        b'    (fn fn1 "get_rw32" (sig (cc fast) (params) (rets ptr))\n'
        b'      (block bb0 (inst (res (v0 ptr)) (data.addr data3)) (ret v0)))\n'
        b'    (fn fn2 "get_bss64" (sig (cc fast) (params) (rets ptr))\n'
        b'      (block bb0 (inst (res (v0 ptr)) (data.addr data5)) (ret v0)))))\n'
    )

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        for opt in ("none", "basic"):
            fa_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=fa_fixture)
            fa_canon_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=fa_canon)
            assert fa_canon_res.stdout == fa_res.stdout, (arch, opt, "canonical func-addr-globals mismatch")

            fa_obj = tmpdir / f"func-addr-globals-{arch}-{opt}.o"
            fa_obj.write_bytes(fa_res.stdout)

            al_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=aligned_lir)
            al_obj = tmpdir / f"aligned-data-{arch}-{opt}.o"
            al_obj.write_bytes(al_res.stdout)

            if objdump is not None:
                dis = subprocess.check_output([objdump, "-h", "-dr", str(fa_obj)], text=True, timeout=30)
                if arch == "aarch64-apple-darwin":
                    for needle in ("__const", "__data", "__bss", "ARM64_RELOC_PAGE21", "ARM64_RELOC_PAGEOFF12", "_add_bias", "_double_val"):
                        assert needle in dis, (arch, opt, needle, dis[:2000])
                else:
                    for needle in (".rodata", ".data", ".bss", "R_X86_64_PC32", ".Lfaber_data0-0x4", ".Lfaber_data1-0x4", ".Lfaber_data2-0x4", "add_bias-0x4", "double_val-0x4"):
                        assert needle in dis, (arch, opt, needle, dis[:2000])

            if can_run_native and arch == host_arch:
                for label, obj_path, harness_src in [
                    ("func-addr-globals", fa_obj, FUNC_ADDR_GLOBALS_HARNESS_C),
                    ("aligned-data", al_obj, ALIGNED_DATA_HARNESS_C),
                ]:
                    c_path = tmpdir / f"{label}.c"
                    c_path.write_text(harness_src)
                    exe_path = tmpdir / f"{label}-{opt}"
                    subprocess.run(["cc", "-o", str(exe_path), str(obj_path), str(c_path)], check=True, timeout=30)
                    proc = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
                    assert proc.returncode == 0, (label, opt, proc.returncode, proc.stderr)

    # Verify data->data and data->func relocations in macho.fab and elf.fab directly
    # when a workspace faber compiler binary is available.
    faber_bin = find_repo_faber()
    if faber_bin is None:
        if os.environ.get("FABER_REQUIRE_DATA_RELOCS") == "1":
            raise AssertionError("missing faber binary for data_relocs probe (set FABER or FABER_BIN)")
        print("SKIP data_relocs probe: no workspace faber binary found (set FABER or FABER_BIN to enable)")
        return

    probe_dir = tmpdir / "data_relocs_probe"
    (probe_dir / "src").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "src" / "macho.fab", probe_dir / "src" / "macho.fab")
    shutil.copy2(ROOT / "src" / "elf.fab", probe_dir / "src" / "elf.fab")
    probe_fab = probe_dir / "probe.fab"
    probe_fab.write_text(DATA_RELOCS_PROBE_FAB)
    m_obj = probe_dir / "reloc_arm64.o"
    e_obj = probe_dir / "reloc_x86_64.o"
    probe_run = subprocess.run(
        [str(faber_bin), "run", str(probe_fab), "--", str(m_obj), str(e_obj)],
        cwd=str(ROOT.parents[1]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe_run.returncode == 0, (probe_run.returncode, probe_run.stdout, probe_run.stderr)
    if objdump is not None:
        m_dump = subprocess.check_output([objdump, "-h", "-r", str(m_obj)], text=True, timeout=30)
        for needle in ("__const", "__data", "__bss", "ARM64_RELOC_UNSIGNED", "Lfaber_ro_val", "_ret77"):
            assert needle in m_dump, (needle, m_dump)
        e_dump = subprocess.check_output([objdump, "-h", "-r", str(e_obj)], text=True, timeout=30)
        for needle in (".rodata", ".data", ".bss", ".rela.data", "R_X86_64_64", ".Lfaber_ro_val", "ret77"):
            assert needle in e_dump, (needle, e_dump)
    if can_run_native:
        c_path = probe_dir / "data_relocs_harness.c"
        c_path.write_text(DATA_RELOCS_HARNESS_C)
        exe_path = probe_dir / "data_relocs_test"
        native_obj = m_obj if host_arch == "aarch64-apple-darwin" else e_obj
        subprocess.run(["cc", "-o", str(exe_path), str(native_obj), str(c_path)], check=True, timeout=30)
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, ("data-relocs", proc.returncode, proc.stderr)


FLOAT_OPS_HARNESS_C = r"""
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern float f32_arith(float a, float b);
extern double f64_arith(double a, double b);
extern int32_t f32_cmp_mask(float a, float b);
extern int32_t f64_cmp_mask(double a, double b);
extern double f64_cmp_br_select(double a, double b);
extern double sitofp_sum_f64(int8_t a, int16_t b, int32_t c, int64_t d);
extern double uitofp_sum_f64(uint8_t a, uint16_t b, uint32_t c, uint64_t d);
extern double u64_to_f64(uint64_t d);
extern float u64_to_f32(uint64_t d);
extern float s64_to_f32(int64_t d);
extern double f32_promote(float x);
extern float f64_demote(double x);
extern uint32_t f32_bitcast_rt(float x);
extern uint64_t f64_bitcast_rt(double x);
extern uint8_t f64_to_i8_he(double x);
extern uint16_t f64_to_i16_fl(double x);
extern int32_t f64_to_i32_ce(double x);
extern int64_t f64_to_i64_tr(double x);
extern int64_t f64_to_i64_he(double x);
extern int64_t f64_to_i64_fl(double x);
extern int64_t f64_to_i64_ce(double x);
extern uint8_t f64_to_u8_he(double x);
extern uint8_t f64_to_u8_fl(double x);
extern uint16_t f64_to_u16_ce(double x);
extern uint32_t f64_to_u32_tr(double x);
extern uint64_t f64_to_u64_tr(double x);
extern int32_t f32_to_i32_he(float x);
extern uint64_t f32_to_u64_he(float x);

static sigjmp_buf g_trap_jmp;
static volatile int g_trap_armed = 0;
static volatile int64_t g_last_trap_kind = -1;

void __faber_rt_v1_trap_kind_site(void *arena, int64_t kind, int64_t site) {
    (void)arena;
    (void)site;
    g_last_trap_kind = kind;
    if (g_trap_armed) {
        g_trap_armed = 0;
        siglongjmp(g_trap_jmp, 1);
    }
    fprintf(stderr, "unexpected trap kind=%lld\n", (long long)kind);
    _Exit(99);
}

static uint32_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static uint64_t f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

#define EXPECT_CONV_TRAP(expr, code) do { \
    g_last_trap_kind = -1; \
    g_trap_armed = 1; \
    if (sigsetjmp(g_trap_jmp, 0) == 0) { \
        (void)(expr); \
        g_trap_armed = 0; \
        fprintf(stderr, "expected trap did not fire at %d\n", (code)); \
        return (code); \
    } \
    if (g_last_trap_kind != 1) { \
        fprintf(stderr, "wrong trap kind=%lld at %d\n", (long long)g_last_trap_kind, (code)); \
        return (code); \
    } \
} while (0)

int main(void) {
    /* 1. FloatBin f32 & f64 */
    float r32 = f32_arith(6.5f, 2.0f);
    float e32 = ((6.5f + 2.0f) - (6.5f * 2.0f)) / 2.0f;
    if (f32_bits(r32) != f32_bits(e32)) return 1;
    double r64 = f64_arith(-3.75, 1.5);
    double e64 = ((-3.75 + 1.5) - (-3.75 * 1.5)) / 1.5;
    if (f64_bits(r64) != f64_bits(e64)) return 2;

    /* 2. Float Cmp (feq=1, fne=2, flt=4, fle=8, fgt=16, fge=32) */
    float nan32 = NAN;
    double nan64 = NAN;
    if (f32_cmp_mask(1.5f, 2.5f) != (2 | 4 | 8)) return 3;
    if (f32_cmp_mask(2.5f, 2.5f) != (1 | 8 | 32)) return 4;
    if (f32_cmp_mask(3.5f, 2.5f) != (2 | 16 | 32)) return 5;
    if (f32_cmp_mask(-0.0f, 0.0f) != (1 | 8 | 32)) return 6;
    if (f32_cmp_mask(nan32, 1.0f) != 2) return 7;
    if (f32_cmp_mask(1.0f, nan32) != 2) return 8;
    if (f32_cmp_mask(nan32, nan32) != 2) return 9;

    if (f64_cmp_mask(-5.0, 2.0) != (2 | 4 | 8)) return 10;
    if (f64_cmp_mask(0.0, -0.0) != (1 | 8 | 32)) return 11;
    if (f64_cmp_mask(7.25, 2.0) != (2 | 16 | 32)) return 12;
    if (f64_cmp_mask(nan64, 0.0) != 2) return 13;
    if (f64_cmp_mask(0.0, nan64) != 2) return 14;
    if (f64_cmp_mask(nan64, nan64) != 2) return 15;

    /* Float Cmp feeding br and select */
    if (f64_bits(f64_cmp_br_select(2.0, 5.5)) != f64_bits(3.5)) return 16;
    if (f64_bits(f64_cmp_br_select(4.0, 4.0)) != f64_bits(4.0)) return 17;
    if (f64_bits(f64_cmp_br_select(9.0, 4.0)) != f64_bits(4.0)) return 18;
    if (f64_bits(f64_cmp_br_select(nan64, 4.0)) != f64_bits(4.0)) return 19;

    /* 3. SIntToFloat & UIntToFloat */
    double s_sum = sitofp_sum_f64(-128, -32768, -100000, -1000000000LL);
    double s_exp = (double)(-128) + (double)(-32768) + (double)(-100000) + (double)(-1000000000LL);
    if (f64_bits(s_sum) != f64_bits(s_exp)) return 20;
    double u_sum = uitofp_sum_f64(255u, 65535u, 3000000000u, 1000000000000ULL);
    double u_exp = (double)255u + (double)65535u + (double)3000000000u + (double)1000000000000ULL;
    if (f64_bits(u_sum) != f64_bits(u_exp)) return 21;

    uint64_t high_u64s[4] = {
        0x8000000000000000ULL,
        0x8000000000000001ULL,
        0xFFFFFFFFFFFFFFFFULL,
        0xC000000000000401ULL
    };
    for (int i = 0; i < 4; i++) {
        uint64_t u = high_u64s[i];
        if (f64_bits(u64_to_f64(u)) != f64_bits((double)u)) return 22;
        if (f32_bits(u64_to_f32(u)) != f32_bits((float)u)) return 23;
    }
    if (f32_bits(s64_to_f32(INT64_MIN)) != f32_bits((float)INT64_MIN)) return 24;

    /* 4. Promote, Demote, Bitcast */
    if (f64_bits(f32_promote(-12.375f)) != f64_bits((double)(-12.375f))) return 25;
    if (f32_bits(f64_demote(3.141592653589793)) != f32_bits((float)3.141592653589793)) return 26;
    if (f32_bitcast_rt(-0.0f) != 0x80000000u) return 27;
    if (f64_bitcast_rt(-0.0) != 0x8000000000000000ULL) return 28;

    /* 5. FloatToSInt & FloatToUInt across all 4 rounding modes and widths */
    if (f64_to_i64_he(2.5) != 2 || f64_to_i64_he(3.5) != 4) return 29;
    if (f64_to_i64_he(-2.5) != -2 || f64_to_i64_he(-3.5) != -4) return 30;
    if (f64_to_i64_fl(2.3) != 2 || f64_to_i64_fl(-2.3) != -3) return 31;
    if (f64_to_i64_ce(2.3) != 3 || f64_to_i64_ce(-2.3) != -2) return 32;
    if (f64_to_i64_tr(2.9) != 2 || f64_to_i64_tr(-2.9) != -2) return 33;

    if ((int8_t)f64_to_i8_he(-128.0) != -128 || (int8_t)f64_to_i8_he(127.0) != 127) return 34;
    if ((int16_t)f64_to_i16_fl(-32768.0) != -32768 || (int16_t)f64_to_i16_fl(32767.9) != 32767) return 35;
    if (f64_to_i32_ce(-2147483648.0) != INT32_MIN || f64_to_i32_ce(2147483646.1) != INT32_MAX) return 36;
    if (f64_to_i64_tr(-9223372036854775808.0) != INT64_MIN) return 37;
    if (f64_to_i64_tr(9223372036854774784.0) != 9223372036854774784LL) return 38;

    if (f64_to_u8_he(-0.0) != 0 || f64_to_u8_he(-0.4) != 0 || f64_to_u8_he(255.0) != 255) return 39;
    if (f64_to_u16_ce(65534.1) != 65535u) return 40;
    if (f64_to_u32_tr(4294967295.9) != 4294967295u) return 41;
    if (f64_to_u64_tr(0.0) != 0ULL) return 42;
    if (f64_to_u64_tr(9223372036854775808.0) != 9223372036854775808ULL) return 43;
    if (f64_to_u64_tr(18446744073709549568.0) != 18446744073709549568ULL) return 44;
    if (f32_to_i32_he(-42.5f) != -42) return 45;
    if (f32_to_u64_he(16777216.0f) != 16777216ULL) return 46;

    /* 6. Out-of-range / NaN / Inf traps with ConversionFailed (kind = 1) */
    EXPECT_CONV_TRAP(f64_to_i8_he(nan64), 50);
    EXPECT_CONV_TRAP(f64_to_i8_he(INFINITY), 51);
    EXPECT_CONV_TRAP(f64_to_i8_he(-INFINITY), 52);
    EXPECT_CONV_TRAP(f64_to_i8_he(127.6), 53);
    EXPECT_CONV_TRAP(f64_to_i8_he(-128.6), 54);
    EXPECT_CONV_TRAP(f64_to_u8_he(-0.6), 55);
    EXPECT_CONV_TRAP(f64_to_u8_fl(-0.1), 56);
    EXPECT_CONV_TRAP(f64_to_u8_he(255.6), 57);
    EXPECT_CONV_TRAP(f64_to_i64_tr(9223372036854775808.0), 58);
    EXPECT_CONV_TRAP(f64_to_u64_tr(18446744073709551616.0), 59);
    EXPECT_CONV_TRAP(f32_to_i32_he(nan32), 60);
    return 0;
}
"""


def test_float_ops(tmpdir):
    host_arch = None
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        host_arch = "aarch64-apple-darwin"
    elif platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64"):
        host_arch = "x86_64-unknown-linux-gnu"
    can_run_native = host_arch is not None and shutil.which("cc") is not None
    objdump = shutil.which("llvm-objdump")

    fp_fixture = (ROOT / "tests" / "fixtures" / "float-ops.lir").read_bytes()
    fp_canon = fp_fixture.replace(
        b"(schema 1)",
        b"(format 1) (requires (float-32-v1 float-64-v1 int-64-v1))",
        1,
    )

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        for opt in ("none", "basic"):
            fp_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=fp_fixture)
            fp_canon_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=fp_canon)
            assert fp_canon_res.stdout == fp_res.stdout, (arch, opt, "canonical float-ops mismatch")

            fp_obj = tmpdir / f"float-ops-{arch}-{opt}.o"
            fp_obj.write_bytes(fp_res.stdout)

            if arch == "x86_64-unknown-linux-gnu" and objdump is not None:
                dis = subprocess.check_output([objdump, "-dr", str(fp_obj)], text=True, timeout=30)
                for needle in (
                    "addss",
                    "subss",
                    "mulss",
                    "divss",
                    "addsd",
                    "subsd",
                    "mulsd",
                    "divsd",
                    "ucomiss",
                    "ucomisd",
                    "cvtss2sd",
                    "cvtsd2ss",
                    "cvtsi2ss",
                    "cvtsi2sd",
                    "cvttsd2si",
                    "roundsd",
                    "R_X86_64_PLT32\t__faber_rt_v1_trap_kind_site-0x4",
                ):
                    assert needle in dis, (opt, needle, dis[:2000])

            if can_run_native and arch == host_arch:
                c_path = tmpdir / "float_ops.c"
                c_path.write_text(FLOAT_OPS_HARNESS_C)
                exe_path = tmpdir / f"float-ops-{opt}"
                subprocess.run(["cc", "-O2", "-o", str(exe_path), str(fp_obj), str(c_path)], check=True, timeout=30)
                proc = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
                assert proc.returncode == 0, ("float-ops", opt, proc.returncode, proc.stderr)


SCALAR_INT_OPS_HARNESS_C = r"""
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t val; uint64_t ovf; } OvfPair;

extern uint8_t sdiv_i8(uint8_t a, uint8_t b);
extern uint8_t srem_i8(uint8_t a, uint8_t b);
extern uint16_t sdiv_i16(uint16_t a, uint16_t b);
extern uint16_t srem_i16(uint16_t a, uint16_t b);
extern int32_t sdiv_i32(int32_t a, int32_t b);
extern int32_t srem_i32(int32_t a, int32_t b);
extern int64_t sdiv_i64(int64_t a, int64_t b);
extern int64_t srem_i64(int64_t a, int64_t b);

extern uint8_t udiv_i8(uint8_t a, uint8_t b);
extern uint8_t urem_i8(uint8_t a, uint8_t b);
extern uint16_t udiv_i16(uint16_t a, uint16_t b);
extern uint16_t urem_i16(uint16_t a, uint16_t b);
extern uint32_t udiv_i32(uint32_t a, uint32_t b);
extern uint32_t urem_i32(uint32_t a, uint32_t b);
extern uint64_t udiv_i64(uint64_t a, uint64_t b);
extern uint64_t urem_i64(uint64_t a, uint64_t b);

extern OvfPair smul_ovf_i32(int32_t a, int32_t b);
extern OvfPair umul_ovf_i32(uint32_t a, uint32_t b);
extern OvfPair smul_ovf_i64(int64_t a, int64_t b);
extern OvfPair umul_ovf_i64(uint64_t a, uint64_t b);

extern OvfPair sadd_ovf_i8(uint8_t a, uint8_t b);
extern OvfPair ssub_ovf_i8(uint8_t a, uint8_t b);
extern OvfPair smul_ovf_i8(uint8_t a, uint8_t b);
extern OvfPair uadd_ovf_i8(uint8_t a, uint8_t b);
extern OvfPair usub_ovf_i8(uint8_t a, uint8_t b);
extern OvfPair umul_ovf_i8(uint8_t a, uint8_t b);

extern OvfPair sadd_ovf_i16(uint16_t a, uint16_t b);
extern OvfPair ssub_ovf_i16(uint16_t a, uint16_t b);
extern OvfPair smul_ovf_i16(uint16_t a, uint16_t b);
extern OvfPair uadd_ovf_i16(uint16_t a, uint16_t b);
extern OvfPair usub_ovf_i16(uint16_t a, uint16_t b);
extern OvfPair umul_ovf_i16(uint16_t a, uint16_t b);

extern uint8_t sadd_sat_i8(uint8_t a, uint8_t b);
extern uint8_t ssub_sat_i8(uint8_t a, uint8_t b);
extern uint8_t uadd_sat_i8(uint8_t a, uint8_t b);
extern uint8_t usub_sat_i8(uint8_t a, uint8_t b);
extern uint16_t sadd_sat_i16(uint16_t a, uint16_t b);
extern uint16_t ssub_sat_i16(uint16_t a, uint16_t b);
extern uint16_t uadd_sat_i16(uint16_t a, uint16_t b);
extern uint16_t usub_sat_i16(uint16_t a, uint16_t b);
extern int32_t sadd_sat_i32(int32_t a, int32_t b);
extern int32_t ssub_sat_i32(int32_t a, int32_t b);
extern uint32_t uadd_sat_i32(uint32_t a, uint32_t b);
extern uint32_t usub_sat_i32(uint32_t a, uint32_t b);
extern int64_t sadd_sat_i64(int64_t a, int64_t b);
extern int64_t ssub_sat_i64(int64_t a, int64_t b);
extern uint64_t uadd_sat_i64(uint64_t a, uint64_t b);
extern uint64_t usub_sat_i64(uint64_t a, uint64_t b);

extern int64_t switch_i64_args(int64_t v, int64_t extra);
extern int32_t switch_i8_signed(uint8_t v);

extern void do_memcpy_i64(void *dst, const void *src, uint64_t len);
extern void do_memcpy_i32(void *dst, const void *src, uint32_t len);
extern void do_memzero_i64(void *dst, uint64_t len);
extern int64_t do_fences(int64_t v);

extern double f64_pos_inf(void);
extern double f64_neg_inf(void);
extern double f64_payload_nan(void);
extern float f32_neg_inf(void);
extern float f32_canon_nan(void);
extern double f64_neg_one(void);
extern double f64_neg_frac(void);
extern double f64_neg_zero(void);
extern double f64_neg_payload_nan(void);
extern float f32_neg_payload_nan(void);
extern int64_t cfg_ooo_live_in(int64_t a, int64_t b, int64_t c, int64_t d);

static sigjmp_buf g_trap_env;
static volatile int g_trap_armed = 0;
static volatile int64_t g_last_trap_kind = -1;

void __faber_rt_v1_trap_kind_site(void *arena, int64_t kind, int64_t site) {
    (void)arena;
    (void)site;
    g_last_trap_kind = kind;
    if (g_trap_armed) {
        g_trap_armed = 0;
        siglongjmp(g_trap_env, 1);
    }
    fprintf(stderr, "unexpected trap kind=%lld\n", (long long)kind);
    exit(99);
}

#define EXPECT_TRAP(expr, expected_kind, code) do { \
    g_last_trap_kind = -1; \
    g_trap_armed = 1; \
    if (sigsetjmp(g_trap_env, 0) == 0) { \
        (void)(expr); \
        g_trap_armed = 0; \
        fprintf(stderr, "expected trap did not fire at %d\n", (code)); \
        return (code); \
    } \
    if (g_last_trap_kind != (expected_kind)) { \
        fprintf(stderr, "wrong trap kind=%lld expected=%d at %d\n", (long long)g_last_trap_kind, (expected_kind), (code)); \
        return (code); \
    } \
} while (0)

static uint32_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static uint64_t f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

int main(void) {
    /* 1. Signed flooring div & rem across i8, i16, i32, i64 */
    if ((int8_t)sdiv_i8((uint8_t)-7, 3) != -3 || (int8_t)srem_i8((uint8_t)-7, 3) != 2) return 1;
    if ((int8_t)sdiv_i8(7, (uint8_t)-3) != -3 || (int8_t)srem_i8(7, (uint8_t)-3) != -2) return 2;
    if ((int8_t)sdiv_i8((uint8_t)-7, (uint8_t)-3) != 2 || (int8_t)srem_i8((uint8_t)-7, (uint8_t)-3) != -1) return 3;
    if ((int8_t)sdiv_i8((uint8_t)-6, 3) != -2 || (int8_t)srem_i8((uint8_t)-6, 3) != 0) return 4;
    if ((int8_t)srem_i8((uint8_t)-128, (uint8_t)-1) != 0) return 5;
    EXPECT_TRAP(sdiv_i8((uint8_t)-128, (uint8_t)-1), 3, 6);
    EXPECT_TRAP(sdiv_i8(7, 0), 4, 7);
    EXPECT_TRAP(srem_i8(7, 0), 4, 8);

    if ((int16_t)sdiv_i16((uint16_t)-7, 3) != -3 || (int16_t)srem_i16((uint16_t)-7, 3) != 2) return 9;
    if ((int16_t)srem_i16((uint16_t)-32768, (uint16_t)-1) != 0) return 10;
    EXPECT_TRAP(sdiv_i16((uint16_t)-32768, (uint16_t)-1), 3, 11);

    if (sdiv_i32(-7, 3) != -3 || srem_i32(-7, 3) != 2) return 12;
    if (sdiv_i32(7, -3) != -3 || srem_i32(7, -3) != -2) return 13;
    if (sdiv_i32(-7, -3) != 2 || srem_i32(-7, -3) != -1) return 14;
    if (srem_i32(INT32_MIN, -1) != 0) return 15;
    EXPECT_TRAP(sdiv_i32(INT32_MIN, -1), 3, 16);
    EXPECT_TRAP(sdiv_i32(1, 0), 4, 17);

    if (sdiv_i64(-7, 3) != -3 || srem_i64(-7, 3) != 2) return 18;
    if (sdiv_i64(7, -3) != -3 || srem_i64(7, -3) != -2) return 19;
    if (sdiv_i64(-7, -3) != 2 || srem_i64(-7, -3) != -1) return 20;
    if (sdiv_i64(0, -3) != 0 || srem_i64(0, -3) != 0) return 21;
    if (srem_i64(INT64_MIN, -1) != 0) return 22;
    EXPECT_TRAP(sdiv_i64(INT64_MIN, -1), 3, 23);
    EXPECT_TRAP(sdiv_i64(1, 0), 4, 24);
    EXPECT_TRAP(srem_i64(1, 0), 4, 25);

    /* 2. Unsigned div & rem */
    if (udiv_i8(255u, 2u) != 127u || urem_i8(255u, 2u) != 1u) return 26;
    if (udiv_i16(65535u, 3u) != 21845u || urem_i16(65535u, 4u) != 3u) return 27;
    if (udiv_i32(0xFFFFFFFFu, 3u) != 0x55555555u || urem_i32(0xFFFFFFFFu, 10u) != 5u) return 28;
    if (udiv_i64(0xFFFFFFFFFFFFFFFFULL, 3ULL) != 0x5555555555555555ULL) return 29;
    if (urem_i64(0x8000000000000001ULL, 2ULL) != 1ULL) return 30;
    EXPECT_TRAP(udiv_i64(42, 0), 4, 31);
    EXPECT_TRAP(urem_i32(42, 0), 4, 32);

    /* 3. Overflow-checked multiply (i32/i64) & narrow i8/i16 overflow */
    OvfPair p;
    p = smul_ovf_i32(1000, -2000);
    if ((int32_t)p.val != -2000000 || (p.ovf & 0xFF) != 0) return 33;
    p = smul_ovf_i32(INT32_MIN, -1);
    if ((int32_t)p.val != INT32_MIN || (p.ovf & 0xFF) != 1) return 34;
    p = umul_ovf_i32(0x10000u, 0x10000u);
    if ((uint32_t)p.val != 0u || (p.ovf & 0xFF) != 1) return 35;
    p = umul_ovf_i32(0xFFFFu, 0x10000u);
    if ((uint32_t)p.val != 0xFFFF0000u || (p.ovf & 0xFF) != 0) return 36;

    p = smul_ovf_i64(1000000000LL, -2000000000LL);
    if ((int64_t)p.val != -2000000000000000000LL || (p.ovf & 0xFF) != 0) return 37;
    p = smul_ovf_i64(INT64_MIN, -1);
    if ((int64_t)p.val != INT64_MIN || (p.ovf & 0xFF) != 1) return 38;
    p = smul_ovf_i64(INT64_MAX, 2);
    if ((int64_t)p.val != -2 || (p.ovf & 0xFF) != 1) return 39;
    p = umul_ovf_i64(0x100000000ULL, 0x100000000ULL);
    if (p.val != 0ULL || (p.ovf & 0xFF) != 1) return 40;
    p = umul_ovf_i64(0xFFFFFFFFULL, 0x100000000ULL);
    if (p.val != 0xFFFFFFFF00000000ULL || (p.ovf & 0xFF) != 0) return 41;

    p = sadd_ovf_i8(127u, 1u);
    if ((uint8_t)p.val != 128u || (p.ovf & 0xFF) != 1) return 42;
    p = sadd_ovf_i8(50u, 70u);
    if ((uint8_t)p.val != 120u || (p.ovf & 0xFF) != 0) return 43;
    p = ssub_ovf_i8(128u, 1u);
    if ((uint8_t)p.val != 127u || (p.ovf & 0xFF) != 1) return 44;
    p = smul_ovf_i8(20u, 10u);
    if ((uint8_t)p.val != 200u || (p.ovf & 0xFF) != 1) return 45;
    p = uadd_ovf_i8(255u, 1u);
    if ((uint8_t)p.val != 0u || (p.ovf & 0xFF) != 1) return 46;
    p = usub_ovf_i8(0u, 1u);
    if ((uint8_t)p.val != 255u || (p.ovf & 0xFF) != 1) return 47;
    p = umul_ovf_i8(200u, 2u);
    if ((uint8_t)p.val != 144u || (p.ovf & 0xFF) != 1) return 48;

    p = sadd_ovf_i16(32767u, 1u);
    if ((uint16_t)p.val != 32768u || (p.ovf & 0xFF) != 1) return 49;
    p = ssub_ovf_i16(32768u, 1u);
    if ((uint16_t)p.val != 32767u || (p.ovf & 0xFF) != 1) return 50;
    p = smul_ovf_i16(300u, 200u);
    if ((uint16_t)p.val != 60000u || (p.ovf & 0xFF) != 1) return 51;
    p = uadd_ovf_i16(65535u, 1u);
    if ((uint16_t)p.val != 0u || (p.ovf & 0xFF) != 1) return 52;
    p = usub_ovf_i16(0u, 1u);
    if ((uint16_t)p.val != 65535u || (p.ovf & 0xFF) != 1) return 53;
    p = umul_ovf_i16(65535u, 65535u);
    if ((uint16_t)p.val != 1u || (p.ovf & 0xFF) != 1) return 54;

    /* 4. Saturating arithmetic across i8, i16, i32, i64 */
    if ((int8_t)sadd_sat_i8(100u, 50u) != 127 || (int8_t)sadd_sat_i8((uint8_t)-100, (uint8_t)-50) != -128) return 55;
    if ((int8_t)ssub_sat_i8((uint8_t)-100, 50u) != -128 || (int8_t)ssub_sat_i8(100u, (uint8_t)-50) != 127) return 56;
    if (uadd_sat_i8(200u, 100u) != 255u || usub_sat_i8(10u, 50u) != 0u || usub_sat_i8(50u, 10u) != 40u) return 57;

    if ((int16_t)sadd_sat_i16(30000u, 10000u) != 32767 || (int16_t)ssub_sat_i16((uint16_t)-30000, 10000u) != -32768) return 58;
    if (uadd_sat_i16(60000u, 10000u) != 65535u || usub_sat_i16(5u, 100u) != 0u) return 59;

    if (sadd_sat_i32(INT32_MAX, 10) != INT32_MAX || sadd_sat_i32(INT32_MIN, -10) != INT32_MIN) return 60;
    if (ssub_sat_i32(INT32_MAX, -10) != INT32_MAX || ssub_sat_i32(INT32_MIN, 10) != INT32_MIN) return 61;
    if (uadd_sat_i32(0xFFFFFFFFu, 1u) != 0xFFFFFFFFu || usub_sat_i32(0u, 1u) != 0u) return 62;

    if (sadd_sat_i64(INT64_MAX, 1) != INT64_MAX || sadd_sat_i64(INT64_MIN, -1) != INT64_MIN) return 63;
    if (sadd_sat_i64(100, -40) != 60) return 64;
    if (ssub_sat_i64(INT64_MAX, -1) != INT64_MAX || ssub_sat_i64(INT64_MIN, 1) != INT64_MIN) return 65;
    if (ssub_sat_i64(100, 40) != 60) return 66;
    if (uadd_sat_i64(UINT64_MAX, 1ULL) != UINT64_MAX || uadd_sat_i64(10ULL, 20ULL) != 30ULL) return 67;
    if (usub_sat_i64(0ULL, 1ULL) != 0ULL || usub_sat_i64(50ULL, 12ULL) != 38ULL) return 68;

    /* 5. Switch terminator */
    if (switch_i64_args(-5, 3) != 13) return 69;
    if (switch_i64_args(0, 3) != 777) return 70;
    if (switch_i64_args(42, 7) != 27) return 71;
    if (switch_i64_args(5000000000LL, 5) != 35) return 72;
    if (switch_i64_args(12345, 1) != 100) return 73;

    if (switch_i8_signed((uint8_t)-1) != 11) return 74;
    if (switch_i8_signed((uint8_t)-128) != 22) return 75;
    if (switch_i8_signed(127u) != 33) return 76;
    if (switch_i8_signed(0u) != 44) return 77;

    /* 6. MemCopy, MemZero, and Fence */
    uint8_t src[80];
    uint8_t dst[80];
    for (int i = 0; i < 80; i++) { src[i] = (uint8_t)(0xA0 + (i % 53)); dst[i] = 0x55; }
    do_memcpy_i64(dst + 4, src + 4, 0);
    if (dst[4] != 0x55) return 78;
    do_memcpy_i64(dst + 4, src + 4, 13);
    if (dst[3] != 0x55 || dst[17] != 0x55) return 79;
    if (memcmp(dst + 4, src + 4, 13) != 0) return 80;
    do_memcpy_i32(dst + 20, src + 20, 48u);
    if (dst[19] != 0x55 || dst[68] != 0x55) return 81;
    if (memcmp(dst + 20, src + 20, 48) != 0) return 82;

    do_memzero_i64(dst + 8, 0);
    if (dst[8] != src[8]) return 83;
    do_memzero_i64(dst + 8, 25);
    if (dst[7] != src[7] || dst[33] != src[33]) return 84;
    for (int i = 8; i < 33; i++) {
        if (dst[i] != 0) return 85;
    }

    if (do_fences(0x123456789ABCDEF0LL) != 0x123456789ABCDEF0LL) return 86;

    /* 7. Special & negative IEEE-754 float constants */
    if (f64_bits(f64_pos_inf()) != 0x7FF0000000000000ULL) return 87;
    if (f64_bits(f64_neg_inf()) != 0xFFF0000000000000ULL) return 88;
    if (f64_bits(f64_payload_nan()) != 0x7FF8000000000123ULL) return 89;
    if (f32_bits(f32_neg_inf()) != 0xFF800000u) return 90;
    if (f32_bits(f32_canon_nan()) != 0x7FC00000u) return 91;
    if (f64_bits(f64_neg_one()) != 0xBFF0000000000000ULL) return 92;
    if (f64_bits(f64_neg_frac()) != 0xC004000000000000ULL) return 93;
    if (f64_bits(f64_neg_zero()) != 0x8000000000000000ULL) return 94;
    if (f64_bits(f64_neg_payload_nan()) != 0xFFF8000000000456ULL) return 95;
    if (f32_bits(f32_neg_payload_nan()) != 0xFFC00000u) return 96;

    /* 8. Out-of-order CFG live-in values surviving defs + call in earlier block */
    /* v26=3, v27=7 -> cfg_clobber_call(3,7) = ((10 ^ 3) + 7) = 16; v28=11 -> v30=27 */
    /* v10..v13 = (a+10)+(b+20)+(c+30)+(d+40) = a+b+c+d+100; total = a+b+c+d+127 */
    if (cfg_ooo_live_in(100, 0, 300, 400) != 927) return 97;
    if (cfg_ooo_live_in(100, 200, 300, 400) != 1127) return 98;
    if (cfg_ooo_live_in(0, 200, 300, 400) != 0) return 99;

    return 0;
}
"""


def test_scalar_int_ops(tmpdir):
    host_arch = None
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        host_arch = "aarch64-apple-darwin"
    elif platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64"):
        host_arch = "x86_64-unknown-linux-gnu"
    can_run_native = host_arch is not None and shutil.which("cc") is not None
    objdump = shutil.which("llvm-objdump")

    fixture = (ROOT / "tests" / "fixtures" / "scalar-int-ops.lir").read_bytes()
    canon = fixture.replace(
        b"(schema 1)",
        b"(format 1) (requires (float-32-v1 float-64-v1 int-64-v1 int-div-v1 mul-ovf-64-v1 multi-return-v1 saturating-arith-v1))",
        1,
    )

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        for opt in ("none", "basic"):
            res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=fixture)
            canon_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=canon)
            assert canon_res.stdout == res.stdout, (arch, opt, "canonical scalar-int-ops mismatch")

            obj = tmpdir / f"scalar-int-ops-{arch}-{opt}.o"
            obj.write_bytes(res.stdout)

            if objdump is not None:
                dis = subprocess.check_output([objdump, "-dr", str(obj)], text=True, timeout=30)
                if arch == "aarch64-apple-darwin":
                    for needle in (
                        "sdiv",
                        "udiv",
                        "msub",
                        "smulh",
                        "umulh",
                        "dmb\tishld",
                        "dmb\tish\n",
                        "ARM64_RELOC_BRANCH26\t___faber_rt_v1_trap_kind_site",
                    ):
                        assert needle in dis, (arch, opt, needle, dis[:2000])
                else:
                    for needle in (
                        "idiv",
                        "div",
                        "mul",
                        "cqto",
                        "cltd",
                        "rep",
                        "movsb",
                        "stosb",
                        "mfence",
                        "R_X86_64_PLT32\t__faber_rt_v1_trap_kind_site-0x4",
                    ):
                        assert needle in dis, (arch, opt, needle, dis[:2000])

            if can_run_native and arch == host_arch:
                c_path = tmpdir / "scalar_int_ops.c"
                c_path.write_text(SCALAR_INT_OPS_HARNESS_C)
                exe_path = tmpdir / f"scalar-int-ops-{opt}"
                subprocess.run(["cc", "-O2", "-o", str(exe_path), str(obj), str(c_path)], check=True, timeout=30)
                proc = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
                assert proc.returncode == 0, ("scalar-int-ops", opt, proc.returncode, proc.stderr)


I128_OPS_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef __int128 i128;
typedef unsigned __int128 u128;

extern i128 i128_arith(i128 a, i128 b);
extern void i128_ovf_sat_c(i128 a, i128 b, i128 *out_val, uint8_t *out_ovf);
extern i128 i128_bits_cmp_conv(i128 a, i128 b);

void __faber_rt_v1_trap_kind_site(void *arena, int64_t kind, int64_t site) {
    (void)arena; (void)site;
    fprintf(stderr, "unexpected trap kind=%lld in i128-ops\n", (long long)kind);
    _Exit(99);
}

static i128 make_i128(uint64_t hi, uint64_t lo) {
    return (i128)(((u128)hi << 64) | (u128)lo);
}

static void print_i128_hex(const char *tag, i128 v) {
    u128 u = (u128)v;
    fprintf(stderr, "%s=0x%016llx_%016llx\n", tag,
            (unsigned long long)(u >> 64), (unsigned long long)(uint64_t)u);
}

static i128 sdiv_floor_ref(i128 a, i128 b) {
    i128 q = a / b;
    i128 r = a % b;
    if (r != 0 && ((a < 0) != (b < 0))) q -= 1;
    return q;
}

int main(void) {
    /* Exact oracle vectors from crates/radix-lir-oracle/src/lib_test.rs */
    i128 a = make_i128(0x0123456789abcdefULL, 0x1122334455667788ULL);
    i128 b = -make_i128(0x0000000100000002ULL, 0x0000000300000004ULL);

    /* fn0: i128_arith(a, b) */
    i128 v5 = (i128)((u128)a + (u128)b - (u128)b);
    i128 v7 = (i128)((u128)v5 * 3u);
    i128 v8 = sdiv_floor_ref(v7, 3);
    i128 v9 = (i128)((u128)v7 - (u128)v8 * 3u);
    i128 v10 = (i128)((u128)v8 + (u128)v9);
    i128 v11 = (i128)((u128)v10 / 3u);
    i128 v12 = (i128)((u128)v10 % 3u);
    i128 exp0 = (i128)((u128)v11 + (u128)v12);
    i128 got0 = i128_arith(a, b);
    if (got0 != exp0) {
        print_i128_hex("got0", got0);
        print_i128_hex("exp0", exp0);
        return 1;
    }

    /* fn1: i128_ovf_sat(I128_MAX - 5, 10) */
    i128 i128_max = make_i128(0x7fffffffffffffffULL, 0xffffffffffffffffULL);
    i128 x = i128_max - 5;
    i128 y = 10;
    u128 ux = (u128)x, uy = (u128)y;
    i128 sadd = (i128)(ux + uy);
    i128 ssub = (i128)(ux - uy);
    i128 smul = (i128)(ux * uy);
    i128 uadd = (i128)(ux + uy);
    i128 usub = (i128)(ux - uy);
    i128 umul = (i128)(ux * uy);
    i128 sadd_sat = i128_max;
    i128 ssub_sat = x - y;
    i128 uadd_sat = (i128)(ux + uy);
    i128 usub_sat = (i128)(ux - uy);
    i128 exp1 = (i128)((u128)sadd + (u128)ssub + (u128)smul + (u128)uadd + (u128)usub +
                       (u128)umul + (u128)sadd_sat + (u128)ssub_sat + (u128)uadd_sat + (u128)usub_sat);
    i128 got1 = 0;
    uint8_t got1_ovf = 0xff;
    i128_ovf_sat_c(x, y, &got1, &got1_ovf);
    if (got1 != exp1 || got1_ovf != 1) {
        print_i128_hex("got1", got1);
        print_i128_hex("exp1", exp1);
        fprintf(stderr, "got1_ovf=%u\n", (unsigned)got1_ovf);
        return 2;
    }

    /* fn2: i128_bits_cmp_conv(a, b) */
    i128 shl = (i128)((u128)a << 65);
    i128 lshr = (i128)((u128)b >> 65);
    i128 ashr = a >> 65;
    i128 sel = (a < b) ? shl : lshr;
    int64_t tr = (int64_t)(uint64_t)(u128)sel;
    i128 sext = (i128)tr;
    i128 zext = (i128)(u128)(uint64_t)tr;
    i128 exp2 = (a & b) ^ (a | b) ^ (a ^ b) ^ (~a) ^ ashr ^ sext ^ zext;
    i128 got2 = i128_bits_cmp_conv(a, b);
    if (got2 != exp2) {
        print_i128_hex("got2", got2);
        print_i128_hex("exp2", exp2);
        return 3;
    }
    return 0;
}
"""

I128_EDGE_CASES_HARNESS_C = r"""
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef __int128 i128;
typedef unsigned __int128 u128;

extern void i128_const_extremes(i128 *out);
extern i128 i128_sdiv(i128 a, i128 b);
extern i128 i128_srem(i128 a, i128 b);
extern i128 i128_udiv(i128 a, i128 b);
extern i128 i128_urem(i128 a, i128 b);
extern void i128_sadd_ovf_out(i128 a, i128 b, i128 *out_v, uint8_t *out_o);
extern void i128_ssub_ovf_out(i128 a, i128 b, i128 *out_v, uint8_t *out_o);
extern void i128_smul_ovf_out(i128 a, i128 b, i128 *out_v, uint8_t *out_o);
extern void i128_uadd_ovf_out(i128 a, i128 b, i128 *out_v, uint8_t *out_o);
extern void i128_usub_ovf_out(i128 a, i128 b, i128 *out_v, uint8_t *out_o);
extern void i128_umul_ovf_out(i128 a, i128 b, i128 *out_v, uint8_t *out_o);
extern i128 i128_sadd_sat(i128 a, i128 b);
extern i128 i128_ssub_sat(i128 a, i128 b);
extern i128 i128_uadd_sat(i128 a, i128 b);
extern i128 i128_usub_sat(i128 a, i128 b);
extern i128 i128_shl(i128 a, i128 b);
extern i128 i128_lshr(i128 a, i128 b);
extern i128 i128_ashr(i128 a, i128 b);
extern int32_t i128_cmp_mask(i128 a, i128 b);
extern void i128_sext_all(int8_t a, int16_t b, int32_t c, int64_t d, i128 *out);
extern void i128_zext_all(uint8_t a, uint16_t b, uint32_t c, uint64_t d, i128 *out);
extern void i128_trunc_all(i128 v, uint8_t *p8, uint16_t *p16, uint32_t *p32, uint64_t *p64);
extern double i128_sitofp_f64(i128 v);
extern float i128_sitofp_f32(i128 v);
extern double i128_uitofp_f64(i128 v);
extern float i128_uitofp_f32(i128 v);
extern i128 f64_to_i128_he(double x);
extern i128 f64_to_i128_fl(double x);
extern i128 f64_to_i128_ce(double x);
extern i128 f64_to_i128_tr(double x);
extern i128 f32_to_i128_he(float x);
extern i128 f64_to_u128_he(double x);
extern i128 f64_to_u128_fl(double x);
extern i128 f64_to_u128_ce(double x);
extern i128 f64_to_u128_tr(double x);
extern i128 f32_to_u128_he(float x);
extern i128 i128_spilled_callee(int64_t p0, i128 a0, i128 a1, i128 a2, i128 a3, i128 a4, int64_t p6);
extern i128 i128_spilled_caller(void);
extern i128 i128_swap_loop(i128 a, i128 b, int64_t n);

static sigjmp_buf g_trap_env;
static volatile int g_trap_armed = 0;
static volatile int64_t g_last_trap_kind = -1;

void __faber_rt_v1_trap_kind_site(void *arena, int64_t kind, int64_t site) {
    (void)arena; (void)site;
    g_last_trap_kind = kind;
    if (g_trap_armed) {
        g_trap_armed = 0;
        siglongjmp(g_trap_env, 1);
    }
    fprintf(stderr, "unexpected trap kind=%lld\n", (long long)kind);
    _Exit(99);
}

#define EXPECT_TRAP(expr, expected_kind, code) do { \
    g_last_trap_kind = -1; \
    g_trap_armed = 1; \
    if (sigsetjmp(g_trap_env, 0) == 0) { \
        (void)(expr); \
        g_trap_armed = 0; \
        fprintf(stderr, "expected trap did not fire at %d\n", (code)); \
        return (code); \
    } \
    if (g_last_trap_kind != (expected_kind)) { \
        fprintf(stderr, "wrong trap kind=%lld expected=%d at %d\n", (long long)g_last_trap_kind, (expected_kind), (code)); \
        return (code); \
    } \
} while (0)

static i128 make_i128(uint64_t hi, uint64_t lo) { return (i128)(((u128)hi << 64) | (u128)lo); }
static uint32_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static uint64_t f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }
static double f64_from_bits(uint64_t b) { double v; memcpy(&v, &b, 8); return v; }

static int32_t ref_cmp_mask(i128 a, i128 b) {
    u128 ua = (u128)a, ub = (u128)b;
    return ((a == b) << 0) | ((a != b) << 1) |
           ((a < b) << 2)  | ((a <= b) << 3) | ((a > b) << 4) | ((a >= b) << 5) |
           ((ua < ub) << 6) | ((ua <= ub) << 7) | ((ua > ub) << 8) | ((ua >= ub) << 9);
}

int main(void) {
    const i128 I128_MIN = make_i128(0x8000000000000000ULL, 0ULL);
    const i128 I128_MAX = make_i128(0x7fffffffffffffffULL, 0xffffffffffffffffULL);
    const i128 TWO64    = make_i128(1ULL, 0ULL);
    const i128 U128_MAX = (i128)(~(u128)0);

    /* 1. Constants */
    i128 ext[6];
    i128_const_extremes(ext);
    if (ext[0] != I128_MIN || ext[1] != I128_MAX || ext[2] != -1 ||
        ext[3] != 0 || ext[4] != 1 || ext[5] != TWO64) return 1;

    /* 2. Division & remainder (signed floor & unsigned + traps) */
    if (i128_sdiv(-7, 3) != -3 || i128_srem(-7, 3) != 2) return 2;
    if (i128_sdiv(7, -3) != -3 || i128_srem(7, -3) != -2) return 3;
    if (i128_sdiv(-7, -3) != 2 || i128_srem(-7, -3) != -1) return 4;
    if (i128_sdiv(-6, 3) != -2 || i128_srem(-6, 3) != 0) return 5;
    if (i128_sdiv(0, -5) != 0 || i128_srem(0, -5) != 0) return 6;
    if (i128_srem(I128_MIN, -1) != 0) return 7;
    if (i128_sdiv(I128_MIN, 2) != make_i128(0xc000000000000000ULL, 0ULL)) return 8;
    if (i128_sdiv(I128_MAX, 1000000000000000000LL) != I128_MAX / (i128)1000000000000000000LL) return 9;
    if (i128_srem(I128_MAX, 1000000000000000000LL) != I128_MAX % (i128)1000000000000000000LL) return 10;
    if ((u128)i128_udiv(U128_MAX, 3) != (~(u128)0) / 3u) return 11;
    if ((u128)i128_urem(U128_MAX, 10) != (~(u128)0) % 10u) return 12;
    if ((u128)i128_udiv(I128_MIN, TWO64) != 0x8000000000000000ULL) return 13;
    EXPECT_TRAP(i128_sdiv(I128_MIN, -1), 3, 14);
    EXPECT_TRAP(i128_sdiv(7, 0), 4, 15);
    EXPECT_TRAP(i128_srem(7, 0), 4, 16);
    EXPECT_TRAP(i128_udiv(7, 0), 4, 17);
    EXPECT_TRAP(i128_urem(7, 0), 4, 18);

    /* 3. Overflow-checked add/sub/mul */
    i128 ov = 0; uint8_t fl = 0;
    i128_sadd_ovf_out(I128_MAX, 1, &ov, &fl);
    if (ov != I128_MIN || fl != 1) return 19;
    i128_sadd_ovf_out(I128_MIN, -1, &ov, &fl);
    if (ov != I128_MAX || fl != 1) return 20;
    i128_sadd_ovf_out(TWO64, -1, &ov, &fl);
    if (ov != make_i128(0ULL, 0xffffffffffffffffULL) || fl != 0) return 21;

    i128_ssub_ovf_out(I128_MIN, 1, &ov, &fl);
    if (ov != I128_MAX || fl != 1) return 22;
    i128_ssub_ovf_out(I128_MAX, -1, &ov, &fl);
    if (ov != I128_MIN || fl != 1) return 23;
    i128_ssub_ovf_out(0, TWO64, &ov, &fl);
    if (ov != -TWO64 || fl != 0) return 24;

    i128_uadd_ovf_out(U128_MAX, 1, &ov, &fl);
    if (ov != 0 || fl != 1) return 25;
    i128_uadd_ovf_out(make_i128(0ULL, 0xffffffffffffffffULL), 1, &ov, &fl);
    if (ov != TWO64 || fl != 0) return 26;

    i128_usub_ovf_out(0, 1, &ov, &fl);
    if (ov != U128_MAX || fl != 1) return 27;
    i128_usub_ovf_out(TWO64, 1, &ov, &fl);
    if (ov != make_i128(0ULL, 0xffffffffffffffffULL) || fl != 0) return 28;

    /* smul.ovf edge matrix */
    i128_smul_ovf_out(I128_MIN, -1, &ov, &fl);
    if (ov != I128_MIN || fl != 1) return 29;
    i128_smul_ovf_out(I128_MIN, 1, &ov, &fl);
    if (ov != I128_MIN || fl != 0) return 30;
    i128_smul_ovf_out(I128_MIN, 0, &ov, &fl);
    if (ov != 0 || fl != 0) return 31;
    i128_smul_ovf_out(-(i128)0x8000000000000000ULL, TWO64, &ov, &fl);
    if (ov != I128_MIN || fl != 0) return 32;
    i128_smul_ovf_out(-(i128)0x8000000000000000ULL, -TWO64, &ov, &fl);
    if (ov != I128_MIN || fl != 1) return 33;
    i128_smul_ovf_out(-1, -1, &ov, &fl);
    if (ov != 1 || fl != 0) return 34;
    i128_smul_ovf_out(I128_MAX, 2, &ov, &fl);
    if (ov != -2 || fl != 1) return 35;
    i128_smul_ovf_out(-2, -3, &ov, &fl);
    if (ov != 6 || fl != 0) return 36;
    i128_smul_ovf_out(make_i128(0ULL, 0x7fffffffffffffffULL), -TWO64, &ov, &fl);
    if (ov != make_i128(0x8000000000000001ULL, 0ULL) || fl != 0) return 37;

    /* umul.ovf edge matrix */
    i128_umul_ovf_out(TWO64, TWO64, &ov, &fl);
    if (ov != 0 || fl != 1) return 38;
    i128_umul_ovf_out(make_i128(0ULL, 0xffffffffffffffffULL), TWO64, &ov, &fl);
    if (ov != make_i128(0xffffffffffffffffULL, 0ULL) || fl != 0) return 39;
    i128_umul_ovf_out(U128_MAX, 1, &ov, &fl);
    if (ov != U128_MAX || fl != 0) return 40;
    i128_umul_ovf_out(U128_MAX, 2, &ov, &fl);
    if (ov != (i128)((u128)U128_MAX * 2u) || fl != 1) return 41;

    /* 4. Saturating arithmetic */
    if (i128_sadd_sat(I128_MAX, 1) != I128_MAX || i128_sadd_sat(I128_MIN, -1) != I128_MIN) return 42;
    if (i128_sadd_sat(100, -40) != 60) return 43;
    if (i128_ssub_sat(I128_MAX, -1) != I128_MAX || i128_ssub_sat(I128_MIN, 1) != I128_MIN) return 44;
    if (i128_ssub_sat(100, 40) != 60) return 45;
    if (i128_uadd_sat(U128_MAX, 1) != U128_MAX || i128_uadd_sat(10, 20) != 30) return 46;
    if (i128_usub_sat(0, 1) != 0 || i128_usub_sat(50, 12) != 38) return 47;

    /* 5. Shifts across 0, 1, 63, 64, 65, 127, 128, 129, -1 (masked & 127) */
    i128 pat = make_i128(0x8123456789abcdefULL, 0xfedcba9876543211ULL);
    int shifts[9] = { 0, 1, 63, 64, 65, 127, 128, 129, -1 };
    for (int i = 0; i < 9; i++) {
        int s = shifts[i] & 127;
        i128 exp_shl = (i128)((u128)pat << s);
        i128 exp_lshr = (i128)((u128)pat >> s);
        i128 exp_ashr = pat >> s;
        if (i128_shl(pat, shifts[i]) != exp_shl) return 48;
        if (i128_lshr(pat, shifts[i]) != exp_lshr) return 49;
        if (i128_ashr(pat, shifts[i]) != exp_ashr) return 50;
    }

    /* 6. All 10 comparisons */
    i128 vals[6] = {
        I128_MIN,
        make_i128(0xffffffffffffffffULL, 0ULL),
        -1,
        0,
        make_i128(0ULL, 0xffffffffffffffffULL),
        I128_MAX
    };
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            if (i128_cmp_mask(vals[i], vals[j]) != ref_cmp_mask(vals[i], vals[j])) return 51;
        }
    }

    /* 7. Integer sext, zext, trunc */
    i128 s_out[4], z_out[4];
    i128_sext_all(-42, -1000, -100000, -1000000000000LL, s_out);
    if (s_out[0] != -42 || s_out[1] != -1000 || s_out[2] != -100000 || s_out[3] != -1000000000000LL) return 52;
    i128_zext_all(0xfe, 0xfedc, 0xfedcba98u, 0xfedcba9876543210ULL, z_out);
    if (z_out[0] != 0xfe || z_out[1] != 0xfedc || z_out[2] != (i128)0xfedcba98ULL ||
        z_out[3] != make_i128(0ULL, 0xfedcba9876543210ULL)) return 53;
    uint8_t t8 = 0; uint16_t t16 = 0; uint32_t t32 = 0; uint64_t t64 = 0;
    i128_trunc_all(make_i128(0xdeadbeefcafebabeULL, 0x0123456789abcdefULL), &t8, &t16, &t32, &t64);
    if (t8 != 0xef || t16 != 0xcdef || t32 != 0x89abcdefu || t64 != 0x0123456789abcdefULL) return 54;

    /* 8. i128 -> f64/f32 */
    i128 fp_cases[10] = {
        0, 1, -1, 42, -42, TWO64, -TWO64,
        make_i128(0x123456789abcdef0ULL, 0xfedcba9876543211ULL),
        I128_MIN, I128_MAX
    };
    for (int i = 0; i < 10; i++) {
        i128 v = fp_cases[i];
        u128 u = (u128)v;
        if (f64_bits(i128_sitofp_f64(v)) != f64_bits((double)v)) {
            fprintf(stderr, "sitofp_f64 mismatch at %d: got=0x%016llx exp=0x%016llx\n",
                    i, (unsigned long long)f64_bits(i128_sitofp_f64(v)), (unsigned long long)f64_bits((double)v));
            return 55;
        }
        if (f32_bits(i128_sitofp_f32(v)) != f32_bits((float)v)) {
            fprintf(stderr, "sitofp_f32 mismatch at %d: got=0x%08x exp=0x%08x\n",
                    i, f32_bits(i128_sitofp_f32(v)), f32_bits((float)v));
            return 56;
        }
        if (f64_bits(i128_uitofp_f64(v)) != f64_bits((double)u)) {
            fprintf(stderr, "uitofp_f64 mismatch at %d: got=0x%016llx exp=0x%016llx\n",
                    i, (unsigned long long)f64_bits(i128_uitofp_f64(v)), (unsigned long long)f64_bits((double)u));
            return 57;
        }
        if (f32_bits(i128_uitofp_f32(v)) != f32_bits((float)u)) {
            fprintf(stderr, "uitofp_f32 mismatch at %d: got=0x%08x exp=0x%08x\n",
                    i, f32_bits(i128_uitofp_f32(v)), f32_bits((float)u));
            return 58;
        }
    }

    /* 9. f64/f32 -> i128/u128 across all 4 rounding modes + exact bounds & traps */
    if (f64_to_i128_he(2.5) != 2 || f64_to_i128_he(3.5) != 4) return 59;
    if (f64_to_i128_he(-2.5) != -2 || f64_to_i128_he(-3.5) != -4) return 60;
    if (f64_to_i128_fl(2.3) != 2 || f64_to_i128_fl(-2.3) != -3) return 61;
    if (f64_to_i128_ce(2.3) != 3 || f64_to_i128_ce(-2.3) != -2) return 62;
    if (f64_to_i128_tr(2.9) != 2 || f64_to_i128_tr(-2.9) != -2) return 63;
    if (f64_to_i128_tr(-0.0) != 0 || f64_to_i128_tr(0.0) != 0) return 64;
    if (f64_to_i128_tr(f64_from_bits(0xc7e0000000000000ULL)) != I128_MIN) return 65; /* -2^127 exact */
    if (f64_to_i128_tr(f64_from_bits(0x47dfffffffffffffULL)) != make_i128(0x7ffffffffffffc00ULL, 0ULL)) return 66;
    if (f32_to_i128_he(-42.5f) != -42) return 67;

    if (f64_to_u128_he(-0.0) != 0 || f64_to_u128_he(-0.4) != 0) return 68;
    if ((u128)f64_to_u128_tr(f64_from_bits(0x47efffffffffffffULL)) != ((u128)0xfffffffffffff800ULL << 64)) return 69;
    if ((u128)f64_to_u128_ce(18446744073709551616.0) != ((u128)1 << 64)) return 70;
    if ((u128)f32_to_u128_he(16777216.0f) != 16777216u) return 71;

    EXPECT_TRAP(f64_to_i128_he(NAN), 1, 72);
    EXPECT_TRAP(f64_to_i128_he(INFINITY), 1, 73);
    EXPECT_TRAP(f64_to_i128_he(-INFINITY), 1, 74);
    EXPECT_TRAP(f64_to_i128_tr(f64_from_bits(0x47e0000000000000ULL)), 1, 75); /* +2^127 OOB */
    EXPECT_TRAP(f64_to_i128_tr(f64_from_bits(0xc7e0000000000001ULL)), 1, 76); /* < -2^127 OOB */
    EXPECT_TRAP(f64_to_u128_he(-0.6), 1, 77);
    EXPECT_TRAP(f64_to_u128_fl(-0.1), 1, 78);
    EXPECT_TRAP(f64_to_u128_tr(f64_from_bits(0x47f0000000000000ULL)), 1, 79); /* +2^128 OOB */
    EXPECT_TRAP(f32_to_i128_he(NAN), 1, 80);

    /* 10. ABI spilled i128 args (both ISA->ISA and C->ISA) + i128 block-arg swap cycle */
    i128 a0 = make_i128(1ULL, 1ULL);
    i128 a1 = -make_i128(1ULL, 0xfffffffffffffffeULL);
    i128 a2 = make_i128(3ULL, 3ULL);
    i128 a3 = -make_i128(3ULL, 0xfffffffffffffffcULL);
    i128 a4 = make_i128(5ULL, 5ULL);
    i128 exp_sp = (i128)11 + a0 * 2 + a1 * 3 + a2 * 4 + a3 * 5 + a4 * 6 + (i128)(-77);
    if (i128_spilled_caller() != exp_sp) return 81;
    if (i128_spilled_callee(11, a0, a1, a2, a3, a4, -77) != exp_sp) return 82;

    if (i128_swap_loop(a0, a2, 0) != a0) return 83;
    if (i128_swap_loop(a0, a2, 1) != a2) return 84;
    if (i128_swap_loop(a0, a2, 5) != a2) return 85;
    if (i128_swap_loop(a0, a2, 6) != a0) return 86;

    return 0;
}
"""


def test_i128_ops(tmpdir):
    host_arch = None
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        host_arch = "aarch64-apple-darwin"
    elif platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64"):
        host_arch = "x86_64-unknown-linux-gnu"
    can_run_native = host_arch is not None and shutil.which("cc") is not None
    objdump = shutil.which("llvm-objdump")

    fixture = (ROOT / "tests" / "fixtures" / "i128-ops.lir").read_bytes()
    canon = fixture.replace(
        b"(schema 1)",
        b"(format 1) (requires (i128-arith-v1 int-64-v1 int-div-v1 mul-ovf-64-v1 multi-return-v1 saturating-arith-v1))",
        1,
    )
    # Add a thin C-callable out-pointer wrapper for fn1 (`(rets i128 i8)` cc fast)
    # without modifying the shared fixture read by radix-lir-oracle tests.
    wrapped = fixture.replace(
        b'(entry export "i128_bits_cmp_conv" fn2))',
        b'(entry export "i128_bits_cmp_conv" fn2)\n    (entry export "i128_ovf_sat_c" fn3))',
        1,
    ).replace(
        b"        (ret v20)))))",
        b'        (ret v20)))\n'
        b'    (fn fn3 "i128_ovf_sat_c" (sig (cc fast) (params i128 i128 ptr ptr) (rets))\n'
        b'      (block bb0 (params (v0 i128) (v1 i128) (v2 ptr) (v3 ptr))\n'
        b'        (inst (res (v4 i128) (v5 i8)) (call fn1 v0 v1))\n'
        b'        (inst (res) (store v2 +0 v4 natural))\n'
        b'        (inst (res) (store v3 +0 v5 natural))\n'
        b'        (ret)))))',
        1,
    )
    edge_fixture = (ROOT / "tests" / "fixtures" / "i128-edge-cases.lir").read_bytes()

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        for opt in ("none", "basic"):
            res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=fixture)
            canon_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=canon)
            assert canon_res.stdout == res.stdout, (arch, opt, "canonical i128-ops mismatch")

            wrap_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=wrapped)
            wrap_obj = tmpdir / f"i128-ops-{arch}-{opt}.o"
            wrap_obj.write_bytes(wrap_res.stdout)

            edge_res = run(str(PLUGIN), "emit", "--arch", arch, "--opt", opt, input_bytes=edge_fixture)
            edge_obj = tmpdir / f"i128-edge-{arch}-{opt}.o"
            edge_obj.write_bytes(edge_res.stdout)

            if objdump is not None:
                dis = subprocess.check_output([objdump, "-dr", str(wrap_obj)], text=True, timeout=30)
                if arch == "aarch64-apple-darwin":
                    for needle in ("adds", "adc", "subs", "sbc", "umulh", "madd"):
                        assert needle in dis, (arch, opt, needle, dis[:2000])
                else:
                    for needle in ("addq", "adcq", "subq", "sbbq", "mulq", "shldq", "shrdq"):
                        assert needle in dis, (arch, opt, needle, dis[:2000])

            if can_run_native and arch == host_arch:
                for label, obj_path, harness_src in [
                    ("i128-ops", wrap_obj, I128_OPS_HARNESS_C),
                    ("i128-edge-cases", edge_obj, I128_EDGE_CASES_HARNESS_C),
                ]:
                    c_path = tmpdir / f"{label}.c"
                    c_path.write_text(harness_src)
                    exe_path = tmpdir / f"{label}-{opt}"
                    subprocess.run(["cc", "-O2", "-o", str(exe_path), str(obj_path), str(c_path)], check=True, timeout=30)
                    proc = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
                    assert proc.returncode == 0, (label, opt, proc.returncode, proc.stderr)


CC_FAST_WIDE_RETURN_LIR = b"""+++ sexp lir
(lir (schema 1) (name "cc_fast_wide_return")
  (entries
    (entry export "wide_i128_pair" fn0)
    (entry export "wide_i128_byte" fn1))
  (functions
    (fn fn0 "wide_i128_pair"
      (sig (cc fast) (params) (rets i128 i128))
      (block bb0
        (inst (res (v0 i128)) (const (i128 +1)))
        (inst (res (v1 i128)) (const (i128 +2)))
        (ret v0 v1)))
    (fn fn1 "wide_i128_byte"
      (sig (cc fast) (params) (rets i128 i8))
      (block bb0
        (inst (res (v0 i128)) (const (i128 +3)))
        (inst (res (v1 i8)) (const (i8 +7)))
        (ret v0 v1)))))
"""


def disasm_for_symbol(dis, symbol):
    marker = f"<{symbol}>:"
    start = dis.find(marker)
    assert start >= 0, (symbol, dis[:1000])
    section = dis[start:]
    end = section.find("\n\n", 1)
    return section if end < 0 else section[:end]


def test_cc_fast_wide_register_returns(tmpdir):
    """Pin the internal-only `cc fast` multi-GPR return convention (#1087).

    `(rets i128 i128)` returns four GPRs (RAX/RDX/RCX/R8 on x86-64, x0-x3 on
    AArch64) and `(rets i128 i8)` returns three. Those returns beyond SysV
    AMD64's two-GPR class (and AAPCS64's x0/x1 pair) are internal-only and not
    C-ABI compatible. Explicit `(entry export ...)` symbols with such
    signatures are still accepted and globally exported with no export-time
    refusal; C callers must use a single-return/out-pointer wrapper as
    `i128_ovf_sat_c` in `test_i128_ops` does. See README.md.
    """
    readme = (ROOT / "README.md").read_text()
    assert "internal-only" in readme and "C-ABI compatible" in readme, (
        "emitters/isa/README.md must document that cc fast returns beyond "
        "two GPRs are internal-only and not C-ABI compatible"
    )

    nm_tool = shutil.which("llvm-nm") or shutil.which("nm")
    assert nm_tool is not None, "missing llvm-nm / nm"
    objdump = shutil.which("llvm-objdump")

    for arch in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu"):
        prefix = "_" if arch == "aarch64-apple-darwin" else ""
        for opt in ("none", "basic"):
            # No export-time refusal: wide GPR returns stay accepted as
            # internal-only convention symbols.
            res = run(
                str(PLUGIN),
                "emit",
                "--arch",
                arch,
                "--opt",
                opt,
                input_bytes=CC_FAST_WIDE_RETURN_LIR,
            )
            obj_path = tmpdir / f"cc-fast-wide-return-{arch}-{opt}.o"
            obj_path.write_bytes(res.stdout)

            syms = parse_nm(nm_tool, obj_path)
            assert syms.get(prefix + "wide_i128_pair") == "T", (arch, opt, syms)
            assert syms.get(prefix + "wide_i128_byte") == "T", (arch, opt, syms)

            if objdump is not None:
                dis = subprocess.check_output(
                    [objdump, "-dr", str(obj_path)], text=True, timeout=30
                )
                pair_dis = disasm_for_symbol(dis, prefix + "wide_i128_pair")
                byte_dis = disasm_for_symbol(dis, prefix + "wide_i128_byte")
                if arch == "aarch64-apple-darwin":
                    for reg in ("x0", "x1", "x2", "x3"):
                        assert re.search(rf"\b{reg}\b", pair_dis), (arch, opt, reg, pair_dis)
                    for reg in ("x0", "x1", "x2"):
                        assert re.search(rf"\b{reg}\b", byte_dis), (arch, opt, reg, byte_dis)
                    assert not re.search(r"\bx3\b", byte_dis), (arch, opt, byte_dis)
                else:
                    for reg in ("%rax", "%rdx", "%rcx", "%r8"):
                        assert re.search(rf"{re.escape(reg)}\b", pair_dis), (arch, opt, reg, pair_dis)
                    for reg in ("%rax", "%rdx", "%rcx"):
                        assert re.search(rf"{re.escape(reg)}\b", byte_dis), (arch, opt, reg, byte_dis)
                    assert not re.search(r"%r8\b", byte_dis), (arch, opt, byte_dis)


AARCH64_SEQCST_ORDERING_LIR = b"""+++ sexp lir
(lir (schema 1) (name "aarch64_seqcst_ordering")
  (entries
    (entry export "sc_store_i64" fn0)
    (entry export "sc_store_i32" fn1)
    (entry export "sc_store_i16" fn2)
    (entry export "sc_store_i8" fn3)
    (entry export "rel_store_i64" fn4)
    (entry export "rlx_store_i64" fn5)
    (entry export "sc_load_i64" fn6)
    (entry export "acq_load_i64" fn7)
    (entry export "rlx_load_i64" fn8)
    (entry export "sc_store_load_i64" fn9))
  (functions
    (fn fn0 "sc_store_i64"
      (sig (cc fast) (params ptr i64) (rets))
      (block bb0 (params (v0 ptr) (v1 i64))
        (inst (res) (atomic store seq-cst v0 v1 #nil))
        (ret)))
    (fn fn1 "sc_store_i32"
      (sig (cc fast) (params ptr i32) (rets))
      (block bb0 (params (v0 ptr) (v1 i32))
        (inst (res) (atomic store seq-cst v0 v1 #nil))
        (ret)))
    (fn fn2 "sc_store_i16"
      (sig (cc fast) (params ptr i16) (rets))
      (block bb0 (params (v0 ptr) (v1 i16))
        (inst (res) (atomic store seq-cst v0 v1 #nil))
        (ret)))
    (fn fn3 "sc_store_i8"
      (sig (cc fast) (params ptr i8) (rets))
      (block bb0 (params (v0 ptr) (v1 i8))
        (inst (res) (atomic store seq-cst v0 v1 #nil))
        (ret)))
    (fn fn4 "rel_store_i64"
      (sig (cc fast) (params ptr i64) (rets))
      (block bb0 (params (v0 ptr) (v1 i64))
        (inst (res) (atomic store release v0 v1 #nil))
        (ret)))
    (fn fn5 "rlx_store_i64"
      (sig (cc fast) (params ptr i64) (rets))
      (block bb0 (params (v0 ptr) (v1 i64))
        (inst (res) (atomic store relaxed v0 v1 #nil))
        (ret)))
    (fn fn6 "sc_load_i64"
      (sig (cc fast) (params ptr) (rets i64))
      (block bb0 (params (v0 ptr))
        (inst (res (v1 i64)) (atomic load seq-cst v0 #nil #nil))
        (ret v1)))
    (fn fn7 "acq_load_i64"
      (sig (cc fast) (params ptr) (rets i64))
      (block bb0 (params (v0 ptr))
        (inst (res (v1 i64)) (atomic load acquire v0 #nil #nil))
        (ret v1)))
    (fn fn8 "rlx_load_i64"
      (sig (cc fast) (params ptr) (rets i64))
      (block bb0 (params (v0 ptr))
        (inst (res (v1 i64)) (atomic load relaxed v0 #nil #nil))
        (ret v1)))
    (fn fn9 "sc_store_load_i64"
      (sig (cc fast) (params ptr i64 ptr) (rets i64))
      (block bb0 (params (v0 ptr) (v1 i64) (v2 ptr))
        (inst (res) (atomic store seq-cst v0 v1 #nil))
        (inst (res (v3 i64)) (atomic load seq-cst v2 #nil #nil))
        (ret v3)))))
"""


def asm_for_symbol(asm_text, symbol):
    marker = f"{symbol}:\n"
    start = asm_text.find(marker)
    assert start >= 0, (symbol, asm_text[:1000])
    body = asm_text[start + len(marker):]
    m = re.search(r"^(?:\.globl |\.section |\.data|\.zerofill |_)", body, re.MULTILINE)
    return body if m is None else body[:m.start()]


def test_aarch64_seqcst_atomic_ordering(tmpdir):
    """Pin AArch64 seq-cst atomic store `stlr` + `dmb ish` lowering (#1039)."""
    objdump = shutil.which("llvm-objdump")
    sc_only_lir = (
        b'+++ sexp lir\n'
        b'(lir (schema 1) (name "sc_only")\n'
        b'  (entries (entry export "sc_st" fn0))\n'
        b'  (functions (fn fn0 "sc_st" (sig (cc fast) (params ptr i64) (rets))\n'
        b'    (block bb0 (params (v0 ptr) (v1 i64))\n'
        b'      (inst (res) (atomic store seq-cst v0 v1 #nil))\n'
        b'      (ret)))))\n'
    )
    rel_only_lir = sc_only_lir.replace(b"seq-cst", b"release")

    for opt in ("none", "basic"):
        asm_res = run(
            str(PLUGIN),
            "emit",
            "--arch",
            "aarch64-apple-darwin",
            "--asm",
            "--opt",
            opt,
            input_bytes=AARCH64_SEQCST_ORDERING_LIR,
        )
        asm_text = asm_res.stdout.decode("utf-8")
        assert ".long" not in asm_text, (opt, asm_text)

        for sym, mnem in [
            ("_sc_store_i64", "stlr"),
            ("_sc_store_i32", "stlr"),
            ("_sc_store_i16", "stlrh"),
            ("_sc_store_i8", "stlrb"),
        ]:
            body = asm_for_symbol(asm_text, sym)
            assert re.search(rf"\b{mnem}\s+[^\n]+\n\s*dmb ish\b", body), (opt, sym, body)

        rel_body = asm_for_symbol(asm_text, "_rel_store_i64")
        assert re.search(r"\bstlr\s+", rel_body) and "dmb ish" not in rel_body, (opt, rel_body)

        rlx_st_body = asm_for_symbol(asm_text, "_rlx_store_i64")
        assert re.search(r"\bstr\s+", rlx_st_body) and "stlr" not in rlx_st_body and "dmb ish" not in rlx_st_body, (opt, rlx_st_body)

        for sym in ("_sc_load_i64", "_acq_load_i64"):
            body = asm_for_symbol(asm_text, sym)
            assert re.search(r"\bldar\s+", body) and "dmb ish" not in body, (opt, sym, body)

        rlx_ld_body = asm_for_symbol(asm_text, "_rlx_load_i64")
        assert re.search(r"\bldr\s+", rlx_ld_body) and "ldar" not in rlx_ld_body and "dmb ish" not in rlx_ld_body, (opt, rlx_ld_body)

        sl_body = asm_for_symbol(asm_text, "_sc_store_load_i64")
        assert re.search(
            r"\bstlr\s+[^\n]+\n\s*dmb ish\b(?:\n(?!\s*ldar\b)[^\n]*)*\n\s*ldar\s+",
            sl_body,
        ), (opt, sl_body)
        assert sl_body.count("dmb ish") == 1, (opt, sl_body)

        sc_obj = run(str(PLUGIN), "emit", "--arch", "aarch64-apple-darwin", "--opt", opt, input_bytes=sc_only_lir).stdout
        rel_obj = run(str(PLUGIN), "emit", "--arch", "aarch64-apple-darwin", "--opt", opt, input_bytes=rel_only_lir).stdout
        sc_words = [int.from_bytes(sc_obj[i:i + 4], "little") for i in range(0, len(sc_obj) - 3, 4)]
        rel_words = [int.from_bytes(rel_obj[i:i + 4], "little") for i in range(0, len(rel_obj) - 3, 4)]
        assert any(
            (sc_words[i] & 0x3FFFFC00) == 0x089FFC00 and sc_words[i + 1] == 0xD5033BBF
            for i in range(len(sc_words) - 1)
        ), (opt, "missing stlr followed by dmb ish (0xd5033bbf) in Mach-O words")
        assert any((w & 0x3FFFFC00) == 0x089FFC00 for w in rel_words), (opt, "missing stlr in release object")
        assert 0xD5033BBF not in rel_words, (opt, "unexpected dmb ish in release object")

        if objdump is not None:
            obj_path = tmpdir / f"aarch64-seqcst-{opt}.o"
            obj_res = run(
                str(PLUGIN),
                "emit",
                "--arch",
                "aarch64-apple-darwin",
                "--opt",
                opt,
                input_bytes=AARCH64_SEQCST_ORDERING_LIR,
            )
            obj_path.write_bytes(obj_res.stdout)
            dis = subprocess.check_output([objdump, "-dr", str(obj_path)], text=True, timeout=30)
            for sym, mnem in [
                ("_sc_store_i64", "stlr"),
                ("_sc_store_i32", "stlr"),
                ("_sc_store_i16", "stlrh"),
                ("_sc_store_i8", "stlrb"),
            ]:
                sym_dis = disasm_for_symbol(dis, sym)
                assert re.search(rf"\b{mnem}\b[^\n]*\n[^\n]*\bdmb\tish\b", sym_dis), (opt, sym, sym_dis)
            sl_dis = disasm_for_symbol(dis, "_sc_store_load_i64")
            assert re.search(
                r"\bstlr\b[^\n]*\n[^\n]*\bdmb\tish\b[^\n]*\n(?:[^\n]*\n)*?[^\n]*\bldar\b",
                sl_dis,
            ), (opt, sl_dis)
            for sym in ("_rel_store_i64", "_rlx_store_i64", "_sc_load_i64", "_acq_load_i64", "_rlx_load_i64"):
                sym_dis = disasm_for_symbol(dis, sym)
                assert "dmb" not in sym_dis, (opt, sym, sym_dis)


def main():
    assert PLUGIN.is_file(), f"missing plugin binary: {PLUGIN}"
    caps = subprocess.run([str(PLUGIN), "capabilities"], capture_output=True, timeout=30)
    assert caps.returncode == 0, caps.stderr.decode(errors="replace")
    descriptor = json.loads(caps.stdout)
    assert descriptor["target"] == "isa"
    assert descriptor["supports_rational"] is True, descriptor
    assert descriptor["input_tiers"] == [
        {
            "tier": "lir",
            "schema_version": 1,
            "formats": [1],
            "features": [
                "atomics-v1",
                "float-32-v1",
                "float-64-v1",
                "fma-v1",
                "func-addr-v1",
                "i128-arith-v1",
                "int-64-v1",
                "int-div-v1",
                "mul-ovf-64-v1",
                "multi-return-v1",
                "saturating-arith-v1",
                "simd-128-v1",
            ],
        }
    ]

    refusal_cases = [
        ("schema-2", FIXTURE.read_bytes().replace(b"(schema 1)", b"(schema 2)"), "expected 1"),
        ("format-2", FIXTURE.read_bytes().replace(b"(schema 1)", b"(format 2) (requires ())"), "format version 2"),
        ("format-missing-requires", b'(lir (format 1) (name "n"))', "expected `(requires"),
        ("schema-with-requires", b'(lir (schema 1) (requires ()) (name "n"))', "unexpected header field `requires`"),
        ("format-unsorted-requires", b'(lir (format 1) (requires (simd-128-v1 fma-v1)) (name "n"))', "unsorted feature tag"),
        ("format-unsupported-feature", b'(lir (format 1) (requires (future-feature-v99)) (name "n") (functions))', "unsupported LIR required feature(s)"),
        ("legacy-target", b'(lir (schema 1) (name "n") (target "aarch64-apple-darwin"))', "legacy LIR"),
        ("validation-undef", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets i32)) (block bb0 (inst (res (v1 i32)) (bitnot v0)) (ret v1)))))', "undefined or non-dominating"),
        (
            "validation-large-dom-undef",
            (
                '(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params i32) (rets i32)) '
                + '(block bb0 (params (v0 i32)) (jmp (bb1))) '
                + " ".join(f"(block bb{i} (jmp (bb{i + 1})))" for i in range(1, 299))
                + ' (block bb299 (inst (res (v1 i32)) (bitnot v999)) (ret v1)))))'
            ).encode("utf-8"),
            "undefined or non-dominating",
        ),
        ("i128-const-overflow", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets i128)) (block bb0 (inst (res (v0 i128)) (const (i128 +170141183460469231731687303715884105728))) (ret v0)))))', "integer out of range"),
        ("unsupported-atomic-i128", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params ptr) (rets i128)) (block bb0 (params (v0 ptr)) (inst (res (v1 i128)) (atomic.load i128 v0 +0 relaxed)) (ret v1)))))', "malformed op"),
        ("unsupported-data-section", b'(lir (schema 1) (name "n") (data (obj data0 "d" (align 1) (readonly #true) (section ".isr_vector") (bytes 0))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))', ".isr_vector"),
        ("invalid-fn-section", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (section "bad section") (block bb0 (ret)))))', "invalid linker section name"),
        ("duplicate-main", b'(lir (schema 1) (name "n") (entries (entry main "a" fn0) (entry main "b" fn0)) (functions (fn fn0 "m" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))', "multiple main entries"),
        ("bad-main-param", b'(lir (schema 1) (name "n") (entries (entry main "main" fn0)) (functions (fn fn0 "m" (sig (cc fast) (params i64) (rets)) (block bb0 (params (v0 i64)) (ret)))))', "unsupported main entry parameter"),
        ("bad-main-ret", b'(lir (schema 1) (name "n") (entries (entry main "main" fn0)) (functions (fn fn0 "m" (sig (cc fast) (params) (rets i8)) (block bb0 (inst (res (v0 i8)) (const (i8 +0))) (ret v0)))))', "unsupported main entry return type"),
    ]
    for case_name, payload, needle in refusal_cases:
        refused = subprocess.run(
            [str(PLUGIN), "emit", "--arch", "x86_64-unknown-linux-gnu"],
            input=payload,
            capture_output=True,
            timeout=30,
        )
        assert refused.returncode == 2 and not refused.stdout, (case_name, refused.returncode, refused.stderr.decode(errors="replace"))
        refusal = json.loads(refused.stderr)
        assert refusal["issue"] == "isa_unsupported_lir", (case_name, refusal)
        assert needle in refusal["message"], (case_name, needle, refusal["message"])

    # Authored (section ".ramfunc") on add-checked.lir must never silently drop placement
    # (docs/design/lir-wire-v1.md §6.1 / #816 / #902).
    baseline_bytes = FIXTURE.read_bytes()
    sig_marker = b"(sig (cc fast) (params ptr i64 i64) (rets i64 i32))"
    assert baseline_bytes.count(sig_marker) == 1, "fixture missing unique signature line"
    sectioned_bytes = baseline_bytes.replace(
        sig_marker,
        sig_marker + b'\n      (section ".ramfunc")',
        1,
    )
    data_section_payload = b'(lir (schema 1) (name "n") (data (obj data0 "d" (align 1) (readonly #true) (section ".isr_vector") (bytes 0))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))'
    for arch, magic, text_marker in [
        ("aarch64-apple-darwin", b"\xcf\xfa\xed\xfe", b"__text"),
        ("x86_64-unknown-linux-gnu", b"\x7fELF", b".text"),
    ]:
        for opt_mode in ["none", "basic"]:
            base_res = subprocess.run(
                [str(PLUGIN), "emit", "--arch", arch, "--opt", opt_mode],
                input=baseline_bytes,
                capture_output=True,
                timeout=30,
            )
            assert base_res.returncode == 0, (arch, opt_mode, base_res.stderr.decode(errors="replace"))
            assert base_res.stdout.startswith(magic), (arch, opt_mode, base_res.stdout[:16])
            assert text_marker in base_res.stdout, (arch, opt_mode, text_marker)

            canon_bytes = baseline_bytes.replace(
                b"(schema 1)",
                b"(format 1) (requires (int-64-v1 multi-return-v1))",
                1,
            )
            canon_res = subprocess.run(
                [str(PLUGIN), "emit", "--arch", arch, "--opt", opt_mode],
                input=canon_bytes,
                capture_output=True,
                timeout=30,
            )
            assert canon_res.returncode == 0, (arch, opt_mode, "canonical", canon_res.stderr.decode(errors="replace"))
            assert canon_res.stdout == base_res.stdout, (arch, opt_mode, "canonical object must match legacy object")

            sec_res = subprocess.run(
                [str(PLUGIN), "emit", "--arch", arch, "--opt", opt_mode],
                input=sectioned_bytes,
                capture_output=True,
                timeout=30,
            )
            assert sec_res.stdout != base_res.stdout, (arch, opt_mode, "authored section was silently dropped")
            assert sec_res.returncode == 2 and not sec_res.stdout, (
                arch,
                opt_mode,
                sec_res.returncode,
                len(sec_res.stdout),
                sec_res.stderr.decode(errors="replace"),
            )
            refusal = json.loads(sec_res.stderr)
            assert refusal["kind"] == "refusal", (arch, opt_mode, refusal)
            assert refusal["issue"] == "isa_unsupported_lir", (arch, opt_mode, refusal)
            assert "fn0" in refusal["message"] and ".ramfunc" in refusal["message"], (arch, opt_mode, refusal)

            dsec_res = subprocess.run(
                [str(PLUGIN), "emit", "--arch", arch, "--opt", opt_mode],
                input=data_section_payload,
                capture_output=True,
                timeout=30,
            )
            assert dsec_res.returncode == 2 and not dsec_res.stdout, (
                arch,
                opt_mode,
                dsec_res.returncode,
                len(dsec_res.stdout),
                dsec_res.stderr.decode(errors="replace"),
            )
            drefusal = json.loads(dsec_res.stderr)
            assert drefusal["kind"] == "refusal", (arch, opt_mode, drefusal)
            assert drefusal["issue"] == "isa_unsupported_lir", (arch, opt_mode, drefusal)
            assert "data0" in drefusal["message"] and ".isr_vector" in drefusal["message"], (arch, opt_mode, drefusal)

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        elf = run(str(PLUGIN), "emit", "--arch", "x86_64-unknown-linux-gnu")
        elf_path = tmpdir / "add-checked-x86_64.o"
        elf_path.write_bytes(elf.stdout)
        assert elf.stdout.startswith(b"\x7fELF"), elf.stdout[:16]
        assert b".text" in elf.stdout, "ELF object has no .text section"

        macho = run(str(PLUGIN), "emit", "--arch", "aarch64-apple-darwin")
        macho_path = tmpdir / "add-checked-aarch64.o"
        macho_path.write_bytes(macho.stdout)
        assert macho.stdout.startswith(b"\xcf\xfa\xed\xfe"), macho.stdout[:16]
        assert b"__text" in macho.stdout, "Mach-O object has no __text section"

        test_entry_contracts(tmpdir)
        test_trap_symbols(tmpdir)
        test_abi_spilled_and_large_frames(tmpdir)
        test_m1_3b_ops(tmpdir)
        test_aarch64_seqcst_atomic_ordering(tmpdir)
        test_func_addr_and_data_sections(tmpdir)
        test_float_ops(tmpdir)
        test_scalar_int_ops(tmpdir)
        test_i128_ops(tmpdir)
        test_cc_fast_wide_register_returns(tmpdir)

    print("PASS ISA object generation + entry adapter + ABI spilled-arg/large-frame + data/func.addr + float + scalar-int/switch/mem/fence + i128 + cc fast wide-return contracts (x86-64 ELF + AArch64 Mach-O)")


if __name__ == "__main__":
    main()
