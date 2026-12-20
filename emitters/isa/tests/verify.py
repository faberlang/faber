#!/usr/bin/env python3
"""Smoke- and native-entry-test real ISA object generation from schema-1 LIR documents."""

import json
import os
from pathlib import Path
import platform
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


def main():
    assert PLUGIN.is_file(), f"missing plugin binary: {PLUGIN}"
    caps = subprocess.run([str(PLUGIN), "capabilities"], capture_output=True, timeout=30)
    assert caps.returncode == 0, caps.stderr.decode(errors="replace")
    descriptor = json.loads(caps.stdout)
    assert descriptor["target"] == "isa"
    assert descriptor["input_tiers"] == ["lir"]
    assert descriptor["schema_versions"] == {"lir": 1}

    refusal_cases = [
        ("schema-2", FIXTURE.read_bytes().replace(b"(schema 1)", b"(schema 2)"), "expected 1"),
        ("legacy-target", b'(lir (schema 1) (name "n") (target "aarch64-apple-darwin"))', "legacy LIR"),
        ("validation-undef", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets i32)) (block bb0 (inst (res (v1 i32)) (bitnot v0)) (ret v1)))))', "undefined or non-dominating"),
        ("unsupported-op-float", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params f64 f64) (rets f64)) (block bb0 (params (v0 f64) (v1 f64)) (inst (res (v2 f64)) (float fadd v0 v1)) (ret v2)))))', "unsupported LIR op"),
        ("unsupported-const-i128", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets i128)) (block bb0 (inst (res (v0 i128)) (const (i128 +1))) (ret v0)))))', "unsupported const type: i128"),
        ("unsupported-term-switch", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params i32) (rets i32)) (block bb0 (params (v0 i32)) (switch v0 (cases (1 (bb1))) (bb1))) (block bb1 (inst (res (v1 i32)) (const (i32 +0))) (ret v1)))))', "switch"),
        ("unsupported-data", b'(lir (schema 1) (name "n") (data (obj data0 "d" (align 1) (readonly #true) (bytes 0))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))', "data"),
        ("unsupported-data-section", b'(lir (schema 1) (name "n") (data (obj data0 "d" (align 1) (readonly #true) (section ".isr_vector") (bytes 0))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))', ".isr_vector"),
        ("unsupported-cmp-float", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params f64 f64) (rets i8)) (block bb0 (params (v0 f64) (v1 f64)) (inst (res (v2 i8)) (cmp feq v0 v1)) (ret v2)))))', "float cmp"),
        ("unsupported-convert-sitofp", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params i32) (rets f64)) (block bb0 (params (v0 i32)) (inst (res (v1 f64)) (convert sitofp v0 f64)) (ret v1)))))', "sitofp"),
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

    print("PASS ISA object generation + entry adapter + ABI spilled-arg/large-frame contracts (x86-64 ELF + AArch64 Mach-O)")


if __name__ == "__main__":
    main()
