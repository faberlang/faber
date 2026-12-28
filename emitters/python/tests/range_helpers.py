#!/usr/bin/env python3
"""Verify selective Python `_walk` and `itertools` emission across single and split artifacts."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = Path(os.environ.get("PYTHON_EMITTER", ROOT / "target/faber-emit-python")).resolve()
FABER = os.environ.get("FABER", "faber")


def run(*cmd, data=None, env=None, status=0):
    result = subprocess.run(cmd, input=data, capture_output=True, text=True,
                            env=env, timeout=90)
    assert result.returncode == status, (cmd, result.returncode, result.stdout, result.stderr)
    return result


def emit_single(root, name, source):
    src = root / f"{name}.fab"
    src.write_text(source)
    hir = run(FABER, "emit", "--target", "hir", src).stdout
    first = run(PLUGIN, "build", data=hir).stdout
    second = run(PLUGIN, "build", data=hir).stdout
    assert first == second, f"nondeterministic output for {name}"
    return first


def make_probe_env(root, capture):
    probe = root / "faber-emit-pyprobe"
    probe.write_text("""#!/bin/sh
set -eu
if [ "$1" = capabilities ]; then
  printf '%s\\n' "$CAPS"
else
  python3 -c 'import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$CAPTURE"
  cp -R "$2" "$CAPTURE"
  exec "$PLUGIN" "$1" "$2"
fi
""")
    probe.chmod(0o755)
    caps = json.loads(run(PLUGIN, "capabilities").stdout)
    caps["target"] = "pyprobe"
    return dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
                CAPS=json.dumps(caps), CAPTURE=str(capture), PLUGIN=str(PLUGIN))


def build_package(root, pkg_dir, env, capture):
    env["CAPTURE"] = str(capture)
    linked = run(FABER, "emit", "--package", "--target", "pyprobe", pkg_dir, env=env).stdout
    linked_again = run(PLUGIN, "build", capture).stdout
    assert linked == linked_again, "nondeterministic linked package output"
    split_raw = run(PLUGIN, "build-files", capture).stdout
    split_again = run(PLUGIN, "build-files", capture).stdout
    assert split_raw == split_again, "nondeterministic split package output"
    decoded = json.loads(split_raw)
    assert decoded["entry"] == "main.py"
    files = {item["path"]: item["text"] for item in decoded["files"]}
    return linked, files


def run_split(files, status=0, stderr=""):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for path, text in files.items():
            dest = out / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
        res = run("python3", out / "main.py", status=status)
        assert res.stderr == stderr, (res.stdout, res.stderr, stderr)
        return res.stdout


def assert_import_guarded(code):
    guard = "if _script_dir:\n    _first = sys.path.pop(0)\ntry:\n"
    fin = "finally:\n    if _script_dir:\n        sys.path.insert(0, _first)\n"
    start = code.index(guard)
    end = code.index(fin, start)
    assert "    import itertools\n" in code[start:end]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. Minimal program: neither `_walk` nor `import itertools`.
        minimal = emit_single(root, "minimal", '''import from "norma:console"
main {
    console.out ⇇ "ok\\n"
}
''')
        assert "def _walk(" not in minimal
        assert "import itertools" not in minimal
        assert "_script_dir =" in minimal
        assert "sys.setrecursionlimit(" in minimal
        assert "def _excepthook(" in minimal
        assert "getcontext().prec" in minimal

        # Stdlib shadowing check for decimal.py (minimal script).
        decimal_script = root / "decimal.py"
        decimal_script.write_text(minimal)
        assert run("python3", decimal_script).stdout == "ok\n"

        # 2. Range user: both `def _walk` and `import itertools`.
        range_code = emit_single(root, "range_user", '''import from "norma:console"
main {
    mut signed asc ← 0
    for range 1 … 4 let i {
        asc ← asc + i
    }
    mut signed desc ← 0
    for reverse 0 … 6 step 2 let j {
        desc ← desc * 10 + j
    }
    console.out ⇇ "§ §\\n"(asc, desc)
}
''')
        assert "def _walk(" in range_code
        assert_import_guarded(range_code)
        range_script = root / "range_user.py"
        range_script.write_text(range_code)
        assert run("python3", range_script).stdout == "10 6420\n"

        # 2b. Range error check: non-positive step traps with exit 70.
        range_err_code = emit_single(root, "range_err", '''import from "norma:console"
main {
    let signed step_val ← 0
    for range 0 ‥ 3 step step_val let i {
        console.out ⇇ "§\\n"(i)
    }
}
''')
        assert "def _walk(" in range_err_code
        err_script = root / "range_err.py"
        err_script.write_text(range_err_code)
        err_res = run("python3", err_script, status=70)
        assert "range step must be positive" in err_res.stderr, err_res.stderr

        # 3. Direct itertools.product user (shaped tensor iteration, no ranges):
        #    `import itertools` present, `def _walk` absent.
        product_code = emit_single(root, "product_user", '''import from "norma:console"
main {
    let tensor<signed, [2, 3]> grid ↤ [[1, 2, 3], [4, 5, 6]]
    mut signed acc ← 0
    for from grid at [r, c] let v {
        acc ← acc + (r + 1) * (c + 1) * v
    }
    console.out ⇇ "§\\n"(acc)
}
''')
        assert "def _walk(" not in product_code
        assert "itertools.product(" in product_code
        assert_import_guarded(product_code)

        # Stdlib shadowing check for itertools.py.
        itertools_script = root / "itertools.py"
        itertools_script.write_text(product_code)
        assert run("python3", itertools_script).stdout == "78\n"

        # 4. Split packages:
        pkg = root / "pkg"
        src = pkg / "src"
        src.mkdir(parents=True)
        (pkg / "faber.toml").write_text(
            '[package]\nname = "pkg"\n[paths]\nsource = "src"\nentry = "main.fab"\n')
        env = make_probe_env(root, root / "cap")

        # 4a. Sibling-only range user + sibling error propagation.
        (src / "helper.fab").write_text('''module helper
@ public
fn sum_range(signed n) → signed ⇥ string {
    if n ≺ 0 { throw "negative bound" }
    mut signed total ← 0
    for range 1 … n let i {
        total ← total + i
    }
    return total
}
''')
        (src / "main.fab").write_text('''import from "norma:console"
import from "./helper"
main {
    do {
        console.out ⇇ "§\\n"(helper.sum_range(4))
        console.out ⇇ "§\\n"(helper.sum_range(-1))
    }
    catch err {
        console.out ⇇ "caught:§\\n"(err)
    }
}
''')
        linked, files = build_package(root, pkg, env, root / "cap_range")
        assert "def _walk(" in linked
        assert_import_guarded(linked)
        assert "def _walk(" in files["_faber_error.py"]
        assert_import_guarded(files["_faber_error.py"])
        assert "FaberError = _Failure" in files["_faber_error.py"]
        assert "__all__ = " in files["_faber_error.py"]
        assert sum(t.count("_UNSET = object()") for t in files.values()) == 1
        assert "def _walk(" not in files["main.py"]
        assert "def _walk(" not in files["helper.py"]
        linked_file = root / "pkg_range.py"
        linked_file.write_text(linked)
        expected = "10\ncaught:negative bound\n"
        assert run("python3", linked_file).stdout == expected
        assert run_split(files) == expected

        # 4b. Sibling-only itertools.product user (no range).
        (src / "helper.fab").write_text('''module helper
@ public
fn weighted_sum(tensor<signed, [2, 2]> grid) → signed {
    mut signed total ← 0
    for from grid at [r, c] let v {
        total ← total + (r * 2 + c + 1) * v
    }
    return total
}
''')
        (src / "main.fab").write_text('''import from "norma:console"
import from "./helper"
main {
    let tensor<signed, [2, 2]> grid ↤ [[1, 2], [3, 4]]
    console.out ⇇ "§\\n"(helper.weighted_sum(grid))
}
''')
        linked_p, files_p = build_package(root, pkg, env, root / "cap_product")
        assert "def _walk(" not in linked_p
        assert_import_guarded(linked_p)
        assert "def _walk(" not in files_p["_faber_error.py"]
        assert_import_guarded(files_p["_faber_error.py"])
        linked_p_file = root / "pkg_product.py"
        linked_p_file.write_text(linked_p)
        assert run("python3", linked_p_file).stdout == "30\n"
        assert run_split(files_p) == "30\n"

        # 4c. Split package with NO range and NO itertools.product + sibling error propagation.
        (src / "helper.fab").write_text('''module helper
@ public
fn check(signed n) → signed ⇥ string {
    if n ≺ 1 { throw "too small" }
    return n + 10
}
''')
        (src / "main.fab").write_text('''import from "norma:console"
import from "./helper"
main {
    do {
        console.out ⇇ "§\\n"(helper.check(5))
        console.out ⇇ "§\\n"(helper.check(0))
    }
    catch err {
        console.out ⇇ "err:§\\n"(err)
    }
}
''')
        linked_min, files_min = build_package(root, pkg, env, root / "cap_min")
        assert "def _walk(" not in linked_min
        assert "import itertools" not in linked_min
        assert "def _walk(" not in files_min["_faber_error.py"]
        assert "import itertools" not in files_min["_faber_error.py"]
        assert "FaberError = _Failure" in files_min["_faber_error.py"]
        assert "__all__ = " in files_min["_faber_error.py"]
        linked_min_file = root / "pkg_min.py"
        linked_min_file.write_text(linked_min)
        expected_min = "15\nerr:too small\n"
        assert run("python3", linked_min_file).stdout == expected_min
        assert run_split(files_min) == expected_min

    print("Selective Python _walk/itertools tree-shaking checks passed")


if __name__ == "__main__":
    main()
