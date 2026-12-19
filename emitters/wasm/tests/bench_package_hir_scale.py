#!/usr/bin/env python3
"""Local benchmark and parity harness for large shared-import package HIR emission (#233 / #224).

Measures matched compiler + `faber-emit-wasm` pairs under the same HIR schema:
  - baseline:  full local provider carriage (`package_omit_local_providers` omitted from capabilities)
  - candidate: reduced local provider carriage (`package_omit_local_providers: true`)

Reports per profile and mode:
  - source lines, local module count, distinct local edges, local import statements
  - package.json bytes, document count, total HIR bytes, entry/largest doc bytes
  - direct, recursive (total), and failed embedded provider counts
  - parent peak RSS, child peak RSS, true concurrent process-group peak RSS
    (summed across all PIDs in the same PGID at the same sample instant),
    swap before/after/delta, and elapsed wall time
  - .wasm byte/SHA-256 parity, Node host.mjs + browser.mjs execution,
    exported `@ answer` routes, and error-case parity
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
RUNTIME_DIR = WASM_DIR / "runtime"

MOD = 1_000_000_007
GIB = 1024 * 1024 * 1024
MIB = 1024 * 1024


@dataclass
class Profile:
    fan_out: int
    cross_links: int
    body_lines: int

    @property
    def local_modules(self) -> int:
        return 4 + 2 * self.fan_out

    @property
    def label(self) -> str:
        return f"m{self.local_modules}-x{self.cross_links}-b{self.body_lines}"


NAMED_PROFILES: dict[str, Profile] = {
    "m8": Profile(fan_out=2, cross_links=2, body_lines=535),
    "m12": Profile(fan_out=4, cross_links=4, body_lines=535),
    "m36": Profile(fan_out=16, cross_links=4, body_lines=535),
    "m80": Profile(fan_out=38, cross_links=5, body_lines=535),
}

FULL_CARRIAGE_MAX_EXCLUSIVE_MODULES = 36


def normalize_mode(mode: str) -> str:
    """Map mode aliases (`full`/`reduced`) to canonical harness modes (`baseline`/`candidate`)."""
    m = mode.strip().lower()
    if m in ("baseline", "full"):
        return "baseline"
    if m in ("candidate", "reduced"):
        return "candidate"
    raise ValueError(f"unknown mode {mode!r}; expected one of baseline, full, candidate, reduced")


def validate_profile_modes(profiles: list[Profile], modes: list[str]) -> list[str]:
    """Validate requested profiles/modes and refuse full carriage on m36/m80 or larger."""
    canonical = [normalize_mode(m) for m in modes]
    for profile in profiles:
        for mode in canonical:
            if mode == "baseline" and profile.local_modules >= FULL_CARRIAGE_MAX_EXCLUSIVE_MODULES:
                raise ValueError(
                    f"refusing full local provider carriage (mode={mode!r}) on profile "
                    f"{profile.label!r} ({profile.local_modules} local modules >= "
                    f"{FULL_CARRIAGE_MAX_EXCLUSIVE_MODULES}); use reduced/candidate mode instead"
                )
    return canonical


@dataclass
class FixtureStats:
    source_lines: int
    local_modules: int
    distinct_local_edges: int
    local_import_stmts: int
    extlib_import_stmts: int
    expected_checksum: int
    expected_answers: dict[str, str]


@dataclass
class TransportStats:
    package_json_bytes: int
    document_count: int
    total_document_bytes: int
    entry_document_name: str
    entry_document_bytes: int
    largest_document_name: str
    largest_document_bytes: int
    direct_embedded_providers: int
    total_embedded_providers: int
    failed_embedded_providers: int
    provider_scan_s: float


@dataclass
class RunMetrics:
    repeat: int
    elapsed_s: float
    returncode: int
    aborted_reason: str | None
    parent_peak_rss_bytes: int
    child_peak_rss_bytes: int
    concurrent_peak_rss_bytes: int
    concurrent_peak_parent_rss_bytes: int
    concurrent_peak_child_rss_bytes: int
    concurrent_peak_time_s: float
    concurrent_peak_procs: list[str]
    sample_count: int
    swap_before_used_mib: float
    swap_after_used_mib: float
    swap_delta_mib: float
    wasm_bytes: int | None
    wasm_sha256: str | None
    swap_peak_delta_mib: float = 0.0


def _diamond_body_helper(stem: str, seed: int, body_lines: int) -> str:
    if body_lines <= 0:
        return ""
    lines = [
        f"\nfn {stem}_work(int x) → int {{",
        f"    mut int acc ← x % {MOD}",
    ]
    for step in range(body_lines):
        delta = ((seed + step) % 7) + 1
        if step % 3 == 0:
            lines.append(f"    acc ← acc * 3 + x + {delta}")
        elif step % 3 == 1:
            lines.append(f"    acc ← acc % {MOD}")
        else:
            mod_k = ((seed + step) % 5) + 3
            rem_k = step % mod_k
            bonus = ((seed * 3 + step) % 11) + 1
            lines.append(
                f"    if (acc % {mod_k}) ≡ {rem_k} then acc ← acc + {bonus}"
            )
    lines.append("    return acc\n}\n")
    return "\n".join(lines)


def _expected_work(seed: int, x: int, body_lines: int) -> int:
    if body_lines <= 0:
        return 0
    acc = x % MOD
    for step in range(body_lines):
        delta = ((seed + step) % 7) + 1
        if step % 3 == 0:
            acc = acc * 3 + x + delta
        elif step % 3 == 1:
            acc = acc % MOD
        else:
            mod_k = ((seed + step) % 5) + 3
            rem_k = step % mod_k
            bonus = ((seed * 3 + step) % 11) + 1
            if (acc % mod_k) == rem_k:
                acc = acc + bonus
    return acc


def build_diamond_fixture(root: pathlib.Path, profile: Profile) -> tuple[pathlib.Path, pathlib.Path, FixtureStats]:
    """Generate the #227 shared-import diamond topology at scale with meaningful bodies and `@ answer` routes."""
    if profile.fan_out < 2:
        raise ValueError("fan_out must be >= 2")

    vendor_home = root / "vendor"
    extlib_dir = vendor_home / "extlib"
    consumer_dir = root / "consumer"
    (extlib_dir / "src").mkdir(parents=True, exist_ok=True)
    (consumer_dir / "src" / "core").mkdir(parents=True, exist_ok=True)
    (consumer_dir / "src" / "alt").mkdir(parents=True, exist_ok=True)

    source_lines = 0
    distinct_edges: set[tuple[str, str]] = set()
    local_import_stmts = 0
    extlib_import_stmts = 0

    def write_counted(path: pathlib.Path, content: str) -> None:
        nonlocal source_lines
        source_lines += len(content.splitlines())
        path.write_text(content, encoding="utf-8")

    def add_local_edge(importer: str, target: str) -> None:
        nonlocal local_import_stmts
        local_import_stmts += 1
        distinct_edges.add((importer, target))

    write_counted(
        extlib_dir / "faber.toml",
        '[package]\nname = "extlib"\nversion = "0.1.0"\n\n'
        '[library]\nprovider = "extlib"\n\n'
        '[paths]\nsource = "src"\n\n'
        '[build]\nkind = "lib"\ntargets = ["rust"]\n',
    )
    write_counted(
        extlib_dir / "src" / "badge.fab",
        '+++\nlocale = "en"\n+++\n\n@ public\nfn tag() → int {\n    return 7001\n}\n',
    )
    write_counted(
        consumer_dir / "faber.toml",
        '[package]\nname = "shared-import-diamond"\nversion = "0.1.0"\nedition = "balbus"\n\n'
        '[routes]\ndia = "@demo/dia"\n\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
        '[paths.templates]\ncore = "src/core"\nalt = "src/alt"\nmid = "src/mid"\n\n'
        '[locale]\nlocale = "en"\n',
    )

    leaf_extra = _diamond_body_helper("leaf", 1, profile.body_lines)
    leaf_call = "leaf_work(x)" if profile.body_lines > 0 else "x"
    write_counted(
        consumer_dir / "src" / "core" / "leaf.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule leaf\n"
        f"{leaf_extra}\n"
        f"@ public\nfn leaf_base(int x) → int {{\n    return {leaf_call} + 11\n}}\n\n"
        "@ public\nfn leaf_sel() → int {\n    return 13\n}\n",
    )

    core_util_extra = _diamond_body_helper("core_util", 2, profile.body_lines)
    core_util_call = "core_util_work(0) + " if profile.body_lines > 0 else ""
    add_local_edge("src/core/util.fab", "src/core/leaf.fab")
    write_counted(
        consumer_dir / "src" / "core" / "util.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\n"
        'import from "./leaf" let core_leaf\n'
        f"{core_util_extra}\n"
        f"@ public\nfn code() → int {{\n    return {core_util_call}201 + core_leaf.leaf_base(0)\n}}\n",
    )

    alt_util_extra = _diamond_body_helper("alt_util", 3, profile.body_lines)
    alt_util_call = "alt_util_work(0) + " if profile.body_lines > 0 else ""
    add_local_edge("src/alt/util.fab", "src/core/leaf.fab")
    extlib_import_stmts += 1
    write_counted(
        consumer_dir / "src" / "alt" / "util.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\n"
        'import from "§core/leaf" let alt_leaf\n'
        'import from "extlib:badge" let ext_badge\n'
        f"{alt_util_extra}\n"
        f"@ public\nfn code() → int {{\n    return {alt_util_call}307 + alt_leaf.leaf_base(0) + ext_badge.tag()\n}}\n",
    )

    main_imports = [
        'import from "norma:console"',
        'import from "§core/leaf" let tpl_leaf',
        'import from "./core/leaf" let rel_leaf',
        'import from "./core/util" let core_util',
        'import from "./alt/util" let alt_util',
        'import from "extlib:badge" let ext_badge',
    ]
    add_local_edge("src/main.fab", "src/core/leaf.fab")
    add_local_edge("src/main.fab", "src/core/leaf.fab")
    add_local_edge("src/main.fab", "src/core/util.fab")
    add_local_edge("src/main.fab", "src/alt/util.fab")
    extlib_import_stmts += 1

    main_terms = [
        "tpl_leaf.leaf_base(1)",
        "rel_leaf.leaf_base(2)",
        "core_util.code()",
        "alt_util.code()",
        "ext_badge.tag()",
    ]

    leaf_base = lambda x: _expected_work(1, x, profile.body_lines) + 11
    core_util_val = _expected_work(2, 0, profile.body_lines) + 201 + leaf_base(0)
    extlib_tag = 7001
    alt_util_val = _expected_work(3, 0, profile.body_lines) + 307 + leaf_base(0) + extlib_tag
    total = leaf_base(1) + leaf_base(2) + core_util_val + alt_util_val + extlib_tag
    mid_branch = profile.fan_out // 2
    last_branch = profile.fan_out - 1
    branch_evals: dict[int, int] = {}

    for branch in range(profile.fan_out):
        bdir = consumer_dir / "src" / "mid" / f"branch_{branch}"
        bdir.mkdir(parents=True, exist_ok=True)
        helper_rel = f"src/mid/branch_{branch}/helper.fab"
        node_rel = f"src/mid/branch_{branch}/node.fab"

        helper_val_base = 500 + branch * 13
        helper_extra = _diamond_body_helper("helper", 10 + branch, profile.body_lines)
        helper_call = "helper_work(0) + " if profile.body_lines > 0 else ""
        add_local_edge(helper_rel, "src/core/leaf.fab")
        write_counted(
            bdir / "helper.fab",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\n"
            'import from "§core/leaf" let helper_leaf\n'
            f"{helper_extra}\n"
            f"@ public\nfn helper_val() → int {{\n    return {helper_call}{helper_val_base} + helper_leaf.leaf_base(0)\n}}\n",
        )
        helper_val = _expected_work(10 + branch, 0, profile.body_lines) + helper_val_base + leaf_base(0)

        node_imports = [
            'import from "§core/leaf" let core_leaf',
            'import from "§core/leaf" let { leaf_sel }',
            'import from "§core/util" let core_util',
            'import from "§alt/util" let alt_util',
            'import from "./helper" let local_helper',
            'import from "extlib:badge" let ext_badge',
        ]
        add_local_edge(node_rel, "src/core/leaf.fab")
        add_local_edge(node_rel, "src/core/leaf.fab")
        add_local_edge(node_rel, "src/core/util.fab")
        add_local_edge(node_rel, "src/alt/util.fab")
        add_local_edge(node_rel, helper_rel)
        extlib_import_stmts += 1

        tag = 1000 + branch * 17
        node_extra = _diamond_body_helper("node", 100 + branch, profile.body_lines)
        node_call = "node_work(0) + " if profile.body_lines > 0 else ""
        node_terms = [
            f"{node_call}branch_tag()",
            f"core_leaf.leaf_base({branch})",
            "leaf_sel()",
            "core_util.code()",
            "alt_util.code()",
            "local_helper.helper_val()",
            "ext_badge.tag()",
        ]
        branch_eval = (
            _expected_work(100 + branch, 0, profile.body_lines)
            + tag
            + leaf_base(branch)
            + 13
            + core_util_val
            + alt_util_val
            + helper_val
            + extlib_tag
        )
        for prev in range(max(0, branch - profile.cross_links), branch):
            node_imports.append(f'import from "§mid/branch_{prev}/node" let prev_{prev}')
            node_terms.append(f"prev_{prev}.branch_tag()")
            add_local_edge(node_rel, f"src/mid/branch_{prev}/node.fab")
            branch_eval += 1000 + prev * 17

        branch_evals[branch] = branch_eval
        total += branch_eval

        routes_block = ""
        answer_block = ""
        if branch in (0, last_branch):
            routes_block = "\n[routes]\ndia = \"@demo/dia\"\n"
            answer_block += (
                f"\n@ answer 'dia:branch_{branch}'\n"
                f"fn ans_branch_{branch}(int x) → int {{\n    return eval() + x\n}}\n"
            )
            if branch == 0:
                answer_block += (
                    "\n@ answer 'dia:leaf_sel'\n"
                    "fn ans_leaf_sel(int x) → int {\n    return leaf_sel() + x\n}\n"
                )

        node_eval_lines = ["    mut int total ← 0"]
        for term in node_terms:
            node_eval_lines.append(f"    total ← total + {term}")
        node_eval_lines.append("    return total")
        write_counted(
            bdir / "node.fab",
            f"+++ toml\nlocale = \"en\"\n{routes_block}\n+++ faber\nmodule node\n\n"
            + "\n".join(node_imports)
            + f"\n{node_extra}\n"
            + f"@ public\nfn branch_tag() → int {{\n    return {tag}\n}}\n\n"
            + "@ public\nfn eval() → int {\n"
            + "\n".join(node_eval_lines)
            + "\n}\n"
            + answer_block,
        )
        main_imports.append(f'import from "./mid/branch_{branch}/node" let branch_{branch}')
        main_terms.append(f"branch_{branch}.eval()")
        add_local_edge("src/main.fab", node_rel)

    main_body_lines = ["    mut int total ← 0"]
    for term in main_terms:
        main_body_lines.append(f"    total ← total + {term}")
    main_body_lines.append('    console.out ⇇ "§\\n"(total)')
    write_counted(
        consumer_dir / "src" / "main.fab",
        "+++ toml\nlocale = \"en\"\n\n[routes]\ndia = \"@demo/dia\"\n\n+++ faber\n"
        + "\n".join(main_imports)
        + "\n\nmain {\n"
        + "\n".join(main_body_lines)
        + "\n}\n"
        + "\n@ answer 'dia:core_util'\nfn ans_core_util(int x) → int {\n    return core_util.code() + x\n}\n"
        + "\n@ answer 'dia:alt_util'\nfn ans_alt_util(int x) → int {\n    return alt_util.code() + x\n}\n"
        + f"\n@ answer 'dia:branch_mid'\nfn ans_branch_mid(int x) → int {{\n    return branch_{mid_branch}.eval() + x\n}}\n",
    )

    expected_answers = {
        "dia:core_util": str(core_util_val),
        "dia:alt_util": str(alt_util_val),
        "dia:leaf_sel": "13",
        "dia:branch_0": str(branch_evals[0]),
        "dia:branch_mid": str(branch_evals[mid_branch]),
        f"dia:branch_{last_branch}": str(branch_evals[last_branch]),
    }
    stats = FixtureStats(
        source_lines=source_lines,
        local_modules=profile.local_modules,
        distinct_local_edges=len(distinct_edges),
        local_import_stmts=local_import_stmts,
        extlib_import_stmts=extlib_import_stmts,
        expected_checksum=total,
        expected_answers=expected_answers,
    )
    return vendor_home, consumer_dir, stats


def _read_swap_used_mib() -> float:
    if sys.platform != "darwin":
        try:
            info = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8")
            total = free = 0
            for line in info.splitlines():
                if line.startswith("SwapTotal:"):
                    total = int(line.split()[1])
                elif line.startswith("SwapFree:"):
                    free = int(line.split()[1])
            return max(0.0, (total - free) / 1024.0)
        except OSError:
            return 0.0
    r = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=False)
    m = re.search(r"used\s*=\s*([0-9.]+)M", r.stdout)
    return float(m.group(1)) if m else 0.0


def _query_pgid_rss(pgid: int, parent_pid: int) -> tuple[int, int, list[str]]:
    """Return (parent_rss_bytes, child_rss_bytes, process_names) for all live PIDs in `pgid`."""
    r = subprocess.run(
        ["ps", "-eo", "pid=,pgid=,rss=,comm="],
        capture_output=True,
        text=True,
        check=False,
    )
    parent_rss = 0
    child_rss = 0
    names: list[str] = []
    for line in r.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            row_pgid = int(parts[1])
            rss_kib = int(parts[2])
        except ValueError:
            continue
        if row_pgid != pgid:
            continue
        rss_bytes = rss_kib * 1024
        name = pathlib.Path(parts[3].strip()).name
        names.append(f"{name}:{pid}")
        if pid == parent_pid:
            parent_rss += rss_bytes
        else:
            child_rss += rss_bytes
    return parent_rss, child_rss, names


def _kill_pgid(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    time.sleep(0.5)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return


def _run_with_pgid_sampling(
    cmd: list[str],
    env: dict[str, str],
    *,
    repeat: int,
    sample_ms: int,
    max_rss_bytes: int,
    timeout_s: float,
    out_dir: pathlib.Path,
    max_swap_delta_mib: float | None = None,
    cwd: pathlib.Path | None = None,
    capture_stdio: bool = False,
) -> RunMetrics | tuple[RunMetrics, str, str]:
    swap_before = _read_swap_used_mib()
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        start_new_session=True,
    )
    pgid = proc.pid
    stop = threading.Event()
    aborted: list[str] = []
    lock = threading.Lock()
    state = {
        "parent_peak": 0,
        "child_peak": 0,
        "concurrent_peak": 0,
        "concurrent_peak_parent": 0,
        "concurrent_peak_child": 0,
        "concurrent_peak_time": 0.0,
        "concurrent_peak_procs": [],
        "samples": 0,
        "swap_peak_delta": 0.0,
    }
    interval_s = max(0.005, sample_ms / 1000.0)
    swap_check_every = max(1, int(250 / max(1, sample_ms)))

    def sampler() -> None:
        sample_idx = 0
        while not stop.is_set():
            now = time.perf_counter() - t0
            p_rss, c_rss, names = _query_pgid_rss(pgid, proc.pid)
            total = p_rss + c_rss
            with lock:
                state["samples"] += 1
                sample_idx = state["samples"]
                if p_rss > state["parent_peak"]:
                    state["parent_peak"] = p_rss
                if c_rss > state["child_peak"]:
                    state["child_peak"] = c_rss
                if total > state["concurrent_peak"]:
                    state["concurrent_peak"] = total
                    state["concurrent_peak_parent"] = p_rss
                    state["concurrent_peak_child"] = c_rss
                    state["concurrent_peak_time"] = now
                    state["concurrent_peak_procs"] = names
            if total > max_rss_bytes:
                with lock:
                    if not aborted:
                        aborted.append(f"concurrent_rss_cap_exceeded ({total / GIB:.2f} GiB > {max_rss_bytes / GIB:.2f} GiB)")
                _kill_pgid(pgid)
                return
            if max_swap_delta_mib is not None and (sample_idx == 1 or sample_idx % swap_check_every == 0):
                cur_swap = _read_swap_used_mib()
                cur_delta = cur_swap - swap_before
                with lock:
                    if cur_delta > state["swap_peak_delta"]:
                        state["swap_peak_delta"] = cur_delta
                if cur_delta > max_swap_delta_mib:
                    with lock:
                        if not aborted:
                            aborted.append(
                                f"swap_delta_cap_exceeded ({cur_delta:+.1f} MiB > {max_swap_delta_mib:.1f} MiB)"
                            )
                    _kill_pgid(pgid)
                    return
            if now > timeout_s:
                with lock:
                    if not aborted:
                        aborted.append(f"timeout_exceeded ({now:.1f}s > {timeout_s:.1f}s)")
                _kill_pgid(pgid)
                return
            stop.wait(interval_s)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    stdout, stderr = proc.communicate()
    stop.set()
    thread.join(timeout=5.0)
    elapsed = time.perf_counter() - t0
    swap_after = _read_swap_used_mib()
    swap_delta = swap_after - swap_before
    swap_peak_delta = max(state["swap_peak_delta"], swap_delta)

    wasm_bytes = None
    wasm_sha256 = None
    if proc.returncode == 0 and out_dir.exists():
        found = sorted(out_dir.glob("*.wasm"))
        if found:
            data = found[0].read_bytes()
            wasm_bytes = len(data)
            wasm_sha256 = hashlib.sha256(data).hexdigest()

    aborted_reason = aborted[0] if aborted else None
    if proc.returncode != 0 and aborted_reason is None:
        aborted_reason = f"exit_{proc.returncode}: {(stderr or stdout).strip()[:300]}"

    metrics = RunMetrics(
        repeat=repeat,
        elapsed_s=elapsed,
        returncode=proc.returncode,
        aborted_reason=aborted_reason,
        parent_peak_rss_bytes=state["parent_peak"],
        child_peak_rss_bytes=state["child_peak"],
        concurrent_peak_rss_bytes=state["concurrent_peak"],
        concurrent_peak_parent_rss_bytes=state["concurrent_peak_parent"],
        concurrent_peak_child_rss_bytes=state["concurrent_peak_child"],
        concurrent_peak_time_s=state["concurrent_peak_time"],
        concurrent_peak_procs=state["concurrent_peak_procs"],
        sample_count=state["samples"],
        swap_before_used_mib=swap_before,
        swap_after_used_mib=swap_after,
        swap_delta_mib=swap_delta,
        wasm_bytes=wasm_bytes,
        wasm_sha256=wasm_sha256,
        swap_peak_delta_mib=swap_peak_delta,
    )
    if capture_stdio:
        return metrics, stdout, stderr
    return metrics


def _count_providers_streaming(doc_path: pathlib.Path) -> tuple[int, int, int]:
    """Count (direct, total, failed) embedded providers in an HIR transport doc without building a DOM."""
    size = doc_path.stat().st_size
    if size == 0:
        return 0, 0, 0
    direct = 0
    total = 0
    failed = 0
    token_re = re.compile(rb'["()]')
    marker = b"+++ sexp hir\n"
    with doc_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        idx = mm.find(marker)
        if idx < 0:
            return 0, 0, 0
        pos = idx + len(marker)
        end = len(mm)
        # Track active `providers` block depths so `direct` counts only entries directly
        # inside the top-level unit's `(providers ...)` list.
        depth = 0
        unit_depth_stack: list[int] = []
        providers_depth_stack: list[int] = []
        provider_entry_depth_stack: list[int] = []

        while pos < end:
            m = token_re.search(mm, pos)
            if m is None:
                break
            ch = m.group(0)
            i = m.start()
            if ch == b'"':
                j = i + 1
                while j < end:
                    q = mm.find(b'"', j)
                    if q < 0:
                        j = end
                        break
                    bs = 0
                    k = q - 1
                    while k >= j and mm[k] == 92:  # '\\'
                        bs += 1
                        k -= 1
                    j = q + 1
                    if bs % 2 == 0:
                        break
                pos = j
                continue
            if ch == b"(":
                depth += 1
                j = i + 1
                while j < end and mm[j] in (32, 9, 10, 13):
                    j += 1
                head_slice = mm[j : j + 11]
                if (head_slice.startswith(b"artifact") and (len(head_slice) == 8 or head_slice[8:9] in (b" ", b"\n", b"\r", b"\t", b")"))) or (
                    head_slice.startswith(b"unit") and (len(head_slice) == 4 or head_slice[4:5] in (b" ", b"\n", b"\r", b"\t", b")"))
                ):
                    unit_depth_stack.append(depth)
                elif unit_depth_stack and depth == unit_depth_stack[-1] + 1 and head_slice.startswith(b"providers") and (len(head_slice) == 9 or head_slice[9:10] in (b" ", b"\n", b"\r", b"\t", b")")):
                    providers_depth_stack.append(depth)
                elif providers_depth_stack and depth == providers_depth_stack[-1] + 1:
                    if head_slice.startswith(b"provider") and (len(head_slice) == 8 or head_slice[8:9] in (b" ", b"\n", b"\r", b"\t", b")")):
                        total += 1
                        if len(providers_depth_stack) == 1 and len(unit_depth_stack) == 1:
                            direct += 1
                        provider_entry_depth_stack.append(depth)
                elif provider_entry_depth_stack and depth == provider_entry_depth_stack[-1] + 1:
                    if head_slice.startswith(b"failed") and (len(head_slice) == 6 or head_slice[6:7] in (b" ", b"\n", b"\r", b"\t", b")")):
                        failed += 1
                pos = j
            else:  # b")"
                if provider_entry_depth_stack and depth == provider_entry_depth_stack[-1]:
                    provider_entry_depth_stack.pop()
                if providers_depth_stack and depth == providers_depth_stack[-1]:
                    providers_depth_stack.pop()
                if unit_depth_stack and depth == unit_depth_stack[-1]:
                    unit_depth_stack.pop()
                depth -= 1
                pos = i + 1
                if depth == 0:
                    break
    return direct, total, failed


def _setup_emitter_home(
    home_dir: pathlib.Path,
    plugin_abs: pathlib.Path,
    *,
    mode: str,
) -> dict[str, str]:
    """Install a matched `faber-emit-wasm` binary (or full-carriage wrapper) into `HOME/.faber/emitters`."""
    emit_dir = home_dir / ".faber" / "emitters"
    emit_dir.mkdir(parents=True, exist_ok=True)
    target_bin = emit_dir / "faber-emit-wasm"
    if target_bin.exists() or target_bin.is_symlink():
        target_bin.unlink()

    mode = normalize_mode(mode)
    raw_caps = subprocess.run(
        [str(plugin_abs), "capabilities"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    caps = json.loads(raw_caps)
    if mode == "candidate":
        if caps.get("package_omit_local_providers") is not True:
            raise RuntimeError(f"candidate plugin missing package_omit_local_providers: true: {caps}")
        os.symlink(plugin_abs, target_bin)
    elif mode == "baseline":
        caps.pop("package_omit_local_providers", None)
        caps_path = home_dir / "baseline_caps.json"
        caps_path.write_text(json.dumps(caps, indent=2) + "\n", encoding="utf-8")
        target_bin.write_text(
            f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n  cat "{caps_path}"\nelse\n  exec "{plugin_abs}" "$@"\nfi\n',
            encoding="utf-8",
        )
        target_bin.chmod(target_bin.stat().st_mode | stat.S_IXUSR)
    else:
        raise ValueError(f"unknown mode: {mode}")

    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    return env


def capture_transport_with_metrics(
    faber_bin: str,
    plugin_abs: pathlib.Path,
    vendor_home: pathlib.Path | None,
    consumer_dir: pathlib.Path,
    *,
    mode: str,
    timeout_s: float,
    max_rss_bytes: int,
    sample_ms: int = 15,
    max_swap_delta_mib: float | None = None,
) -> tuple[TransportStats, RunMetrics]:
    mode = normalize_mode(mode)
    with tempfile.TemporaryDirectory(prefix=f"faber-cap-{mode}-") as tmp:
        root = pathlib.Path(tmp)
        capture_dir = root / "capture"
        home_dir = root / "home"
        emit_dir = home_dir / ".faber" / "emitters"
        emit_dir.mkdir(parents=True, exist_ok=True)
        raw_caps = subprocess.run(
            [str(plugin_abs), "capabilities"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        caps = json.loads(raw_caps)
        if mode == "candidate":
            if caps.get("package_omit_local_providers") is not True:
                raise RuntimeError(f"candidate/reduced plugin missing package_omit_local_providers: true: {caps}")
        else:
            caps.pop("package_omit_local_providers", None)
        caps_file = root / "caps.json"
        caps_file.write_text(json.dumps(caps), encoding="utf-8")
        shim = emit_dir / "faber-emit-wasm"
        shim.write_text(
            f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n  cat "{caps_file}"\nelse\n  cp -R "$2" "{capture_dir}"\n  printf "\\0asm\\1\\0\\0\\0"\nfi\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        out_wasm = root / "out.wasm"
        cmd = [faber_bin, "emit", "--target", "wasm"]
        if vendor_home is not None:
            cmd.extend(["--library-home", str(vendor_home)])
        cmd.extend(["-o", str(out_wasm), str(consumer_dir)])
        metrics = _run_with_pgid_sampling(
            cmd,
            env,
            repeat=0,
            sample_ms=sample_ms,
            max_rss_bytes=max_rss_bytes,
            timeout_s=timeout_s,
            out_dir=root,
            max_swap_delta_mib=max_swap_delta_mib,
        )
        if metrics.returncode != 0 or metrics.aborted_reason is not None:
            raise RuntimeError(
                f"transport capture ({mode}) aborted/failed rc={metrics.returncode}: "
                f"{metrics.aborted_reason or 'unknown'}"
            )

        pkg_path = capture_dir / "package.json"
        pkg_bytes = pkg_path.stat().st_size
        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        entry_source = pkg.get("entry")
        doc_count = 0
        total_doc_bytes = 0
        largest_name = ""
        largest_bytes = 0
        entry_name = ""
        entry_bytes = 0
        direct_sum = 0
        total_sum = 0
        failed_sum = 0
        t_scan0 = time.perf_counter()
        for mod in pkg["modules"]:
            doc_rel = mod["document"]
            doc_path = capture_dir / doc_rel
            size = doc_path.stat().st_size
            doc_count += 1
            total_doc_bytes += size
            if size > largest_bytes:
                largest_bytes = size
                largest_name = doc_rel
            if mod.get("source") == entry_source:
                entry_name = doc_rel
                entry_bytes = size
            d, t, f = _count_providers_streaming(doc_path)
            direct_sum += d
            total_sum += t
            failed_sum += f
        scan_s = time.perf_counter() - t_scan0
        tstats = TransportStats(
            package_json_bytes=pkg_bytes,
            document_count=doc_count,
            total_document_bytes=total_doc_bytes,
            entry_document_name=entry_name,
            entry_document_bytes=entry_bytes,
            largest_document_name=largest_name,
            largest_document_bytes=largest_bytes,
            direct_embedded_providers=direct_sum,
            total_embedded_providers=total_sum,
            failed_embedded_providers=failed_sum,
            provider_scan_s=scan_s,
        )
        return tstats, metrics


def capture_transport_stats(
    faber_bin: str,
    plugin_abs: pathlib.Path,
    vendor_home: pathlib.Path,
    consumer_dir: pathlib.Path,
    *,
    mode: str,
    timeout_s: float,
    max_rss_bytes: int,
    sample_ms: int = 15,
    max_swap_delta_mib: float | None = None,
) -> TransportStats:
    tstats, _ = capture_transport_with_metrics(
        faber_bin,
        plugin_abs,
        vendor_home,
        consumer_dir,
        mode=mode,
        timeout_s=timeout_s,
        max_rss_bytes=max_rss_bytes,
        sample_ms=sample_ms,
        max_swap_delta_mib=max_swap_delta_mib,
    )
    return tstats


def verify_wasm_runtime(
    node_bin: str,
    wasm_path: pathlib.Path,
    expected_checksum: int | str,
    expected_answers: dict[str, str],
    *,
    missing_route: str = "dia:nonexistent",
) -> dict[str, dict]:
    """Run compiled `.wasm` under both host.mjs and browser.mjs and verify stdout, `@ answer` routes, and missing route error."""
    routes_js = json.dumps(list(expected_answers.keys()))
    missing_route_js = json.dumps(missing_route)
    expected_stdout = str(expected_checksum).strip()
    out: dict[str, dict] = {}
    for host_name in ("host.mjs", "browser.mjs"):
        host_uri = (RUNTIME_DIR / host_name).as_uri()
        script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_uri)};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const inst = instantiateFaber(bytes, {{ onDiagnostic: (l) => lines.push(l) }});
(inst.exports.incipit ?? inst.exports.main)();
const answers = {{}};
for (const r of {routes_js}) {{
  answers[r] = inst.answer(r, "0");
}}
let missingRouteOutcome = null;
try {{
  const res = inst.answer({missing_route_js}, "0");
  missingRouteOutcome = res === undefined ? "returned:undefined" : `returned:${{JSON.stringify(res)}}`;
}} catch (err) {{
  missingRouteOutcome = `threw:${{String(err?.message ?? err)}}`;
}}
console.log(JSON.stringify({{ lines, answers, missingRouteOutcome }}));
"""
        r = subprocess.run(
            [node_bin, "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if r.returncode != 0:
            raise RuntimeError(f"node verification failed ({host_name}):\n{r.stderr}\n{r.stdout}")
        payload = json.loads(r.stdout)
        got_line = "\n".join(payload["lines"]).strip() if len(payload["lines"]) > 1 else "".join(payload["lines"]).strip()
        if got_line != expected_stdout:
            raise AssertionError(f"{host_name} output mismatch: got {got_line!r}, expected {expected_stdout!r}")
        for route, want in expected_answers.items():
            got = payload["answers"].get(route)
            if got != want:
                raise AssertionError(f"{host_name} route {route} mismatch: got {got!r}, expected {want!r}")
        if payload["missingRouteOutcome"] is None:
            raise AssertionError(f"{host_name} missing route produced no outcome")
        out[host_name] = payload
    return out


def verify_error_cases(
    faber_bin: str,
    plugin_abs: pathlib.Path,
    node_bin: str,
    profile: Profile,
    modes: list[str],
) -> dict[str, dict]:
    """Verify compile error, schema mismatch, and structured refusal behave identically across modes."""
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="faber-err-") as tmp:
        root = pathlib.Path(tmp)
        vendor_home, consumer_dir, _ = build_diamond_fixture(root, profile)
        leaf_path = consumer_dir / "src" / "core" / "leaf.fab"
        orig_leaf = leaf_path.read_text(encoding="utf-8")
        # 1. Local compile diagnostic inside leaf.fab
        leaf_path.write_text(
            orig_leaf.replace("return leaf_work(x) + 11", 'return "not-an-int"').replace(
                "return x + 11", 'return "not-an-int"'
            ),
            encoding="utf-8",
        )
        for mode in modes:
            home_dir = root / f"home-diag-{mode}"
            env = _setup_emitter_home(home_dir, plugin_abs, mode=mode)
            out_dir = root / f"out-diag-{mode}"
            r = subprocess.run(
                [faber_bin, "build", "--target", "wasm", "--library-home", str(vendor_home), "-o", str(out_dir), str(consumer_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
            )
            codes = sorted(set(re.findall(r"error\[[EW]\d+\]", r.stderr)))
            results.setdefault("compile_diagnostic", {})[mode] = {
                "returncode": r.returncode,
                "codes": codes,
                "output_exists": out_dir.exists() and any(out_dir.glob("*.wasm")),
            }
        leaf_path.write_text(orig_leaf, encoding="utf-8")

        # 2. Schema mismatch fails closed without invoking emit
        raw_caps = json.loads(subprocess.run([str(plugin_abs), "capabilities"], capture_output=True, text=True, check=True).stdout)
        for mode in modes:
            home_dir = root / f"home-schema-{mode}"
            emit_dir = home_dir / ".faber" / "emitters"
            emit_dir.mkdir(parents=True, exist_ok=True)
            caps = dict(raw_caps)
            caps["schema_versions"] = {"hir": 999}
            if mode == "baseline":
                caps.pop("package_omit_local_providers", None)
            caps_file = home_dir / "caps.json"
            caps_file.write_text(json.dumps(caps), encoding="utf-8")
            flag = home_dir / "invoked"
            shim = emit_dir / "faber-emit-wasm"
            shim.write_text(
                f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then cat "{caps_file}"; else touch "{flag}"; fi\n',
                encoding="utf-8",
            )
            shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
            env = os.environ.copy()
            env["HOME"] = str(home_dir)
            out_dir = root / f"out-schema-{mode}"
            r = subprocess.run(
                [faber_bin, "build", "--target", "wasm", "--library-home", str(vendor_home), "-o", str(out_dir), str(consumer_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
            )
            results.setdefault("schema_mismatch", {})[mode] = {
                "returncode": r.returncode,
                "plugin_invoked": flag.exists(),
                "mentions_schema_version": "schema version" in r.stderr,
            }

        # 3. Structured emitter refusal fails closed with no .wasm output
        for mode in modes:
            home_dir = root / f"home-refusal-{mode}"
            emit_dir = home_dir / ".faber" / "emitters"
            emit_dir.mkdir(parents=True, exist_ok=True)
            caps = dict(raw_caps)
            if mode == "baseline":
                caps.pop("package_omit_local_providers", None)
            caps_file = home_dir / "caps.json"
            caps_file.write_text(json.dumps(caps), encoding="utf-8")
            shim = emit_dir / "faber-emit-wasm"
            shim.write_text(
                f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then cat "{caps_file}"; '
                'else printf \'%s\\n\' \'{"kind":"refusal","category":"unsupported","issue":"wasm_scale_refusal","target":"wasm","shape":"scale","message":"scale refusal check"}\' >&2; exit 2; fi\n',
                encoding="utf-8",
            )
            shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
            env = os.environ.copy()
            env["HOME"] = str(home_dir)
            out_dir = root / f"out-refusal-{mode}"
            r = subprocess.run(
                [faber_bin, "build", "--target", "wasm", "--library-home", str(vendor_home), "-o", str(out_dir), str(consumer_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
            )
            results.setdefault("structured_refusal", {})[mode] = {
                "returncode": r.returncode,
                "mentions_message": "scale refusal check" in r.stderr,
                "output_exists": out_dir.exists() and any(out_dir.glob("*.wasm")),
            }
    return results


def _parse_profiles(spec: str) -> list[Profile]:
    profiles: list[Profile] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        named = NAMED_PROFILES.get(item.lower())
        if named is not None:
            profiles.append(named)
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"invalid profile {item!r}; expected named profile ({', '.join(NAMED_PROFILES)}) "
                "or fan_out:cross_links:body_lines"
            )
        profiles.append(Profile(fan_out=int(parts[0]), cross_links=int(parts[1]), body_lines=int(parts[2])))
    return profiles


def _fmt_gib(b: int) -> str:
    return f"{b / GIB:.2f} GiB"


def _fmt_mib(b: int) -> str:
    return f"{b / MIB:.1f} MiB"


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0


def render_markdown(report: dict) -> str:
    lines = [
        "| Profile | Mods | Edges (distinct/stmt) | Source lines | Mode | HIR docs | Total HIR bytes | Largest doc | Direct / Total prov | Parent peak | Child peak | Concurrent PGID peak | Swap Δ (MiB) | Elapsed (s) | Status |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for entry in report["profiles"]:
        p = entry["profile"]
        fs = entry["fixture"]
        for mode, mdata in entry["modes"].items():
            tr = mdata.get("transport")
            runs = mdata.get("runs", [])
            ok_runs = [r for r in runs if r["returncode"] == 0 and r["aborted_reason"] is None]
            use_runs = ok_runs if ok_runs else runs
            if tr:
                hir_docs = str(tr["document_count"])
                total_hir = f"{tr['total_document_bytes']:,}"
                largest = f"`{tr['largest_document_name']}` ({tr['largest_document_bytes']:,} B)"
                provs = f"{tr['direct_embedded_providers']} / {tr['total_embedded_providers']}"
            else:
                hir_docs = total_hir = largest = provs = "—"
            if use_runs:
                p_peak = _fmt_gib(max(r["parent_peak_rss_bytes"] for r in use_runs))
                c_peak = _fmt_gib(max(r["child_peak_rss_bytes"] for r in use_runs))
                conc_peak = _fmt_gib(max(r["concurrent_peak_rss_bytes"] for r in use_runs))
                swap_d = f"{max(r['swap_delta_mib'] for r in use_runs):+.1f}"
                elapsed = f"{_median([r['elapsed_s'] for r in use_runs]):.2f} (n={len(use_runs)})"
                status = "ok" if ok_runs and len(ok_runs) == len(runs) else (use_runs[0]["aborted_reason"] or "fail")
            else:
                p_peak = c_peak = conc_peak = swap_d = elapsed = "—"
                status = "skipped"
            lines.append(
                f"| `{p['label']}` | {fs['local_modules']} | {fs['distinct_local_edges']}/{fs['local_import_stmts']} | "
                f"{fs['source_lines']:,} | {mode} | {hir_docs} | {total_hir} | {largest} | {provs} | "
                f"{p_peak} | {c_peak} | {conc_peak} | {swap_d} | {elapsed} | {status} |"
            )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faber", default=os.environ.get("FABER", "faber"))
    ap.add_argument("--plugin", default=os.environ.get("FABER_EMIT_WASM_BIN", os.environ.get("WASM_PLUGIN", "faber-emit-wasm")))
    ap.add_argument("--node", default=os.environ.get("NODE", "node"))
    ap.add_argument("--profiles", default="4:4:535,16:4:535,38:5:535")
    ap.add_argument("--modes", default="baseline,candidate")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--baseline-repeats", type=int, default=2)
    ap.add_argument("--sample-ms", type=int, default=15)
    ap.add_argument("--max-rss-gib", type=float, default=16.0)
    ap.add_argument("--max-swap-delta-mib", type=float, default=None)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--skip-capture", action="store_true")
    ap.add_argument("--skip-errors", action="store_true")
    ap.add_argument("--json-out", type=pathlib.Path)
    ap.add_argument("--markdown-out", type=pathlib.Path)
    args = ap.parse_args()

    faber_path = shutil.which(args.faber) or args.faber
    plugin_path = pathlib.Path(shutil.which(args.plugin) or args.plugin).resolve()
    node_path = shutil.which(args.node) or args.node
    profiles = _parse_profiles(args.profiles)
    modes = validate_profile_modes(profiles, [m.strip() for m in args.modes.split(",") if m.strip()])
    max_rss_bytes = int(args.max_rss_gib * GIB)

    caps = json.loads(subprocess.run([str(plugin_path), "capabilities"], capture_output=True, text=True, check=True).stdout)
    faber_ver = subprocess.run([faber_path, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    report: dict = {
        "faber_version": faber_ver,
        "plugin_capabilities": caps,
        "profiles": [],
        "errors": None,
    }

    print(f"[INFO] faber={faber_ver} hir_schema={caps.get('schema_versions', {}).get('hir')} node={node_path}", flush=True)
    print(f"[INFO] profiles={[p.label for p in profiles]} modes={modes} sample_ms={args.sample_ms}", flush=True)

    for profile in profiles:
        print(f"\n[PROFILE] {profile.label} (fan_out={profile.fan_out}, cross_links={profile.cross_links}, body_lines={profile.body_lines})", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"faber-scale-{profile.label}-") as tmp:
            root = pathlib.Path(tmp)
            vendor_home, consumer_dir, fstats = build_diamond_fixture(root, profile)
            print(
                f"  fixture: modules={fstats.local_modules} distinct_edges={fstats.distinct_local_edges} "
                f"import_stmts={fstats.local_import_stmts} extlib_stmts={fstats.extlib_import_stmts} "
                f"source_lines={fstats.source_lines} checksum={fstats.expected_checksum}",
                flush=True,
            )
            profile_entry: dict = {
                "profile": {"label": profile.label, **asdict(profile)},
                "fixture": asdict(fstats),
                "modes": {},
                "parity": {},
            }
            mode_wasms: dict[str, bytes] = {}
            mode_runtime: dict[str, dict] = {}

            for mode in modes:
                m_entry: dict = {"transport": None, "runs": []}
                if not args.skip_capture:
                    try:
                        tstats, cap_metrics = capture_transport_with_metrics(
                            faber_path,
                            plugin_path,
                            vendor_home,
                            consumer_dir,
                            mode=mode,
                            timeout_s=args.timeout_s,
                            max_rss_bytes=max_rss_bytes,
                            sample_ms=args.sample_ms,
                            max_swap_delta_mib=args.max_swap_delta_mib,
                        )
                        m_entry["transport"] = asdict(tstats)
                        m_entry["capture_metrics"] = asdict(cap_metrics)
                        print(
                            f"  [{mode}] transport: docs={tstats.document_count} total={tstats.total_document_bytes:,}B "
                            f"pkg_json={tstats.package_json_bytes:,}B largest={tstats.largest_document_name}({tstats.largest_document_bytes:,}B) "
                            f"providers={tstats.direct_embedded_providers}/{tstats.total_embedded_providers}(failed={tstats.failed_embedded_providers}) "
                            f"scan={tstats.provider_scan_s:.2f}s peak={_fmt_gib(cap_metrics.concurrent_peak_rss_bytes)} "
                            f"swap={cap_metrics.swap_delta_mib:+.1f}M",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"  [{mode}] transport capture failed: {exc}", flush=True)
                        m_entry["transport_error"] = str(exc)
                        if any(k in str(exc) for k in ("concurrent_rss_cap_exceeded", "swap_delta_cap_exceeded", "timeout_exceeded")):
                            print(f"  [{mode}] skipping build repeats after guarded transport abort", flush=True)
                            profile_entry["modes"][mode] = m_entry
                            continue

                repeats = args.repeats if mode == "candidate" else args.baseline_repeats
                home_dir = root / f"home-{mode}"
                env = _setup_emitter_home(home_dir, plugin_path, mode=mode)
                last_wasm_path: pathlib.Path | None = None

                for rep in range(1, repeats + 1):
                    out_dir = root / f"out-{mode}-r{rep}"
                    cmd = [
                        faber_path,
                        "build",
                        "--target",
                        "wasm",
                        "--library-home",
                        str(vendor_home),
                        "-o",
                        str(out_dir),
                        str(consumer_dir),
                    ]
                    metrics = _run_with_pgid_sampling(
                        cmd,
                        env,
                        repeat=rep,
                        sample_ms=args.sample_ms,
                        max_rss_bytes=max_rss_bytes,
                        timeout_s=args.timeout_s,
                        out_dir=out_dir,
                        max_swap_delta_mib=args.max_swap_delta_mib,
                    )
                    m_entry["runs"].append(asdict(metrics))
                    print(
                        f"  [{mode}] r{rep}: rc={metrics.returncode} elapsed={metrics.elapsed_s:.2f}s "
                        f"parent_peak={_fmt_gib(metrics.parent_peak_rss_bytes)} "
                        f"child_peak={_fmt_gib(metrics.child_peak_rss_bytes)} "
                        f"concurrent_peak={_fmt_gib(metrics.concurrent_peak_rss_bytes)} "
                        f"(p={_fmt_gib(metrics.concurrent_peak_parent_rss_bytes)}+c={_fmt_gib(metrics.concurrent_peak_child_rss_bytes)} "
                        f"@ {metrics.concurrent_peak_time_s:.2f}s) "
                        f"swap={metrics.swap_before_used_mib:.1f}->{metrics.swap_after_used_mib:.1f}M ({metrics.swap_delta_mib:+.1f}M) "
                        f"samples={metrics.sample_count} wasm={metrics.wasm_bytes}",
                        flush=True,
                    )
                    if metrics.aborted_reason:
                        print(f"  [{mode}] r{rep} aborted: {metrics.aborted_reason}", flush=True)
                        break
                    if metrics.returncode == 0 and out_dir.exists():
                        found = sorted(out_dir.glob("*.wasm"))
                        if found:
                            last_wasm_path = found[0]

                if last_wasm_path is not None:
                    mode_wasms[mode] = last_wasm_path.read_bytes()
                    rt = verify_wasm_runtime(
                        node_path,
                        last_wasm_path,
                        fstats.expected_checksum,
                        fstats.expected_answers,
                    )
                    mode_runtime[mode] = rt
                    m_entry["runtime_verified"] = True
                    print(f"  [{mode}] runtime parity verified (host.mjs + browser.mjs, {len(fstats.expected_answers)} routes + missing route error)", flush=True)

                profile_entry["modes"][mode] = m_entry

            if "baseline" in mode_wasms and "candidate" in mode_wasms:
                b = mode_wasms["baseline"]
                c = mode_wasms["candidate"]
                b_sha = hashlib.sha256(b).hexdigest()
                c_sha = hashlib.sha256(c).hexdigest()
                exact = b == c
                profile_entry["parity"] = {
                    "wasm_byte_equal": exact,
                    "baseline_bytes": len(b),
                    "candidate_bytes": len(c),
                    "baseline_sha256": b_sha,
                    "candidate_sha256": c_sha,
                    "missing_route_outcome_equal": (
                        mode_runtime["baseline"]["host.mjs"]["missingRouteOutcome"]
                        == mode_runtime["candidate"]["host.mjs"]["missingRouteOutcome"]
                    ),
                    "missing_route_outcome": mode_runtime["candidate"]["host.mjs"]["missingRouteOutcome"],
                }
                print(
                    f"  [PARITY] wasm_byte_equal={exact} baseline={len(b)}B ({b_sha[:12]}) "
                    f"candidate={len(c)}B ({c_sha[:12]})",
                    flush=True,
                )
                if not exact:
                    raise AssertionError(f"baseline vs candidate wasm diverged for {profile.label}")

            report["profiles"].append(profile_entry)

    if not args.skip_errors:
        largest = profiles[-1]
        print(f"\n[ERRORS] checking error-case parity on {largest.label}", flush=True)
        errs = verify_error_cases(faber_path, plugin_path, node_path, largest, modes)
        report["errors"] = errs
        for name, by_mode in errs.items():
            print(f"  [{name}] {by_mode}", flush=True)
            if "baseline" in by_mode and "candidate" in by_mode:
                if by_mode["baseline"] != by_mode["candidate"]:
                    raise AssertionError(f"error parity mismatch for {name}: {by_mode}")

    md = render_markdown(report)
    print("\n" + md + "\n", flush=True)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
