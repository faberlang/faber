"""Producer for the compat columns whose backends only the private repository builds (not exported).

The public repository measures the columns whose backends it ships
(`compat_measure.PUBLIC_TARGETS`). This module adds the rest: it runs the
in-process exempla harness (`emit_hir_target_matrix`, `emit_mir_target_matrix`
in `crates/corpus-matrix`), which classifies every exemplum against the requested
lanes' backends, and parses its output into the same verdict map the public tool
produces. A HIR-only request never runs the MIR harness, and vice versa.

`scripta/emit-compat-json.py` loads `scripta/compat_extra.py` when it exists. With it the
emit script measures every column, takes the harness as the authority for
the private ones, and requires the harness and the public tool to agree on the
public ones, so the two implementations of one loop cannot drift apart.

Env:
  EBNF_MATRIX_HIR_LOG     captured emit_hir_target_matrix output (skip cargo)
  EBNF_MATRIX_MIR_LOG     captured emit_mir_target_matrix output (skip cargo)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import compat_measure as cm

ROOT = cm.ROOT

# Every column the harness measures.
TARGETS = cm.ALL_TARGETS

sys.path.insert(0, str(ROOT / "scripta" / "export-public"))
import export_rules  # noqa: E402

CARGO_HIR = [
    "cargo", "test", "-p", "corpus-matrix", "--lib", "emit_hir_target_matrix",
    "--", "--ignored", "--nocapture",
]
# The MIR emitters live behind the exempla `mir-core` lane feature
# (crates/corpus-matrix/src/exempla_e2e/mod.rs); without it the tests compile to
# nothing and the measurement would silently be empty. `mir-clif` adds the
# Cranelift JIT the package analysis uses to fold deferred `praefixum`
# initializers.
CARGO_MIR = [
    "cargo", "test", "-p", "corpus-matrix", "--lib", "emit_mir_target_matrix",
    "--features", "mir-core,mir-clif",
    "--", "--ignored", "--nocapture",
]


def corpus_excluded(rel: str) -> bool:
    """True for exempla the public export does not ship (export policy, paths.txt).

    The matrices describe the corpus every checkout has, so the join leaves
    these out even though this checkout can measure them.
    """
    return not export_rules.KEPT("corpus/reference/" + rel)


def run_or_read(log_env: str, cargo_cmd: list[str]) -> str:
    cached = os.environ.get(log_env)
    if cached:
        return Path(cached).read_text(encoding="utf-8")
    print(f"running: {' '.join(cargo_cmd)}", file=sys.stderr)
    try:
        return subprocess.check_output(
            cargo_cmd, cwd=ROOT, text=True, stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as error:
        # Surface the harness stderr so a failing measurement is visible, not
        # silent (the freshness gate prints the emit script's stderr on failure).
        stderr = (error.stderr or "").strip()
        if stderr:
            print(stderr, file=sys.stderr)
        raise


# --- HIR/MIR matrix measurement parsing (same contract as the retired
# --- generate-ebnf-matrix.py; measurement only) -----------------------------

CORPUS_ROOT = cm.CORPUS.as_posix()


def normalize_corpus_path(raw: str) -> str | None:
    """Reduce any exemplum path to a stable `corpus/<rel>` form or return None.

    Absolute paths are made relative to this script's own repository root, so
    the result does not depend on what the checkout directory is called.
    """
    raw = raw.replace("\\", "/").strip()
    if raw.startswith(CORPUS_ROOT + "/"):
        return "corpus/" + raw[len(CORPUS_ROOT) + 1:]
    # A harness row already relative to the language root (corpus/reference).
    if raw.startswith("reference/"):
        return "corpus/" + raw[len("reference/"):]
    if raw.endswith(".fab") and "/" in raw and not raw.startswith(("/", ".")):
        return f"corpus/{raw}"
    return None


def corpus_rel(path: str) -> str | None:
    norm = normalize_corpus_path(path)
    if not norm:
        return None
    if norm.startswith("corpus/"):
        return norm[len("corpus/"):]
    return norm


def parse_hir(text: str) -> dict[str, dict[str, str]]:
    """path -> {target: 'capable' | 'gap' | 'no-hir'}."""
    verdicts: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        raw_path, target, verdict = parts[0], parts[1], parts[2]
        if target not in cm.HIR_TARGETS:
            continue
        rel = corpus_rel(raw_path)
        if not rel:
            continue
        slot = verdicts.setdefault(rel, {})
        if verdict == "no-hir":
            slot[target] = "no-hir"
        elif verdict == "capable":
            slot[target] = "capable"
        elif verdict.startswith("gaps:"):
            slot[target] = "gap"
    return verdicts


def split_mir_fields(line: str) -> list[str]:
    """Split a MIR row, decoding escaped backslashes and pipes in cell text.

    The Rust row emitter escapes ``\\`` and ``|`` inside a cell before joining
    fields with ``|``. Plain ``str.split`` would mistake an escaped pipe in a
    gap description for a target-column boundary and shift later verdicts.
    """
    fields: list[str] = []
    field: list[str] = []
    index = 0
    while index < len(line):
        char = line[index]
        if char == "\\" and index + 1 < len(line) and line[index + 1] in ("\\", "|"):
            field.append(line[index + 1])
            index += 2
        elif char == "|":
            fields.append("".join(field))
            field.clear()
            index += 1
        else:
            field.append(char)
            index += 1
    fields.append("".join(field))
    return fields


def parse_mir(text: str) -> dict[str, dict[str, str]]:
    """path -> {target: 'capable' | 'gap' | 'n/a'}."""
    verdicts: dict[str, dict[str, str]] = {}
    in_rows = False
    for line in text.splitlines():
        if line.strip() == "ROWS":
            in_rows = True
            continue
        if not in_rows:
            continue
        parts = split_mir_fields(line)
        if len(parts) < 3:
            continue
        rel = corpus_rel(parts[0])
        if not rel:
            continue
        cells = parts[2:]
        slot = verdicts.setdefault(rel, {})
        for target, cell in zip(cm.MIR_TARGETS, cells):
            cell = cell.strip()
            if cell.startswith("runner panic:"):
                raise ValueError(
                    f"MIR target matrix contains a runner panic for {rel} [{target}]: {cell}"
                )
            if cell == "ok":
                slot[target] = "capable"
            elif cell == "n/a" or cell == "missing":
                slot[target] = "n/a"
            else:
                slot[target] = "gap"
    return verdicts


def measure(targets: list[str]) -> dict[str, dict[str, str]]:
    """Verdicts from the exempla harness, measuring only the requested lanes."""
    hir = (
        parse_hir(run_or_read("EBNF_MATRIX_HIR_LOG", CARGO_HIR))
        if any(t in cm.HIR_TARGETS for t in targets) else {}
    )
    mir = (
        parse_mir(run_or_read("EBNF_MATRIX_MIR_LOG", CARGO_MIR))
        if any(t in cm.MIR_TARGETS for t in targets) else {}
    )
    return cm.merged(hir, mir)
