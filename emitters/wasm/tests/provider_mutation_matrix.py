#!/usr/bin/env python3
"""Provider mutation matrix harness for Faber package HIR transport (#315 / #302 / #297).

Establishes the expected reuse boundary for local versus embedded external
providers using fresh, isolated clean-build package HIR captures. Compares
documents exclusively by resolved package-relative source identity from
`package.json` (never by `module-{index}.fab` transport index and never by
basename).

Covers BOTH carriage modes (`reduced` and `full`) on the `2:2:16` m8 diamond
fixture (`bench_package_hir_scale.py`) plus a dedicated `equal_basenames`
fixture:
  - `noop`                (unchanged repeat control; expect 0/8 changed)
  - `leaf_edit`           (`leaf_sel`: `13` -> `14`)
  - `external_badge_edit` (`extlib:badge::tag`: `7001` -> `7002`)
  - `declaration_reorder` (swap `leaf_base` and `leaf_sel` in `src/core/leaf.fab`)
  - `aliases`             (rename import alias `core_leaf` -> `renamed_leaf` in `src/core/util.fab`)
  - `equal_basenames`     (distinct `src/alpha/helper.fab` and `src/beta/helper.fab`
                           both imported as `"./helper"`; proves no basename collapse)

Hard safety guard:
  Refuses `full` carriage on large profiles (e.g., m36/m80; default limit: 16 local modules).

Integration with `oracle_clean_vs_reuse.py`:
  All scenario mutations use `oracle_clean_vs_reuse.Mutation` / `StepSpec` and
  can be replayed directly through `oracle_clean_vs_reuse.run_oracle(...)` via
  `diamond_scenario_steps()`, `equal_basenames_scenario_steps()`,
  `run_oracle_replay()`, or `--run-oracle`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as bench  # noqa: E402
import oracle_clean_vs_reuse as oracle  # noqa: E402

MATRIX_VERSION = 1
DEFAULT_PROFILE_SPEC = "2:2:16"
VALID_MODES = ("reduced", "full")
MAX_FULL_CARRIAGE_MODULES = 16

# Technical review baseline counts observed on the 2:2:16 m8 diamond fixture.
# Other scenarios are recorded empirically without inventing baseline expectations.
REVIEW_BASELINE_COUNTS: dict[str, dict[str, int]] = {
    "noop": {"reduced": 0, "full": 0},
    "leaf_edit": {"reduced": 1, "full": 8},
    "external_badge_edit": {"reduced": 4, "full": 4},
}


class FullCarriageRefusedError(ValueError):
    """Raised when `full` local provider carriage is requested on a large profile."""


class ReducedCarriageUnavailableError(RuntimeError):
    """Raised when `reduced` carriage fails to omit proved local providers."""


@dataclasses.dataclass(frozen=True)
class DocumentSnapshot:
    """Captured package HIR document keyed by resolved source identity."""

    source: str
    document: str  # Transport filename (`module-{i}.fab`); informational only, never a key.
    size: int
    raw_sha256: str
    sha256: str  # SHA-256 after normalizing only known temporary root prefixes.
    contains_temp_root: bool
    direct_providers: int
    total_providers: int
    failed_providers: int
    imports: tuple[dict[str, str], ...]
    providers: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "document": self.document,
            "size": self.size,
            "raw_sha256": self.raw_sha256,
            "sha256": self.sha256,
            "contains_temp_root": self.contains_temp_root,
            "direct_providers": self.direct_providers,
            "total_providers": self.total_providers,
            "failed_providers": self.failed_providers,
            "imports": list(self.imports),
            "providers": list(self.providers),
        }


@dataclasses.dataclass(frozen=True)
class PackageCapture:
    """Snapshot of one clean `faber emit` package transport directory."""

    mode: str  # "reduced" | "full"
    entry: str | None
    package_json_bytes: int
    manifest_text: str | None
    documents: dict[str, DocumentSnapshot]  # Keyed strictly by resolved `source`.
    total_document_bytes: int
    direct_embedded_providers: int
    total_embedded_providers: int
    failed_embedded_providers: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "entry": self.entry,
            "package_json_bytes": self.package_json_bytes,
            "document_count": len(self.documents),
            "total_document_bytes": self.total_document_bytes,
            "direct_embedded_providers": self.direct_embedded_providers,
            "total_embedded_providers": self.total_embedded_providers,
            "failed_embedded_providers": self.failed_embedded_providers,
            "sources_with_temp_root": sorted(
                src for src, doc in self.documents.items() if doc.contains_temp_root
            ),
        }


@dataclasses.dataclass(frozen=True)
class DocumentDiff:
    """Diff metadata for one changed resolved source identity."""

    source: str
    baseline_document: str
    mutated_document: str
    baseline_size: int
    mutated_size: int
    baseline_sha256: str
    mutated_sha256: str
    baseline_direct_providers: int
    mutated_direct_providers: int
    baseline_total_providers: int
    mutated_total_providers: int
    baseline_temp_root_leak: bool
    mutated_temp_root_leak: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CaptureDiff:
    """Comparison between two `PackageCapture` snapshots keyed by resolved source."""

    total_documents: int
    changed_sources: tuple[str, ...]
    unchanged_sources: tuple[str, ...]
    added_sources: tuple[str, ...]
    removed_sources: tuple[str, ...]
    document_diffs: tuple[DocumentDiff, ...]

    @property
    def changed_count(self) -> int:
        return len(self.changed_sources)

    @property
    def unchanged_count(self) -> int:
        return len(self.unchanged_sources)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_documents": self.total_documents,
            "changed_count": self.changed_count,
            "unchanged_count": self.unchanged_count,
            "changed_sources": list(self.changed_sources),
            "unchanged_sources": list(self.unchanged_sources),
            "added_sources": list(self.added_sources),
            "removed_sources": list(self.removed_sources),
            "document_diffs": [d.to_dict() for d in self.document_diffs],
        }


@dataclasses.dataclass(frozen=True)
class MatrixScenario:
    """One mutation scenario evaluated against a clean baseline capture."""

    name: str
    fixture: str  # "diamond" | "equal_basenames"
    description: str
    mutations: tuple[oracle.Mutation, ...]
    review_baseline: dict[str, int] | None = None


@dataclasses.dataclass(frozen=True)
class ScenarioResult:
    """Recorded result for one (scenario, mode) evaluation."""

    name: str
    fixture: str
    description: str
    mode: str
    diff: CaptureDiff
    baseline_summary: dict[str, Any]
    mutated_summary: dict[str, Any]
    review_comparison: dict[str, Any] | None
    assertions: dict[str, bool]
    passed: bool
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "fixture": self.fixture,
            "description": self.description,
            "mode": self.mode,
            **self.diff.to_dict(),
            "baseline_transport": self.baseline_summary,
            "mutated_transport": self.mutated_summary,
            "review_comparison": self.review_comparison,
            "assertions": dict(self.assertions),
            "passed": self.passed,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Safety guards & parsing helpers
# ---------------------------------------------------------------------------


def parse_profile(spec: str) -> bench.Profile:
    """Parse a single `fan_out:cross_links:body_lines` profile specification."""
    profiles = bench._parse_profiles(spec)
    if len(profiles) != 1:
        raise ValueError(f"expected exactly one profile spec, got {spec!r}")
    return profiles[0]


def parse_modes(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Validate and normalize carriage modes (`reduced`, `full`)."""
    raw = spec.split(",") if isinstance(spec, str) else list(spec)
    modes: list[str] = []
    for item in raw:
        mode = item.strip().lower()
        if not mode:
            continue
        if mode not in VALID_MODES:
            raise ValueError(f"unknown carriage mode {mode!r}; expected one of {VALID_MODES}")
        if mode not in modes:
            modes.append(mode)
    if not modes:
        raise ValueError("at least one carriage mode must be specified")
    return tuple(modes)


def enforce_full_carriage_guard(
    profile: bench.Profile,
    modes: Sequence[str],
    *,
    max_full_modules: int = MAX_FULL_CARRIAGE_MODULES,
) -> None:
    """Refuse `full` local provider carriage on large profiles (e.g., m36, m80)."""
    if "full" in modes and profile.local_modules > max_full_modules:
        raise FullCarriageRefusedError(
            f"Refusing full local provider carriage on profile {profile.label} "
            f"({profile.local_modules} local modules > limit {max_full_modules}). "
            f"Full carriage on large profiles (such as m36/m80) explodes package HIR size "
            f"and memory; re-run with `--modes reduced`."
        )


def _git_revision_info(repo_dir: pathlib.Path) -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout.strip()
        dirty_out = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        return {"commit": sha, "dirty": bool(dirty_out.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def _default_faber_bin() -> str:
    env = os.environ.get("FABER")
    if env:
        return env
    installed = pathlib.Path.home() / ".faber" / "bin" / "faber"
    if installed.exists():
        return str(installed)
    return "faber"


def _default_plugin_bin() -> str | None:
    env = os.environ.get("FABER_EMIT_WASM_BIN") or os.environ.get("WASM_PLUGIN")
    if env:
        return env
    installed = pathlib.Path.home() / ".faber" / "emitters" / "faber-emit-wasm"
    if installed.exists():
        return str(installed)
    return None


def _probe_versions(
    faber_bin: str,
    plugin_bin: str | None,
) -> tuple[str, str, str | None, dict[str, Any] | None]:
    faber_path = shutil.which(faber_bin) or faber_bin
    faber_version = subprocess.run(
        [faber_path, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    plugin_resolved, plugin_caps = oracle._probe_plugin_info("wasm", plugin_bin)
    return faber_path, faber_version, plugin_resolved, plugin_caps


def _detect_host_hir_schema(faber_path: str, plugin_caps: dict[str, Any] | None) -> int | None:
    """Query the exact HIR schema accepted by `faber_path` via a mismatch probe."""
    with tempfile.TemporaryDirectory(prefix="faber-schema-probe-") as tmp:
        root = pathlib.Path(tmp)
        (root / "src").mkdir()
        (root / "faber.toml").write_text(
            '[package]\nname = "probe"\nversion = "0.1.0"\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n',
            encoding="utf-8",
        )
        (root / "src" / "main.fab").write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n}\n',
            encoding="utf-8",
        )
        home = root / "home"
        emit_dir = home / ".faber" / "emitters"
        emit_dir.mkdir(parents=True, exist_ok=True)
        caps = dict(plugin_caps) if plugin_caps else {
            "protocol_version": 1,
            "target": "wasm",
            "description": "schema probe",
            "output_extension": "wasm",
            "supports_package": True,
            "supports_build": True,
            "supports_run": False,
            "input_tiers": ["hir"],
        }
        caps["schema_versions"] = {"hir": 99999}
        caps_file = root / "caps.json"
        caps_file.write_text(json.dumps(caps), encoding="utf-8")
        shim = emit_dir / "faber-emit-wasm"
        shim.write_text(
            f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then cat "{caps_file}"; fi\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        env = os.environ.copy()
        env["HOME"] = str(home)
        env["XDG_CACHE_HOME"] = str(root / "cache")
        proc = subprocess.run(
            [faber_path, "emit", "--target", "wasm", "-o", str(root / "out.wasm"), str(root)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        for token in proc.stderr.split():
            if token.startswith("host_schema="):
                try:
                    return int(token.split("=", 1)[1].rstrip(":,"))
                except ValueError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Fixtures & scenario definitions
# ---------------------------------------------------------------------------


def build_equal_basenames_fixture(root: pathlib.Path) -> tuple[pathlib.Path | None, pathlib.Path, oracle.RuntimeProbe]:
    """Create a 5-module package where distinct importers both import `"./helper"`.

    Layout:
      - `src/alpha/helper.fab` (returns `101`)
      - `src/alpha/caller.fab` (`import from "./helper" let h`)
      - `src/beta/helper.fab`  (returns `202`)
      - `src/beta/caller.fab`  (`import from "./helper" let h`)
      - `src/main.fab`         (imports `./alpha/caller` and `./beta/caller`)
    """
    consumer_dir = root / "equal_basenames"
    (consumer_dir / "src" / "alpha").mkdir(parents=True, exist_ok=True)
    (consumer_dir / "src" / "beta").mkdir(parents=True, exist_ok=True)

    (consumer_dir / "faber.toml").write_text(
        '[package]\nname = "equal-basenames"\nversion = "0.1.0"\nedition = "balbus"\n\n'
        '[routes]\neq = "@demo/eq"\n\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
        '[locale]\nlocale = "en"\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "alpha" / "helper.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule helper\n\n'
        '@ public\nfn val() → int {\n    return 101\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "alpha" / "caller.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule caller\n\n'
        'import from "./helper" let h\n\n'
        '@ public\nfn compute() → int {\n    return h.val() + 10\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "beta" / "helper.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule helper\n\n'
        '@ public\nfn val() → int {\n    return 202\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "beta" / "caller.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule caller\n\n'
        'import from "./helper" let h\n\n'
        '@ public\nfn compute() → int {\n    return h.val() + 20\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "main.fab").write_text(
        '+++ toml\nlocale = "en"\n\n[routes]\neq = "@demo/eq"\n\n+++ faber\n'
        'import from "norma:console"\n'
        'import from "./alpha/caller" let alpha\n'
        'import from "./beta/caller" let beta\n\n'
        'main {\n'
        '    let int total ← alpha.compute() + beta.compute()\n'
        '    console.out ⇇ "§\\n"(total)\n'
        '}\n\n'
        "@ answer 'eq:alpha'\n"
        'fn ans_alpha(int x) → int {\n    return alpha.compute() + x\n}\n\n'
        "@ answer 'eq:beta'\n"
        'fn ans_beta(int x) → int {\n    return beta.compute() + x\n}\n',
        encoding="utf-8",
    )

    probe = oracle.RuntimeProbe(
        hosts=("host.mjs",),
        routes=("eq:alpha", "eq:beta"),
        missing_route="eq:nonexistent",
    )
    return None, consumer_dir, probe


def _declaration_reorder_mutation(body_lines: int, *, sel_value: int = 13) -> oracle.Mutation:
    leaf_call = "leaf_work(x)" if body_lines > 0 else "x"
    old_block = (
        f"@ public\nfn leaf_base(int x) → int {{\n    return {leaf_call} + 11\n}}\n\n"
        f"@ public\nfn leaf_sel() → int {{\n    return {sel_value}\n}}"
    )
    new_block = (
        f"@ public\nfn leaf_sel() → int {{\n    return {sel_value}\n}}\n\n"
        f"@ public\nfn leaf_base(int x) → int {{\n    return {leaf_call} + 11\n}}"
    )
    return oracle.Mutation(
        op="replace",
        root="package",
        path="src/core/leaf.fab",
        old=old_block,
        new=new_block,
    )


def _aliases_mutations() -> tuple[oracle.Mutation, ...]:
    return (
        oracle.Mutation(
            op="replace",
            root="package",
            path="src/core/util.fab",
            old='import from "./leaf" let core_leaf',
            new='import from "./leaf" let renamed_leaf',
        ),
        oracle.Mutation(
            op="replace",
            root="package",
            path="src/core/util.fab",
            old="core_leaf.leaf_base(0)",
            new="renamed_leaf.leaf_base(0)",
        ),
    )


def diamond_scenarios(profile: bench.Profile) -> list[MatrixScenario]:
    """Return all standalone mutation scenarios on the diamond fixture."""
    return [
        MatrixScenario(
            name="noop",
            fixture="diamond",
            description="Unchanged clean repeat control (expect 0 changed documents)",
            mutations=(oracle.Mutation(op="noop"),),
            review_baseline=REVIEW_BASELINE_COUNTS["noop"],
        ),
        MatrixScenario(
            name="leaf_edit",
            fixture="diamond",
            description="Change `leaf_sel()` return value in `src/core/leaf.fab` from 13 to 14",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="package",
                    path="src/core/leaf.fab",
                    old="return 13",
                    new="return 14",
                ),
            ),
            review_baseline=REVIEW_BASELINE_COUNTS["leaf_edit"],
        ),
        MatrixScenario(
            name="external_badge_edit",
            fixture="diamond",
            description="Change external `extlib:badge::tag()` return value from 7001 to 7002",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="library_home",
                    path="extlib/src/badge.fab",
                    old="return 7001",
                    new="return 7002",
                ),
            ),
            review_baseline=REVIEW_BASELINE_COUNTS["external_badge_edit"],
        ),
        MatrixScenario(
            name="declaration_reorder",
            fixture="diamond",
            description="Reorder `leaf_base` and `leaf_sel` declarations in `src/core/leaf.fab`",
            mutations=(_declaration_reorder_mutation(profile.body_lines, sel_value=13),),
        ),
        MatrixScenario(
            name="aliases",
            fixture="diamond",
            description="Rename local import alias `core_leaf` -> `renamed_leaf` in `src/core/util.fab`",
            mutations=_aliases_mutations(),
        ),
    ]


def equal_basenames_scenarios() -> list[MatrixScenario]:
    """Return mutation scenarios proving equal `./helper` spellings never collapse."""
    return [
        MatrixScenario(
            name="equal_basenames_noop",
            fixture="equal_basenames",
            description="Unchanged clean repeat control on the equal-basenames fixture",
            mutations=(oracle.Mutation(op="noop"),),
        ),
        MatrixScenario(
            name="equal_basenames_edit_alpha",
            fixture="equal_basenames",
            description="Edit `src/alpha/helper.fab` (101 -> 109); `src/beta/helper.fab` must not change",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="package",
                    path="src/alpha/helper.fab",
                    old="return 101",
                    new="return 109",
                ),
            ),
        ),
        MatrixScenario(
            name="equal_basenames_edit_beta",
            fixture="equal_basenames",
            description="Edit `src/beta/helper.fab` (202 -> 209); `src/alpha/helper.fab` must not change",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="package",
                    path="src/beta/helper.fab",
                    old="return 202",
                    new="return 209",
                ),
            ),
        ),
    ]


def diamond_scenario_steps(profile: bench.Profile | None = None) -> list[oracle.StepSpec]:
    """Build a cumulative `StepSpec` sequence for `oracle_clean_vs_reuse.run_oracle`.

    Intended for direct reuse by downstream suites (B6, D5, E5, F6).
    """
    eff_profile = profile if profile is not None else parse_profile(DEFAULT_PROFILE_SPEC)
    return [
        oracle.StepSpec(
            name="initial_clean",
            description="Initial clean build of diamond fixture",
        ),
        oracle.StepSpec(
            name="noop",
            description="Unchanged rebuild control",
            mutations=(oracle.Mutation(op="noop"),),
        ),
        oracle.StepSpec(
            name="leaf_edit",
            description="Change `leaf_sel()` return value from 13 to 14",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="package",
                    path="src/core/leaf.fab",
                    old="return 13",
                    new="return 14",
                ),
            ),
        ),
        oracle.StepSpec(
            name="external_badge_edit",
            description="Change external `extlib:badge::tag()` return value from 7001 to 7002",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="library_home",
                    path="extlib/src/badge.fab",
                    old="return 7001",
                    new="return 7002",
                ),
            ),
        ),
        oracle.StepSpec(
            name="declaration_reorder",
            description="Reorder `leaf_base` and `leaf_sel` declarations in `src/core/leaf.fab`",
            mutations=(_declaration_reorder_mutation(eff_profile.body_lines, sel_value=14),),
        ),
        oracle.StepSpec(
            name="aliases",
            description="Rename import alias `core_leaf` -> `renamed_leaf` in `src/core/util.fab`",
            mutations=_aliases_mutations(),
        ),
    ]


def equal_basenames_scenario_steps() -> list[oracle.StepSpec]:
    """Build a cumulative `StepSpec` sequence for the equal-basenames fixture."""
    return [
        oracle.StepSpec(
            name="initial_clean",
            description="Initial clean build of equal-basenames fixture",
        ),
        oracle.StepSpec(
            name="equal_basenames_noop",
            description="Unchanged rebuild control",
            mutations=(oracle.Mutation(op="noop"),),
        ),
        oracle.StepSpec(
            name="equal_basenames_edit_alpha",
            description="Edit `src/alpha/helper.fab` (101 -> 109)",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="package",
                    path="src/alpha/helper.fab",
                    old="return 101",
                    new="return 109",
                ),
            ),
        ),
        oracle.StepSpec(
            name="equal_basenames_edit_beta",
            description="Edit `src/beta/helper.fab` (202 -> 209)",
            mutations=(
                oracle.Mutation(
                    op="replace",
                    root="package",
                    path="src/beta/helper.fab",
                    old="return 202",
                    new="return 209",
                ),
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Transport capture & identity-keyed comparison
# ---------------------------------------------------------------------------


def _canonical_imports(raw_imports: Any) -> tuple[dict[str, str], ...]:
    if not isinstance(raw_imports, list):
        return ()
    entries = [
        {"binding": str(item.get("binding", "")), "source": str(item.get("source", ""))}
        for item in raw_imports
        if isinstance(item, dict)
    ]
    entries.sort(key=lambda item: (item["source"], item["binding"]))
    return tuple(entries)


def _canonical_providers(raw_providers: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw_providers, list):
        return ()
    entries = [dict(sorted(item.items())) for item in raw_providers if isinstance(item, dict)]
    entries.sort(key=lambda item: json.dumps(item, sort_keys=True))
    return tuple(entries)


def load_capture_dir(
    capture_dir: pathlib.Path,
    *,
    mode: str,
    prefix_map: oracle.PrefixMap = (),
) -> PackageCapture:
    """Parse a captured transport directory into a `PackageCapture` keyed by resolved `source`."""
    pkg_path = capture_dir / "package.json"
    pkg_bytes = pkg_path.stat().st_size
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    modules = pkg.get("modules")
    if not isinstance(modules, list):
        raise ValueError(f"invalid package.json in {capture_dir}: missing modules list")

    documents: dict[str, DocumentSnapshot] = {}
    total_doc_bytes = 0
    direct_sum = 0
    total_sum = 0
    failed_sum = 0

    for mod in modules:
        source = mod.get("source")
        doc_rel = mod.get("document")
        if not isinstance(source, str) or not source:
            raise ValueError(f"package.json module missing resolved `source`: {mod!r}")
        if not isinstance(doc_rel, str) or not doc_rel:
            raise ValueError(f"package.json module missing `document`: {mod!r}")
        if source in documents:
            raise ValueError(f"duplicate resolved source identity in package.json: {source!r}")

        doc_path = capture_dir / doc_rel
        raw_bytes = doc_path.read_bytes()
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        size = len(raw_bytes)

        try:
            raw_text = raw_bytes.decode("utf-8")
            norm_text = oracle.normalize_prefixes(raw_text, prefix_map) if prefix_map else raw_text
            contains_temp_root = norm_text != raw_text
            norm_sha256 = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
        except UnicodeDecodeError:
            contains_temp_root = False
            norm_sha256 = raw_sha256

        direct, total, failed = bench._count_providers_streaming(doc_path)
        total_doc_bytes += size
        direct_sum += direct
        total_sum += total
        failed_sum += failed

        documents[source] = DocumentSnapshot(
            source=source,
            document=doc_rel,
            size=size,
            raw_sha256=raw_sha256,
            sha256=norm_sha256,
            contains_temp_root=contains_temp_root,
            direct_providers=direct,
            total_providers=total,
            failed_providers=failed,
            imports=_canonical_imports(mod.get("imports")),
            providers=_canonical_providers(mod.get("providers")),
        )

    return PackageCapture(
        mode=mode,
        entry=pkg.get("entry"),
        package_json_bytes=pkg_bytes,
        manifest_text=pkg.get("manifest"),
        documents=documents,
        total_document_bytes=total_doc_bytes,
        direct_embedded_providers=direct_sum,
        total_embedded_providers=total_sum,
        failed_embedded_providers=failed_sum,
    )


def compare_captures(baseline: PackageCapture, mutated: PackageCapture) -> CaptureDiff:
    """Compare two captures strictly by resolved source identity (`source`).

    Transport filenames (`module-{index}.fab`) and basenames are ignored for
    identity matching; only the manifest's resolved package-relative `source`
    path keys the comparison.
    """
    base_keys = set(baseline.documents.keys())
    mut_keys = set(mutated.documents.keys())
    added = tuple(sorted(mut_keys - base_keys))
    removed = tuple(sorted(base_keys - mut_keys))
    shared = sorted(base_keys & mut_keys)

    changed: list[str] = []
    unchanged: list[str] = []
    diffs: list[DocumentDiff] = []
    for source in shared:
        b_doc = baseline.documents[source]
        m_doc = mutated.documents[source]
        if b_doc.sha256 != m_doc.sha256:
            changed.append(source)
            diffs.append(
                DocumentDiff(
                    source=source,
                    baseline_document=b_doc.document,
                    mutated_document=m_doc.document,
                    baseline_size=b_doc.size,
                    mutated_size=m_doc.size,
                    baseline_sha256=b_doc.sha256,
                    mutated_sha256=m_doc.sha256,
                    baseline_direct_providers=b_doc.direct_providers,
                    mutated_direct_providers=m_doc.direct_providers,
                    baseline_total_providers=b_doc.total_providers,
                    mutated_total_providers=m_doc.total_providers,
                    baseline_temp_root_leak=b_doc.contains_temp_root,
                    mutated_temp_root_leak=m_doc.contains_temp_root,
                )
            )
        else:
            unchanged.append(source)

    return CaptureDiff(
        total_documents=len(base_keys | mut_keys),
        changed_sources=tuple(changed),
        unchanged_sources=tuple(unchanged),
        added_sources=added,
        removed_sources=removed,
        document_diffs=tuple(diffs),
    )


def _write_mode_caps(
    caps_path: pathlib.Path,
    plugin_caps: dict[str, Any] | None,
    *,
    host_hir_schema: int | None,
    mode: str,
) -> dict[str, Any]:
    caps: dict[str, Any] = dict(plugin_caps) if plugin_caps else {
        "protocol_version": 1,
        "target": "wasm",
        "description": "matrix capture shim",
        "output_extension": "wasm",
        "supports_package": True,
        "supports_build": True,
        "supports_run": False,
        "input_tiers": ["hir"],
    }
    if host_hir_schema is not None:
        caps["schema_versions"] = {"hir": host_hir_schema}
    if mode == "reduced":
        caps["package_omit_local_providers"] = True
    elif mode == "full":
        caps.pop("package_omit_local_providers", None)
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    caps_path.write_text(json.dumps(caps), encoding="utf-8")
    return caps


def capture_package_hir(
    faber_path: str,
    consumer_dir: pathlib.Path,
    library_home: pathlib.Path | None,
    *,
    mode: str,
    plugin_caps: dict[str, Any] | None,
    host_hir_schema: int | None,
    timeout_s: float = 120.0,
) -> PackageCapture:
    """Run one clean isolated `faber emit` capture via a shim emitter plugin."""
    with tempfile.TemporaryDirectory(prefix=f"faber-matrix-cap-{mode}-") as tmp:
        root = pathlib.Path(tmp)
        capture_dir = root / "capture"
        home_dir = root / "home"
        cache_dir = root / "cache"
        emit_dir = home_dir / ".faber" / "emitters"
        emit_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        caps_file = root / "caps.json"
        _write_mode_caps(caps_file, plugin_caps, host_hir_schema=host_hir_schema, mode=mode)
        shim = emit_dir / "faber-emit-wasm"
        shim.write_text(
            f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n'
            f'  cat "{caps_file}"\n'
            f'else\n'
            f'  cp -R "$2" "{capture_dir}"\n'
            f'  printf "\\0asm\\1\\0\\0\\0"\n'
            f'fi\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)

        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["XDG_CACHE_HOME"] = str(cache_dir)

        cmd = [faber_path, "emit", "--target", "wasm"]
        if library_home is not None:
            cmd.extend(["--library-home", str(library_home)])
        cmd.extend(["-o", str(root / "out.wasm"), str(consumer_dir)])

        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"package HIR capture ({mode}) failed rc={proc.returncode}: "
                f"{(proc.stderr or proc.stdout).strip()}"
            )

        prefix_roots: list[tuple[pathlib.Path, str]] = [(consumer_dir, "<PACKAGE_DIR>")]
        if library_home is not None:
            prefix_roots.append((library_home, "<LIBRARY_HOME>"))
        prefix_roots.append((consumer_dir.parent, "<FIXTURE_ROOT>"))
        prefix_map = oracle.build_prefix_map(prefix_roots)
        return load_capture_dir(capture_dir, mode=mode, prefix_map=prefix_map)


# ---------------------------------------------------------------------------
# Assertions & matrix execution
# ---------------------------------------------------------------------------


def _evaluate_scenario_assertions(
    scenario: MatrixScenario,
    mode: str,
    baseline: PackageCapture,
    mutated: PackageCapture,
    diff: CaptureDiff,
) -> tuple[dict[str, bool], list[str]]:
    assertions: dict[str, bool] = {}
    notes: list[str] = []

    assertions["no_added_or_removed_sources"] = not diff.added_sources and not diff.removed_sources

    if scenario.name in ("noop", "equal_basenames_noop"):
        assertions["noop_zero_changed"] = diff.changed_count == 0
    elif scenario.name == "equal_basenames_edit_alpha":
        alpha_caller = baseline.documents.get("src/alpha/caller.fab")
        beta_caller = baseline.documents.get("src/beta/caller.fab")
        assertions["distinct_resolved_helper_identities"] = (
            "src/alpha/helper.fab" in baseline.documents
            and "src/beta/helper.fab" in baseline.documents
        )
        assertions["alpha_caller_resolves_alpha_helper"] = (
            alpha_caller is not None
            and any(imp["source"] == "src/alpha/helper.fab" for imp in alpha_caller.imports)
            and not any(imp["source"] == "src/beta/helper.fab" for imp in alpha_caller.imports)
        )
        assertions["beta_caller_resolves_beta_helper"] = (
            beta_caller is not None
            and any(imp["source"] == "src/beta/helper.fab" for imp in beta_caller.imports)
            and not any(imp["source"] == "src/alpha/helper.fab" for imp in beta_caller.imports)
        )
        assertions["alpha_helper_changed"] = "src/alpha/helper.fab" in diff.changed_sources
        assertions["beta_helper_unchanged"] = "src/beta/helper.fab" not in diff.changed_sources
        assertions["beta_caller_unchanged"] = "src/beta/caller.fab" not in diff.changed_sources
        if mode == "reduced":
            assertions["reduced_only_alpha_helper_changed"] = (
                diff.changed_sources == ("src/alpha/helper.fab",)
            )
        else:
            assertions["full_exact_alpha_closure_changed"] = (
                set(diff.changed_sources)
                == {"src/alpha/helper.fab", "src/alpha/caller.fab", "src/main.fab"}
            )
    elif scenario.name == "equal_basenames_edit_beta":
        assertions["distinct_resolved_helper_identities"] = (
            "src/alpha/helper.fab" in baseline.documents
            and "src/beta/helper.fab" in baseline.documents
        )
        assertions["beta_helper_changed"] = "src/beta/helper.fab" in diff.changed_sources
        assertions["alpha_helper_unchanged"] = "src/alpha/helper.fab" not in diff.changed_sources
        assertions["alpha_caller_unchanged"] = "src/alpha/caller.fab" not in diff.changed_sources
        if mode == "reduced":
            assertions["reduced_only_beta_helper_changed"] = (
                diff.changed_sources == ("src/beta/helper.fab",)
            )
        else:
            assertions["full_exact_beta_closure_changed"] = (
                set(diff.changed_sources)
                == {"src/beta/helper.fab", "src/beta/caller.fab", "src/main.fab"}
            )
    elif scenario.name == "leaf_edit":
        assertions["leaf_source_changed"] = "src/core/leaf.fab" in diff.changed_sources
    elif scenario.name == "external_badge_edit":
        assertions["external_badge_changes_at_least_direct_importers"] = (
            {"src/alt/util.fab", "src/main.fab", "src/mid/branch_0/node.fab", "src/mid/branch_1/node.fab"}
            <= set(diff.changed_sources)
        )
    elif scenario.name == "declaration_reorder":
        assertions["reordered_source_changed"] = "src/core/leaf.fab" in diff.changed_sources
    elif scenario.name == "aliases":
        assertions["aliased_source_changed"] = "src/core/util.fab" in diff.changed_sources

    if scenario.review_baseline and mode in scenario.review_baseline:
        expected = scenario.review_baseline[mode]
        if diff.changed_count != expected:
            notes.append(
                f"differs from review baseline: observed {diff.changed_count}/{diff.total_documents} "
                f"vs expected {expected}/{diff.total_documents}"
            )

    if any(doc.contains_temp_root for doc in mutated.documents.values()):
        leaks = sorted(src for src, doc in mutated.documents.items() if doc.contains_temp_root)
        notes.append(f"temp root path observed in HIR document(s): {leaks} (normalized before hash)")

    return assertions, notes


def _run_fixture_scenarios(
    *,
    faber_path: str,
    fixture_name: str,
    builder: Any,
    scenarios: Sequence[MatrixScenario],
    modes: Sequence[str],
    plugin_caps: dict[str, Any] | None,
    host_hir_schema: int | None,
    timeout_s: float,
) -> tuple[list[ScenarioResult], dict[str, dict[str, Any]]]:
    results: list[ScenarioResult] = []
    baseline_summaries: dict[str, dict[str, Any]] = {}

    for mode in modes:
        with tempfile.TemporaryDirectory(prefix=f"faber-matrix-base-{fixture_name}-{mode}-") as base_tmp:
            base_root = pathlib.Path(base_tmp)
            vendor_home, consumer_dir, _ = builder(base_root)
            baseline = capture_package_hir(
                faber_path,
                consumer_dir,
                vendor_home,
                mode=mode,
                plugin_caps=plugin_caps,
                host_hir_schema=host_hir_schema,
                timeout_s=timeout_s,
            )
            baseline_summaries[mode] = baseline.to_summary_dict()

        for scenario in scenarios:
            with tempfile.TemporaryDirectory(
                prefix=f"faber-matrix-{scenario.name}-{mode}-"
            ) as scen_tmp:
                scen_root = pathlib.Path(scen_tmp)
                vendor_home, consumer_dir, _ = builder(scen_root)
                for mut in scenario.mutations:
                    oracle.apply_mutation(consumer_dir, vendor_home, mut)
                mutated = capture_package_hir(
                    faber_path,
                    consumer_dir,
                    vendor_home,
                    mode=mode,
                    plugin_caps=plugin_caps,
                    host_hir_schema=host_hir_schema,
                    timeout_s=timeout_s,
                )
            diff = compare_captures(baseline, mutated)
            assertions, notes = _evaluate_scenario_assertions(scenario, mode, baseline, mutated, diff)
            review_cmp: dict[str, Any] | None = None
            if scenario.review_baseline and mode in scenario.review_baseline:
                expected = scenario.review_baseline[mode]
                review_cmp = {
                    "expected_changed": expected,
                    "observed_changed": diff.changed_count,
                    "matches_review_baseline": diff.changed_count == expected,
                }
            passed = all(assertions.values())
            results.append(
                ScenarioResult(
                    name=scenario.name,
                    fixture=fixture_name,
                    description=scenario.description,
                    mode=mode,
                    diff=diff,
                    baseline_summary=baseline.to_summary_dict(),
                    mutated_summary=mutated.to_summary_dict(),
                    review_comparison=review_cmp,
                    assertions=assertions,
                    passed=passed,
                    notes=tuple(notes),
                )
            )
    return results, baseline_summaries


def run_oracle_replay(
    fixture: str,
    config: oracle.OracleConfig,
    *,
    profile: bench.Profile | None = None,
) -> oracle.OracleReport:
    """Replay matrix scenarios through `oracle_clean_vs_reuse.run_oracle`.

    Designed for direct programmatic reuse by downstream suites (B6, D5, E5, F6).
    """
    eff_profile = profile if profile is not None else parse_profile(DEFAULT_PROFILE_SPEC)
    with tempfile.TemporaryDirectory(prefix=f"faber-matrix-oracle-{fixture}-") as tmp:
        root = pathlib.Path(tmp)
        if fixture == "diamond":
            vendor_home, consumer_dir, fstats = bench.build_diamond_fixture(root, eff_profile)
            probe = oracle.RuntimeProbe(
                hosts=("host.mjs",),
                routes=tuple(sorted(fstats.expected_answers.keys())),
                missing_route="dia:nonexistent",
            )
            steps = diamond_scenario_steps(eff_profile)
        elif fixture == "equal_basenames":
            vendor_home, consumer_dir, probe = build_equal_basenames_fixture(root)
            steps = equal_basenames_scenario_steps()
        else:
            raise ValueError(f"unknown fixture {fixture!r}; expected 'diamond' or 'equal_basenames'")
        eff_config = config
        if not config.runtime_probe.routes and config.runtime_probe.missing_route is None:
            eff_config = dataclasses.replace(config, runtime_probe=probe)
        return oracle.run_oracle(
            consumer_dir,
            steps,
            eff_config,
            library_home_dir=vendor_home,
        )


def run_matrix(
    *,
    faber_bin: str | None = None,
    plugin_bin: str | None = None,
    node_bin: str = "node",
    profile: bench.Profile | None = None,
    modes: Sequence[str] = VALID_MODES,
    max_full_modules: int = MAX_FULL_CARRIAGE_MODULES,
    include_equal_basenames: bool = True,
    require_reduced_effect: bool = True,
    run_oracle_checks: bool = False,
    oracle_skip_runtime: bool = False,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute the full provider mutation matrix and return a JSON-serializable report."""
    eff_profile = profile if profile is not None else parse_profile(DEFAULT_PROFILE_SPEC)
    eff_modes = parse_modes(modes)
    enforce_full_carriage_guard(eff_profile, eff_modes, max_full_modules=max_full_modules)

    faber_path, faber_version, plugin_resolved, plugin_caps = _probe_versions(
        faber_bin or _default_faber_bin(),
        plugin_bin if plugin_bin is not None else _default_plugin_bin(),
    )
    host_hir_schema = _detect_host_hir_schema(faber_path, plugin_caps)
    repo_root = HERE.parents[2]
    revision = _git_revision_info(repo_root)

    diamond_results, diamond_baselines = _run_fixture_scenarios(
        faber_path=faber_path,
        fixture_name="diamond",
        builder=lambda root: bench.build_diamond_fixture(root, eff_profile),
        scenarios=diamond_scenarios(eff_profile),
        modes=eff_modes,
        plugin_caps=plugin_caps,
        host_hir_schema=host_hir_schema,
        timeout_s=timeout_s,
    )

    eq_results: list[ScenarioResult] = []
    eq_baselines: dict[str, dict[str, Any]] = {}
    if include_equal_basenames:
        eq_results, eq_baselines = _run_fixture_scenarios(
            faber_path=faber_path,
            fixture_name="equal_basenames",
            builder=build_equal_basenames_fixture,
            scenarios=equal_basenames_scenarios(),
            modes=eff_modes,
            plugin_caps=plugin_caps,
            host_hir_schema=host_hir_schema,
            timeout_s=timeout_s,
        )

    reduced_effect: bool | None = None
    if "reduced" in diamond_baselines and "full" in diamond_baselines:
        r_prov = diamond_baselines["reduced"]["direct_embedded_providers"]
        f_prov = diamond_baselines["full"]["direct_embedded_providers"]
        reduced_effect = r_prov < f_prov
        if require_reduced_effect and not reduced_effect:
            raise ReducedCarriageUnavailableError(
                f"Expected `reduced` carriage to omit local providers relative to `full`, "
                f"but both emitted direct_embedded_providers={r_prov} (faber={faber_version}, "
                f"host_hir_schema={host_hir_schema})."
            )

    all_results = [*diamond_results, *eq_results]
    oracle_reports: dict[str, Any] | None = None
    oracle_passed = True
    if run_oracle_checks:
        oracle_cfg = oracle.OracleConfig(
            faber_bin=faber_path,
            plugin_bin=plugin_resolved,
            node_bin=node_bin,
            target="wasm",
            skip_runtime=oracle_skip_runtime,
            timeout_s=timeout_s,
        )
        oracle_reports = {}
        d_rep = run_oracle_replay("diamond", oracle_cfg, profile=eff_profile)
        oracle_reports["diamond"] = d_rep.to_dict()
        oracle_passed = oracle_passed and d_rep.passed
        if include_equal_basenames:
            e_rep = run_oracle_replay("equal_basenames", oracle_cfg, profile=eff_profile)
            oracle_reports["equal_basenames"] = e_rep.to_dict()
            oracle_passed = oracle_passed and e_rep.passed

    review_mismatches = [
        {
            "name": r.name,
            "mode": r.mode,
            **r.review_comparison,
        }
        for r in all_results
        if r.review_comparison is not None and not r.review_comparison["matches_review_baseline"]
    ]

    overall_passed = (
        all(r.passed for r in all_results)
        and (reduced_effect is not False if require_reduced_effect else True)
        and oracle_passed
    )

    return {
        "matrix_version": MATRIX_VERSION,
        "tested_revision": revision,
        "faber_bin": faber_path,
        "faber_version": faber_version,
        "host_hir_schema": host_hir_schema,
        "plugin_bin": plugin_resolved,
        "plugin_capabilities": plugin_caps,
        "profile": {
            "label": eff_profile.label,
            **dataclasses.asdict(eff_profile),
            "local_modules": eff_profile.local_modules,
        },
        "modes": list(eff_modes),
        "max_full_carriage_modules": max_full_modules,
        "reduced_carriage_effective": reduced_effect,
        "baselines": {
            "diamond": diamond_baselines,
            **({"equal_basenames": eq_baselines} if include_equal_basenames else {}),
        },
        "scenarios": [r.to_dict() for r in all_results],
        "review_baseline_differences": review_mismatches,
        "oracle_replay": oracle_reports,
        "passed": overall_passed,
    }


def format_report_summary(report: dict[str, Any]) -> str:
    rev = report["tested_revision"]["commit"][:12]
    lines = [
        f"matrix_version={report['matrix_version']} rev={rev} "
        f"faber={report['faber_version']} host_hir_schema={report['host_hir_schema']} "
        f"profile={report['profile']['label']} modes={','.join(report['modes'])} "
        f"reduced_effective={report['reduced_carriage_effective']}",
    ]
    for scen in report["scenarios"]:
        status = "PASS" if scen["passed"] else "FAIL"
        review_str = ""
        if scen["review_comparison"] is not None:
            rc = scen["review_comparison"]
            mark = "match" if rc["matches_review_baseline"] else f"diff(review={rc['expected_changed']})"
            review_str = f" review={mark}"
        changed = ", ".join(scen["changed_sources"]) if scen["changed_sources"] else "(none)"
        lines.append(
            f"  [{status}] {scen['fixture']}:{scen['name']} mode={scen['mode']} "
            f"changed={scen['changed_count']}/{scen['total_documents']}{review_str} -> {changed}"
        )
        for note in scen["notes"]:
            lines.append(f"    note: {note}")
    if report.get("oracle_replay"):
        for fix_name, o_rep in report["oracle_replay"].items():
            o_status = "PASS" if o_rep["passed"] else "FAIL"
            lines.append(f"  [ORACLE:{o_status}] fixture={fix_name} steps={len(o_rep['steps'])}")
    lines.append(f"RESULT: {'PASS' if report['passed'] else 'FAIL'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faber", default=os.environ.get("FABER", _default_faber_bin()))
    ap.add_argument("--plugin", default=os.environ.get("FABER_EMIT_WASM_BIN", os.environ.get("WASM_PLUGIN", _default_plugin_bin())))
    ap.add_argument("--node", default=os.environ.get("NODE", "node"))
    ap.add_argument("--profile", default=DEFAULT_PROFILE_SPEC, help="Diamond profile fan_out:cross_links:body_lines (default 2:2:16 = m8)")
    ap.add_argument("--modes", default="reduced,full", help="Comma-separated carriage modes: reduced,full")
    ap.add_argument("--max-full-modules", type=int, default=MAX_FULL_CARRIAGE_MODULES)
    ap.add_argument("--skip-equal-basenames", action="store_true")
    ap.add_argument("--allow-no-reduced-effect", action="store_true", help="Do not fail if reduced and full emit identical provider counts (for older schema-167 binaries)")
    ap.add_argument("--run-oracle", action="store_true", help="Also replay scenario steps through oracle_clean_vs_reuse.py")
    ap.add_argument("--oracle-skip-runtime", action="store_true")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--json-out", type=pathlib.Path)
    args = ap.parse_args(argv)

    try:
        profile = parse_profile(args.profile)
        modes = parse_modes(args.modes)
        enforce_full_carriage_guard(profile, modes, max_full_modules=args.max_full_modules)
    except (ValueError, FullCarriageRefusedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        report = run_matrix(
            faber_bin=args.faber,
            plugin_bin=args.plugin,
            node_bin=args.node,
            profile=profile,
            modes=modes,
            max_full_modules=args.max_full_modules,
            include_equal_basenames=not args.skip_equal_basenames,
            require_reduced_effect=not args.allow_no_reduced_effect,
            run_oracle_checks=args.run_oracle,
            oracle_skip_runtime=args.oracle_skip_runtime,
            timeout_s=args.timeout_s,
        )
    except ReducedCarriageUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    print(format_report_summary(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
