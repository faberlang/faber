#!/usr/bin/env python3
"""Native-runner parity verification harness against `faber test --json`.

Reference implementation for faberlang/faber#830 (part of #817).
Uses Python 3.11+ standard library only (`tomllib`, `json`, `re`, `subprocess`).

Subcommands:
  oracle   Collect and validate `faber test --json` (+ `--nocapture -j 1` traces)
           against `fixtures/test-emission/manifest.toml`.
  parse    Parse raw native test runner output into normalized JSON.
  compare  Compare a native test runner output (or normalized JSON) against a
           normalized oracle JSON record.
  run      Emit each fixture package in isolation with
           `faber build --target <t> --with-tests --out-dir <tmp>`, run its
           fixed v1 native test runner, and enforce strict parity.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "fixtures" / "test-emission" / "manifest.toml"

VERDICTS = ("passed", "failed", "skipped", "blocked", "refused")

TARGET_ALIASES: dict[str, str] = {
    "rust": "rust",
    "cargo": "rust",
    "python": "python",
    "unittest": "python",
    "go": "go",
    "ts": "ts",
    "typescript": "ts",
    "node": "ts",
    "swift": "swift",
    "c": "c",
}

NATIVE_RUNNER_COMMANDS: dict[str, tuple[str, ...]] = {
    "rust": ("cargo", "test", "--", "--test-threads=1", "--nocapture"),
    "python": (sys.executable, "-m", "unittest", "discover", "-v"),
    "go": ("go", "test", "-json", "-v", "./..."),
    "ts": ("node", "--test", "--test-reporter=tap", "--test-concurrency=1"),
    "swift": ("swift", "test"),
}

C_TARGET_REFUSAL = (
    "faber: c target native test emission is refused by name in v1"
)

FABER_REASON_PREFIX_RE = re.compile(
    r"^faber:\s*(?:omitte|futurum|solum_in)\s*-\s*", re.IGNORECASE
)
REFUSAL_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("flaky", ("fragilis", "flaky")),
    ("bench", ("metior", "bench", "benchmark")),
)
SOLUM_FORBIDDEN_RE = re.compile(r"solum\s+is\s+forbidden|forbid[-_]only", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseRecord:
    unit: str
    suite: str
    name: str
    verdict: str
    reason: str | None = None
    stdout_trace: tuple[str, ...] = ()
    classification: str | None = None
    duration_ms: int = 0

    def case_id(self) -> str:
        prefix = f"{self.unit}::" if self.unit else ""
        if self.suite:
            return f"{prefix}{self.suite}/{self.name}"
        return f"{prefix}{self.name}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case_id(),
            "unit": self.unit,
            "suite": self.suite,
            "name": self.name,
            "verdict": self.verdict,
            "reason": self.reason,
            "stdout_trace": list(self.stdout_trace),
            "classification": self.classification,
            "duration_ms": self.duration_ms,
        }


@dataclass(frozen=True)
class SuiteRecord:
    package: str
    source: str
    exit_code: int
    discovered_count: int
    cases: tuple[CaseRecord, ...]
    counts: dict[str, int]
    success: bool
    raw_error: str | None = None
    emit_refused: bool = False
    refusal_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "source": self.source,
            "exit_code": self.exit_code,
            "discovered_count": self.discovered_count,
            "success": self.success,
            "counts": dict(self.counts),
            "emit_refused": self.emit_refused,
            "refusal_reason": self.refusal_reason,
            "raw_error": self.raw_error,
            "cases": [case.to_dict() for case in self.cases],
        }


@dataclass(frozen=True)
class ManifestCase:
    unit: str
    suite: str
    name: str
    classification: str
    json_status: str | None = None
    reason: str | None = None
    stdout_trace: tuple[str, ...] = ()
    notes: str | None = None


@dataclass(frozen=True)
class ManifestPackage:
    name: str
    path: Path
    kind: str
    check_exit: int
    test_exit: int
    expected_counts: dict[str, Any] | None
    expected_counts_by_os: dict[str, dict[str, Any]]
    expected_counts_only_in_ci_by_os: dict[str, dict[str, Any]]
    expected_counts_tag_smoke: dict[str, Any] | None
    cases: tuple[ManifestCase, ...]
    notes: str = ""


@dataclass(frozen=True)
class Finding:
    gate: str
    severity: str
    package: str
    case: str | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compute_counts(cases: Sequence[CaseRecord]) -> dict[str, int]:
    counts = {v: 0 for v in VERDICTS}
    for case in cases:
        if case.verdict not in counts:
            raise ValueError(f"unknown normalized verdict: {case.verdict!r}")
        counts[case.verdict] += 1
    return counts


def make_suite(
    *,
    package: str,
    source: str,
    exit_code: int,
    cases: Sequence[CaseRecord],
    discovered_count: int | None = None,
    success: bool | None = None,
    raw_error: str | None = None,
    emit_refused: bool = False,
    refusal_reason: str | None = None,
) -> SuiteRecord:
    case_tuple = tuple(cases)
    counts = compute_counts(case_tuple)
    disc = len(case_tuple) if discovered_count is None else discovered_count
    if success is None:
        success = (
            exit_code == 0
            and not emit_refused
            and counts["failed"] == 0
            and counts["blocked"] == 0
            and counts["refused"] == 0
        )
    return SuiteRecord(
        package=package,
        source=source,
        exit_code=exit_code,
        discovered_count=disc,
        cases=case_tuple,
        counts=counts,
        success=success,
        raw_error=raw_error,
        emit_refused=emit_refused,
        refusal_reason=refusal_reason,
    )


def suite_from_dict(data: dict[str, Any]) -> SuiteRecord:
    cases = tuple(
        CaseRecord(
            unit=str(item.get("unit", "")),
            suite=str(item.get("suite", "")),
            name=str(item["name"]),
            verdict=str(item["verdict"]),
            reason=item.get("reason"),
            stdout_trace=tuple(str(line) for line in item.get("stdout_trace", ())),
            classification=item.get("classification"),
            duration_ms=int(item.get("duration_ms", 0)),
        )
        for item in data.get("cases", ())
    )
    return make_suite(
        package=str(data.get("package", "")),
        source=str(data.get("source", "json")),
        exit_code=int(data.get("exit_code", 0)),
        cases=cases,
        discovered_count=data.get("discovered_count"),
        success=data.get("success"),
        raw_error=data.get("raw_error"),
        emit_refused=bool(data.get("emit_refused", False)),
        refusal_reason=data.get("refusal_reason"),
    )


def normalize_verdict(
    raw_status: str,
    *,
    expected_failure: bool = False,
    refused: bool = False,
) -> str:
    """Normalize a runner verdict with strict `erratur` (xfail/xpass) semantics.

    - Refused cases always normalize to `refused`.
    - When `expected_failure` is True:
      - a failing body (`failed`) normalizes to `passed` (`xfail`),
      - a passing body (`passed`) normalizes to `failed` (`xpass-fail`),
      - `skipped` / `blocked` / `refused` stay explicit and never turn green.
    """
    if refused:
        return "refused"
    key = raw_status.strip().lower()
    mapping = {
        "passed": "passed",
        "pass": "passed",
        "ok": "passed",
        "expected failure": "passed",
        "xfail": "passed",
        "failed": "failed",
        "fail": "failed",
        "error": "failed",
        "unexpected success": "failed",
        "xpass": "failed",
        "xpass-fail": "failed",
        "skipped": "skipped",
        "skip": "skipped",
        "ignored": "skipped",
        "todo": "skipped",
        "blocked": "blocked",
        "block": "blocked",
        "refused": "refused",
        "refuse": "refused",
    }
    if key not in mapping:
        raise ValueError(f"unrecognized test status: {raw_status!r}")
    verdict = mapping[key]
    if expected_failure:
        if verdict == "failed":
            return "passed"
        if verdict == "passed":
            return "failed"
    return verdict


def normalize_target(target: str) -> str:
    key = target.strip().lower()
    if key not in TARGET_ALIASES:
        supported = ", ".join(sorted(TARGET_ALIASES))
        raise ValueError(f"unsupported target {target!r} (expected one of: {supported})")
    return TARGET_ALIASES[key]


def resolve_host_os(override: str | None = None) -> str:
    if override is not None:
        normalized = override.strip().lower()
        if normalized not in ("macos", "linux"):
            raise ValueError(f"unsupported host_os {override!r} (expected 'macos' or 'linux')")
        return normalized
    if sys.platform == "darwin":
        return "macos"
    return "linux"


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> list[ManifestPackage]:
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.resolve().parent
    packages: list[ManifestPackage] = []
    for raw_pkg in data.get("packages", ()):
        cases = tuple(
            ManifestCase(
                unit=str(raw_case["unit"]),
                suite=str(raw_case.get("suite", "")),
                name=str(raw_case["name"]),
                classification=str(raw_case["classification"]),
                json_status=raw_case.get("json_status"),
                reason=raw_case.get("reason"),
                stdout_trace=tuple(str(x) for x in raw_case.get("stdout_trace", ())),
                notes=raw_case.get("notes"),
            )
            for raw_case in raw_pkg.get("cases", ())
        )
        by_os: dict[str, dict[str, Any]] = {}
        if "expected_counts_macos" in raw_pkg:
            by_os["macos"] = dict(raw_pkg["expected_counts_macos"])
        if "expected_counts_linux" in raw_pkg:
            by_os["linux"] = dict(raw_pkg["expected_counts_linux"])
        ci_by_os: dict[str, dict[str, Any]] = {}
        if "expected_counts_only_in_ci_macos" in raw_pkg:
            ci_by_os["macos"] = dict(raw_pkg["expected_counts_only_in_ci_macos"])
        if "expected_counts_only_in_ci_linux" in raw_pkg:
            ci_by_os["linux"] = dict(raw_pkg["expected_counts_only_in_ci_linux"])
        packages.append(
            ManifestPackage(
                name=str(raw_pkg["name"]),
                path=base_dir / str(raw_pkg["path"]),
                kind=str(raw_pkg["kind"]),
                check_exit=int(raw_pkg.get("check_exit", 0)),
                test_exit=int(raw_pkg.get("test_exit", 0)),
                expected_counts=dict(raw_pkg["expected_counts"])
                if "expected_counts" in raw_pkg
                else None,
                expected_counts_by_os=by_os,
                expected_counts_only_in_ci_by_os=ci_by_os,
                expected_counts_tag_smoke=dict(raw_pkg["expected_counts_tag_smoke"])
                if "expected_counts_tag_smoke" in raw_pkg
                else None,
                cases=cases,
                notes=str(raw_pkg.get("notes", "")),
            )
        )
    return packages


def _relative_unit_path(raw_unit: str, package_dir: Path) -> str:
    """Strip an absolute package directory prefix from a `faber test --json` unit path."""
    if not raw_unit:
        return ""
    suffix = ""
    unit_file = raw_unit
    if "::test" in raw_unit:
        head, tail = raw_unit.split("::test", 1)
        unit_file = head
        suffix = "::test" + tail
    try:
        resolved_pkg = package_dir.resolve()
        resolved_unit = Path(unit_file).resolve()
        rel = resolved_unit.relative_to(resolved_pkg).as_posix()
        return rel + suffix
    except ValueError:
        pass
    pkg_str = str(package_dir).rstrip("/") + "/"
    if unit_file.startswith(pkg_str):
        return unit_file[len(pkg_str) :] + suffix
    return raw_unit


# ---------------------------------------------------------------------------
# Faber oracle collector & manifest validator
# ---------------------------------------------------------------------------

_FABER_HEADER_OK_RE = re.compile(r"^ok\s+(.+?)\s+\(\d+\s+ms\)$")
_FABER_HEADER_FAIL_RE = re.compile(r"^FAIL\s+(.+?)\s+\(\d+\s+ms\)$")
_FABER_HEADER_BLOCK_RE = re.compile(r"^block\s+(.+?)\s+\(\d+\s+ms\)$")
_FABER_HEADER_SKIP_RE = re.compile(r"^skip\s+(.+?)\s+\(.*;\s+\d+\s+ms\)$")
_FABER_SUMMARY_RE = re.compile(r"^test result:\s+")


def parse_faber_nocapture(stdout: str, package_dir: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Parse per-case stdout trace lines from `faber test --nocapture -j 1`."""
    traces: dict[str, list[str]] = {}
    current_key: str | None = None

    def normalize_key(raw_path: str) -> str:
        if package_dir is not None:
            return _relative_unit_path(raw_path, package_dir)
        return raw_path

    for line in stdout.splitlines():
        if _FABER_SUMMARY_RE.match(line):
            current_key = None
            continue
        match = (
            _FABER_HEADER_OK_RE.match(line)
            or _FABER_HEADER_FAIL_RE.match(line)
            or _FABER_HEADER_BLOCK_RE.match(line)
            or _FABER_HEADER_SKIP_RE.match(line)
        )
        if match:
            current_key = normalize_key(match.group(1))
            traces.setdefault(current_key, [])
            continue
        if current_key is not None:
            traces[current_key].append(line)

    return {k: tuple(v) for k, v in traces.items()}


def parse_faber_json(
    stdout: str,
    exit_code: int,
    *,
    package: str,
    package_dir: Path,
    traces: dict[str, tuple[str, ...]] | None = None,
    manifest_pkg: ManifestPackage | None = None,
) -> SuiteRecord:
    """Parse `faber test --json` output into a normalized `SuiteRecord`."""
    payload = json.loads(stdout)
    manifest_index: dict[tuple[str, str, str], ManifestCase] = {}
    if manifest_pkg is not None:
        for mc in manifest_pkg.cases:
            manifest_index[(mc.unit, mc.suite, mc.name)] = mc

    cases: list[CaseRecord] = []
    for raw_case in payload.get("cases", ()):
        rel_unit = _relative_unit_path(str(raw_case.get("unit", "")), package_dir)
        suite = str(raw_case.get("suite", ""))
        name = str(raw_case["name"])
        raw_status = str(raw_case["status"])
        verdict = normalize_verdict(raw_status)
        reason = raw_case.get("reason")
        if reason is not None:
            reason = str(reason)
        duration_ms = int(raw_case.get("duration_ms", 0))
        raw_path = str(raw_case.get("path", ""))
        rel_path = _relative_unit_path(raw_path, package_dir) if raw_path else ""
        mc = manifest_index.get((rel_unit, suite, name))
        classification = mc.classification if mc is not None else None
        if classification is None and verdict == "failed" and reason:
            if _refusal_kind(reason) is not None:
                classification = "refuse"
        trace: tuple[str, ...] = ()
        if traces is not None:
            trace = traces.get(rel_path) or traces.get(raw_path) or ()
        cases.append(
            CaseRecord(
                unit=rel_unit,
                suite=suite,
                name=name,
                verdict=verdict,
                reason=reason,
                stdout_trace=trace,
                classification=classification,
                duration_ms=duration_ms,
            )
        )

    return make_suite(
        package=package,
        source="oracle",
        exit_code=exit_code,
        cases=cases,
        discovered_count=len(cases),
        success=bool(payload.get("success", False)),
    )


def collect_oracle(
    package_dir: Path,
    *,
    package_name: str | None = None,
    faber_bin: str = "faber",
    extra_args: Sequence[str] = (),
    capture_traces: bool = False,
    manifest_pkg: ManifestPackage | None = None,
    timeout: int = 60,
) -> SuiteRecord:
    """Run `faber test --json` (and optionally `--nocapture -j 1`) on one package."""
    pkg_name = package_name or (manifest_pkg.name if manifest_pkg else package_dir.name)
    json_cmd = [faber_bin, "test", "--json", *extra_args, str(package_dir)]
    json_proc = subprocess.run(
        json_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if not json_proc.stdout.strip():
        return make_suite(
            package=pkg_name,
            source="oracle",
            exit_code=json_proc.returncode,
            cases=(),
            discovered_count=0,
            success=False,
            raw_error=json_proc.stderr.strip() or "faber test --json produced empty stdout",
        )

    need_traces = capture_traces or (
        manifest_pkg is not None
        and any(case.stdout_trace for case in manifest_pkg.cases)
    )
    traces: dict[str, tuple[str, ...]] | None = None
    if need_traces:
        trace_cmd = [faber_bin, "test", "--nocapture", "-j", "1", *extra_args, str(package_dir)]
        trace_proc = subprocess.run(
            trace_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        traces = parse_faber_nocapture(trace_proc.stdout, package_dir)

    return parse_faber_json(
        json_proc.stdout,
        json_proc.returncode,
        package=pkg_name,
        package_dir=package_dir,
        traces=traces,
        manifest_pkg=manifest_pkg,
    )


def _expected_case_for_env(
    mc: ManifestCase,
    *,
    package_name: str,
    host_os: str,
    only_in_ci: bool = False,
) -> tuple[str, str | None, str]:
    """Return `(expected_status, expected_reason, effective_classification)`."""
    if package_name == "modifiers":
        if mc.name == "only in macos os":
            if host_os == "linux":
                return ("skipped", "faber: solum_in - only in macos", "skip")
            return ("passed", None, "pass")
        if mc.name == "only in linux os":
            if host_os == "linux":
                return ("passed", None, "pass")
            return ("skipped", "faber: solum_in - only in linux", "skip")
        if mc.name == "only in ci alias" and only_in_ci:
            return ("passed", None, "pass")
    return (mc.json_status or "", mc.reason, mc.classification)


def validate_oracle_against_manifest(
    oracle: SuiteRecord,
    manifest_pkg: ManifestPackage,
    *,
    host_os: str | None = None,
    only_in_ci: bool = False,
    tag_filter: str | None = None,
    forbid_only: bool = False,
) -> list[Finding]:
    """Validate an oracle `SuiteRecord` against its `manifest.toml` expectations."""
    os_name = resolve_host_os(host_os)
    findings: list[Finding] = []
    pkg = manifest_pkg.name

    # Determine expected counts and exit code for the requested mode.
    expected_counts: dict[str, Any] | None = manifest_pkg.expected_counts
    expected_exit = manifest_pkg.test_exit
    if pkg == "modifiers" and tag_filter == "smoke":
        expected_counts = manifest_pkg.expected_counts_tag_smoke
        expected_exit = 0
    elif pkg == "modifiers" and only_in_ci:
        expected_counts = manifest_pkg.expected_counts_only_in_ci_by_os.get(os_name)
        expected_exit = 0
    elif pkg == "modifiers":
        expected_counts = manifest_pkg.expected_counts_by_os.get(os_name)
        expected_exit = 0
    elif pkg == "focus-only" and forbid_only:
        expected_counts = {
            "passed": 0,
            "failed": len(manifest_pkg.cases),
            "blocked": 0,
            "skipped": 0,
            "success": False,
        }
        expected_exit = 1

    if oracle.exit_code != expected_exit:
        findings.append(
            Finding(
                gate="manifest_exit_status",
                severity="error",
                package=pkg,
                case=None,
                message=f"expected exit {expected_exit}, got {oracle.exit_code}",
            )
        )

    if expected_counts is not None:
        for key in ("passed", "failed", "blocked", "skipped"):
            if key in expected_counts and oracle.counts[key] != expected_counts[key]:
                findings.append(
                    Finding(
                        gate="manifest_counts",
                        severity="error",
                        package=pkg,
                        case=None,
                        message=(
                            f"count {key}: expected {expected_counts[key]}, "
                            f"got {oracle.counts[key]}"
                        ),
                    )
                )
        if "success" in expected_counts and oracle.success != bool(expected_counts["success"]):
            findings.append(
                Finding(
                    gate="manifest_counts",
                    severity="error",
                    package=pkg,
                    case=None,
                    message=(
                        f"success: expected {expected_counts['success']}, got {oracle.success}"
                    ),
                )
            )

    oracle_by_key = {(c.unit, c.suite, c.name): c for c in oracle.cases}
    expected_keys: set[tuple[str, str, str]] = set()

    for mc in manifest_pkg.cases:
        key = (mc.unit, mc.suite, mc.name)
        if pkg == "modifiers" and tag_filter == "smoke":
            if mc.name != "tagged smoke case":
                continue
        if mc.classification == "omitted" and not forbid_only:
            if key in oracle_by_key:
                findings.append(
                    Finding(
                        gate="manifest_unexpected_omitted",
                        severity="error",
                        package=pkg,
                        case=f"{mc.unit}::{mc.suite}/{mc.name}",
                        message="omitted (unfocused) case appeared in default report",
                    )
                )
            continue

        expected_keys.add(key)
        actual = oracle_by_key.get(key)
        if actual is None:
            findings.append(
                Finding(
                    gate="manifest_missing_case",
                    severity="error",
                    package=pkg,
                    case=f"{mc.unit}::{mc.suite}/{mc.name}",
                    message="expected case missing from oracle report",
                )
            )
            continue

        if forbid_only and pkg == "focus-only":
            if actual.verdict != "failed":
                findings.append(
                    Finding(
                        gate="manifest_verdict",
                        severity="error",
                        package=pkg,
                        case=actual.case_id(),
                        message=f"--forbid-only expected 'failed', got '{actual.verdict}'",
                    )
                )
            if mc.name == "focused case in alpha" and not SOLUM_FORBIDDEN_RE.search(
                actual.reason or ""
            ):
                findings.append(
                    Finding(
                        gate="manifest_reason",
                        severity="error",
                        package=pkg,
                        case=actual.case_id(),
                        message=(
                            f"expected solum-forbidden reason, got {actual.reason!r}"
                        ),
                    )
                )
            continue

        exp_status, exp_reason, _ = _expected_case_for_env(
            mc, package_name=pkg, host_os=os_name, only_in_ci=only_in_ci
        )
        if actual.verdict != exp_status:
            findings.append(
                Finding(
                    gate="manifest_verdict",
                    severity="error",
                    package=pkg,
                    case=actual.case_id(),
                    message=f"expected '{exp_status}', got '{actual.verdict}'",
                )
            )
        if exp_reason is not None:
            if not (actual.reason or "").strip():
                findings.append(
                    Finding(
                        gate="manifest_empty_reason",
                        severity="error",
                        package=pkg,
                        case=actual.case_id(),
                        message=f"expected reason {exp_reason!r}, got empty",
                    )
                )
            elif exp_reason.lower() not in (actual.reason or "").lower():
                findings.append(
                    Finding(
                        gate="manifest_reason",
                        severity="error",
                        package=pkg,
                        case=actual.case_id(),
                        message=(
                            f"expected reason containing {exp_reason!r}, got {actual.reason!r}"
                        ),
                    )
                )
        if mc.stdout_trace and actual.stdout_trace != mc.stdout_trace:
            findings.append(
                Finding(
                    gate="manifest_trace",
                    severity="error",
                    package=pkg,
                    case=actual.case_id(),
                    message=(
                        f"stdout_trace mismatch: expected {list(mc.stdout_trace)!r}, "
                        f"got {list(actual.stdout_trace)!r}"
                    ),
                )
            )

    for key, actual in oracle_by_key.items():
        if key not in expected_keys:
            findings.append(
                Finding(
                    gate="manifest_unexpected_case",
                    severity="error",
                    package=pkg,
                    case=actual.case_id(),
                    message="unexpected case present in oracle report",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# Native-runner parsers
# ---------------------------------------------------------------------------


def _split_unit_suite_name(full_name: str, sep: str = "::") -> tuple[str, str, str]:
    """Split a runner-reported identifier into `(unit, suite, name)`."""
    if sep in full_name:
        parts = [p for p in full_name.split(sep) if p]
        if len(parts) == 1:
            return ("", "", parts[0])
        if len(parts) == 2:
            return ("", parts[0], parts[1])
        return (parts[0], "/".join(parts[1:-1]), parts[-1])
    return ("", "", full_name)


def _extract_marker_reason(lines: Sequence[str], prefix: str) -> str | None:
    needle = prefix.upper()
    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith(needle):
            return stripped[len(prefix) :].strip() or None
    return None


def _parse_cargo_failure_details(output: str) -> dict[str, tuple[str | None, list[str]]]:
    """Parse `failures:` detail blocks from `cargo test` output.

    Returns `{test_name: (reason, trace_lines)}`.
    """
    details: dict[str, tuple[str | None, list[str]]] = {}
    section_re = re.compile(r"^----\s+(.+?)\s+stdout\s+----$")
    current: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal current, buf
        if current is None:
            return
        reason: str | None = None
        trace: list[str] = []
        for raw in buf:
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("thread ") and " panicked at " in stripped:
                # Next line typically contains the panic message.
                continue
            if stripped.startswith("note: run with `RUST_BACKTRACE="):
                continue
            if stripped.startswith("note: test did not panic as expected"):
                reason = stripped
                continue
            if stripped.startswith("assertion ") or stripped.startswith("panicked"):
                reason = reason or stripped
                continue
            marker = _extract_marker_reason([stripped], "FABER_REFUSE_REASON:")
            if marker:
                reason = marker
                continue
            trace.append(stripped)
        if reason is None:
            for raw in buf:
                stripped = raw.strip()
                if stripped and not stripped.startswith(("thread ", "note: run with ")):
                    reason = stripped
                    break
        details[current] = (reason, trace)
        current = None
        buf = []

    for line in output.splitlines():
        match = section_re.match(line.strip())
        if match:
            flush()
            current = match.group(1)
            buf = []
            continue
        if current is not None:
            if line.strip() == "failures:":
                flush()
                continue
            buf.append(line)
    flush()
    return details


_CARGO_RUNNING_RE = re.compile(r"^running\s+(\d+)\s+tests?$")
_CARGO_TEST_START_RE = re.compile(r"^test\s+(.+?)\s+\.\.\.\s?(.*)$")
_CARGO_STATUS_TAIL_RE = re.compile(r"^(ok|FAILED|ignored(?:\s*,\s*(.*))?)$")


def parse_cargo_output(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    package: str = "",
) -> SuiteRecord:
    """Parse `cargo test` output (supports `--nocapture --test-threads=1`)."""
    del stderr  # cargo test reports suite execution on stdout
    failure_details = _parse_cargo_failure_details(stdout)
    discovered_total = 0
    saw_running = False
    cases: list[CaseRecord] = []

    pending_name: str | None = None
    pending_expected_fail = False
    pending_trace: list[str] = []

    def finalize_case(full_name: str, status_token: str, skip_reason: str | None, trace: list[str]) -> None:
        raw_name = full_name
        expected_failure = pending_expected_fail
        if raw_name.endswith(" - should panic"):
            raw_name = raw_name[: -len(" - should panic")].strip()
            expected_failure = True

        detail_reason, detail_trace = failure_details.get(
            full_name, failure_details.get(raw_name, (None, []))
        )
        merged_trace = tuple(line for line in trace if line) if trace else tuple(detail_trace)

        refuse_reason = _extract_marker_reason(merged_trace, "FABER_REFUSE_REASON:")
        trace_clean = tuple(
            line for line in merged_trace
            if not line.strip().upper().startswith(("FABER_REFUSE_REASON:", "FABER_SKIP_REASON:"))
        )
        reason: str | None = skip_reason
        if status_token == "ignored" and reason is None:
            reason = _extract_marker_reason(merged_trace, "FABER_SKIP_REASON:")
        if status_token == "FAILED":
            reason = refuse_reason or detail_reason
            if expected_failure and reason is None:
                reason = "unexpected pass on should_panic"

        if status_token == "FAILED" and refuse_reason is not None:
            verdict = "refused"
        elif expected_failure and status_token == "ok":
            # Rust `#[should_panic]` prints `ok` when the body panicked as expected.
            verdict = "passed"
        elif expected_failure and status_token == "FAILED":
            # Rust `#[should_panic]` prints `FAILED` when the body unexpectedly passed.
            verdict = "failed"
        else:
            verdict = normalize_verdict(status_token)

        unit, suite, name = _split_unit_suite_name(raw_name, "::")
        cases.append(
            CaseRecord(
                unit=unit,
                suite=suite,
                name=name,
                verdict=verdict,
                reason=reason,
                stdout_trace=trace_clean,
            )
        )

    for line in stdout.splitlines():
        if pending_name is not None:
            tail_match = _CARGO_STATUS_TAIL_RE.match(line.strip())
            if tail_match:
                status_token = tail_match.group(1).split(",", 1)[0].strip()
                skip_reason = (tail_match.group(2) or "").strip() or None
                finalize_case(pending_name, status_token, skip_reason, pending_trace)
                pending_name = None
                pending_expected_fail = False
                pending_trace = []
            else:
                if line.strip():
                    pending_trace.append(line)
            continue

        running_match = _CARGO_RUNNING_RE.match(line.strip())
        if running_match:
            saw_running = True
            discovered_total += int(running_match.group(1))
            continue

        if line.strip() == "failures:":
            # Stop collecting test start lines inside failure detail blocks.
            break

        start_match = _CARGO_TEST_START_RE.match(line)
        if start_match:
            name_part = start_match.group(1).strip()
            rest = start_match.group(2)
            tail_match = _CARGO_STATUS_TAIL_RE.match(rest.strip())
            if tail_match:
                status_token = tail_match.group(1).split(",", 1)[0].strip()
                skip_reason = (tail_match.group(2) or "").strip() or None
                finalize_case(name_part, status_token, skip_reason, [])
            else:
                pending_name = name_part
                pending_expected_fail = name_part.endswith(" - should panic")
                pending_trace = [rest] if rest else []

    if pending_name is not None:
        finalize_case(pending_name, "FAILED", None, pending_trace)

    discovered = discovered_total if saw_running else len(cases)
    return make_suite(
        package=package,
        source="cargo",
        exit_code=exit_code,
        cases=cases,
        discovered_count=discovered,
    )


_UNITTEST_RESULT_RE = re.compile(
    r"^(?P<name>\S+)\s+\((?P<qual>[^)]+)\)\s+\.\.\.\s+"
    r"(?P<status>ok|FAIL|ERROR|expected failure|unexpected success|skipped(?:\s+['\"](?P<reason>.*)['\"])?)$"
)
_UNITTEST_DOC_HEAD_RE = re.compile(r"^(?P<name>\S+)\s+\((?P<qual>[^)]+)\)$")
_UNITTEST_DOC_TAIL_RE = re.compile(
    r"^(?P<doc>.+?)\s+\.\.\.\s+"
    r"(?P<status>ok|FAIL|ERROR|expected failure|unexpected success|skipped(?:\s+['\"](?P<reason>.*)['\"])?)$"
)
_UNITTEST_HEADER_RE = re.compile(r"^(FAIL|ERROR):\s+(\S+)\s+\(([^)]+)\)$")
_UNITTEST_RAN_RE = re.compile(r"^Ran\s+(\d+)\s+tests?\s+in\s+")
_UNITTEST_TRACE_BEGIN_RE = re.compile(r"^FABER_CASE_BEGIN:\s*(.+)$")
_UNITTEST_TRACE_END_RE = re.compile(r"^FABER_CASE_END:\s*(.+)$")


def _parse_unittest_trace_frames(stdout: str) -> dict[str, tuple[str, ...]]:
    """Parse optional framed stdout traces from Python `unittest` runs."""
    frames: dict[str, list[str]] = {}
    current: str | None = None
    for line in stdout.splitlines():
        begin = _UNITTEST_TRACE_BEGIN_RE.match(line)
        if begin:
            current = begin.group(1).strip()
            frames.setdefault(current, [])
            continue
        end = _UNITTEST_TRACE_END_RE.match(line)
        if end:
            current = None
            continue
        if current is not None:
            frames[current].append(line)
    return {k: tuple(v) for k, v in frames.items()}


def _parse_unittest_failure_reasons(stderr: str) -> dict[str, str]:
    reasons: dict[str, str] = {}
    lines = stderr.splitlines()
    idx = 0
    while idx < len(lines):
        header = _UNITTEST_HEADER_RE.match(lines[idx].strip())
        if not header:
            idx += 1
            continue
        case_key = f"{header.group(3)}::{header.group(2)}"
        idx += 1
        if idx < len(lines) and set(lines[idx].strip()) == {"-"}:
            idx += 1
        block: list[str] = []
        while idx < len(lines):
            stripped = lines[idx].strip()
            if stripped.startswith(("====", "----")) and len(set(stripped)) == 1:
                break
            if stripped.startswith("Ran ") and " in " in stripped:
                break
            if stripped:
                block.append(stripped)
            idx += 1
        if block:
            reasons[case_key] = block[-1]
    return reasons


def parse_unittest_output(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    package: str = "",
) -> SuiteRecord:
    """Parse `python3 -m unittest discover -v` output."""
    failure_reasons = _parse_unittest_failure_reasons(stderr)
    framed_traces = _parse_unittest_trace_frames(stdout)
    raw_stdout_lines = tuple(line for line in stdout.splitlines() if line.strip())

    discovered = 0
    saw_ran = False
    cases: list[CaseRecord] = []
    pending_head: tuple[str, str] | None = None

    def append_case(
        method_name: str,
        qual: str,
        raw_status: str,
        skip_reason: str | None,
        doc: str | None,
    ) -> None:
        status_key = "skipped" if raw_status.startswith("skipped") else raw_status
        verdict = normalize_verdict(status_key)

        key = f"{qual}::{method_name}"
        reason: str | None = None
        if verdict == "skipped":
            reason = (skip_reason or "").strip() or None
        elif verdict == "failed":
            if status_key == "unexpected success":
                reason = failure_reasons.get(
                    key, "unexpected success on expectedFailure"
                )
            else:
                reason = failure_reasons.get(key)

        trace = framed_traces.get(key) or framed_traces.get(method_name) or ()
        if not trace and doc and doc in framed_traces:
            trace = framed_traces[doc]
        if not trace and reason and reason.startswith("FABER_REFUSE_REASON:"):
            verdict = "refused"
            reason = reason[len("FABER_REFUSE_REASON:") :].strip() or None

        parts = qual.split(".")
        # Python 3.11+ appends `.<method_name>` to the qualified test identifier.
        if len(parts) >= 3 and parts[-1] == method_name:
            parts = parts[:-1]
        if len(parts) >= 2:
            unit = ".".join(parts[:-1])
            suite = parts[-1]
        else:
            unit = ""
            suite = qual

        cases.append(
            CaseRecord(
                unit=unit,
                suite=suite,
                name=doc or method_name,
                verdict=verdict,
                reason=reason,
                stdout_trace=trace,
            )
        )

    for line in stderr.splitlines():
        stripped = line.strip()
        ran_match = _UNITTEST_RAN_RE.match(stripped)
        if ran_match:
            saw_ran = True
            discovered = int(ran_match.group(1))
            pending_head = None
            continue

        if stripped.startswith("====") and set(stripped) == {"="}:
            break

        result_match = _UNITTEST_RESULT_RE.match(stripped)
        if result_match:
            append_case(
                result_match.group("name"),
                result_match.group("qual"),
                result_match.group("status"),
                result_match.group("reason"),
                None,
            )
            pending_head = None
            continue

        if pending_head is not None:
            tail_match = _UNITTEST_DOC_TAIL_RE.match(stripped)
            if tail_match:
                append_case(
                    pending_head[0],
                    pending_head[1],
                    tail_match.group("status"),
                    tail_match.group("reason"),
                    tail_match.group("doc").strip(),
                )
                pending_head = None
                continue

        doc_head = _UNITTEST_DOC_HEAD_RE.match(stripped)
        if doc_head:
            pending_head = (doc_head.group("name"), doc_head.group("qual"))
            continue

    # If stdout was unframed and there is exactly one test case, attach it directly.
    if not framed_traces and raw_stdout_lines and len(cases) == 1:
        only = cases[0]
        cases[0] = dataclasses.replace(only, stdout_trace=raw_stdout_lines)

    return make_suite(
        package=package,
        source="unittest",
        exit_code=exit_code,
        cases=cases,
        discovered_count=discovered if saw_ran else len(cases),
    )


_GO_FILE_PREFIX_RE = re.compile(r"^\s*\S+\.go:\d+:\s*")
_GO_FRAMING_RE = re.compile(r"^\s*(?:=== (?:RUN|PAUSE|CONT)|--- (?:PASS|FAIL|SKIP):)\s+")


def parse_go_test_json(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    package: str = "",
) -> SuiteRecord:
    """Parse `go test -json ./...` NDJSON output."""
    del stderr
    test_outputs: dict[tuple[str, str], list[str]] = {}
    test_verdicts: dict[tuple[str, str], str] = {}
    test_elapsed_ms: dict[tuple[str, str], int] = {}
    test_order: list[tuple[str, str]] = []

    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        event = json.loads(stripped)
        test_name = event.get("Test")
        if not test_name:
            continue
        pkg_name = str(event.get("Package", ""))
        key = (pkg_name, str(test_name))
        if key not in test_outputs:
            test_outputs[key] = []
            test_order.append(key)
        action = str(event.get("Action", ""))
        if action == "output":
            out = str(event.get("Output", ""))
            for sub in out.splitlines():
                if _GO_FRAMING_RE.match(sub):
                    continue
                test_outputs[key].append(sub)
        elif action in ("pass", "fail", "skip"):
            test_verdicts[key] = normalize_verdict(action)
            elapsed = event.get("Elapsed")
            if isinstance(elapsed, (int, float)):
                test_elapsed_ms[key] = int(round(elapsed * 1000))

    # Exclude parent container tests that only host subtests.
    all_keys = set(test_order)
    parent_keys: set[tuple[str, str]] = set()
    for pkg_name, test_name in all_keys:
        segments = test_name.split("/")
        for idx in range(1, len(segments)):
            ancestor = (pkg_name, "/".join(segments[:idx]))
            if ancestor in all_keys:
                parent_keys.add(ancestor)

    cases: list[CaseRecord] = []
    for key in test_order:
        if key in parent_keys:
            continue
        pkg_name, full_test = key
        verdict = test_verdicts.get(key)
        if verdict is None:
            continue
        raw_lines = test_outputs.get(key, [])
        stdout_lines: list[str] = []
        log_lines: list[str] = []
        for line in raw_lines:
            if not line.strip():
                continue
            if _GO_FILE_PREFIX_RE.match(line):
                cleaned = _GO_FILE_PREFIX_RE.sub("", line).rstrip()
                if cleaned:
                    log_lines.append(cleaned)
            else:
                stdout_lines.append(line.rstrip())

        all_lines = stdout_lines + log_lines
        refuse_reason = _extract_marker_reason(all_lines, "FABER_REFUSE_REASON:")
        xfail_marker = any(line.strip() == "FABER_EXPECT_FAILURE" for line in all_lines)
        trace_lines = tuple(
            line
            for line in stdout_lines
            if not line.strip().upper().startswith("FABER_REFUSE_REASON:")
            and line.strip() != "FABER_EXPECT_FAILURE"
        )
        clean_log_lines = [
            line
            for line in log_lines
            if not line.strip().upper().startswith("FABER_REFUSE_REASON:")
            and line.strip() != "FABER_EXPECT_FAILURE"
        ]

        reason: str | None = None
        if refuse_reason is not None:
            verdict = "refused"
            reason = refuse_reason
        elif xfail_marker:
            verdict = normalize_verdict(verdict, expected_failure=True)
            if verdict == "failed":
                reason = "unexpected pass on erratur"
        elif verdict == "skipped":
            reason = " ".join(clean_log_lines or trace_lines).strip() or None
        elif verdict == "failed":
            if clean_log_lines:
                reason = clean_log_lines[-1].strip()
            elif trace_lines:
                reason = trace_lines[-1].strip()

        if "/" in full_test:
            parts = full_test.split("/")
            suite = "/".join(parts[:-1])
            name = parts[-1]
        else:
            suite = ""
            name = full_test

        cases.append(
            CaseRecord(
                unit=pkg_name,
                suite=suite,
                name=name,
                verdict=verdict,
                reason=reason,
                stdout_trace=trace_lines if verdict != "skipped" else (),
                duration_ms=test_elapsed_ms.get(key, 0),
            )
        )

    return make_suite(
        package=package,
        source="go",
        exit_code=exit_code,
        cases=cases,
        discovered_count=len(cases),
    )


_TAP_SUBTEST_RE = re.compile(r"^(?P<indent>\s*)#\s+Subtest:\s*(?P<name>.+)$")
_TAP_POINT_RE = re.compile(
    r"^(?P<indent>\s*)(?P<ok>ok|not ok)\s+\d+(?:\s*-\s*(?P<name>.*?))?"
    r"(?:\s+#\s*(?P<directive>SKIP|TODO)(?:\s+(?P<dreason>.*))?)?$"
)
_TAP_SUMMARY_COMMENT_RE = re.compile(
    r"^#\s+(?:tests|suites|pass|fail|cancelled|skipped|todo|duration_ms)\s+(\d+(?:\.\d+)?)$"
)
_TAP_PLAN_RE = re.compile(r"^(\s*)1\.\.(\d+)$")


def parse_node_test_tap(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    package: str = "",
) -> SuiteRecord:
    """Parse `node --test --test-reporter=tap` output."""
    del stderr
    lines = stdout.splitlines()
    cases: list[CaseRecord] = []
    suite_stack: list[tuple[int, str]] = []
    reported_tests_count: int | None = None
    saw_plan_zero = False
    pending_trace: list[str] = []

    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        idx += 1

        if not stripped or stripped.startswith("TAP version"):
            continue

        summary_match = _TAP_SUMMARY_COMMENT_RE.match(stripped)
        if summary_match:
            if stripped.startswith("# tests "):
                reported_tests_count = int(float(summary_match.group(1)))
            continue

        subtest_match = _TAP_SUBTEST_RE.match(raw)
        if subtest_match:
            indent = len(subtest_match.group("indent"))
            sub_name = subtest_match.group("name").strip()
            while suite_stack and suite_stack[-1][0] >= indent:
                suite_stack.pop()
            suite_stack.append((indent, sub_name))
            pending_trace = []
            continue

        plan_match = _TAP_PLAN_RE.match(raw)
        if plan_match:
            indent = len(plan_match.group(1))
            count = int(plan_match.group(2))
            if indent == 0 and count == 0:
                saw_plan_zero = True
            continue

        point_match = _TAP_POINT_RE.match(raw)
        if point_match:
            indent = len(point_match.group("indent"))
            ok_token = point_match.group("ok")
            name = (point_match.group("name") or "").strip()
            directive = point_match.group("directive")
            dreason = (point_match.group("dreason") or "").strip() or None

            # Consume optional YAML diagnostic block (`  ---` ... `  ...`).
            yaml_fields: dict[str, str] = {}
            if idx < len(lines) and lines[idx].strip() == "---":
                idx += 1
                while idx < len(lines) and lines[idx].strip() != "...":
                    kv = lines[idx].strip()
                    if ":" in kv:
                        k, v = kv.split(":", 1)
                        yaml_fields[k.strip()] = v.strip().strip("'\"")
                    idx += 1
                if idx < len(lines) and lines[idx].strip() == "...":
                    idx += 1

            # Pop current subtest header if it matches this test point.
            while suite_stack and suite_stack[-1][0] > indent:
                suite_stack.pop()
            if suite_stack and suite_stack[-1][0] == indent and suite_stack[-1][1] == name:
                suite_stack.pop()

            # Skip suite aggregation points (`type: 'suite'`).
            if yaml_fields.get("type") == "suite":
                pending_trace = []
                continue

            suite_path = "/".join(item[1] for item in suite_stack)
            duration_ms = 0
            if "duration_ms" in yaml_fields:
                try:
                    duration_ms = int(round(float(yaml_fields["duration_ms"])))
                except ValueError:
                    duration_ms = 0

            trace_lines = tuple(
                line for line in pending_trace
                if not line.strip().upper().startswith("FABER_REFUSE_REASON:")
            )
            refuse_reason = _extract_marker_reason(pending_trace, "FABER_REFUSE_REASON:")
            reason: str | None = None
            if refuse_reason is not None:
                verdict = "refused"
                reason = refuse_reason
            elif directive in ("SKIP", "TODO"):
                verdict = "skipped"
                reason = dreason
            else:
                verdict = normalize_verdict("passed" if ok_token == "ok" else "failed")
                if verdict == "failed":
                    reason = (
                        yaml_fields.get("error")
                        or yaml_fields.get("message")
                        or yaml_fields.get("failureType")
                    )

            cases.append(
                CaseRecord(
                    unit="",
                    suite=suite_path,
                    name=name,
                    verdict=verdict,
                    reason=reason,
                    stdout_trace=trace_lines,
                    duration_ms=duration_ms,
                )
            )
            pending_trace = []
            continue

        # Capture non-TAP diagnostic lines (e.g. `# stdout: ...` or bare prints) as trace.
        if stripped.startswith("# "):
            pending_trace.append(stripped[2:])
        elif not stripped.startswith("#"):
            pending_trace.append(stripped)

    discovered = len(cases)
    if saw_plan_zero and discovered == 0:
        discovered = 0
    elif reported_tests_count is not None and reported_tests_count == 0:
        discovered = 0

    return make_suite(
        package=package,
        source="node",
        exit_code=exit_code,
        cases=cases,
        discovered_count=discovered,
    )


_SWIFT_SUITE_START_RE = re.compile(
    r'^(?:[◇\s]*)Suite\s+(?:"(?P<qname>[^"]+)"|(?P<name>\S+))\s+started\.$'
)
_SWIFT_SUITE_END_RE = re.compile(
    r'^(?:[✔✘✓✗\s]*)Suite\s+(?:"(?P<qname>[^"]+)"|(?P<name>\S+))\s+(?:passed|failed)\b'
)
_SWIFT_TEST_START_RE = re.compile(
    r'^(?:[◇\s]*)Test\s+(?:"(?P<qname>[^"]+)"|(?P<name>\S+))\s+started\.$'
)
_SWIFT_TEST_RESULT_RE = re.compile(
    r'^(?:[✔✘➜✓✗\-\>\s]*)Test\s+(?:"(?P<qname>[^"]+)"|(?P<name>\S+))\s+'
    r'(?P<status>passed|failed|skipped)(?:[:.]?\s*(?P<tail>.*))?$'
)
_SWIFT_ISSUE_RE = re.compile(
    r'^(?:[✘✗\s]*)Test\s+(?:"(?P<qname>[^"]+)"|(?P<name>\S+))\s+'
    r'recorded\s+(?:an\s+issue|a\s+known\s+issue)\s+(?:at\s+[^:]+:\s*)?(?P<msg>.+)$'
)
_SWIFT_RUN_ZERO_RE = re.compile(r"Test run with\s+(\d+)\s+tests?\b")
_SWIFT_NOISE_RE = re.compile(
    r"^(?:Building for |Build complete!|Compiling |Linking |Test Suite |Test Case |"
    r"Executed \d+ tests?|Test run with |\[\d+/\d+\]|Planning build)"
)


def parse_swift_test_output(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    package: str = "",
) -> SuiteRecord:
    """Parse Swift Testing (`swift test`) output."""
    combined = "\n".join(part for part in (stdout, stderr) if part)
    suite_stack: list[str] = []
    cases: list[CaseRecord] = []
    active_test: str | None = None
    active_trace: list[str] = []
    issue_messages: dict[str, str] = {}
    reported_total: int | None = None

    for raw in combined.splitlines():
        line = raw.strip()
        if not line:
            continue

        zero_match = _SWIFT_RUN_ZERO_RE.search(line)
        if zero_match:
            reported_total = int(zero_match.group(1))
            continue

        if _SWIFT_NOISE_RE.match(line):
            continue

        suite_start = _SWIFT_SUITE_START_RE.match(line)
        if suite_start:
            suite_stack.append(suite_start.group("qname") or suite_start.group("name"))
            continue

        suite_end = _SWIFT_SUITE_END_RE.match(line)
        if suite_end:
            sname = suite_end.group("qname") or suite_end.group("name")
            if suite_stack and suite_stack[-1] == sname:
                suite_stack.pop()
            continue

        test_start = _SWIFT_TEST_START_RE.match(line)
        if test_start:
            active_test = test_start.group("qname") or test_start.group("name")
            active_trace = []
            continue

        issue_match = _SWIFT_ISSUE_RE.match(line)
        if issue_match:
            tname = issue_match.group("qname") or issue_match.group("name")
            issue_messages[tname] = issue_match.group("msg").strip()
            continue

        result_match = _SWIFT_TEST_RESULT_RE.match(line)
        if result_match:
            tname = result_match.group("qname") or result_match.group("name")
            raw_status = result_match.group("status")
            tail = (result_match.group("tail") or "").strip().rstrip(".")
            verdict = normalize_verdict(raw_status)

            refuse_reason = _extract_marker_reason(active_trace, "FABER_REFUSE_REASON:")
            trace_clean = tuple(
                item for item in active_trace
                if not item.strip().upper().startswith("FABER_REFUSE_REASON:")
            )

            reason: str | None = None
            if refuse_reason is not None:
                verdict = "refused"
                reason = refuse_reason
            elif verdict == "skipped":
                cleaned = tail.strip('"').strip()
                reason = cleaned or None
            elif verdict == "failed":
                reason = issue_messages.get(tname) or (
                    None if tail.startswith("after ") else (tail or None)
                )

            cases.append(
                CaseRecord(
                    unit="",
                    suite="/".join(suite_stack),
                    name=tname,
                    verdict=verdict,
                    reason=reason,
                    stdout_trace=trace_clean if active_test == tname else (),
                )
            )
            if active_test == tname:
                active_test = None
                active_trace = []
            continue

        if active_test is not None:
            active_trace.append(line)

    discovered = len(cases)
    if reported_total == 0 and discovered == 0:
        discovered = 0

    return make_suite(
        package=package,
        source="swift",
        exit_code=exit_code,
        cases=cases,
        discovered_count=discovered,
    )


def parse_c_refusal(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    package: str = "",
) -> SuiteRecord:
    """Explicit named refusal record for the C target in v1."""
    del stdout
    reason = stderr.strip() or C_TARGET_REFUSAL
    return make_suite(
        package=package,
        source="c",
        exit_code=exit_code if exit_code != 0 else 1,
        cases=(),
        discovered_count=0,
        success=False,
        emit_refused=True,
        refusal_reason=reason,
    )


RunnerParser = Callable[..., SuiteRecord]

NATIVE_PARSERS: dict[str, RunnerParser] = {
    "rust": parse_cargo_output,
    "python": parse_unittest_output,
    "go": parse_go_test_json,
    "ts": parse_node_test_tap,
    "swift": parse_swift_test_output,
    "c": parse_c_refusal,
}


def parse_native_output(
    target: str,
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    package: str = "",
) -> SuiteRecord:
    canonical = normalize_target(target)
    return NATIVE_PARSERS[canonical](stdout, stderr, exit_code, package=package)


# ---------------------------------------------------------------------------
# Strict parity comparator
# ---------------------------------------------------------------------------


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _refusal_kind(text: str | None) -> str | None:
    if not text:
        return None
    low = text.lower()
    for kind, tokens in REFUSAL_KEYWORDS:
        if any(tok in low for tok in tokens):
            return kind
    return None


def _is_refusal_case(case: CaseRecord) -> bool:
    if case.classification == "refuse":
        return True
    return case.verdict in ("failed", "refused") and _refusal_kind(case.reason) is not None


def _normalize_reason_core(reason: str) -> str:
    return FABER_REASON_PREFIX_RE.sub("", reason.strip()).strip().lower()


def _match_cases(
    oracle_cases: Sequence[CaseRecord],
    candidate_cases: Sequence[CaseRecord],
) -> tuple[dict[int, int], list[int], list[int]]:
    """Deterministically pair oracle cases to candidate cases.

    Returns `(oracle_idx -> candidate_idx, unmatched_oracle_idxs, unmatched_candidate_idxs)`.
    Only accepts unambiguous matches.
    """
    matched: dict[int, int] = {}
    used_cand: set[int] = set()

    def build_index(
        indices: Sequence[int],
        cases: Sequence[CaseRecord],
        key_fn: Callable[[CaseRecord], str],
    ) -> dict[str, list[int]]:
        index: dict[str, list[int]] = {}
        for i in indices:
            k = key_fn(cases[i])
            if not k:
                continue
            index.setdefault(k, []).append(i)
        return index

    tiers: tuple[Callable[[CaseRecord], str], ...] = (
        lambda c: f"{c.unit}|{c.suite}|{c.name}",
        lambda c: f"{c.suite}|{c.name}",
        lambda c: c.name,
        lambda c: _slugify(f"{c.unit} {c.suite} {c.name}"),
        lambda c: _slugify(f"{c.suite} {c.name}"),
        lambda c: _slugify(c.name),
    )

    for key_fn in tiers:
        rem_oracle = [i for i in range(len(oracle_cases)) if i not in matched]
        rem_cand = [j for j in range(len(candidate_cases)) if j not in used_cand]
        if not rem_oracle or not rem_cand:
            break
        o_idx = build_index(rem_oracle, oracle_cases, key_fn)
        c_idx = build_index(rem_cand, candidate_cases, key_fn)
        for key, o_list in o_idx.items():
            c_list = c_idx.get(key)
            if c_list and len(o_list) == 1 and len(c_list) == 1:
                matched[o_list[0]] = c_list[0]
                used_cand.add(c_list[0])

    unmatched_oracle = [i for i in range(len(oracle_cases)) if i not in matched]
    unmatched_cand = [j for j in range(len(candidate_cases)) if j not in used_cand]
    return matched, unmatched_oracle, unmatched_cand


def compare_suites(
    oracle: SuiteRecord,
    candidate: SuiteRecord,
) -> list[Finding]:
    """Enforce all #830 parity gates between oracle and native runner suites."""
    findings: list[Finding] = []
    pkg = oracle.package or candidate.package

    oracle_refusals = [c for c in oracle.cases if _is_refusal_case(c)]
    all_oracle_refusals = bool(oracle_refusals) and len(oracle_refusals) == len(oracle.cases)

    # Gate: emit-time refusal handling (e.g. refusal-flaky, refusal-bench, or C target).
    if candidate.emit_refused:
        reason = (candidate.refusal_reason or "").strip()
        if not reason:
            findings.append(
                Finding(
                    gate="empty_reason",
                    severity="error",
                    package=pkg,
                    case=None,
                    message="emit-time refusal must provide a non-empty refusal reason",
                )
            )
            return findings
        if all_oracle_refusals:
            for o_case in oracle_refusals:
                exp_kind = _refusal_kind(o_case.reason)
                act_kind = _refusal_kind(reason)
                if exp_kind is not None and act_kind != exp_kind:
                    findings.append(
                        Finding(
                            gate="reason_mismatch",
                            severity="error",
                            package=pkg,
                            case=o_case.case_id(),
                            message=(
                                f"emit-time refusal reason {reason!r} does not name "
                                f"expected refusal {exp_kind!r}"
                            ),
                        )
                    )
            if oracle.exit_code == 0 or candidate.exit_code == 0:
                findings.append(
                    Finding(
                        gate="exit_status",
                        severity="error",
                        package=pkg,
                        case=None,
                        message=(
                            f"refusal exit mismatch: oracle={oracle.exit_code}, "
                            f"candidate={candidate.exit_code}"
                        ),
                    )
                )
            return findings
        findings.append(
            Finding(
                gate="unexpected_emit_refusal",
                severity="error",
                package=pkg,
                case=None,
                message=f"native runner refused package unexpectedly: {reason}",
            )
        )
        return findings

    # Gate: zero-discovery and under-discovery fail parity even on exit 0.
    if oracle.discovered_count > 0 and candidate.discovered_count == 0:
        findings.append(
            Finding(
                gate="zero_discovery",
                severity="error",
                package=pkg,
                case=None,
                message=(
                    f"native runner ({candidate.source}) discovered 0 cases "
                    f"(oracle discovered {oracle.discovered_count}; "
                    f"candidate exit={candidate.exit_code})"
                ),
            )
        )
    elif candidate.discovered_count < oracle.discovered_count:
        findings.append(
            Finding(
                gate="under_discovery",
                severity="error",
                package=pkg,
                case=None,
                message=(
                    f"native runner ({candidate.source}) discovered "
                    f"{candidate.discovered_count} cases, fewer than oracle "
                    f"{oracle.discovered_count} (candidate exit={candidate.exit_code})"
                ),
            )
        )

    # Gate: exit status parity.
    if candidate.exit_code != oracle.exit_code:
        findings.append(
            Finding(
                gate="exit_status",
                severity="error",
                package=pkg,
                case=None,
                message=(
                    f"exit code mismatch: oracle={oracle.exit_code}, "
                    f"candidate={candidate.exit_code}"
                ),
            )
        )

    # Gate: per-case matching, verdict, reason, and trace comparison.
    matched, unmatched_oracle, unmatched_cand = _match_cases(oracle.cases, candidate.cases)

    for oi in unmatched_oracle:
        o_case = oracle.cases[oi]
        findings.append(
            Finding(
                gate="missing_case",
                severity="error",
                package=pkg,
                case=o_case.case_id(),
                message=(
                    f"oracle case ({o_case.verdict}) missing from {candidate.source} report"
                ),
            )
        )

    for cj in unmatched_cand:
        c_case = candidate.cases[cj]
        findings.append(
            Finding(
                gate="unexpected_case",
                severity="error",
                package=pkg,
                case=c_case.case_id(),
                message=(
                    f"unexpected {candidate.source} case ({c_case.verdict}) not in oracle"
                ),
            )
        )

    refused_reconciled = 0
    for oi, cj in matched.items():
        o_case = oracle.cases[oi]
        c_case = candidate.cases[cj]
        is_refuse = _is_refusal_case(o_case)

        if is_refuse:
            if c_case.verdict not in ("failed", "refused"):
                findings.append(
                    Finding(
                        gate="verdict_mismatch",
                        severity="error",
                        package=pkg,
                        case=o_case.case_id(),
                        message=(
                            f"refusal case must remain 'failed' or 'refused', "
                            f"got '{c_case.verdict}'"
                        ),
                    )
                )
            elif c_case.verdict == "refused" and o_case.verdict == "failed":
                refused_reconciled += 1
        elif c_case.verdict != o_case.verdict:
            findings.append(
                Finding(
                    gate="verdict_mismatch",
                    severity="error",
                    package=pkg,
                    case=o_case.case_id(),
                    message=(
                        f"verdict mismatch: oracle='{o_case.verdict}', "
                        f"{candidate.source}='{c_case.verdict}'"
                    ),
                )
            )

        # Reason checks: skip, blocked, refused, and refusal cases require non-empty reason.
        if c_case.verdict in ("skipped", "blocked", "refused") or is_refuse:
            c_reason = (c_case.reason or "").strip()
            if not c_reason:
                findings.append(
                    Finding(
                        gate="empty_reason",
                        severity="error",
                        package=pkg,
                        case=o_case.case_id(),
                        message=(
                            f"{c_case.verdict} case is missing a non-empty reason"
                        ),
                    )
                )
            elif is_refuse:
                exp_kind = _refusal_kind(o_case.reason)
                act_kind = _refusal_kind(c_reason)
                if exp_kind is not None and act_kind != exp_kind:
                    findings.append(
                        Finding(
                            gate="reason_mismatch",
                            severity="error",
                            package=pkg,
                            case=o_case.case_id(),
                            message=(
                                f"refusal reason {c_reason!r} does not name "
                                f"expected refusal {exp_kind!r}"
                            ),
                        )
                    )
            elif o_case.verdict in ("skipped", "blocked") and o_case.reason:
                exp_core = _normalize_reason_core(o_case.reason)
                act_core = _normalize_reason_core(c_reason)
                if exp_core and exp_core not in act_core:
                    findings.append(
                        Finding(
                            gate="reason_mismatch",
                            severity="error",
                            package=pkg,
                            case=o_case.case_id(),
                            message=(
                                f"reason mismatch: expected {o_case.reason!r}, got {c_reason!r}"
                            ),
                        )
                    )

        # Trace checks: exact order and count equality when oracle records traces.
        if o_case.stdout_trace:
            if c_case.stdout_trace != o_case.stdout_trace:
                findings.append(
                    Finding(
                        gate="trace_mismatch",
                        severity="error",
                        package=pkg,
                        case=o_case.case_id(),
                        message=(
                            f"stdout trace mismatch: expected {list(o_case.stdout_trace)!r}, "
                            f"got {list(c_case.stdout_trace)!r}"
                        ),
                    )
                )

    # Gate: aggregate counts match (reconciling oracle failed-refusal with candidate refused).
    expected_counts = dict(oracle.counts)
    expected_counts["failed"] -= refused_reconciled
    expected_counts["refused"] += refused_reconciled
    for key in VERDICTS:
        if candidate.counts[key] != expected_counts[key]:
            findings.append(
                Finding(
                    gate="counts_mismatch",
                    severity="error",
                    package=pkg,
                    case=None,
                    message=(
                        f"count '{key}' mismatch: expected {expected_counts[key]}, "
                        f"got {candidate.counts[key]}"
                    ),
                )
            )

    return findings


# ---------------------------------------------------------------------------
# End-to-end emit + native runner execution
# ---------------------------------------------------------------------------


def _parse_emit_refusal_message(stderr: str, stdout: str) -> str | None:
    """Extract a named refusal message from `faber build --with-tests` output.

    Requires either a structured JSON refusal payload (`refusal` field or
    `status == "refused"`) or an explicit refusal marker on a line — bare
    substrings like "flaky"/"bench" inside a fixture path must never turn a
    crash into an accepted refusal.
    """
    text = (stderr + "\n" + stdout).strip()
    if not text:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if obj.get("refusal") or obj.get("status") == "refused":
                    return str(obj.get("reason") or obj.get("message") or obj.get("refusal"))
    explicit_markers = (
        "refused:",
        "refusal:",
        "rejected:",
        "is rejected",
        "is refused",
        "unsupported:",
        "not supported",
        "faber: fragilis",
        "faber: metior",
    )
    for line in text.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if any(marker in low for marker in explicit_markers):
            return stripped
    return None


def run_package_parity(
    manifest_pkg: ManifestPackage,
    *,
    target: str,
    faber_bin: str = "faber",
    timeout: int = 120,
    host_os: str | None = None,
) -> tuple[SuiteRecord, SuiteRecord, list[Finding]]:
    """Run isolated oracle + emit + native runner parity for one fixture package."""
    canonical = normalize_target(target)
    oracle = collect_oracle(
        manifest_pkg.path,
        package_name=manifest_pkg.name,
        faber_bin=faber_bin,
        manifest_pkg=manifest_pkg,
        timeout=timeout,
    )
    findings = validate_oracle_against_manifest(
        oracle,
        manifest_pkg,
        host_os=host_os,
    )

    if canonical == "c":
        candidate = parse_c_refusal("", C_TARGET_REFUSAL, 1, package=manifest_pkg.name)
        findings.extend(compare_suites(oracle, candidate))
        return oracle, candidate, findings

    with tempfile.TemporaryDirectory(prefix=f"faber-parity-{manifest_pkg.name}-{canonical}-") as tmp:
        out_dir = Path(tmp) / "out"
        emit_cmd = [
            faber_bin,
            "build",
            "--target",
            canonical,
            "--with-tests",
            "--out-dir",
            str(out_dir),
            str(manifest_pkg.path),
        ]
        emit_proc = subprocess.run(
            emit_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if emit_proc.returncode != 0:
            refusal_msg = _parse_emit_refusal_message(emit_proc.stderr, emit_proc.stdout)
            if refusal_msg is not None:
                candidate = make_suite(
                    package=manifest_pkg.name,
                    source=canonical,
                    exit_code=emit_proc.returncode,
                    cases=(),
                    discovered_count=0,
                    success=False,
                    emit_refused=True,
                    refusal_reason=refusal_msg,
                )
            else:
                candidate = make_suite(
                    package=manifest_pkg.name,
                    source=canonical,
                    exit_code=emit_proc.returncode,
                    cases=(),
                    discovered_count=0,
                    success=False,
                    raw_error=emit_proc.stderr.strip() or emit_proc.stdout.strip(),
                )
            findings.extend(compare_suites(oracle, candidate))
            return oracle, candidate, findings

        runner_cmd = list(NATIVE_RUNNER_COMMANDS[canonical])
        runner_proc = subprocess.run(
            runner_cmd,
            cwd=out_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        candidate = parse_native_output(
            canonical,
            runner_proc.stdout,
            runner_proc.stderr,
            runner_proc.returncode,
            package=manifest_pkg.name,
        )
        findings.extend(compare_suites(oracle, candidate))
        return oracle, candidate, findings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _select_packages(
    manifest_path: Path, selected: Sequence[str]
) -> list[ManifestPackage]:
    packages = load_manifest(manifest_path)
    if not selected:
        return packages
    wanted = set(selected)
    chosen = [pkg for pkg in packages if pkg.name in wanted]
    missing = wanted - {pkg.name for pkg in chosen}
    if missing:
        raise SystemExit(
            f"unknown package(s) in {manifest_path}: {', '.join(sorted(missing))}"
        )
    return chosen


def _print_findings(findings: Sequence[Finding]) -> None:
    for item in findings:
        loc = f" [{item.case}]" if item.case else ""
        print(f"  FAIL ({item.gate}){loc}: {item.message}", file=sys.stderr)


def cmd_oracle(args: argparse.Namespace) -> int:
    packages = _select_packages(Path(args.manifest), args.package)
    host_os = resolve_host_os(args.host_os)
    records: list[dict[str, Any]] = []
    all_findings: list[Finding] = []

    for pkg in packages:
        oracle = collect_oracle(
            pkg.path,
            package_name=pkg.name,
            faber_bin=args.faber,
            manifest_pkg=pkg,
        )
        findings = validate_oracle_against_manifest(oracle, pkg, host_os=host_os)
        all_findings.extend(findings)
        records.append(
            {
                "oracle": oracle.to_dict(),
                "findings": [f.to_dict() for f in findings],
            }
        )
        if not args.json:
            status = "ok" if not findings else "FAIL"
            print(
                f"{status:4s} {pkg.name:22s} "
                f"exit={oracle.exit_code} discovered={oracle.discovered_count} "
                f"passed={oracle.counts['passed']} failed={oracle.counts['failed']} "
                f"skipped={oracle.counts['skipped']} blocked={oracle.counts['blocked']}"
            )
            _print_findings(findings)

        if args.check_variations and pkg.name == "modifiers":
            ci_oracle = collect_oracle(
                pkg.path,
                package_name=pkg.name,
                faber_bin=args.faber,
                extra_args=("--only-in", "ci"),
                manifest_pkg=pkg,
            )
            ci_findings = validate_oracle_against_manifest(
                ci_oracle, pkg, host_os=host_os, only_in_ci=True
            )
            all_findings.extend(ci_findings)
            records.append(
                {
                    "variation": "--only-in ci",
                    "oracle": ci_oracle.to_dict(),
                    "findings": [f.to_dict() for f in ci_findings],
                }
            )
            if not args.json:
                status = "ok" if not ci_findings else "FAIL"
                print(
                    f"{status:4s} {pkg.name + ' (--only-in ci)':22s} "
                    f"exit={ci_oracle.exit_code} discovered={ci_oracle.discovered_count} "
                    f"passed={ci_oracle.counts['passed']} failed={ci_oracle.counts['failed']} "
                    f"skipped={ci_oracle.counts['skipped']}"
                )
                _print_findings(ci_findings)

            tag_oracle = collect_oracle(
                pkg.path,
                package_name=pkg.name,
                faber_bin=args.faber,
                extra_args=("--tag", "smoke"),
                manifest_pkg=pkg,
            )
            tag_findings = validate_oracle_against_manifest(
                tag_oracle, pkg, host_os=host_os, tag_filter="smoke"
            )
            all_findings.extend(tag_findings)
            records.append(
                {
                    "variation": "--tag smoke",
                    "oracle": tag_oracle.to_dict(),
                    "findings": [f.to_dict() for f in tag_findings],
                }
            )
            if not args.json:
                status = "ok" if not tag_findings else "FAIL"
                print(
                    f"{status:4s} {pkg.name + ' (--tag smoke)':22s} "
                    f"exit={tag_oracle.exit_code} discovered={tag_oracle.discovered_count} "
                    f"passed={tag_oracle.counts['passed']} failed={tag_oracle.counts['failed']} "
                    f"skipped={tag_oracle.counts['skipped']}"
                )
                _print_findings(tag_findings)

        if args.check_variations and pkg.name == "focus-only":
            forbid_oracle = collect_oracle(
                pkg.path,
                package_name=pkg.name,
                faber_bin=args.faber,
                extra_args=("--forbid-only", "-j", "1"),
                manifest_pkg=pkg,
            )
            forbid_findings = validate_oracle_against_manifest(
                forbid_oracle, pkg, host_os=host_os, forbid_only=True
            )
            all_findings.extend(forbid_findings)
            records.append(
                {
                    "variation": "--forbid-only -j 1",
                    "oracle": forbid_oracle.to_dict(),
                    "findings": [f.to_dict() for f in forbid_findings],
                }
            )
            if not args.json:
                status = "ok" if not forbid_findings else "FAIL"
                print(
                    f"{status:4s} {pkg.name + ' (--forbid-only -j 1)':22s} "
                    f"exit={forbid_oracle.exit_code} discovered={forbid_oracle.discovered_count} "
                    f"passed={forbid_oracle.counts['passed']} failed={forbid_oracle.counts['failed']}"
                )
                _print_findings(forbid_findings)

    if args.json:
        print(json.dumps({"ok": not all_findings, "packages": records}, indent=2))
    return 0 if not all_findings else 1


def cmd_parse(args: argparse.Namespace) -> int:
    stdout_text = Path(args.input).read_text(encoding="utf-8") if args.input else sys.stdin.read()
    stderr_text = Path(args.stderr).read_text(encoding="utf-8") if args.stderr else ""
    suite = parse_native_output(
        args.target,
        stdout_text,
        stderr_text,
        args.exit_code,
        package=args.package or "",
    )
    print(json.dumps(suite.to_dict(), indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    oracle = suite_from_dict(json.loads(Path(args.oracle).read_text(encoding="utf-8")))
    if args.native_json:
        candidate = suite_from_dict(json.loads(Path(args.native_json).read_text(encoding="utf-8")))
    else:
        if not args.target or not args.native_output:
            raise SystemExit("compare requires either --native-json or (--target and --native-output)")
        stdout_text = Path(args.native_output).read_text(encoding="utf-8")
        stderr_text = Path(args.native_stderr).read_text(encoding="utf-8") if args.native_stderr else ""
        candidate = parse_native_output(
            args.target,
            stdout_text,
            stderr_text,
            args.native_exit,
            package=oracle.package,
        )

    findings = compare_suites(oracle, candidate)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": not findings,
                    "oracle": oracle.to_dict(),
                    "candidate": candidate.to_dict(),
                    "findings": [f.to_dict() for f in findings],
                },
                indent=2,
            )
        )
    else:
        status = "ok" if not findings else "FAIL"
        print(
            f"{status:4s} {oracle.package or '<suite>'} ({candidate.source}) "
            f"oracle={oracle.discovered_count} candidate={candidate.discovered_count}"
        )
        _print_findings(findings)
    return 0 if not findings else 1


def cmd_run(args: argparse.Namespace) -> int:
    canonical = normalize_target(args.target)
    packages = _select_packages(Path(args.manifest), args.package)
    host_os = resolve_host_os(args.host_os)
    results: list[dict[str, Any]] = []
    all_findings: list[Finding] = []

    for pkg in packages:
        oracle, candidate, findings = run_package_parity(
            pkg,
            target=canonical,
            faber_bin=args.faber,
            timeout=args.timeout,
            host_os=host_os,
        )
        all_findings.extend(findings)
        results.append(
            {
                "package": pkg.name,
                "oracle": oracle.to_dict(),
                "candidate": candidate.to_dict(),
                "findings": [f.to_dict() for f in findings],
            }
        )
        if not args.json:
            status = "ok" if not findings else "FAIL"
            print(
                f"{status:4s} {pkg.name:22s} target={canonical} "
                f"oracle={oracle.discovered_count} candidate={candidate.discovered_count} "
                f"exit={candidate.exit_code}/{oracle.exit_code}"
            )
            _print_findings(findings)

    if args.json:
        print(
            json.dumps(
                {
                    "ok": not all_findings,
                    "target": canonical,
                    "packages": results,
                },
                indent=2,
            )
        )
    return 0 if not all_findings else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="test-emission-parity.py",
        description="Native-runner parity verification harness against `faber test --json`.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_oracle = sub.add_parser("oracle", help="Collect & validate oracle records against manifest.toml.")
    p_oracle.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p_oracle.add_argument("--faber", default="faber")
    p_oracle.add_argument("--package", action="append", default=[])
    p_oracle.add_argument("--host-os", choices=("macos", "linux"))
    p_oracle.add_argument("--check-variations", action="store_true")
    p_oracle.add_argument("--json", action="store_true")
    p_oracle.set_defaults(func=cmd_oracle)

    p_parse = sub.add_parser("parse", help="Parse native test runner output into normalized JSON.")
    p_parse.add_argument("--target", required=True)
    p_parse.add_argument("--input", help="Stdout file path (default: stdin).")
    p_parse.add_argument("--stderr", help="Optional stderr file path.")
    p_parse.add_argument("--exit-code", type=int, default=0)
    p_parse.add_argument("--package", default="")
    p_parse.set_defaults(func=cmd_parse)

    p_cmp = sub.add_parser("compare", help="Compare native output or normalized JSON against oracle JSON.")
    p_cmp.add_argument("--oracle", required=True, help="Normalized oracle JSON file.")
    p_cmp.add_argument("--native-json", help="Normalized candidate JSON file.")
    p_cmp.add_argument("--target", help="Native runner target when parsing raw output.")
    p_cmp.add_argument("--native-output", help="Raw native stdout file.")
    p_cmp.add_argument("--native-stderr", help="Optional raw native stderr file.")
    p_cmp.add_argument("--native-exit", type=int, default=0)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=cmd_compare)

    p_run = sub.add_parser("run", help="Run isolated emit + native runner parity across fixtures.")
    p_run.add_argument("--target", required=True)
    p_run.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p_run.add_argument("--faber", default="faber")
    p_run.add_argument("--package", action="append", default=[])
    p_run.add_argument("--host-os", choices=("macos", "linux"))
    p_run.add_argument("--timeout", type=int, default=120)
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
