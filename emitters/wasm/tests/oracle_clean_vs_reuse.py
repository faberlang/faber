#!/usr/bin/env python3
"""Clean-versus-reuse oracle harness for Faber IR caching (#314 / #302 / #297).

Materializes two isolated copies of a package (`reference/` and `candidate/`) and
optionally its `library_home/`, replays an identical sequence of mutations, and
compares every step on:
  1. Process exit status
  2. Structured diagnostics (identity/code, issue, severity, phase, args,
     normalized file, line/col/byte span, message, help, fixes)
  3. Emitted file set (sorted POSIX relative paths)
  4. Output file contents (byte-for-byte, reporting SHA-256 and first diff offset)
  5. Runtime observations (Node execution via `host.mjs` / `browser.mjs`:
     stdout diagnostics, checksum, `@ answer` routes, missing-route outcome)

The `reference/` target/cache directories are reset before every step so the
baseline never reads candidate artifacts. The `candidate/` target/cache
directories persist across steps. Only known temporary root prefixes (and their
`realpath` / `file://` URI forms) are normalized before comparing.

Designed for direct programmatic reuse by A4 (#315) provider mutation matrices
and D5/F6/G5/I3/I4 verification suites, as well as standalone CLI execution.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ORACLE_VERSION = 1

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
RUNTIME_DIR = WASM_DIR / "runtime"

PrefixMap = tuple[tuple[str, str], ...]

# Regexes matching Faber's rendered diagnostic formats:
# - Expanded (`faber check`): `error[E0510] analysis /path/file.fab`
# - Compact/plain (`faber build --target wasm`, `faber check --no-diagnostics`):
#   `error: error[E0510]: /path/file.fab:7` or `warning[W0001]: /path/file.fab:7:3: msg`
# - Plugin refusal summary: `error: : [unsupported] ...`
_EXPANDED_HEADER_RE = re.compile(
    r"^(error|warning|info)\[([^\]]+)\]\s+(\S+)\s+(.+)$"
)
_COMPACT_HEADER_RE = re.compile(
    r"^(?:error:\s+)?(error|warning|info)\[([^\]]+)\]:(?:\s*(.*))?$"
)
_COMPACT_LOC_RE = re.compile(
    r"^(<[^>]+>[^:\s]*|[^\s:]+):(\d+)(?::(\d+))?(?::\s*(.*))?$"
)
_SPAN_RE = re.compile(r"^(\d+)\.\.(\d+)$")
_FIX_RE = re.compile(r"^fix\s+\(([^)]+)\):\s*(.*)$")
_REFUSAL_SUMMARY_RE = re.compile(
    r"^error:\s*:\s*\[([a-z0-9_]+)\]\s*(.*)$"
)
_PLUGIN_EXIT_RE = re.compile(
    r"^error:\s+`(.+)`\s+failed with exit status:\s+(\d+)(?:\s*\(([^)]+)\))?$"
)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DiagnosticRecord:
    """Normalized structured representation of one compiler or plugin diagnostic."""

    kind: str  # "expanded" | "compact" | "json" | "refusal" | "plugin_status" | "unstructured"
    severity: str
    code: str | None = None
    issue: str | None = None
    phase: str | None = None
    file: str | None = None
    line: int | None = None
    col: int | None = None
    span: tuple[int, int] | None = None
    args: dict[str, Any] | None = None
    message: str | None = None
    help: str | None = None
    source_line: str | None = None
    fixes: tuple[str, ...] = ()
    explain: str | None = None
    raw: str | None = None

    def comparison_dict(self) -> dict[str, Any]:
        """Return canonical dict used for strict equality comparisons."""
        data: dict[str, Any] = {
            "kind": self.kind,
            "severity": self.severity,
            "code": self.code,
            "issue": self.issue,
            "phase": self.phase,
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "span": list(self.span) if self.span is not None else None,
            "args": self.args,
            "message": self.message,
            "help": self.help,
            "source_line": self.source_line,
            "fixes": list(self.fixes),
            "explain": self.explain,
        }
        if self.kind in ("unstructured", "plugin_status"):
            data["raw"] = self.raw
        return data

    def to_dict(self) -> dict[str, Any]:
        data = self.comparison_dict()
        if self.raw is not None:
            data["raw"] = self.raw
        return data


@dataclasses.dataclass(frozen=True)
class FileRecord:
    """Metadata for one emitted file under `out_dir`."""

    rel_path: str
    size: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class RuntimeProbe:
    """Configuration for probing emitted `.wasm` artifacts in Node."""

    hosts: tuple[str, ...] = ("host.mjs",)
    routes: tuple[str, ...] | dict[str, str] = ()
    missing_route: str | None = None
    route_arg: str = "0"
    entry_export: str | None = None
    timeout_s: float = 30.0
    expected_checksum: str | None = None
    expected_answers: dict[str, str] | None = None

    def normalized_routes(self) -> dict[str, str]:
        if isinstance(self.routes, dict):
            return dict(self.routes)
        return {route: self.route_arg for route in self.routes}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeProbe:
        routes_raw = data.get("routes", ())
        routes: tuple[str, ...] | dict[str, str]
        if isinstance(routes_raw, Mapping):
            routes = {str(k): str(v) for k, v in routes_raw.items()}
        else:
            routes = tuple(str(r) for r in routes_raw)
        expected_answers = data.get("expected_answers")
        return cls(
            hosts=tuple(str(h) for h in data.get("hosts", ("host.mjs",))),
            routes=routes,
            missing_route=data.get("missing_route"),
            route_arg=str(data.get("route_arg", "0")),
            entry_export=data.get("entry_export"),
            timeout_s=float(data.get("timeout_s", 30.0)),
            expected_checksum=(
                str(data["expected_checksum"])
                if data.get("expected_checksum") is not None
                else None
            ),
            expected_answers=(
                {str(k): str(v) for k, v in expected_answers.items()}
                if expected_answers is not None
                else None
            ),
        )


@dataclasses.dataclass(frozen=True)
class RuntimeObservation:
    """Observed outcome of running one emitted `.wasm` under a JS host."""

    host: str
    wasm_file: str
    returncode: int
    lines: tuple[str, ...] = ()
    checksum: str | None = None
    answers: dict[str, Any] = dataclasses.field(default_factory=dict)
    missing_route_outcome: str | None = None
    error: str | None = None

    def comparison_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "wasm_file": self.wasm_file,
            "returncode": self.returncode,
            "lines": list(self.lines),
            "checksum": self.checksum,
            "answers": self.answers,
            "missing_route_outcome": self.missing_route_outcome,
            "error": self.error,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.comparison_dict()


@dataclasses.dataclass(frozen=True)
class Mutation:
    """One deterministic file mutation replayed identically on both sides."""

    op: str  # "write" | "replace" | "delete" | "copy" | "mkdir" | "noop"
    path: str = ""
    root: str = "package"  # "package" | "library_home"
    content: str | bytes | None = None
    old: str | None = None
    new: str | None = None
    count: int = -1
    must_match: bool = True
    src: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Mutation:
        return cls(
            op=str(data["op"]),
            path=str(data.get("path", "")),
            root=str(data.get("root", "package")),
            content=data.get("content"),
            old=data.get("old"),
            new=data.get("new"),
            count=int(data.get("count", -1)),
            must_match=bool(data.get("must_match", True)),
            src=data.get("src"),
        )


@dataclasses.dataclass(frozen=True)
class StepSpec:
    """One replay step consisting of mutations followed by build & compare."""

    name: str
    mutations: tuple[Mutation, ...] = ()
    description: str = ""
    runtime_probe: RuntimeProbe | None = None
    expected_returncode: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StepSpec:
        probe_raw = data.get("runtime_probe")
        return cls(
            name=str(data["name"]),
            mutations=tuple(Mutation.from_dict(m) for m in data.get("mutations", ())),
            description=str(data.get("description", "")),
            runtime_probe=(
                RuntimeProbe.from_dict(probe_raw) if probe_raw is not None else None
            ),
            expected_returncode=(
                int(data["expected_returncode"])
                if data.get("expected_returncode") is not None
                else None
            ),
        )


@dataclasses.dataclass(frozen=True)
class SideObservation:
    """Complete observation captured from one side (`reference` or `candidate`)."""

    side: str
    step: str
    returncode: int
    command: tuple[str, ...]
    stdout: str
    stderr: str
    diagnostics: tuple[DiagnosticRecord, ...]
    files: tuple[FileRecord, ...]
    file_bytes: dict[str, bytes] = dataclasses.field(default_factory=dict, repr=False)
    runtime: tuple[RuntimeObservation, ...] | None = None
    check_returncode: int | None = None
    check_diagnostics: tuple[DiagnosticRecord, ...] | None = None
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "step": self.step,
            "returncode": self.returncode,
            "command": list(self.command),
            "stdout": self.stdout,
            "stderr": self.stderr,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "check_returncode": self.check_returncode,
            "check_diagnostics": (
                [d.to_dict() for d in self.check_diagnostics]
                if self.check_diagnostics is not None
                else None
            ),
            "files": [f.to_dict() for f in self.files],
            "runtime": (
                [r.to_dict() for r in self.runtime]
                if self.runtime is not None
                else None
            ),
            "elapsed_s": round(self.elapsed_s, 6),
        }


@dataclasses.dataclass(frozen=True)
class Mismatch:
    """One concrete difference between reference and candidate observations."""

    category: str  # exit_status | diagnostics | check_exit_status | check_diagnostics | file_set | file_contents | runtime
    detail: str
    reference: Any
    candidate: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "detail": self.detail,
            "reference": self.reference,
            "candidate": self.candidate,
        }


@dataclasses.dataclass(frozen=True)
class StepResult:
    """Comparison result for a single replay step."""

    step_index: int
    step_name: str
    description: str
    passed: bool
    mismatches: tuple[Mismatch, ...]
    reference: SideObservation
    candidate: SideObservation

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "step_name": self.step_name,
            "description": self.description,
            "passed": self.passed,
            "mismatches": [m.to_dict() for m in self.mismatches],
            "reference": self.reference.to_dict(),
            "candidate": self.candidate.to_dict(),
        }


@dataclasses.dataclass(frozen=True)
class OracleConfig:
    """Execution parameters for an oracle replay run."""

    faber_bin: str = "faber"
    plugin_bin: str | None = None
    node_bin: str = "node"
    target: str = "wasm"
    reference_args: tuple[str, ...] = ()
    candidate_args: tuple[str, ...] = ()
    reference_env: dict[str, str] = dataclasses.field(default_factory=dict)
    candidate_env: dict[str, str] = dataclasses.field(default_factory=dict)
    reference_unset_env: tuple[str, ...] = ()
    candidate_unset_env: tuple[str, ...] = ()
    isolate_home: bool = True
    reset_reference_target: bool = True
    reset_candidate_out_dir: bool = True
    check_diagnostics: bool = False
    skip_runtime: bool = False
    runtime_probe: RuntimeProbe = dataclasses.field(default_factory=RuntimeProbe)
    timeout_s: float = 120.0
    keep_work_dir: bool = False


@dataclasses.dataclass(frozen=True)
class OracleReport:
    """Full report returned by `run_oracle` and emitted via `--json-out`."""

    oracle_version: int
    faber_bin: str
    faber_version: str
    plugin_bin: str | None
    plugin_capabilities: dict[str, Any] | None
    target: str
    reference_args: tuple[str, ...]
    candidate_args: tuple[str, ...]
    reference_env_keys: tuple[str, ...]
    candidate_env_keys: tuple[str, ...]
    steps: tuple[StepResult, ...]
    passed: bool
    negative_control: str | None = None
    work_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "oracle_version": self.oracle_version,
            "faber_bin": self.faber_bin,
            "faber_version": self.faber_version,
            "plugin_bin": self.plugin_bin,
            "plugin_capabilities": self.plugin_capabilities,
            "target": self.target,
            "reference_args": list(self.reference_args),
            "candidate_args": list(self.candidate_args),
            "reference_env_keys": list(self.reference_env_keys),
            "candidate_env_keys": list(self.candidate_env_keys),
            "negative_control": self.negative_control,
            "work_dir": self.work_dir,
            "passed": self.passed,
            "steps": [s.to_dict() for s in self.steps],
        }


# ---------------------------------------------------------------------------
# Prefix normalization (strictly scoped to known temporary roots)
# ---------------------------------------------------------------------------


def build_prefix_map(roots: Sequence[tuple[pathlib.Path, str]]) -> PrefixMap:
    """Build a longest-first list of exact temporary root prefixes to normalize.

    Includes each path verbatim, its `os.path.realpath` resolved form (important
    on macOS where `/var` symlinks to `/private/var`), and their `file://` URIs.
    """
    seen: set[str] = set()
    entries: list[tuple[str, str]] = []
    for path, placeholder in roots:
        candidates = [path, pathlib.Path(os.path.realpath(path))]
        for cand in candidates:
            raw = str(cand).rstrip(os.sep)
            if raw and raw not in seen:
                seen.add(raw)
                entries.append((raw, placeholder))
            uri = cand.as_uri().rstrip("/")
            if uri and uri not in seen:
                seen.add(uri)
                entries.append((uri, placeholder))
    entries.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(entries)


def normalize_prefixes(text: str, prefix_map: PrefixMap) -> str:
    """Replace ONLY exact known temporary root prefixes with placeholders.

    Boundary-checked so `/tmp/foo` does not rewrite `/tmp/foobar`.
    """
    if not text or not prefix_map:
        return text
    out = text
    for prefix, placeholder in prefix_map:
        pattern = re.compile(re.escape(prefix) + r"(?=$|[/\\:\s'\",)\]}])")
        out = pattern.sub(placeholder, out)
    return out


def _normalize_value(value: Any, prefix_map: PrefixMap) -> Any:
    if isinstance(value, str):
        return normalize_prefixes(value, prefix_map)
    if isinstance(value, list):
        return [_normalize_value(v, prefix_map) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalize_value(v, prefix_map) for k, v in sorted(value.items())}
    return value


# ---------------------------------------------------------------------------
# Structured diagnostic parsing
# ---------------------------------------------------------------------------


def _split_label(label: str) -> tuple[str | None, str | None]:
    if not label or label == "uncoded":
        return None, None
    if ":" in label:
        code, issue = label.split(":", 1)
        return code or None, issue or None
    return label, None


def _parse_span_value(value: Any) -> tuple[int, int] | None:
    if value is None or value == "<none>":
        return None
    if isinstance(value, str):
        m = _SPAN_RE.match(value.strip())
        if m:
            return (int(m.group(1)), int(m.group(2)))
        return None
    if isinstance(value, dict):
        start = value.get("start")
        end = value.get("end")
        if isinstance(start, int) and isinstance(end, int):
            return (start, end)
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], int)
        and isinstance(value[1], int)
    ):
        return (value[0], value[1])
    return None


def _parse_json_diagnostic(line: str, prefix_map: PrefixMap) -> DiagnosticRecord | None:
    if not line.startswith("{"):
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    norm_raw = normalize_prefixes(line, prefix_map)

    if obj.get("kind") == "refusal":
        extra_args = {
            k: _normalize_value(v, prefix_map)
            for k, v in sorted(obj.items())
            if k not in {"kind", "severity", "issue", "message", "file", "line", "col", "column", "span", "help"}
        }
        return DiagnosticRecord(
            kind="refusal",
            severity=str(obj.get("severity", "error")),
            code=str(obj["issue"]) if obj.get("issue") is not None else None,
            issue=str(obj["issue"]) if obj.get("issue") is not None else None,
            phase="emit",
            file=normalize_prefixes(str(obj["file"]), prefix_map) if obj.get("file") is not None else None,
            line=int(obj["line"]) if isinstance(obj.get("line"), int) else None,
            col=int(obj.get("col", obj.get("column"))) if isinstance(obj.get("col", obj.get("column")), int) else None,
            span=_parse_span_value(obj.get("span")),
            args=extra_args or None,
            message=normalize_prefixes(str(obj["message"]), prefix_map) if obj.get("message") is not None else None,
            help=normalize_prefixes(str(obj["help"]), prefix_map) if obj.get("help") is not None else None,
            raw=norm_raw,
        )

    code_raw = obj.get("code") or obj.get("id") or obj.get("diagnostic_id")
    if code_raw is None and "severity" not in obj:
        return None

    code, issue = _split_label(str(code_raw)) if code_raw is not None else (None, None)
    if obj.get("issue") is not None:
        issue = str(obj["issue"])

    file_raw = obj.get("file") if obj.get("file") is not None else obj.get("path")
    file_norm = normalize_prefixes(str(file_raw), prefix_map) if file_raw is not None else None

    line_num = obj.get("line")
    col_num = obj.get("col") if obj.get("col") is not None else obj.get("column")
    span = _parse_span_value(obj.get("span"))
    if isinstance(obj.get("span"), dict):
        sp = obj["span"]
        if line_num is None and isinstance(sp.get("line"), int):
            line_num = sp["line"]
        if col_num is None and isinstance(sp.get("col", sp.get("column")), int):
            col_num = sp.get("col", sp.get("column"))

    args_raw = obj.get("args") if obj.get("args") is not None else obj.get("arguments")
    args_norm = _normalize_value(args_raw, prefix_map) if isinstance(args_raw, dict) else None

    fixes_raw = obj.get("fixes")
    fixes: tuple[str, ...] = ()
    if isinstance(fixes_raw, list):
        fixes = tuple(normalize_prefixes(json.dumps(f, sort_keys=True), prefix_map) for f in fixes_raw)

    return DiagnosticRecord(
        kind="json",
        severity=str(obj.get("severity", "error")).lower(),
        code=code,
        issue=issue,
        phase=str(obj["phase"]) if obj.get("phase") is not None else None,
        file=file_norm,
        line=int(line_num) if isinstance(line_num, int) else None,
        col=int(col_num) if isinstance(col_num, int) else None,
        span=span,
        args=args_norm,
        message=normalize_prefixes(str(obj["message"]), prefix_map) if obj.get("message") is not None else None,
        help=normalize_prefixes(str(obj["help"]), prefix_map) if obj.get("help") is not None else None,
        source_line=normalize_prefixes(str(obj["source_line"]), prefix_map) if obj.get("source_line") is not None else None,
        fixes=fixes,
        explain=normalize_prefixes(str(obj["explain"]), prefix_map) if obj.get("explain") is not None else None,
        raw=norm_raw,
    )


def parse_diagnostics(stderr: str, prefix_map: PrefixMap = ()) -> list[DiagnosticRecord]:
    """Parse compiler and plugin diagnostics from stderr into structured records.

    Handles:
      - JSON / JSONL diagnostics and plugin refusal envelopes
      - Expanded `faber check` records (phase, file, byte span, source, message, help, fix)
      - Compact/plain `faber build --target wasm` / `--no-diagnostics` records
      - Plugin refusal summaries and exit lines
      - Preserves unrecognized non-blank lines as `kind="unstructured"` so nothing is dropped
    """
    records: list[DiagnosticRecord] = []
    lines = stderr.splitlines()
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        if not raw_line.strip():
            i += 1
            continue

        stripped = raw_line.strip()

        # 1. JSON / JSONL diagnostic or refusal
        json_rec = _parse_json_diagnostic(stripped, prefix_map)
        if json_rec is not None:
            records.append(json_rec)
            i += 1
            continue

        # 2. Expanded `faber check` record
        exp_m = _EXPANDED_HEADER_RE.match(raw_line)
        if exp_m is not None:
            severity, label, phase, hdr_file = exp_m.groups()
            code, issue = _split_label(label)
            file_norm = normalize_prefixes(hdr_file, prefix_map)
            span: tuple[int, int] | None = None
            source_line: str | None = None
            message: str | None = None
            help_text: str | None = None
            fixes: list[str] = []
            explain: str | None = None
            raw_parts = [normalize_prefixes(raw_line, prefix_map)]
            j = i + 1
            while j < len(lines) and lines[j].strip():
                cont = lines[j]
                norm_cont = normalize_prefixes(cont, prefix_map)
                if cont.startswith("phase: "):
                    phase = cont[len("phase: "):]
                elif cont.startswith("file: "):
                    file_norm = normalize_prefixes(cont[len("file: "):], prefix_map)
                elif cont.startswith("span: "):
                    span = _parse_span_value(cont[len("span: "):])
                elif cont.startswith("source: "):
                    source_line = normalize_prefixes(cont[len("source: "):], prefix_map)
                elif cont.startswith("message: "):
                    message = normalize_prefixes(cont[len("message: "):], prefix_map)
                elif cont.startswith("help: "):
                    help_text = normalize_prefixes(cont[len("help: "):], prefix_map)
                elif cont.startswith("explain: "):
                    explain = normalize_prefixes(cont[len("explain: "):], prefix_map)
                elif _FIX_RE.match(cont):
                    fixes.append(norm_cont)
                elif _EXPANDED_HEADER_RE.match(cont) or _COMPACT_HEADER_RE.match(cont):
                    break
                else:
                    if message is not None and help_text is None:
                        message = f"{message}\n{norm_cont}"
                    elif help_text is not None:
                        help_text = f"{help_text}\n{norm_cont}"
                    else:
                        break
                raw_parts.append(norm_cont)
                j += 1
            records.append(
                DiagnosticRecord(
                    kind="expanded",
                    severity=severity,
                    code=code,
                    issue=issue,
                    phase=phase,
                    file=file_norm,
                    span=span,
                    message=message,
                    help=help_text,
                    source_line=source_line,
                    fixes=tuple(fixes),
                    explain=explain,
                    raw="\n".join(raw_parts),
                )
            )
            i = j
            continue

        # 3. Compact/plain record (`error[E0510]: <file>:<line>` or wrapped `error: error[E0510]: ...`)
        cmp_m = _COMPACT_HEADER_RE.match(raw_line)
        if cmp_m is not None:
            severity, label, rest = cmp_m.groups()
            code, issue = _split_label(label)
            rest_norm = normalize_prefixes(rest or "", prefix_map).strip()
            file_norm = None
            line_num = None
            col_num = None
            message = None
            if rest_norm:
                loc_m = _COMPACT_LOC_RE.match(rest_norm)
                if loc_m is not None:
                    file_norm = loc_m.group(1)
                    line_num = int(loc_m.group(2))
                    col_num = int(loc_m.group(3)) if loc_m.group(3) is not None else None
                    msg_tail = loc_m.group(4)
                    if msg_tail:
                        message = msg_tail
                else:
                    message = rest_norm
            source_line = None
            help_text = None
            raw_parts = [normalize_prefixes(raw_line, prefix_map)]
            j = i + 1
            while j < len(lines):
                cont = lines[j]
                if cont.startswith("  | "):
                    source_line = normalize_prefixes(cont[4:], prefix_map)
                    raw_parts.append(normalize_prefixes(cont, prefix_map))
                    j += 1
                elif cont.startswith("  = help: "):
                    help_text = normalize_prefixes(cont[10:], prefix_map)
                    raw_parts.append(normalize_prefixes(cont, prefix_map))
                    j += 1
                else:
                    break
            records.append(
                DiagnosticRecord(
                    kind="compact",
                    severity=severity,
                    code=code,
                    issue=issue,
                    file=file_norm,
                    line=line_num,
                    col=col_num,
                    message=message,
                    help=help_text,
                    source_line=source_line,
                    raw="\n".join(raw_parts),
                )
            )
            i = j
            continue

        # 4. Trailing `explain: ...` footer line attached to previous diagnostic
        if raw_line.startswith("explain: ") and records:
            explain_norm = normalize_prefixes(raw_line[len("explain: "):], prefix_map)
            prev = records[-1]
            if prev.explain is None:
                records[-1] = dataclasses.replace(prev, explain=explain_norm)
                i += 1
                continue

        # 5. Wrapped emitter refusal summary (`error: : [unsupported] ...`)
        ref_m = _REFUSAL_SUMMARY_RE.match(raw_line)
        if ref_m is not None:
            category, msg = ref_m.groups()
            norm_line = normalize_prefixes(raw_line, prefix_map)
            records.append(
                DiagnosticRecord(
                    kind="refusal",
                    severity="error",
                    phase="emit",
                    args={"category": category},
                    message=normalize_prefixes(msg, prefix_map),
                    raw=norm_line,
                )
            )
            i += 1
            continue

        # 6. Wrapped plugin exit line
        plug_m = _PLUGIN_EXIT_RE.match(raw_line)
        if plug_m is not None:
            cmd_text, exit_code, detail = plug_m.groups()
            norm_line = normalize_prefixes(raw_line, prefix_map)
            records.append(
                DiagnosticRecord(
                    kind="plugin_status",
                    severity="error",
                    phase="emit",
                    args={
                        "plugin_command": normalize_prefixes(cmd_text, prefix_map),
                        "plugin_exit_status": int(exit_code),
                        "detail": detail,
                    },
                    message=normalize_prefixes(raw_line, prefix_map),
                    raw=norm_line,
                )
            )
            i += 1
            continue

        # 7. Unrecognized non-blank stderr line (never silently dropped)
        norm_line = normalize_prefixes(raw_line, prefix_map)
        records.append(
            DiagnosticRecord(
                kind="unstructured",
                severity="unknown",
                message=norm_line,
                raw=norm_line,
            )
        )
        i += 1

    return records


# ---------------------------------------------------------------------------
# File collection, byte diffing, and runtime probing
# ---------------------------------------------------------------------------


def collect_emitted_files(out_dir: pathlib.Path) -> tuple[tuple[FileRecord, ...], dict[str, bytes]]:
    """Collect sorted emitted files and their exact raw bytes under `out_dir`."""
    if not out_dir.exists():
        return (), {}
    records: list[FileRecord] = []
    contents: dict[str, bytes] = {}
    paths = sorted(
        (p for p in out_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(out_dir).as_posix(),
    )
    for path in paths:
        rel = path.relative_to(out_dir).as_posix()
        data = path.read_bytes()
        records.append(
            FileRecord(
                rel_path=rel,
                size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
        contents[rel] = data
    return tuple(records), contents


def _first_diff_offset(a: bytes, b: bytes) -> int | None:
    limit = min(len(a), len(b))
    for idx in range(limit):
        if a[idx] != b[idx]:
            return idx
    if len(a) != len(b):
        return limit
    return None


def probe_wasm_runtime(
    node_bin: str,
    wasm_path: pathlib.Path,
    probe: RuntimeProbe,
    *,
    wasm_rel_path: str | None = None,
    prefix_map: PrefixMap = (),
) -> list[RuntimeObservation]:
    """Execute one `.wasm` binary via Node against configured JS host modules."""
    wasm_label = wasm_rel_path or wasm_path.name
    routes_map = probe.normalized_routes()
    routes_json = json.dumps(routes_map)
    missing_json = json.dumps(probe.missing_route)
    entry_expr = (
        f"inst.exports[{json.dumps(probe.entry_export)}]()"
        if probe.entry_export
        else "(inst.exports.incipit ?? inst.exports.main)()"
    )
    observations: list[RuntimeObservation] = []

    for host_name in probe.hosts:
        host_path = pathlib.Path(host_name)
        if not host_path.is_absolute():
            host_path = RUNTIME_DIR / host_name
        host_uri = host_path.resolve().as_uri()
        script = f"""
import fs from "node:fs";
import {{ instantiateFaber }} from {json.dumps(host_uri)};
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const lines = [];
const inst = instantiateFaber(bytes, {{ onDiagnostic: (l) => lines.push(l) }});
{entry_expr};
const routeSpec = {routes_json};
const answers = {{}};
for (const [route, arg] of Object.entries(routeSpec)) {{
  answers[route] = inst.answer(route, arg);
}}
const missingRoute = {missing_json};
let missingRouteOutcome = null;
if (missingRoute !== null) {{
  try {{
    const res = inst.answer(missingRoute, "0");
    missingRouteOutcome = res === undefined ? "returned:undefined" : `returned:${{JSON.stringify(res)}}`;
  }} catch (err) {{
    missingRouteOutcome = `threw:${{String(err?.message ?? err)}}`;
  }}
}}
console.log(JSON.stringify({{ lines, answers, missingRouteOutcome }}));
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=probe.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err_text = normalize_prefixes((proc.stderr or proc.stdout).strip(), prefix_map)
            observations.append(
                RuntimeObservation(
                    host=host_name,
                    wasm_file=wasm_label,
                    returncode=proc.returncode,
                    error=err_text,
                )
            )
            continue

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            observations.append(
                RuntimeObservation(
                    host=host_name,
                    wasm_file=wasm_label,
                    returncode=proc.returncode,
                    error=f"invalid runtime probe JSON: {exc}: {normalize_prefixes(proc.stdout.strip(), prefix_map)}",
                )
            )
            continue

        lines = tuple(normalize_prefixes(str(line), prefix_map) for line in payload.get("lines", []))
        checksum = "".join(lines).strip()
        answers = {
            str(k): _normalize_value(v, prefix_map)
            for k, v in sorted(payload.get("answers", {}).items())
        }
        missing_raw = payload.get("missingRouteOutcome")
        missing_outcome = (
            normalize_prefixes(str(missing_raw), prefix_map)
            if missing_raw is not None
            else None
        )
        observations.append(
            RuntimeObservation(
                host=host_name,
                wasm_file=wasm_label,
                returncode=0,
                lines=lines,
                checksum=checksum,
                answers=answers,
                missing_route_outcome=missing_outcome,
            )
        )

    return observations


# ---------------------------------------------------------------------------
# Strict comparator
# ---------------------------------------------------------------------------


def _compare_diagnostic_lists(
    category: str,
    ref_diags: Sequence[DiagnosticRecord],
    cand_diags: Sequence[DiagnosticRecord],
) -> list[Mismatch]:
    mismatches: list[Mismatch] = []
    ref_list = [d.comparison_dict() for d in ref_diags]
    cand_list = [d.comparison_dict() for d in cand_diags]
    if ref_list == cand_list:
        return mismatches
    if len(ref_list) != len(cand_list):
        mismatches.append(
            Mismatch(
                category=category,
                detail=f"diagnostic count mismatch: reference={len(ref_list)} candidate={len(cand_list)}",
                reference=ref_list,
                candidate=cand_list,
            )
        )
        return mismatches
    for idx, (r_item, c_item) in enumerate(zip(ref_list, cand_list)):
        if r_item != c_item:
            diff_fields = [k for k in r_item if r_item[k] != c_item[k]]
            mismatches.append(
                Mismatch(
                    category=category,
                    detail=f"diagnostic[{idx}] mismatch in fields {diff_fields}",
                    reference=r_item,
                    candidate=c_item,
                )
            )
    return mismatches


def compare_observations(
    reference: SideObservation,
    candidate: SideObservation,
) -> list[Mismatch]:
    """Compare two side observations across all five oracle dimensions."""
    mismatches: list[Mismatch] = []

    # 1. Process exit status
    if reference.returncode != candidate.returncode:
        mismatches.append(
            Mismatch(
                category="exit_status",
                detail=f"exit status mismatch: reference={reference.returncode} candidate={candidate.returncode}",
                reference=reference.returncode,
                candidate=candidate.returncode,
            )
        )

    # 2. Structured diagnostics (plus optional `faber check` expanded diagnostics)
    mismatches.extend(
        _compare_diagnostic_lists("diagnostics", reference.diagnostics, candidate.diagnostics)
    )
    if reference.check_returncode is not None or candidate.check_returncode is not None:
        if reference.check_returncode != candidate.check_returncode:
            mismatches.append(
                Mismatch(
                    category="check_exit_status",
                    detail=(
                        f"check exit status mismatch: reference={reference.check_returncode} "
                        f"candidate={candidate.check_returncode}"
                    ),
                    reference=reference.check_returncode,
                    candidate=candidate.check_returncode,
                )
            )
    if reference.check_diagnostics is not None or candidate.check_diagnostics is not None:
        mismatches.extend(
            _compare_diagnostic_lists(
                "check_diagnostics",
                reference.check_diagnostics or (),
                candidate.check_diagnostics or (),
            )
        )

    # 3. Emitted file set
    ref_paths = [f.rel_path for f in reference.files]
    cand_paths = [f.rel_path for f in candidate.files]
    if ref_paths != cand_paths:
        missing = sorted(set(ref_paths) - set(cand_paths))
        extra = sorted(set(cand_paths) - set(ref_paths))
        mismatches.append(
            Mismatch(
                category="file_set",
                detail=f"emitted file set mismatch: missing={missing} extra={extra}",
                reference=ref_paths,
                candidate=cand_paths,
            )
        )

    # 4. Output file contents (byte-for-byte for every file present on both sides)
    ref_meta = {f.rel_path: f for f in reference.files}
    cand_meta = {f.rel_path: f for f in candidate.files}
    for rel_path in sorted(set(ref_paths) & set(cand_paths)):
        r_meta = ref_meta[rel_path]
        c_meta = cand_meta[rel_path]
        r_bytes = reference.file_bytes.get(rel_path)
        c_bytes = candidate.file_bytes.get(rel_path)
        if r_bytes is not None and c_bytes is not None:
            if r_bytes != c_bytes:
                offset = _first_diff_offset(r_bytes, c_bytes)
                mismatches.append(
                    Mismatch(
                        category="file_contents",
                        detail=(
                            f"file `{rel_path}` bytes differ at offset {offset}: "
                            f"reference={len(r_bytes)}B ({r_meta.sha256[:12]}) "
                            f"candidate={len(c_bytes)}B ({c_meta.sha256[:12]})"
                        ),
                        reference=r_meta.to_dict(),
                        candidate=c_meta.to_dict(),
                    )
                )
        elif r_meta.sha256 != c_meta.sha256 or r_meta.size != c_meta.size:
            mismatches.append(
                Mismatch(
                    category="file_contents",
                    detail=(
                        f"file `{rel_path}` digest differs: "
                        f"reference={r_meta.size}B ({r_meta.sha256[:12]}) "
                        f"candidate={c_meta.size}B ({c_meta.sha256[:12]})"
                    ),
                    reference=r_meta.to_dict(),
                    candidate=c_meta.to_dict(),
                )
            )

    # 5. Runtime observations
    if reference.runtime is not None or candidate.runtime is not None:
        r_rt = [r.comparison_dict() for r in (reference.runtime or ())]
        c_rt = [r.comparison_dict() for r in (candidate.runtime or ())]
        if r_rt != c_rt:
            if len(r_rt) != len(c_rt):
                mismatches.append(
                    Mismatch(
                        category="runtime",
                        detail=f"runtime observation count mismatch: reference={len(r_rt)} candidate={len(c_rt)}",
                        reference=r_rt,
                        candidate=c_rt,
                    )
                )
            else:
                for idx, (r_item, c_item) in enumerate(zip(r_rt, c_rt)):
                    if r_item != c_item:
                        diff_fields = [k for k in r_item if r_item[k] != c_item[k]]
                        mismatches.append(
                            Mismatch(
                                category="runtime",
                                detail=f"runtime[{idx}] ({r_item['host']}:{r_item['wasm_file']}) mismatch in {diff_fields}",
                                reference=r_item,
                                candidate=c_item,
                            )
                        )

    return mismatches


# ---------------------------------------------------------------------------
# Workspace isolation & mutation replay
# ---------------------------------------------------------------------------


def _remove_path(path: pathlib.Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _ignore_target_dir(_dir: str, names: list[str]) -> set[str]:
    return {"target"} if "target" in names else set()


def _resolve_mutation_path(base: pathlib.Path, rel: str) -> pathlib.Path:
    rel_path = pathlib.PurePosixPath(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"mutation path escapes root: {rel!r}")
    return base.joinpath(*rel_path.parts)


def apply_mutation(
    package_dir: pathlib.Path,
    library_home_dir: pathlib.Path | None,
    mutation: Mutation,
) -> None:
    """Apply a single mutation relative to `package` or `library_home`."""
    if mutation.op == "noop":
        return
    if mutation.root == "package":
        root_dir = package_dir
    elif mutation.root == "library_home":
        if library_home_dir is None:
            raise ValueError("mutation targets library_home, but no library_home was provided")
        root_dir = library_home_dir
    else:
        raise ValueError(f"unknown mutation root: {mutation.root!r}")

    target = _resolve_mutation_path(root_dir, mutation.path)
    if mutation.op == "mkdir":
        target.mkdir(parents=True, exist_ok=True)
    elif mutation.op == "write":
        if mutation.content is None:
            raise ValueError(f"write mutation missing content for {mutation.path!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(mutation.content, bytes):
            target.write_bytes(mutation.content)
        else:
            target.write_text(mutation.content, encoding="utf-8")
    elif mutation.op == "replace":
        if mutation.old is None or mutation.new is None:
            raise ValueError(f"replace mutation missing old/new for {mutation.path!r}")
        text = target.read_text(encoding="utf-8")
        if mutation.must_match and mutation.old not in text:
            raise ValueError(f"replace pattern not found in {mutation.root}:{mutation.path}: {mutation.old!r}")
        updated = text.replace(mutation.old, mutation.new, mutation.count)
        target.write_text(updated, encoding="utf-8")
    elif mutation.op == "delete":
        _remove_path(target)
    elif mutation.op == "copy":
        if mutation.src is None:
            raise ValueError(f"copy mutation missing src for {mutation.path!r}")
        src_path = _resolve_mutation_path(root_dir, mutation.src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, target)
    else:
        raise ValueError(f"unknown mutation op: {mutation.op!r}")


def _link_emitters(home_dir: pathlib.Path, target: str, plugin_bin: str | None) -> None:
    emit_dir = home_dir / ".faber" / "emitters"
    emit_dir.mkdir(parents=True, exist_ok=True)
    if plugin_bin is not None:
        resolved = pathlib.Path(shutil.which(plugin_bin) or plugin_bin).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"plugin binary not found: {plugin_bin}")
        link_path = emit_dir / f"faber-emit-{target}"
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(resolved, link_path)
        return
    real_emit_dir = pathlib.Path.home() / ".faber" / "emitters"
    if real_emit_dir.is_dir():
        for entry in sorted(real_emit_dir.iterdir()):
            if entry.name.startswith("faber-emit-"):
                link_path = emit_dir / entry.name
                if link_path.exists() or link_path.is_symlink():
                    link_path.unlink()
                os.symlink(entry.resolve(), link_path)


class _SideContext:
    """Isolated filesystem and environment state for one oracle side."""

    def __init__(
        self,
        name: str,
        side_root: pathlib.Path,
        source_package: pathlib.Path,
        source_library_home: pathlib.Path | None,
        config: OracleConfig,
    ) -> None:
        self.name = name
        self.side_root = side_root
        self.package_dir = side_root / "package"
        self.out_dir = side_root / "out"
        self.cache_dir = side_root / "cache"
        self.home_dir = side_root / "home"
        self.library_home_dir: pathlib.Path | None = None
        self.config = config

        self.side_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source_package, self.package_dir, symlinks=False, ignore=_ignore_target_dir)
        if source_library_home is not None:
            self.library_home_dir = side_root / "library_home"
            shutil.copytree(
                source_library_home,
                self.library_home_dir,
                symlinks=False,
                ignore=_ignore_target_dir,
            )

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        roots: list[tuple[pathlib.Path, str]] = [
            (self.package_dir, "<PACKAGE_DIR>"),
            (self.out_dir, "<OUT_DIR>"),
            (self.cache_dir, "<CACHE_DIR>"),
            (self.side_root, "<SIDE_ROOT>"),
        ]
        if self.library_home_dir is not None:
            roots.append((self.library_home_dir, "<LIBRARY_HOME>"))
        if config.isolate_home:
            _link_emitters(self.home_dir, config.target, config.plugin_bin)
            roots.append((self.home_dir, "<HOME_DIR>"))
        self.prefix_map = build_prefix_map(roots)

    def reset_state(self) -> None:
        """Reset target, cache, and output dirs so baseline never reads stale artifacts."""
        _remove_path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        _remove_path(self.package_dir / "target")
        if self.library_home_dir is not None and self.library_home_dir.is_dir():
            for child in self.library_home_dir.iterdir():
                if child.is_dir():
                    _remove_path(child / "target")
        _remove_path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.config.isolate_home:
            _remove_path(self.home_dir / ".faber" / "cache")

    def reset_out_dir(self) -> None:
        _remove_path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def build_env(self, overrides: Mapping[str, str], unset_keys: Sequence[str]) -> dict[str, str]:
        env = os.environ.copy()
        for key in unset_keys:
            env.pop(key, None)
        env["XDG_CACHE_HOME"] = str(self.cache_dir)
        if self.config.isolate_home:
            env["HOME"] = str(self.home_dir)
        env.update(overrides)
        return env

    def build_command(self, extra_args: Sequence[str]) -> list[str]:
        cmd = [self.config.faber_bin, "build", "--target", self.config.target]
        if self.library_home_dir is not None:
            cmd.extend(["--library-home", str(self.library_home_dir)])
        cmd.extend(["-o", str(self.out_dir)])
        cmd.extend(extra_args)
        cmd.append(str(self.package_dir))
        return cmd

    def check_command(self) -> list[str]:
        cmd = [self.config.faber_bin, "check"]
        if self.library_home_dir is not None:
            cmd.extend(["--library-home", str(self.library_home_dir)])
        cmd.append(str(self.package_dir))
        return cmd

    def run_step(
        self,
        step: StepSpec,
        *,
        faber_path: str,
        node_path: str,
        extra_args: Sequence[str],
        env_overrides: Mapping[str, str],
        unset_env: Sequence[str],
        reset_all: bool,
    ) -> SideObservation:
        if reset_all:
            self.reset_state()
        elif self.config.reset_candidate_out_dir:
            self.reset_out_dir()

        cmd = self.build_command(extra_args)
        cmd[0] = faber_path
        env = self.build_env(env_overrides, unset_env)
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.config.timeout_s,
            check=False,
        )
        elapsed_s = time.perf_counter() - t0

        norm_cmd = tuple(normalize_prefixes(part, self.prefix_map) for part in cmd)
        norm_stdout = normalize_prefixes(proc.stdout, self.prefix_map)
        norm_stderr = normalize_prefixes(proc.stderr, self.prefix_map)
        diagnostics = tuple(parse_diagnostics(proc.stderr, self.prefix_map))
        files, file_bytes = collect_emitted_files(self.out_dir)

        check_rc: int | None = None
        check_diags: tuple[DiagnosticRecord, ...] | None = None
        if self.config.check_diagnostics:
            check_cmd = self.check_command()
            check_cmd[0] = faber_path
            chk = subprocess.run(
                check_cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.config.timeout_s,
                check=False,
            )
            check_rc = chk.returncode
            check_diags = tuple(parse_diagnostics(chk.stderr, self.prefix_map))

        runtime_obs: tuple[RuntimeObservation, ...] | None = None
        if not self.config.skip_runtime and self.config.target == "wasm":
            probe = step.runtime_probe or self.config.runtime_probe
            wasm_files = [f.rel_path for f in files if f.rel_path.endswith(".wasm")]
            all_rt: list[RuntimeObservation] = []
            for wasm_rel in wasm_files:
                all_rt.extend(
                    probe_wasm_runtime(
                        node_path,
                        self.out_dir / wasm_rel,
                        probe,
                        wasm_rel_path=wasm_rel,
                        prefix_map=self.prefix_map,
                    )
                )
            runtime_obs = tuple(all_rt)

        return SideObservation(
            side=self.name,
            step=step.name,
            returncode=proc.returncode,
            command=norm_cmd,
            stdout=norm_stdout,
            stderr=norm_stderr,
            diagnostics=diagnostics,
            files=files,
            file_bytes=file_bytes,
            runtime=runtime_obs,
            check_returncode=check_rc,
            check_diagnostics=check_diags,
            elapsed_s=elapsed_s,
        )


def _resolve_tool(name_or_path: str) -> str:
    found = shutil.which(name_or_path)
    return found if found is not None else name_or_path


def _probe_plugin_info(target: str, plugin_bin: str | None) -> tuple[str | None, dict[str, Any] | None]:
    candidate = plugin_bin or f"faber-emit-{target}"
    resolved = shutil.which(candidate)
    if resolved is None:
        fallback = pathlib.Path.home() / ".faber" / "emitters" / f"faber-emit-{target}"
        if fallback.exists():
            resolved = str(fallback.resolve())
        elif pathlib.Path(candidate).exists():
            resolved = str(pathlib.Path(candidate).resolve())
        else:
            return None, None
    else:
        resolved = str(pathlib.Path(resolved).resolve())
    proc = subprocess.run(
        [resolved, "capabilities"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    caps: dict[str, Any] | None = None
    if proc.returncode == 0:
        try:
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, dict):
                caps = parsed
        except json.JSONDecodeError:
            caps = None
    return resolved, caps


def run_oracle(
    package_dir: pathlib.Path,
    steps: Sequence[StepSpec],
    config: OracleConfig,
    *,
    library_home_dir: pathlib.Path | None = None,
    candidate_transform: Callable[[int, StepSpec, SideObservation, SideObservation], SideObservation] | None = None,
    negative_control: str | None = None,
) -> OracleReport:
    """Replay `steps` across isolated `reference/` and `candidate/` copies and compare."""
    if not package_dir.is_dir():
        raise FileNotFoundError(f"package directory not found: {package_dir}")
    if library_home_dir is not None and not library_home_dir.is_dir():
        raise FileNotFoundError(f"library_home directory not found: {library_home_dir}")

    faber_path = _resolve_tool(config.faber_bin)
    node_path = _resolve_tool(config.node_bin)
    plugin_resolved, plugin_caps = _probe_plugin_info(config.target, config.plugin_bin)

    ver_proc = subprocess.run(
        [faber_path, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    faber_version = ver_proc.stdout.strip()

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if config.keep_work_dir:
        work_root = pathlib.Path(tempfile.mkdtemp(prefix="faber-oracle-"))
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="faber-oracle-")
        work_root = pathlib.Path(tmp_ctx.name)

    try:
        effective_cfg = dataclasses.replace(
            config,
            plugin_bin=plugin_resolved if config.plugin_bin is not None else config.plugin_bin,
        )
        ref_ctx = _SideContext("reference", work_root / "reference", package_dir, library_home_dir, effective_cfg)
        cand_ctx = _SideContext("candidate", work_root / "candidate", package_dir, library_home_dir, effective_cfg)

        results: list[StepResult] = []
        for idx, step in enumerate(steps):
            for mut in step.mutations:
                apply_mutation(ref_ctx.package_dir, ref_ctx.library_home_dir, mut)
                apply_mutation(cand_ctx.package_dir, cand_ctx.library_home_dir, mut)

            ref_obs = ref_ctx.run_step(
                step,
                faber_path=faber_path,
                node_path=node_path,
                extra_args=config.reference_args,
                env_overrides=config.reference_env,
                unset_env=config.reference_unset_env,
                reset_all=config.reset_reference_target,
            )
            cand_obs = cand_ctx.run_step(
                step,
                faber_path=faber_path,
                node_path=node_path,
                extra_args=config.candidate_args,
                env_overrides=config.candidate_env,
                unset_env=config.candidate_unset_env,
                reset_all=False,
            )
            if candidate_transform is not None:
                cand_obs = candidate_transform(idx, step, ref_obs, cand_obs)

            mismatches = compare_observations(ref_obs, cand_obs)
            results.append(
                StepResult(
                    step_index=idx,
                    step_name=step.name,
                    description=step.description,
                    passed=(len(mismatches) == 0),
                    mismatches=tuple(mismatches),
                    reference=ref_obs,
                    candidate=cand_obs,
                )
            )

        return OracleReport(
            oracle_version=ORACLE_VERSION,
            faber_bin=faber_path,
            faber_version=faber_version,
            plugin_bin=plugin_resolved,
            plugin_capabilities=plugin_caps,
            target=config.target,
            reference_args=config.reference_args,
            candidate_args=config.candidate_args,
            reference_env_keys=tuple(sorted(config.reference_env.keys())),
            candidate_env_keys=tuple(sorted(config.candidate_env.keys())),
            steps=tuple(results),
            passed=all(r.passed for r in results),
            negative_control=negative_control,
            work_dir=str(work_root) if config.keep_work_dir else None,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# Built-in default fixture, mutations, and negative controls
# ---------------------------------------------------------------------------


def create_default_fixture(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, RuntimeProbe]:
    """Create a compact multi-module + external-provider package for oracle checks."""
    library_home = root / "library_home"
    extlib_dir = library_home / "extlib"
    consumer_dir = root / "consumer"

    (extlib_dir / "src").mkdir(parents=True, exist_ok=True)
    (consumer_dir / "src" / "core").mkdir(parents=True, exist_ok=True)
    (consumer_dir / "src" / "alt").mkdir(parents=True, exist_ok=True)

    (extlib_dir / "faber.toml").write_text(
        '[package]\nname = "extlib"\nversion = "0.1.0"\n\n'
        '[library]\nprovider = "extlib"\n\n'
        '[paths]\nsource = "src"\n\n'
        '[build]\nkind = "lib"\ntargets = ["rust"]\n',
        encoding="utf-8",
    )
    (extlib_dir / "src" / "badge.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\n'
        '@ public\nfn tag() → int {\n    return 7001\n}\n',
        encoding="utf-8",
    )

    (consumer_dir / "faber.toml").write_text(
        '[package]\nname = "oracle-sample"\nversion = "0.1.0"\nedition = "balbus"\n\n'
        '[routes]\ndia = "@demo/dia"\n\n'
        '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
        '[paths.templates]\ncore = "src/core"\nalt = "src/alt"\n\n'
        '[locale]\nlocale = "en"\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "core" / "leaf.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule leaf\n\n'
        '@ public\nfn leaf_base(int x) → int {\n    return x + 11\n}\n\n'
        '@ public\nfn leaf_sel() → int {\n    return 13\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "core" / "util.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule util\n\n'
        'import from "./leaf" let core_leaf\n\n'
        '@ public\nfn code() → int {\n    return 201 + core_leaf.leaf_base(0)\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "alt" / "util.fab").write_text(
        '+++ toml\nlocale = "en"\n\n+++ faber\nmodule util\n\n'
        'import from "§core/leaf" let alt_leaf\n'
        'import from "extlib:badge" let ext_badge\n\n'
        '@ public\nfn code() → int {\n    return 307 + alt_leaf.leaf_base(0) + ext_badge.tag()\n}\n',
        encoding="utf-8",
    )
    (consumer_dir / "src" / "main.fab").write_text(
        '+++ toml\nlocale = "en"\n\n[routes]\ndia = "@demo/dia"\n\n+++ faber\n'
        'import from "norma:console"\n'
        'import from "§core/leaf" let tpl_leaf\n'
        'import from "./core/util" let core_util\n'
        'import from "./alt/util" let alt_util\n'
        'import from "extlib:badge" let ext_badge\n\n'
        'main {\n'
        '    let int total ← tpl_leaf.leaf_base(1) + core_util.code() + alt_util.code() + ext_badge.tag()\n'
        '    console.out ⇇ "§\\n"(total)\n'
        '}\n\n'
        "@ answer 'dia:core_util'\n"
        'fn ans_core_util(int x) → int {\n    return core_util.code() + x\n}\n\n'
        "@ answer 'dia:alt_util'\n"
        'fn ans_alt_util(int x) → int {\n    return alt_util.code() + x\n}\n\n'
        "@ answer 'dia:leaf_sel'\n"
        'fn ans_leaf_sel(int x) → int {\n    return tpl_leaf.leaf_sel() + x\n}\n',
        encoding="utf-8",
    )

    probe = RuntimeProbe(
        hosts=("host.mjs",),
        routes=("dia:core_util", "dia:alt_util", "dia:leaf_sel"),
        missing_route="dia:nonexistent",
    )
    return consumer_dir, library_home, probe


def default_mutation_steps() -> list[StepSpec]:
    """Default 5-step replay covering clean, local edit, provider edit, error, and recovery."""
    return [
        StepSpec(
            name="initial_clean",
            description="Initial clean build of multi-module package with external provider",
        ),
        StepSpec(
            name="semantic_edit",
            description="Change leaf constant (+ 11 -> + 29); checksum and routes must change",
            mutations=(
                Mutation(
                    op="replace",
                    root="package",
                    path="src/core/leaf.fab",
                    old="return x + 11",
                    new="return x + 29",
                ),
            ),
        ),
        StepSpec(
            name="provider_semantic_edit",
            description="Change external provider constant (7001 -> 7043); consumer must reflect change",
            mutations=(
                Mutation(
                    op="replace",
                    root="library_home",
                    path="extlib/src/badge.fab",
                    old="return 7001",
                    new="return 7043",
                ),
            ),
        ),
        StepSpec(
            name="invalid_edit",
            description="Introduce undefined identifier in leaf; build must fail with structured diagnostic",
            mutations=(
                Mutation(
                    op="replace",
                    root="package",
                    path="src/core/leaf.fab",
                    old="return x + 29",
                    new="return missing_oracle_ident",
                ),
            ),
        ),
        StepSpec(
            name="recovery_edit",
            description="Restore valid leaf with + 41; must recover with zero diagnostics and new output",
            mutations=(
                Mutation(
                    op="replace",
                    root="package",
                    path="src/core/leaf.fab",
                    old="return missing_oracle_ident",
                    new="return x + 41",
                ),
            ),
        ),
    ]


def make_stale_wasm_transform(target_step: str = "semantic_edit") -> Callable[[int, StepSpec, SideObservation, SideObservation], SideObservation]:
    """Negative-control hook: replay the previous successful Wasm artifact after a semantic edit."""
    previous: dict[str, SideObservation] = {}

    def _transform(_idx: int, step: StepSpec, _ref: SideObservation, cand: SideObservation) -> SideObservation:
        if step.name == target_step and "last_good" in previous:
            stale = previous["last_good"]
            return dataclasses.replace(
                cand,
                files=stale.files,
                file_bytes=dict(stale.file_bytes),
                runtime=stale.runtime,
            )
        if cand.returncode == 0 and any(f.rel_path.endswith(".wasm") for f in cand.files):
            previous["last_good"] = cand
        return cand

    return _transform


def make_missing_diagnostic_transform(target_step: str = "invalid_edit") -> Callable[[int, StepSpec, SideObservation, SideObservation], SideObservation]:
    """Negative-control hook: drop diagnostics on an invalid edit while preserving exit status."""

    def _transform(_idx: int, step: StepSpec, _ref: SideObservation, cand: SideObservation) -> SideObservation:
        if step.name == target_step:
            return dataclasses.replace(
                cand,
                diagnostics=(),
                check_diagnostics=() if cand.check_diagnostics is not None else None,
                stderr="",
            )
        return cand

    return _transform


def run_negative_control(
    kind: str,
    config: OracleConfig,
    *,
    package_dir: pathlib.Path | None = None,
    library_home_dir: pathlib.Path | None = None,
    steps: Sequence[StepSpec] | None = None,
) -> OracleReport:
    """Run the real oracle with an injected fault to verify mismatch detection."""
    if kind == "stale-wasm":
        transform = make_stale_wasm_transform("semantic_edit")
    elif kind == "missing-diagnostic":
        transform = make_missing_diagnostic_transform("invalid_edit")
    else:
        raise ValueError(f"unknown negative control: {kind!r}")

    if package_dir is not None:
        return run_oracle(
            package_dir,
            steps if steps is not None else default_mutation_steps(),
            config,
            library_home_dir=library_home_dir,
            candidate_transform=transform,
            negative_control=kind,
        )

    with tempfile.TemporaryDirectory(prefix=f"faber-oracle-nc-{kind}-") as tmp:
        consumer_dir, lib_home, default_probe = create_default_fixture(pathlib.Path(tmp))
        eff_config = config
        if not config.runtime_probe.routes and config.runtime_probe.missing_route is None:
            eff_config = dataclasses.replace(config, runtime_probe=default_probe)
        return run_oracle(
            consumer_dir,
            steps if steps is not None else default_mutation_steps(),
            eff_config,
            library_home_dir=lib_home,
            candidate_transform=transform,
            negative_control=kind,
        )


# ---------------------------------------------------------------------------
# Scenario JSON loader & CLI
# ---------------------------------------------------------------------------


def load_scenario_json(path: pathlib.Path) -> tuple[list[StepSpec], RuntimeProbe | None]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        steps = [StepSpec.from_dict(s) for s in raw]
        return steps, None
    if not isinstance(raw, dict):
        raise ValueError(f"scenario JSON must be an object or list: {path}")
    steps = [StepSpec.from_dict(s) for s in raw.get("steps", ())]
    probe = RuntimeProbe.from_dict(raw["runtime_probe"]) if raw.get("runtime_probe") is not None else None
    return steps, probe


def _parse_env_pairs(pairs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"expected KEY=VALUE for env option, got {item!r}")
        key, val = item.split("=", 1)
        out[key] = val
    return out


def _parse_route_specs(specs: Sequence[str], default_arg: str = "0") -> dict[str, str]:
    out: dict[str, str] = {}
    for item in specs:
        if "=" in item:
            route, arg = item.split("=", 1)
            out[route] = arg
        else:
            out[item] = default_arg
    return out


def format_report_summary(report: OracleReport) -> str:
    lines = [
        f"oracle_version={report.oracle_version} faber={report.faber_version} target={report.target} "
        f"negative_control={report.negative_control or 'none'}",
    ]
    for step in report.steps:
        status = "PASS" if step.passed else "FAIL"
        rt_info = ""
        if step.reference.runtime:
            rt0 = step.reference.runtime[0]
            rt_info = f" checksum={rt0.checksum}" if rt0.checksum is not None else f" rt_rc={rt0.returncode}"
        lines.append(
            f"  [{status}] step={step.step_index}:{step.step_name} "
            f"rc={step.reference.returncode}/{step.candidate.returncode} "
            f"diags={len(step.reference.diagnostics)}/{len(step.candidate.diagnostics)} "
            f"files={len(step.reference.files)}/{len(step.candidate.files)}{rt_info}"
        )
        for mm in step.mismatches:
            lines.append(f"    MISMATCH [{mm.category}]: {mm.detail}")
    lines.append(f"RESULT: {'PASS' if report.passed else 'FAIL'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=pathlib.Path, help="Package directory (defaults to built-in multi-module fixture)")
    ap.add_argument("--library-home", type=pathlib.Path, help="Optional library home directory")
    ap.add_argument("--scenario-json", type=pathlib.Path, help="Optional JSON file defining steps/mutations and runtime_probe")
    ap.add_argument("--faber", default=os.environ.get("FABER", "faber"))
    ap.add_argument("--plugin", default=os.environ.get("FABER_EMIT_WASM_BIN", os.environ.get("WASM_PLUGIN")))
    ap.add_argument("--node", default=os.environ.get("NODE", "node"))
    ap.add_argument("--target", default="wasm")
    ap.add_argument("--ref-arg", action="append", default=[], help="Extra flag passed only to reference build (repeatable)")
    ap.add_argument("--cand-arg", action="append", default=[], help="Extra flag passed only to candidate build (repeatable)")
    ap.add_argument("--ref-env", action="append", default=[], help="KEY=VAL env override for reference (repeatable)")
    ap.add_argument("--cand-env", action="append", default=[], help="KEY=VAL env override for candidate (repeatable)")
    ap.add_argument("--ref-unset-env", action="append", default=[], help="Env var to unset for reference (repeatable)")
    ap.add_argument("--cand-unset-env", action="append", default=[], help="Env var to unset for candidate (repeatable)")
    ap.add_argument("--check-diagnostics", action="store_true", help="Also run `faber check` and compare expanded diagnostics")
    ap.add_argument("--skip-runtime", action="store_true", help="Skip Node runtime probe for .wasm outputs")
    ap.add_argument("--host", action="append", default=[], help="JS host module under runtime/ (repeatable; default host.mjs)")
    ap.add_argument("--route", action="append", default=[], help="Route probe `ROUTE` or `ROUTE=ARG` (repeatable)")
    ap.add_argument("--missing-route", help="Route name probed to verify missing-route outcome")
    ap.add_argument("--no-isolate-home", action="store_true", help="Do not create isolated HOME dirs per side")
    ap.add_argument("--keep-work-dir", action="store_true", help="Retain temporary reference/candidate workspace")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument(
        "--negative-control",
        choices=("none", "stale-wasm", "missing-diagnostic"),
        default="none",
        help="Inject a deliberate fault into the candidate observation to test mismatch detection",
    )
    ap.add_argument("--json-out", type=pathlib.Path, help="Write full JSON report to this path")
    args = ap.parse_args(argv)

    if args.package is not None and args.scenario_json is None:
        steps = [StepSpec(name="single_build", description="Single clean-vs-reuse build")]
        scenario_probe = None
    elif args.scenario_json is not None:
        steps, scenario_probe = load_scenario_json(args.scenario_json)
    else:
        steps = default_mutation_steps()
        scenario_probe = None

    hosts = tuple(args.host) if args.host else (scenario_probe.hosts if scenario_probe else ("host.mjs",))
    if args.route:
        routes: tuple[str, ...] | dict[str, str] = _parse_route_specs(args.route)
    elif scenario_probe is not None:
        routes = scenario_probe.routes
    else:
        routes = ()
    missing_route = args.missing_route if args.missing_route is not None else (
        scenario_probe.missing_route if scenario_probe else None
    )
    probe = RuntimeProbe(
        hosts=hosts,
        routes=routes,
        missing_route=missing_route,
        route_arg=scenario_probe.route_arg if scenario_probe else "0",
        entry_export=scenario_probe.entry_export if scenario_probe else None,
        timeout_s=scenario_probe.timeout_s if scenario_probe else 30.0,
    )

    config = OracleConfig(
        faber_bin=args.faber,
        plugin_bin=args.plugin,
        node_bin=args.node,
        target=args.target,
        reference_args=tuple(args.ref_arg),
        candidate_args=tuple(args.cand_arg),
        reference_env=_parse_env_pairs(args.ref_env),
        candidate_env=_parse_env_pairs(args.cand_env),
        reference_unset_env=tuple(args.ref_unset_env),
        candidate_unset_env=tuple(args.cand_unset_env),
        isolate_home=not args.no_isolate_home,
        check_diagnostics=args.check_diagnostics,
        skip_runtime=args.skip_runtime,
        runtime_probe=probe,
        timeout_s=args.timeout_s,
        keep_work_dir=args.keep_work_dir,
    )

    if args.negative_control != "none":
        report = run_negative_control(
            args.negative_control,
            config,
            package_dir=args.package,
            library_home_dir=args.library_home,
            steps=steps,
        )
    elif args.package is not None:
        report = run_oracle(
            args.package,
            steps,
            config,
            library_home_dir=args.library_home,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="faber-oracle-fix-") as tmp:
            consumer_dir, lib_home, default_probe = create_default_fixture(pathlib.Path(tmp))
            if not routes and missing_route is None:
                config = dataclasses.replace(config, runtime_probe=default_probe)
            report = run_oracle(
                consumer_dir,
                steps,
                config,
                library_home_dir=lib_home,
            )

    print(format_report_summary(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
