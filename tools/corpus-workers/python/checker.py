"""In-process Python syntax, bytecode, and multi-file package import checker.

Validates emitted single-file and ``package_files_v1`` Python bundles via
``ast.parse()`` and ``compile(..., dont_inherit=True)`` without executing
untrusted module top-level code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import posixpath
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SHARED_ERROR_MODULE = "_faber_error"
SHARED_ERROR_FILE = "_faber_error.py"

_STDLIB_MODULES: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset())


@dataclass(slots=True)
class ModuleInfo:
    path: str
    module: str
    is_package: bool
    tree: ast.Module
    exports: set[str] = field(default_factory=set)
    open_exports: bool = False
    explicit_all: Optional[set[str]] = None


def toolchain_id(typechecker_name: Optional[str] = None) -> str:
    ver = f"python-{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if typechecker_name:
        return f"{ver}+{typechecker_name}"
    return ver


def probe_typechecker(
    mode: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Resolve ``--typecheck`` mode to ``(name, binary_path)`` or ``(None, None)``."""
    if not mode or mode == "none":
        return None, None
    candidates = ("pyright", "mypy") if mode == "auto" else (mode,)
    for name in candidates:
        found = shutil.which(name)
        if found:
            return name, found
    return None, None


def _normalize_rel_path(raw: str) -> Optional[str]:
    if not raw or "\x00" in raw or "\\" in raw:
        return None
    if raw.startswith("/"):
        return None
    norm = posixpath.normpath(raw)
    if norm in ("", ".") or norm == ".." or norm.startswith("../"):
        return None
    return norm


def _module_name_for_path(norm_path: str) -> tuple[str, bool]:
    """Return ``(dotted_module_name, is_package)`` for a normalized ``.py`` path."""
    if not norm_path.endswith(".py"):
        raise ValueError(f"not a Python source path: {norm_path}")
    stem = norm_path[:-3]
    if stem == "__init__":
        return "", True
    if stem.endswith("/__init__"):
        return stem[:-9].replace("/", "."), True
    return stem.replace("/", "."), False


def _format_syntax_error(path: str, exc: SyntaxError) -> str:
    line = exc.lineno if exc.lineno is not None else 0
    col = exc.offset if exc.offset is not None else 0
    msg = exc.msg or str(exc)
    detail = f"{path}:{line}:{col}: {type(exc).__name__}: {msg}"
    if exc.text:
        detail += f"\n  {exc.text.rstrip()}"
    return detail


def _target_names(node: ast.expr, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _target_names(node.value, out)


def _extract_literal_all(node: ast.expr) -> Optional[set[str]]:
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return None
    names: set[str] = set()
    for elt in node.elts:
        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
            return None
        names.add(elt.value)
    return names


def _collect_exports(tree: ast.Module) -> tuple[set[str], bool, Optional[set[str]]]:
    """Collect module-level bound names conservatively without executing code."""
    exports: set[str] = set()
    open_exports = False
    explicit_all: Optional[set[str]] = None

    def visit_stmts(stmts: Sequence[ast.stmt]) -> None:
        nonlocal open_exports, explicit_all
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                exports.add(stmt.name)
                if stmt.name == "__getattr__":
                    open_exports = True
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    exports.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name == "*":
                        open_exports = True
                    else:
                        exports.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        lit = _extract_literal_all(stmt.value)
                        if lit is None:
                            open_exports = True
                        else:
                            explicit_all = lit
                    _target_names(target, exports)
            elif isinstance(stmt, ast.AnnAssign):
                _target_names(stmt.target, exports)
                if (
                    isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "__all__"
                    and stmt.value is not None
                ):
                    lit = _extract_literal_all(stmt.value)
                    if lit is None:
                        open_exports = True
                    else:
                        explicit_all = lit
            elif isinstance(stmt, ast.AugAssign):
                _target_names(stmt.target, exports)
                if isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__":
                    open_exports = True
            elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
                exports.add(stmt.name.id)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                visit_stmts(stmt.body)
                visit_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        _target_names(item.optional_vars, exports)
                visit_stmts(stmt.body)
            elif isinstance(stmt, ast.Try) or (
                hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
            ):
                visit_stmts(stmt.body)
                for handler in stmt.handlers:
                    if handler.name:
                        exports.add(handler.name)
                    visit_stmts(handler.body)
                visit_stmts(stmt.orelse)
                visit_stmts(stmt.finalbody)
            elif isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    visit_stmts(case.body)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                if (
                    isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id in ("exec", "globals")
                ):
                    open_exports = True

    visit_stmts(tree.body)
    return exports, open_exports, explicit_all


def _module_defines_name(info: ModuleInfo, name: str) -> bool:
    if info.open_exports:
        return True
    if info.explicit_all is not None and name in info.explicit_all:
        return True
    return name in info.exports


def _resolve_relative_base(info: ModuleInfo, level: int) -> Optional[str]:
    """Resolve ``from ... import`` package anchor for ``level >= 1``.

    Returns ``None`` if ``level`` climbs above the bundle root.
    """
    if info.is_package:
        parts = info.module.split(".") if info.module else []
    else:
        parts = info.module.split(".")[:-1]
    ascend = level - 1
    if ascend > len(parts):
        return None
    if ascend == 0:
        return ".".join(parts)
    return ".".join(parts[: len(parts) - ascend])


def _bundle_roots(modules: Mapping[str, ModuleInfo]) -> set[str]:
    roots: set[str] = set()
    for name in modules:
        if name:
            roots.add(name.split(".", 1)[0])
    return roots


def _known_package_prefixes(modules: Mapping[str, ModuleInfo]) -> set[str]:
    prefixes: set[str] = set()
    for name in modules:
        parts = name.split(".")
        for i in range(1, len(parts)):
            prefixes.add(".".join(parts[:i]))
    return prefixes


def _check_bundle_imports(modules: Mapping[str, ModuleInfo]) -> list[str]:
    errors: list[str] = []
    roots = _bundle_roots(modules)
    prefixes = _known_package_prefixes(modules)

    for mod in modules.values():
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = alias.name
                    root = target.split(".", 1)[0]
                    if root == SHARED_ERROR_MODULE and SHARED_ERROR_MODULE not in modules:
                        errors.append(
                            f"{mod.path}:{node.lineno}: ImportError: missing shared error module `{SHARED_ERROR_FILE}`"
                        )
                    elif root in roots and root not in _STDLIB_MODULES:
                        if target not in modules and target not in prefixes:
                            errors.append(
                                f"{mod.path}:{node.lineno}: ImportError: module `{target}` not found in bundle"
                            )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    anchor = _resolve_relative_base(mod, node.level)
                    dots = "." * node.level
                    spec = f"{dots}{node.module or ''}"
                    if anchor is None:
                        errors.append(
                            f"{mod.path}:{node.lineno}: ImportError: relative import `{spec}` escapes bundle root"
                        )
                        continue
                    if node.module:
                        target = f"{anchor}.{node.module}" if anchor else node.module
                    else:
                        target = anchor
                    if target and target not in modules and target not in prefixes:
                        errors.append(
                            f"{mod.path}:{node.lineno}: ImportError: relative import `{spec}` -> `{target}` not found in bundle"
                        )
                        continue
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        sub = f"{target}.{alias.name}" if target else alias.name
                        if sub in modules or sub in prefixes:
                            continue
                        target_info = modules.get(target)
                        if target_info is None:
                            errors.append(
                                f"{mod.path}:{node.lineno}: ImportError: cannot import `{alias.name}` from `{spec}`"
                            )
                        elif not _module_defines_name(target_info, alias.name):
                            errors.append(
                                f"{mod.path}:{node.lineno}: ImportError: cannot import name `{alias.name}` from `{target_info.path}`"
                            )
                else:
                    target = node.module or ""
                    root = target.split(".", 1)[0]
                    if root == SHARED_ERROR_MODULE:
                        if target != SHARED_ERROR_MODULE or SHARED_ERROR_MODULE not in modules:
                            errors.append(
                                f"{mod.path}:{node.lineno}: ImportError: missing shared error module `{SHARED_ERROR_FILE}`"
                            )
                            continue
                        err_info = modules[SHARED_ERROR_MODULE]
                        for alias in node.names:
                            if alias.name != "*" and not _module_defines_name(err_info, alias.name):
                                errors.append(
                                    f"{mod.path}:{node.lineno}: ImportError: cannot import name `{alias.name}` from `{err_info.path}`"
                                )
                    elif root in roots and root not in _STDLIB_MODULES:
                        if target not in modules and target not in prefixes:
                            errors.append(
                                f"{mod.path}:{node.lineno}: ImportError: module `{target}` not found in bundle"
                            )
                            continue
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            sub = f"{target}.{alias.name}"
                            if sub in modules or sub in prefixes:
                                continue
                            target_info = modules.get(target)
                            if target_info is not None and not _module_defines_name(
                                target_info, alias.name
                            ):
                                errors.append(
                                    f"{mod.path}:{node.lineno}: ImportError: cannot import name `{alias.name}` from `{target_info.path}`"
                                )
    return errors


def _run_typechecker(
    name: str,
    binary: str,
    files: Sequence[tuple[str, bytes]],
    timeout_ms: int,
) -> tuple[bool, str]:
    timeout_s = max(1.0, (timeout_ms / 1000.0) if timeout_ms > 0 else 30.0)
    with tempfile.TemporaryDirectory(prefix="faber-pycheck-") as tmp:
        root = Path(tmp)
        py_paths: list[str] = []
        for rel_path, raw in files:
            dest = root / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            if rel_path.endswith(".py"):
                py_paths.append(rel_path)
        if not py_paths:
            return True, ""
        if name == "mypy":
            cmd = [binary, "--no-color-output", "--ignore-missing-imports", *py_paths]
        else:
            cmd = [binary, *py_paths]
        try:
            proc = subprocess.run(
                cmd,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"{name} timed out after {int(timeout_s * 1000)} ms"
        except OSError as exc:
            return False, f"failed to execute {name}: {exc}"
        if proc.returncode == 0:
            return True, ""
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return False, out or f"{name} exited with status {proc.returncode}"


def _response(
    job_id: str,
    *,
    ok: bool,
    phase: str,
    diagnostics: str,
    timing_ms: int,
    refusal_class: Optional[str] = None,
    refusal_feature: Optional[str] = None,
    exit_code: Optional[int] = None,
    stdout: bytes = b"",
    stderr: bytes = b"",
) -> dict[str, Any]:
    """Build a dict matching ``TargetJobResponse`` in ``corpus/mesh/protocol.rs``."""
    return {
        "job_id": job_id,
        "ok": ok,
        "phase": phase,
        "refusal_class": refusal_class,
        "refusal_feature": refusal_feature,
        "diagnostics": diagnostics,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "files": [],
        "timing_ms": timing_ms,
    }


def check_target_job(
    req: Mapping[str, Any],
    *,
    typecheck_name: Optional[str] = None,
    typecheck_bin: Optional[str] = None,
) -> dict[str, Any]:
    """Check one ``TargetJobRequest`` in-process and return ``TargetJobResponse``."""
    started = time.monotonic()
    job_id = str(req.get("job_id", ""))
    tier = req.get("tier")
    raw_files = req.get("files")

    def elapsed_ms() -> int:
        return max(0, int((time.monotonic() - started) * 1000))

    if tier != "check":
        return _response(
            job_id,
            ok=False,
            phase="check",
            refusal_class="unsupported",
            refusal_feature=f"tier:{tier}",
            diagnostics=f"python check worker only supports tier `check`, got `{tier}`",
            timing_ms=elapsed_ms(),
        )
    if not isinstance(raw_files, list) or not raw_files:
        return _response(
            job_id,
            ok=False,
            phase="check",
            diagnostics="TargetJobRequest.files must be a non-empty list",
            timing_ms=elapsed_ms(),
        )

    errors: list[str] = []
    py_sources: list[tuple[str, bytes]] = []
    modules: dict[str, ModuleInfo] = {}

    for item in raw_files:
        if not isinstance(item, Mapping):
            errors.append("invalid ArtifactFile entry (expected map)")
            continue
        raw_path = item.get("path")
        content = item.get("content")
        if not isinstance(raw_path, str):
            errors.append("ArtifactFile.path must be a string")
            continue
        norm_path = _normalize_rel_path(raw_path)
        if norm_path is None:
            errors.append(f"invalid or escaping bundle path: {raw_path!r}")
            continue
        if isinstance(content, str):
            raw_bytes = content.encode("utf-8")
            src = content
        elif isinstance(content, (bytes, bytearray)):
            raw_bytes = bytes(content)
            src = None
        else:
            errors.append(f"{norm_path}: ArtifactFile.content must be str or bytes")
            continue

        if not norm_path.endswith(".py"):
            continue
        py_sources.append((norm_path, raw_bytes))
        if src is None:
            try:
                src = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                errors.append(f"{norm_path}: UnicodeDecodeError: {exc}")
                continue
        try:
            tree = ast.parse(src, filename=norm_path)
        except SyntaxError as exc:
            errors.append(_format_syntax_error(norm_path, exc))
            continue
        try:
            compile(src, norm_path, "exec", dont_inherit=True)
        except SyntaxError as exc:
            errors.append(_format_syntax_error(norm_path, exc))
            continue
        except (ValueError, TypeError) as exc:
            errors.append(f"{norm_path}: {type(exc).__name__}: {exc}")
            continue

        mod_name, is_pkg = _module_name_for_path(norm_path)
        exports, open_exports, explicit_all = _collect_exports(tree)
        modules[mod_name] = ModuleInfo(
            path=norm_path,
            module=mod_name,
            is_package=is_pkg,
            tree=tree,
            exports=exports,
            open_exports=open_exports,
            explicit_all=explicit_all,
        )

    if not py_sources and not errors:
        errors.append("no `.py` files present in TargetJobRequest.files")

    if len(py_sources) > 1 and not errors:
        errors.extend(_check_bundle_imports(modules))

    if errors:
        return _response(
            job_id,
            ok=False,
            phase="check",
            diagnostics="\n".join(errors),
            timing_ms=elapsed_ms(),
        )

    if typecheck_name and typecheck_bin:
        timeout_ms = req.get("timeout_ms")
        ok, diag = _run_typechecker(
            typecheck_name,
            typecheck_bin,
            py_sources,
            int(timeout_ms) if isinstance(timeout_ms, int) else 30000,
        )
        if not ok:
            return _response(
                job_id,
                ok=False,
                phase="typecheck",
                diagnostics=diag,
                timing_ms=elapsed_ms(),
            )

    return _response(
        job_id,
        ok=True,
        phase="check",
        diagnostics="",
        timing_ms=elapsed_ms(),
    )
