"""Mechanical verification guard for `faber:explain-only` pull requests.

Enforces three invariants on comment-only explanation PRs without invoking an LLM:
1. Scope lock: only existing `.fab` files are modified (no non-`.fab` edits, adds, or deletes).
2. Lex equivalence: `faber debug lex` produces identical `frontmatter` and non-comment
   token streams before vs. after, with zero lexer errors and zero inline `#` comments (`E0085`).
3. Compiler check: `faber check` passes on every touched package (nearest `faber.toml`) or file.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

EXPLAIN_ONLY_LABEL = "faber:explain-only"
_SYMBOL_RE = re.compile(r"Symbol\(\d+\)")
_LINKED_ISSUE_RE = re.compile(
    r"(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|refs?)\s+#(\d+)\b",
    re.IGNORECASE,
)
_BRANCH_ISSUE_RE = re.compile(r"(?:agent|shipyard)/issue-(\d+)\b")


def linked_issue_numbers(body: str, head_ref: str) -> list[int]:
    nums: list[int] = []
    bm = _BRANCH_ISSUE_RE.search(head_ref or "")
    if bm:
        nums.append(int(bm.group(1)))
    for m in _LINKED_ISSUE_RE.finditer(body or ""):
        n = int(m.group(1))
        if n not in nums:
            nums.append(n)
    return nums


def is_explain_only_pr(pr_meta: dict, repo: str, fetch_issue) -> bool:
    pr_labels = {
        (lb.get("name") if isinstance(lb, dict) else lb)
        for lb in (pr_meta.get("labels") or [])
    }
    if EXPLAIN_ONLY_LABEL in pr_labels:
        return True
    for num in linked_issue_numbers(pr_meta.get("body") or "", pr_meta.get("headRefName") or "")[:3]:
        issue = fetch_issue(repo, num)
        if not isinstance(issue, dict):
            continue
        iss_labels = {
            (lb.get("name") if isinstance(lb, dict) else lb)
            for lb in (issue.get("labels") or [])
        }
        if EXPLAIN_ONLY_LABEL in iss_labels:
            return True
    return False


def find_faber_bin() -> str | None:
    override = (os.environ.get("FABER_BIN") or "").strip()
    if override and Path(override).is_file() and os.access(override, os.X_OK):
        return override
    on_path = shutil.which("faber")
    if on_path:
        return on_path
    for cand in (Path("/usr/local/bin/faber"), Path.home() / ".faber/bin/faber"):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _line_number(raw_bytes: bytes, byte_offset: int) -> int:
    return raw_bytes[:max(0, byte_offset)].count(b"\n") + 1


def lex_code_signature(faber_bin: str, file_path: Path, raw_bytes: bytes) -> dict:
    proc = subprocess.run(
        [faber_bin, "debug", "lex", str(file_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:400]
        raise RuntimeError(f"faber debug lex failed for {file_path.name}: {err}")
    doc = json.loads(proc.stdout)
    body_offset = int(doc.get("body_byte_offset") or 0)
    body = raw_bytes[body_offset:]
    inline_comments = []
    code_tokens = []
    eof_end = 0
    for tok in doc.get("tokens") or []:
        kind = tok.get("kind") or ""
        span = tok.get("span") or [0, 0]
        start, end = int(span[0]), int(span[1])
        if end > eof_end:
            eof_end = end
        line_no = _line_number(raw_bytes, body_offset + start)
        if kind.startswith("InlineLineComment"):
            inline_comments.append((line_no, body[start:end].decode("utf-8", errors="replace")))
            continue
        if kind.startswith("LineComment") or kind == "Newline":
            continue
        norm_kind = _SYMBOL_RE.sub("Symbol(_)", kind)
        text = body[start:end].decode("utf-8", errors="replace")
        code_tokens.append((norm_kind, text, line_no))
    leading_sections = raw_bytes[:body_offset]
    trailing_sections = raw_bytes[body_offset + eof_end:].lstrip(b"\r\n")
    return {
        "frontmatter": doc.get("frontmatter"),
        "errors": doc.get("errors") or [],
        "inline_comments": inline_comments,
        "code_tokens": code_tokens,
        "leading_sections": leading_sections,
        "trailing_sections": trailing_sections,
    }


def _package_target(fab_path: Path, repo_root: Path) -> Path:
    root_resolved = repo_root.resolve()
    cur = fab_path.resolve().parent
    while True:
        if (cur / "faber.toml").is_file():
            return cur
        if cur == root_resolved or cur.parent == cur:
            break
        cur = cur.parent
    return fab_path.resolve()


def _git_show_bytes(base_ref: str, rel_path: str, repo_root: Path) -> bytes | None:
    proc = subprocess.run(
        ["git", "show", f"{base_ref}:{rel_path}"],
        cwd=str(repo_root),
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def verify_explain_pr(
    faber_bin: str,
    base_ref: str,
    changed_files: list[str],
    repo_root: Path,
) -> tuple[list[dict], list[str]]:
    """Return `(findings, checked_fab_files)` for an explain-only PR.

    Each finding is `{path, line, title, detail}`.
    """
    findings: list[dict] = []
    fab_files: list[str] = []

    if not changed_files:
        return findings, fab_files

    for rel in changed_files:
        norm = rel.lstrip("./")
        if not norm.endswith(".fab"):
            findings.append({
                "path": norm,
                "line": None,
                "title": "Non-.fab file modified in explain-only PR",
                "detail": (
                    "`faber:explain-only` PRs may only modify `.fab` source files. "
                    "Revert changes to this file."
                ),
            })
            continue
        full = repo_root / norm
        if not full.is_file():
            findings.append({
                "path": norm,
                "line": None,
                "title": "Deleted .fab file in explain-only PR",
                "detail": "`faber:explain-only` PRs must not delete `.fab` files.",
            })
            continue
        base_bytes = _git_show_bytes(base_ref, norm, repo_root)
        if base_bytes is None:
            findings.append({
                "path": norm,
                "line": None,
                "title": "Newly added .fab file in explain-only PR",
                "detail": "`faber:explain-only` PRs may only comment existing `.fab` files.",
            })
            continue
        fab_files.append(norm)

        head_bytes = full.read_bytes()
        with tempfile.TemporaryDirectory(prefix="faber-explain-lex-") as td:
            base_tmp = Path(td) / "base.fab"
            base_tmp.write_bytes(base_bytes)
            before = lex_code_signature(faber_bin, base_tmp, base_bytes)
        after = lex_code_signature(faber_bin, full, head_bytes)

        if before["errors"]:
            findings.append({
                "path": norm,
                "line": None,
                "title": "Base revision has lexer errors",
                "detail": f"`faber debug lex` reported lexer error(s) in the base revision: {str(before['errors'][:3])[:300]}",
            })
            continue

        if after["errors"]:
            findings.append({
                "path": norm,
                "line": None,
                "title": "Lexer error introduced in explain-only PR",
                "detail": f"`faber debug lex` reported lexer error(s): {str(after['errors'][:3])[:300]}",
            })
            continue

        if after["inline_comments"]:
            first_line = after["inline_comments"][0][0]
            lines = ", ".join(str(ln) for ln, _ in after["inline_comments"][:5])
            findings.append({
                "path": norm,
                "line": first_line,
                "title": "Inline `#` comment after code (`E0085`)",
                "detail": (
                    f"Faber only allows line-start `#` comments (inline `#` after code is `E0085`). "
                    f"Move comment(s) onto their own line(s) above the code (line(s): {lines})."
                ),
            })

        if before["frontmatter"] != after["frontmatter"]:
            findings.append({
                "path": norm,
                "line": 1,
                "title": "Frontmatter modified in explain-only PR",
                "detail": (
                    f"File frontmatter changed from `{before['frontmatter']}` to `{after['frontmatter']}`. "
                    "Frontmatter must remain byte-equivalent in `faber:explain-only` PRs."
                ),
            })

        if before["leading_sections"] != after["leading_sections"] or before["trailing_sections"] != after["trailing_sections"]:
            findings.append({
                "path": norm,
                "line": None,
                "title": "Non-code section modified in explain-only PR",
                "detail": (
                    "A document section outside the `+++ faber` body (frontmatter, `+++ text stdin/stdout`, `+++ faber test`, or IR section) changed. "
                    "`faber:explain-only` PRs must leave all non-code sections untouched."
                ),
            })

        before_seq = [(k, t) for k, t, _ in before["code_tokens"]]
        after_seq = [(k, t) for k, t, _ in after["code_tokens"]]
        if before_seq != after_seq:
            diff_line = None
            detail = "Executable token stream changed."
            for idx, (b_tok, a_tok) in enumerate(zip(before["code_tokens"], after["code_tokens"])):
                if (b_tok[0], b_tok[1]) != (a_tok[0], a_tok[1]):
                    diff_line = a_tok[2]
                    detail = (
                        f"First non-comment token mismatch at token #{idx} (line {diff_line}): "
                        f"expected `{b_tok[1]}` ({b_tok[0]}), found `{a_tok[1]}` ({a_tok[0]}). "
                        "`faber:explain-only` PRs must not modify executable code."
                    )
                    break
            else:
                if len(after["code_tokens"]) > len(before["code_tokens"]):
                    extra = after["code_tokens"][len(before["code_tokens"])]
                    diff_line = extra[2]
                    detail = (
                        f"Extra non-comment token `{extra[1]}` ({extra[0]}) at line {diff_line}. "
                        "`faber:explain-only` PRs must not add executable code."
                    )
                else:
                    missing = before["code_tokens"][len(after["code_tokens"])]
                    diff_line = missing[2]
                    detail = (
                        f"Missing non-comment token `{missing[1]}` ({missing[0]}) from base line {diff_line}. "
                        "`faber:explain-only` PRs must not remove executable code."
                    )
            findings.append({
                "path": norm,
                "line": diff_line,
                "title": "Executable code changed in explain-only PR",
                "detail": detail,
            })

    # Run `faber check` on each unique touched package or standalone file.
    targets: list[tuple[Path, str]] = []
    seen_targets: set[Path] = set()
    for norm in fab_files:
        target = _package_target(repo_root / norm, repo_root)
        if target not in seen_targets:
            seen_targets.add(target)
            targets.append((target, norm))

    for target, rep_file in targets:
        proc = subprocess.run(
            [faber_bin, "check", str(target)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            diag = (proc.stderr or proc.stdout).strip()[:600]
            findings.append({
                "path": rep_file,
                "line": None,
                "title": "`faber check` failed",
                "detail": f"`faber check {target.relative_to(repo_root.resolve()) if target.is_relative_to(repo_root.resolve()) else target}` failed:\n```\n{diag}\n```",
            })

    return findings, fab_files
