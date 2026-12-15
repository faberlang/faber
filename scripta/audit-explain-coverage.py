#!/usr/bin/env python3
"""Audit `faber explain` coverage against active lexer keywords and grammar glyphs.

Zero-build check: verifies that every active non-annotation keyword in
`crates/radix-lexer/src/keywords.rs` and every non-punctuation operator/glyph
in `grammar/sources/source.fg` is resolvable by `faber explain` (via `explains = [...]`,
`aliases = [...]`, or `legacy-redirects.toml` in `corpus/`).

Analysis-only by default; pass `--strict` to exit 1 when gaps exist.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EBNF = ROOT / "grammar" / "sources" / "source.fg"
KEYWORDS_RS = ROOT / "crates" / "radix-lexer" / "src" / "keywords.rs"
CORPUS = ROOT / "corpus"

PUNCTUATION = set("#%()*+,-./:?[]{}")


def load_ebnf_module():
    spec = importlib.util.spec_from_file_location(
        "ebnf_audit", ROOT / "scripta" / "audit-ebnf-vocabulary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ebnf_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


def collect_explained_terms(corpus_dir: Path) -> tuple[set[str], dict[str, list[str]]]:
    explained: set[str] = set()
    owners: dict[str, list[str]] = {}
    for p in sorted(corpus_dir.rglob("*.fab")):
        txt = p.read_text(errors="replace")
        rel = p.relative_to(ROOT).as_posix()
        m = re.search(r"^explains\s*=\s*(\[[^\n]*\])", txt, re.M)
        if m:
            try:
                terms = json.loads(m.group(1))
                for t in terms:
                    explained.add(t)
                    owners.setdefault(t, []).append(rel)
            except Exception:
                pass
        m2 = re.search(r"^aliases\s*=\s*(\[[^\n]*\])", txt, re.M)
        if m2:
            try:
                for a in json.loads(m2.group(1)):
                    explained.add(a)
            except Exception:
                pass
    for p in sorted(corpus_dir.rglob("legacy-redirects.toml")):
        d = tomllib.loads(p.read_text(errors="replace"))
        for redirect in d.get("redirects", []):
            term = redirect.get("term")
            if term:
                explained.add(term)
    return explained, owners


def audit() -> dict:
    mod = load_ebnf_module()
    explained, owners = collect_explained_terms(CORPUS)
    specs = mod.parse_keyword_specs(KEYWORDS_RS.read_text())
    active_kws = [s for s in specs if s.active and s.category != "KeywordKind::Annotation"]
    missing_kw = sorted({
        s.text for s in active_kws
        if s.text not in explained and (s.canonical or "") not in explained
    })

    ebnf_lits = mod.parse_ebnf_literals(EBNF.read_text())
    glyphs = sorted(
        g for g in ebnf_lits
        if not re.match(r"^[A-Za-z_]+$", g)
        and g not in mod.LEGACY_TERMS
        and g not in PUNCTUATION
    )
    missing_glyph = [g for g in glyphs if g not in explained]
    duplicate_owners = {t: paths for t, paths in owners.items() if len(paths) > 1}
    return {
        "explained_terms": len(explained),
        "active_keywords_checked": len(active_kws),
        "ebnf_glyphs_checked": len(glyphs),
        "missing_keywords": missing_kw,
        "missing_glyphs": missing_glyph,
        "duplicate_owners": duplicate_owners,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit faber explain coverage (zero-build).")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any gaps exist.")
    ap.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = ap.parse_args(argv)

    rep = audit()
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print("=== faber explain coverage audit ===")
        print(f"explained terms (explains + aliases + redirects): {rep['explained_terms']}")
        print(f"active keywords checked: {rep['active_keywords_checked']} | missing: {len(rep['missing_keywords'])}")
        if rep["missing_keywords"]:
            print("  missing keywords:", ", ".join(rep["missing_keywords"]))
        print(f"ebnf glyphs checked: {rep['ebnf_glyphs_checked']} | missing: {len(rep['missing_glyphs'])}")
        if rep["missing_glyphs"]:
            print("  missing glyphs:", ", ".join(rep["missing_glyphs"]))
        if rep["duplicate_owners"]:
            print(f"duplicate `explains` owners: {len(rep['duplicate_owners'])}")
            for t, ps in sorted(rep["duplicate_owners"].items()):
                print(f"  {t}: {', '.join(ps)}")

    has_gaps = bool(rep["missing_keywords"] or rep["missing_glyphs"] or rep["duplicate_owners"])
    return 1 if (args.strict and has_gaps) else 0


if __name__ == "__main__":
    sys.exit(main())
