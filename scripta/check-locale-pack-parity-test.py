#!/usr/bin/env python3
"""Fixture test for scripta/check-locale-pack-parity:
- keyword/type parity passes, new gap fails, intended omission passes, resolved omission fails
- [intrinsics] completeness fails when a translated pack misses a canonical en/la intrinsic
  (while canonical `la` may omit un-overridden intrinsics)
- verbatim English diagnostic prose fails in both translated packs and `la`, while
  pure-placeholder diagnostic fields (`{detail}`) pass."""
import subprocess
import sys
import tempfile
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-locale-pack-parity"


def run(packs, baseline=None, *, strict=False):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name, body in packs.items():
            (root / name).mkdir()
            (root / name / "pack.toml").write_text(body)
        if baseline is not None:
            (root / "pack-parity-baseline.toml").write_text(baseline)
        argv = [sys.executable, str(GATE), "--locale", str(root)]
        if strict:
            argv.append("--strict")
        r = subprocess.run(argv, capture_output=True, text=True)
        return r.returncode, r.stdout


FULL = '[keywords]\nsi = "si"\ndum = "dum"\n[types]\ntextus = "textus"\n'
SHORT = '[keywords]\nsi = "si"\n[types]\ntextus = "textus"\n'
BASE = '[intended_omissions]\n"en" = { keywords = ["dum"] }\n'

EN_WITH_INTRINSICS = (
    FULL
    + '[intrinsics]\nlongitudo = "len"\nlogsumexp = "logsumexp"\n'
    + '[diagnostics.E0475]\nmessage = "{detail}"\nhelp = "check device facts"\n'
    + '[diagnostics.E1855]\nmessage = "shaped conversion requires a numeric element"\nhelp = "use a numeric element"\n'
)
LA_PARTIAL_INTRINSICS_TRANSLATED = (
    FULL
    + '[intrinsics]\nlogsumexp = "logsumexp"\n'
    + '[diagnostics.E0475]\nmessage = "{detail}"\nhelp = "inspice res machinae"\n'
    + '[diagnostics.E1855]\nmessage = "conversio figurata elementum numericum requirit"\nhelp = "utere elemento numerico"\n'
)
DE_COMPLETE_TRANSLATED = (
    FULL
    + '[intrinsics]\nlongitudo = "länge"\nlogsumexp = "logsumexp"\n'
    + '[diagnostics.E0475]\nmessage = "{detail}"\nhelp = "Gerätedaten prüfen"\n'
    + '[diagnostics.E1855]\nmessage = "formgebundene Konvertierung erfordert ein numerisches Element"\nhelp = "verwende ein numerisches Element"\n'
)
DE_MISSING_INTRINSIC = (
    FULL
    + '[intrinsics]\nlongitudo = "länge"\n'
    + '[diagnostics.E0475]\nmessage = "{detail}"\nhelp = "Gerätedaten prüfen"\n'
    + '[diagnostics.E1855]\nmessage = "formgebundene Konvertierung erfordert ein numerisches Element"\nhelp = "verwende ein numerisches Element"\n'
)
DE_VERBATIM_EN_DIAG = (
    FULL
    + '[intrinsics]\nlongitudo = "länge"\nlogsumexp = "logsumexp"\n'
    + '[diagnostics.E0475]\nmessage = "{detail}"\nhelp = "Gerätedaten prüfen"\n'
    + '[diagnostics.E1855]\nmessage = "shaped conversion requires a numeric element"\nhelp = "verwende ein numerisches Element"\n'
)
LA_VERBATIM_EN_DIAG = (
    FULL
    + '[intrinsics]\nlogsumexp = "logsumexp"\n'
    + '[diagnostics.E0475]\nmessage = "{detail}"\nhelp = "inspice res machinae"\n'
    + '[diagnostics.E1855]\nmessage = "conversio figurata elementum numericum requirit"\nhelp = "use a numeric element"\n'
)


def main():
    cases = [
        ("parity passes", run({"la": FULL, "en": FULL}), 0, "ok"),
        ("new gap fails", run({"la": FULL, "en": SHORT}), 1, "locale/en/pack.toml [keywords] is missing `dum`"),
        ("intended omission passes", run({"la": FULL, "en": SHORT}, BASE), 0, "1 intended omissions"),
        ("resolved omission fails", run({"la": FULL, "en": FULL}, BASE), 1, "the pack now owns it: remove the line"),
        ("one pack fails closed", run({"la": FULL}), 1, ""),
        (
            "complete intrinsics + translated diagnostics + pure placeholder passes",
            run({"en": EN_WITH_INTRINSICS, "la": LA_PARTIAL_INTRINSICS_TRANSLATED, "de": DE_COMPLETE_TRANSLATED}),
            0,
            "ok",
        ),
        (
            "missing intrinsic in translated pack defers in default coding-PR mode",
            run({"en": EN_WITH_INTRINSICS, "la": LA_PARTIAL_INTRINSICS_TRANSLATED, "de": DE_MISSING_INTRINSIC}),
            0,
            "1 deferred translated gap(s)",
        ),
        (
            "missing intrinsic in translated pack fails under --strict",
            run({"en": EN_WITH_INTRINSICS, "la": LA_PARTIAL_INTRINSICS_TRANSLATED, "de": DE_MISSING_INTRINSIC}, strict=True),
            1,
            "locale/de/pack.toml [intrinsics] is missing `logsumexp`",
        ),
        (
            "retired translated intrinsic does not require a core row",
            run({"en": EN_WITH_INTRINSICS, "la": LA_PARTIAL_INTRINSICS_TRANSLATED,
                 "de": DE_COMPLETE_TRANSLATED.replace('[intrinsics]\n', '[intrinsics]\nswizzle = "swizzle"\n')}, strict=True),
            0, "ok",
        ),
        (
            "intrinsic still owned by core remains required",
            run({"en": EN_WITH_INTRINSICS.replace('[intrinsics]\n', '[intrinsics]\nswizzle = "swizzle"\n'),
                 "la": LA_PARTIAL_INTRINSICS_TRANSLATED, "de": DE_COMPLETE_TRANSLATED}, strict=True),
            1, "locale/de/pack.toml [intrinsics] is missing `swizzle`",
        ),
        (
            "unrelated translated-only intrinsic still requires an English row",
            run({"en": EN_WITH_INTRINSICS, "la": LA_PARTIAL_INTRINSICS_TRANSLATED,
                 "de": DE_COMPLETE_TRANSLATED.replace('[intrinsics]\n', '[intrinsics]\nother = "other"\n')}),
            1, "locale/en/pack.toml [intrinsics] is missing `other`",
        ),
        (
            "verbatim English diagnostic in translated pack fails",
            run({"en": EN_WITH_INTRINSICS, "la": LA_PARTIAL_INTRINSICS_TRANSLATED, "de": DE_VERBATIM_EN_DIAG}),
            1,
            "locale/de/pack.toml [diagnostics] `E1855.message` is verbatim English",
        ),
        (
            "verbatim English diagnostic in la pack fails",
            run({"en": EN_WITH_INTRINSICS, "la": LA_VERBATIM_EN_DIAG, "de": DE_COMPLETE_TRANSLATED}),
            1,
            "locale/la/pack.toml [diagnostics] `E1855.help` is verbatim English",
        ),
    ]
    bad = 0
    for name, (code, out), want_code, want_text in cases:
        if code != want_code or want_text not in out:
            bad += 1
            print(f"FAIL {name}: exit {code}, output {out!r}")
    print(f"check-locale-pack-parity-test: {len(cases) - bad}/{len(cases)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
