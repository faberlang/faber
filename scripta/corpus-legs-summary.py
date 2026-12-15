#!/usr/bin/env python3
"""Summarise the leg logs written by scripta/corpus-legs.

usage: scripta/corpus-legs-summary.py DIR [TARGET...]
       scripta/corpus-legs-summary.py --baseline BASE_DIR DIR [TARGET...]

For each <target>.jsonl in DIR prints the run summary and every case whose
status is not pass, refused or not-applicable. Run verdicts live in these logs, not in git.

A recorded baseline run is compared against a candidate run with
scripta/corpus-legs-compare.py BASE_DIR DIR [TARGET...], or through the
--baseline option here, which delegates to it.
"""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

OK = ("pass", "refused", "not-applicable")
KEYS = ("cases", "passed", "refused", "failed", "not_applicable")


def summarise(path):
    summary = None
    rows = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("type") == "summary":
                summary = row
            elif "case" in row and row.get("status") not in OK:
                rows.append(row)
    return summary, rows


def main(argv):
    if argv and argv[0] == "--baseline":
        if len(argv) < 3:
            print(__doc__.strip(), file=sys.stderr)
            return 2
        compare = Path(__file__).with_name("corpus-legs-compare.py")
        return subprocess.call(
            [sys.executable, str(compare), argv[1], argv[2], *argv[3:]]
        )
    if not argv:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    out = argv[0]
    wanted = set(argv[1:])
    status = 0
    for path in sorted(glob.glob(os.path.join(out, "*.jsonl"))):
        target = os.path.basename(path)[: -len(".jsonl")]
        if wanted and target not in wanted:
            continue
        summary, rows = summarise(path)
        if summary is None:
            print(f"{target} NO SUMMARY (timeout or crash; see {target}.err)")
            status = 1
        else:
            print(target, {k: summary[k] for k in KEYS if k in summary})
            if summary.get("failed"):
                status = 1
        for row in rows:
            case = row["case"].replace("corpus/", "")
            print("   ", row.get("status"), case, "|", str(row.get("reason"))[:120])
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
