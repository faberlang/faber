#!/usr/bin/env python3
"""Replay the standalone Metal printer protocol for recorded KIR fixtures."""
import hashlib
import json
import lzma
import os
import pathlib
import sys

if sys.argv[1:] == ["capabilities"]:
    print(
        json.dumps(
            {
                "protocol_version": 1,
                "target": "metal",
                "output_extension": "metal",
                "input_tiers": ["kir"],
                "schema_versions": {"kir": 1},
                "kir_target": "metal",
            }
        )
    )
    sys.exit(0)

document = sys.stdin.buffer.read()
if not document.startswith(b"+++ sexp kir\n"):
    sys.exit("expected a canonical KIR document")

args = sys.argv[1:]
as_module = "--module" in args
as_json = "--json" in args
taken = []
i = 0
while i < len(args):
    if args[i] == "--taken" and i + 1 < len(args):
        taken.append(args[i + 1])
        i += 2
    else:
        i += 1

if as_module and as_json:
    suffix = ".module.json"
elif as_json:
    suffix = ".program.json"
else:
    suffix = ".metal"

taken_tag = ""
if taken:
    taken_tag = "." + hashlib.sha256(",".join(taken).encode("utf-8")).hexdigest()[:8]

key = hashlib.sha256(document).hexdigest()[:16] + taken_tag + suffix
cache_path = pathlib.Path(__file__).with_name("printer-replies.json.xz")
with lzma.open(cache_path, "rt", encoding="utf-8") as cached:
    table = json.load(cached)

if key not in table:
    sys.exit(f"missing recorded Metal emitter reply for {key}")

entry = table[key]
code = entry.get("code", 0)
stderr_text = entry.get("stderr", "")
if stderr_text:
    sys.stderr.write(stderr_text)
reply = entry.get("stdout", "").encode("utf-8")

sys.stdout.buffer.write(reply)
sys.exit(code)
