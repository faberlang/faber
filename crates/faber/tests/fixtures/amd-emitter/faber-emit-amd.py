#!/usr/bin/env python3
"""Replay the standalone AMD printer protocol for recorded KIR fixtures."""
import base64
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
                "target": "amd",
                "output_extension": "ll",
                "input_tiers": ["kir"],
                "schema_versions": {"kir": 1},
                "kir_target": "amdgcn-gfx942",
            }
        )
    )
    sys.exit(0)

document = sys.stdin.buffer.read()
if not document.startswith(b"+++ sexp kir\n"):
    sys.exit("expected a canonical KIR document")

mock_refusal = os.environ.get("MOCK_AMD_REFUSAL")
if mock_refusal:
    if mock_refusal == "toolchain":
        print(
            json.dumps(
                {
                    "kind": "target_refusal",
                    "category": "toolchain",
                    "issue": "amd_toolchain_error",
                    "target": "amd",
                    "shape": "hsaco",
                    "message": "mock clang failure",
                }
            ),
            file=sys.stderr,
        )
        sys.exit(2)
    elif mock_refusal == "malformed":
        print("unpublished output")
        print(json.dumps({"kind": "target_refusal"}), file=sys.stderr)
        sys.exit(0)
    else:
        print("unpublished output")
        print(
            json.dumps(
                {
                    "kind": "target_refusal",
                    "category": "unsupported",
                    "issue": "amd_unsupported",
                    "target": "amd",
                    "shape": "mock",
                    "message": "mock AMD refusal",
                }
            ),
            file=sys.stderr,
        )
        sys.exit(0)

args = sys.argv[1:]
direct = "--direct" in args
hsaco = "--hsaco" in args
as_json = "--json" in args

if direct and as_json:
    suffix = ".direct.json"
elif hsaco and as_json:
    suffix = ".hsaco.json"
elif as_json:
    suffix = ".llvm.json"
elif direct:
    suffix = ".direct.hsaco"
elif hsaco:
    suffix = ".hsaco"
else:
    suffix = ".ll"

key = hashlib.sha256(document).hexdigest()[:16] + suffix
cache_path = pathlib.Path(__file__).with_name("printer-replies.json.xz")
with lzma.open(cache_path, "rt", encoding="utf-8") as cached:
    table = json.load(cached)

if key not in table:
    sys.exit(f"missing recorded AMD emitter reply for {key}")

entry = table[key]
code = entry.get("code", 0)
stderr_text = entry.get("stderr", "")
if stderr_text:
    sys.stderr.write(stderr_text)
if "stdout_b64" in entry:
    reply = base64.b64decode(entry["stdout_b64"])
else:
    reply = entry.get("stdout", "").encode("utf-8")

mock_invalid = os.environ.get("MOCK_AMD_INVALID")
if mock_invalid and as_json and code == 0:
    records = json.loads(reply)
    if mock_invalid == "entry":
        records[0]["dispatch"]["stages"][0]["entry"] = "absent_symbol"
    elif mock_invalid == "slot":
        records[0]["dispatch"]["stages"][0]["bindings"][0]["slot"] = 17
    elif mock_invalid == "elf" and "hsaco" in records[0]:
        records[0]["hsaco"] = list(b"NOT_ELF")
    print(json.dumps(records))
    sys.exit(0)

sys.stdout.buffer.write(reply)
sys.exit(code)
