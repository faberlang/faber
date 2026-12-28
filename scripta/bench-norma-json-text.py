#!/usr/bin/env python3
"""Run the Norma JSON parser on a generated 1 MiB ASCII string payload."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_SOURCE = ROOT / "native" / "norma" / "src"
FABER = ROOT / "target" / "debug" / "faber-bare"


def main() -> int:
    if not FABER.is_file():
        raise SystemExit("missing target/debug/faber-bare; build it with `cargo build -p faber`")

    wire = '{"value":"' + ("a" * (1 << 20)) + '"}'
    source = f'''+++ toml\nlocale = "en"\n+++ faber\nimport from "./json" json_codec

fn parse_document(string wire) → json {{
    do {{
        return json_codec.parse(wire)
    }}
    catch err {{
        panic err
    }}
}}

describe "large JSON string" {{
    test "parses a 1 MiB ASCII string" {{
        let json document ← parse_document(«{wire}»)
        assert document ≡ document
    }}
}}
'''

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="json-scale-",
        suffix=".proba",
        dir=LIBRARY_SOURCE,
        delete=False,
    ) as handle:
        path = Path(handle.name)
        handle.write(source)

    try:
        completed = subprocess.run(
            [str(FABER), "test", "--device", "interpreter", str(path), "--stats"],
            cwd=ROOT,
            check=False,
        )
        return completed.returncode
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
