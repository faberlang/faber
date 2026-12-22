"""Run with Faber 1.36 on PATH, including its AIR and StableHLO targets."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


# Pinned from Faber 1.36.0 so external dispatch cannot compare the plugin to itself.
REFERENCE = {
    "backward": "ca0ea940d482706558a4cb527aa0c1dc209042ca44d63bf3cf67dc9467349693",
    "control": "75a4e1a70e970299a81b5238656273fba8ba3b45305b7ea5556b7c0644321b26",
    "indexed": "86772ee4a1fa6a1792b4a330fee2e787d7f46b9dc7eafba52af7cf7487a4fd67",
    "learning": "5dc36daff0d117b6f603be3ea069f697b139fbf60b5c381dd18d9f75c3445074",
    "numerics": "a576e84bece9398e35bf53af507df7ca5468aad22b46e29bbefaf09e75c34bde",
}


def run(*args, **kwargs):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, **kwargs).stdout


def refuse(plugin, document, reason):
    result = subprocess.run([plugin, "emit", "-"], input=document, capture_output=True)
    assert result.returncode == 2 and not result.stdout, result
    error = json.loads(result.stderr)
    assert error["kind"] == "refusal" and error["target"] == "stablehlo", error
    assert reason in error["message"], error


def prepare_air(directory, source):
    # Capture the negotiated document. Inspection AIR can contain exact
    # constants that are materialized only for standalone emitters.
    alias = directory / "faber-emit-hloprobe"
    alias.write_text('''#!/bin/sh
if [ "$1" = capabilities ]; then
    faber-emit-stablehlo capabilities | sed 's/"stablehlo"/"hloprobe"/'
else
    tee "$CAPTURE" | faber-emit-stablehlo "$@"
fi
''')
    alias.chmod(0o755)
    env = dict(os.environ, PATH=str(directory) + os.pathsep + os.environ["PATH"])
    capture = directory / (source.stem + ".captured")
    env["CAPTURE"] = str(capture)
    emitted = run("faber", "emit", "-t", "hloprobe", source, env=env)
    assert hashlib.sha256(emitted).hexdigest() == REFERENCE[source.stem]
    return capture.read_bytes()


def verify(directory):
    run("faber", "check", ROOT, "--deny-warnings")
    run("faber", "build", ROOT, "-o", directory)
    plugin = directory / "faber-emit-stablehlo"
    info = json.loads(run(plugin, "capabilities"))
    assert info["standalone_air"] is True
    assert info["target"] == "stablehlo" and info["output_extension"] == "mlir"
    assert info["input_tiers"] == ["air"] and info["schema_versions"] == {"air": 1}
    assert not any(info["supports_" + key] for key in ("package", "build", "run"))

    env = dict(os.environ, PATH=str(directory) + os.pathsep + os.environ["PATH"])
    listing = run("faber", "targets", env=env)
    for name in ("backward", "control", "indexed", "learning", "numerics"):
        source = ROOT / "tests" / (name + ".fab")
        air = prepare_air(directory, source)
        expected = run("faber", "emit", "-t", "stablehlo", source, env=env)
        assert hashlib.sha256(expected).hexdigest() == REFERENCE[name], name
        assert b"stablehlo." in expected
        path = directory / (name + ".air")
        path.write_bytes(air)
        assert run(plugin, "emit", path) == expected, name
        assert run(plugin, "emit", "-", input=air) == expected, name
        if b"plugin=" in next((line for line in listing.splitlines()
                               if line.startswith(b"stablehlo ")), b""):
            for alias in ("tpu", "xla"):
                assert run("faber", "emit", "-t", alias, source, env=env) == expected, name
        print(name, "matches on file, stdin and external discovery")

    scatter = run(plugin, "emit", ROOT / "tests/scatter-add.air")
    assert b"stablehlo.scatter" in scatter
    assert b"scatter_dims_to_operand_dims = [0]" in scatter
    assert b"stablehlo.add" in scatter

    rope = (ROOT / "tests/rotary.air").read_bytes()
    refuse(plugin, rope.replace(b"(dim +4)", b"(dim +3)"), "invalid rotation width")
    refuse(plugin, b"+++ sexp hir\n(hir)", "missing AIR")
    refuse(plugin, air + b"\n" + air, "duplicate AIR")
    refuse(plugin, air.replace(b"+++ sexp air", b"+++ sexp air sha256:bad"), "invalid AIR marker")
    refuse(plugin, air.replace(b"(schema 1)", b"(schema 1) (schema 2)"), "duplicate AIR field")
    refuse(plugin, air.replace(b"(schema 1)", b"(schema 2)"), "schema 1")
    refuse(plugin, air.replace(b"matmul", b"unknown-op"), "unknown-op")
    refuse(plugin, air.replace(b"matmul v0", b"matmul v999"), "undefined AIR value")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
