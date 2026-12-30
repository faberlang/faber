"""Run with Faber 1.36 on PATH, including its AIR and StableHLO targets."""
import hashlib
import json
import os
from pathlib import Path
import re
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

    rope = (ROOT / "tests/rotary.air").read_bytes()
    refuse(plugin, rope.replace(b"(dim +4)", b"(dim +3)"), "invalid rotation width")
    refuse(plugin, b"+++ sexp hir\n(hir)", "missing AIR")
    refuse(plugin, air + b"\n" + air, "duplicate AIR")
    refuse(plugin, air.replace(b"+++ sexp air", b"+++ sexp air sha256:bad"), "invalid AIR marker")
    refuse(plugin, air.replace(b"(schema 1)", b"(schema 1) (schema 2)"), "duplicate AIR field")
    refuse(plugin, air.replace(b"(schema 1)", b"(schema 2)"), "schema 1")
    refuse(plugin, air.replace(b"matmul", b"unknown-op"), "unknown-op")
    refuse(plugin, air.replace(b"matmul v0", b"matmul v999"), "undefined AIR value")
    verify_scatter_add(plugin)
    verify_float_widths(plugin)


def function_block(mlir, name):
    marker = f'func.func public @"{name}"'
    start = mlir.index(marker)
    end = mlir.find("\n  func.func ", start + len(marker))
    return mlir[start:] if end == -1 else mlir[start:end]


def verify_scatter_add(plugin):
    source = ROOT / "tests/scatter_add.air"
    text = run(plugin, "emit", source).decode()
    assert run(plugin, "emit", "-", input=source.read_bytes()).decode() == text
    for name, zero, elem, ty in (
        ("scatter_add_f32", "0.000000e+00", "f32", "tensor<3x4xf32>"),
        ("scatter_add_i32", "0", "i32", "tensor<3x4xi32>"),
    ):
        body = function_block(text, name)
        init_match = re.search(
            rf"(%scatter_init\d+) = stablehlo\.constant dense<{re.escape(zero)}> : {re.escape(ty)}",
            body,
        )
        assert init_match, body
        init = init_match.group(1)
        assert f'"stablehlo.scatter"({init}, %v0, %v1)' in body, body
        assert re.search(rf"stablehlo\.add %lhs\d+, %rhs\d+ : tensor<{elem}>", body), body
        assert (
            "update_window_dims = [1], inserted_window_dims = [0], "
            "scatter_dims_to_operand_dims = [0], index_vector_dim = 1"
        ) in body, body
        assert f"({ty}, tensor<2x1xi32>, tensor<2x4x{elem}>) -> {ty}" in body, body
    print("scatter_add matches operand order, axis 0 and Sum")


def verify_float_widths(plugin):
    source = ROOT / "tests/float_widths.air"
    air = source.read_bytes()
    text = run(plugin, "emit", source).decode()
    assert run(plugin, "emit", "-", input=air).decode() == text
    for name, elem, literal in (
        ("half_literal", "f16", "0x3800"),
        ("bfloat_literal", "bf16", "0x3F00"),
        ("double_literal", "f64", "0x3FE0000000000000"),
    ):
        body = function_block(text, name)
        assert f"stablehlo.constant dense<{literal}> : tensor<{elem}>" in body, body
    for name, elem, neg_inf in (
        ("attention_f16_scale_f32", "f16", "0xFC00"),
        ("attention_bf16_scale_f32", "bf16", "0xFF80"),
        ("attention_f64_scale_f32", "f64", "0xFFF0000000000000"),
    ):
        body = function_block(text, name)
        conv = re.search(
            rf"(%v\d+) = stablehlo\.convert %v3 : \(tensor<f32>\) -> tensor<{elem}>",
            body,
        )
        assert conv, body
        scaled = conv.group(1)
        assert (
            f'"stablehlo.broadcast_in_dim"({scaled}) '
            f'<{{broadcast_dimensions = array<i64>}}> : (tensor<{elem}>) -> tensor<2x2x3x3x{elem}>'
        ) in body, body
        assert f"stablehlo.constant dense<{neg_inf}> : tensor<{elem}>" in body, body
    matching_scale = air.replace(
        b'(param v3 (source (def 1000011)) (name "scale") (ty t2)',
        b'(param v3 (source (def 1000011)) (name "scale") (ty t3)',
    )
    assert matching_scale != air
    matching_text = run(plugin, "emit", "-", input=matching_scale).decode()
    matching_body = function_block(matching_text, "attention_f64_scale_f32")
    assert "stablehlo.convert" not in matching_body, matching_body
    assert (
        '"stablehlo.broadcast_in_dim"(%v3) <{broadcast_dimensions = array<i64>}> '
        ': (tensor<f64>) -> tensor<2x2x3x3xf64>'
    ) in matching_body, matching_body
    bad_scale = air.replace(
        b'(param v3 (source (def 1000003)) (name "scale") (ty t2)',
        b'(param v3 (source (def 1000003)) (name "scale") (ty t5)',
    )
    assert bad_scale != air
    refuse(plugin, bad_scale, "expected scalar attention scale")
    print("float_widths matches f16/bf16/f64 literals, -inf and attention scale convert")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
