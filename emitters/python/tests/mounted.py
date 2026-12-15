"""Check linked and multi-file CLI execution with a mount-aware HIR producer."""
import json
import os
from pathlib import Path
import subprocess
import tempfile


PLUGIN = Path(os.environ.get("PYTHON_EMITTER", Path(__file__).resolve().parents[1] / "target/faber-emit-python")).resolve()
FABER = os.environ.get("FABER", "faber")


def run(*args, status=0):
    result = subprocess.run(args, capture_output=True, timeout=90)
    assert result.returncode == status, (args, result.stderr)
    return result


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    package = root / "suite"
    src = package / "src"
    src.mkdir(parents=True)
    (package / "faber.toml").write_text(
        '[package]\nname = "suite"\n[paths]\nsource = "src"\nentry = "main.fab"\n')
    (src / "main.fab").write_text('''import from "./tasks" * as tasks
@ cli "suite"
@ option label long "label" type string global
@ commands "work" ex tasks
main args args {}
''')
    (src / "tasks.fab").write_text(r'''import from "norma:console"
@ command "list"
fn listing() args args {
    console.out ⇇ "§\n"(args.label coalesce "plain")
}
''')

    # Capture a real package once. The route, module and function names
    # deliberately differ, and only the resolved owner selects the function.
    probe = root / "faber-emit-pyprobe"
    probe.write_text("""#!/bin/sh
set -eu
if [ "$1" = capabilities ]; then
  printf '%s\\n' "$CAPS"
else
  cp -R "$2" "$CAPTURE"
  exec "$PLUGIN" "$1" "$2"
fi
""")
    probe.chmod(0o755)
    caps = json.loads(run(PLUGIN, "capabilities").stdout)
    caps["target"] = "pyprobe"
    bundle = root / "bundle"
    env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
               CAPS=json.dumps(caps), CAPTURE=str(bundle), PLUGIN=str(PLUGIN))
    linked = subprocess.run([FABER, "emit", "--package", "-t", "pyprobe", package],
                            env=env, capture_output=True, timeout=90, check=True)
    single = root / "linked.py"
    single.write_bytes(linked.stdout)
    result = json.loads(run(PLUGIN, "build-files", bundle).stdout)
    assert sorted(item["path"] for item in result["files"]) == ["_faber_error.py", "main.py", "tasks.py"]
    for item in result["files"]:
        (root / item["path"]).write_text(item["text"])
    for entry in [single, root / result["entry"]]:
        for argv, expected in [
            (["work", "list"], b"plain\n"),
            (["--label=Blue", "work", "list"], b"Blue\n"),
            (["work", "list", "--label", "Red"], b"Red\n"),
        ]:
            actual = run("python3", entry, *argv)
            assert (actual.stdout, actual.stderr) == (expected, b"")
        assert b"work list" in run("python3", entry, "--help").stdout
        invalid = run("python3", entry, "work", "missing", status=64)
        assert not invalid.stdout and b"unknown command" in invalid.stderr

    metadata = bundle / "package.json"
    graph = json.loads(metadata.read_text())
    sibling = next(row for row in graph["modules"] if row["source"] != graph["entry"])
    sibling["segments"] = ["other"]
    metadata.write_text(json.dumps(graph))
    invalid = run(PLUGIN, "build-files", bundle, status=2)
    assert not invalid.stdout and json.loads(invalid.stderr)["issue"] == "python_unsupported"
    print("Mounted command identity, options, help and refusals passed")
