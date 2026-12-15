"""Run relevant no-build Radix gates on the proposed hand-in before Cargo."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def gates(files):
    yield "check-tracked-file-size"
    if any(path.endswith(".fab") for path in files):
        yield "check-fab-blank-lines.py"
    if any(path.endswith(".rs") or path == "scripta/toolchain-tests.list" for path in files):
        yield "check-unwired-tests"
        yield "check-toolchain-test-list"
    if any(path.startswith(("crates/radix-diagnostics/", "locale/", "docs/design/diagnostic-code-allocation.tsv"))
           for path in files):
        yield "check-diagnostic-registry.py"
        yield "check-diagnostic-prose-style.py --all"
        yield "locale-pack-tool.py validate --all"
    if any(path.startswith(("crates/radix-mir-lower/",
                            "scripta/inventory-mir-unsupported", "scripta/mir-unsupported-inventory.md"))
           for path in files):
        yield "inventory-mir-unsupported.py --check"


def main():
    files = sys.stdin.read().splitlines()
    failed = []
    # CI scans tracked paths. Include new files and deletions without staging
    # the agent's work or changing the index used by the enclosing proof.
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp).resolve() / "index"))
        subprocess.run(["git", "read-tree", "HEAD"], env=env, check=True)
        deleted = subprocess.check_output(["git", "ls-files", "--deleted", "-z"], env=env)
        if deleted:
            subprocess.run(["git", "update-index", "--force-remove", "-z", "--stdin"],
                           env=env, input=deleted, check=True)
        subprocess.run(["git", "add", "--intent-to-add", "--", "."], env=env, check=True)
        for gate in gates(files):
            script, *args = gate.split()
            print(f"check-changed: {gate}", flush=True)
            if subprocess.run([sys.executable, f"scripta/{script}", *args], env=env).returncode:
                failed.append(gate)
    if failed:
        sys.exit("check-changed: failed static checks: " + ", ".join(failed))


if __name__ == "__main__":
    main()
