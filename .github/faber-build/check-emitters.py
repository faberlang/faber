"""Probe published plugins against the pinned native edge compiler, without building.

Write failures as data so publication and Corpus Lean's normal triage still run.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

REPO = "faberlang/releases"
SCHEMA_MISMATCH = re.compile(r"plugin expects [a-z]+ schema version \d+, this faber emits \d+")


def download(url):
    return subprocess.check_output(
        ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
         "--proto", "=https", "--max-time", "45", url], timeout=100, stderr=subprocess.PIPE)


def install_binary(row, triple, name, directory):
    archive = f"{row['tag_name']}-{triple}.tar.gz"
    asset = next((a for a in row["assets"] if a["name"] == archive), None)
    if not asset:
        raise ValueError(f"missing {archive}")
    data = download(f"https://github.com/{REPO}/releases/download/{row['tag_name']}/{archive}")
    if asset.get("digest") != "sha256:" + hashlib.sha256(data).hexdigest():
        raise ValueError(f"missing or incorrect SHA-256 for {archive}")
    binary = directory / name
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        member = tar.getmember("bin/" + name)
        if not member.isfile():
            raise ValueError(f"expected regular file bin/{name}")
        binary.write_bytes(tar.extractfile(member).read())
    binary.chmod(0o700)
    return binary


# Use a private target name to force external dispatch even when the edge
# compiler still has a built-in route. Preserve the plugin's real wire schemas.
ADAPTER = r"""
import json, subprocess, sys
from pathlib import Path
root = Path(__file__).parent
command, name = json.loads((root / "command.json").read_text())
args = sys.argv[1:]
if args[0] == "capabilities":
    result = subprocess.run(command + args, stdout=subprocess.PIPE)
    if result.returncode:
        sys.exit(result.returncode)
    caps = json.loads(result.stdout)
    aliases = {"ts": "typescript", "metal-text": "metal"}
    if aliases.get(caps["target"], caps["target"]) != aliases.get(name, name):
        sys.exit("unexpected plugin target " + str(caps["target"]))
    caps["target"] = "edgeprobe"
    print(json.dumps(caps))
else:
    if args[0] == "emit":
        (root / "called").touch()
    sys.exit(subprocess.call(command + args))
"""


def probe(faber, triple, item, workspace):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp).resolve()
        fixture = home / "smoke.fab"
        fixture.write_text(item["source"], encoding="utf-8")
        env = dict(HOME=str(home), PATH="/usr/bin:/bin", TMPDIR=str(home), LANG="C")
        name = item["name"]

        def run(*args):
            result = subprocess.run([faber, *args], env=env, cwd=home, timeout=180 if item["kind"] == "workspace" else 45, capture_output=True)
            if result.returncode:
                detail = (result.stderr or result.stdout).decode(errors="replace").strip().splitlines()
                raise ValueError(f"{args[0]} failed: {detail[-1][-400:] if detail else result.returncode}")
            return result.stdout

        if item["kind"] == "builtin":
            output = run("emit", "--target", name, str(fixture))
        else:
            if item["kind"] == "workspace":
                entry = (workspace / item["entry"]).resolve()
                if not entry.is_relative_to(workspace.resolve()):
                    raise ValueError("entry outside workspace")
                command = [str(faber), "run", str(entry), "--"]
            else:
                binary = install_binary(item["release"], triple, "faber-emit-" + name, home)
                command = [str(binary)]
                run("library", "install", "--link", str(binary))
            (home / "command.json").write_text(json.dumps([command, name]))
            adapter = home / "faber-emit-edgeprobe"
            adapter.write_text("#!" + sys.executable + "\n" + ADAPTER)
            adapter.chmod(0o700)
            env["PATH"] = str(home) + ":/usr/bin:/bin"
            output = run("emit", "--target", "edgeprobe", str(fixture))
            if not (home / "called").is_file():
                raise ValueError("external plugin was not called")
        if not output.strip() or item["contains"].encode() not in output:
            raise ValueError(f"missing expected {name} output")


def check(faber, sha, triple, root):
    checks = {}
    for target, item in json.loads((root / "plan.json").read_text()).items():
        result = checks[target] = dict(passed=False, tier=item["tier"], owner=item["owner"],
                                       kind=item["kind"], tag=item.get("tag", sha))
        try:
            if "error" in item:
                raise ValueError(item["error"])
            if item["kind"] == "release":
                errors = []
                for release in item["releases"]:
                    result["tag"] = release["tag_name"]
                    try:
                        probe(faber, triple, dict(item, release=release), root / "workspace")
                    except ValueError as exc:
                        # Only schema refusal permits trying an older release. Broken downloads,
                        # crashes and smoke-test regressions must remain visible to the gate.
                        if not SCHEMA_MISMATCH.search(str(exc)):
                            raise
                        errors.append(f"{release['tag_name']}: {exc}")
                        continue
                    break
                else:
                    result["tag"] = item.get("tag", sha)
                    suffix = ": " + "; ".join(errors) if errors else ""
                    raise ValueError("no compatible release" + suffix)
            else:
                probe(faber, triple, item, root / "workspace")
            result["passed"] = True
        except (KeyError, OSError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
            result["error"] = " ".join(str(exc).split())[:500]
    return dict(sha=sha, triple=triple, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("faber", type=Path)
    parser.add_argument("sha")
    parser.add_argument("triple")
    parser.add_argument("output", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    report = check(args.faber.resolve(), args.sha, args.triple, args.plan)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for target, result in report["checks"].items():
        print(f"{args.triple} {target} ({result['tier']}): {'PASS' if result['passed'] else 'FAIL (see receipt)'}")
