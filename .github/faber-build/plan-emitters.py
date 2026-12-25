"""Freeze the official emitter inventory once for both native edge runners."""
import base64
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

STABLE = {"rust", "python", "typescript", "go", "metal", "cuda"}
NAME = re.compile(r"[a-z][a-z0-9_-]*")
ALIASES = {"ts": "typescript", "metal-text": "metal"}
BUILTINS = ("python", "typescript", "go", "c", "swift")
SCALAR = "main {\n    let int n ← 4217\n}\n"
KERNEL = "@ public\nkernel addita(tf32[256] a, tf32[256] b) → tf32[256] {\n    return a + b\n}\n"


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path], timeout=60))


def repositories():
    page = 1
    while True:
        rows = api(f"installation/repositories?per_page=100&page={page}")["repositories"]
        for row in rows:
            if not row["archived"] and re.fullmatch(r"faberlang/faber-emit-[a-z][a-z0-9_-]*", row["full_name"]):
                yield row["full_name"]
        if len(rows) < 100:
            return
        page += 1


def releases():
    rows = subprocess.check_output(["gh", "api", "--paginate", "--slurp",
                                    "repos/faberlang/releases/releases?per_page=100"], timeout=90)
    candidates = {}
    for page in json.loads(rows):
        for row in page:
            m = re.fullmatch(r"faber-emit-([a-z][a-z0-9_-]*)-v(\d+)\.(\d+)\.(\d+)", row["tag_name"])
            if not m or row["draft"] or row["prerelease"]:
                continue
            name = m[1]
            version = tuple(map(int, m.groups()[1:]))
            candidates.setdefault(name, []).append((version, dict(tag_name=row["tag_name"], assets=[
                dict(name=a["name"], digest=a.get("digest")) for a in row["assets"]])))
    return {name: [row for _, row in sorted(entries, key=lambda entry: entry[0], reverse=True)]
            for name, entries in candidates.items()}


def contract(config, member=None):
    if not isinstance(config, dict) or config.get("tier", "preview") not in ("stable", "preview", "experimental"):
        raise ValueError("invalid maturity")
    source = config.get("source", "main { }\n")
    if "fixture" in config:
        path = (member / config["fixture"]).resolve()
        if not path.is_relative_to(member.resolve()):
            raise ValueError("fixture outside member")
        source = path.read_text()
    marker = config.get("contains", "")
    if not isinstance(source, str) or not source.strip() or not isinstance(marker, str):
        raise ValueError("invalid fixture")
    return dict(source=source, contains=marker, tier=config.get("tier", "preview"))


def plan(workspace, revision, plugins, repos, read_contract):
    result = {}
    for target in BUILTINS:
        result[target] = dict(owner="faberlang/faber", kind="builtin", tier="preview", name=target,
                              source=SCALAR, contains="4217")
    members = tomllib.loads((workspace / "faber.toml").read_text())["workspace"]["members"]
    for name in members:
        if not NAME.fullmatch(name):
            raise ValueError("invalid workspace member")
        root = workspace / name
        target = ALIASES.get(name, name)
        item = result[target] = dict(owner="faberlang/faber", kind="workspace", name=name,
                                     tier="preview", tag=revision)
        try:
            path = root / "edge-probe.json"
            item.update(contract(json.loads(path.read_text()) if path.exists() else {}, root))
            paths = tomllib.loads((root / "faber.toml").read_text())["paths"]
            entry = (root / paths["source"] / paths["entry"]).resolve()
            item["entry"] = str(entry.relative_to(workspace.resolve()))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            item["error"] = str(exc)
    for repo in sorted(set(repos) | {"faberlang/faber-emit-" + name for name in plugins}):
        name = repo.removeprefix("faberlang/faber-emit-")
        target = ALIASES.get(name, name)
        # A scaffolding repository must not displace a working route before its first release.
        if name not in plugins and (target in result or target == "metal"):
            continue
        previous = result.get(target, {})
        # A published plugin owns the default route. Retain a distinct
        # receipt for its public source counterpart at the compiler SHA.
        if previous.get("kind") == "workspace":
            alternate = "workspace-" + target
            if alternate in result:
                raise ValueError(f"duplicate provider key: {alternate}")
            result[alternate] = previous
        item = result[target] = dict(owner=repo, kind="release", name=name, tier="preview")
        try:
            spec = read_contract(repo)
            if spec is None:
                # During extraction use the in-tree smoke input until the owner adopts the contract.
                spec = {key: previous[key] for key in ("source", "contains", "tier") if key in previous}
                if target == "cuda":
                    spec.update(source=KERNEL, contains=".entry ")
                if target == "metal":
                    spec.update(source=KERNEL, contains="kernel void ")
                if target == "rust":
                    spec.update(contains="fn main(")
            item.update(contract(spec))
            item["releases"] = plugins[name]
            item["tag"] = plugins[name][0]["tag_name"]
        except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            item["error"] = f"missing plugin release or invalid edge-probe.json: {exc}"
    for target in STABLE:
        item = result.setdefault(target, dict(owner="faberlang/faber", kind="missing",
                                              error="required emitter missing from inventory"))
        item["tier"] = "stable"
    return result


def read_contract(repo):
    response = subprocess.run(["gh", "api", f"repos/{repo}/contents/edge-probe.json"],
                              capture_output=True, timeout=45)
    if response.returncode and b"HTTP 404" in response.stderr:
        return None
    response.check_returncode()
    row = json.loads(response.stdout)
    return json.loads(base64.b64decode(row["content"]))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ws = root / "workspace"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inventory = plan(ws, revision, releases(), repositories(), read_contract)
    (root / "plan.json").write_text(json.dumps(inventory, sort_keys=True))
    print("Edge emitter targets:", ", ".join(sorted(inventory)))
