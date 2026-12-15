"""Route edge failures to owners without granting any plugin issue credentials."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def failures(verdict):
    groups = {}
    for key, row in (verdict.get("emitters") or {}).items():
        owner, tier = row.get("owner", ""), row["tier"]
        if row["status"] == "pass" or tier == "experimental":
            continue
        if owner == "faberlang/faber" and tier == "stable":
            continue  # Already routed by Corpus Lean.
        if re.fullmatch(r"faberlang/(?:radix|faber-emit(?:-[a-z][a-z0-9-]*)?)", owner):
            groups.setdefault((owner, tier), {})[key] = row
    return groups


def api(path, payload=None):
    args = ["gh", "api", path]
    if payload is None:
        args += ["--paginate", "--slurp"]
    else:
        args += ["--input", "-"]
    return json.loads(subprocess.check_output(args, text=True, timeout=45,
                                              input=json.dumps(payload) if payload else None))


def report(owner, tier, rows, verdict):
    marker = f"<!-- faber-edge-emitters {tier} -->"
    path = f"repos/{owner}/issues"
    issues = api(path + "?state=open&labels=bug&per_page=100")
    existing = next((i for page in issues for i in page if "pull_request" not in i
                     and (i.get("body") or "").startswith(marker) and i["user"]["type"] == "Bot"), None)
    targets = sorted({k.split("/")[1] for k in rows})
    summary = ", ".join(targets)
    details = []
    for key, case in sorted(rows.items()):
        reason = " ".join(case["reason"].split()).replace("`", "'").replace("@", "＠")[:400]
        details.append(f"- `{key}` ({case.get('tag', 'unknown')}): `{reason}`")
    signature = "\n".join(details)
    text = (f"Faber edge `{verdict['sha']}` · faberlang/faber#{verdict['issue']} · "
            f"[verification]({verdict['run_url']})\n\n{signature}")
    if existing:
        number = existing["number"]
        thread = f"{path}/{number}/comments"
        comments = api(thread + "?per_page=100")
        previous = [c["body"] for page in comments for c in page if (c.get("body") or "").startswith(marker)]
        if signature not in (previous or [existing["body"]])[-1]:
            api(thread, {"body": marker + "\n" + text})
        return existing["html_url"]
    result = api(path, {"title": f"Edge compatibility ({tier}): {summary}"[:220],
                        "body": marker + "\n" + text, "labels": ["bug"]})
    return result["html_url"]


def main(path, mode):
    if not path.is_file():
        return
    verdict = json.loads(path.read_text())
    groups = failures(verdict)
    if mode == "owners":
        print(",".join(sorted({repo.split("/")[1] for repo, _ in groups})))
        return
    errors = []
    for (repo, tier), rows in groups.items():
        try:
            url = report(repo, tier, rows, verdict)
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
                print(f"- [{repo} ({tier})]({url})", file=summary)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            errors.append(f"{repo}: {exc}")
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
