#!/usr/bin/env python3
"""Provision one harness-managed machine for ``faber perf --on``."""
from __future__ import annotations

import argparse
import base64
import dataclasses
import importlib.machinery
import importlib.util
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SCRIPTA = ROOT / "scripta"
sys.path.insert(0, str(SCRIPTA))

from droplet import box as droplet_box  # noqa: E402
from droplet import client as droplet_client  # noqa: E402
from droplet import hub as droplet_hub  # noqa: E402
from droplet import identity as droplet_identity  # noqa: E402
from runpod import bootstrap, github_token, provider, registry, source_route, state  # noqa: E402
from runpod.runner import RemoteSessionSpec, run_remote  # noqa: E402
from runpod.secrets import load_runpod_api_key  # noqa: E402
from runpod.source_bundle import SourceBundle, build_source_bundle  # noqa: E402


def _gpu_verify_module():
    loader = importlib.machinery.SourceFileLoader("gpu_verify_perf", str(SCRIPTA / "gpu-verify"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None:
        raise RuntimeError("cannot load the shared gpu-verify control plane")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _repo_state(directory: str) -> tuple[str, str, str, bool]:
    root = Path(subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=ROOT, text=True
    ).strip()).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    selected = (Path.cwd() / directory).resolve()
    try:
        relative = selected.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("remote performance directory must be inside the git checkout") from exc
    if not selected.is_dir():
        raise ValueError(f"performance directory does not exist: {selected}")
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=root, text=True).strip()
    parsed_remote = urlsplit(remote)
    if parsed_remote.scheme != "https" or not parsed_remote.hostname or parsed_remote.username or parsed_remote.password:
        raise ValueError("git origin must be an HTTPS URL without embedded credentials")
    remote_refs = subprocess.check_output(
        ["git", "for-each-ref", "--format=%(refname)", "--contains", commit, "refs/remotes/origin"],
        cwd=root,
        text=True,
    ).strip()
    return commit, relative, remote, bool(remote_refs)


def _is_harness_origin(origin: str) -> bool:
    parsed = urlsplit(origin)
    return (
        parsed.scheme == "https"
        and parsed.hostname == "github.com"
        and parsed.port is None
        and parsed.path.removesuffix(".git").rstrip("/") == "/faberlang/faber"
        and parsed.username is None
        and parsed.password is None
    )


def _clone_script(commit: str, work: str) -> str:
    """Try the harness's stdin-only installation-token source route."""
    return f'''set -euo pipefail
WORK={shlex.quote(work)}
cd "$WORK"
rm -rf checkout
if ! IFS= read -r SOURCE_AUTH || [ -z "$SOURCE_AUTH" ]; then
  exit 7
fi
case "$SOURCE_AUTH" in
  ghs_[A-Za-z0-9]*) ;;
  *) unset SOURCE_AUTH; exit 7 ;;
esac
if [ "${{#SOURCE_AUTH}}" -lt 34 ]; then unset SOURCE_AUTH; exit 7; fi
printf '%s\\n' '#!/bin/sh' 'case "$1" in' '  Username*) echo x-access-token ;;' '  *) echo "$RADIX_SOURCE_TOKEN" ;;' 'esac' > "$WORK/.source-askpass.sh"
chmod 700 "$WORK/.source-askpass.sh"
git init -q checkout
if ! (cd checkout && RADIX_SOURCE_TOKEN="$SOURCE_AUTH" GIT_ASKPASS="$WORK/.source-askpass.sh" \\
  GIT_TERMINAL_PROMPT=0 git -c credential.helper= fetch --depth 1 {shlex.quote(bootstrap.SOURCE_REPO_URL)} {shlex.quote(commit)} >/dev/null 2>&1); then
  rm -rf checkout
  rm -f "$WORK/.source-askpass.sh"
  unset SOURCE_AUTH
  exit 6
fi
if ! (cd checkout && git checkout --detach -q FETCH_HEAD); then
  rm -rf checkout
  rm -f "$WORK/.source-askpass.sh"
  unset SOURCE_AUTH
  exit 6
fi
rm -f "$WORK/.source-askpass.sh"
unset SOURCE_AUTH
test "$(git -C checkout rev-parse HEAD)" = {shlex.quote(commit)}
'''


def _remote_script(work: str, directory: str, options: argparse.Namespace) -> str:
    argv = ["target/debug/faber-bare", "perf", directory, "--size", options.size]
    if options.variant:
        argv += ["--variant", options.variant]
    if options.reps:
        argv += ["--reps", str(options.reps)]
    perf_command = shlex.join(argv)
    json_clause = ""
    if options.json:
        perf_command += " --json \"$WORK/result.jsonl\""
        json_clause = '''if [ -f "$WORK/result.jsonl" ]; then
  printf '\\n__FABER_PERF_JSON__'; base64 -w0 "$WORK/result.jsonl"; printf '\\n__FABER_PERF_JSON_END__\\n'
fi'''
    return f'''set -euo pipefail
WORK={shlex.quote(work)}
export WORK CARGO_HOME="$WORK/cargo" RUSTUP_HOME="$WORK/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
cd "$WORK/checkout"
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1
fi
export PATH="$CARGO_HOME/bin:$HOME/.cargo/bin:$PATH"
rustup toolchain install 1.99.1 --profile minimal
cargo build -p faber --locked
set +e
timeout --signal=TERM --kill-after=5s 570s bash -c {shlex.quote(perf_command)}
perf_status=$?
set -e
{json_clause}
exit "$perf_status"
'''


def _deliver_source(
    spec: RemoteSessionSpec,
    *,
    commit: str,
    work: str,
    bundle: SourceBundle,
    token: str | None,
    deadline: float,
) -> str:
    """Use the harness token clone, falling back to its measured bundle upload."""
    def bounded() -> RemoteSessionSpec:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("10-minute remote performance deadline expired during source delivery")
        return dataclasses.replace(spec, command_timeout=min(spec.command_timeout, remaining))

    if token:
        result = run_remote(
            bounded(), ["bash", "-lc", _clone_script(commit, work)],
            stdin_data=f"{token}\n".encode("utf-8"),
        )
        if result.exit_code == 0:
            return "clone"
        print("faber perf: authenticated clone failed; falling back to the source bundle", file=sys.stderr)

    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("10-minute remote performance deadline expired before bundle fallback")
    source_route.upload_bundle_fail_fast(
        bounded(), bundle, work, budget_s=min(300.0, left)
    )
    extract = f'''set -euo pipefail
cd {shlex.quote(work)}
echo {shlex.quote(bundle.sha256)}  source.tar.gz | sha256sum -c -
rm -rf checkout radix
tar xzf source.tar.gz
mv radix checkout
'''
    result = run_remote(bounded(), ["bash", "-lc", extract])
    if result.exit_code != 0:
        raise RuntimeError("remote source bundle verification or extraction failed")
    return "bundle"


def _remote_run(spec: RemoteSessionSpec, script: str, json_path: str | None) -> int:
    bounded = dataclasses.replace(spec, command_timeout=min(spec.command_timeout, 630.0))
    result = run_remote(
        bounded,
        ["timeout", "--signal=TERM", "--kill-after=5s", "600s", "bash", "-lc", script],
    )
    stdout = result.stdout.decode("utf-8", errors="replace")
    if json_path:
        start = "__FABER_PERF_JSON__"
        end = "__FABER_PERF_JSON_END__"
        if start in stdout and end in stdout:
            before, encoded = stdout.split(start, 1)
            payload, after = encoded.split(end, 1)
            stdout = before + after
            destination = Path(json_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(base64.b64decode(payload.strip(), validate=True))
        elif result.exit_code == 0:
            if stdout:
                print(stdout, end="")
            raise RuntimeError("remote run did not return the requested JSONL result")
    if stdout:
        print(stdout, end="")
    stderr = result.stderr.decode("utf-8", errors="replace")
    if stderr:
        print(stderr, file=sys.stderr, end="")
    return result.exit_code


def _lane_id_for_provider(provider_name: str) -> str:
    if provider_name == "runpod":
        return "dc-l40s"
    if provider_name == "droplet":
        return "do-cpu-perf"
    raise ValueError(f"unsupported faber perf provider: {provider_name}")


def _cpu_machine_setup() -> str:
    """Install the compiler and baseline prerequisites on a clean CPU droplet."""
    return """set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y build-essential ca-certificates curl git pkg-config python3 python3-pip python3-venv
"""


def _cost_plan(provider_name: str, lane) -> source_route.CostPlan:
    if provider_name == "runpod":
        profile = source_route.load_source_profile("cuda-source-proof")
        image = profile.image
        cloud_type = profile.cloud_type
        container_disk_gb = profile.container_disk_gb
        gpu_count = 1
    elif provider_name == "droplet":
        image = lane.droplet["image"]
        cloud_type = "DROPLET"
        container_disk_gb = 0
        gpu_count = 0
    else:
        raise ValueError(f"unsupported faber perf provider: {provider_name}")
    return source_route.CostPlan(
        lane_id=lane.lane_id,
        gpu_type=lane.provider_gpu_type_ids[0] if lane.provider_gpu_type_ids else lane.expected_class,
        gpu_type_alternatives=tuple(lane.provider_gpu_type_ids[1:]),
        gpu_count=gpu_count,
        image=image,
        cloud_type=cloud_type,
        container_disk_gb=container_disk_gb,
        ceiling_usd=lane.budget_ceiling_usd_per_run,
        max_runtime_min=10,
        expected_runtime_min=10,
        journal_margin_min=provider.DEFAULT_MARGIN_MINUTES,
        provider="digitalocean" if provider_name == "droplet" else "runpod",
    )


def run(options: argparse.Namespace) -> int:
    commit, directory, origin, on_origin = _repo_state(options.directory)
    if not on_origin:
        print(
            f"faber perf: warning: HEAD {commit} is not contained in locally known origin refs; "
            "the source bundle fallback will carry this commit",
            file=sys.stderr,
        )
    if not _is_harness_origin(origin):
        print("faber perf: origin is not the harness repository; using the source bundle route", file=sys.stderr)
    registry_obj = registry.load_registry(SCRIPTA / "runpod" / "data" / "lane-registry.json")
    lane_id = _lane_id_for_provider(options.provider)
    lane = registry_obj.lane(lane_id)
    run_id = f"perf-{int(time.time())}-{os.getpid()}"
    evidence = ROOT / "target" / "gpu-verify" / run_id
    evidence.mkdir(parents=True, exist_ok=True)
    journal = evidence / "journal.json"
    plan = _cost_plan(options.provider, lane)
    bundle = build_source_bundle(ROOT, commit, evidence / "source")
    source_token = None
    if _is_harness_origin(origin):
        try:
            minted = github_token.mint_installation_token()
            if minted.seconds_left() > 0:
                source_token = minted.token
            else:
                print("faber perf: source token expired before use; using the source bundle", file=sys.stderr)
        except github_token.TokenError as exc:
            print(f"faber perf: could not mint source token ({exc}); using the source bundle", file=sys.stderr)
    prepared = SimpleNamespace(run_id=run_id, work_dir=f"/workspace/{run_id}")
    box = None
    handle = None
    identity = None
    try:
        if options.provider == "runpod":
            harness = _gpu_verify_module()
            key = load_runpod_api_key()
            client = provider.RunPodClient(key)
            resolve = lambda pod_id: harness.resolve_session_spec_after_create(
                SimpleNamespace(
                    ssh_host=None, ssh_fingerprint=None, ssh_host_key=None,
                    ssh_port=22, ssh_user="root", ssh_private_key=None,
                ),
                pod_id=pod_id, api_key=key, mock=False,
            )
            box = source_route.RunPodBox(
                client, resolve,
                teardown_poll_s=harness.TEARDOWN_POLL_INTERVAL_REAL_S,
                teardown_window_s=harness.TEARDOWN_CONFIRM_WINDOW_REAL_S,
                teardown_sleep=time.sleep,
            )
        else:
            identity = droplet_identity.make_identity(run_id)
            hub = droplet_hub.Hub(droplet_hub.DEFAULT_HUB)
            box = droplet_box.DropletBox(
                droplet_client.DropletClient(hub), lane=lane, identity=identity,
                registry_hash=registry_obj.content_hash,
            )
        deadline = time.monotonic() + 600.0
        handle = box.create(
            prepared=prepared, plan=plan, lane_class=lane.expected_class,
            registry_hash=registry_obj.content_hash, journal_path=journal,
        )
        if deadline - time.monotonic() <= 0:
            raise TimeoutError("10-minute remote performance deadline expired while provisioning")
        spec = box.connect(handle)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("10-minute remote performance deadline expired while connecting")
        if options.provider == "droplet":
            setup = source_route.run_remote(
                dataclasses.replace(spec, command_timeout=min(spec.command_timeout, remaining)),
                ["bash", "-lc", _cpu_machine_setup()],
            )
            if setup.exit_code != 0:
                raise RuntimeError("could not prepare the CPU droplet build and baseline environment")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("10-minute remote performance deadline expired while preparing the CPU droplet")
        work = f"/tmp/{run_id}"
        created = source_route.run_remote(
            dataclasses.replace(spec, command_timeout=min(spec.command_timeout, remaining)),
            ["mkdir", "-p", work],
        )
        if created.exit_code != 0:
            raise RuntimeError("could not create the remote performance work directory")
        source_kind = _deliver_source(
            spec, commit=commit, work=work,
            bundle=bundle, token=source_token, deadline=deadline,
        )
        print(f"faber perf: source delivered by {source_kind}")
        script = _remote_script(work, directory, options)
        print(
            f"faber perf: running commit {commit} on {options.provider} ({lane_id}); "
            f"maximum spend ${plan.ceiling_usd:.2f}, remote runtime capped at 10 minutes"
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("10-minute remote performance deadline expired before benchmark execution")
        return _remote_run(dataclasses.replace(spec, command_timeout=min(spec.command_timeout, remaining)), script, options.json)
    finally:
        if box is not None and ((handle is not None) or box.needs_teardown()):
            status = box.tear_down(handle.box_id if handle else "", journal)
            print(f"faber perf: {options.provider} teardown: {status}", file=sys.stderr)
            if status != state.STATE_DELETE_CONFIRMED:
                raise RuntimeError(f"{options.provider} teardown was not confirmed: {status}")
        if identity is not None:
            identity.discard()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("runpod", "droplet"), required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--size", default="medium")
    parser.add_argument("--variant")
    parser.add_argument("--reps", type=int)
    parser.add_argument("--json")
    options = parser.parse_args()
    try:
        return run(options)
    except Exception as exc:  # surface cloud and transport errors as a command failure
        print(f"faber perf remote: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
