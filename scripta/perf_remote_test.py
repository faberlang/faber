"""Offline tests for the opt-in faber performance remote adapter."""

from __future__ import annotations

import base64
import contextlib
import importlib.machinery
import importlib.util
import io
import os
import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("perf_remote.py")
LOADER = importlib.machinery.SourceFileLoader("perf_remote_test_subject", str(SCRIPT))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
assert SPEC is not None
perf_remote = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(perf_remote)


class PerfRemoteTest(unittest.TestCase):
    def test_provider_selection_keeps_runpod_gpu_and_uses_cpu_droplet_lane(self) -> None:
        self.assertEqual(perf_remote._lane_id_for_provider("runpod"), "dc-l40s")
        self.assertEqual(perf_remote._lane_id_for_provider("droplet"), "do-cpu-perf")
        with self.assertRaises(ValueError):
            perf_remote._lane_id_for_provider("something-else")
        lane = perf_remote.registry.load_registry(
            perf_remote.SCRIPTA / "runpod" / "data" / "lane-registry.json"
        ).lane(perf_remote._lane_id_for_provider("droplet"))
        self.assertEqual(lane.provider, "digitalocean")
        self.assertEqual(lane.backend, "cpu")
        self.assertEqual(lane.provider_gpu_type_ids, ())
        self.assertEqual(lane.droplet["size"], "s-4vcpu-8gb")
        self.assertEqual(lane.droplet["image"], "ubuntu-24-04-x64")
        self.assertNotEqual(lane.droplet["image"], "gpu-amd-base")
        cpu_plan = perf_remote._cost_plan("droplet", lane)
        self.assertEqual(cpu_plan.provider, "digitalocean")
        self.assertEqual(cpu_plan.gpu_count, 0)
        self.assertEqual(cpu_plan.image, "ubuntu-24-04-x64")
        gpu_lane = perf_remote.registry.load_registry(
            perf_remote.SCRIPTA / "runpod" / "data" / "lane-registry.json"
        ).lane("dc-l40s")
        gpu_plan = perf_remote._cost_plan("runpod", gpu_lane)
        self.assertEqual(gpu_plan.provider, "runpod")
        self.assertEqual(gpu_plan.gpu_count, 1)
        subprocess.run(["bash", "-n"], input=perf_remote._cpu_machine_setup(), text=True, check=True)

    def test_remote_uses_authenticated_clone_and_shell_safe_perf_script(self) -> None:
        clone = perf_remote._clone_script(
            "a" * 40, "/tmp/perf-run"
        )
        script = perf_remote._remote_script(
            "/tmp/perf-run",
            "corpus/bench-gpu/example",
            Namespace(size="smoke", variant="fast variant", reps=2, json="rows.jsonl"),
        )
        self.assertIn('GIT_ASKPASS="$WORK/.source-askpass.sh"', clone)
        self.assertIn('git -c credential.helper= fetch --depth 1', clone)
        self.assertIn("test \"$(git -C checkout rev-parse HEAD)\"", clone)
        self.assertNotIn("git clone", clone)
        self.assertIn("timeout --signal=TERM --kill-after=5s 570s", script)
        self.assertIn("fast variant", script)
        self.assertIn("__FABER_PERF_JSON__", script)
        subprocess.run(["bash", "-n"], input=clone, text=True, check=True)
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    def test_clone_script_supplies_stdin_token_through_askpass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bindir = root / "bin"
            bindir.mkdir()
            trace = root / "git-args"
            fake_git = bindir / "git"
            fake_git.write_text(
                """#!/bin/sh
printf '%s\\n' "$*" >> "$GIT_TEST_TRACE"
case "$*" in
  'init -q checkout') mkdir -p checkout/.git ;;
  '-c credential.helper= fetch '*)
    test "$(GIT_ASKPASS="$GIT_ASKPASS" "$GIT_ASKPASS" Username)" = x-access-token || exit 31
    test "$(GIT_ASKPASS="$GIT_ASKPASS" "$GIT_ASKPASS" Password)" = "$EXPECTED_TOKEN" || exit 32 ;;
  'checkout --detach -q FETCH_HEAD') : ;;
  '-C checkout rev-parse HEAD') printf '%s\\n' "$EXPECTED_COMMIT" ;;
  *) exit 33 ;;
esac
""",
                encoding="utf-8",
            )
            fake_git.chmod(0o755)
            token = "ghs_" + "B" * 32
            commit = "c" * 40
            work = root / "work"
            work.mkdir()
            env = {
                **os.environ,
                "PATH": f"{bindir}:{os.environ['PATH']}",
                "EXPECTED_TOKEN": token,
                "EXPECTED_COMMIT": commit,
                "GIT_TEST_TRACE": str(trace),
            }
            result = subprocess.run(
                ["bash", "-c", perf_remote._clone_script(commit, str(work))],
                input=token + "\n",
                text=True,
                capture_output=True,
                env=env,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn(token, trace.read_text(encoding="utf-8"))
            self.assertNotIn(token, perf_remote._clone_script(commit, str(work)))

    def test_failed_authenticated_clone_uses_bundle_fallback(self) -> None:
        failed = SimpleNamespace(exit_code=6, stdout=b"", stderr=b"")
        extracted = SimpleNamespace(exit_code=0, stdout=b"", stderr=b"")
        bundle = SimpleNamespace(path=Path("source.tar.gz"), sha256="b" * 64, size_bytes=10)
        spec = perf_remote.RemoteSessionSpec(
            host="host",
            username="root",
            host_key_fingerprint="SHA256:fixture",
            host_key_public="ssh-ed25519 fixture",
        )
        with patch.object(perf_remote, "run_remote", side_effect=(failed, extracted)) as remote, \
                patch.object(perf_remote.source_route, "upload_bundle_fail_fast") as upload:
            route = perf_remote._deliver_source(
                spec,
                commit="a" * 40,
                work="/tmp/perf-run",
                bundle=bundle,
                token="ghs_" + "A" * 32,
                deadline=perf_remote.time.monotonic() + 30,
            )
        self.assertEqual(route, "bundle")
        self.assertEqual(remote.call_args_list[0].kwargs["stdin_data"], ("ghs_" + "A" * 32 + "\n").encode())
        self.assertNotIn("ghs_" + "A" * 32, remote.call_args_list[0].args[1][-1])
        upload.assert_called_once()
        self.assertIn("sha256sum -c -", remote.call_args_list[1].args[1][-1])

    def test_repo_state_warns_when_head_is_not_in_origin_tracking_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "corpus" / "bench-gpu" / "example").mkdir(parents=True)
            (root / "corpus" / "bench-gpu" / "example" / "case.toml").write_text("[perf]\n")
            subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)
            subprocess.run(
                ["git", "-C", str(root), "remote", "add", "origin", "https://github.com/faberlang/faber.git"],
                check=True,
            )
            with patch.object(perf_remote, "ROOT", root), patch("pathlib.Path.cwd", return_value=root):
                commit, directory, _, on_origin = perf_remote._repo_state("corpus/bench-gpu/example")
            self.assertEqual(commit, subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip())
            self.assertEqual(directory, "corpus/bench-gpu/example")
            self.assertFalse(on_origin)

    def test_remote_json_is_fetched_and_exit_status_is_preserved(self) -> None:
        payload = base64.b64encode(b'{"variant":"fast"}\n').decode("ascii")
        response = SimpleNamespace(
            stdout=f"comparison table\n__FABER_PERF_JSON__{payload}\n__FABER_PERF_JSON_END__\n".encode(),
            stderr=b"",
            exit_code=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "nested" / "rows.jsonl"
            captured = io.StringIO()
            with patch.object(perf_remote, "run_remote", return_value=response), contextlib.redirect_stdout(captured):
                status = perf_remote._remote_run(
                    perf_remote.RemoteSessionSpec(
                        host="host",
                        username="root",
                        host_key_fingerprint="SHA256:fixture",
                        host_key_public="ssh-ed25519 fixture",
                    ),
                    "unused in fake transport",
                    str(output),
                )
            self.assertEqual(status, 0)
            self.assertEqual(captured.getvalue(), "comparison table\n\n")
            self.assertEqual(output.read_bytes(), b'{"variant":"fast"}\n')

        failed = SimpleNamespace(stdout=b"check failed\n", stderr=b"", exit_code=1)
        captured = io.StringIO()
        with patch.object(perf_remote, "run_remote", return_value=failed), contextlib.redirect_stdout(captured):
            status = perf_remote._remote_run(
                perf_remote.RemoteSessionSpec(
                    host="host",
                    username="root",
                    host_key_fingerprint="SHA256:fixture",
                    host_key_public="ssh-ed25519 fixture",
                ),
                "unused in fake transport",
                None,
            )
        self.assertEqual(status, 1)
        self.assertEqual(captured.getvalue(), "check failed\n")


if __name__ == "__main__":
    unittest.main()
