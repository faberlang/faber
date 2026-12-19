#!/usr/bin/env python3
"""Self-test suite for the clean-versus-reuse oracle (#314 / #302 / #297).

Covers:
  - Strict known-prefix normalization (boundary-safe, symlink/realpath aware)
  - Structured diagnostic parsing (expanded, compact, JSON, refusal, fallback)
  - Strict comparator checks across all five dimensions
  - Reference reset vs candidate persistence & env/flag isolation (mock compiler)
  - Real `faber` + `faber-emit-wasm` + Node determinism replay (5-step mutation sequence)
  - Real negative control 1: deliberately stale Wasm after a semantic edit (MUST FAIL)
  - Real negative control 2: deliberately missing diagnostic after an invalid edit (MUST FAIL)
  - CLI end-to-end checks (exit 0 on pass, exit 1 on negative controls, --scenario-json)
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_clean_vs_reuse as oracle  # noqa: E402


def _default_faber() -> str:
    env = os.environ.get("FABER")
    if env:
        return env
    installed = pathlib.Path.home() / ".faber" / "bin" / "faber"
    if installed.exists():
        return str(installed)
    return "faber"


def _default_plugin() -> str | None:
    env = os.environ.get("FABER_EMIT_WASM_BIN") or os.environ.get("WASM_PLUGIN")
    if env:
        return env
    installed = pathlib.Path.home() / ".faber" / "emitters" / "faber-emit-wasm"
    if installed.exists():
        return str(installed)
    return None


def _default_node() -> str:
    return os.environ.get("NODE", "node")


def _make_obs(
    side: str = "reference",
    step: str = "s0",
    *,
    returncode: int = 0,
    diagnostics: tuple[oracle.DiagnosticRecord, ...] = (),
    files: tuple[oracle.FileRecord, ...] = (),
    file_bytes: dict[str, bytes] | None = None,
    runtime: tuple[oracle.RuntimeObservation, ...] | None = None,
) -> oracle.SideObservation:
    return oracle.SideObservation(
        side=side,
        step=step,
        returncode=returncode,
        command=("faber", "build"),
        stdout="",
        stderr="",
        diagnostics=diagnostics,
        files=files,
        file_bytes=file_bytes if file_bytes is not None else {},
        runtime=runtime,
    )


class NormalizationTests(unittest.TestCase):
    def test_known_prefixes_only_and_boundary_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg = root / "ref" / "package"
            pkg_sibling = root / "ref" / "package_extra"
            pkg.mkdir(parents=True)
            pkg_sibling.mkdir(parents=True)
            pmap = oracle.build_prefix_map([(pkg, "<PACKAGE_DIR>"), (root, "<ROOT>")])

            raw = (
                f"{pkg}/src/main.fab:7\n"
                f"{pkg_sibling}/src/other.fab:9\n"
                f"{pkg.as_uri()}/src/main.fab\n"
                "/unrelated/path/stays/intact.fab:42 2026-12-19 sha256:deadbeef\n"
            )
            norm = oracle.normalize_prefixes(raw, pmap)
            lines = norm.splitlines()
            self.assertEqual(lines[0], "<PACKAGE_DIR>/src/main.fab:7")
            # Boundary-safe: `package` must NOT match `package_extra`.
            self.assertEqual(lines[1], "<ROOT>/ref/package_extra/src/other.fab:9")
            self.assertEqual(lines[2], "<PACKAGE_DIR>/src/main.fab")
            # Unrelated path, date, and hash remain verbatim.
            self.assertEqual(lines[3], "/unrelated/path/stays/intact.fab:42 2026-12-19 sha256:deadbeef")


class DiagnosticParserTests(unittest.TestCase):
    def test_expanded_check_format(self) -> None:
        prefix = pathlib.Path("/tmp/ref_root/package")
        pmap = oracle.build_prefix_map([(prefix, "<PACKAGE_DIR>")])
        stderr = (
            f"error[E0510] analysis {prefix}/src/main.fab\n"
            "phase: analysis\n"
            f"file: {prefix}/src/main.fab\n"
            "span: 50..62\n"
            "source:     let int y ← missing_name\n"
            "message: unknown identifier\n"
            "help: declare or import the name before use\n"
            "fix (machine-applicable): 50..62 => `known`\n\n"
            f"error[E0768:lower_undef] analysis {prefix}/src/main.fab\n"
            "phase: analysis\n"
            f"file: {prefix}/src/main.fab\n"
            "span: 50..62\n"
            "source:     let int y ← missing_name\n"
            "message: undefined name in lowering\n"
            "explain: faber explain E0510\n"
        )
        diags = oracle.parse_diagnostics(stderr, pmap)
        self.assertEqual(len(diags), 2)
        d0, d1 = diags
        self.assertEqual(d0.kind, "expanded")
        self.assertEqual(d0.severity, "error")
        self.assertEqual(d0.code, "E0510")
        self.assertIsNone(d0.issue)
        self.assertEqual(d0.phase, "analysis")
        self.assertEqual(d0.file, "<PACKAGE_DIR>/src/main.fab")
        self.assertEqual(d0.span, (50, 62))
        self.assertEqual(d0.message, "unknown identifier")
        self.assertEqual(d0.help, "declare or import the name before use")
        self.assertEqual(d0.fixes, ("fix (machine-applicable): 50..62 => `known`",))

        self.assertEqual(d1.code, "E0768")
        self.assertEqual(d1.issue, "lower_undef")
        self.assertEqual(d1.explain, "faber explain E0510")

    def test_compact_build_format_with_wrapper(self) -> None:
        prefix = pathlib.Path("/tmp/cand_root/package")
        pmap = oracle.build_prefix_map([(prefix, "<PACKAGE_DIR>")])
        stderr = (
            f"error: error[E0510]: {prefix}/src/main.fab:7\n"
            "  |     let int y ← missing_name\n"
            f"warning[W0001]: {prefix}/src/main.fab:3:5: unused binding\n"
            "  |     let int unused ← 1\n"
            "  = help: prefix with `_`\n"
        )
        diags = oracle.parse_diagnostics(stderr, pmap)
        self.assertEqual(len(diags), 2)
        self.assertEqual(diags[0].kind, "compact")
        self.assertEqual(diags[0].code, "E0510")
        self.assertEqual(diags[0].file, "<PACKAGE_DIR>/src/main.fab")
        self.assertEqual(diags[0].line, 7)
        self.assertIsNone(diags[0].col)
        self.assertEqual(diags[0].source_line, "    let int y ← missing_name")

        self.assertEqual(diags[1].severity, "warning")
        self.assertEqual(diags[1].code, "W0001")
        self.assertEqual(diags[1].line, 3)
        self.assertEqual(diags[1].col, 5)
        self.assertEqual(diags[1].message, "unused binding")
        self.assertEqual(diags[1].help, "prefix with `_`")

    def test_json_and_refusal_records_and_unstructured_fallback(self) -> None:
        prefix = pathlib.Path("/tmp/x/package")
        pmap = oracle.build_prefix_map([(prefix, "<PACKAGE_DIR>")])
        json_diag = json.dumps(
            {
                "code": "E0510:undef",
                "severity": "error",
                "file": f"{prefix}/src/main.fab",
                "line": 7,
                "col": 14,
                "span": {"start": 50, "end": 62},
                "args": {"name": "foo", "origin": f"{prefix}/src/lib.fab"},
                "message": "unknown identifier",
            }
        )
        json_refusal = json.dumps(
            {
                "kind": "refusal",
                "category": "unsupported",
                "issue": "wasm_unsupported_kernel",
                "target": "wasm",
                "message": "unsupported kernel",
            }
        )
        stderr = (
            f"{json_diag}\n"
            f"{json_refusal}\n"
            "error: : [unsupported] unsupported binary op `eq`\n"
            "unexpected raw note from plugin\n"
        )
        diags = oracle.parse_diagnostics(stderr, pmap)
        self.assertEqual(len(diags), 4)
        self.assertEqual(diags[0].kind, "json")
        self.assertEqual(diags[0].code, "E0510")
        self.assertEqual(diags[0].issue, "undef")
        self.assertEqual(diags[0].file, "<PACKAGE_DIR>/src/main.fab")
        self.assertEqual(diags[0].line, 7)
        self.assertEqual(diags[0].col, 14)
        self.assertEqual(diags[0].span, (50, 62))
        self.assertEqual(diags[0].args, {"name": "foo", "origin": "<PACKAGE_DIR>/src/lib.fab"})

        self.assertEqual(diags[1].kind, "refusal")
        self.assertEqual(diags[1].issue, "wasm_unsupported_kernel")

        self.assertEqual(diags[2].kind, "refusal")
        self.assertEqual(diags[2].args, {"category": "unsupported"})

        self.assertEqual(diags[3].kind, "unstructured")
        self.assertEqual(diags[3].raw, "unexpected raw note from plugin")


class ComparatorTests(unittest.TestCase):
    def test_detects_all_five_mismatch_dimensions(self) -> None:
        d_ref = oracle.DiagnosticRecord(
            kind="json",
            severity="error",
            code="E0510",
            file="<PACKAGE_DIR>/src/main.fab",
            line=7,
            col=5,
            span=(50, 62),
            args={"name": "alpha"},
            message="unknown",
        )
        d_cand_arg = oracle.DiagnosticRecord(
            kind="json",
            severity="error",
            code="E0510",
            file="<PACKAGE_DIR>/src/main.fab",
            line=7,
            col=5,
            span=(50, 62),
            args={"name": "beta"},
            message="unknown",
        )
        d_cand_col = oracle.DiagnosticRecord(
            kind="json",
            severity="error",
            code="E0510",
            file="<PACKAGE_DIR>/src/main.fab",
            line=7,
            col=9,
            span=(50, 62),
            args={"name": "alpha"},
            message="unknown",
        )
        b_ref = b"\x00asm\x01\x00\x00\x00AAA"
        b_cand = b"\x00asm\x01\x00\x00\x00AAB"
        f_ref = oracle.FileRecord("app.wasm", len(b_ref), hashlib.sha256(b_ref).hexdigest())
        f_cand = oracle.FileRecord("app.wasm", len(b_cand), hashlib.sha256(b_cand).hexdigest())
        f_extra = oracle.FileRecord("extra.wasm", 1, hashlib.sha256(b"x").hexdigest())
        rt_ref = oracle.RuntimeObservation("host.mjs", "app.wasm", 0, ("100",), "100", {"r": "1"}, "threw:missing")
        rt_cand = oracle.RuntimeObservation("host.mjs", "app.wasm", 0, ("101",), "101", {"r": "2"}, "threw:missing")

        # Identical passes
        base = _make_obs(files=(f_ref,), file_bytes={"app.wasm": b_ref}, runtime=(rt_ref,))
        self.assertEqual(oracle.compare_observations(base, _make_obs("candidate", files=(f_ref,), file_bytes={"app.wasm": b_ref}, runtime=(rt_ref,))), [])

        # Exit status mismatch
        mm = oracle.compare_observations(base, _make_obs("candidate", returncode=65, files=(f_ref,), file_bytes={"app.wasm": b_ref}, runtime=(rt_ref,)))
        self.assertIn("exit_status", {m.category for m in mm})

        # Diagnostic arg & col mismatch with identical exit status
        mm_arg = oracle.compare_observations(_make_obs(returncode=65, diagnostics=(d_ref,)), _make_obs("candidate", returncode=65, diagnostics=(d_cand_arg,)))
        self.assertEqual([m.category for m in mm_arg], ["diagnostics"])
        self.assertIn("args", mm_arg[0].detail)

        mm_col = oracle.compare_observations(_make_obs(returncode=65, diagnostics=(d_ref,)), _make_obs("candidate", returncode=65, diagnostics=(d_cand_col,)))
        self.assertEqual([m.category for m in mm_col], ["diagnostics"])
        self.assertIn("col", mm_col[0].detail)

        # File set mismatch
        mm_set = oracle.compare_observations(base, _make_obs("candidate", files=(f_ref, f_extra), file_bytes={"app.wasm": b_ref, "extra.wasm": b"x"}, runtime=(rt_ref,)))
        self.assertIn("file_set", {m.category for m in mm_set})

        # File byte content mismatch reports exact offset
        mm_bytes = oracle.compare_observations(base, _make_obs("candidate", files=(f_cand,), file_bytes={"app.wasm": b_cand}, runtime=(rt_ref,)))
        self.assertEqual([m.category for m in mm_bytes], ["file_contents"])
        self.assertIn("offset 10", mm_bytes[0].detail)

        # Runtime mismatch
        mm_rt = oracle.compare_observations(base, _make_obs("candidate", files=(f_ref,), file_bytes={"app.wasm": b_ref}, runtime=(rt_cand,)))
        self.assertEqual([m.category for m in mm_rt], ["runtime"])


class IsolationTests(unittest.TestCase):
    def test_reference_resets_while_candidate_persists_with_distinct_env_and_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg = root / "pkg"
            lib = root / "lib"
            pkg.mkdir()
            lib.mkdir()
            (pkg / "src.txt").write_text("v1\n", encoding="utf-8")
            (lib / "prov.txt").write_text("p1\n", encoding="utf-8")
            log_file = root / "calls.jsonl"

            mock_faber = root / "mock_faber"
            mock_faber.write_text(
                f"""#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("mock-faber 0.0.0")
    raise SystemExit(0)
out_idx = args.index("-o") + 1
out_dir = pathlib.Path(args[out_idx])
pkg_dir = pathlib.Path(args[-1])
target_dir = pkg_dir / "target"
marker = target_dir / "seen.txt"
cache_marker = pathlib.Path(os.environ["XDG_CACHE_HOME"]) / "cached.txt"
had_target_marker = marker.exists()
had_cache_marker = cache_marker.exists()
target_dir.mkdir(parents=True, exist_ok=True)
marker.write_text("present", encoding="utf-8")
cache_marker.parent.mkdir(parents=True, exist_ok=True)
cache_marker.write_text("present", encoding="utf-8")
rec = {{
    "side_flag": [a for a in args if a.startswith("--mode=")],
    "env_mode": os.environ.get("ORACLE_MODE"),
    "had_target_marker": had_target_marker,
    "had_cache_marker": had_cache_marker,
    "src": (pkg_dir / "src.txt").read_text(encoding="utf-8").strip(),
}}
with open({json.dumps(str(log_file))}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec) + "\\n")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "artifact.bin").write_text(rec["src"], encoding="utf-8")
""",
                encoding="utf-8",
            )
            mock_faber.chmod(mock_faber.stat().st_mode | stat.S_IXUSR)

            cfg = oracle.OracleConfig(
                faber_bin=str(mock_faber),
                target="wasm",
                reference_args=("--mode=ref",),
                candidate_args=("--mode=cand",),
                reference_env={"ORACLE_MODE": "ref"},
                candidate_env={"ORACLE_MODE": "cand"},
                skip_runtime=True,
                isolate_home=False,
            )
            steps = [
                oracle.StepSpec(name="s0"),
                oracle.StepSpec(
                    name="s1",
                    mutations=(
                        oracle.Mutation(op="replace", root="package", path="src.txt", old="v1", new="v2"),
                        oracle.Mutation(op="replace", root="library_home", path="prov.txt", old="p1", new="p2"),
                    ),
                ),
            ]
            report = oracle.run_oracle(pkg, steps, cfg, library_home_dir=lib)
            self.assertTrue(report.passed, oracle.format_report_summary(report))
            calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 4)
            ref0, cand0, ref1, cand1 = calls

            self.assertEqual(ref0["side_flag"], ["--mode=ref"])
            self.assertEqual(cand0["side_flag"], ["--mode=cand"])
            self.assertEqual(ref0["env_mode"], "ref")
            self.assertEqual(cand0["env_mode"], "cand")

            self.assertFalse(ref0["had_target_marker"])
            self.assertFalse(cand0["had_target_marker"])
            # Reference was reset before step 1; candidate persisted!
            self.assertFalse(ref1["had_target_marker"])
            self.assertFalse(ref1["had_cache_marker"])
            self.assertTrue(cand1["had_target_marker"])
            self.assertTrue(cand1["had_cache_marker"])
            self.assertEqual(ref1["src"], "v2")
            self.assertEqual(cand1["src"], "v2")


class RealToolchainOracleTests(unittest.TestCase):
    def _config(self, *, check_diagnostics: bool = True, hosts: tuple[str, ...] = ("host.mjs", "browser.mjs")) -> oracle.OracleConfig:
        return oracle.OracleConfig(
            faber_bin=_default_faber(),
            plugin_bin=_default_plugin(),
            node_bin=_default_node(),
            target="wasm",
            check_diagnostics=check_diagnostics,
            runtime_probe=oracle.RuntimeProbe(
                hosts=hosts,
                routes=("dia:core_util", "dia:alt_util", "dia:leaf_sel"),
                missing_route="dia:nonexistent",
            ),
        )

    def test_determinism_on_two_uncached_builds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg, lib, _ = oracle.create_default_fixture(pathlib.Path(tmp))
            report = oracle.run_oracle(pkg, oracle.default_mutation_steps(), self._config(), library_home_dir=lib)
            self.assertTrue(report.passed, oracle.format_report_summary(report))
            self.assertEqual(len(report.steps), 5)

            s0, s1, s2, s3, s4 = report.steps
            # Confirm semantic mutations actually changed bytes, checksum, and routes.
            sha0 = s0.reference.files[0].sha256
            sha1 = s1.reference.files[0].sha256
            sha2 = s2.reference.files[0].sha256
            sha4 = s4.reference.files[0].sha256
            self.assertEqual(len({sha0, sha1, sha2, sha4}), 4)

            assert s0.reference.runtime and s1.reference.runtime and s2.reference.runtime and s4.reference.runtime
            c0 = s0.reference.runtime[0].checksum
            c1 = s1.reference.runtime[0].checksum
            c2 = s2.reference.runtime[0].checksum
            c4 = s4.reference.runtime[0].checksum
            self.assertEqual(len({c0, c1, c2, c4}), 4)
            # Route answers reflect both local and external provider mutations.
            self.assertNotEqual(
                s0.reference.runtime[0].answers["dia:core_util"],
                s1.reference.runtime[0].answers["dia:core_util"],
            )
            self.assertNotEqual(
                s1.reference.runtime[0].answers["dia:alt_util"],
                s2.reference.runtime[0].answers["dia:alt_util"],
            )
            self.assertIsNotNone(s0.reference.runtime[0].missing_route_outcome)

            # Confirm invalid_edit failed with structured diagnostics + expanded byte spans.
            self.assertNotEqual(s3.reference.returncode, 0)
            self.assertGreater(len(s3.reference.diagnostics), 0)
            self.assertEqual(s3.reference.files, ())
            assert s3.reference.check_diagnostics is not None
            self.assertGreater(len(s3.reference.check_diagnostics), 0)
            self.assertTrue(any(d.span is not None for d in s3.reference.check_diagnostics))

            # Confirm recovery_edit succeeded cleanly with zero diagnostics.
            self.assertEqual(s4.reference.returncode, 0)
            self.assertEqual(s4.reference.diagnostics, ())
            self.assertEqual(len(s4.reference.files), 1)

    def test_negative_control_stale_wasm_after_semantic_edit_fails(self) -> None:
        report = oracle.run_negative_control("stale-wasm", self._config(hosts=("host.mjs",)))
        self.assertFalse(report.passed, "stale-wasm negative control MUST fail")
        by_name = {s.step_name: s for s in report.steps}
        self.assertTrue(by_name["initial_clean"].passed)
        sem = by_name["semantic_edit"]
        self.assertFalse(sem.passed)
        # Status, diagnostics, and file set all look "successful" — oracle must catch bytes AND runtime!
        self.assertEqual(sem.reference.returncode, 0)
        self.assertEqual(sem.candidate.returncode, 0)
        categories = {m.category for m in sem.mismatches}
        self.assertIn("file_contents", categories)
        self.assertIn("runtime", categories)

    def test_negative_control_missing_diagnostic_after_invalid_edit_fails(self) -> None:
        report = oracle.run_negative_control("missing-diagnostic", self._config(hosts=("host.mjs",)))
        self.assertFalse(report.passed, "missing-diagnostic negative control MUST fail")
        by_name = {s.step_name: s for s in report.steps}
        self.assertTrue(by_name["initial_clean"].passed)
        self.assertTrue(by_name["semantic_edit"].passed)
        inv = by_name["invalid_edit"]
        self.assertFalse(inv.passed)
        # Even with matching non-zero exit status, dropped diagnostics must fail!
        self.assertEqual(inv.reference.returncode, inv.candidate.returncode)
        categories = {m.category for m in inv.mismatches}
        self.assertIn("diagnostics", categories)
        self.assertIn("check_diagnostics", categories)

    def test_cli_normal_and_negative_controls(self) -> None:
        script = str(HERE / "oracle_clean_vs_reuse.py")
        base_cmd = [sys.executable, script, "--faber", _default_faber(), "--node", _default_node()]
        plugin = _default_plugin()
        if plugin is not None:
            base_cmd.extend(["--plugin", plugin])

        with tempfile.TemporaryDirectory() as tmp:
            ok_json = pathlib.Path(tmp) / "ok.json"
            r_ok = subprocess.run([*base_cmd, "--json-out", str(ok_json)], capture_output=True, text=True, check=False)
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            payload = json.loads(ok_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["passed"])
            self.assertEqual(len(payload["steps"]), 5)

            r_stale = subprocess.run([*base_cmd, "--negative-control", "stale-wasm"], capture_output=True, text=True, check=False)
            self.assertEqual(r_stale.returncode, 1, r_stale.stdout + r_stale.stderr)
            self.assertIn("MISMATCH [file_contents]", r_stale.stdout)
            self.assertIn("MISMATCH [runtime]", r_stale.stdout)

            r_diag = subprocess.run([*base_cmd, "--negative-control", "missing-diagnostic"], capture_output=True, text=True, check=False)
            self.assertEqual(r_diag.returncode, 1, r_diag.stdout + r_diag.stderr)
            self.assertIn("MISMATCH [diagnostics]", r_diag.stdout)

            # Exercise declarative --scenario-json loading for downstream callers (A4/D5/F6/G5).
            pkg, lib, _ = oracle.create_default_fixture(pathlib.Path(tmp) / "scen")
            scen_file = pathlib.Path(tmp) / "scenario.json"
            scen_file.write_text(
                json.dumps(
                    {
                        "runtime_probe": {
                            "hosts": ["host.mjs"],
                            "routes": ["dia:core_util"],
                            "missing_route": "dia:nonexistent",
                        },
                        "steps": [
                            {"name": "s0"},
                            {
                                "name": "s1",
                                "mutations": [
                                    {
                                        "op": "replace",
                                        "root": "package",
                                        "path": "src/core/leaf.fab",
                                        "old": "return x + 11",
                                        "new": "return x + 19",
                                    }
                                ],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            r_scen = subprocess.run(
                [
                    *base_cmd,
                    "--package",
                    str(pkg),
                    "--library-home",
                    str(lib),
                    "--scenario-json",
                    str(scen_file),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_scen.returncode, 0, r_scen.stdout + r_scen.stderr)
            self.assertIn("step=1:s1", r_scen.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
