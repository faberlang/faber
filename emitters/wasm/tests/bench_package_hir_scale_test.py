#!/usr/bin/env python3
"""Unit and smoke tests for `bench_package_hir_scale.py` and `bench_package_cache_matrix.py`."""

from __future__ import annotations

import json
import pathlib
import stat
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_cache_matrix as matrix  # noqa: E402
import bench_package_hir_scale as scale  # noqa: E402


class ProfileAndGuardTest(unittest.TestCase):
    def test_named_profiles_match_spec(self) -> None:
        parsed = scale._parse_profiles("m8,m12,m36,m80")
        self.assertEqual(
            [(p.fan_out, p.cross_links, p.body_lines, p.local_modules) for p in parsed],
            [
                (2, 2, 535, 8),
                (4, 4, 535, 12),
                (16, 4, 535, 36),
                (38, 5, 535, 80),
            ],
        )

    def test_raw_profile_spec_backwards_compatible(self) -> None:
        parsed = scale._parse_profiles("2:2:10, 4:4:20")
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0], scale.Profile(2, 2, 10))
        self.assertEqual(parsed[1], scale.Profile(4, 4, 20))

    def test_invalid_profile_raises(self) -> None:
        with self.assertRaises(ValueError):
            scale._parse_profiles("m999")
        with self.assertRaises(ValueError):
            scale._parse_profiles("2:2")

    def test_normalize_mode_aliases(self) -> None:
        self.assertEqual(scale.normalize_mode("baseline"), "baseline")
        self.assertEqual(scale.normalize_mode("full"), "baseline")
        self.assertEqual(scale.normalize_mode("candidate"), "candidate")
        self.assertEqual(scale.normalize_mode("reduced"), "candidate")
        with self.assertRaises(ValueError):
            scale.normalize_mode("unknown")

    def test_full_carriage_refused_on_m36_and_m80(self) -> None:
        for name in ("m36", "m80", "16:4:535", "38:5:535", "20:2:1"):
            profiles = scale._parse_profiles(name)
            for mode in ("baseline", "full"):
                with self.assertRaises(ValueError, msg=f"{name} with {mode} must be refused"):
                    scale.validate_profile_modes(profiles, [mode])
            for mode in ("candidate", "reduced"):
                self.assertEqual(scale.validate_profile_modes(profiles, [mode]), ["candidate"])

    def test_full_carriage_allowed_on_m8_and_m12(self) -> None:
        for name in ("m8", "m12"):
            profiles = scale._parse_profiles(name)
            self.assertEqual(scale.validate_profile_modes(profiles, ["baseline"]), ["baseline"])
            self.assertEqual(scale.validate_profile_modes(profiles, ["full"]), ["baseline"])

    def test_matrix_cli_refuses_full_on_m36_and_m80(self) -> None:
        for name in ("m36", "m80"):
            with self.assertRaises(ValueError):
                matrix.main(["--profiles", name, "--mode", "full"])


class EditAndExpectationTest(unittest.TestCase):
    def test_diamond_edit_deltas_match_rebuilt_fixture_semantics(self) -> None:
        profile = scale.Profile(fan_out=2, cross_links=2, body_lines=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            vendor_home, consumer_dir, fstats = scale.build_diamond_fixture(root, profile)
            leaf_path = consumer_dir / "src" / "core" / "leaf.fab"
            badge_path = vendor_home / "extlib" / "src" / "badge.fab"
            orig_leaf = leaf_path.read_text(encoding="utf-8")
            orig_badge = badge_path.read_text(encoding="utf-8")

            updated_leaf, leaf_edit = matrix.apply_diamond_local_edit(leaf_path, orig_leaf, 3)
            self.assertIn("return x + 14", updated_leaf)
            self.assertEqual(leaf_edit["local_delta"], 3)
            exp_chk, exp_ans = matrix.compute_diamond_expected(fstats, profile, local_delta=3)
            self.assertEqual(exp_chk, fstats.expected_checksum + 12 * 3)
            self.assertEqual(int(exp_ans["dia:core_util"]), int(fstats.expected_answers["dia:core_util"]) + 3)
            self.assertEqual(exp_ans["dia:leaf_sel"], "13")
            self.assertEqual(int(exp_ans["dia:branch_0"]), int(fstats.expected_answers["dia:branch_0"]) + 12)

            updated_badge, ext_edit = matrix.apply_diamond_external_edit(badge_path, orig_badge, 5)
            self.assertIn("return 7006", updated_badge)
            self.assertEqual(ext_edit["external_delta"], 5)
            exp_chk2, exp_ans2 = matrix.compute_diamond_expected(
                fstats, profile, local_delta=3, external_delta=5
            )
            self.assertEqual(exp_chk2, fstats.expected_checksum + 12 * 3 + 6 * 5)
            self.assertEqual(int(exp_ans2["dia:core_util"]), int(fstats.expected_answers["dia:core_util"]) + 3)
            self.assertEqual(int(exp_ans2["dia:alt_util"]), int(fstats.expected_answers["dia:alt_util"]) + 8)
            self.assertEqual(int(exp_ans2["dia:branch_0"]), int(fstats.expected_answers["dia:branch_0"]) + 22)


class PhaseMetricsAndStatsTest(unittest.TestCase):
    def test_phase_metrics_absent(self) -> None:
        pm = matrix.parse_phase_metrics()
        self.assertFalse(pm["present"])
        self.assertEqual(pm["status"], "absent")
        self.assertIsNone(pm["counters"])
        self.assertIsNone(pm["timings_ms"])

    def test_phase_metrics_present_with_zero_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "phases.json"
            p.write_text(
                json.dumps(
                    {
                        "timings_ms": {"parse": 0.0, "lower": 1.5},
                        "counters": {"cache_hits": 0, "cache_misses": 8},
                    }
                ),
                encoding="utf-8",
            )
            pm = matrix.parse_phase_metrics(phase_json_path=p)
            self.assertTrue(pm["present"])
            self.assertEqual(pm["status"], "present")
            self.assertEqual(pm["counters"]["cache_hits"], 0)
            self.assertEqual(pm["counters"]["cache_misses"], 8)
            self.assertEqual(pm["timings_ms"]["parse"], 0.0)

    def test_phase_metrics_stderr_json_line(self) -> None:
        stderr = 'compiling...\n{"kind":"phases","phases":{"emit":2.2},"phase_counts":{"hits":0}}\n'
        pm = matrix.parse_phase_metrics(stderr=stderr)
        self.assertTrue(pm["present"])
        self.assertEqual(pm["status"], "present")
        self.assertEqual(pm["source"], "stderr:json_line")
        self.assertEqual(pm["counters"], {"hits": 0})
        self.assertEqual(pm["timings_ms"], {"emit": 2.2})

    def test_phase_metrics_invalid_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "bad.json"
            p.write_text("{not-json", encoding="utf-8")
            pm = matrix.parse_phase_metrics(phase_json_path=p)
            self.assertTrue(pm["present"])
            self.assertEqual(pm["status"], "invalid")
            self.assertIsNone(pm["counters"])

    def test_stats_summary_empty_odd_even(self) -> None:
        self.assertEqual(
            matrix._stats_summary([]),
            {"values": [], "min": None, "median": None, "max": None, "count": 0},
        )
        odd = matrix._stats_summary([3.0, 1.0, 2.0])
        self.assertEqual((odd["min"], odd["median"], odd["max"], odd["count"]), (1.0, 2.0, 3.0, 3))
        even = matrix._stats_summary([4.0, 1.0, 3.0, 2.0])
        self.assertEqual((even["min"], even["median"], even["max"], even["count"]), (1.0, 2.5, 4.0, 4))


class WatchdogTest(unittest.TestCase):
    def test_timeout_watchdog_kills_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            metrics = scale._run_with_pgid_sampling(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                dict(scale.os.environ),
                repeat=1,
                sample_ms=15,
                max_rss_bytes=16 * scale.GIB,
                timeout_s=0.15,
                out_dir=out_dir,
                max_swap_delta_mib=4096.0,
            )
            self.assertIsNotNone(metrics.aborted_reason)
            self.assertIn("timeout_exceeded", metrics.aborted_reason or "")
            self.assertLess(metrics.elapsed_s, 3.0)

    def test_rss_watchdog_kills_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            metrics = scale._run_with_pgid_sampling(
                [sys.executable, "-c", "import time; buf = bytearray(16*1024*1024); time.sleep(5)"],
                dict(scale.os.environ),
                repeat=1,
                sample_ms=15,
                max_rss_bytes=1024,  # guaranteed tiny cap
                timeout_s=5.0,
                out_dir=out_dir,
            )
            self.assertIsNotNone(metrics.aborted_reason)
            self.assertIn("concurrent_rss_cap_exceeded", metrics.aborted_reason or "")
            self.assertGreater(metrics.sample_count, 0)

    def test_swap_delta_watchdog_kills_process_group(self) -> None:
        readings = iter([100.0, 250.0, 250.0])

        def fake_swap() -> float:
            return next(readings, 250.0)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            scale, "_read_swap_used_mib", side_effect=fake_swap
        ):
            out_dir = pathlib.Path(tmp)
            metrics = scale._run_with_pgid_sampling(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                dict(scale.os.environ),
                repeat=1,
                sample_ms=15,
                max_rss_bytes=16 * scale.GIB,
                timeout_s=5.0,
                out_dir=out_dir,
                max_swap_delta_mib=100.0,
            )
            self.assertIsNotNone(metrics.aborted_reason)
            self.assertIn("swap_delta_cap_exceeded", metrics.aborted_reason or "")
            self.assertGreaterEqual(metrics.swap_peak_delta_mib, 150.0)

    def test_legacy_cli_help_and_m36_full_refusal(self) -> None:
        import subprocess

        help_res = subprocess.run(
            [sys.executable, str(HERE / "bench_package_hir_scale.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for legacy_flag in (
            "--faber",
            "--plugin",
            "--node",
            "--profiles",
            "--modes",
            "--repeats",
            "--baseline-repeats",
            "--sample-ms",
            "--max-rss-gib",
            "--timeout-s",
            "--skip-capture",
            "--skip-errors",
            "--json-out",
            "--markdown-out",
        ):
            self.assertIn(legacy_flag, help_res.stdout)

        bad_res = subprocess.run(
            [
                sys.executable,
                str(HERE / "bench_package_hir_scale.py"),
                "--profiles",
                "m36",
                "--modes",
                "baseline",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_res.returncode, 0)
        self.assertIn("refusing full local provider carriage", bad_res.stderr)


class MatrixEndToEndSmokeTest(unittest.TestCase):
    def test_matrix_harness_smoke_with_fake_toolchain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fake_plugin = root / "faber-emit-wasm"
            fake_plugin.write_text(
                "#!/bin/sh\n"
                'if [ "$1" = "capabilities" ]; then\n'
                '  cat <<EOF\n'
                '{"protocol_version":1,"target":"wasm","output_extension":"wasm",'
                '"supports_package":true,"supports_build":true,'
                '"package_omit_local_providers":true,"input_tiers":["hir"],'
                '"schema_versions":{"hir":168}}\n'
                'EOF\n'
                "else\n"
                '  printf "\\0asm\\1\\0\\0\\0"\n'
                "fi\n",
                encoding="utf-8",
            )
            fake_plugin.chmod(fake_plugin.stat().st_mode | stat.S_IXUSR)

            fake_faber = root / "faber-edge-deadbeef1234"
            fake_faber.write_text(
                f"#!{sys.executable}\n"
                "import hashlib, json, os, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "if args == ['--version']:\n"
                "    print('faber 1.40.0-test')\n"
                "    raise SystemExit(0)\n"
                "cmd = args[0]\n"
                "out_path = pathlib.Path(args[args.index('-o') + 1])\n"
                "pkg_dir = pathlib.Path(args[-1])\n"
                "if cmd == 'emit':\n"
                "    cap_dir = out_path.parent / 'capture'\n"
                "    cap_dir.mkdir(parents=True, exist_ok=True)\n"
                "    doc = cap_dir / 'module-0.fab'\n"
                "    doc.write_text('+++ sexp hir\\n(artifact)\\n', encoding='utf-8')\n"
                "    (cap_dir / 'package.json').write_text(\n"
                "        json.dumps({'version': 1, 'entry': 'src/main.fab', 'modules': [{'source': 'src/main.fab', 'document': 'module-0.fab'}]}),\n"
                "        encoding='utf-8',\n"
                "    )\n"
                "    import subprocess\n"
                "    emitter = pathlib.Path(os.environ['HOME']) / '.faber' / 'emitters' / 'faber-emit-wasm'\n"
                "    r = subprocess.run([str(emitter), 'emit', str(cap_dir)], capture_output=True)\n"
                "    out_path.write_bytes(r.stdout)\n"
                "    raise SystemExit(r.returncode)\n"
                "if cmd == 'build':\n"
                "    out_path.mkdir(parents=True, exist_ok=True)\n"
                "    h = hashlib.sha256()\n"
                "    for p in sorted(pkg_dir.rglob('*.fab')):\n"
                "        if 'target' in p.relative_to(pkg_dir).parts:\n"
                "            continue\n"
                "        h.update(p.read_bytes())\n"
                "    if '--library-home' in args:\n"
                "        lh = pathlib.Path(args[args.index('--library-home') + 1])\n"
                "        for p in sorted(lh.rglob('*.fab')):\n"
                "            h.update(p.read_bytes())\n"
                "    digest = h.digest()\n"
                "    (out_path / 'out.wasm').write_bytes(b'\\x00asm\\x01\\x00\\x00\\x00' + digest)\n"
                "    cache_marker = pkg_dir / 'target' / 'cache-marker'\n"
                "    hit = 1 if cache_marker.exists() else 0\n"
                "    cache_marker.parent.mkdir(parents=True, exist_ok=True)\n"
                "    cache_marker.write_text('warm', encoding='utf-8')\n"
                "    phase_out = os.environ.get('FAKE_PHASE_JSON')\n"
                "    if phase_out:\n"
                "        pathlib.Path(phase_out).write_text(\n"
                "            json.dumps({'timings_ms': {'total': 1.0}, 'counters': {'cache_hits': hit, 'cache_misses': 1 - hit}}),\n"
                "            encoding='utf-8',\n"
                "        )\n"
                "    raise SystemExit(0)\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            fake_faber.chmod(fake_faber.stat().st_mode | stat.S_IXUSR)

            pkg_dir = root / "sample-pkg"
            pkg_dir.mkdir()
            (pkg_dir / "faber.toml").write_text(
                '[package]\nname = "sample-pkg"\nversion = "0.1.0"\n\n[paths]\nsource = "."\nentry = "main.fab"\n',
                encoding="utf-8",
            )
            (pkg_dir / "main.fab").write_text(
                '+++ toml\nlocale = "en"\n\n+++ faber\nmain {}\n\n+++ text stdout\nok\n',
                encoding="utf-8",
            )
            (pkg_dir / "helper.fab").write_text(
                '+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn h() → int { return 1 }\n',
                encoding="utf-8",
            )

            json_out = root / "report.json"

            def fake_verify(_node, _wasm, expected_checksum, expected_answers, missing_route="dia:nonexistent"):
                return {
                    "host.mjs": {
                        "lines": [str(expected_checksum)],
                        "answers": dict(expected_answers),
                        "missingRouteOutcome": f"threw:missing:{missing_route}",
                    },
                    "browser.mjs": {
                        "lines": [str(expected_checksum)],
                        "answers": dict(expected_answers),
                        "missingRouteOutcome": f"threw:missing:{missing_route}",
                    },
                }

            with mock.patch.object(scale, "verify_wasm_runtime", side_effect=fake_verify):
                rc = matrix.main(
                    [
                        "--faber",
                        str(fake_faber),
                        "--plugin",
                        str(fake_plugin),
                        "--profiles",
                        "m8",
                        "--package",
                        str(pkg_dir),
                        "--mode",
                        "reduced",
                        "--repeats",
                        "1",
                        "--phase-json-env",
                        "FAKE_PHASE_JSON",
                        "--json-out",
                        str(json_out),
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(json_out.read_text(encoding="utf-8"))
            matrix.validate_report_schema(report)
            self.assertEqual(report["compiler"]["revision"], "deadbeef1234")
            self.assertEqual(len(report["profiles"]), 2)

            syn = report["profiles"][0]
            self.assertEqual(syn["key"], "m8")
            self.assertEqual(
                syn["repeat_order"][0]["sequence"],
                ["cold", "unchanged", "local_edit", "external_edit", "clean"],
            )
            self.assertIsNotNone(syn["capture_metrics"])
            self.assertEqual(syn["transport"]["document_count"], 1)
            by_sc = {r["scenario"]: r for r in syn["runs"]}
            # cold clears target -> cache_hits == 0 (present, not absent!)
            self.assertEqual(by_sc["cold"]["phase_metrics"]["status"], "present")
            self.assertEqual(by_sc["cold"]["phase_metrics"]["counters"]["cache_hits"], 0)
            # unchanged preserves target -> cache_hits == 1
            self.assertEqual(by_sc["unchanged"]["phase_metrics"]["counters"]["cache_hits"], 1)
            # clean clears target -> cache_hits == 0
            self.assertEqual(by_sc["clean"]["phase_metrics"]["counters"]["cache_hits"], 0)
            self.assertTrue(syn["invariants"]["unchanged_matches_cold_wasm"])
            self.assertTrue(syn["invariants"]["clean_matches_cold_wasm"])
            self.assertTrue(syn["invariants"]["local_edit_changed_wasm"])
            self.assertTrue(syn["invariants"]["external_edit_changed_wasm"])

            pkg = report["profiles"][1]
            self.assertEqual(pkg["kind"], "package")
            pkg_by_sc = {r["scenario"]: r for r in pkg["runs"]}
            self.assertTrue(pkg_by_sc["external_edit"]["skipped"])
            self.assertEqual(pkg_by_sc["external_edit"]["reason"], "no_external_dependency")
            self.assertEqual(pkg_by_sc["external_edit"]["phase_metrics"]["status"], "absent")


if __name__ == "__main__":
    unittest.main()
