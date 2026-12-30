#!/usr/bin/env python3
"""Unit tests for the H6 BFAB v1 vs compact text decision harness (`bench_bfab_vs_compact_h6.py`)."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_bfab_vs_compact_h6 as h6  # noqa: E402


class BenchBfabVsCompactH6Test(unittest.TestCase):
    def test_interleaved_schedule_alternates_start_order(self) -> None:
        sched = h6.interleaved_schedule(list(h6.MODES), 4)
        self.assertEqual(len(sched), 8)
        starts = [sched[r * 2][1].name for r in range(4)]
        self.assertEqual(starts, ["compact", "bfab_v1", "compact", "bfab_v1"])
        for rep in range(4):
            names = {m.name for r, m in sched if r == rep}
            self.assertEqual(names, {"compact", "bfab_v1"})

    def test_interleaved_schedule_rejects_invalid_args(self) -> None:
        with self.assertRaises(ValueError):
            h6.interleaved_schedule(list(h6.MODES), 0)
        with self.assertRaises(ValueError):
            h6.interleaved_schedule([], 2)

    def test_validate_capabilities_enforces_required_flags(self) -> None:
        good = {
            "package_omit_local_providers": True,
            "package_compact_hir": True,
            "package_bfab_versions": [1],
            "schema_versions": {"hir": 169},
        }
        h6.validate_capabilities(good)

        for key in ("package_omit_local_providers", "package_compact_hir"):
            bad = dict(good)
            bad[key] = False
            with self.assertRaises(RuntimeError):
                h6.validate_capabilities(bad)

        bad_bfab = dict(good, package_bfab_versions=[2])
        with self.assertRaises(RuntimeError):
            h6.validate_capabilities(bad_bfab)

        bad_schema = dict(good, schema_versions={})
        with self.assertRaises(RuntimeError):
            h6.validate_capabilities(bad_schema)

    def test_make_mode_env_toggles_bfab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "home"
            pc = pathlib.Path(tmp) / "pc.json"

            env_c = h6.make_mode_env(home, h6.MODE_BY_NAME["compact"], pc)
            self.assertEqual(env_c["HOME"], str(home))
            self.assertNotIn(h6.EXPERIMENTAL_BFAB_ENV, env_c)
            self.assertEqual(env_c[h6.PHASE_COUNTS_ENV], str(pc))

            env_b = h6.make_mode_env(home, h6.MODE_BY_NAME["bfab_v1"], pc)
            self.assertEqual(env_b[h6.EXPERIMENTAL_BFAB_ENV], "1")

    def test_verify_transport_encoding_accepts_valid_and_rejects_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cdir = root / "compact"
            cdir.mkdir()
            (cdir / "module-0.fab").write_text("+++ sexp hir\n(artifact)\n", encoding="utf-8")
            (cdir / "package.json").write_text(
                json.dumps({"version": 1, "entry": "main.fab", "modules": [{"source": "main.fab", "document": "module-0.fab"}]}),
                encoding="utf-8",
            )
            cinfo = h6.verify_transport_encoding(cdir, h6.MODE_BY_NAME["compact"])
            self.assertEqual(cinfo["hir_encoding"], "text")
            self.assertEqual(cinfo["document_count"], 1)
            with self.assertRaises(AssertionError):
                h6.verify_transport_encoding(cdir, h6.MODE_BY_NAME["bfab_v1"])

            bdir = root / "bfab"
            bdir.mkdir()
            (bdir / "module-0.bfab").write_bytes(b"BFAB\x01\x00\x00\x00")
            (bdir / "package.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "hir_encoding": "bfab",
                        "hir_bfab_version": 1,
                        "entry": "main.fab",
                        "modules": [{"source": "main.fab", "document": "module-0.bfab"}],
                    }
                ),
                encoding="utf-8",
            )
            binfo = h6.verify_transport_encoding(bdir, h6.MODE_BY_NAME["bfab_v1"])
            self.assertEqual(binfo["hir_encoding"], "bfab")
            self.assertEqual(binfo["hir_bfab_version"], 1)
            with self.assertRaises(AssertionError):
                h6.verify_transport_encoding(bdir, h6.MODE_BY_NAME["compact"])

    def test_verify_cold_phase_counts(self) -> None:
        good = {
            "preflight": {"analyses": 1},
            "prepare": {"analyses": 0, "hir_snapshots_encoded": 8},
            "decodes": {"hir_document_decodes": 0},
            "plugin": {"capability_probes": 1, "launches": 1},
        }
        h6.verify_cold_phase_counts(h6.MODE_BY_NAME["compact"], good, 8)
        h6.verify_cold_phase_counts(h6.MODE_BY_NAME["bfab_v1"], good, 8)

        bad = dict(good, prepare={"analyses": 1, "hir_snapshots_encoded": 8})
        with self.assertRaises(AssertionError):
            h6.verify_cold_phase_counts(h6.MODE_BY_NAME["bfab_v1"], bad, 8)

    def test_build_cold_faber_command(self) -> None:
        consumer = pathlib.Path("/tmp/consumer")
        vendor = pathlib.Path("/tmp/vendor")
        out_wasm = pathlib.Path("/tmp/out.wasm")
        out_dir = pathlib.Path("/tmp/out")

        self.assertEqual(
            h6.build_cold_faber_command("faber", "emit", consumer, vendor_home=vendor, out_path=out_wasm),
            ["faber", "emit", "--target", "wasm", "--no-ir-cache", "--library-home", str(vendor), "-o", str(out_wasm), str(consumer)],
        )
        self.assertEqual(
            h6.build_cold_faber_command("faber", "emit", consumer, out_path=out_wasm, disable_ir_cache=False),
            ["faber", "emit", "--target", "wasm", "-o", str(out_wasm), str(consumer)],
        )
        self.assertEqual(
            h6.build_cold_faber_command("faber", "build", consumer, vendor_home=vendor, out_dir=out_dir),
            ["faber", "build", "--target", "wasm", "--no-ir-cache", "--out-dir", str(out_dir), "--library-home", str(vendor), str(consumer)],
        )
        self.assertEqual(
            h6.build_cold_faber_command("faber", "build", consumer, out_dir=out_dir, disable_ir_cache=False),
            ["faber", "build", "--target", "wasm", "--out-dir", str(out_dir), str(consumer)],
        )

        with self.assertRaises(ValueError):
            h6.build_cold_faber_command("faber", "check", consumer, out_dir=out_dir)
        with self.assertRaises(ValueError):
            h6.build_cold_faber_command("faber", "emit", consumer, out_dir=out_dir)
        with self.assertRaises(ValueError):
            h6.build_cold_faber_command("faber", "build", consumer, out_path=out_wasm)

    def test_derive_cold_ir_cache_mode(self) -> None:
        consumer = pathlib.Path("/tmp/consumer")
        out_wasm = pathlib.Path("/tmp/out.wasm")
        out_dir = pathlib.Path("/tmp/out")
        emit_cold = h6.build_cold_faber_command("faber", "emit", consumer, out_path=out_wasm)
        build_cold = h6.build_cold_faber_command("faber", "build", consumer, out_dir=out_dir)
        build_warm = h6.build_cold_faber_command("faber", "build", consumer, out_dir=out_dir, disable_ir_cache=False)

        self.assertEqual(h6.derive_cold_ir_cache_mode([emit_cold, build_cold]), "disabled")
        self.assertEqual(h6.derive_cold_ir_cache_mode([emit_cold, build_warm]), "mixed")
        self.assertEqual(h6.derive_cold_ir_cache_mode([build_warm]), "enabled")
        with self.assertRaises(ValueError):
            h6.derive_cold_ir_cache_mode([])

        self.assertEqual(
            h6.derive_cold_ir_cache_mode([["faber", "build", "--out-dir", "--no-ir-cache", str(consumer)]]),
            "enabled",
        )
        self.assertEqual(
            h6.derive_cold_ir_cache_mode([["faber", "build", "--", "--no-ir-cache"]]),
            "enabled",
        )

    def test_evaluate_decision_rejects_unverified_or_enabled_cold_cache(self) -> None:
        derived_mixed = h6.derive_cold_ir_cache_mode(
            [
                h6.build_cold_faber_command("faber", "emit", pathlib.Path("/tmp/c"), out_path=pathlib.Path("/tmp/o.wasm")),
                h6.build_cold_faber_command(
                    "faber",
                    "build",
                    pathlib.Path("/tmp/c"),
                    out_dir=pathlib.Path("/tmp/o"),
                    disable_ir_cache=False,
                ),
            ]
        )
        self.assertEqual(derived_mixed, "mixed")
        for report in (
            {},
            {"cold_ir_cache_mode": "enabled"},
            {"cold_ir_cache_mode": "mixed"},
            {"cold_ir_cache_mode": derived_mixed},
            {"cold_ir_cache_mode": None},
        ):
            with self.subTest(report=report), self.assertRaisesRegex(ValueError, "IR cache disabled"):
                h6.evaluate_decision(report)

    def test_run_target_records_all_three_cold_command_routes(self) -> None:
        fake_pc = {
            "preflight": {"analyses": 1},
            "prepare": {
                "analyses": 0,
                "hir_snapshots_encoded": 1,
                "hir_provider_snapshots_encoded": 0,
                "hir_omitted_local_edges": 0,
            },
            "decodes": {"hir_document_decodes": 0, "hir_artifact_validations": 0},
            "transport": {
                "transport_bytes_written": 100,
                "peak_pending_document_bytes": 100,
                "document_writes": 1,
                "manifest_writes": 1,
            },
            "plugin": {"capability_probes": 1, "launches": 1},
        }
        seen_by_runner: list[list[str]] = []

        def fake_run(cmd: list[str], env: dict[str, str], **_: object) -> types.SimpleNamespace:
            seen_by_runner.append(list(cmd))
            pc_path = env.get(h6.PHASE_COUNTS_ENV)
            if pc_path is not None:
                pathlib.Path(pc_path).write_text(json.dumps(fake_pc), encoding="utf-8")
            return types.SimpleNamespace(
                returncode=0,
                aborted_reason=None,
                elapsed_s=0.1,
                parent_peak_rss_bytes=10 * h6.base.MIB,
                child_peak_rss_bytes=5 * h6.base.MIB,
                concurrent_peak_rss_bytes=12 * h6.base.MIB,
                swap_delta_mib=0.0,
                swap_peak_delta_mib=0.0,
                wasm_sha256="a" * 64,
                wasm_bytes=8,
            )

        recorded: list[list[str]] = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(h6.base, "_run_with_pgid_sampling", side_effect=fake_run),
            mock.patch.object(
                h6,
                "verify_transport_encoding",
                side_effect=lambda _d, mode: {
                    "mode": mode.name,
                    "hir_encoding": "bfab" if mode.experimental_bfab else "text",
                    "document_count": 1,
                    "total_document_bytes": 10,
                    "package_json_bytes": 10,
                    "total_transport_bytes": 20,
                    "largest_document_bytes": 10,
                },
            ),
            mock.patch.object(h6, "_run_standalone_plugin", return_value=(0.05, 4 * h6.base.MIB, 0.0, 0.0, "a" * 64, 8)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = pathlib.Path(tmp)
            h6._run_target(
                target_name="tiny",
                target_kind="diamond",
                faber_path="faber",
                plugin_path=root / "plugin",
                raw_caps={"schema_versions": {"hir": 169}},
                node_path="node",
                vendor_home=root / "vendor",
                consumer_dir=root / "consumer",
                expected_modules=1,
                repeats=1,
                breakdown_repeats=1,
                sample_ms=15,
                max_rss_bytes=h6.base.GIB,
                max_swap_delta_mib=256.0,
                timeout_s=30.0,
                skip_runtime=True,
                cold_commands=recorded,
            )

        self.assertEqual(recorded, seen_by_runner)
        self.assertEqual([cmd[1] for cmd in recorded], ["emit", "emit", "build", "build", "build", "build"])
        self.assertEqual(h6.derive_cold_ir_cache_mode(recorded), "disabled")

    def test_main_derives_cold_ir_cache_mode_from_executed_commands(self) -> None:
        caps = {
            "package_omit_local_providers": True,
            "package_compact_hir": True,
            "package_bfab_versions": [1],
            "schema_versions": {"hir": 169},
        }
        fake_entry = {
            "name": "m8",
            "kind": "diamond",
            "modules": 8,
            "transport": {
                "compact": {"total_transport_bytes": 100},
                "bfab_v1": {"total_transport_bytes": 40},
            },
            "modes": {
                "compact": {"elapsed_s": {"median": 1.0}, "concurrent_peak_rss_mib": {"median": 10.0}},
                "bfab_v1": {"elapsed_s": {"median": 0.8}, "concurrent_peak_rss_mib": {"median": 9.0}},
            },
            "breakdown": {
                "compact": {"writer_only_s": {"median": 0.5}, "reader_s": {"median": 0.5}},
                "bfab_v1": {"writer_only_s": {"median": 0.4}, "reader_s": {"median": 0.4}},
            },
            "ratios": {
                "transport_bfab_to_compact": 0.4,
                "e2e_wall_bfab_to_compact": 0.8,
                "e2e_conc_rss_bfab_to_compact": 0.9,
            },
            "parity": {"all_modes_byte_identical": True, "runtime_all_ok": True},
        }
        fake_fstats = types.SimpleNamespace(
            source_lines=10,
            local_modules=8,
            distinct_local_edges=8,
            local_import_stmts=8,
            expected_checksum=0,
            expected_answers={},
        )

        def run_case(commands_to_record: list[list[str]]) -> dict:
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                faber_bin = root / "faber"
                plugin_bin = root / "plugin"
                faber_bin.write_bytes(b"faber")
                plugin_bin.write_bytes(b"plugin")
                json_out = root / "report.json"

                def fake_target(**kwargs: object) -> dict:
                    cold_commands = kwargs["cold_commands"]
                    assert isinstance(cold_commands, list)
                    cold_commands.extend(commands_to_record)
                    return json.loads(json.dumps(fake_entry))

                with (
                    mock.patch.object(h6.subprocess, "run", return_value=types.SimpleNamespace(stdout=json.dumps(caps))),
                    mock.patch.object(h6.platform, "platform", return_value="test-platform"),
                    mock.patch.object(
                        h6.base,
                        "build_diamond_fixture",
                        return_value=(root / "vendor", root / "consumer", fake_fstats),
                    ),
                    mock.patch.object(h6, "_run_target", side_effect=fake_target),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    rc = h6.main(
                        [
                            "--faber",
                            str(faber_bin),
                            "--plugin",
                            str(plugin_bin),
                            "--profiles",
                            "m8",
                            "--skip-cache",
                            "--skip-runtime",
                            "--json-out",
                            str(json_out),
                        ]
                    )
                    self.assertEqual(rc, 0)
                    return json.loads(json_out.read_text(encoding="utf-8"))

        consumer = pathlib.Path("/tmp/consumer")
        emit_cold = h6.build_cold_faber_command("faber", "emit", consumer, out_path=pathlib.Path("/tmp/out.wasm"))
        build_cold = h6.build_cold_faber_command("faber", "build", consumer, out_dir=pathlib.Path("/tmp/out"))
        build_warm = h6.build_cold_faber_command(
            "faber",
            "build",
            consumer,
            out_dir=pathlib.Path("/tmp/out"),
            disable_ir_cache=False,
        )

        ok_report = run_case([emit_cold, build_cold])
        self.assertEqual(ok_report["cold_ir_cache_mode"], "disabled")

        with self.assertRaisesRegex(ValueError, r"IR cache disabled; got 'mixed'"):
            run_case([emit_cold, build_warm])

        with self.assertRaisesRegex(ValueError, r"IR cache disabled; got 'enabled'"):
            run_case([build_warm])

    def test_evaluate_decision_ship_revise_stop(self) -> None:
        def mk_report(wall_ratio: float, rss_ratio: float, size_ratio: float, parity: bool = True) -> dict:
            return {
                "cold_ir_cache_mode": "disabled",
                "targets": [
                    {
                        "name": "m80-x5-b535",
                        "modules": 80,
                        "ratios": {
                            "e2e_wall_bfab_to_compact": wall_ratio,
                            "e2e_conc_rss_bfab_to_compact": rss_ratio,
                            "transport_bfab_to_compact": size_ratio,
                        },
                        "parity": {
                            "all_modes_byte_identical": parity,
                            "runtime_all_ok": parity,
                        },
                    }
                ]
            }

        ship = h6.evaluate_decision(mk_report(0.85, 1.02, 0.33))
        self.assertEqual(ship["verdict"], "SHIP")
        self.assertTrue(ship["wall_win"])
        self.assertFalse(ship["rss_reentry_ok"])
        self.assertIn("prerequisite", ship["h7_implication"])

        ship_rss = h6.evaluate_decision(mk_report(1.01, 0.88, 0.33))
        self.assertEqual(ship_rss["verdict"], "SHIP")
        self.assertFalse(ship_rss["wall_win"])
        self.assertTrue(ship_rss["rss_reentry_ok"])
        self.assertTrue(ship_rss["rss_win"])

        revise = h6.evaluate_decision(mk_report(1.35, 0.99, 0.33))
        self.assertEqual(revise["verdict"], "REVISE")
        self.assertFalse(revise["wall_win"])
        self.assertTrue(revise["rss_reentry_ok"])
        self.assertIn("NOT needed", revise["h7_implication"])
        self.assertIn("meets the O4 concurrent peak RSS bar", revise["reasons"][0])
        self.assertIn("does not beat compact text on end-to-end wall time", revise["reasons"][0])
        self.assertNotIn(
            "does not beat compact text on end-to-end wall time or concurrent peak RSS",
            revise["reasons"][0],
        )

        revise_rss = h6.evaluate_decision(mk_report(1.35, 1.05, 0.33))
        self.assertEqual(revise_rss["verdict"], "REVISE")
        self.assertFalse(revise_rss["rss_reentry_ok"])
        self.assertIn(
            "does not beat compact text on end-to-end wall time or concurrent peak RSS",
            revise_rss["reasons"][0],
        )

        stop_size = h6.evaluate_decision(mk_report(1.10, 1.05, 0.80))
        self.assertEqual(stop_size["verdict"], "STOP")
        self.assertFalse(stop_size["rss_reentry_ok"])

        stop_parity = h6.evaluate_decision(mk_report(0.70, 0.70, 0.30, parity=False))
        self.assertEqual(stop_parity["verdict"], "STOP")


if __name__ == "__main__":
    unittest.main()
