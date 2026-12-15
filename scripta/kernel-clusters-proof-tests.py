#!/usr/bin/env python3
"""Focused stdlib tests for the exact modules used by the proof CLI."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from kernel_clusters_proof import cases, cli, g3_gate, support, topology, tls_proxy, wire


class OracleAndOutputTests(unittest.TestCase):
    def test_edge_oracle_matches_independent_fixture(self):
        self.assertEqual(
            support.oracle(5, 3),
            {"step_sums": [92, 77, 65], "field": [0, 17, 27, 21, 0]},
        )

    def test_parser_reads_every_sum_and_cell(self):
        expected = support.oracle(5, 3)
        text = "sums\n" + "\n".join(map(str, expected["step_sums"]))
        text += "\nfield\n" + "\n".join(map(str, expected["field"])) + "\n"
        self.assertEqual(support.parse_output(text, 5, 3), expected)

    def test_parser_rejects_truncated_field(self):
        with self.assertRaises(ValueError):
            support.parse_output("sums\n92\n77\n65\nfield\n0\n17\n", 5, 3)

    def test_faber_command_uses_the_pinned_package(self):
        command = support.run_command(Path("/tmp/faber"), Path("/tmp/out"), 5, 3)
        self.assertEqual(command[2], str(support.PACKAGE))
        self.assertEqual(command[-4:], ["--", "5", "3", "0"])


class TopologyTests(unittest.TestCase):
    def test_configs_are_fresh_and_workers_are_external(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = topology.topology(root / "first")
            second = topology.topology(root / "second")
            private = topology.topology(root / "private", private=True)
            first_data = json.loads(first.read_text())
            second_data = json.loads(second.read_text())
            private_data = json.loads(private.read_text())
            self.assertFalse(first_data["spawn_local"])
            self.assertFalse(private_data["spawn_local"])
            self.assertTrue(private_data["local"])
            self.assertNotEqual(first_data["workers"][0]["job"], second_data["workers"][0]["job"])
            self.assertNotEqual(first_data["workers"][0]["session"], second_data["workers"][0]["session"])
            self.assertEqual(len(first_data["workers"]), 3)
            self.assertEqual(len(private_data["workers"][0]["partitions"]), 6)
            for worker in first_data["workers"]:
                sidecar = json.loads((first.parent / ("worker-%s.json" % worker["worker"])).read_text())
                own_member = next(row for row in sidecar["members"] if row["worker"] == worker["worker"])
                self.assertEqual(sidecar["endpoint"], own_member["endpoint"])
                self.assertEqual(len(sidecar["partitions"]), 2)

    def test_proxy_topology_reserves_separate_backend_and_proxy_ports(self):
        with tempfile.TemporaryDirectory() as temporary:
            cluster_path, proxies = topology.topology(Path(temporary), with_proxy=True)
            try:
                cluster = json.loads(cluster_path.read_text())
                self.assertFalse(cluster["spawn_local"])
                self.assertEqual(len(proxies), 3)
                for index, spec in enumerate(proxies):
                    self.assertEqual(
                        cluster["workers"][index]["endpoint"],
                        "127.0.0.1:%s" % spec["listen_socket"].getsockname()[1],
                    )
                    self.assertNotEqual(cluster["workers"][index]["endpoint"], spec["target_endpoint"])
                    sidecar = json.loads(Path(spec["config"]).read_text())
                    self.assertEqual(sidecar["endpoint"], spec["target_endpoint"])
            finally:
                for spec in proxies:
                    spec["listen_socket"].close()

    def test_cli_config_case_uses_same_topology_generator(self):
        with tempfile.TemporaryDirectory() as temporary:
            with contextlib.redirect_stdout(io.StringIO()):
                result = cli.main(["--case", "configs", "--out", temporary])
            receipt = json.loads((Path(temporary) / "receipt.json").read_text())
        self.assertEqual(result, 0)
        self.assertTrue(receipt["passed"])
        self.assertFalse(receipt["private_spawn_local"])
        self.assertFalse(receipt["process_spawn_local"])
        self.assertEqual(len(receipt["process_worker_configs"]), 3)

    def test_failure_configs_use_a_four_second_worker_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, mode = support._failure_topology("failure-wrong-cert", Path(temporary))
            self.assertIsNone(mode)
            document = json.loads(config.read_text())
            self.assertEqual([worker["timeout_ms"] for worker in document["workers"]], [4000] * 3)

    def test_stale_and_malformed_controls_use_real_proxy_paths(self):
        expected = {
            "failure-stale-handle": "stale-handle",
            "failure-stale-read": "stale-read",
            "failure-malformed-frame": "malformed-frame",
            "failure-malformed-component": "malformed-component",
        }
        with tempfile.TemporaryDirectory() as temporary:
            for case, mode in expected.items():
                with self.subTest(case=case):
                    topology_result, actual_mode = support._failure_topology(case, Path(temporary) / case)
                    config, proxy_specs = topology_result
                    try:
                        self.assertEqual(actual_mode, mode)
                        self.assertTrue(config.is_file())
                    finally:
                        for spec in proxy_specs:
                            spec["listen_socket"].close()


class ProtocolFrameTests(unittest.TestCase):
    @staticmethod
    def frame(request, message, tail=b""):
        payload = b"j" * 16 + b"s" * 16
        payload += wire._encode_varint(request) + wire._encode_varint(message) + tail
        return b"FKCP" + (1).to_bytes(2, "big") + len(payload).to_bytes(4, "big") + payload

    def test_incremental_scanner_tracks_submit_batch(self):
        frame = self.frame(7, 12, b"launches")
        scanner = wire.FrameScanner()
        self.assertEqual(scanner.feed(frame[:7]), [])
        self.assertEqual(scanner.feed(frame[7:]), [frame])
        info = wire.frame_info(frame)
        self.assertEqual((info["version"], info["request"], info["message"]), (1, 7, 12))

    def test_version_mutation_preserves_frame_length(self):
        frame = self.frame(1, 0)
        changed, event = wire.rewrite_frame(frame, "wrong-version")
        self.assertEqual(event, "protocol-version-mutated")
        self.assertEqual(changed[:4], frame[:4])
        self.assertEqual(changed[4:6], b"\0\0")
        self.assertEqual(changed[6:], frame[6:])

    def test_wrong_digest_mutates_prepare_payload_only(self):
        payload = (wire._encode_varint(4) + wire._encode_varint(1)
                   + wire._encode_varint(512) + b"d" * 32)
        frame = self.frame(9, 2, payload)
        changed, event = wire.rewrite_frame(frame, "wrong-digest")
        self.assertEqual(event, "artifact-digest-mutated")
        self.assertEqual(wire.frame_info(changed)["message"], 2)
        self.assertEqual(len(changed), len(frame))
        self.assertNotEqual(changed, frame)

    @classmethod
    def _remote_handle(cls, worker, handle, generation):
        return (wire._encode_varint(worker) + b"i" * 16
                + wire._encode_varint(handle) + wire._encode_varint(generation))

    def test_decodes_begin_transfer_and_peer_chunk_completion_identity(self):
        destination = self._remote_handle(2, 9, 3)
        begin = self.frame(
            8,
            14,
            self._remote_handle(1, 7, 2) + destination
            + wire._encode_varint(4) + wire._encode_varint(12)
            + wire._encode_varint(8) + wire._encode_varint(5)
            + wire._encode_varint(39) + wire._encode_varint(1)
            + wire._encode_varint(41) + wire._encode_varint(40),
        )
        peer = self.frame(
            9,
            17,
            wire._encode_varint(40) + destination
            + wire._encode_varint(12) + wire._encode_varint(5)
            + wire._encode_varint(4) + b"halo" + b"\x01",
        )
        transfer = wire.decode_begin_transfer(begin)
        chunk = wire.decode_peer_chunk(peer)
        self.assertEqual(transfer["completion"], 40)
        self.assertEqual(transfer["destination_handle"], chunk["destination_handle"])
        self.assertEqual(transfer["consumers"], [41])
        self.assertEqual(chunk["transfer"], 40)
        self.assertEqual(chunk["destination_worker"], 2)
        self.assertEqual((chunk["data"], chunk["last"]), (b"halo", True))

    def test_decodes_submit_batch_launch_waits_and_window(self):
        launch = (
            wire._encode_varint(1) + wire._encode_varint(8)
            + wire._encode_varint(18) + wire._encode_varint(1)
            + wire._encode_varint(100) + wire._encode_varint(10)
            + wire._encode_varint(96) + wire._encode_varint(20)
            + wire._encode_varint(1)
            + wire._encode_varint(0) + self._remote_handle(2, 9, 3)
            + wire._encode_varint(0) + wire._encode_varint(80)
            + wire._encode_varint(4124) + wire._encode_varint(96)
            + wire._encode_varint(4) + wire._encode_varint(1)
            + wire._encode_varint(1) + wire._encode_varint(100)
            + wire._encode_varint(10) + wire._encode_varint(5)
            + wire._encode_varint(0) + wire._encode_varint(1)
            + wire._encode_varint(40)
            + wire._encode_varint(41)
        )
        batch = self.frame(10, 12, wire._encode_varint(1) + launch)
        rows = wire.decode_submit_batch(batch)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["logical_call"], 18)
        self.assertEqual((rows[0]["range_start"], rows[0]["range_len"]), (100, 10))
        self.assertEqual(rows[0]["waits"], [40])
        self.assertEqual(rows[0]["completion"], 41)

    def test_decodes_completed_ack_identity(self):
        frame = self.frame(12, 19, wire._encode_varint(41))
        self.assertEqual(wire.decode_completion(frame), 41)

    def test_decodes_allocation_partition_for_remote_handle(self):
        frame = self.frame(
            3,
            5,
            wire._encode_varint(4) + self._remote_handle(2, 9, 3)
            + wire._encode_varint(80) + wire._encode_varint(16),
        )
        allocation = wire.decode_allocate(frame)
        self.assertEqual(allocation["partition"], 4)
        self.assertEqual(allocation["handle"]["worker"], 2)
        self.assertEqual(allocation["bytes"], 80)

    def test_frame_reader_rejects_bad_magic(self):
        with self.assertRaises(ValueError):
            wire.frame_info(b"bad!" + bytes(20))


class AdmissionFailureEvidenceTests(unittest.TestCase):
    CASES = {
        "failure-invalid-count": (
            "cluster_configuration_invalid",
            "requested partition/thread count differs from topology",
            None,
        ),
        "failure-thread-budget": (
            "cluster_configuration_invalid",
            "requested partition/thread count differs from topology",
            None,
        ),
        "failure-over-budget": (
            "E_DEVICE_OUT_OF_MEMORY",
            "allocation exceeds the partition budget",
            {"device": {"runtime": {"gpu_launch_count": 0}}},
        ),
        "failure-wrong-cert": (
            "E_INTERNAL",
            "worker 1 connect: TLS certificate verification failed",
            None,
        ),
    }

    def test_accepts_only_each_control_case_specific_admission_evidence(self):
        for case, (identity, marker, stats) in self.CASES.items():
            with self.subTest(case=case):
                evidence, findings = cases._failure_admission_evidence(
                    case,
                    1,
                    [identity],
                    marker,
                    stats,
                    stats_present=stats is not None,
                )
                self.assertEqual(findings, [])
                self.assertIsNotNone(evidence["launch_accounting"])

    def test_rejects_unrelated_parse_diagnostics_for_all_admission_controls(self):
        for case, (_identity, marker, stats) in self.CASES.items():
            with self.subTest(case=case):
                _evidence, findings = cases._failure_admission_evidence(
                    case,
                    1,
                    ["E_PARSE"],
                    marker,
                    stats,
                    stats_present=stats is not None,
                )
                self.assertTrue(any("case-specific diagnostic" in item for item in findings))
                self.assertTrue(any("unrelated diagnostic" in item for item in findings))

    def test_identity_parser_recognizes_the_preflight_issue(self):
        with tempfile.TemporaryDirectory() as temporary:
            stdout = Path(temporary) / "stdout"
            stderr = Path(temporary) / "stderr"
            stdout.write_text("")
            stderr.write_text("error[PKG001:cluster_configuration_invalid] rejection\n")
            identities = support._error_identities(stdout, stderr)
        self.assertIn("PKG001:cluster_configuration_invalid", identities)
        _evidence, findings = cases._failure_admission_evidence(
            "failure-invalid-count",
            1,
            identities,
            "requested partition/thread count differs from topology",
            None,
        )
        self.assertEqual(findings, [])

    def test_rejects_diagnostic_free_unexplained_124_for_all_admission_controls(self):
        for case, (_identity, _marker, stats) in self.CASES.items():
            with self.subTest(case=case):
                _evidence, findings = cases._failure_admission_evidence(
                    case,
                    124,
                    [],
                    "",
                    stats,
                    stats_present=stats is not None,
                )
                self.assertTrue(any("timeout status 124" in item for item in findings))
                self.assertTrue(any("case-specific diagnostic" in item for item in findings))

    def test_rejects_present_stats_without_a_valid_zero_gpu_launch_count(self):
        for case, (identity, marker, _stats) in self.CASES.items():
            with self.subTest(case=case):
                for invalid_stats in (
                    {},
                    {"device": {"runtime": {"gpu_launch_count": True}}},
                    {"device": {"runtime": {"gpu_launch_count": 1}}},
                ):
                    with self.subTest(stats=invalid_stats):
                        _evidence, findings = cases._failure_admission_evidence(
                            case,
                            1,
                            [identity],
                            marker,
                            invalid_stats,
                            stats_present=True,
                        )
                        self.assertTrue(any(
                            "launch count" in item or "launched kernel work" in item
                            for item in findings
                        ))


class ReceiptAndCleanupTests(unittest.TestCase):
    def test_receipt_is_written_before_failure_verdict_returns(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with contextlib.redirect_stdout(io.StringIO()):
                code = support.record_result(output, {"case": "failure-test"}, ["failure not observed"])
            receipt = json.loads((output / "receipt.json").read_text())
        self.assertEqual(code, 1)
        self.assertFalse(receipt["passed"])
        self.assertEqual(receipt["findings"], ["failure not observed"])

    def test_uncoded_tool_error_is_not_reported_as_a_structured_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            stdout = Path(temporary) / "stdout"
            stderr = Path(temporary) / "stderr"
            stdout.write_text("")
            stderr.write_text("error[uncoded] tool <unknown>\nerror[E_DEVICE_INVALID_HANDLE]\n")
            self.assertEqual(support._error_identities(stdout, stderr), ["E_DEVICE_INVALID_HANDLE"])

    def test_cleanup_reaps_only_owned_process_group(self):
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        worker = {"process": process, "pid": process.pid}
        try:
            elapsed = topology.reap_workers([worker], timeout=5)
        finally:
            if process.poll() is None:
                import os
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
        self.assertLess(elapsed, 5)
        self.assertTrue(worker["reaped"])


class ClusterCoverageTests(unittest.TestCase):
    @staticmethod
    def cluster(cells, timesteps):
        base, extra = divmod(cells, 6)
        workers = []
        for worker_id in range(3):
            partition_ids = [worker_id * 2, worker_id * 2 + 1]
            partitions = []
            entries = []
            launches = []
            completion = 1
            reduction_bytes = 0
            for partition_id in partition_ids:
                start = partition_id * base + min(partition_id, extra)
                size = base + (1 if partition_id < extra else 0)
                partitions.append({"id": partition_id, "threads": 3, "configured_threads": 3,
                                   "worker_priorities": ["qos-user-initiated"] * 3})
                if size:
                    reduction_bytes += size * 4 * timesteps
                    entries.extend([
                        {"partition": partition_id, "entry": "k7", "completed_launches": 1,
                         "completed_lanes": size},
                        {"partition": partition_id, "entry": "k8",
                         "completed_launches": timesteps * min(3, size),
                         "completed_lanes": timesteps * size},
                    ])
                    launches.append({"entry": "k7", "partition": partition_id,
                                     "logical_call": 3, "start": start, "len": size,
                                     "completion": completion})
                    completion += 1
                    if size == 1:
                        ranges = [(start, 1)]
                    elif size == 2:
                        ranges = [(start, 1), (start + 1, 1)]
                    else:
                        ranges = [(start, 1), (start + 1, size - 2), (start + size - 1, 1)]
                    for step in range(timesteps):
                        for range_start, range_len in ranges:
                            launches.append({"entry": "k8", "partition": partition_id,
                                             "logical_call": 18 + step, "start": range_start,
                                             "len": range_len, "completion": completion})
                            completion += 1
            workers.append({"process_id": 101 + worker_id, "threads": 6,
                            "partitions": partitions, "entries": entries, "launches": launches,
                            "reduction_bytes": reduction_bytes,
                            "completed_reductions": timesteps * sum(
                                partition["threads"] > 0 and (base + (1 if partition["id"] < extra else 0)) > 0
                                for partition in partitions
                            ),
                            "command_submit_count": 0,
                            "blocking_wait_count": 0,
                            "blocking_wait_ns": 0,
                            "completed_launches": sum(
                                1 for _launch in launches
                            ),
                            "unlogged_launches": 0})
        return {"workers": workers, "completed_logical_calls": 1 + 2 * timesteps,
                "field_bytes": timesteps * 40 if cells == 1031 else 0,
                "network_field_bytes": timesteps * 16 if cells == 1031 else 0}

    def test_accepts_actual_full_pinned_lane_and_payload_coverage(self):
        self.assertEqual(
            support.validate_cluster_coverage(self.cluster(1031, 24), 1031, 24, 3, {101, 102, 103}),
            [],
        )

    def test_rejects_missing_lane_from_aggregate_stats(self):
        cluster = self.cluster(1031, 24)
        cluster["workers"][0]["entries"][0]["completed_lanes"] -= 1
        findings = support.validate_cluster_coverage(cluster, 1031, 24, 3, {101, 102, 103})
        self.assertTrue(any("launch/lane aggregates" in finding for finding in findings))

    def test_rejects_missing_observed_worker_priority(self):
        cluster = self.cluster(1031, 24)
        cluster["workers"][0]["partitions"][0]["worker_priorities"] = []
        findings = support.validate_cluster_coverage(cluster, 1031, 24, 3, {101, 102, 103})
        self.assertTrue(any("observed priorities" in finding for finding in findings))

    def test_rejects_a_gap_in_a_logged_advance_range(self):
        cluster = self.cluster(1031, 24)
        next(row for row in cluster["workers"][0]["launches"] if row["entry"] == "k8")["start"] += 1
        findings = support.validate_cluster_coverage(cluster, 1031, 24, 3, {101, 102, 103})
        self.assertTrue(any("gap or overlap" in finding for finding in findings))

    def test_rejects_missing_completed_logical_call_total(self):
        cluster = self.cluster(1031, 24)
        del cluster["completed_logical_calls"]
        findings = support.validate_cluster_coverage(cluster, 1031, 24, 3, {101, 102, 103})
        self.assertTrue(any("source-level kernel call" in finding for finding in findings))

    def test_edge_case_excludes_empty_partition_from_lane_expectations(self):
        self.assertEqual(
            support.validate_cluster_coverage(self.cluster(5, 3), 5, 3, 3, {101, 102, 103}),
            [],
        )

    def test_failure_cli_routes_to_one_failure_implementation(self):
        self.assertIn("failure-wrong-version", cli._failure_cases())
        self.assertIn("mutate_partition_budget", cases._run_failure.__code__.co_names)
        self.assertNotIn("set_partition_budget", cases._run_failure.__code__.co_names)

    def test_g3_gate_records_interior_progress_before_dependent_release(self):
        gate = g3_gate.G3Gate()
        handle = {"worker": 2, "incarnation": "69" * 16, "id": 9, "generation": 3}
        gate.allocate(2, {"partition": 4, "handle": handle})
        gate.submit_batch(2, 1, [{"logical_call": 3, "waits": []}])
        gate.begin_transfer(40, {"destination_handle": handle,
                                 "destination_offset": 0, "version": 1, "bytes": 4})
        launch = {"logical_call": 18, "partition": 4, "waits": [], "bindings": [
            {"slot": 0, "handle": handle, "writable": False,
             "byte_offset": 4, "byte_len": 16},
        ]}
        gate.submit_batch(2, 2, [launch])
        self.assertTrue(gate.observe_peer_chunk({
            "transfer": 40, "data_bytes": 4, "destination_worker": 2,
            "destination_handle": handle, "offset": 0, "version": 1, "last": True,
        }, proxy_worker=2))
        progress = gate.batch_completed(2, 2, [launch])
        self.assertTrue(progress["gate_held"])
        self.assertEqual(progress["partition"], 4)
        self.assertEqual(progress["read_range"], [4, 20])
        gate.release()
        boundary = dict(launch, waits=[40])
        events = gate.submit_batch(2, 3, [boundary])
        self.assertEqual(events[0][0], "dependent-batch-after-release")
        self.assertFalse(gate.snapshot()["dependent_after_release"])
        completion = gate.batch_completed(2, 3, [boundary])
        self.assertFalse(completion["gate_held"])
        self.assertFalse(gate.snapshot()["dependent_before_release"])
        self.assertEqual(len(gate.snapshot()["dependent_submissions_after_release"]), 1)
        self.assertEqual(len(gate.snapshot()["dependent_after_release"]), 1)
        self.assertEqual(gate.snapshot()["peer_chunk_bytes"], 4)

    def test_g3_dependency_must_wait_for_the_held_transfer(self):
        gate = g3_gate.G3Gate()
        handle = {"worker": 2, "incarnation": "69" * 16, "id": 9, "generation": 3}
        gate.allocate(2, {"partition": 4, "handle": handle})
        gate.submit_batch(2, 1, [{"logical_call": 3, "waits": []}])
        gate.begin_transfer(40, {"destination_handle": handle,
                                 "destination_offset": 0, "version": 1, "bytes": 4})
        independent = {"logical_call": 18, "partition": 4, "waits": [41], "bindings": [
            {"slot": 0, "handle": handle, "writable": False,
             "byte_offset": 4, "byte_len": 16},
        ]}
        gate.begin_transfer(41, {"destination_handle": handle,
                                 "destination_offset": 4, "version": 1, "bytes": 4})
        gate.submit_batch(2, 2, [independent])
        self.assertTrue(gate.observe_peer_chunk({
            "transfer": 40, "data_bytes": 4, "destination_worker": 2,
            "destination_handle": handle, "offset": 0, "version": 1, "last": True,
        }, proxy_worker=2))
        self.assertFalse(gate.snapshot()["dependent_before_release"])


class G3ProxyErrorTests(unittest.TestCase):
    def test_rejects_actual_relay_and_connection_errors(self):
        for event_name in ("proxy-relay-error", "proxy-connection-error"):
            with self.subTest(event=event_name):
                findings = cases._g3_proxy_error_findings([{"event": event_name}])
                self.assertEqual(len(findings), 1)

    def test_accepts_clean_proxy_events(self):
        self.assertEqual(
            cases._g3_proxy_error_findings([{"event": "peer-chunk-released"}]),
            [],
        )


class WireMutationTests(unittest.TestCase):
    @staticmethod
    def frame(message, body):
        payload = bytes(32) + wire._encode_varint(7) + wire._encode_varint(message) + body
        return b"FKCP" + (1).to_bytes(2, "big") + len(payload).to_bytes(4, "big") + payload

    def allocate_frame(self):
        handle = wire._encode_varint(1) + bytes([0x11]) * 16
        handle += wire._encode_varint(9) + wire._encode_varint(1)
        return self.frame(5, wire._encode_varint(0) + handle
                          + wire._encode_varint(16) + wire._encode_varint(4))

    def test_stale_handle_control_changes_only_authenticated_handle_incarnation(self):
        frame = self.allocate_frame()
        mutated, event = wire.rewrite_frame(frame, "stale-handle")
        decoded = wire.decode_allocate(mutated)
        self.assertEqual(event, "stale-handle-mutated")
        self.assertEqual(decoded["handle"]["worker"], 1)
        self.assertNotEqual(decoded["handle"]["incarnation"], "11" * 16)
        self.assertEqual(decoded["handle"]["id"], 9)
        self.assertEqual(decoded["handle"]["generation"], 1)

    def test_malformed_frame_is_distinct_from_invalid_allocate_component(self):
        launch = b"".join(wire._encode_varint(value)
                          for value in (1, 1, 18, 0, 0, 1, 0, 4, 0, 0, 0, 1))
        frame = self.frame(12, wire._encode_varint(1) + launch)
        self.assertEqual(len(wire.decode_submit_batch(frame)), 1)
        truncated, frame_event = wire.rewrite_frame(frame, "malformed-frame")
        info = wire.frame_info(truncated)
        self.assertEqual(frame_event, "malformed-frame-truncated")
        self.assertEqual(info["message"], 12)
        self.assertEqual(int.from_bytes(truncated[6:10], "big"), len(truncated) - 10)
        with self.assertRaises(ValueError):
            wire.decode_submit_batch(truncated)
        component, component_event = wire.rewrite_frame(self.allocate_frame(), "malformed-component")
        decoded = wire.decode_allocate(component)
        self.assertEqual(component_event, "malformed-component-mutated")
        self.assertEqual(decoded["alignment"], 3)
        self.assertEqual(wire.frame_info(component)["message"], 5)

    def test_stale_read_control_increments_only_the_handle_generation(self):
        handle = wire._encode_varint(1) + bytes([0x11]) * 16
        handle += wire._encode_varint(9) + wire._encode_varint(1)
        body = handle + b"".join(wire._encode_varint(value) for value in (0, 4, 1, 0))
        frame = self.frame(8, body)
        original = wire.decode_read_handle(frame)
        mutated, event = wire.rewrite_frame(frame, "stale-read")
        changed = wire.decode_read_handle(mutated)
        self.assertEqual(event, "stale-read-generation-mutated")
        self.assertEqual(changed["generation"], original["generation"] + 1)
        self.assertEqual({key: changed[key] for key in ("worker", "incarnation", "id")},
                         {key: original[key] for key in ("worker", "incarnation", "id")})

    def test_fault_decoder_retains_structured_identity_fields(self):
        fault_body = wire._encode_varint(3) + wire._encode_varint(1)
        fault_body += wire._encode_varint(24) + wire._encode_varint(0)
        self.assertEqual(
            wire.decode_fault(self.frame(20, fault_body)),
            {"code": "StaleHandle", "logical_call": 24, "lane": None},
        )


class FullDuplexRelayTests(unittest.TestCase):
    class GuardedTlsSocket:
        def __init__(self, incoming):
            self.incoming = [incoming]
            self.sent = []
            self.active_operation = None
            self.lock = threading.Lock()

        def pending(self):
            return 1 if self.incoming else 0

        def recv(self, _limit):
            with self.lock:
                if self.active_operation is not None:
                    raise AssertionError("same TLS socket was used concurrently")
                self.active_operation = "recv"
            try:
                time.sleep(0.01)
                return self.incoming.pop(0) if self.incoming else b""
            finally:
                with self.lock:
                    self.active_operation = None

        def sendall(self, data):
            with self.lock:
                if self.active_operation is not None:
                    raise AssertionError("same TLS socket was used concurrently")
                self.active_operation = "send"
            try:
                time.sleep(0.01)
                self.sent.append(data)
            finally:
                with self.lock:
                    self.active_operation = None

    @staticmethod
    def frame(request, message):
        payload = bytes(32) + wire._encode_varint(request) + wire._encode_varint(message)
        return b"FKCP" + (1).to_bytes(2, "big") + len(payload).to_bytes(4, "big") + payload

    def test_bidirectional_frames_share_one_owner_per_tls_socket(self):
        client_frame = self.frame(3, 0)
        worker_frame = self.frame(4, 1)
        client = self.GuardedTlsSocket(client_frame)
        worker = self.GuardedTlsSocket(worker_frame)
        proxy = object.__new__(tls_proxy.TlsFrameProxy)
        proxy.stopping = threading.Event()
        proxy.g3_gate = None
        proxy.events = queue.Queue()
        proxy.spec = {"worker": 1}
        proxy.mode = None
        state = {
            "submit_requests": set(),
            "transfer_requests": set(),
            "submit_batches": {},
            "mutated": False,
            "first_client_frame": True,
            "held_peer_chunks": [],
        }
        select_all = lambda readers, _writers, _errors, _timeout: (readers, [], [])
        with mock.patch.object(tls_proxy.select, "select", side_effect=select_all):
            proxy._relay_bidirectional(client, worker, state)
        self.assertEqual(worker.sent, [client_frame])
        self.assertEqual(client.sent, [worker_frame])
        events = []
        while not proxy.events.empty():
            events.append(proxy.events.get_nowait())
        self.assertTrue(any(event.get("direction") == "client-to-worker" for event in events))
        self.assertTrue(any(event.get("direction") == "worker-to-client" for event in events))


if __name__ == "__main__":
    unittest.main()
