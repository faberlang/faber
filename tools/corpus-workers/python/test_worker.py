"""Unit and loopback E2E tests for the persistent FCH1 Python check worker."""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
import socket
import stat
import struct
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import checker
import fch1
import worker


class TestFch1ProtocolParity(unittest.TestCase):
    def test_header_layout_and_round_trip(self) -> None:
        val = {
            "nil": None,
            "bool": True,
            "int": -42_000_000_000,
            "float": 3.5,
            "str": "hello channel",
            "bytes": bytes([0, 1, 127, 255]),
            "list": [1, "two", False],
            "nested": {"k": 99},
        }
        f1 = fch1.RawFrame.with_value(
            fch1.FrameKind.OPEN,
            fch1.FLAG_END_STREAM,
            fch1.DEFAULT_TTL,
            7,
            0,
            "@org/svc:op",
            val,
        )
        f2 = fch1.RawFrame(
            kind=fch1.FrameKind.WINDOW_UPDATE,
            flags=0,
            ttl=1,
            hops=0,
            conv_id=7,
            seq=1,
            deadline_ms=5000,
            route="",
            payload=fch1.encode_window_update(262_144),
        )
        f3 = fch1.RawFrame(
            kind=fch1.FrameKind.DONE,
            flags=0,
            ttl=1,
            hops=3,
            conv_id=7,
            seq=2,
            deadline_ms=0,
            route="",
            payload=b"",
        )

        raw_f1 = fch1.encode_raw_frame(f1)
        self.assertEqual(raw_f1[:4], b"FCH1")
        self.assertEqual(raw_f1[4], 4)  # FrameKind::Open
        self.assertEqual(raw_f1[5], 1)  # FLAG_END_STREAM
        self.assertEqual(raw_f1[6], 128)  # DEFAULT_TTL
        self.assertEqual(raw_f1[7], 0)  # hops
        self.assertEqual(struct.unpack_from("<IIIHHI", raw_f1, 8), (7, 0, 0, 11, 0, len(f1.payload)))
        self.assertEqual(raw_f1[28:39], b"@org/svc:op")

        wire = raw_f1 + fch1.encode_raw_frame(f2) + fch1.encode_raw_frame(f3)
        dec = fch1.FrameDecoder()
        out = []
        for i in range(0, len(wire), 5):
            dec.push(wire[i : i + 5])
            while (frame := dec.next_frame()) is not None:
                out.append(frame)

        self.assertEqual(out, [f1, f2, f3])
        self.assertEqual(out[0].decode_payload(), val)
        self.assertEqual(fch1.decode_window_update(out[1].payload), 262_144)
        self.assertIsNone(out[2].decode_payload())

    def test_value_golden_bytes_all_8_tags(self) -> None:
        self.assertEqual(fch1.encode_value_vec(None), b"")
        self.assertIsNone(fch1.decode_value(b""))
        self.assertEqual(fch1.decode_value(b"\x00"), None)
        self.assertEqual(fch1.encode_value_vec(False), b"\x01\x00")
        self.assertEqual(fch1.encode_value_vec(True), b"\x01\x01")
        self.assertEqual(fch1.encode_value_vec(-1), b"\x02" + struct.pack("<q", -1))
        self.assertEqual(fch1.encode_value_vec("hi"), b"\x03\x02\x00\x00\x00hi")
        self.assertEqual(fch1.encode_value_vec(b"\x00\xff"), b"\x04\x02\x00\x00\x00\x00\xff")
        self.assertEqual(fch1.encode_value_vec([None, True]), b"\x05\x02\x00\x00\x00\x00\x01\x01")
        self.assertEqual(
            fch1.encode_value_vec({"a": 5}),
            b"\x06\x01\x00\x00\x00\x01\x00\x00\x00a\x02" + struct.pack("<q", 5),
        )
        self.assertEqual(fch1.encode_value_vec(3.5), b"\x07" + struct.pack("<d", 3.5))
        # bool must not encode as int
        self.assertEqual(fch1.decode_value(fch1.encode_value_vec(True)), True)
        self.assertIs(type(fch1.decode_value(fch1.encode_value_vec(True))), bool)

    def test_rejects_bad_frames_and_deep_values(self) -> None:
        bad_magic = b"BAD!" + b"\x00" * (fch1.HEADER_LEN - 4)
        dec = fch1.FrameDecoder()
        dec.push(bad_magic)
        with self.assertRaises(fch1.ProtoError):
            dec.next_frame()

        bad_kind = b"FCH1\xfa" + b"\x00" * (fch1.HEADER_LEN - 5)
        dec2 = fch1.FrameDecoder()
        dec2.push(bad_kind)
        with self.assertRaises(fch1.ProtoError):
            dec2.next_frame()

        bad_route_utf8 = struct.pack("<4sBBBBIIIHH I", b"FCH1", 4, 0, 1, 0, 1, 0, 0, 1, 0, 0) + b"\xff"
        dec3 = fch1.FrameDecoder()
        dec3.push(bad_route_utf8)
        with self.assertRaises(fch1.ProtoError):
            dec3.next_frame()

        v: object = None
        for _ in range(70):
            v = [v]
        raw = fch1.encode_value_vec(v)
        with self.assertRaises(fch1.ProtoError):
            fch1.decode_value(raw)

        with self.assertRaises(fch1.ProtoError):
            fch1.decode_value(b"\x00\x00")  # trailing bytes

        with self.assertRaises(fch1.ProtoError):
            fch1.decode_value(b"\xfe")  # invalid tag

    def test_lsa_and_dbd_golden_vectors(self) -> None:
        neighbors = [1, 4, 17, 1024]
        routes = ["@mesh/n-0:compute", "@mesh/pool:work"]
        wire = fch1.encode_lsa(42, 1_700_000_000_000, 9, neighbors, routes)
        self.assertEqual(
            fch1.decode_lsa(wire),
            fch1.LsaData(42, 1_700_000_000_000, 9, neighbors, routes, []),
        )
        self.assertIsNone(fch1.decode_lsa(wire[:-1]))

        legacy = fch1.encode_lsa(1, 2, 3, [], [])
        self.assertEqual(fch1.encode_lsa_with_endpoints(1, 2, 3, [], [], []), legacy)
        ep_wire = fch1.encode_lsa_with_endpoints(1, 2, 3, [], [], ["tcp://a:1"])
        self.assertEqual(ep_wire, legacy + b"EP\x01\x01\x09\x00tcp://a:1")
        assert ep_wire is not None
        decoded = fch1.decode_lsa(ep_wire)
        assert decoded is not None
        self.assertEqual(decoded.endpoints, ["tcp://a:1"])
        for trailer in (b"junk", b"EP\x02\x01", b"EP\x01\x00", b"EP\x01\x11"):
            self.assertIsNone(fch1.decode_lsa(legacy + trailer))

        entries = [(i, 2, 3, i in (0, 7, 8)) for i in range(10)]
        legacy_entries = [(o, i, s) for (o, i, s, _) in entries]
        expected_dbd = fch1.encode_dbd_summary(legacy_entries) + b"EP\x01\x81\x01"
        self.assertEqual(fch1.encode_endpoint_dbd(entries), expected_dbd)
        self.assertEqual(fch1.decode_endpoint_dbd(expected_dbd), entries)
        plain = fch1.encode_dbd_summary(legacy_entries)
        self.assertEqual(
            fch1.decode_endpoint_dbd(plain),
            [(o, i, s, False) for (o, i, s) in legacy_entries],
        )
        one_entry_dbd = fch1.encode_dbd_summary([(1, 2, 3)])
        for trailer in (b"E", b"EP\x02\x01", b"EP\x01", b"EP\x01\x02", b"EP\x01\x01\x00", b"junk"):
            self.assertIsNone(fch1.decode_endpoint_dbd(one_entry_dbd + trailer))

    def test_valid_mesh_endpoint_matches_rust(self) -> None:
        for ok in (
            "tcp://example.com:123",
            "tls://127.0.0.1:443",
            "ws://[::1]:8080/path",
            "wss://example.com:443/",
        ):
            self.assertTrue(fch1.valid_mesh_endpoint(ok), ok)
        for bad in (
            "file:///tmp/x",
            "tcp://user@host:1",
            "tcp://host:0",
            "tcp://host",
            "tcp://*:1",
            "tcp://0.0.0.0:1",
            "tcp://[::]:1",
            "tcp://host:65536",
            "tcp://host:1/path",
            "ws://host:1/?x",
            "ws://host:1/#x",
            "tcp://host:1 ",
            "tcp://[broken]:1",
            "tcp://host:1:2",
            "tcp://[::ffff:0.0.0.0]:1",
            "ws://host:1/%00",
            "ws://host:1/%xx",
        ):
            self.assertFalse(fch1.valid_mesh_endpoint(bad), bad)
        self.assertEqual(fch1.fnv1a_64("@mesh/n-1:compute"), fch1.fnv1a_64("@mesh/n-1:compute"))
        self.assertNotEqual(fch1.fnv1a_64("@mesh/n-1:compute"), fch1.fnv1a_64("@mesh/n-2:compute"))


class TestChecker(unittest.TestCase):
    def _req(self, files: list[dict[str, object]], job_id: str = "j-1") -> dict[str, object]:
        return {
            "job_id": job_id,
            "case_id": "corpus/test/case.fab",
            "target": "python",
            "tier": "check",
            "entry": "main.py",
            "files": files,
            "args": [],
            "stdin": None,
            "timeout_ms": 5000,
        }

    def test_single_file_valid_and_does_not_execute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "should_not_exist"
            src = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('boom')\nraise RuntimeError('nope')\n"
            resp = checker.check_target_job(self._req([{"path": "main.py", "content": src}]))
            self.assertTrue(resp["ok"], resp["diagnostics"])
            self.assertEqual(resp["phase"], "check")
            self.assertEqual(resp["stdout"], b"")
            self.assertEqual(resp["stderr"], b"")
            self.assertIsNone(resp["exit_code"])
            self.assertFalse(marker.exists())

    def test_single_file_syntax_and_compile_errors(self) -> None:
        bad = checker.check_target_job(self._req([{"path": "main.py", "content": "def f(:\n    pass\n"}]))
        self.assertFalse(bad["ok"])
        self.assertIn("main.py:1:", bad["diagnostics"])
        self.assertIn("SyntaxError", bad["diagnostics"])

        bad_ctrl = checker.check_target_job(self._req([{"path": "main.py", "content": "break\n"}]))
        self.assertFalse(bad_ctrl["ok"])
        self.assertIn("SyntaxError", bad_ctrl["diagnostics"])

        bad_utf8 = checker.check_target_job(self._req([{"path": "main.py", "content": b"\xff\xfe"}]))
        self.assertFalse(bad_utf8["ok"])
        self.assertIn("UnicodeDecodeError", bad_utf8["diagnostics"])

    def test_package_files_v1_valid_and_broken_imports(self) -> None:
        valid_bundle = [
            {
                "path": "_faber_error.py",
                "content": "class FaberError(Exception):\n    pass\n",
            },
            {
                "path": "pkg/__init__.py",
                "content": "from .helpers import greet\n",
            },
            {
                "path": "pkg/helpers.py",
                "content": "from _faber_error import FaberError\ndef greet(name):\n    return name\n",
            },
            {
                "path": "main.py",
                "content": (
                    "import json\n"
                    "from _faber_error import FaberError\n"
                    "import pkg.helpers as h\n"
                    "from pkg import greet\n"
                    "print(json.dumps(greet('ok')), h.greet('ok'))\n"
                ),
            },
        ]
        ok = checker.check_target_job(self._req(valid_bundle))
        self.assertTrue(ok["ok"], ok["diagnostics"])

        missing_shared = [f for f in valid_bundle if f["path"] != "_faber_error.py"]
        r1 = checker.check_target_job(self._req(missing_shared))
        self.assertFalse(r1["ok"])
        self.assertIn("_faber_error.py", r1["diagnostics"])

        broken_rel = [
            {"path": "pkg/__init__.py", "content": "from .nope import x\n"},
            {"path": "main.py", "content": "import pkg\n"},
        ]
        r2 = checker.check_target_job(self._req(broken_rel))
        self.assertFalse(r2["ok"])
        self.assertIn("relative import `.nope`", r2["diagnostics"])

        escape_rel = [
            {"path": "pkg/sub.py", "content": "from ...outside import x\n"},
            {"path": "main.py", "content": "import pkg.sub\n"},
        ]
        r3 = checker.check_target_job(self._req(escape_rel))
        self.assertFalse(r3["ok"])
        self.assertIn("escapes bundle root", r3["diagnostics"])

        missing_sym = [
            {"path": "helpers.py", "content": "def present():\n    return 1\n"},
            {"path": "main.py", "content": "from helpers import absent\n"},
        ]
        r4 = checker.check_target_job(self._req(missing_sym))
        self.assertFalse(r4["ok"])
        self.assertIn("cannot import name `absent`", r4["diagnostics"])

        traversal = [{"path": "../escape.py", "content": "x = 1\n"}]
        r5 = checker.check_target_job(self._req(traversal))
        self.assertFalse(r5["ok"])
        self.assertIn("escaping bundle path", r5["diagnostics"])

    def test_optional_typechecker_invoked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_tc = Path(tmp) / "fake_mypy.py"
            fake_tc.write_text("#!/usr/bin/env python3\nimport sys\nprint('main.py:1: error: bad type')\nsys.exit(1)\n")
            fake_tc.chmod(fake_tc.stat().st_mode | stat.S_IEXEC)
            resp = checker.check_target_job(
                self._req([{"path": "main.py", "content": "x = 1\n"}]),
                typecheck_name="mypy",
                typecheck_bin=str(fake_tc),
            )
            self.assertFalse(resp["ok"])
            self.assertEqual(resp["phase"], "typecheck")
            self.assertIn("bad type", resp["diagnostics"])


class TestWebSocketLoopback(unittest.TestCase):
    def test_ws_handshake_headers_ping_and_chunked_binary_frame(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        seen_auth: list[str] = []
        chunk_sizes: list[int] = []
        received_frames: list[fch1.RawFrame] = []
        errors: list[BaseException] = []

        def server() -> None:
            conn, _ = srv.accept()
            try:
                buf = bytearray()
                while b"\r\n\r\n" not in buf:
                    buf.extend(conn.recv(4096))
                head, tail = bytes(buf).split(b"\r\n\r\n", 1)
                hdrs = {}
                for line in head.decode("latin-1").split("\r\n")[1:]:
                    k, v = line.split(":", 1)
                    hdrs[k.strip().lower()] = v.strip()
                seen_auth.append(hdrs.get("authorization", ""))
                accept = base64.b64encode(
                    hashlib.sha1((hdrs["sec-websocket-key"] + fch1.WS_GUID).encode("ascii")).digest()
                ).decode("ascii")
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                # Send a WS Ping before reading FCH1 frames.
                conn.sendall(bytes([0x89, 0x04]) + b"ping")
                dec = fch1.FrameDecoder()
                raw_buf = bytearray(tail)

                def take(n: int) -> bytes:
                    while len(raw_buf) < n:
                        raw_buf.extend(conn.recv(65536))
                    out = bytes(raw_buf[:n])
                    del raw_buf[:n]
                    return out

                while not received_frames:
                    b0, b1 = take(2)
                    opcode = b0 & 0x0F
                    masked = (b1 & 0x80) != 0
                    self.assertTrue(masked)
                    length = b1 & 0x7F
                    if length == 126:
                        length = struct.unpack("!H", take(2))[0]
                    elif length == 127:
                        length = struct.unpack("!Q", take(8))[0]
                    mask_key = take(4)
                    payload = fch1._ws_mask(take(length), mask_key)
                    if opcode == fch1.WS_OP_PONG:
                        continue
                    chunk_sizes.append(len(payload))
                    dec.push(payload)
                    while (fr := dec.next_frame()) is not None:
                        received_frames.append(fr)
                        resp = fch1.encode_raw_frame(
                            fch1.RawFrame(kind=fch1.FrameKind.PONG, seq=fr.seq, ttl=1)
                        )
                        conn.sendall(bytes([0x82, len(resp)]) + resp)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                conn.close()
                srv.close()

        t = threading.Thread(target=server, daemon=True)
        t.start()
        tr = fch1.connect_endpoint(
            f"ws://127.0.0.1:{port}/mesh",
            ws_headers={"Authorization": "Bearer test-token"},
            timeout=5.0,
        )
        try:
            big = fch1.RawFrame(
                kind=fch1.FrameKind.ITEM,
                ttl=1,
                conv_id=3,
                seq=9,
                payload=b"Z" * (600 * 1024),
            )
            tr.send_frame(big)
            reply = tr.recv_frame()
            self.assertEqual(reply.kind, fch1.FrameKind.PONG)
            self.assertEqual(reply.seq, 9)
        finally:
            tr.close()
        t.join(timeout=5.0)
        self.assertEqual(errors, [])
        self.assertEqual(seen_auth, ["Bearer test-token"])
        self.assertTrue(all(sz <= fch1.WS_MAX_CHUNK_BYTES for sz in chunk_sizes))
        self.assertGreaterEqual(len(chunk_sizes), 2)
        self.assertEqual(len(received_frames[0].payload), 600 * 1024)

    def _run_bad_ws_frames(self, raw_bytes: bytes) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def server() -> None:
            conn, _ = srv.accept()
            try:
                buf = bytearray()
                while b"\r\n\r\n" not in buf:
                    buf.extend(conn.recv(4096))
                head = bytes(buf).split(b"\r\n\r\n", 1)[0]
                hdrs = {}
                for line in head.decode("latin-1").split("\r\n")[1:]:
                    k, v = line.split(":", 1)
                    hdrs[k.strip().lower()] = v.strip()
                accept = base64.b64encode(
                    hashlib.sha1((hdrs["sec-websocket-key"] + fch1.WS_GUID).encode("ascii")).digest()
                ).decode("ascii")
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                    + raw_bytes
                )
            finally:
                conn.close()
                srv.close()

        t = threading.Thread(target=server, daemon=True)
        t.start()
        tr = fch1.connect_endpoint(f"ws://127.0.0.1:{port}/mesh", timeout=2.0)
        try:
            with self.assertRaises(fch1.ProtoError):
                tr.recv_frame()
        finally:
            tr.close()
        t.join(timeout=2.0)

    def test_ws_rejects_oversized_and_malformed_frame_headers(self) -> None:
        cases = [
            # Oversized control ping (126 bytes; no payload sent)
            bytes([0x89, 126]) + struct.pack("!H", 126),
            # Fragmented control ping (FIN=0)
            bytes([0x09, 0]),
            # Non-minimal 16-bit length (10 encoded with 126)
            bytes([0x82, 126]) + struct.pack("!H", 10),
            # Non-minimal 64-bit length (1000 encoded with 127)
            bytes([0x82, 127]) + struct.pack("!Q", 1000),
            # MSB-set 64-bit length
            bytes([0x82, 127]) + struct.pack("!Q", 1 << 63),
            # Oversized single data frame (16 MiB + 1; no payload sent)
            bytes([0x82, 127]) + struct.pack("!Q", fch1.WS_MAX_MESSAGE_BYTES + 1),
            # Reassembled fragmented message exceeding 16 MiB (1 + 16 MiB; cont payload not sent)
            bytes([0x02, 1]) + b"x" + bytes([0x80, 127]) + struct.pack("!Q", fch1.WS_MAX_MESSAGE_BYTES),
        ]
        for raw in cases:
            with self.subTest(header=raw.hex()):
                self._run_bad_ws_frames(raw)


class TestMockCoordinatorUnixE2E(unittest.TestCase):
    def test_register_jobs_ping_and_drain_round_trip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fch1-py-") as tmp:
            sock_path = os.path.join(tmp, "coord.sock")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            srv.listen(1)

            seen: dict[str, object] = {}
            responses: dict[str, dict[str, object]] = {}
            errors: list[BaseException] = []
            cfg = worker.WorkerConfig(
                connect=f"unix://{sock_path}",
                worker_id="py-w1.local",
                node_id=7,
                coord_node_id=65000,
                slots=2,
                link_timeout_s=5.0,
            )
            w = worker.PythonCorpusWorker(cfg)

            def coordinator() -> None:
                conn, _ = srv.accept()
                tr = fch1.SocketTransport(conn)
                tr.settimeout(5.0)
                try:
                    # 1. Mesh Hello exchange
                    hello = tr.recv_frame()
                    self.assertEqual(hello.kind, fch1.FrameKind.HELLO)
                    hello_val = hello.decode_payload()
                    self.assertEqual(
                        hello_val,
                        {"kind": "mesh", "lsa_endpoints": 1, "node_id": 7},
                    )
                    tr.send_frame(
                        fch1.RawFrame.with_value(
                            fch1.FrameKind.HELLO,
                            0,
                            1,
                            0,
                            0,
                            "",
                            {"kind": "mesh", "lsa_endpoints": 1, "node_id": 65000},
                        )
                    )
                    tr.send_frame(
                        fch1.RawFrame(
                            kind=fch1.FrameKind.DBD,
                            ttl=1,
                            payload=fch1.encode_endpoint_dbd([(65000, 1, 1, False)]),
                        )
                    )

                    # 2. Expect LSA, DBD, and RegisterRequest
                    while "register" not in seen:
                        fr = tr.recv_frame()
                        if fr.kind == fch1.FrameKind.LSA:
                            seen["lsa"] = fch1.decode_lsa(fr.payload)
                        elif fr.kind == fch1.FrameKind.DBD:
                            seen["dbd"] = fch1.decode_endpoint_dbd(fr.payload)
                        elif fr.kind == fch1.FrameKind.OPEN:
                            self.assertEqual(fr.route, worker.COORD_REGISTER_ROUTE)
                            self.assertEqual(fr.flags & fch1.FLAG_END_STREAM, fch1.FLAG_END_STREAM)
                            # node_id 7 < 65000 => odd conv_id
                            self.assertEqual(fr.conv_id % 2, 1)
                            seen["register"] = fr.decode_payload()
                            tr.send_frame(
                                fch1.RawFrame.with_value(
                                    fch1.FrameKind.ITEM,
                                    fch1.FLAG_END_STREAM,
                                    fch1.DEFAULT_TTL,
                                    fr.conv_id,
                                    0,
                                    "",
                                    {"accepted": True, "reason": None},
                                )
                            )

                    # 3. Verify Ping -> Pong
                    tr.send_frame(fch1.RawFrame(kind=fch1.FrameKind.PING, ttl=1, seq=42))
                    pong = tr.recv_frame()
                    while pong.kind in (fch1.FrameKind.LSA, fch1.FrameKind.DBD):
                        pong = tr.recv_frame()
                    self.assertEqual(pong.kind, fch1.FrameKind.PONG)
                    self.assertEqual(pong.seq, 42)

                    # 4. Dispatch 4 check jobs (valid/invalid single-file + valid/broken multi-file)
                    jobs = [
                        {
                            "job_id": "ok-single",
                            "case_id": "ref/ok.fab",
                            "target": "python",
                            "tier": "check",
                            "entry": "main.py",
                            "files": [{"path": "main.py", "content": "def main():\n    return 42\n"}],
                            "args": [],
                            "stdin": None,
                            "timeout_ms": 5000,
                        },
                        {
                            "job_id": "bad-single",
                            "case_id": "ref/bad.fab",
                            "target": "python",
                            "tier": "check",
                            "entry": "main.py",
                            "files": [{"path": "main.py", "content": "def main(:\n"}],
                            "args": [],
                            "stdin": None,
                            "timeout_ms": 5000,
                        },
                        {
                            "job_id": "ok-pkg",
                            "case_id": "prod/ok",
                            "target": "python",
                            "tier": "check",
                            "entry": "main.py",
                            "files": [
                                {"path": "_faber_error.py", "content": "class FaberError(Exception):\n    pass\n"},
                                {"path": "lib.py", "content": "from _faber_error import FaberError\nVALUE = 7\n"},
                                {"path": "main.py", "content": "from lib import VALUE\nprint(VALUE)\n"},
                            ],
                            "args": [],
                            "stdin": None,
                            "timeout_ms": 5000,
                        },
                        {
                            "job_id": "bad-pkg",
                            "case_id": "prod/bad",
                            "target": "python",
                            "tier": "check",
                            "entry": "main.py",
                            "files": [
                                {"path": "lib.py", "content": "VALUE = 7\n"},
                                {"path": "main.py", "content": "from _faber_error import FaberError\n"},
                            ],
                            "args": [],
                            "stdin": None,
                            "timeout_ms": 5000,
                        },
                    ]
                    for idx, job in enumerate(jobs):
                        conv_id = 2 + idx * 2  # coordinator 65000 > 7 => even conv_ids
                        tr.send_frame(
                            fch1.RawFrame.with_value(
                                fch1.FrameKind.OPEN,
                                fch1.FLAG_END_STREAM,
                                fch1.DEFAULT_TTL,
                                conv_id,
                                0,
                                "corpus:w/py-w1.local",
                                job,
                            )
                        )
                    while len(responses) < len(jobs):
                        fr = tr.recv_frame()
                        self.assertEqual(fr.kind, fch1.FrameKind.ITEM)
                        self.assertEqual(fr.flags & fch1.FLAG_END_STREAM, fch1.FLAG_END_STREAM)
                        payload = fr.decode_payload()
                        responses[payload["job_id"]] = payload

                    # 5. Stop worker and expect DrainNotice
                    w.stop()
                    drain = tr.recv_frame()
                    self.assertEqual(drain.kind, fch1.FrameKind.OPEN)
                    self.assertEqual(drain.route, worker.COORD_DRAIN_ROUTE)
                    seen["drain"] = drain.decode_payload()
                    tr.send_frame(
                        fch1.RawFrame(
                            kind=fch1.FrameKind.DONE,
                            flags=fch1.FLAG_END_STREAM,
                            ttl=fch1.DEFAULT_TTL,
                            conv_id=drain.conv_id,
                        )
                    )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                finally:
                    tr.close()
                    srv.close()

            t = threading.Thread(target=coordinator, daemon=True)
            t.start()
            stats = w.run()
            t.join(timeout=5.0)

            self.assertEqual(errors, [])
            self.assertTrue(stats.registered)
            self.assertTrue(stats.drain_sent)
            self.assertEqual(stats.jobs_completed, 2)
            self.assertEqual(stats.jobs_failed, 2)

            lsa = seen["lsa"]
            assert isinstance(lsa, fch1.LsaData)
            self.assertEqual(lsa.origin, 7)
            self.assertEqual(lsa.neighbors, [65000])
            self.assertEqual(lsa.routes, ["corpus:w/py-w1.local"])

            reg = seen["register"]
            assert isinstance(reg, dict)
            self.assertEqual(
                set(reg.keys()),
                {
                    "protocol_version",
                    "worker_id",
                    "node_id",
                    "route",
                    "kind",
                    "slots",
                    "max_inflight_bytes",
                    "capabilities",
                },
            )
            self.assertEqual(reg["protocol_version"], 1)
            self.assertEqual(reg["worker_id"], "py-w1.local")
            self.assertEqual(reg["route"], "corpus:w/py-w1.local")
            self.assertEqual(reg["kind"], "target")
            self.assertEqual(reg["capabilities"][0]["target"], "python")
            self.assertEqual(reg["capabilities"][0]["tiers"], ["check"])

            expected_resp_keys = {
                "job_id",
                "ok",
                "phase",
                "refusal_class",
                "refusal_feature",
                "diagnostics",
                "exit_code",
                "stdout",
                "stderr",
                "files",
                "timing_ms",
            }
            for resp in responses.values():
                self.assertEqual(set(resp.keys()), expected_resp_keys)
                self.assertIsInstance(resp["stdout"], bytes)
                self.assertIsInstance(resp["stderr"], bytes)

            self.assertTrue(responses["ok-single"]["ok"])
            self.assertFalse(responses["bad-single"]["ok"])
            self.assertTrue(responses["ok-pkg"]["ok"])
            self.assertFalse(responses["bad-pkg"]["ok"])
            self.assertEqual(
                seen["drain"],
                {"worker_id": "py-w1.local", "reason": "shutdown"},
            )


if __name__ == "__main__":
    unittest.main()
