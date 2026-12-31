#!/usr/bin/env python3
"""Persistent FCH1 Python check-tier worker for ``faber corpus --mesh``.

Connects to a coordinator node over Unix socket, TCP, TLS 1.3 mTLS, or
RFC 6455 WebSocket (``ws://``/``wss://``), completes the mesh ``Hello`` /
``DBD`` / ``LSA`` handshake, registers ``corpus:w/<worker_id>`` on
``corpus:coord/register``, and validates incoming ``TargetJobRequest`` payloads
in-process without spawning per-case subprocesses.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import re
import signal
import socket
import sys
import threading
import time
from typing import Any, Optional

import checker
import fch1

PROTOCOL_VERSION = 1
COORD_REGISTER_ROUTE = "corpus:coord/register"
COORD_DRAIN_ROUTE = "corpus:coord/drain"
DEFAULT_COORD_NODE_ID = 65000
DEFAULT_MAX_INFLIGHT_BYTES = 64 * 1024 * 1024
_WORKER_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def worker_route(worker_id: str) -> str:
    return f"corpus:w/{worker_id}"


def validate_worker_id(worker_id: str) -> None:
    if not _WORKER_ID_RE.match(worker_id):
        raise ValueError(
            f"invalid worker_id {worker_id!r}: must match [A-Za-z0-9._-]{{1,128}}"
        )


def parse_ws_headers(raw_headers: list[str]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for item in raw_headers:
        if ":" not in item:
            raise ValueError(f"invalid --ws-header (expected 'Name: Value'): {item!r}")
        name, val = item.split(":", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"empty header name in --ws-header: {item!r}")
        headers[name] = val.strip()
    return headers


@dataclass(slots=True)
class WorkerConfig:
    connect: str
    worker_id: str
    node_id: int
    coord_node_id: int = DEFAULT_COORD_NODE_ID
    node_name: Optional[str] = None
    slots: int = 1
    max_inflight_bytes: int = DEFAULT_MAX_INFLIGHT_BYTES
    typecheck: str = "none"
    tls: Optional[fch1.TlsConfig] = None
    ws_headers: dict[str, str] = field(default_factory=dict)
    link_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        validate_worker_id(self.worker_id)
        if not (0 <= self.node_id <= 65535):
            raise ValueError(f"node_id out of u16 range: {self.node_id}")
        if not (0 <= self.coord_node_id <= 65535):
            raise ValueError(f"coord_node_id out of u16 range: {self.coord_node_id}")
        if self.node_id == self.coord_node_id:
            raise ValueError("node_id must differ from coord_node_id")
        if self.slots < 1:
            raise ValueError(f"slots must be >= 1, got {self.slots}")
        if self.max_inflight_bytes < 1:
            raise ValueError("max_inflight_bytes must be >= 1")
        if self.node_name is None:
            self.node_name = f"node-{self.node_id}"


@dataclass(slots=True)
class WorkerStats:
    registered: bool = False
    drain_sent: bool = False
    jobs_completed: int = 0
    jobs_failed: int = 0
    jobs_rejected: int = 0


def _estimate_request_bytes(req: Any) -> int:
    if not isinstance(req, dict):
        return 0
    total = 0
    files = req.get("files")
    if isinstance(files, list):
        for f in files:
            if isinstance(f, dict):
                content = f.get("content")
                if isinstance(content, str):
                    total += len(content.encode("utf-8"))
                elif isinstance(content, (bytes, bytearray)):
                    total += len(content)
    return total


class PythonCorpusWorker:
    """Stateful FCH1 check-tier worker speaking the ``faber:mesh`` peer protocol."""

    def __init__(self, cfg: WorkerConfig) -> None:
        self.cfg = cfg
        self.route = worker_route(cfg.worker_id)
        self.stats = WorkerStats()
        self._stop = threading.Event()
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._transport: Optional[fch1.SocketTransport | fch1.WebSocketTransport] = None
        self._peer_id: Optional[int] = None
        self._peer_supports_endpoints = False
        self._next_conv = 1
        self._incarnation = int(time.time() * 1000)
        self._lsa_seq = 0
        self._lsa_sent_at = 0.0
        self._inflight_bytes = 0
        self._cancelled_convs: set[int] = set()
        self._register_conv: Optional[int] = None
        self._drain_conv: Optional[int] = None
        self._register_done = threading.Event()
        self._drain_done = threading.Event()
        self._register_error: Optional[str] = None
        self._register_accepted: Optional[bool] = None
        self._tc_name, self._tc_bin = checker.probe_typechecker(cfg.typecheck)
        self._pool = ThreadPoolExecutor(
            max_workers=cfg.slots,
            thread_name_prefix="faber-pycheck",
        )

    def stop(self) -> None:
        self._stop.set()

    def _init_conv_parity(self, peer_id: int) -> None:
        # Match faber-channel-wire link-local parity: lower node_id uses odd conv_ids.
        self._next_conv = 1 if self.cfg.node_id < peer_id else 2

    def _alloc_conv(self) -> int:
        with self._state_lock:
            cid = self._next_conv
            self._next_conv += 2
            if self._next_conv > 0xFFFFFFFF:
                self._next_conv = 1 if self.cfg.node_id < (self._peer_id or 0) else 2
            return cid

    def _send(self, frame: fch1.RawFrame) -> None:
        transport = self._transport
        if transport is None:
            return
        with self._send_lock:
            transport.send_frame(frame)

    def _send_hello(self) -> None:
        self._send(
            fch1.RawFrame.with_value(
                fch1.FrameKind.HELLO,
                0,
                1,
                0,
                0,
                "",
                {
                    "kind": "mesh",
                    "lsa_endpoints": 1,
                    "node_id": self.cfg.node_id,
                },
            )
        )

    def _send_dbd(self, peer_id: int) -> None:
        if self._lsa_seq > 0:
            entries = [(self.cfg.node_id, self._incarnation, self._lsa_seq)]
        else:
            entries = []
        payload = (
            fch1.encode_endpoint_dbd([(o, i, s, False) for (o, i, s) in entries])
            if self._peer_supports_endpoints
            else fch1.encode_dbd_summary(entries)
        )
        self._send(
            fch1.RawFrame(
                kind=fch1.FrameKind.DBD,
                flags=0,
                ttl=1,
                hops=0,
                conv_id=0,
                seq=0,
                deadline_ms=0,
                route="",
                payload=payload,
            )
        )

    def _send_lsa(self, peer_id: int) -> None:
        self._lsa_seq += 1
        self._lsa_sent_at = time.monotonic()
        payload = fch1.encode_lsa(
            self.cfg.node_id,
            self._incarnation,
            self._lsa_seq,
            [peer_id],
            [self.route],
        )
        self._send(
            fch1.RawFrame(
                kind=fch1.FrameKind.LSA,
                flags=0,
                ttl=1,
                hops=0,
                conv_id=0,
                seq=0,
                deadline_ms=0,
                route="",
                payload=payload,
            )
        )

    def _handshake(self, transport: fch1.SocketTransport | fch1.WebSocketTransport) -> int:
        transport.settimeout(self.cfg.link_timeout_s)
        self._send_hello()
        frame = transport.recv_frame()
        if frame.kind != fch1.FrameKind.HELLO:
            raise fch1.ProtoError(f"expected Hello frame, got {frame.kind.name}")
        val = frame.decode_payload()
        if not isinstance(val, dict) or val.get("kind") != "mesh":
            raise fch1.ProtoError(f"invalid mesh Hello payload: {val!r}")
        peer_id = val.get("node_id")
        if not isinstance(peer_id, int) or isinstance(peer_id, bool) or not (0 <= peer_id <= 65535):
            raise fch1.ProtoError(f"invalid peer node_id in Hello: {peer_id!r}")
        if peer_id == self.cfg.node_id:
            raise fch1.ProtoError(f"peer reported matching node_id {peer_id}")
        self._peer_id = peer_id
        self._peer_supports_endpoints = val.get("lsa_endpoints") == 1
        self._init_conv_parity(peer_id)
        self._send_lsa(peer_id)
        self._send_dbd(peer_id)
        return peer_id

    def _build_register_request(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "worker_id": self.cfg.worker_id,
            "node_id": self.cfg.node_name or f"node-{self.cfg.node_id}",
            "route": self.route,
            "kind": "target",
            "slots": self.cfg.slots,
            "max_inflight_bytes": self.cfg.max_inflight_bytes,
            "capabilities": [
                {
                    "target": "python",
                    "tiers": ["check"],
                    "toolchain_id": checker.toolchain_id(self._tc_name),
                    "max_payload_bytes": fch1.MAX_PAYLOAD_BYTES,
                }
            ],
        }

    def _send_register(self) -> int:
        conv_id = self._alloc_conv()
        self._register_conv = conv_id
        self._register_done.clear()
        self._send(
            fch1.RawFrame.with_value(
                fch1.FrameKind.OPEN,
                fch1.FLAG_END_STREAM,
                fch1.DEFAULT_TTL,
                conv_id,
                0,
                COORD_REGISTER_ROUTE,
                self._build_register_request(),
            )
        )
        return conv_id

    def _send_drain(self, reason: str = "shutdown") -> None:
        if self._transport is None or not self.stats.registered or self.stats.drain_sent:
            return
        conv_id = self._alloc_conv()
        self._drain_conv = conv_id
        self._drain_done.clear()
        self.stats.drain_sent = True
        try:
            self._send(
                fch1.RawFrame.with_value(
                    fch1.FrameKind.OPEN,
                    fch1.FLAG_END_STREAM,
                    fch1.DEFAULT_TTL,
                    conv_id,
                    0,
                    COORD_DRAIN_ROUTE,
                    {
                        "worker_id": self.cfg.worker_id,
                        "reason": reason,
                    },
                )
            )
        except OSError:
            self._drain_done.set()

    def _reply_error(self, conv_id: int, hops: int, msg: str) -> None:
        try:
            self._send(
                fch1.RawFrame.with_value(
                    fch1.FrameKind.ERROR,
                    fch1.FLAG_END_STREAM,
                    fch1.DEFAULT_TTL,
                    conv_id,
                    0,
                    "",
                    msg,
                    hops=hops,
                )
            )
        except OSError:
            pass

    def _handle_open(self, frame: fch1.RawFrame) -> None:
        if frame.route != self.route:
            self._reply_error(frame.conv_id, frame.hops, f"unknown route: {frame.route}")
            return
        if self._stop.is_set():
            self.stats.jobs_rejected += 1
            self._reply_error(frame.conv_id, frame.hops, "worker draining")
            return
        try:
            req = frame.decode_payload()
        except fch1.ProtoError as exc:
            self.stats.jobs_rejected += 1
            self._reply_error(frame.conv_id, frame.hops, f"bad_payload: {exc}")
            return
        if not isinstance(req, dict):
            self.stats.jobs_rejected += 1
            self._reply_error(frame.conv_id, frame.hops, "expected TargetJobRequest map")
            return
        req_bytes = _estimate_request_bytes(req)
        with self._state_lock:
            if self._inflight_bytes + req_bytes > self.cfg.max_inflight_bytes:
                self.stats.jobs_rejected += 1
                over_budget = True
            else:
                self._inflight_bytes += req_bytes
                over_budget = False
        if over_budget:
            self._reply_error(frame.conv_id, frame.hops, "max_inflight_bytes exceeded")
            return
        self._pool.submit(self._run_job, frame.conv_id, frame.hops, req, req_bytes)

    def _run_job(self, conv_id: int, hops: int, req: dict[str, Any], req_bytes: int) -> None:
        try:
            resp = checker.check_target_job(
                req,
                typecheck_name=self._tc_name,
                typecheck_bin=self._tc_bin,
            )
            with self._state_lock:
                cancelled = conv_id in self._cancelled_convs
                self._cancelled_convs.discard(conv_id)
                if not cancelled:
                    if resp.get("ok"):
                        self.stats.jobs_completed += 1
                    else:
                        self.stats.jobs_failed += 1
            if cancelled:
                return
            self._send(
                fch1.RawFrame.with_value(
                    fch1.FrameKind.ITEM,
                    fch1.FLAG_END_STREAM,
                    fch1.DEFAULT_TTL,
                    conv_id,
                    0,
                    "",
                    resp,
                    hops=hops,
                )
            )
        except Exception as exc:  # noqa: BLE001 - isolate worker job faults
            with self._state_lock:
                self.stats.jobs_failed += 1
            self._reply_error(conv_id, hops, f"internal worker error: {exc}")
        finally:
            with self._state_lock:
                self._inflight_bytes = max(0, self._inflight_bytes - req_bytes)

    def _handle_control_reply(self, frame: fch1.RawFrame) -> None:
        if frame.conv_id == self._register_conv:
            if frame.kind == fch1.FrameKind.ITEM:
                try:
                    val = frame.decode_payload()
                except fch1.ProtoError as exc:
                    self._register_accepted = False
                    self._register_error = str(exc)
                    self._register_done.set()
                    return
                if not isinstance(val, dict) or not isinstance(val.get("accepted"), bool):
                    self._register_accepted = False
                    self._register_error = f"invalid RegisterAck payload: {val!r}"
                    self._register_done.set()
                    return
                self._register_accepted = val["accepted"]
                reason = val.get("reason")
                if not self._register_accepted:
                    self._register_error = (
                        str(reason) if reason is not None else "rejected"
                    )
                if frame.flags & fch1.FLAG_END_STREAM:
                    self._register_done.set()
            elif frame.kind == fch1.FrameKind.DONE:
                self._register_done.set()
            elif frame.kind == fch1.FrameKind.ERROR:
                try:
                    err = frame.decode_payload()
                except fch1.ProtoError:
                    err = "error"
                self._register_accepted = False
                self._register_error = str(err)
                self._register_done.set()
        elif frame.conv_id == self._drain_conv:
            if (
                frame.kind in (fch1.FrameKind.DONE, fch1.FrameKind.ERROR)
                or (frame.kind == fch1.FrameKind.ITEM and (frame.flags & fch1.FLAG_END_STREAM))
            ):
                self._drain_done.set()

    def _handle_frame(self, frame: fch1.RawFrame) -> None:
        kind = frame.kind
        if kind == fch1.FrameKind.PING:
            self._send(
                fch1.RawFrame(
                    kind=fch1.FrameKind.PONG,
                    flags=0,
                    ttl=1,
                    hops=0,
                    conv_id=0,
                    seq=frame.seq,
                    deadline_ms=0,
                    route="",
                    payload=b"",
                )
            )
        elif kind == fch1.FrameKind.DBD:
            peer_id = self._peer_id
            if peer_id is None:
                return
            entries = (
                fch1.decode_endpoint_dbd(frame.payload)
                if self._peer_supports_endpoints
                else [
                    (o, i, s, False)
                    for (o, i, s) in (fch1.decode_dbd_summary(frame.payload) or [])
                ]
            )
            if entries is None:
                return
            known = any(
                o == self.cfg.node_id and (i, s) >= (self._incarnation, self._lsa_seq)
                for (o, i, s, _) in entries
            )
            # Peer's initial link-up DBD can cross our handshake LSA in flight; avoid duplicate send.
            if not known and (self._lsa_seq == 0 or (time.monotonic() - self._lsa_sent_at) >= 0.5):
                self._send_lsa(peer_id)
        elif kind == fch1.FrameKind.LSA:
            # Peer routes are updated; nothing further required on a 1-hop worker link.
            return
        elif kind == fch1.FrameKind.OPEN:
            self._handle_open(frame)
        elif kind == fch1.FrameKind.CANCEL:
            with self._state_lock:
                self._cancelled_convs.add(frame.conv_id)
        elif kind in (fch1.FrameKind.ITEM, fch1.FrameKind.DONE, fch1.FrameKind.ERROR):
            self._handle_control_reply(frame)
        elif kind in (fch1.FrameKind.WINDOW_UPDATE, fch1.FrameKind.PONG, fch1.FrameKind.HELLO):
            return

    def run(self) -> WorkerStats:
        """Connect, handshake, register, serve jobs until stopped, and drain cleanly."""
        transport = fch1.connect_endpoint(
            self.cfg.connect,
            tls=self.cfg.tls,
            ws_headers=self.cfg.ws_headers,
            timeout=self.cfg.link_timeout_s,
        )
        self._transport = transport
        try:
            self._handshake(transport)
            self._send_register()
            transport.settimeout(0.2)
            reg_deadline = time.monotonic() + self.cfg.link_timeout_s
            while not self._register_done.is_set() and not self._stop.is_set():
                if time.monotonic() >= reg_deadline:
                    raise TimeoutError("registration ack timed out")
                try:
                    frame = transport.recv_frame()
                except socket.timeout:
                    continue
                self._handle_frame(frame)
            if self._stop.is_set() and not self._register_done.is_set():
                return self.stats
            if not self._register_accepted:
                raise RuntimeError(
                    f"registration rejected: {self._register_error or 'unknown reason'}"
                )
            self.stats.registered = True

            while not self._stop.is_set():
                try:
                    frame = transport.recv_frame()
                except socket.timeout:
                    continue
                except (fch1.TransportClosedError, OSError):
                    break
                try:
                    self._handle_frame(frame)
                except (fch1.TransportClosedError, OSError):
                    break

            if self._stop.is_set():
                self._send_drain("shutdown")
                drain_deadline = time.monotonic() + 0.5
                while not self._drain_done.is_set() and time.monotonic() < drain_deadline:
                    try:
                        frame = transport.recv_frame()
                    except (socket.timeout, fch1.TransportClosedError, OSError):
                        break
                    self._handle_frame(frame)
        finally:
            self._pool.shutdown(wait=True)
            transport.close()
            self._transport = None
        return self.stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Persistent FCH1 Python check-tier corpus worker"
    )
    parser.add_argument(
        "--connect",
        required=True,
        help="Coordinator endpoint URI (unix://, tcp://, tls://, ws://, wss://)",
    )
    parser.add_argument(
        "--worker-id",
        required=True,
        help="Unique worker identifier advertised on corpus:w/<worker_id>",
    )
    parser.add_argument(
        "--node-id",
        required=True,
        type=int,
        help="Local FCH1 mesh node_id (0..65535)",
    )
    parser.add_argument(
        "--node-name",
        default=None,
        help="Human-readable node_id string in RegisterRequest (default: node-<id>)",
    )
    parser.add_argument(
        "--coord-node-id",
        type=int,
        default=DEFAULT_COORD_NODE_ID,
        help=f"Coordinator mesh node_id (default: {DEFAULT_COORD_NODE_ID})",
    )
    parser.add_argument(
        "--slots",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 8)),
        help="Maximum concurrent check jobs",
    )
    parser.add_argument(
        "--max-inflight-bytes",
        type=int,
        default=DEFAULT_MAX_INFLIGHT_BYTES,
        help="Maximum combined inflight request payload bytes",
    )
    parser.add_argument(
        "--typecheck",
        nargs="?",
        const="auto",
        default="none",
        choices=("none", "auto", "pyright", "mypy"),
        help="Enable optional static typecheck (auto, pyright, or mypy) if installed",
    )
    parser.add_argument("--tls-ca", default=None, help="TLS CA bundle path")
    parser.add_argument("--tls-cert", default=None, help="TLS client certificate path")
    parser.add_argument("--tls-key", default=None, help="TLS client private key path")
    parser.add_argument("--tls-server-name", default=None, help="TLS SNI/hostname override")
    parser.add_argument(
        "--tls-pin-sha256",
        action="append",
        default=[],
        help="Optional pinned peer certificate SHA-256 hex digest (repeatable)",
    )
    parser.add_argument(
        "--ws-header",
        action="append",
        default=[],
        help="Custom HTTP Upgrade header 'Name: Value' for ws:// or wss:// (repeatable)",
    )
    parser.add_argument(
        "--link-timeout-secs",
        type=float,
        default=5.0,
        help="Handshake and registration timeout in seconds",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    tls_cfg: Optional[fch1.TlsConfig] = None
    if any(
        (
            args.tls_ca,
            args.tls_cert,
            args.tls_key,
            args.tls_server_name,
            args.tls_pin_sha256,
        )
    ):
        tls_cfg = fch1.TlsConfig(
            ca=args.tls_ca,
            cert=args.tls_cert,
            key=args.tls_key,
            server_name=args.tls_server_name,
            pinned_sha256=args.tls_pin_sha256,
        )
    cfg = WorkerConfig(
        connect=args.connect,
        worker_id=args.worker_id,
        node_id=args.node_id,
        coord_node_id=args.coord_node_id,
        node_name=args.node_name,
        slots=args.slots,
        max_inflight_bytes=args.max_inflight_bytes,
        typecheck=args.typecheck,
        tls=tls_cfg,
        ws_headers=parse_ws_headers(args.ws_header),
        link_timeout_s=args.link_timeout_secs,
    )
    worker = PythonCorpusWorker(cfg)

    def _on_signal(_signum: int, _frame: Any) -> None:
        worker.stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        stats = worker.run()
    except Exception as exc:  # noqa: BLE001
        print(f"python-corpus-worker error: {exc}", file=sys.stderr)
        return 1
    print(
        f"python-corpus-worker done: registered={stats.registered} "
        f"completed={stats.jobs_completed} failed={stats.jobs_failed} "
        f"rejected={stats.jobs_rejected} drain_sent={stats.drain_sent}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
