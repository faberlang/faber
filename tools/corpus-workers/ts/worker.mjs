#!/usr/bin/env node
/**
 * Persistent FCH1 TypeScript check-tier corpus worker.
 *
 * Connects to a coordinator over Unix socket, TCP, TLS 1.3 / mTLS, or
 * WebSocket (`ws://`/`wss://`), completes the `FCH1` `Hello` + `Lsa` handshake,
 * registers `corpus:w/<worker_id>` on `corpus:coord/register`, and serves
 * `TargetJobRequest`s using an in-memory TypeScript Compiler API checker
 * (falling back to `node:module.stripTypeScriptTypes` when `typescript` is
 * unavailable on the host).
 */

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { createTsChecker } from "./checker.mjs";
import {
  COORD_DRAIN_ROUTE,
  COORD_REGISTER_ROUTE,
  DEFAULT_TTL,
  FLAG_END_STREAM,
  FrameKind,
  MAX_PAYLOAD_BYTES,
  PROTOCOL_VERSION,
  connectFch1,
  decodeDbdSummary,
  decodeEndpointDbd,
  decodeLsa,
  decodeValue,
  encodeLsa,
  isWsEndpoint,
  makeValueFrame,
  validateWorkerId,
  workerRoute,
} from "./fch1.mjs";

const DEFAULT_COORD_NODE_ID = 65000;
const DEFAULT_MAX_INFLIGHT_BYTES = 64 * 1024 * 1024;
const DEFAULT_LINK_TIMEOUT_MS = 5000;
const DRAIN_WAIT_MS = 2000;

function parseWsHeaders(rawList = []) {
  const headers = {};
  for (const raw of rawList) {
    const colon = raw.indexOf(":");
    if (colon <= 0) {
      throw new Error(`invalid --ws-header (expected "Name: Value"): ${raw}`);
    }
    const name = raw.slice(0, colon).trim();
    const value = raw.slice(colon + 1).trim();
    headers[name] = value;
  }
  return headers;
}

function readTlsConfig(values) {
  const hasAny =
    values["tls-cert"] ||
    values["tls-key"] ||
    values["tls-ca"] ||
    values["tls-server-name"] ||
    values["tls-insecure"];
  if (!hasAny) {
    return undefined;
  }
  const tls = {};
  if (values["tls-cert"]) tls.cert = fs.readFileSync(values["tls-cert"]);
  if (values["tls-key"]) tls.key = fs.readFileSync(values["tls-key"]);
  if (values["tls-ca"]) tls.ca = fs.readFileSync(values["tls-ca"]);
  if (values["tls-server-name"]) tls.serverName = values["tls-server-name"];
  if (values["tls-insecure"]) tls.rejectUnauthorized = false;
  return tls;
}

function validateConfig(cfg) {
  validateWorkerId(cfg.workerId);
  if (!cfg.connect) {
    throw new Error("--connect <endpoint> is required");
  }
  if (!Number.isInteger(cfg.nodeId) || cfg.nodeId < 0 || cfg.nodeId > 65535) {
    throw new Error(`invalid --node-id: ${cfg.nodeId}`);
  }
  if (!Number.isInteger(cfg.coordNodeId) || cfg.coordNodeId < 0 || cfg.coordNodeId > 65535) {
    throw new Error(`invalid --coord-node-id: ${cfg.coordNodeId}`);
  }
  if (cfg.nodeId === cfg.coordNodeId) {
    throw new Error("node_id must differ from coord_node_id");
  }
  if (!isWsEndpoint(cfg.connect) && cfg.nodeId >= cfg.coordNodeId) {
    throw new Error("node_id must be < coord_node_id for unix://, tcp://, and tls:// dials");
  }
  if (!Number.isInteger(cfg.slots) || cfg.slots < 1) {
    throw new Error(`invalid --slots: ${cfg.slots}`);
  }
  if (!Number.isInteger(cfg.maxInflightBytes) || cfg.maxInflightBytes < 1) {
    throw new Error(`invalid --max-inflight-bytes: ${cfg.maxInflightBytes}`);
  }
}

function requestBytes(req) {
  let total = 0;
  for (const f of req.files ?? []) {
    const c = f.content;
    if (typeof c === "string") total += Buffer.byteLength(c, "utf8");
    else if (c && typeof c.length === "number") total += c.length;
  }
  if (typeof req.stdin === "string") total += Buffer.byteLength(req.stdin, "utf8");
  else if (req.stdin && typeof req.stdin.length === "number") total += req.stdin.length;
  return total;
}

function validateJobRequest(req) {
  if (!req || typeof req !== "object") return "invalid TargetJobRequest payload";
  if (typeof req.job_id !== "string" || req.job_id.length === 0) return "missing job_id";
  if (typeof req.case_id !== "string" || req.case_id.length === 0) return "missing case_id";
  if (req.target !== "ts") return `unsupported target \`${req.target}\``;
  if (req.tier !== "check") return `unsupported tier \`${req.tier}\` for \`ts\``;
  if (!Array.isArray(req.files)) return "missing files list";
  return null;
}

export async function runWorker(cfg) {
  validateConfig(cfg);
  const checker = cfg.checker ?? createTsChecker({
    runtimeDir: cfg.runtimeDir,
    typescriptPath: cfg.typescriptPath,
    forceFallback: cfg.forceFallback,
  });
  const ownRoute = workerRoute(cfg.workerId);
  const incarnation = BigInt(Date.now());
  const lsaSeq = 1n;
  const stats = {
    toolchainId: checker.toolchainId,
    mode: checker.mode,
    registrations: 0,
    jobsCompleted: 0,
    jobsFailed: 0,
    jobsRejected: 0,
    drainSent: false,
  };

  const conn = await connectFch1(cfg.connect, {
    tls: cfg.tls,
    wsHeaders: cfg.wsHeaders,
  });

  let peerId = cfg.coordNodeId;
  let peerSupportsEndpoints = false;
  let handshakeDone = false;
  let nextConvId = cfg.nodeId < cfg.coordNodeId ? 1 : 2;
  let regConvId = null;
  let drainConvId = null;
  let registered = false;
  let draining = false;
  let inflightBytes = 0;
  let fatalError = null;
  let closedResolve;
  let closedReject;
  const donePromise = new Promise((resolve, reject) => {
    closedResolve = resolve;
    closedReject = reject;
  });

  const knownRoutes = new Set();
  const activeJobs = new Map();
  const jobQueue = [];
  let runningCount = 0;
  let drainTimer = null;

  const allocConvId = () => {
    const id = nextConvId;
    nextConvId = (nextConvId + 2) >>> 0;
    if (nextConvId === 0) {
      nextConvId = cfg.nodeId < peerId ? 1 : 2;
    }
    return id;
  };

  const sendOurLsa = () => {
    conn.sendFrame({
      kind: FrameKind.Lsa,
      flags: 0,
      ttl: 1,
      hops: 0,
      conv_id: 0,
      seq: 0,
      deadline_ms: 0,
      route: "",
      payload: encodeLsa(cfg.nodeId, incarnation, lsaSeq, [peerId], [ownRoute]),
    });
  };

  const maybeRegister = () => {
    if (!handshakeDone || regConvId !== null || registered || draining) {
      return;
    }
    if (!knownRoutes.has(COORD_REGISTER_ROUTE)) {
      return;
    }
    regConvId = allocConvId();
    const regReq = {
      protocol_version: PROTOCOL_VERSION,
      worker_id: cfg.workerId,
      node_id: String(cfg.nodeId),
      route: ownRoute,
      kind: "target",
      slots: cfg.slots,
      max_inflight_bytes: cfg.maxInflightBytes,
      capabilities: [
        {
          target: "ts",
          tiers: ["check"],
          toolchain_id: checker.toolchainId,
          max_payload_bytes: MAX_PAYLOAD_BYTES,
        },
      ],
    };
    conn.sendFrame(
      makeValueFrame(FrameKind.Open, FLAG_END_STREAM, DEFAULT_TTL, regConvId, 0, COORD_REGISTER_ROUTE, regReq),
    );
  };

  const replyItem = (convId, resp) => {
    conn.sendFrame(makeValueFrame(FrameKind.Item, FLAG_END_STREAM, 1, convId, 0, "", resp));
  };

  const replyError = (convId, msg) => {
    conn.sendFrame(makeValueFrame(FrameKind.Error, FLAG_END_STREAM, 1, convId, 0, "", String(msg)));
  };

  const failAndClose = (err) => {
    if (!fatalError) {
      fatalError = err instanceof Error ? err : new Error(String(err));
    }
    conn.close();
  };

  const maybeFinishDrain = () => {
    if (draining && runningCount === 0 && jobQueue.length === 0 && drainConvId === null) {
      if (drainTimer) {
        clearTimeout(drainTimer);
        drainTimer = null;
      }
      conn.close();
    }
  };

  const pumpQueue = () => {
    while (runningCount < cfg.slots && jobQueue.length > 0) {
      const entry = jobQueue.shift();
      runningCount++;
      setImmediate(() => {
        try {
          if (entry.cancelled) {
            return;
          }
          const resp = checker.check(entry.req);
          if (entry.cancelled) {
            return;
          }
          if (resp.ok) stats.jobsCompleted++;
          else stats.jobsFailed++;
          replyItem(entry.convId, resp);
        } catch (err) {
          if (!entry.cancelled) {
            stats.jobsRejected++;
            replyError(entry.convId, err.message ?? String(err));
          }
        } finally {
          runningCount--;
          inflightBytes = Math.max(0, inflightBytes - entry.bytes);
          activeJobs.delete(entry.convId);
          pumpQueue();
          maybeFinishDrain();
        }
      });
    }
  };

  const linkTimer = setTimeout(() => {
    if (!registered && !draining) {
      failAndClose(new Error(`timed out waiting for coordinator registration (${cfg.linkTimeoutMs}ms)`));
    }
  }, cfg.linkTimeoutMs);
  linkTimer.unref?.();

  conn.onError((err) => failAndClose(err));
  conn.onClose(() => {
    clearTimeout(linkTimer);
    if (drainTimer) {
      clearTimeout(drainTimer);
      drainTimer = null;
    }
    if (!cfg.checker) {
      checker.dispose();
    }
    if (fatalError) closedReject(fatalError);
    else closedResolve(stats);
  });

  const handleHello = (frame) => {
    const val = decodeValue(frame.payload);
    if (!val || val.kind !== "mesh" || typeof val.node_id !== "number") {
      failAndClose(new Error("invalid mesh Hello frame from peer"));
      return;
    }
    peerId = val.node_id;
    peerSupportsEndpoints = val.lsa_endpoints === 1;
    nextConvId = cfg.nodeId < peerId ? 1 : 2;
    handshakeDone = true;
    sendOurLsa();
    maybeRegister();
  };

  const handleDbd = (frame) => {
    const list = peerSupportsEndpoints
      ? decodeEndpointDbd(frame.payload)
      : decodeDbdSummary(frame.payload);
    if (!list) {
      return;
    }
    const existing = list.find(([origin]) => origin === cfg.nodeId);
    if (!existing || existing[1] < incarnation || (existing[1] === incarnation && existing[2] < lsaSeq)) {
      sendOurLsa();
    }
  };

  const handleLsa = (frame) => {
    const lsa = decodeLsa(frame.payload);
    if (!lsa) {
      return;
    }
    for (const r of lsa.routes) {
      knownRoutes.add(r);
    }
    maybeRegister();
  };

  const handleRegisterReply = (frame) => {
    if (frame.kind === FrameKind.Error) {
      const msg = decodeValue(frame.payload);
      failAndClose(new Error(`registration failed: ${String(msg ?? "error")}`));
      return;
    }
    if (frame.kind === FrameKind.Item) {
      const ack = decodeValue(frame.payload);
      if (!ack || ack.accepted !== true) {
        failAndClose(new Error(`registration rejected: ${ack?.reason ?? "rejected"}`));
        return;
      }
      registered = true;
      stats.registrations++;
      clearTimeout(linkTimer);
      regConvId = null;
      cfg.onRegistered?.(stats);
      return;
    }
    if (frame.kind === FrameKind.Done) {
      regConvId = null;
    }
  };

  const handleDrainReply = (frame) => {
    if (
      frame.kind === FrameKind.Done ||
      frame.kind === FrameKind.Error ||
      (frame.kind === FrameKind.Item && (frame.flags & FLAG_END_STREAM) !== 0)
    ) {
      drainConvId = null;
      maybeFinishDrain();
    }
  };

  const handleOpen = (frame) => {
    if (draining) {
      stats.jobsRejected++;
      replyError(frame.conv_id, "worker draining");
      return;
    }
    if (frame.route !== ownRoute) {
      stats.jobsRejected++;
      replyError(frame.conv_id, `no_route: ${frame.route}`);
      return;
    }
    let req;
    try {
      req = decodeValue(frame.payload);
    } catch (err) {
      stats.jobsRejected++;
      replyError(frame.conv_id, `bad_payload: ${err.message}`);
      return;
    }
    const errMsg = validateJobRequest(req);
    if (errMsg) {
      stats.jobsRejected++;
      replyError(frame.conv_id, errMsg);
      return;
    }
    const bytes = requestBytes(req);
    if (inflightBytes + bytes > cfg.maxInflightBytes) {
      stats.jobsRejected++;
      replyError(frame.conv_id, "overloaded: max_inflight_bytes exceeded");
      return;
    }
    inflightBytes += bytes;
    const entry = { convId: frame.conv_id, req, bytes, cancelled: false };
    activeJobs.set(frame.conv_id, entry);
    jobQueue.push(entry);
    pumpQueue();
  };

  conn.onFrame((frame) => {
    if (!handshakeDone) {
      if (frame.kind === FrameKind.Hello) {
        handleHello(frame);
      } else {
        failAndClose(new Error(`expected Hello before frame kind ${frame.kind}`));
      }
      return;
    }
    if (frame.kind === FrameKind.Ping) {
      conn.sendFrame({
        kind: FrameKind.Pong,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: frame.seq,
        deadline_ms: 0,
        route: "",
        payload: Buffer.alloc(0),
      });
      return;
    }
    if (frame.kind === FrameKind.Dbd) {
      handleDbd(frame);
      return;
    }
    if (frame.kind === FrameKind.Lsa) {
      handleLsa(frame);
      return;
    }
    if (regConvId !== null && frame.conv_id === regConvId) {
      handleRegisterReply(frame);
      return;
    }
    if (drainConvId !== null && frame.conv_id === drainConvId) {
      handleDrainReply(frame);
      return;
    }
    if (frame.kind === FrameKind.Open) {
      handleOpen(frame);
      return;
    }
    if (frame.kind === FrameKind.Cancel) {
      const entry = activeJobs.get(frame.conv_id);
      if (entry) {
        entry.cancelled = true;
      }
    }
  });

  const beginDrain = (reason = "shutdown") => {
    if (draining) {
      return;
    }
    draining = true;
    clearTimeout(linkTimer);
    if (handshakeDone && knownRoutes.has(COORD_DRAIN_ROUTE)) {
      drainConvId = allocConvId();
      stats.drainSent = true;
      conn.sendFrame(
        makeValueFrame(FrameKind.Open, FLAG_END_STREAM, DEFAULT_TTL, drainConvId, 0, COORD_DRAIN_ROUTE, {
          worker_id: cfg.workerId,
          reason,
        }),
      );
    }
    drainTimer = setTimeout(() => conn.close(), DRAIN_WAIT_MS);
    drainTimer.unref?.();
    maybeFinishDrain();
  };

  if (cfg.signal) {
    if (cfg.signal.aborted) {
      beginDrain("aborted");
    } else {
      cfg.signal.addEventListener("abort", () => beginDrain("aborted"), { once: true });
    }
  }

  conn.sendFrame(
    makeValueFrame(FrameKind.Hello, 0, 1, 0, 0, "", {
      kind: "mesh",
      lsa_endpoints: 1,
      node_id: cfg.nodeId,
    }),
  );

  return { done: donePromise, drain: beginDrain, stats, checker };
}

function parseCliArgs(argv) {
  const { values } = parseArgs({
    args: argv,
    options: {
      connect: { type: "string" },
      "worker-id": { type: "string" },
      "node-id": { type: "string" },
      "coord-node-id": { type: "string" },
      slots: { type: "string" },
      "max-inflight-bytes": { type: "string" },
      "runtime-dir": { type: "string" },
      "typescript-path": { type: "string" },
      "no-typescript": { type: "boolean", default: false },
      "tls-cert": { type: "string" },
      "tls-key": { type: "string" },
      "tls-ca": { type: "string" },
      "tls-server-name": { type: "string" },
      "tls-insecure": { type: "boolean", default: false },
      "ws-header": { type: "string", multiple: true, default: [] },
      "link-timeout-ms": { type: "string" },
    },
  });
  return {
    connect: values.connect,
    workerId: values["worker-id"] ?? `ts-${process.pid}`,
    nodeId: values["node-id"] ? Number(values["node-id"]) : 1,
    coordNodeId: values["coord-node-id"] ? Number(values["coord-node-id"]) : DEFAULT_COORD_NODE_ID,
    slots: values.slots ? Number(values.slots) : 1,
    maxInflightBytes: values["max-inflight-bytes"]
      ? Number(values["max-inflight-bytes"])
      : DEFAULT_MAX_INFLIGHT_BYTES,
    runtimeDir: values["runtime-dir"],
    typescriptPath: values["typescript-path"],
    forceFallback: values["no-typescript"],
    tls: readTlsConfig(values),
    wsHeaders: parseWsHeaders(values["ws-header"]),
    linkTimeoutMs: values["link-timeout-ms"]
      ? Number(values["link-timeout-ms"])
      : DEFAULT_LINK_TIMEOUT_MS,
  };
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (isMain) {
  const cfg = parseCliArgs(process.argv.slice(2));
  const ac = new AbortController();
  process.once("SIGINT", () => ac.abort());
  process.once("SIGTERM", () => ac.abort());
  runWorker({ ...cfg, signal: ac.signal })
    .then(({ done }) => done)
    .catch((err) => {
      process.stderr.write(`ts-worker error: ${err.message ?? err}\n`);
      process.exit(1);
    });
}
