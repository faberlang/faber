// Synchronous HTTP client routes over the socket-owning TCP worker.
// @ts-ignore TS5097: Node requires the source extension.
import { normalize } from "../exact.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { leafFault, invalidArgument, type LeafErrorKind } from "./wire.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { leafInt, type LeafFamily } from "./index.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { tcpBridge } from "./tcp.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { bodyOf, buildRequest, encodeChunk, headersOf, isHeadersArg, MAX_BODY, openReader, readAll, readHead, readSome, splitUrl, type HttpReader } from "./http_wire.ts";

type Agent = { timeoutMs: number; caPath?: string };
type Handle =
  | { kind: "agent"; value: Agent }
  | { kind: "upload"; id: bigint; settings: Agent }
  | { kind: "pending"; id: bigint; settings: Agent }
  | { kind: "reader"; id: bigint; value: HttpReader };
let nextHandle = 1n;
const handles = new Map<bigint, Handle>();
const DEFAULT_TIMEOUT = 60_000;

function insert(handle: Handle): bigint {
  const id = nextHandle++;
  handles.set(id, handle);
  return id;
}
function integer(value: unknown): bigint | undefined {
  if (typeof value === "bigint") return value;
  if (typeof value === "number" && Number.isSafeInteger(value)) return BigInt(value);
  return undefined;
}
function agentOptions(id: bigint | undefined): Agent {
  if (id !== undefined) {
    const handle = handles.get(id);
    if (handle?.kind === "agent") return handle.value;
  }
  return { timeoutMs: DEFAULT_TIMEOUT };
}
function connect(url: ReturnType<typeof splitUrl>, settings: Agent): bigint {
  const host = url.host.startsWith("[") && url.host.endsWith("]") ? url.host.slice(1, -1) : url.host;
  const addr = `${url.host}:${url.port}`;
  try {
    return tcpBridge.connect(host, url.port, url.https, { timeoutMs: settings.timeoutMs, caPath: settings.caPath });
  } catch (error) {
    if (error !== null && typeof error === "object" && "kind" in error && "path" in error) {
      const fault = error as { kind: LeafErrorKind; path: string };
      if (fault.path === `${host}:${url.port}` && fault.path !== addr) throw leafFault(fault.kind, addr);
    }
    throw error;
  }
}

function writeRequest(id: bigint, bytes: Uint8Array, settings: Agent, addr: string): void {
  try {
    tcpBridge.write(id, bytes, settings.timeoutMs);
  } catch (error) {
    if (error !== null && typeof error === "object" && "kind" in error && "path" in error) {
      const fault = error as { kind: LeafErrorKind; path: string };
      if (fault.path === "") throw leafFault(fault.kind, addr);
    }
    throw error;
  }
}

function parseOpen(args: unknown[], method?: string): { agent?: bigint; method: string; url: string; headers: ReturnType<typeof headersOf>; body: Uint8Array } {
  let offset = 0;
  let agent: bigint | undefined;
  const candidate = args.length > 0 ? integer(args[0]) : undefined;
  if (candidate !== undefined) { agent = candidate; offset = 1; }
  let actualMethod = method;
  let url: unknown;
  let headerSlot: number;
  if (actualMethod === undefined) {
    if (typeof args[offset] !== "string" || typeof args[offset + 1] !== "string") throw invalidArgument("HTTP method and URL must be text");
    actualMethod = args[offset] as string;
    url = args[offset + 1];
    headerSlot = offset + 2;
  } else {
    url = args[offset];
    headerSlot = offset + 1;
  }
  if (typeof url !== "string") throw invalidArgument("HTTP URL must be text");
  let headers: ReturnType<typeof headersOf> = [];
  let body: Uint8Array = new Uint8Array();
  if (method === undefined) {
    if (args[headerSlot] !== undefined) headers = headersOf(args[headerSlot]);
    body = bodyOf(args[headerSlot + 1]);
  } else if (actualMethod === "POST" || actualMethod === "PUT" || actualMethod === "PATCH") {
    const slot = args[headerSlot];
    const isHeaders = isHeadersArg(slot);
    if (isHeaders && slot !== undefined && slot !== null) {
      headers = headersOf(slot);
      body = bodyOf(args[headerSlot + 1]);
    } else if (slot !== undefined) {
      body = bodyOf(slot);
    }
  } else if (args[headerSlot] !== undefined) {
    headers = headersOf(args[headerSlot]);
  }
  return { ...(agent === undefined ? {} : { agent }), method: actualMethod, url, headers, body };
}
function send(opener: ReturnType<typeof parseOpen>): { id: bigint; wire: ReturnType<typeof readHead>["wire"]; head: ReturnType<typeof readHead>["head"] } {
  const url = splitUrl(opener.url);
  const addr = `${url.host}:${url.port}`;
  const options = agentOptions(opener.agent);
  const id = connect(url, options);
  try {
    writeRequest(id, buildRequest(opener.method, opener.url, opener.headers, opener.body), options, addr);
    const parsed = readHead((limit) => tcpBridge.read(id, limit, options.timeoutMs));
    return { id, wire: parsed.wire, head: parsed.head };
  } catch (error) {
    tcpBridge.close(id);
    throw error;
  }
}
function response(opener: ReturnType<typeof parseOpen>, open: boolean): unknown {
  const sent = send(opener);
  if (open) {
    const reader = insert({ kind: "reader", id: sent.id, value: openReader(sent.wire, sent.head) });
    return { reader: normalize(reader), status: normalize(BigInt(sent.head.status)), headers: sent.head.headers };
  }
  try {
    const body = readAll(sent.wire, sent.head);
    tcpBridge.close(sent.id);
    return { status: normalize(BigInt(sent.head.status)), headers: sent.head.headers, body: new TextDecoder().decode(body) };
  } catch (error) {
    tcpBridge.close(sent.id);
    throw error;
  }
}
function verb(method: string, args: unknown[]): unknown {
  return response(parseOpen(args, method), false);
}
function generic(args: unknown[], open: boolean): unknown {
  return response(parseOpen(args), open);
}
function agentRoute(args: unknown[]): unknown {
  const timeout = integer(args[0]);
  const timeoutMs = timeout !== undefined && timeout > 0n && timeout <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(timeout) : DEFAULT_TIMEOUT;
  const caPath = typeof args[1] === "string" ? args[1] : undefined;
  const id = insert({ kind: "agent", value: { timeoutMs, ...(caPath === undefined ? {} : { caPath }) } });
  return normalize(id);
}
function requestSend(args: unknown[]): unknown {
  const opener = parseOpen(args);
  const url = splitUrl(opener.url);
  const settings = agentOptions(opener.agent);
  const id = connect(url, settings);
  try {
    writeRequest(id, buildRequest(opener.method, opener.url, opener.headers, opener.body), settings, `${url.host}:${url.port}`);
    return normalize(insert({ kind: "pending", id, settings }));
  } catch (error) {
    tcpBridge.close(id);
    throw error;
  }
}
function hasForbiddenUploadHeader(headers: ReturnType<typeof headersOf>): boolean {
  return headers.some((header) => {
    const name = header.name.toLowerCase();
    return name === "content-length" || name === "transfer-encoding";
  });
}
function takeUpload(handleId: bigint): { id: bigint; settings: Agent } {
  const handle = handles.get(handleId);
  if (handle === undefined) throw leafFault("Closed");
  if (handle.kind !== "upload") throw invalidArgument("id is not an upload");
  handles.delete(handleId);
  return { id: handle.id, settings: handle.settings };
}
function uploadOpen(args: unknown[]): unknown {
  const opener = parseOpen(args);
  if (opener.body.length > 0 || hasForbiddenUploadHeader(opener.headers)) {
    throw invalidArgument("upload controls body framing");
  }
  const url = splitUrl(opener.url);
  const settings = agentOptions(opener.agent);
  const headers = [...opener.headers, { name: "Transfer-Encoding", value: "chunked" }];
  const id = connect(url, settings);
  try {
    writeRequest(id, buildRequest(opener.method, opener.url, headers, new Uint8Array()), settings, `${url.host}:${url.port}`);
    return normalize(insert({ kind: "upload", id, settings }));
  } catch (error) {
    tcpBridge.close(id);
    throw error;
  }
}
function uploadChunk(args: unknown[]): unknown {
  const handleId = leafInt(args, 0);
  const data = bodyOf(args[1]);
  if (data.length > MAX_BODY) throw invalidArgument("chunk exceeds 1 MiB");
  const upload = takeUpload(handleId);
  try {
    if (data.length > 0) tcpBridge.write(upload.id, encodeChunk(data), upload.settings.timeoutMs);
  } catch (error) {
    tcpBridge.close(upload.id);
    throw error;
  }
  handles.set(handleId, { kind: "upload", id: upload.id, settings: upload.settings });
  return undefined;
}
function uploadFinish(args: unknown[]): unknown {
  const handleId = leafInt(args, 0);
  const upload = takeUpload(handleId);
  try {
    tcpBridge.write(upload.id, encodeChunk(new Uint8Array()), upload.settings.timeoutMs);
    return normalize(insert({ kind: "pending", id: upload.id, settings: upload.settings }));
  } catch (error) {
    tcpBridge.close(upload.id);
    throw error;
  }
}
function stopRoute(args: unknown[]): unknown {
  const handleId = leafInt(args, 0);
  const handle = handles.get(handleId);
  if (handle === undefined) return undefined;
  handles.delete(handleId);
  if (handle.kind !== "agent") tcpBridge.close(handle.id);
  return undefined;
}
/** Drop registered HTTP client handles, closing any owned sockets. */
export function resetHttpHandles(): void {
  const pending = [...handles.values()];
  handles.clear();
  for (const handle of pending) {
    if (handle.kind !== "agent") tcpBridge.close(handle.id);
  }
}
function requestHead(args: unknown[]): unknown {
  const handleId = leafInt(args, 0);
  const handle = handles.get(handleId);
  if (handle === undefined) throw leafFault("Closed");
  if (handle.kind !== "pending") throw invalidArgument("handle is not a pending HTTP request");
  handles.delete(handleId);
  try {
    const parsed = readHead((limit) => tcpBridge.read(handle.id, limit, handle.settings.timeoutMs));
    const reader = insert({ kind: "reader", id: handle.id, value: openReader(parsed.wire, parsed.head) });
    return { reader: normalize(reader), status: normalize(BigInt(parsed.head.status)), headers: parsed.head.headers };
  } catch (error) {
    tcpBridge.close(handle.id);
    throw error;
  }
}
function readRoute(args: unknown[]): unknown {
  const handleId = leafInt(args, 0);
  const handle = handles.get(handleId);
  if (handle === undefined) throw leafFault("Closed");
  if (handle.kind !== "reader") throw invalidArgument("handle is not an HTTP reader");
  const requested = integer(args[1]);
  const max = requested !== undefined && requested > 0n ? Number(requested > 16_777_216n ? 16_777_216n : requested) : 65_536;
  try {
    const result = readSome(handle.value, max);
    if (result.done) tcpBridge.close(handle.id);
    return result;
  } catch (error) {
    handles.delete(handleId);
    tcpBridge.close(handle.id);
    throw error;
  }
}

export const httpClientRoutes: LeafFamily = {
  "http:agent": { reply: true, run: agentRoute },
  "http:get": { reply: true, run: (args) => verb("GET", args) },
  "http:delete": { reply: true, run: (args) => verb("DELETE", args) },
  "http:post": { reply: true, run: (args) => verb("POST", args) },
  "http:put": { reply: true, run: (args) => verb("PUT", args) },
  "http:patch": { reply: true, run: (args) => verb("PATCH", args) },
  "http:request": { reply: true, run: (args) => generic(args, false) },
  "http:request_open": { reply: true, run: (args) => generic(args, true) },
  "http:read": { reply: true, run: readRoute },
  "http:request_send": { reply: true, run: requestSend },
  "http:upload_open": { reply: true, run: uploadOpen },
  "http:upload_chunk": { reply: false, run: uploadChunk },
  "http:upload_finish": { reply: true, run: uploadFinish },
  "http:stop": { reply: false, run: stopRoute },
  "http:request_head": { reply: true, run: requestHead },
};
