// Pure HTTP/1.1 client framing shared by the synchronous TypeScript leaf.
// @ts-ignore TS5097: Node requires the source extension.
import { invalidArgument, leafFault } from "./wire.ts";

export type HttpUrl = { https: boolean; host: string; port: number; target: string };
export type HttpHeader = { name: string; value: string };
export type HttpHead = {
  status: number;
  headers: HttpHeader[];
  length?: number;
  chunked: boolean;
};
export type HttpWire = { pull: (limit: number) => Uint8Array; leftover: Uint8Array };
export type HttpReader = HttpWire & { head: HttpHead; remaining?: number; done: boolean };

export const MAX_BODY = 1_048_576;
const MAX_HEAD = 65_536;
const MAX_HEADERS = 64;
const MAX_CHUNK_LINE = 64;

export function splitUrl(value: string): HttpUrl {
  const schemeEnd = value.indexOf("://");
  if (schemeEnd < 0) throw invalidArgument("invalid HTTP URL");
  const scheme = value.slice(0, schemeEnd);
  if (scheme !== "http" && scheme !== "https") throw invalidArgument("unsupported HTTP URL scheme");
  const https = scheme === "https";
  const rest = value.slice(schemeEnd + 3);
  const pathAt = rest.search(/[/?]/);
  const authority = pathAt < 0 ? rest : rest.slice(0, pathAt);
  const target = pathAt < 0 ? "/" : rest.slice(pathAt);
  if (authority.length === 0) throw invalidArgument("HTTP URL has no host");
  let colon = -1;
  const bracket = authority.lastIndexOf("]");
  if (bracket >= 0) {
    const found = authority.indexOf(":", bracket);
    if (found >= 0) colon = found;
  } else {
    colon = authority.lastIndexOf(":");
  }
  let host = authority;
  let port = https ? 443 : 80;
  if (colon > 0) {
    const portText = authority.slice(colon + 1);
    if (!/^\d+$/.test(portText)) throw invalidArgument("invalid HTTP port");
    port = Number(portText);
    if (!Number.isSafeInteger(port) || port > 65535) throw invalidArgument("invalid HTTP port");
    host = authority.slice(0, colon);
  }
  return { https, host, port, target };
}

function isByteList(value: unknown): value is Array<number | bigint> {
  return Array.isArray(value) && value.length > 0 && value.every((item) => {
    if (typeof item === "bigint") return item >= 0n && item <= 255n;
    return typeof item === "number" && Number.isInteger(item) && item >= 0 && item <= 255;
  });
}

export function isHeadersArg(value: unknown): boolean {
  if (value === null || value === undefined || value instanceof Uint8Array) return false;
  if (Array.isArray(value)) return !isByteList(value);
  return typeof value === "object";
}

export function headersOf(value: unknown): HttpHeader[] {
  if (value === null || value === undefined || Array.isArray(value) && value.every((x) => typeof x === "string")) return [];
  if (isByteList(value)) throw invalidArgument("invalid HTTP headers");
  if (Array.isArray(value)) {
    const out: HttpHeader[] = [];
    for (const row of value) {
      if (row !== null && typeof row === "object" && !Array.isArray(row)) {
        const fields = row as Record<string, unknown>;
        if (typeof fields.name === "string" && typeof fields.value === "string") out.push({ name: fields.name, value: fields.value });
      }
    }
    return out;
  }
  if (typeof value === "object" && !(value instanceof Uint8Array)) {
    return Object.keys(value as object).sort().flatMap((name) => {
      const item = (value as Record<string, unknown>)[name];
      return typeof item === "string" ? [{ name, value: item }] : [];
    });
  }
  throw invalidArgument("invalid HTTP headers");
}

export function bodyOf(value: unknown): Uint8Array {
  if (typeof value === "string") return new TextEncoder().encode(value);
  if (value instanceof Uint8Array) return value;
  if (isByteList(value)) return Uint8Array.from(value.map(Number));
  return new Uint8Array();
}

export function buildRequest(method: string, urlText: string, headers: HttpHeader[], body: Uint8Array): Uint8Array {
  const url = splitUrl(urlText);
  const defaultPort = url.https ? 443 : 80;
  const hostHeader = url.port === defaultPort ? url.host : `${url.host}:${url.port}`;
  let head = `${method} ${url.target} HTTP/1.1\r\nHost: ${hostHeader}\r\nConnection: close\r\n`;
  if (body.length > 0) head += `Content-Length: ${body.length}\r\n`;
  for (const header of headers) head += `${header.name}: ${header.value}\r\n`;
  head += "\r\n";
  const encoded = new TextEncoder().encode(head);
  const request = new Uint8Array(encoded.length + body.length);
  request.set(encoded);
  request.set(body, encoded.length);
  return request;
}

export function encodeChunk(data: Uint8Array): Uint8Array {
  const prefix = new TextEncoder().encode(`${data.length.toString(16)}\r\n`);
  const frame = new Uint8Array(prefix.length + data.length + 2);
  frame.set(prefix);
  frame.set(data, prefix.length);
  frame[frame.length - 2] = 13;
  frame[frame.length - 1] = 10;
  return frame;
}

function append(a: Uint8Array, b: Uint8Array): Uint8Array {
  if (a.length === 0) return b.slice();
  if (b.length === 0) return a;
  const out = new Uint8Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}

function headEnd(bytes: Uint8Array): number {
  for (let i = 0; i + 3 < bytes.length; i++) {
    if (bytes[i] === 13 && bytes[i + 1] === 10 && bytes[i + 2] === 13 && bytes[i + 3] === 10) return i + 4;
  }
  return -1;
}

function parseHead(bytes: Uint8Array): HttpHead {
  const text = new TextDecoder().decode(bytes.subarray(0, bytes.length - 4));
  const lines = text.split("\r\n");
  const statusLine = lines.shift() ?? "";
  const status = /^HTTP\/1\.[01] ([0-9]{3})(?: .*)?$/.exec(statusLine);
  if (status === null) throw invalidArgument("invalid HTTP response head");
  const headers: HttpHeader[] = [];
  for (const line of lines) {
    if (line.length === 0) continue;
    if (headers.length >= MAX_HEADERS) throw invalidArgument("too many HTTP headers");
    const colon = line.indexOf(":");
    if (colon <= 0 || /[\r\n\x00-\x1f\x7f]/.test(line.slice(0, colon))) throw invalidArgument("invalid HTTP header");
    const name = line.slice(0, colon);
    if (!/^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/.test(name)) throw invalidArgument("invalid HTTP header name");
    const value = line.slice(colon + 1).replace(/^[ \t]+|[ \t]+$/g, "");
    if (/[\x00-\x08\x0a-\x1f\x7f]/.test(value)) throw invalidArgument("invalid HTTP header value");
    headers.push({ name, value });
  }
  let length: number | undefined;
  let chunked = false;
  for (const header of headers) {
    if (header.name.toLowerCase() === "transfer-encoding" && header.value.toLowerCase().includes("chunked")) chunked = true;
    if (length === undefined && header.name.toLowerCase() === "content-length" && /^\d+$/.test(header.value)) {
      const parsed = BigInt(header.value);
      if (parsed <= 18_446_744_073_709_551_615n) {
        if (parsed > BigInt(MAX_BODY)) throw invalidArgument("HTTP response body exceeds limit");
        length = Number(parsed);
      }
    }
  }
  return { status: Number(status[1]), headers, ...(length === undefined ? {} : { length }), chunked };
}

export function readHead(pull: (limit: number) => Uint8Array): { wire: HttpWire; head: HttpHead } {
  let bytes: Uint8Array = new Uint8Array();
  for (;;) {
    const end = headEnd(bytes);
    if (end >= 0) {
      if (end > MAX_HEAD) throw invalidArgument("HTTP response head exceeds limit");
      return { wire: { pull, leftover: bytes.slice(end) }, head: parseHead(bytes.slice(0, end)) };
    }
    if (bytes.length >= MAX_HEAD) throw invalidArgument("HTTP response head exceeds limit");
    const next = pull(4096);
    if (next.length === 0) throw leafFault("Closed");
    bytes = append(bytes, next);
  }
}

function take(wire: HttpWire, count: number, truncatedKind: "Closed" | "Io" = "Closed"): Uint8Array {
  const out = new Uint8Array(count);
  let written = 0;
  if (wire.leftover.length > 0) {
    const n = Math.min(count, wire.leftover.length);
    out.set(wire.leftover.subarray(0, n));
    wire.leftover = wire.leftover.slice(n);
    written = n;
  }
  while (written < count) {
    const chunk = wire.pull(count - written);
    if (chunk.length === 0) throw leafFault(truncatedKind);
    const n = Math.min(count - written, chunk.length);
    out.set(chunk.subarray(0, n), written);
    written += n;
    if (chunk.length > n) wire.leftover = append(chunk.slice(n), wire.leftover);
  }
  return out;
}

function readLine(wire: HttpWire): Uint8Array {
  let line: Uint8Array = new Uint8Array();
  for (;;) {
    for (let i = 0; i + 1 < line.length; i++) {
      if (line[i] === 13 && line[i + 1] === 10) {
        if (i > MAX_CHUNK_LINE) throw invalidArgument("HTTP chunk line exceeds limit");
        return line.slice(0, i);
      }
    }
    if (line.length > MAX_CHUNK_LINE && !(line.length === MAX_CHUNK_LINE + 1 && line[line.length - 1] === 13)) {
      throw invalidArgument("HTTP chunk line exceeds limit");
    }
    if (wire.leftover.length === 0) {
      const next = wire.pull(512);
      if (next.length === 0) throw leafFault("Closed");
      wire.leftover = next;
    }
    const byte = wire.leftover.slice(0, 1);
    wire.leftover = wire.leftover.slice(1);
    line = append(line, byte);
  }
}

function nextChunk(wire: HttpWire, max: number): Uint8Array | undefined {
  const line = new TextDecoder().decode(readLine(wire));
  const rawSize = line.split(";", 1)[0].trim();
  if (!/^[0-9a-fA-F]+$/.test(rawSize)) throw invalidArgument("invalid HTTP chunk size");
  const size = Number.parseInt(rawSize, 16);
  if (!Number.isSafeInteger(size) || size > max) throw invalidArgument("HTTP chunk exceeds read limit");
  if (size === 0) {
    take(wire, 2);
    return undefined;
  }
  const framed = take(wire, size + 2);
  if (framed[size] !== 13 || framed[size + 1] !== 10) throw invalidArgument("invalid HTTP chunk terminator");
  return framed.slice(0, size);
}

export function readAll(wire: HttpWire, head: HttpHead, max = MAX_BODY): Uint8Array {
  if (head.length !== undefined && head.length > max) throw invalidArgument("HTTP response body exceeds limit");
  if (head.chunked) {
    let body: Uint8Array = new Uint8Array();
    for (;;) {
      const chunk = nextChunk(wire, max - body.length);
      if (chunk === undefined) return body;
      if (body.length + chunk.length > max) throw invalidArgument("HTTP response body exceeds limit");
      body = append(body, chunk);
    }
  }
  if (head.length !== undefined) {
    const body = take(wire, head.length);
    return append(body, new Uint8Array()).slice(0, head.length);
  }
  let body: Uint8Array = wire.leftover;
  wire.leftover = new Uint8Array();
  if (body.length > max) throw invalidArgument("HTTP response body exceeds limit");
  for (;;) {
    const chunk = wire.pull(Math.min(65_536, max - body.length + 1));
    if (chunk.length === 0) return body;
    if (body.length + chunk.length > max) throw invalidArgument("HTTP response body exceeds limit");
    body = append(body, chunk);
  }
}

export function openReader(wire: HttpWire, head: HttpHead): HttpReader {
  return { ...wire, head, remaining: head.length, done: false };
}

export function readSome(reader: HttpReader, max: number): { bytes: Uint8Array; done: boolean } {
  if (reader.done) return { bytes: new Uint8Array(), done: true };
  if (reader.head.chunked) {
    const out: Uint8Array[] = [];
    let total = 0;
    while (total < max) {
      const chunk = nextChunk(reader, max);
      if (chunk === undefined) { reader.done = true; break; }
      out.push(chunk);
      total += chunk.length;
    }
    const bytes = new Uint8Array(total);
    let offset = 0;
    for (const chunk of out) { bytes.set(chunk, offset); offset += chunk.length; }
    return { bytes, done: reader.done };
  }
  let out: Uint8Array = new Uint8Array();
  if (reader.leftover.length > 0) {
    const amount = Math.min(max, reader.leftover.length);
    out = reader.leftover.slice(0, amount);
    reader.leftover = reader.leftover.slice(amount);
    if (reader.remaining !== undefined) reader.remaining = Math.max(0, reader.remaining - amount);
  }
  while (out.length < max && reader.remaining !== 0) {
    const chunk = reader.pull(Math.min(max - out.length, reader.remaining ?? max - out.length));
    if (chunk.length === 0) { reader.done = true; break; }
    const amount = Math.min(chunk.length, max - out.length, reader.remaining ?? max - out.length);
    out = append(out, chunk.slice(0, amount));
    if (chunk.length > amount) reader.leftover = append(chunk.slice(amount), reader.leftover);
    if (reader.remaining !== undefined) reader.remaining -= amount;
  }
  if (reader.remaining === 0 && reader.leftover.length === 0) reader.done = true;
  return { bytes: out, done: reader.done };
}
