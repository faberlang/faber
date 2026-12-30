import assert from "node:assert/strict";
import { test } from "node:test";
import { leafFault } from "./wire.ts";
import { bodyOf, buildRequest, encodeChunk, headersOf, readAll, readHead, splitUrl } from "./http_wire.ts";

function wireFrom(text: string, widths: number[] = []): (limit: number) => Uint8Array {
  const bytes = new TextEncoder().encode(text);
  let offset = 0;
  let index = 0;
  return (limit) => {
    if (offset === bytes.length) return new Uint8Array();
    const width = widths[index++] ?? limit;
    const end = Math.min(bytes.length, offset + Math.min(limit, width));
    const result = bytes.slice(offset, end);
    offset = end;
    return result;
  };
}

test("URL split keeps IPv6 brackets, default ports, and query-only targets", () => {
  assert.deepEqual(splitUrl("http://[::1]/?q=x"), { https: false, host: "[::1]", port: 80, target: "/?q=x" });
  assert.deepEqual(splitUrl("https://host:8443/path"), { https: true, host: "host", port: 8443, target: "/path" });
  assert.throws(() => splitUrl("ftp://host/"), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
  assert.throws(() => splitUrl("http://host:no/"), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
  assert.throws(() => splitUrl("http://host:65536/"), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
});

test("header maps are sorted, row lists retain order, and byte-list bodies stay bodies", () => {
  assert.deepEqual(headersOf({ Zed: "last", Alpha: "first" }), [{ name: "Alpha", value: "first" }, { name: "Zed", value: "last" }]);
  assert.deepEqual(headersOf([{ name: "X-A", value: "a" }, { name: "X-B", value: "b" }]), [{ name: "X-A", value: "a" }, { name: "X-B", value: "b" }]);
  assert.throws(() => headersOf("not a header map"), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
  assert.deepEqual(bodyOf([65, 66]), Uint8Array.from([65, 66]));
});

test("request construction preserves caller headers and exact body framing", () => {
  const bytes = buildRequest("POST", "http://example.test:8080/x", [{ name: "X-Test", value: "yes" }], new TextEncoder().encode("body"));
  assert.equal(new TextDecoder().decode(bytes), "POST /x HTTP/1.1\r\nHost: example.test:8080\r\nConnection: close\r\nContent-Length: 4\r\nX-Test: yes\r\n\r\nbody");
  assert.equal(new TextDecoder().decode(encodeChunk(new TextEncoder().encode("hello"))), "5\r\nhello\r\n");
  assert.equal(new TextDecoder().decode(encodeChunk(new Uint8Array())), "0\r\n\r\n");
});

test("response head parsing preserves headers and bytes over-read into the body", () => {
  const parsed = readHead(wireFrom("HTTP/1.1 201 Made\r\nContent-Length: 3\r\nX-A: one\r\n\r\nabc"));
  assert.equal(parsed.head.status, 201);
  assert.deepEqual(parsed.head.headers, [{ name: "Content-Length", value: "3" }, { name: "X-A", value: "one" }]);
  assert.equal(new TextDecoder().decode(readAll(parsed.wire, parsed.head)), "abc");
});

test("chunked body decoder handles split framing and rejects truncation and oversized bodies", () => {
  const parsed = readHead(wireFrom("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;z=x\r\nde\r\n0\r\n\r\n", [1, 2, 1, 3, 2, 2, 2, 1, 1]));
  assert.equal(new TextDecoder().decode(readAll(parsed.wire, parsed.head)), "abcde");
  const truncated = readHead(wireFrom("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nab"));
  assert.throws(() => readAll(truncated.wire, truncated.head), (error: unknown) => (error as { kind?: string }).kind === "Closed");
  const huge = readHead(wireFrom("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n100001\r\n"));
  assert.throws(() => readAll(huge.wire, huge.head), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
  const badLine = readHead(wireFrom(`HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n${"a".repeat(65)}`));
  assert.throws(() => readAll(badLine.wire, badLine.head), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
});

test("declared response lengths are bounded by the one-megabyte body cap", () => {
  assert.throws(() => readHead(wireFrom("HTTP/1.1 200 OK\r\nContent-Length: 1048577\r\n\r\n")), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
  assert.throws(() => readHead(wireFrom("HTTP/1.1 200 OK\r\nContent-Length: 9007199254740992\r\n\r\n")), (error: unknown) => (error as { kind?: string }).kind === "InvalidArgument");
  assert.equal(leafFault("Closed").kind, "Closed");
});
