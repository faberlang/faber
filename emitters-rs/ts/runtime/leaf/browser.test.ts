// Run: node --test runtime/typescript/leaf/browser.test.ts   (Node 24+ strips types)
import assert from "node:assert/strict";
import { test } from "node:test";
import { routeHandler as browserRouteHandler } from "./browser.ts";

test("browser leaf table serves browser-safe clock and entropy routes", () => {
  for (const route of [
    "tempus:nunc",
    "tempus:monotonicum",
    "tempus:activum",
    "aleator:fractum",
    "aleator:sortire",
    "aleator:octetos",
    "aleator:uuid",
    "aleator:semina",
  ]) {
    assert.notEqual(
      browserRouteHandler(route),
      undefined,
      `${route} must be served on browsers`,
    );
  }
});

test("browser leaf table excludes Node-only fs, process, tcp, http, and websocket routes", () => {
  for (const route of [
    "solum:lege",
    "solum:exstat",
    "processus:identitas",
    "processus:argumenta",
    "caelum:necte",
    "http:get",
    "websocket:connect",
  ]) {
    assert.equal(
      browserRouteHandler(route),
      undefined,
      `${route} must not be served on browsers`,
    );
  }
});

test("entropy uuid works via Web Crypto when node:crypto is absent", () => {
  const realProcess = globalThis.process;
  (globalThis as any).process = undefined;
  try {
    const handler = browserRouteHandler("aleator:uuid");
    assert.ok(handler !== undefined);
    const outcome = handler.run() as { ok: boolean; value?: string };
    assert.equal(outcome.ok, true);
    assert.match(
      outcome.value ?? "",
      /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
    );
  } finally {
    (globalThis as any).process = realProcess;
  }
});
