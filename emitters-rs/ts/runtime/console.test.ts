// Run: node --test runtime/typescript/console.test.ts   (Node 24+ strips types)
//
// Assertions are on the bytes that reached a sink, never on platform message
// text. A fake host is interposed the way sermo.test.ts fakes a host: the real
// `process` becomes the prototype of a stand-in whose `stdout`/`stderr` (and,
// for reads, `getBuiltinModule`) are captured, and the real one is restored.
import assert from "node:assert/strict";
import { test } from "node:test";
import { console as consolum } from "./index.ts";
import { routeHandler } from "./console.ts";
import { box } from "./valor.ts";

type ReadSync = (fd: number, buffer: Uint8Array, offset: number, length: number, position: null) => number;
type WriteSync = (fd: number, buffer: Uint8Array, offset: number, length: number) => number;

/** A captured fake host: Node streams and an optional in-memory descriptor. */
class Host {
  readonly out: string[] = [];
  readonly err: string[] = [];
  private readonly real = globalThis.process;

  constructor(readSync?: ReadSync, writeSync?: WriteSync) {
    const fake: any = Object.create(this.real);
    // The prototype's `stdout`/`stderr`/`getBuiltinModule` are getter-only, so
    // the stand-in's own properties must be defined, not assigned.
    const own = (name: string, value: unknown) =>
      Object.defineProperty(fake, name, { value, writable: true, configurable: true });
    own("stdout", { write: (chunk: any) => this.out.push(decode(chunk)) });
    own("stderr", { write: (chunk: any) => this.err.push(decode(chunk)) });
    own("getBuiltinModule", (name: string) =>
      name === "node:fs" ? { readSync, writeSync } : undefined);
    globalThis.process = fake;
  }

  restore(): void {
    globalThis.process = this.real;
  }
}

function decode(chunk: string | Uint8Array): string {
  return typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk);
}

/** An in-memory file descriptor: whole reads, EOF as a zero-byte read. */
function source(text: string): ReadSync {
  const data = new TextEncoder().encode(text);
  let at = 0;
  return (_fd, buffer, offset, length) => {
    if (at >= data.length) return 0;
    const n = Math.min(length, data.length - at);
    buffer.set(data.subarray(at, at + n), offset);
    at += n;
    return n;
  };
}

function withHost<T>(readSync: ReadSync | undefined, run: (host: Host) => T): T {
  const host = new Host(readSync);
  try {
    return run(host);
  } finally {
    host.restore();
  }
}

test("native route bridge covers the complete stdio route family", () => {
  for (const route of [
    "consolum:hauri", "consolum:hauriet", "consolum:lege", "consolum:leget",
    "consolum:funde", "consolum:dic", "consolum:dicet", "consolum:mone",
    "consolum:monet", "consolum:audit", "consolum:loquitur", "consolum:admonet",
    "consolum:desinit", "consolum:metire", "consolum:raw", "consolum:key",
  ]) {
    const handler = routeHandler(route);
    assert.ok(handler, `${route} has a TypeScript stdio handler`);
    assert.equal(handler.kind, "sync");
    assert.equal(handler.failable, false);
  }
  assert.equal(routeHandler("consolum:unknown"), undefined);
});

test("writeLine appends one newline and writePartial appends none", () => {
  withHost(undefined, (host) => {
    consolum.writeLine("hi");
    consolum.writePartial("tail");
    assert.deepEqual(host.out, ["hi\n", "tail"]);
    assert.deepEqual(host.err, []);
  });
});

test("writeErr writes raw stderr; warnLine and debugLine add the newline", () => {
  withHost(undefined, (host) => {
    consolum.writeErr("raw");
    consolum.warnLine("careful");
    consolum.debugLine("trace");
    assert.deepEqual(host.err, ["raw", "careful\n", "trace\n"]);
    assert.deepEqual(host.out, []);
  });
});

test("descriptor writes retry short writes and report failure synchronously", () => {
  const sent: number[] = [];
  const broken = new Error("broken pipe");
  const host = new Host(undefined, (fd, data, offset) => {
    if (fd === 2) throw broken;
    assert.equal(fd, 1);
    sent.push(data[offset]);
    return 1;
  });
  try {
    consolum.writePartial("ñ!");
    assert.deepEqual(sent, Array.from(new TextEncoder().encode("ñ!")));
    assert.throws(() => consolum.writeErr("fail"), (error) => error === broken);
    assert.deepEqual([host.out, host.err], [[], []]);
  } finally {
    host.restore();
  }
});

test("writeBytes writes octets to stdout unchanged", () => {
  withHost(undefined, (host) => {
    const octets = new TextEncoder().encode("ae\u00f1\n");
    consolum.writeBytes(octets);
    assert.deepEqual(Array.from(new TextEncoder().encode(host.out.join(""))), Array.from(octets));
    assert.deepEqual(host.err, []);
  });
});

test("writeBytes unwraps the boxed list a generated call passes", () => {
  withHost(undefined, (host) => {
    // The emitted `consolum:funde` call boxes its `list<b8>` argument as a
    // `valor.Lista` carrier, so the route reaches the handler boxed.
    consolum.writeBytes(box("Lista", [104, 105, 10]) as unknown as number[]);
    assert.deepEqual(Array.from(new TextEncoder().encode(host.out.join(""))), [104, 105, 10]);
    assert.deepEqual(host.err, []);
  });
});

test("readLine strips the terminator and returns null at end of input", () => {
  withHost(source("one\r\ntwo\nlast"), () => {
    assert.equal(consolum.readLine(), "one");
    assert.equal(consolum.readLine(), "two");
    assert.equal(consolum.readLine(), "last");
    assert.equal(consolum.readLine(), null);
  });
  withHost(source(""), () => {
    assert.equal(consolum.readLine(), null);
  });
  withHost(source("\n"), () => {
    assert.equal(consolum.readLine(), "");
  });
});

test("inputEnded reports end of input and never consumes a pending byte", () => {
  withHost(source("hi\n"), () => {
    assert.equal(consolum.inputEnded(), false);
    assert.equal(consolum.inputEnded(), false);
    assert.equal(consolum.readLine(), "hi");
    assert.equal(consolum.readLine(), null);
    assert.equal(consolum.inputEnded(), true);
  });
});

test("inputEnded sees a peeked byte through readBytes without consuming it twice", () => {
  withHost(source("abc"), () => {
    assert.equal(consolum.inputEnded(), false);
    assert.deepEqual(Array.from(consolum.readBytes(2)!), Array.from(new TextEncoder().encode("ab")));
    assert.deepEqual(Array.from(consolum.readBytes(2)!), Array.from(new TextEncoder().encode("c")));
    assert.equal(consolum.readBytes(2), null);
  });
});

test("readBytes treats a zero-length read as empty and a negative length as invalid", () => {
  withHost(source("x"), () => {
    assert.deepEqual(Array.from(consolum.readBytes(0)!), []);
    assert.throws(() => consolum.readBytes(-1), RangeError);
  });
});

test("a host with no descriptor reports no pending input and no bytes", () => {
  withHost(undefined, () => {
    assert.equal(consolum.inputEnded(), false);
    assert.equal(consolum.readLine(), null);
    assert.equal(consolum.readBytes(4), null);
  });
});

test("readTtyKey returns null when stdin is not a TTY", () => {
  withHost(source("a"), () => {
    Object.defineProperty(globalThis.process, "stdin", {
      value: { isTTY: false },
      writable: true,
      configurable: true,
    });
    assert.equal(consolum.readTtyKey(), null);
  });
});

test("readTtyKey reads a pending key on a TTY and returns null on EAGAIN or EOF", () => {
  let calls = 0;
  const ttyRead: ReadSync = (_fd, buffer, offset) => {
    calls += 1;
    if (calls === 1) {
      const err: any = new Error("try again");
      err.code = "EAGAIN";
      throw err;
    }
    if (calls === 2) {
      buffer[offset] = "k".charCodeAt(0);
      return 1;
    }
    return 0;
  };
  withHost(ttyRead, () => {
    Object.defineProperty(globalThis.process, "stdin", {
      value: { isTTY: true },
      writable: true,
      configurable: true,
    });
    assert.equal(consolum.readTtyKey(), null);
    assert.equal(consolum.readTtyKey(), "k");
    assert.equal(consolum.readTtyKey(), null);
  });
});

test("consolum:raw forwards setRawMode only when stdin is a TTY", () => {
  const rawStates: boolean[] = [];
  withHost(undefined, () => {
    Object.defineProperty(globalThis.process, "stdin", {
      value: { isTTY: true, setRawMode: (on: boolean) => rawStates.push(on) },
      writable: true,
      configurable: true,
    });
    const raw = routeHandler("consolum:raw")!;
    assert.equal(raw.kind, "sync");
    raw.run(true);
    raw.run(false);
    assert.deepEqual(rawStates, [true, false]);
  });
});
