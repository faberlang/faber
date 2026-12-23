/**
 * Console surface for generated TypeScript: the leaf half of the `consolum`
 * routes that the Norma console module (`native/norma/src/console.fab`) calls.
 *
 * The host is detected the way `stdin.ts` detects it: a Node host is reached
 * through `process.stdout` / `process.stderr` / `process.getBuiltinModule`,
 * and a browser host falls back to `console`. Host lookups happen at call
 * time, so a test can interpose a fake host without touching the real streams.
 *
 * Write half: `writePartial` (dic: text, no newline, on stdout) and
 * `writeErr` (mone: text, no newline, on stderr) are the raw route writes.
 * `writeLine`, `warnLine` and `debugLine` are Norma helper spellings that add
 * the newline themselves; debug output stays on standard error (ruling Q-16).
 * Every text write is UTF-8 encoded. Byte writes (`writeBytes`, funde) pass
 * octets through unchanged.
 *
 * Read half: `readLine` (lege, one line without its terminator, `null` at end
 * of input), `readBytes` (hauri, up to `len` octets, `null` at end of input),
 * and `inputEnded` (desinit, a non-consuming end-of-input probe). `inputEnded`
 * keeps the byte it peeked in a one-byte pushback buffer, so the read that
 * follows still sees it; a zero-length read is an empty buffer, never EOF.
 */
// @ts-ignore TS5097: Node requires the source extension.
import { readLineFd } from "./stdin.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { payload } from "./valor.ts";
// @ts-ignore TS5097: Node requires the source extension.
import type { Handler } from "./routes.ts";

/**
 * The failure type of a console operation, as generated code names it in a
 * `⇥ IoFault` position. The console shim reports a host failure as it
 * received it, so the type carries no further structure.
 */
export type IoFault = unknown;

/** The maximum byte count accepted by the blocking console read routes. */
const MAX_STDIN_READ_BYTES = 1024 * 1024;

/** A native console operation exposed through the TypeScript `sermo` route table. */
type ConsoleRoute = { reply: boolean; run: (opener?: any) => unknown };

/**
 * Return the blocking TypeScript host handler for a `consolum:*` route, if
 * this runtime implements it. The Norma console module uses these routes for
 * its public functions; keeping the map at the runtime boundary means emitted
 * TypeScript can use the same route calls as the other host targets.
 */
export function routeHandler(route: string): Handler | undefined {
  const entry = consoleRoutes[route];
  return entry === undefined
    ? undefined
    : { kind: "sync", reply: entry.reply, failable: false, run: entry.run };
}

const consoleRoutes: Record<string, ConsoleRoute> = {
  "consolum:hauri": { reply: true, run: (length) => readBytes(length) },
  "consolum:hauriet": { reply: true, run: (length) => readBytes(length) },
  "consolum:lege": { reply: true, run: () => readLine() },
  "consolum:leget": { reply: true, run: () => readLine() },
  "consolum:desinit": { reply: true, run: () => inputEnded() },
  "consolum:funde": { reply: false, run: (data) => writeBytes(data) },
  "consolum:dic": { reply: false, run: (msg) => writePartial(msg) },
  "consolum:dicet": { reply: false, run: (msg) => writePartial(msg) },
  "consolum:mone": { reply: false, run: (msg) => writeErr(msg) },
  "consolum:monet": { reply: false, run: (msg) => writeErr(msg) },
  "consolum:audit": { reply: true, run: () => stdinIsTty() },
  "consolum:loquitur": { reply: true, run: () => stdoutIsTty() },
  "consolum:admonet": { reply: true, run: () => stderrIsTty() },
  "consolum:metire": { reply: true, run: () => terminalSize() },
  "consolum:raw": { reply: false, run: (on) => setRawMode(Boolean(on)) },
  "consolum:key": { reply: true, run: () => readTtyKey() },
};

export function setRawMode(on: boolean): void {
  const stdin = (globalThis as any).process?.stdin;
  if (stdin?.isTTY === true && typeof stdin.setRawMode === "function") {
    stdin.setRawMode(on);
  }
}

/**
 * Read one pending key from terminal stdin without waiting (`consolum:key`);
 * returns `null` when stdin is not a terminal or no key is available.
 */
export function readTtyKey(): string | null {
  if (!stdinIsTty()) {
    return null;
  }
  const readSync = hostReadSync();
  if (!readSync) {
    return null;
  }
  const read = withPushback(readSync);
  const one = new Uint8Array(1);
  let n = 0;
  try {
    n = read(0, one, 0, 1, null);
  } catch (error: any) {
    if (error?.code === "EAGAIN" || error?.code === "EWOULDBLOCK") {
      return null;
    }
    throw error;
  }
  return n === 0 ? null : String.fromCharCode(one[0]);
}

/** A terminal stream's `isTTY` flag, false on hosts without Node streams. */
function streamIsTty(name: "stdin" | "stdout" | "stderr"): boolean {
  return (globalThis as any).process?.[name]?.isTTY === true;
}

/** Whether stdin is attached to a terminal (`consolum:audit`). */
export function stdinIsTty(): boolean {
  return streamIsTty("stdin");
}

/** Whether stdout is attached to a terminal (`consolum:loquitur`). */
export function stdoutIsTty(): boolean {
  return streamIsTty("stdout");
}

/** Whether stderr is attached to a terminal (`consolum:admonet`). */
export function stderrIsTty(): boolean {
  return streamIsTty("stderr");
}

/** Terminal dimensions as `[columns, rows]`, or zeroes when unavailable. */
export function terminalSize(): [number, number] {
  const stdout = (globalThis as any).process?.stdout;
  return [stdout?.columns ?? 0, stdout?.rows ?? 0];
}

/** A `readSync`-shaped function over file descriptor `fd`. */
type ReadSync = (fd: number, buffer: Uint8Array, offset: number, length: number, position: null) => number;

/**
 * Bytes an end-of-input probe peeked and no read has consumed yet.
 *
 * The probe must not consume, and `readLineFd` reads one byte at a time
 * straight from the descriptor, so the peeked byte waits here until a read
 * asks for it.
 */
const pending: number[] = [];

/** Write `msg` plus one newline to standard output (Norma's line helper). */
export function writeLine(msg: string): void {
  emit(false, `${msg}\n`);
}

/** Write `msg` with no newline to standard output (`consolum:dic`). */
export function writePartial(msg: string): void {
  emit(false, msg);
}

/** Write `msg` with no newline to standard error (`consolum:mone`). */
export function writeErr(msg: string): void {
  emit(true, msg);
}

/** Write `msg` plus one newline to standard error (Norma's warning helper). */
export function warnLine(msg: string): void {
  emit(true, `${msg}\n`);
}

/** Write `msg` plus one newline to standard error (Norma's debug helper). */
export function debugLine(msg: string): void {
  emit(true, `${msg}\n`);
}

/** Write octets to standard output unchanged (`consolum:funde`).
 *
 * The emitted call boxes a `list<b8>` argument as a `valor.Lista` carrier, so
 * the payload is unwrapped before the bytes are encoded; a plain array or
 * `Uint8Array` (a direct host call or a test) passes through as given.
 */
export function writeBytes(data: Uint8Array | number[]): void {
  const octets = payload(data) as Uint8Array | number[];
  emit(false, octets instanceof Uint8Array ? octets : Uint8Array.from(octets));
}

/**
 * Read one line from standard input without its terminator (`consolum:lege`);
 * `null` is end of input, and a blank line is `""`.
 */
export function readLine(): string | null {
  const host: any = globalThis;
  if (typeof host.prompt === "function") {
    return host.prompt("") as string | null;
  }
  const readSync = hostReadSync();
  if (!readSync) {
    return null;
  }
  return readLineFd(withPushback(readSync), 0);
}

/**
 * Probe end of input without consuming it (`consolum:desinit`): true only when
 * no byte is available, false for a pending byte, a blank line, or a host with
 * no descriptor to probe.
 */
export function inputEnded(): boolean {
  if (pending.length > 0) {
    return false;
  }
  const readSync = hostReadSync();
  if (!readSync) {
    return false;
  }
  const one = new Uint8Array(1);
  for (;;) {
    let n = 0;
    try {
      n = readSync(0, one, 0, 1, null);
    } catch (error: any) {
      if (error?.code === "EAGAIN") {
        continue;
      }
      if (error?.code !== "EOF") {
        throw error;
      }
    }
    if (n === 0) {
      return true;
    }
    pending.push(one[0]);
    return false;
  }
}

/**
 * Read up to `len` octets from standard input (`consolum:hauri`); `null` is
 * end of input. A short read is data, not EOF; a zero-length read is empty.
 */
export function readBytes(len: number): Uint8Array | null {
  if (!Number.isInteger(len)) {
    throw new RangeError("console readBytes length must be an integer");
  }
  if (len < 0) {
    throw new RangeError("console readBytes length must be non-negative");
  }
  if (len > MAX_STDIN_READ_BYTES) {
    throw new RangeError("console readBytes length exceeds the 1 MiB limit");
  }
  if (len === 0) {
    return new Uint8Array(0);
  }
  const readSync = hostReadSync();
  if (!readSync) {
    return null;
  }
  const read = withPushback(readSync);
  const buffer = new Uint8Array(len);
  let at = 0;
  while (at < len) {
    let n = 0;
    try {
      n = read(0, buffer, at, len - at, null);
    } catch (error: any) {
      if (error?.code === "EAGAIN") {
        continue;
      }
      throw error;
    }
    if (n === 0) {
      break;
    }
    at += n;
  }
  return at === 0 ? null : buffer.slice(0, at);
}

/** The host's `readSync`, or `null` in a host with no Node file descriptor. */
function hostReadSync(): ReadSync | null {
  const host: any = globalThis;
  const fs = host.process?.getBuiltinModule?.("node:fs");
  return typeof fs?.readSync === "function" ? fs.readSync : null;
}

/** Wrap `readSync` so it drains the pushback buffer before the descriptor. */
function withPushback(readSync: ReadSync): ReadSync {
  return (fd, buffer, offset, length, position) => {
    if (pending.length === 0 || length === 0) {
      return readSync(fd, buffer, offset, length, position);
    }
    const n = Math.min(pending.length, length);
    for (let i = 0; i < n; i += 1) {
      buffer[offset + i] = pending.shift()!;
    }
    return n;
  };
}

/** Write text or octets to stdout, or to stderr when `err` is true. */
function emit(err: boolean, data: string | Uint8Array): void {
  const host: any = globalThis;
  const fs = host.process?.getBuiltinModule?.("node:fs");
  if (typeof fs?.writeSync === "function") {
    // A sink must observe a descriptor failure before the caller continues.
    // Stream writes can report errors asynchronously, after the call returns.
    const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
    for (let at = 0; at < bytes.length;) {
      const count = fs.writeSync(err ? 2 : 1, bytes, at, bytes.length - at);
      if (count <= 0) throw new Error("console write made no progress");
      at += count;
    }
    return;
  }
  const stream = err ? host.process?.stderr : host.process?.stdout;
  if (typeof stream?.write === "function") {
    stream.write(data);
    return;
  }
  // No stream and no descriptor: a browser console is line-oriented, so a
  // trailing newline is dropped rather than doubled.
  const log = err ? host.console?.error : host.console?.log;
  if (typeof log !== "function") {
    return;
  }
  const text = typeof data === "string" ? data : new TextDecoder().decode(data);
  log.call(host.console, text.endsWith("\n") ? text.slice(0, -1) : text);
}
