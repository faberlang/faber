#!/usr/bin/env node
// Node ES-module and CLI runner for `.wasm` modules emitted by `faber-emit-wasm`.
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";
import {
  instantiateFaber as coreInstantiateFaber,
  instantiateFaberAsync as coreInstantiateFaberAsync,
  buildFaberHost as coreBuildFaberHost,
} from "./core.mjs";

const WAIT_BUF = new Int32Array(new SharedArrayBuffer(4));

function readFdSync(fd, buf, offset, length) {
  while (true) {
    try {
      return fs.readSync(fd, buf, offset, length, null);
    } catch (err) {
      if (err && (err.code === "EAGAIN" || err.code === "EWOULDBLOCK")) {
        Atomics.wait(WAIT_BUF, 0, 0, 1);
        continue;
      }
      if (err && err.code === "EOF") return 0;
      throw err;
    }
  }
}

function writeFdSync(fd, buf) {
  let off = 0;
  while (off < buf.length) {
    try {
      off += fs.writeSync(fd, buf, off, buf.length - off);
    } catch (err) {
      if (err && (err.code === "EAGAIN" || err.code === "EWOULDBLOCK")) {
        Atomics.wait(WAIT_BUF, 0, 0, 1);
        continue;
      }
      throw err;
    }
  }
}

export function createNodeConsoleIO({ captureStdout = false, captureStderr = false } = {}) {
  const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  const one = Buffer.allocUnsafe(1);

  const io = {
    readLine() {
      const bytes = [];
      while (true) {
        const n = readFdSync(0, one, 0, 1);
        if (n === 0) break;
        const b = one[0];
        if (b === 0x0a) {
          if (bytes.length > 0 && bytes[bytes.length - 1] === 0x0d) bytes.pop();
          return decoder.decode(Uint8Array.from(bytes));
        }
        bytes.push(b);
      }
      if (bytes.length === 0) return null;
      if (bytes[bytes.length - 1] === 0x0d) bytes.pop();
      return decoder.decode(Uint8Array.from(bytes));
    },
    readAll() {
      const chunks = [];
      let total = 0;
      const buf = Buffer.allocUnsafe(8192);
      while (true) {
        const n = readFdSync(0, buf, 0, buf.length);
        if (n === 0) break;
        chunks.push(Buffer.from(buf.subarray(0, n)));
        total += n;
      }
      if (total === 0) return null;
      return decoder.decode(Buffer.concat(chunks, total));
    },
    readBytes(maxLen) {
      const buf = Buffer.allocUnsafe(maxLen);
      const n = readFdSync(0, buf, 0, maxLen);
      if (n === 0) return null;
      return new Uint8Array(buf.subarray(0, n));
    },
    isTty(fd) {
      const stream = fd === 0 ? process.stdin : fd === 1 ? process.stdout : fd === 2 ? process.stderr : null;
      return Boolean(stream?.isTTY);
    },
    ttySize() {
      if (process.stdout?.isTTY) {
        return [process.stdout.columns || 0, process.stdout.rows || 0];
      }
      return [0, 0];
    },
    ttyRaw(on) {
      if (process.stdin?.isTTY && typeof process.stdin.setRawMode === "function") {
        process.stdin.setRawMode(Boolean(on));
      }
    },
    ttyKey() {
      return null;
    },
  };

  if (!captureStdout) {
    io.writeStdout = (text) => {
      writeFdSync(1, Buffer.from(String(text), "utf8"));
    };
    io.writeBytes = (bytes) => {
      writeFdSync(1, bytes);
    };
  }

  if (!captureStderr) {
    io.writeStderr = (text) => {
      process.stderr.write(text);
    };
  }

  return io;
}

function withNodeDefaults(options = {}) {
  if (options.io != null || options.stdin != null) return options;
  const captureStdout = Boolean(options.onStdout || options.onDiagnostic);
  const captureStderr = Boolean(options.onStderr);
  return { ...options, io: createNodeConsoleIO({ captureStdout, captureStderr }) };
}

export function buildFaberHost(options = {}) {
  return coreBuildFaberHost(withNodeDefaults(options));
}

export function instantiateFaber(input, options = {}) {
  return coreInstantiateFaber(input, withNodeDefaults(options));
}

export function instantiateFaberAsync(input, options = {}) {
  return coreInstantiateFaberAsync(input, withNodeDefaults(options));
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const artifactPath = process.argv[2];
  if (!artifactPath) {
    console.error("usage: node host.mjs <program.wasm|browser.mjs> [args...]");
    process.exit(64);
  }

  const handleRunError = (err) => {
    if (err instanceof WebAssembly.CompileError || err instanceof WebAssembly.LinkError) {
      console.error(err);
      process.exit(1);
    }
    if (err && typeof err === "object" && typeof err.faberExitCode === "number") {
      if (typeof err.faberStderr === "string" && err.faberStderr.length > 0) {
        const line = err.faberStderr.endsWith("\n") ? err.faberStderr : `${err.faberStderr}\n`;
        writeFdSync(2, Buffer.from(line, "utf8"));
      }
      process.exit(err.faberExitCode);
    }
    if (err instanceof WebAssembly.RuntimeError) {
      const msg = String(err.message || "runtime trap");
      let line;
      if (msg.includes("divide by zero") || msg.includes("remainder by zero")) {
        line = "error[ERR032]: integer division failed";
      } else if (msg.includes("integer overflow") || msg.includes("divide result unrepresentable")) {
        line = "error[ERR033]: integer overflow";
      } else {
        line = `error: ${msg}`;
      }
      writeFdSync(2, Buffer.from(`${line}\n`, "utf8"));
      process.exit(70);
    }
    console.error(err);
    process.exit(1);
  };

  const runEntry = (exports, getExitCode) => {
    const entry = exports.incipit ?? exports.main;
    if (typeof entry !== "function") {
      console.error("wasm module exports neither `incipit` nor `main`");
      process.exit(1);
    }
    entry();
    const code = typeof getExitCode === "function" ? getExitCode() : 0;
    if (code !== 0) process.exit(code);
  };

  const cliArgv = process.argv.slice(3);

  if (path.basename(artifactPath) === "browser.mjs") {
    import(pathToFileURL(path.resolve(artifactPath)).href)
      .then((mod) => {
        const bytes = fs.readFileSync(mod.WASM_MODULE_URL);
        const inst = mod.instantiateFaber(bytes, {
          seams: mod.browserSeams(),
          argv: cliArgv,
          onDiagnostic: (text) => process.stdout.write(text.endsWith("\n") ? text : `${text}\n`),
        });
        runEntry(inst.exports, inst.getExitCode);
      })
      .catch(handleRunError);
  } else {
    const bytes = fs.readFileSync(artifactPath);
    try {
      const inst = instantiateFaber(bytes, {
        io: createNodeConsoleIO({ captureStdout: false, captureStderr: false }),
        argv: cliArgv,
      });
      runEntry(inst.exports, inst.getExitCode);
    } catch (err) {
      handleRunError(err);
    }
  }
}
