#!/usr/bin/env node
// Node ES-module and CLI runner for `.wasm` modules emitted by `faber-emit-wasm`.
import fs from "node:fs";
import process from "node:process";
import { pathToFileURL } from "node:url";
import { instantiateFaber, instantiateFaberAsync, buildFaberHost } from "./core.mjs";

export { instantiateFaber, instantiateFaberAsync, buildFaberHost };

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const wasmPath = process.argv[2];
  if (!wasmPath) {
    console.error("usage: node host.mjs <program.wasm>");
    process.exit(64);
  }

  const bytes = fs.readFileSync(wasmPath);
  const { exports } = instantiateFaber(bytes, {
    onDiagnostic: (line) => process.stdout.write(`${line}\n`),
  });

  const entry = exports.incipit ?? exports.main;
  if (typeof entry !== "function") {
    console.error("wasm module exports neither `incipit` nor `main`");
    process.exit(1);
  }

  entry();
}
