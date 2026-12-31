/**
 * Persistent in-memory TypeScript checker backed by `ts.createLanguageService`
 * with `@faber/runtime` preloaded once into a virtual filesystem. Falls back
 * cleanly to Node's built-in `node:module.stripTypeScriptTypes` when the
 * `typescript` package is not installed on the host.
 */

import fs from "node:fs";
import moduleApi from "node:module";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const RUNTIME_ROOT = "faber:///runtime/";
const PKG_ROOT = "faber:///pkg/";
const DEFAULT_RUNTIME_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../emitters-rs/ts/runtime",
);

const require = createRequire(import.meta.url);

function normalizeVirtualRel(rawPath) {
  const slash = String(rawPath ?? "").replaceAll("\\", "/").replace(/^\/+/, "");
  const parts = [];
  for (const seg of slash.split("/")) {
    if (!seg || seg === ".") continue;
    if (seg === "..") {
      throw new Error(`artifact path escapes package root: ${rawPath}`);
    }
    parts.push(seg);
  }
  if (parts.length === 0) {
    throw new Error(`empty artifact path: ${rawPath}`);
  }
  return parts.join("/");
}

function walkRuntimeDir(rootDir, currentDir, out) {
  let entries;
  try {
    entries = fs.readdirSync(currentDir, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    const full = path.join(currentDir, entry.name);
    if (entry.isDirectory()) {
      walkRuntimeDir(rootDir, full, out);
      continue;
    }
    if (!entry.isFile()) continue;
    if (entry.name.endsWith(".test.ts")) continue;
    if (!entry.name.endsWith(".ts") && !entry.name.endsWith(".mts") && !entry.name.endsWith(".cts")) {
      continue;
    }
    const rel = path.relative(rootDir, full).replaceAll("\\", "/");
    out.set(RUNTIME_ROOT + rel, fs.readFileSync(full, "utf8"));
  }
}

export function loadRuntimeFiles(runtimeDir = DEFAULT_RUNTIME_DIR) {
  const files = new Map();
  walkRuntimeDir(runtimeDir, runtimeDir, files);
  return files;
}

export function tryLoadTypeScript(opts = {}) {
  if (opts.forceFallback) {
    return null;
  }
  const candidates = [];
  if (opts.typescriptPath) {
    candidates.push(opts.typescriptPath);
  }
  if (process.env.FABER_TS_PATH) {
    candidates.push(process.env.FABER_TS_PATH);
  }
  candidates.push("typescript");
  // Portable lookup for global npm installs beside the running node binary.
  candidates.push(path.resolve(path.dirname(process.execPath), "../lib/node_modules/typescript"));

  for (const candidate of candidates) {
    try {
      const mod = require(candidate);
      if (mod && typeof mod.createLanguageService === "function") {
        return mod;
      }
    } catch {
      // Try next candidate.
    }
  }
  return null;
}

function decodeContent(content) {
  if (typeof content === "string") {
    return content;
  }
  if (Buffer.isBuffer(content)) {
    return content.toString("utf8");
  }
  if (content instanceof Uint8Array) {
    return Buffer.from(content.buffer, content.byteOffset, content.byteLength).toString("utf8");
  }
  return String(content ?? "");
}

function okResponse(jobId, timingMs) {
  return {
    job_id: jobId,
    ok: true,
    phase: "check",
    refusal_class: null,
    refusal_feature: null,
    diagnostics: "",
    exit_code: 0,
    stdout: Buffer.alloc(0),
    stderr: Buffer.alloc(0),
    files: [],
    timing_ms: Math.max(0, Math.round(timingMs)),
  };
}

function errorResponse(jobId, phase, diagnostics, timingMs) {
  return {
    job_id: jobId,
    ok: false,
    phase,
    refusal_class: null,
    refusal_feature: null,
    diagnostics,
    exit_code: null,
    stdout: Buffer.alloc(0),
    stderr: Buffer.alloc(0),
    files: [],
    timing_ms: Math.max(0, Math.round(timingMs)),
  };
}

function formatVirtualPath(fileName) {
  if (fileName.startsWith(PKG_ROOT)) return fileName.slice(PKG_ROOT.length);
  if (fileName.startsWith(RUNTIME_ROOT)) return `@faber/runtime/${fileName.slice(RUNTIME_ROOT.length)}`;
  return fileName;
}

function resolveRelativeVirtual(spec, containingFile, hasFile) {
  if (!containingFile.startsWith("faber:///")) {
    return null;
  }
  const baseUrl = new URL(spec, containingFile).href;
  const candidates = [baseUrl];
  if (baseUrl.endsWith(".js")) {
    const stem = baseUrl.slice(0, -3);
    candidates.push(`${stem}.ts`, `${stem}.d.ts`);
  } else if (baseUrl.endsWith(".mjs")) {
    const stem = baseUrl.slice(0, -4);
    candidates.push(`${stem}.mts`, `${stem}.d.mts`, `${stem}.ts`);
  } else if (baseUrl.endsWith(".cjs")) {
    const stem = baseUrl.slice(0, -4);
    candidates.push(`${stem}.cts`, `${stem}.d.cts`, `${stem}.ts`);
  } else if (!baseUrl.endsWith(".ts") && !baseUrl.endsWith(".mts") && !baseUrl.endsWith(".cts")) {
    candidates.push(`${baseUrl}.ts`, `${baseUrl}.d.ts`, `${baseUrl}/index.ts`, `${baseUrl}/index.d.ts`);
  }
  // Match `emitters-rs/ts/src/node_artifact.rs`: flat package fallback for `./foo`.
  if (spec.startsWith("./") && containingFile.startsWith(PKG_ROOT)) {
    let rel = spec.slice(2);
    if (rel.endsWith(".js")) rel = `${rel.slice(0, -3)}.ts`;
    else if (!rel.endsWith(".ts")) rel = `${rel}.ts`;
    candidates.push(PKG_ROOT + rel);
  }
  for (const url of candidates) {
    if (hasFile(url)) {
      return url;
    }
  }
  return null;
}

function createLanguageServiceChecker(ts, runtimeFiles) {
  const libDir = path.dirname(ts.getDefaultLibFilePath({ target: ts.ScriptTarget.ES2022 }));
  const libContents = new Map();
  const libSnapshots = new Map();
  const runtimeSnapshots = new Map();
  for (const [name, text] of runtimeFiles) {
    runtimeSnapshots.set(name, ts.ScriptSnapshot.fromString(text));
  }

  const envRootFiles = runtimeFiles.has(`${RUNTIME_ROOT}faber-env.d.ts`)
    ? [`${RUNTIME_ROOT}faber-env.d.ts`]
    : [];

  let projectVersion = 1;
  let nextFileVersion = 1;
  let activeCaseFiles = new Map();
  let activeCaseOrder = [];
  const caseVersions = new Map();

  const compilerOptions = {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    strict: true,
    skipLibCheck: true,
    noEmit: true,
    allowImportingTsExtensions: true,
    types: [],
  };

  const hasVirtualFile = (name) => activeCaseFiles.has(name) || runtimeFiles.has(name);

  const resolveModuleSpec = (spec, containingFile) => {
    if (spec === "@faber/runtime") {
      if (runtimeFiles.has(`${RUNTIME_ROOT}index.ts`)) return `${RUNTIME_ROOT}index.ts`;
      if (runtimeFiles.has(`${RUNTIME_ROOT}node.ts`)) return `${RUNTIME_ROOT}node.ts`;
      return null;
    }
    if (spec.startsWith("@faber/runtime/")) {
      const sub = spec.slice("@faber/runtime/".length);
      const exact = `${RUNTIME_ROOT}${sub}`;
      const candidates = [exact, `${exact}.ts`, `${exact}.d.ts`, `${exact}/index.ts`];
      if (sub.endsWith(".js")) {
        candidates.unshift(`${RUNTIME_ROOT}${sub.slice(0, -3)}.ts`);
      }
      for (const c of candidates) {
        if (runtimeFiles.has(c)) {
          return c;
        }
      }
      return null;
    }
    if (spec.startsWith("./") || spec.startsWith("../")) {
      return resolveRelativeVirtual(spec, containingFile, hasVirtualFile);
    }
    return null;
  };

  const readLibFile = (fileName) => {
    if (libContents.has(fileName)) {
      return libContents.get(fileName);
    }
    const base = path.basename(fileName);
    const full = path.isAbsolute(fileName) ? fileName : path.join(libDir, base);
    if (!full.startsWith(libDir + path.sep) && full !== libDir) {
      return undefined;
    }
    try {
      const text = fs.readFileSync(full, "utf8");
      libContents.set(fileName, text);
      libContents.set(full, text);
      return text;
    } catch {
      return undefined;
    }
  };

  const isExtension = (fileName) =>
    fileName.endsWith(".d.ts")
      ? ts.Extension.Dts
      : fileName.endsWith(".d.mts")
        ? ts.Extension.Dmts
        : fileName.endsWith(".d.cts")
          ? ts.Extension.Dcts
          : fileName.endsWith(".mts")
            ? ts.Extension.Mts
            : fileName.endsWith(".cts")
              ? ts.Extension.Cts
              : ts.Extension.Ts;

  const host = {
    getCompilationSettings: () => compilerOptions,
    getProjectVersion: () => String(projectVersion),
    getScriptFileNames: () => [...envRootFiles, ...activeCaseOrder],
    getScriptVersion: (fileName) => {
      if (activeCaseFiles.has(fileName)) {
        return String(caseVersions.get(fileName) ?? 1);
      }
      return "1";
    },
    getScriptSnapshot: (fileName) => {
      if (activeCaseFiles.has(fileName)) {
        return activeCaseFiles.get(fileName).snapshot;
      }
      if (runtimeSnapshots.has(fileName)) {
        return runtimeSnapshots.get(fileName);
      }
      if (libSnapshots.has(fileName)) {
        return libSnapshots.get(fileName);
      }
      const text = readLibFile(fileName);
      if (text !== undefined) {
        const snap = ts.ScriptSnapshot.fromString(text);
        libSnapshots.set(fileName, snap);
        return snap;
      }
      return undefined;
    },
    getCurrentDirectory: () => PKG_ROOT,
    getDefaultLibFileName: (options) => path.join(libDir, ts.getDefaultLibFileName(options)),
    fileExists: (fileName) => {
      if (hasVirtualFile(fileName)) return true;
      if (fileName.startsWith("faber:///")) return false;
      return readLibFile(fileName) !== undefined;
    },
    readFile: (fileName) => {
      if (activeCaseFiles.has(fileName)) return activeCaseFiles.get(fileName).text;
      if (runtimeFiles.has(fileName)) return runtimeFiles.get(fileName);
      if (fileName.startsWith("faber:///")) return undefined;
      return readLibFile(fileName);
    },
    getDirectories: () => [],
    resolveModuleNames: (moduleNames, containingFile) =>
      moduleNames.map((name) => {
        const resolved = resolveModuleSpec(name, containingFile);
        if (!resolved) return undefined;
        return {
          resolvedFileName: resolved,
          extension: isExtension(resolved),
          isExternalLibraryImport: resolved.startsWith(RUNTIME_ROOT),
        };
      }),
    resolveModuleNameLiterals: (moduleLiterals, containingFile) =>
      moduleLiterals.map((literal) => {
        const resolved = resolveModuleSpec(literal.text, containingFile);
        if (!resolved) return { resolvedModule: undefined };
        return {
          resolvedModule: {
            resolvedFileName: resolved,
            extension: isExtension(resolved),
            isExternalLibraryImport: resolved.startsWith(RUNTIME_ROOT),
          },
        };
      }),
  };

  const registry = ts.createDocumentRegistry();
  const service = ts.createLanguageService(host, registry);

  const formatDiagnostic = (diag) => {
    const msg = ts.flattenDiagnosticMessageText(diag.messageText, "\n");
    if (diag.file && typeof diag.start === "number") {
      const { line, character } = diag.file.getLineAndCharacterOfPosition(diag.start);
      return `${formatVirtualPath(diag.file.fileName)}(${line + 1},${character + 1}): error TS${diag.code}: ${msg}`;
    }
    return `error TS${diag.code}: ${msg}`;
  };

  return {
    mode: "typescript",
    toolchainId: `typescript-${ts.version}`,
    fileCount: runtimeFiles.size,
    stats: { jobs: 0, diagnostics: 0 },
    check(request) {
      const started = performance.now();
      const files = Array.isArray(request.files) ? request.files : [];
      if (files.length === 0) {
        return errorResponse(request.job_id, "check", "no TypeScript files in request", performance.now() - started);
      }

      const nextMap = new Map();
      const nextOrder = [];
      let entryUrl = null;
      try {
        const normalizedEntry = request.entry ? normalizeVirtualRel(request.entry) : null;
        for (const f of files) {
          const rel = normalizeVirtualRel(f.path);
          const url = PKG_ROOT + rel;
          const text = decodeContent(f.content);
          const ver = nextFileVersion++;
          caseVersions.set(url, ver);
          nextMap.set(url, { text, snapshot: ts.ScriptSnapshot.fromString(text) });
          nextOrder.push(url);
          if (normalizedEntry && rel === normalizedEntry) {
            entryUrl = url;
          }
        }
      } catch (err) {
        return errorResponse(request.job_id, "check", String(err.message ?? err), performance.now() - started);
      }

      if (entryUrl) {
        const rest = nextOrder.filter((u) => u !== entryUrl);
        nextOrder.length = 0;
        nextOrder.push(entryUrl, ...rest);
      }

      activeCaseFiles = nextMap;
      activeCaseOrder = nextOrder;
      projectVersion++;

      const diags = [];
      const tsFiles = nextOrder.filter(
        (u) => u.endsWith(".ts") || u.endsWith(".mts") || u.endsWith(".cts"),
      );
      if (tsFiles.length === 0) {
        return errorResponse(
          request.job_id,
          "check",
          "no .ts/.mts/.cts source files in request",
          performance.now() - started,
        );
      }
      for (const fileName of tsFiles) {
        for (const d of service.getSyntacticDiagnostics(fileName)) {
          diags.push(formatDiagnostic(d));
        }
        for (const d of service.getSemanticDiagnostics(fileName)) {
          diags.push(formatDiagnostic(d));
        }
      }

      this.stats.jobs++;
      this.stats.diagnostics += diags.length;
      const elapsed = performance.now() - started;
      if (diags.length === 0) {
        return okResponse(request.job_id, elapsed);
      }
      return errorResponse(request.job_id, "check", diags.join("\n"), elapsed);
    },
    dispose() {
      service.dispose();
    },
  };
}

function createStripTsFallbackChecker(runtimeFiles) {
  const stripFn = moduleApi.stripTypeScriptTypes;
  if (typeof stripFn !== "function") {
    throw new Error("neither `typescript` nor `node:module.stripTypeScriptTypes` is available");
  }
  return {
    mode: "node-strip-ts",
    toolchainId: "node-strip-ts",
    fileCount: runtimeFiles.size,
    stats: { jobs: 0, diagnostics: 0 },
    check(request) {
      const started = performance.now();
      const files = Array.isArray(request.files) ? request.files : [];
      if (files.length === 0) {
        return errorResponse(request.job_id, "check", "no TypeScript files in request", performance.now() - started);
      }
      const diags = [];
      for (const f of files) {
        let rel;
        try {
          rel = normalizeVirtualRel(f.path);
        } catch (err) {
          diags.push(String(err.message ?? err));
          continue;
        }
        if (!rel.endsWith(".ts") && !rel.endsWith(".mts") && !rel.endsWith(".cts")) {
          continue;
        }
        const source = decodeContent(f.content);
        try {
          stripFn(source, { mode: "transform", sourceUrl: PKG_ROOT + rel });
        } catch (err) {
          diags.push(`${rel}: ${err.message ?? String(err)}`);
        }
      }
      this.stats.jobs++;
      this.stats.diagnostics += diags.length;
      const elapsed = performance.now() - started;
      if (diags.length === 0) {
        return okResponse(request.job_id, elapsed);
      }
      return errorResponse(request.job_id, "check", diags.join("\n"), elapsed);
    },
    dispose() {},
  };
}

export function createTsChecker(opts = {}) {
  const runtimeDir = opts.runtimeDir ?? DEFAULT_RUNTIME_DIR;
  const runtimeFiles = loadRuntimeFiles(runtimeDir);
  const ts = tryLoadTypeScript(opts);
  if (ts) {
    return createLanguageServiceChecker(ts, runtimeFiles);
  }
  return createStripTsFallbackChecker(runtimeFiles);
}
