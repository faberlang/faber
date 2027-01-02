import http from "node:http";
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const INDEX_HTML_PATH = path.join(HERE, "index.html");

function parseArgs(argv) {
  const opts = {
    jobPath: null,
    chromePath: null,
    timeoutMs: 20000,
    allowUnavailable: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--job") {
      if (i + 1 >= argv.length) throw new Error("--job requires a value");
      opts.jobPath = argv[++i];
    } else if (arg.startsWith("--job=")) {
      opts.jobPath = arg.slice(6);
    } else if (arg === "--chrome") {
      if (i + 1 >= argv.length) throw new Error("--chrome requires a value");
      opts.chromePath = argv[++i];
    } else if (arg.startsWith("--chrome=")) {
      opts.chromePath = arg.slice(9);
    } else if (arg === "--timeout-ms") {
      if (i + 1 >= argv.length) throw new Error("--timeout-ms requires a value");
      const val = Number(argv[++i]);
      if (!Number.isInteger(val) || val <= 0) {
        throw new Error(`--timeout-ms must be a positive integer, got ${argv[i]}`);
      }
      opts.timeoutMs = val;
    } else if (arg.startsWith("--timeout-ms=")) {
      const raw = arg.slice(13);
      const val = Number(raw);
      if (!Number.isInteger(val) || val <= 0) {
        throw new Error(`--timeout-ms must be a positive integer, got ${raw}`);
      }
      opts.timeoutMs = val;
    } else if (arg === "--allow-unavailable") {
      opts.allowUnavailable = true;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }

  if (!opts.jobPath) {
    throw new Error("Missing required --job <job.json> argument");
  }
  return opts;
}

function isExecutableFile(candidate) {
  if (!candidate) return false;
  try {
    const st = fs.statSync(candidate);
    if (!st.isFile()) return false;
    fs.accessSync(candidate, fs.constants.X_OK);
    return true;
  } catch (_) {
    return false;
  }
}

function findInPath(binName) {
  const pathEnv = process.env.PATH || "";
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    const full = path.join(dir, binName);
    if (isExecutableFile(full)) return full;
  }
  return null;
}

function locateChrome(explicitChrome) {
  if (explicitChrome) {
    return isExecutableFile(explicitChrome) ? explicitChrome : null;
  }
  const envChrome = process.env.CHROME_BIN;
  if (envChrome) {
    return isExecutableFile(envChrome) ? envChrome : null;
  }

  const fixedCandidates =
    process.platform === "darwin"
      ? [
          "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
          "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
          "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
      : [
          "/usr/bin/google-chrome",
          "/usr/bin/google-chrome-stable",
          "/usr/bin/chromium",
          "/usr/bin/chromium-browser",
        ];

  for (const candidate of fixedCandidates) {
    if (isExecutableFile(candidate)) return candidate;
  }

  for (const name of ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"]) {
    const found = findInPath(name);
    if (found) return found;
  }

  return null;
}

function exitCodeForStatus(status, allowUnavailable) {
  if (status === "PASS") return 0;
  if (status === "UNAVAILABLE") return allowUnavailable ? 0 : 3;
  return 1;
}

async function runBrowserJob(opts, jobJsonText, indexHtmlText, chromeBin) {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "wgsl-webgpu-"));
  let settled = false;
  let server = null;
  let child = null;
  let timer = null;
  let earlyExitTimer = null;
  let stderrTail = "";

  const cleanup = async () => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (earlyExitTimer) {
      clearTimeout(earlyExitTimer);
      earlyExitTimer = null;
    }
    if (child && child.exitCode === null && child.signalCode === null) {
      try {
        child.kill("SIGTERM");
      } catch (_) {}
      await new Promise((resolve) => {
        const killTimeout = setTimeout(() => {
          try {
            if (child.exitCode === null && child.signalCode === null) {
              child.kill("SIGKILL");
            }
          } catch (_) {}
          resolve();
        }, 1000);
        child.once("exit", () => {
          clearTimeout(killTimeout);
          resolve();
        });
      });
    }
    if (server) {
      await new Promise((resolve) => {
        try {
          server.close(() => resolve());
        } catch (_) {
          resolve();
        }
      });
      server = null;
    }
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch (_) {}
  };

  return await new Promise((resolve) => {
    const finish = async (result) => {
      if (settled) return;
      settled = true;
      await cleanup();
      resolve(result);
    };

    server = http.createServer((req, res) => {
      const urlPath = (req.url || "/").split("?")[0];
      if (req.method === "GET" && (urlPath === "/" || urlPath === "/index.html")) {
        res.writeHead(200, {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
        });
        res.end(indexHtmlText);
        return;
      }
      if (req.method === "GET" && urlPath === "/job.json") {
        res.writeHead(200, {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
        });
        res.end(jobJsonText);
        return;
      }
      if (req.method === "GET" && urlPath === "/favicon.ico") {
        res.writeHead(204);
        res.end();
        return;
      }
      if (req.method === "POST" && urlPath === "/result") {
        const chunks = [];
        let total = 0;
        req.on("data", (chunk) => {
          total += chunk.length;
          if (total <= 16 * 1024 * 1024) {
            chunks.push(chunk);
          }
        });
        req.on("end", () => {
          const rawBody = Buffer.concat(chunks).toString("utf8");
          try {
            const parsed = JSON.parse(rawBody);
            res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
            res.end("{\"ok\":true}");
            void finish(parsed);
          } catch (err) {
            res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
            res.end("{\"ok\":false}");
            void finish({
              status: "FAIL",
              browser: null,
              adapter: null,
              entry: null,
              dispatch_workgroups: null,
              compilation_messages: [],
              validation_errors: [],
              buffers: {},
              error: `Invalid JSON posted to /result: ${err?.message || String(err)}`,
            });
          }
        });
        return;
      }
      res.writeHead(404);
      res.end("Not Found");
    });

    server.on("error", (err) => {
      void finish({
        status: "FAIL",
        browser: null,
        adapter: null,
        entry: null,
        dispatch_workgroups: null,
        compilation_messages: [],
        validation_errors: [],
        buffers: {},
        error: `Local HTTP server error: ${err?.message || String(err)}`,
      });
    });

    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      const targetUrl = `http://127.0.0.1:${port}/`;

      const chromeArgs = [
        "--headless=new",
        "--enable-unsafe-webgpu",
        ...(process.platform === "darwin" ? ["--use-angle=metal"] : []),
        "--enable-features=Vulkan,WebGPU",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-gpu-sandbox",
        "--disable-background-networking",
        "--disable-sync",
        "--metrics-recording-only",
        "--mute-audio",
        `--user-data-dir=${userDataDir}`,
        targetUrl,
      ];

      child = spawn(chromeBin, chromeArgs, {
        stdio: ["ignore", "ignore", "pipe"],
      });

      child.stderr.on("data", (chunk) => {
        stderrTail = (stderrTail + chunk.toString("utf8")).slice(-4096);
      });

      child.on("error", (err) => {
        void finish({
          status: "FAIL",
          browser: null,
          adapter: null,
          entry: null,
          dispatch_workgroups: null,
          compilation_messages: [],
          validation_errors: [],
          buffers: {},
          error: `Failed to spawn Chrome: ${err?.message || String(err)}`,
        });
      });

      child.on("exit", (code, signal) => {
        if (settled) return;
        earlyExitTimer = setTimeout(() => {
          if (settled) return;
          const tail = stderrTail.trim();
          void finish({
            status: "FAIL",
            browser: null,
            adapter: null,
            entry: null,
            dispatch_workgroups: null,
            compilation_messages: [],
            validation_errors: [],
            buffers: {},
            error: `Chrome exited prematurely (code=${code}, signal=${signal})${tail ? `: ${tail}` : ""}`,
          });
        }, 150);
      });

      timer = setTimeout(() => {
        void finish({
          status: "FAIL",
          browser: null,
          adapter: null,
          entry: null,
          dispatch_workgroups: null,
          compilation_messages: [],
          validation_errors: [],
          buffers: {},
          error: `Timed out waiting for WebGPU browser result after ${opts.timeoutMs}ms`,
        });
      }, opts.timeoutMs);
    });
  });
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    const payload = {
      status: "FAIL",
      browser: null,
      adapter: null,
      entry: null,
      dispatch_workgroups: null,
      compilation_messages: [],
      validation_errors: [],
      buffers: {},
      error: err?.message || String(err),
    };
    process.stdout.write(`${JSON.stringify(payload)}\n`);
    process.exit(1);
  }

  let jobJsonText;
  let indexHtmlText;
  try {
    jobJsonText = fs.readFileSync(opts.jobPath, "utf8");
    JSON.parse(jobJsonText);
    indexHtmlText = fs.readFileSync(INDEX_HTML_PATH, "utf8");
  } catch (err) {
    const payload = {
      status: "FAIL",
      browser: null,
      adapter: null,
      entry: null,
      dispatch_workgroups: null,
      compilation_messages: [],
      validation_errors: [],
      buffers: {},
      error: `Failed to read harness input: ${err?.message || String(err)}`,
    };
    process.stdout.write(`${JSON.stringify(payload)}\n`);
    process.exit(1);
  }

  const chromeBin = locateChrome(opts.chromePath);
  if (!chromeBin) {
    const payload = {
      status: "UNAVAILABLE",
      reason: opts.chromePath
        ? `Specified Chrome binary not executable: ${opts.chromePath}`
        : "No Chrome/Chromium binary found",
      browser: null,
      adapter: null,
      entry: null,
      dispatch_workgroups: null,
      compilation_messages: [],
      validation_errors: [],
      buffers: {},
      error: null,
    };
    process.stdout.write(`${JSON.stringify(payload)}\n`);
    process.exit(exitCodeForStatus("UNAVAILABLE", opts.allowUnavailable));
  }

  const result = await runBrowserJob(opts, jobJsonText, indexHtmlText, chromeBin);
  process.stdout.write(`${JSON.stringify(result)}\n`);
  process.exit(exitCodeForStatus(result?.status, opts.allowUnavailable));
}

void main();
