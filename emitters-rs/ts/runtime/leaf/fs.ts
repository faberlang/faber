/**
 * Filesystem and lexical path operations for the `solum:*` routes on Node.
 *
 * Port of `runtime/go/leaf_fs.go` and `runtime/go/leaf_fs_path.go` (themselves
 * the Go port of the shared Rust leaf, `crates/faber-leaf/src/fs.rs`) on the
 * `node:fs` synchronous APIs and `node:path`. Every route the Go files register
 * is served here: the async-named routes share their synchronous twin's body.
 *
 * A fault carries only the kind word and the path the Rust leaf names; an
 * argument fault carries an empty path. Platform text (Node's `err.message`)
 * never crosses: every host error goes through `faultFromNode`, which maps the
 * errno code to a kind word. Path-string routes follow Rust's `std::path` on
 * unix, not `node:path`, so `a//b` keeps its parent `a`, `a/b/` has the name
 * `b`, and `.bashrc` has no extension.
 */
// @ts-ignore TS5097: Node requires the source extension.
import { normalize } from "../exact.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { LeafFault, faultFromNode, invalidArgument, leafFault } from "./wire.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { leafInt, leafNoArgs, type LeafFamily } from "./index.ts";

/** The largest single `solum:partem` allocation (512 MiB), the Rust leaf's ceiling. */
const MAX_RANGE_READ_BYTES = 512 * 1024 * 1024;

/** The Node `node:fs` module; a host without it cannot serve this family. */
function fs(): any {
  const module = (globalThis as any).process?.getBuiltinModule?.("node:fs");
  if (module === undefined) {
    throw leafFault("Unavailable");
  }
  return module;
}

/** The Node `node:crypto` module, used by `solum:digere`. */
function crypto(): any {
  const module = (globalThis as any).process?.getBuiltinModule?.("node:crypto");
  if (module === undefined) {
    throw leafFault("Unavailable");
  }
  return module;
}

/** The Node process object (cwd, pid, env). */
function host(): any {
  return (globalThis as any).process;
}

/** Route table for this family. */
export const fsRoutes: LeafFamily = {
  "solum:lege": { reply: true, run: (args) => readText(args) },
  "solum:hauri": { reply: true, run: (args) => readBytes(args) },
  "solum:hauriet": { reply: true, run: (args) => readBytes(args) },
  "solum:digere": { reply: true, run: (args) => digest(args) },
  "solum:partem": { reply: true, run: (args) => readRange(args) },
  "solum:inveni": { reply: true, run: (args) => find(args) },
  "solum:carpe": { reply: true, run: (args) => readLines(args) },
  "solum:carpiet": { reply: true, run: (args) => readLines(args) },
  "solum:scribe": { reply: false, run: (args) => writeText(args) },
  "solum:scribet": { reply: false, run: (args) => writeText(args) },
  "solum:funde": { reply: false, run: (args) => writeBytes(args) },
  "solum:conde": { reply: false, run: (args) => writeDurably(args) },
  "solum:appone": { reply: false, run: (args) => appendText(args) },
  "solum:apponet": { reply: false, run: (args) => {
    if (args[1] instanceof Uint8Array || Array.isArray(args[1])) throw leafFault("Unavailable");
    return appendText(args);
  } },
  "solum:exstat": { reply: true, run: (args) => exists(args) },
  "solum:exstabit": { reply: true, run: (args) => exists(args) },
  "solum:directoriumne": { reply: true, run: (args) => isDirectory(args) },
  "solum:regularene": { reply: true, run: (args) => isRegular(args) },
  "solum:legibilene": { reply: true, run: (args) => isReadable(args) },
  "solum:vinculumne": { reply: true, run: (args) => isSymlink(args) },
  "solum:mensura": { reply: true, run: (args) => byteLength(args) },
  "solum:modus": { reply: true, run: (args) => mode(args) },
  "solum:status": { reply: true, run: (args) => status(args) },
  "solum:status_async": { reply: true, run: (args) => status(args) },
  "solum:sequere": { reply: true, run: (args) => readLink(args) },
  "solum:sequetur": { reply: true, run: (args) => readLink(args) },
  "solum:vincula": { reply: false, run: (args) => createLink(args) },
  "solum:dele": { reply: false, run: (args) => remove(args) },
  "solum:delet": { reply: false, run: (args) => remove(args) },
  "solum:copy": { reply: false, run: (args) => copy(args) },
  "solum:copy_async": { reply: false, run: (args) => copy(args) },
  "solum:renomina": { reply: false, run: (args) => rename(args) },
  "solum:renominabit": { reply: false, run: (args) => rename(args) },
  "solum:tange": { reply: false, run: (args) => touch(args) },
  "solum:tanget": { reply: false, run: (args) => touch(args) },
  "solum:modum": { reply: false, run: (args) => setMode(args) },
  "solum:crea": { reply: false, run: (args) => createDir(args) },
  "solum:creabit": { reply: false, run: (args) => createDir(args) },
  "solum:enumera": { reply: true, run: (args) => listDir(args) },
  "solum:enumerabit": { reply: true, run: (args) => listDir(args) },
  "solum:amputa": { reply: false, run: (args) => removeTree(args) },
  "solum:amputabit": { reply: false, run: (args) => removeTree(args) },
  "solum:iunge": { reply: true, run: (args) => join(args) },
  "solum:parens": { reply: true, run: (args) => parentRoute(args) },
  "solum:nomen": { reply: true, run: (args) => nameRoute(args) },
  "solum:suffixum": { reply: true, run: (args) => extensionRoute(args) },
  "solum:absolve": { reply: true, run: (args) => resolve(args) },
  "solum:domus": { reply: true, run: (args) => home(args) },
  "solum:temporarium": { reply: true, run: (args) => tempDir(args) },
};

// ---- argument readers ----

/** Read position `index` as text; anything else is an argument fault. */
function textArg(args: unknown[], index: number): string {
  if (index < 0 || index >= args.length) {
    throw invalidArgument(`leaf argument ${index} must be text`);
  }
  const value = args[index];
  if (typeof value === "string") {
    return value;
  }
  throw invalidArgument(`leaf argument ${index} must be text`);
}

/** Read a byte payload: `Uint8Array`, or a list of integers in 0..=255. */
function dataArg(args: unknown[], index: number): Uint8Array {
  if (index < 0 || index >= args.length) {
    throw invalidArgument(`leaf argument ${index} must be bytes`);
  }
  const value = args[index];
  if (value instanceof Uint8Array) {
    return value;
  }
  if (Array.isArray(value)) {
    const data = new Uint8Array(value.length);
    for (let i = 0; i < value.length; i += 1) {
      const item = leafInt(value, i);
      if (item < 0n || item > 255n) {
        throw invalidArgument("byte out of range");
      }
      data[i] = Number(item);
    }
    return data;
  }
  throw invalidArgument(`leaf argument ${index} must be bytes`);
}

/** UTF-8 decode, `Io` when the bytes are not valid UTF-8 (Rust's read_to_string). */
function decodeUtf8(data: Uint8Array, path: string): string {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(data);
  } catch {
    throw leafFault("Io", path);
  }
}

/** The Go twin of `to_string_lossy`: an unpaired surrogate becomes U+FFFD. */
function lossy(text: string): string {
  return new TextDecoder("utf-8", { fatal: false }).decode(
    new TextEncoder().encode(text),
  );
}

/** Fault `IsADirectory` when `path` (symlinks followed) names a directory. */
function refuseDirectory(path: string): void {
  try {
    if (fs().statSync(path).isDirectory()) {
      throw leafFault("IsADirectory", path);
    }
  } catch (err) {
    if (err instanceof LeafFault) {
      throw err;
    }
  }
}

/** Read a whole file as UTF-8 text; invalid UTF-8 is an `Io` fault. */
function readTextFile(path: string): string {
  refuseDirectory(path);
  let data: Uint8Array;
  try {
    data = fs().readFileSync(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return decodeUtf8(data, path);
}

// ---- reads ----

/** `solum:lege`: the whole file as text. */
function readText(args: unknown[]): unknown {
  return readTextFile(textArg(args, 0));
}

/** `solum:hauri`: the whole file as bytes, with an optional byte ceiling. */
function readBytes(args: unknown[]): unknown {
  const path = textArg(args, 0);
  refuseDirectory(path);
  if (args.length > 1) {
    const ceiling = leafInt(args, 1);
    if (ceiling < 0n) {
      throw invalidArgument("ceiling must be non-negative");
    }
    let info: any;
    try {
      info = fs().statSync(path);
    } catch (err) {
      throw faultFromNode(err, path);
    }
    if (BigInt(info.size) > ceiling) {
      throw invalidArgument("file exceeds the requested ceiling");
    }
  }
  try {
    return new Uint8Array(fs().readFileSync(path));
  } catch (err) {
    throw faultFromNode(err, path);
  }
}

/** `solum:digere`: the SHA-256 of the file as lowercase hex. */
function digest(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let data: Uint8Array;
  try {
    data = fs().readFileSync(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return crypto().createHash("sha256").update(data).digest("hex");
}

/**
 * Read up to `length` bytes at `offset`. A range past the end is short or
 * empty, not a fault.
 */
function rangeBytes(path: string, offset: bigint, length: bigint): Uint8Array {
  if (
    offset < 0n ||
    length < 0n ||
    length > BigInt(MAX_RANGE_READ_BYTES)
  ) {
    throw invalidArgument("range out of bounds");
  }
  let fd: number;
  try {
    fd = fs().openSync(path, "r");
  } catch (err) {
    throw faultFromNode(err, path);
  }
  try {
    let wanted = Number(length);
    let info: any;
    try {
      info = fs().fstatSync(fd);
    } catch {
      info = undefined;
    }
    if (info !== undefined) {
      if (info.isDirectory()) {
        throw leafFault("IsADirectory", path);
      }
      if (info.isFile()) {
        const remaining = Math.max(0, Number(info.size) - Number(offset));
        wanted = Math.min(wanted, remaining);
      }
    }
    const buffer = new Uint8Array(wanted);
    let filled = 0;
    while (filled < buffer.length) {
      let n: number;
      try {
        n = fs().readSync(
          fd,
          buffer,
          filled,
          buffer.length - filled,
          Number(offset) + filled,
        );
      } catch (err) {
        throw faultFromNode(err, path);
      }
      if (n <= 0) {
        break;
      }
      filled += n;
    }
    return buffer.subarray(0, filled);
  } finally {
    try {
      fs().closeSync(fd);
    } catch {
      // The read outcome is the one that matters.
    }
  }
}

/** `solum:partem`: `(path, offset, length)` to bytes. */
function readRange(args: unknown[]): unknown {
  const path = textArg(args, 0);
  const offset = leafInt(args, 1);
  const length = leafInt(args, 2);
  return rangeBytes(path, offset, length);
}

/** First index of `needle` in `haystack`, or -1. */
function indexOfBytes(haystack: Uint8Array, needle: Uint8Array): number {
  if (needle.length === 0) {
    return 0;
  }
  const last = haystack.length - needle.length;
  for (let i = 0; i <= last; i += 1) {
    let match = true;
    for (let j = 0; j < needle.length; j += 1) {
      if (haystack[i + j] !== needle[j]) {
        match = false;
        break;
      }
    }
    if (match) {
      return i;
    }
  }
  return -1;
}

/** `solum:inveni`: absolute offset of the first match in the range, or -1. */
function find(args: unknown[]): unknown {
  const path = textArg(args, 0);
  const pattern = textArg(args, 1);
  const offset = leafInt(args, 2);
  const length = leafInt(args, 3);
  const window = rangeBytes(path, offset, length);
  if (pattern === "") {
    return normalize(offset);
  }
  const position = indexOfBytes(window, new TextEncoder().encode(pattern));
  if (position < 0) {
    return normalize(-1n);
  }
  return normalize(offset + BigInt(position));
}

/** Split like Rust's `str::lines`: a line ends at "\n", an optional "\r" before it. */
function splitLines(text: string): string[] {
  const lines: string[] = [];
  let rest = text;
  while (rest.length > 0) {
    const end = rest.indexOf("\n");
    if (end < 0) {
      lines.push(rest);
      break;
    }
    let line = rest.slice(0, end);
    if (line.endsWith("\r")) {
      line = line.slice(0, -1);
    }
    lines.push(line);
    rest = rest.slice(end + 1);
  }
  return lines;
}

/** `solum:carpe`: the file's lines. */
function readLines(args: unknown[]): unknown {
  return splitLines(readTextFile(textArg(args, 0)));
}

// ---- writes ----

/** `solum:scribe`: `(path, data)` creates or truncates. */
function writeText(args: unknown[]): unknown {
  const path = textArg(args, 0);
  const data = textArg(args, 1);
  try {
    fs().writeFileSync(path, data);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return undefined;
}

/** `solum:funde`: `(path, bytes)` creates or truncates. */
function writeBytes(args: unknown[]): unknown {
  const path = textArg(args, 0);
  const data = dataArg(args, 1);
  try {
    fs().writeFileSync(path, data);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return undefined;
}

/** One same-instant durable write's temporary name, distinct per call. */
let tempSerial = 0n;

/**
 * The durable whole-file replace: stage a hidden sibling temporary, flush it,
 * rename it over the target, flush the directory entry. The temporary lives in
 * the target's directory so the rename stays on one filesystem. A failure
 * before the rename leaves the previous complete file and removes the
 * temporary.
 */
function replaceDurably(target: string, data: Uint8Array): void {
  const parentPath = pathParent(target);
  let parent = parentPath.parent;
  if (!parentPath.has || parent === "") {
    parent = ".";
  }
  const name = fileName(target);
  if (name === "") {
    throw invalidArgument("durable write needs a file name");
  }
  tempSerial += 1n;
  const temp = push(
    parent,
    "." +
      lossy(name) +
      ".faber-conde-" +
      String(host()?.pid ?? 0) +
      "-" +
      String(Date.now()) +
      "-" +
      String(tempSerial),
  );
  let directory: number;
  try {
    directory = fs().openSync(parent, "r");
  } catch (err) {
    throw faultFromNode(err, target);
  }
  const stage = (): void => {
    const file = fs().openSync(temp, "w", 0o666);
    try {
      fs().writeSync(file, data);
      fs().fsyncSync(file);
    } finally {
      fs().closeSync(file);
    }
    fs().renameSync(temp, target);
    fs().fsyncSync(directory);
  };
  try {
    stage();
  } catch (err) {
    try {
      fs().unlinkSync(temp);
    } catch {
      // Best effort: the staging fault is the outcome that matters.
    }
    throw faultFromNode(err, target);
  } finally {
    try {
      fs().closeSync(directory);
    } catch {
      // The write outcome is the one that matters.
    }
  }
}

/** `solum:conde`: `(path, text-or-bytes)` replaces the file atomically. */
function writeDurably(args: unknown[]): unknown {
  const path = textArg(args, 0);
  if (args.length < 2) {
    throw invalidArgument("durable write needs data");
  }
  const data =
    typeof args[1] === "string"
      ? new TextEncoder().encode(args[1])
      : dataArg(args, 1);
  replaceDurably(path, data);
  return undefined;
}

/** `solum:appone`: `(path, data)` appends, creating the file. */
function appendText(args: unknown[]): unknown {
  const path = textArg(args, 0);
  const data = textArg(args, 1);
  let fd: number;
  try {
    fd = fs().openSync(path, "a", 0o666);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  try {
    fs().writeSync(fd, data);
  } catch (err) {
    try {
      fs().closeSync(fd);
    } catch {
      // The write fault is the outcome that matters.
    }
    throw faultFromNode(err, path);
  }
  try {
    fs().closeSync(fd);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return undefined;
}

// ---- queries ----

/** One boolean predicate over a followed-symlink stat; a stat failure is false. */
function query(args: unknown[], test: (info: any) => boolean): unknown {
  const path = textArg(args, 0);
  try {
    return test(fs().statSync(path));
  } catch {
    return false;
  }
}

/** `solum:exstat`: whether the path exists (symlinks followed). */
function exists(args: unknown[]): unknown {
  return query(args, () => true);
}

/** `solum:directoriumne`: the path is a directory. */
function isDirectory(args: unknown[]): unknown {
  return query(args, (info) => info.isDirectory());
}

/** `solum:regularene`: the path is a regular file. */
function isRegular(args: unknown[]): unknown {
  return query(args, (info) => info.isFile());
}

/** `solum:legibilene`: a regular file the process can open for reading. */
function isReadable(args: unknown[]): unknown {
  const path = textArg(args, 0);
  try {
    if (!fs().statSync(path).isFile()) {
      return false;
    }
  } catch {
    return false;
  }
  let fd: number;
  try {
    fd = fs().openSync(path, "r");
  } catch {
    return false;
  }
  try {
    fs().closeSync(fd);
  } catch {
    return false;
  }
  return true;
}

/** `solum:vinculumne`: the path itself is a symlink. */
function isSymlink(args: unknown[]): unknown {
  const path = textArg(args, 0);
  try {
    return fs().lstatSync(path).isSymbolicLink();
  } catch {
    return false;
  }
}

/** `solum:mensura`: the file size (symlinks followed). */
function byteLength(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let info: any;
  try {
    info = fs().statSync(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return normalize(BigInt(info.size));
}

/** The permission bits (07777) of one stat result. */
function modeBits(info: any): number {
  return Number(info.mode) & 0o7777;
}

/** `solum:modus`: the permission bits (symlinks followed). */
function mode(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let info: any;
  try {
    info = fs().statSync(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return normalize(BigInt(modeBits(info)));
}

/** `solum:status`: the tabula Norma turns into a FileStatus (the path itself, not a target). */
function status(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let info: any;
  try {
    info = fs().lstatSync(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  const mtime = Number(info.mtimeMs);
  const modified = Number.isFinite(mtime) && mtime >= 0 ? Math.floor(mtime) : 0;
  return {
    mode: normalize(BigInt(modeBits(info))),
    link_count: normalize(BigInt(info.nlink ?? 1)),
    owner: normalize(BigInt(info.uid ?? 0)),
    group: normalize(BigInt(info.gid ?? 0)),
    byte_length: normalize(BigInt(info.size)),
    modified: normalize(BigInt(modified)),
    is_directory: info.isDirectory(),
    is_symlink: info.isSymbolicLink(),
  };
}

// ---- links, delete, copy, rename, touch, mode ----

/** `solum:sequere`: the target a symlink names. */
function readLink(args: unknown[]): unknown {
  const path = textArg(args, 0);
  try {
    return lossy(fs().readlinkSync(path));
  } catch (err) {
    throw faultFromNode(err, path);
  }
}

/** `solum:vincula`: `(source, destination)` makes `destination` a symlink to `source`. */
function createLink(args: unknown[]): unknown {
  const source = textArg(args, 0);
  const destination = textArg(args, 1);
  try {
    fs().symlinkSync(source, destination);
  } catch (err) {
    throw faultFromNode(err, destination);
  }
  return undefined;
}

/** `solum:dele`: remove one non-directory entry. A directory is IsADirectory. */
function remove(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let info: any;
  try {
    info = fs().lstatSync(path);
  } catch {
    // Let unlink report the fault so the errno mapping stays in one place.
    info = undefined;
  }
  if (info !== undefined && info.isDirectory()) {
    throw leafFault("IsADirectory", path);
  }
  try {
    fs().unlinkSync(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return undefined;
}

/** `solum:copy`: `(source, destination)` copies one regular file's bytes and mode. */
function copy(args: unknown[]): unknown {
  const source = textArg(args, 0);
  const destination = textArg(args, 1);
  let info: any;
  try {
    info = fs().statSync(source);
  } catch (err) {
    throw faultFromNode(err, source);
  }
  if (!info.isFile()) {
    throw leafFault("InvalidArgument", source);
  }
  let data: Uint8Array;
  try {
    data = new Uint8Array(fs().readFileSync(source));
  } catch (err) {
    throw faultFromNode(err, source);
  }
  const bits = modeBits(info);
  let writer: number;
  try {
    writer = fs().openSync(destination, "w", bits & 0o777);
  } catch (err) {
    throw faultFromNode(err, source);
  }
  try {
    fs().fchmodSync(writer, bits);
    fs().writeSync(writer, data);
  } catch (err) {
    throw faultFromNode(err, source);
  } finally {
    try {
      fs().closeSync(writer);
    } catch (err) {
      throw faultFromNode(err, source);
    }
  }
  return undefined;
}

/** `solum:renomina`: `(source, destination)`. A fault carries the source. */
function rename(args: unknown[]): unknown {
  const source = textArg(args, 0);
  const destination = textArg(args, 1);
  try {
    fs().renameSync(source, destination);
  } catch (err) {
    throw faultFromNode(err, source);
  }
  return undefined;
}

/** `solum:tange`: advance an existing path's mtime, or create an empty file. */
function touch(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let exists = false;
  try {
    fs().statSync(path);
    exists = true;
  } catch {
    exists = false;
  }
  if (exists) {
    try {
      const now = Date.now() / 1000;
      fs().utimesSync(path, now, now);
    } catch (err) {
      throw faultFromNode(err, path);
    }
    return undefined;
  }
  try {
    fs().writeFileSync(path, new Uint8Array(0));
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return undefined;
}

/** `solum:modum`: `(path, mode)` sets the raw mode bits; above 2^32-1 is InvalidArgument. */
function setMode(args: unknown[]): unknown {
  const path = textArg(args, 0);
  const mode = leafInt(args, 1);
  if (mode < 0n || mode > 0xffff_ffffn) {
    throw invalidArgument("mode out of range");
  }
  try {
    fs().chmodSync(path, Number(mode));
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return undefined;
}

// ---- directories ----

/** `create_dir_all`: empty is done, an existing directory is done, a missing parent is first. */
function mkdirAll(path: string): void {
  if (path === "") {
    return;
  }
  try {
    fs().mkdirSync(path, 0o777);
    return;
  } catch (err) {
    if ((err as any)?.code !== "ENOENT") {
      if (isDir(path)) {
        return;
      }
      throw err;
    }
  }
  const parent = pathParent(path);
  if (!parent.has) {
    throw leafFault("Io", path);
  }
  mkdirAll(parent.parent);
  try {
    fs().mkdirSync(path, 0o777);
  } catch (err) {
    if (!isDir(path)) {
      throw err;
    }
  }
}

/** Whether `path` (symlinks followed) is a directory. */
function isDir(path: string): boolean {
  try {
    return fs().statSync(path).isDirectory();
  } catch {
    return false;
  }
}

/** `solum:crea`: create a directory and its missing parents. */
function createDir(args: unknown[]): unknown {
  const path = textArg(args, 0);
  try {
    mkdirAll(path);
  } catch (err) {
    if (err instanceof LeafFault) {
      throw err;
    }
    throw faultFromNode(err, path);
  }
  return undefined;
}

/** `solum:enumera`: the entry names of a directory. A non-directory is NotADirectory. */
function listDir(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let names: string[];
  try {
    names = fs().readdirSync(path);
  } catch (err) {
    try {
      if (!fs().statSync(path).isDirectory()) {
        throw leafFault("NotADirectory", path);
      }
    } catch (statErr) {
      if (statErr instanceof LeafFault) {
        throw statErr;
      }
    }
    throw faultFromNode(err, path);
  }
  return names.map((name) => lossy(name));
}

/** `solum:amputa`: remove a directory and everything under it. */
function removeTree(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let info: any;
  try {
    info = fs().lstatSync(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  try {
    if (info.isSymbolicLink()) {
      fs().unlinkSync(path);
    } else if (!info.isDirectory()) {
      throw leafFault("NotADirectory", path);
    } else {
      fs().rmSync(path, { recursive: true, force: true });
    }
  } catch (err) {
    if (err instanceof LeafFault) {
      throw err;
    }
    throw faultFromNode(err, path);
  }
  return undefined;
}

// ---- path strings (Rust std::path semantics, unix) ----

const ROOT = 0;
const CUR_DIR = 1;
const PARENT_DIR = 2;
const NORMAL = 3;

type Component = { kind: number; start: number; end: number };

/** Split a path the way Rust's `Path::components` does. */
function components(path: string): Component[] {
  const out: Component[] = [];
  let i = 0;
  const rooted = path.startsWith("/");
  if (rooted) {
    out.push({ kind: ROOT, start: 0, end: 1 });
    i = 1;
  }
  while (i < path.length) {
    if (path[i] === "/") {
      i += 1;
      continue;
    }
    let j = i;
    while (j < path.length && path[j] !== "/") {
      j += 1;
    }
    const text = path.slice(i, j);
    if (text === ".") {
      if (i === 0 && !rooted) {
        out.push({ kind: CUR_DIR, start: i, end: j });
      }
    } else if (text === "..") {
      out.push({ kind: PARENT_DIR, start: i, end: j });
    } else {
      out.push({ kind: NORMAL, start: i, end: j });
    }
    i = j;
  }
  return out;
}

/** `Path::parent`: the path minus its last component, or no parent. */
function pathParent(path: string): { parent: string; has: boolean } {
  const comps = components(path);
  if (comps.length === 0 || comps[comps.length - 1].kind === ROOT) {
    return { parent: "", has: false };
  }
  if (comps.length === 1) {
    return { parent: "", has: true };
  }
  return { parent: path.slice(0, comps[comps.length - 2].end), has: true };
}

/** `Path::file_name`: the last component when it is a normal name. */
function fileName(path: string): string {
  const comps = components(path);
  if (comps.length === 0) {
    return "";
  }
  const last = comps[comps.length - 1];
  if (last.kind !== NORMAL) {
    return "";
  }
  return path.slice(last.start, last.end);
}

/** `Path::extension`: the text after the last dot of the file name. */
function extension(path: string): { ext: string; ok: boolean } {
  const name = fileName(path);
  const dot = name.lastIndexOf(".");
  if (name === ".." || dot <= 0) {
    return { ext: "", ok: false };
  }
  return { ext: name.slice(dot + 1), ok: true };
}

/** `PathBuf::push`: an absolute part replaces, any other part is appended. */
function push(base: string, part: string): string {
  if (part.startsWith("/")) {
    return part;
  }
  let out = base;
  if (out !== "" && !out.endsWith("/")) {
    out += "/";
  }
  return out + part;
}

/** Read the `solum:iunge` argument: one string list, or flattened strings. */
function joinParts(args: unknown[]): string[] {
  if (args.length === 0) {
    throw invalidArgument("join needs path segments");
  }
  let parts = args;
  if (args.length === 1 && Array.isArray(args[0])) {
    parts = args[0];
  }
  return parts.map((arg, index) => {
    if (typeof arg !== "string") {
      throw invalidArgument(`path segment ${index} must be text`);
    }
    return arg;
  });
}

/** `solum:iunge`: join path segments. */
function join(args: unknown[]): unknown {
  let path = "";
  for (const part of joinParts(args)) {
    path = push(path, part);
  }
  return lossy(path);
}

/** `solum:parens`: the parent path, "" when none. */
function parentRoute(args: unknown[]): unknown {
  return lossy(pathParent(textArg(args, 0)).parent);
}

/** `solum:nomen`: the final segment, "" when none. */
function nameRoute(args: unknown[]): unknown {
  return lossy(fileName(textArg(args, 0)));
}

/** `solum:suffixum`: the extension with its leading dot, "" when none. */
function extensionRoute(args: unknown[]): unknown {
  const suffix = extension(textArg(args, 0));
  return suffix.ok ? lossy("." + suffix.ext) : "";
}

/** `solum:absolve`: the canonical path, else an absolute path as-is. */
function resolve(args: unknown[]): unknown {
  const path = textArg(args, 0);
  let absolute = path;
  let cwd: string | undefined;
  try {
    cwd = host()?.cwd?.();
  } catch {
    cwd = undefined;
  }
  if (!path.startsWith("/") && cwd !== undefined) {
    absolute = push(cwd, path);
  }
  if (path !== "") {
    try {
      return lossy(fs().realpathSync(absolute));
    } catch {
      // A path that cannot be canonicalised (it does not exist yet) stays as-is.
    }
  }
  return lossy(absolute);
}

/** `solum:domus`: $HOME, "/" when unset or not valid text. */
function home(args: unknown[]): unknown {
  leafNoArgs(args);
  let value: unknown;
  try {
    value = host()?.env?.HOME;
  } catch {
    value = undefined;
  }
  if (typeof value === "string" && value === lossy(value)) {
    return value;
  }
  return "/";
}

/** `solum:temporarium`: the canonical temporary directory without a trailing separator. */
function tempDir(args: unknown[]): unknown {
  leafNoArgs(args);
  let path: string;
  try {
    path = fs().realpathSync(host()?.env?.TMPDIR ?? "/tmp");
  } catch {
    path = host()?.env?.TMPDIR ?? "/tmp";
  }
  if (!pathParent(path).has) {
    return lossy(path);
  }
  return lossy(path.replace(/\/+$/, ""));
}
