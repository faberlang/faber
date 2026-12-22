// Run: node --test runtime/typescript/leaf/fs.test.ts   (Node 24+ strips types)
//
// Every `solum:*` route the Go bridge registers (`runtime/go/leaf_fs.go` and
// `leaf_fs_path.go`) has a handler here, and the Rust leaf's identity rules
// hold: a fault carries exactly a kind word and a path, never Node's message,
// and path strings follow `std::path` rather than `node:path`.
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { routeHandler } from "./index.ts";
import { LeafFault } from "./wire.ts";

type Fault = { kind: string; path: string };
type Outcome = { ok: true; value: unknown } | { ok: false; error: Fault };

function serve(route: string, opener?: unknown): Outcome {
  const handler = routeHandler(route);
  assert.ok(handler !== undefined, `${route} must have a handler`);
  return handler.run(opener) as Outcome;
}

function value(route: string, opener?: unknown): any {
  const outcome = serve(route, opener);
  assert.ok(outcome.ok, `${route} faulted: ${JSON.stringify(outcome)}`);
  return outcome.value;
}

function fault(route: string, opener?: unknown): Fault {
  const error = rawFault(route, opener);
  // The kind word is the whole message: Node's platform text never crosses.
  assert.equal(error.message, error.kind);
  return { kind: error.kind, path: error.path };
}

/** The unwrapped fault, so a test can assert the two-fact wire form. */
function rawFault(route: string, opener?: unknown): LeafFault {
  const outcome = serve(route, opener);
  assert.equal(outcome.ok, false, `${route} must fault`);
  const error = (outcome as { ok: false; error: unknown }).error;
  assert.ok(error instanceof LeafFault, `${route} must fault with a LeafFault`);
  return error;
}

/** A fresh temporary directory for one test. */
function tempDir(): string {
  return mkdtempSync(join(tmpdir(), "faber-leaf-fs-"));
}

const ALL_ROUTES = [
  "solum:lege",
  "solum:hauri",
  "solum:hauriet",
  "solum:digere",
  "solum:partem",
  "solum:inveni",
  "solum:carpe",
  "solum:carpiet",
  "solum:scribe",
  "solum:scribet",
  "solum:funde",
  "solum:conde",
  "solum:appone",
  "solum:apponet",
  "solum:exstat",
  "solum:exstabit",
  "solum:directoriumne",
  "solum:regularene",
  "solum:legibilene",
  "solum:vinculumne",
  "solum:mensura",
  "solum:modus",
  "solum:status",
  "solum:status_async",
  "solum:sequere",
  "solum:sequetur",
  "solum:vincula",
  "solum:dele",
  "solum:delet",
  "solum:copy",
  "solum:copy_async",
  "solum:renomina",
  "solum:renominabit",
  "solum:tange",
  "solum:tanget",
  "solum:modum",
  "solum:crea",
  "solum:creabit",
  "solum:enumera",
  "solum:enumerabit",
  "solum:amputa",
  "solum:amputabit",
  "solum:iunge",
  "solum:parens",
  "solum:nomen",
  "solum:suffixum",
  "solum:absolve",
  "solum:domus",
  "solum:temporarium",
];

test("every route the Go bridge registers is served", () => {
  assert.equal(ALL_ROUTES.length, 49);
  for (const route of ALL_ROUTES) {
    assert.ok(routeHandler(route) !== undefined, `${route} is not served`);
  }
  assert.equal(routeHandler("solum:nope"), undefined);
});

test("a missing file faults with exactly NotFound and the path", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "absent.txt");
    for (const route of ["solum:lege", "solum:hauri", "solum:mensura"]) {
      const error = rawFault(route, path);
      // Exactly the two facts the wire carries: kind word and path.
      assert.deepEqual(error.facts(), ["NotFound", path]);
      assert.equal(error.message, "NotFound");
      assert.ok(!String(error.stack).includes("ENOENT"));
      assert.ok(!String(error.stack).includes("no such file"));
      assert.deepEqual(fault(route, path), { kind: "NotFound", path });
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a directory where a file is expected faults IsADirectory", () => {
  const dir = tempDir();
  try {
    assert.deepEqual(rawFault("solum:lege", dir).facts(), ["IsADirectory", dir]);
    assert.deepEqual(fault("solum:lege", dir), { kind: "IsADirectory", path: dir });
    assert.deepEqual(fault("solum:hauri", dir), { kind: "IsADirectory", path: dir });
    assert.deepEqual(fault("solum:partem", [dir, 0, 1]), {
      kind: "IsADirectory",
      path: dir,
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a file where a directory is expected faults NotADirectory", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "file.txt");
    writeFileSync(path, "x");
    assert.deepEqual(rawFault("solum:enumera", path).facts(), [
      "NotADirectory",
      path,
    ]);
    assert.deepEqual(fault("solum:enumera", path), {
      kind: "NotADirectory",
      path,
    });
    assert.deepEqual(fault("solum:amputa", path), {
      kind: "NotADirectory",
      path,
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("read and write text round-trips, and append concatenates", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "text.txt");
    assert.equal(value("solum:scribe", [path, "alpha\nbeta\n"]), undefined);
    assert.equal(value("solum:lege", path), "alpha\nbeta\n");
    assert.equal(value("solum:mensura", path), 11);
    assert.deepEqual(Array.from(value("solum:hauri", path)), [
      0x61, 0x6c, 0x70, 0x68, 0x61, 0x0a, 0x62, 0x65, 0x74, 0x61, 0x0a,
    ]);
    assert.deepEqual(value("solum:carpe", path), ["alpha", "beta"]);
    assert.deepEqual(value("solum:carpiet", path), ["alpha", "beta"]);

    const appended = join(dir, "append.txt");
    value("solum:scribe", [appended, "one"]);
    value("solum:appone", [appended, "two"]);
    value("solum:apponet", [appended, "three"]);
    assert.equal(value("solum:lege", appended), "onetwothree");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("text writes refuse invalid UTF-8 on read", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "raw.bin");
    value("solum:funde", [path, new Uint8Array([0xff, 0xfe])]);
    assert.deepEqual(Array.from(value("solum:hauri", path)), [0xff, 0xfe]);
    assert.deepEqual(fault("solum:lege", path), { kind: "Io", path });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("byte writes and ranged reads follow the Rust leaf", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "digits.txt");
    value("solum:scribe", [path, "0123456789"]);
    assert.deepEqual(Array.from(value("solum:partem", [path, 2, 3])), [0x32, 0x33, 0x34]);
    assert.deepEqual(Array.from(value("solum:partem", [path, 8, 100])), [0x38, 0x39]);
    assert.deepEqual(Array.from(value("solum:partem", [path, 40, 4])), []);
    assert.equal(value("solum:inveni", [path, "234", 0, 10]), 2);
    assert.equal(value("solum:inveni", [path, "xyz", 0, 10]), -1);
    assert.equal(value("solum:inveni", [path, "", 5, 1]), 5);
    assert.deepEqual(fault("solum:partem", [path, -1, 1]), {
      kind: "InvalidArgument",
      path: "",
    });
    assert.deepEqual(fault("solum:partem", [path, 0, 512 * 1024 * 1024 + 1]), {
      kind: "InvalidArgument",
      path: "",
    });

    const binary = join(dir, "bytes.bin");
    value("solum:funde", [binary, [0xde, 0xad, 0xbe, 0xef]]);
    assert.deepEqual(Array.from(value("solum:hauri", binary)), [0xde, 0xad, 0xbe, 0xef]);
    assert.deepEqual(fault("solum:hauri", [binary, 3]), {
      kind: "InvalidArgument",
      path: "",
    });
    assert.deepEqual(fault("solum:funde", [binary, [256]]), {
      kind: "InvalidArgument",
      path: "",
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("digest is the SHA-256 of the bytes as lowercase hex", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "digest.txt");
    value("solum:scribe", [path, "abc"]);
    assert.equal(
      value("solum:digere", path),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("durable writes replace the file atomically", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "durable.txt");
    value("solum:scribe", [path, "old"]);
    assert.equal(value("solum:conde", [path, "new"]), undefined);
    assert.equal(value("solum:lege", path), "new");
    value("solum:conde", [path, new Uint8Array([0x68, 0x69])]);
    assert.equal(readFileSync(path, "utf8"), "hi");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("stat routes report mode, size and kind", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "stat.txt");
    value("solum:scribe", [path, "abcd"]);
    value("solum:modum", [path, 0o640]);
    assert.equal(value("solum:exstat", path), true);
    assert.equal(value("solum:exstabit", path), true);
    assert.equal(value("solum:regularene", path), true);
    assert.equal(value("solum:directoriumne", path), false);
    assert.equal(value("solum:legibilene", path), true);
    assert.equal(value("solum:vinculumne", path), false);
    assert.equal(value("solum:mensura", path), 4);
    assert.equal(value("solum:modus", path), 0o640);
    const status = value("solum:status", path);
    assert.equal(status.byte_length, 4);
    assert.equal(status.mode, 0o640);
    assert.equal(status.is_directory, false);
    assert.equal(status.is_symlink, false);
    assert.equal(typeof status.modified, "number");
    assert.ok(status.modified > 0);
    const async = value("solum:status_async", path);
    assert.equal(async.byte_length, status.byte_length);
    assert.equal(value("solum:directoriumne", dir), true);
    assert.equal(value("solum:regularene", dir), false);
    assert.equal(value("solum:exstat", join(dir, "absent")), false);
    assert.deepEqual(fault("solum:modum", [path, 0x1_0000_0000]), {
      kind: "InvalidArgument",
      path: "",
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a directory listing is the entry names in directory order", () => {
  const dir = tempDir();
  try {
    const sub = join(dir, "tree");
    value("solum:crea", join(sub, "deep", "leaf"));
    writeFileSync(join(sub, "a.txt"), "a");
    writeFileSync(join(sub, "b.txt"), "b");
    const names = value("solum:enumera", sub).slice().sort();
    assert.deepEqual(names, ["a.txt", "b.txt", "deep"]);
    assert.deepEqual(value("solum:enumerabit", sub).slice().sort(), names);
    // A missing parent chain works; a component that is a file does not.
    const blocker = join(dir, "blocker.txt");
    writeFileSync(blocker, "x");
    assert.deepEqual(fault("solum:crea", join(blocker, "child")), {
      kind: "NotADirectory",
      path: join(blocker, "child"),
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("remove routes: files, trees, and their refusals", () => {
  const dir = tempDir();
  try {
    const path = join(dir, "gone.txt");
    value("solum:scribe", [path, "x"]);
    value("solum:dele", path);
    assert.equal(value("solum:exstat", path), false);
    value("solum:scribe", [path, "x"]);
    value("solum:delet", path);
    assert.equal(value("solum:exstat", path), false);

    const tree = join(dir, "removable");
    value("solum:crea", join(tree, "nested"));
    value("solum:amputa", tree);
    assert.equal(value("solum:exstat", tree), false);
    value("solum:crea", join(tree, "nested"));
    value("solum:amputabit", tree);
    assert.equal(value("solum:exstat", tree), false);
    assert.deepEqual(fault("solum:amputa", join(dir, "absent")), {
      kind: "NotFound",
      path: join(dir, "absent"),
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("copy accepts a regular source and touches a missing path into life", () => {
  const dir = tempDir();
  try {
    const source = join(dir, "source.txt");
    const destination = join(dir, "copy.txt");
    value("solum:scribe", [source, "payload"]);
    value("solum:modum", [source, 0o640]);
    value("solum:copy", [source, destination]);
    assert.equal(value("solum:lege", destination), "payload");
    assert.equal(value("solum:modus", destination), 0o640);
    value("solum:copy_async", [source, join(dir, "copy2.txt")]);
    assert.equal(value("solum:lege", join(dir, "copy2.txt")), "payload");
    assert.deepEqual(fault("solum:copy", [join(dir, "absent"), destination]), {
      kind: "NotFound",
      path: join(dir, "absent"),
    });
    assert.deepEqual(fault("solum:copy", [dir, destination]), {
      kind: "InvalidArgument",
      path: dir,
    });

    const touched = join(dir, "touched.txt");
    value("solum:tange", touched);
    assert.equal(value("solum:exstat", touched), true);
    assert.equal(value("solum:mensura", touched), 0);
    value("solum:tanget", touched);
    assert.equal(value("solum:mensura", touched), 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("rename moves a file and faults with the source", () => {
  const dir = tempDir();
  try {
    const source = join(dir, "from.txt");
    const destination = join(dir, "to.txt");
    value("solum:scribe", [source, "moved"]);
    value("solum:renomina", [source, destination]);
    assert.equal(value("solum:lege", destination), "moved");
    assert.equal(value("solum:exstat", source), false);
    assert.deepEqual(fault("solum:renomina", [source, destination]), {
      kind: "NotFound",
      path: source,
    });
    value("solum:renominabit", [destination, source]);
    assert.equal(value("solum:lege", source), "moved");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("symlink routes read, create and detect a link", () => {
  const dir = tempDir();
  try {
    const target = join(dir, "target.txt");
    const link = join(dir, "link.txt");
    value("solum:scribe", [target, "linked"]);
    value("solum:vincula", [target, link]);
    assert.equal(value("solum:vinculumne", link), true);
    assert.equal(value("solum:sequere", link), target);
    assert.equal(value("solum:sequetur", link), target);
    assert.equal(value("solum:lege", link), "linked");
    // The status route reads the path itself, not its target.
    assert.equal(value("solum:status", link).is_symlink, true);
    value("solum:dele", link);
    assert.equal(value("solum:vinculumne", link), false);
    assert.deepEqual(fault("solum:sequere", link), { kind: "NotFound", path: link });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("path-string routes follow Rust std::path on unix", () => {
  assert.equal(value("solum:iunge", [["a", "b", "c"]]), "a/b/c");
  assert.equal(value("solum:iunge", ["a//b", "/c"]), "/c");
  assert.equal(value("solum:iunge", [""]), "");
  assert.equal(value("solum:iunge", [[""]]), "");
  assert.deepEqual(fault("solum:iunge", []), { kind: "InvalidArgument", path: "" });
  assert.deepEqual(fault("solum:iunge", ["a", 1]), {
    kind: "InvalidArgument",
    path: "",
  });

  assert.equal(value("solum:parens", "a//b"), "a");
  assert.equal(value("solum:parens", "/a"), "/");
  assert.equal(value("solum:parens", "a"), "");
  assert.equal(value("solum:parens", "/"), "");
  assert.equal(value("solum:nomen", "a/b/"), "b");
  assert.equal(value("solum:nomen", "/"), "");
  assert.equal(value("solum:nomen", "a/.."), "");
  assert.equal(value("solum:suffixum", "a/b.tar.gz"), ".gz");
  assert.equal(value("solum:suffixum", ".bashrc"), "");
  assert.equal(value("solum:suffixum", "a/b"), "");

  assert.equal(value("solum:absolve", "/a//b/./c"), "/a//b/./c");
  const relative = value("solum:absolve", "does-not-exist");
  assert.ok(relative.startsWith("/"), `${relative} must be absolute`);

  const home = value("solum:domus");
  assert.equal(typeof home, "string");
  assert.ok(home.length > 0);
  assert.deepEqual(fault("solum:domus", "extra"), {
    kind: "InvalidArgument",
    path: "",
  });

  const temporary = value("solum:temporarium");
  assert.equal(typeof temporary, "string");
  assert.ok(temporary.length > 0);
  assert.ok(!temporary.endsWith("/"), `${temporary} keeps no trailing separator`);
  assert.deepEqual(fault("solum:temporarium", "extra"), {
    kind: "InvalidArgument",
    path: "",
  });
});

test("binary append reports unavailable", () => {
  assert.deepEqual(fault("solum:apponet", ["x", new Uint8Array([0, 255])]), {
    kind: "Unavailable", path: "",
  });
});
