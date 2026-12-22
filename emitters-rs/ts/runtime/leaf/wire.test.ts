// Run: node --test runtime/typescript/leaf/wire.test.ts   (Node 24+ strips types)
//
// The kind word is the identity; tests assert kinds, paths and the code
// table, never platform message text (that text must not cross the wire).
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  LEAF_ERROR_KINDS,
  LeafFault,
  faultFromNode,
  invalidArgument,
  kindFromNodeCode,
  leafFault,
  type LeafErrorKind,
} from "./wire.ts";

test("the 15 kind words appear once, in LeafErrorKind::ALL order", () => {
  assert.deepEqual([...LEAF_ERROR_KINDS], [
    "NotFound",
    "Permission",
    "NotADirectory",
    "IsADirectory",
    "InvalidArgument",
    "AlreadyExists",
    "TimedOut",
    "ConnectionRefused",
    "ConnectionReset",
    "AddrInUse",
    "Io",
    "Closed",
    "Unset",
    "Unavailable",
    "Cancelled",
  ]);
  const seen = new Set<string>();
  for (const kind of LEAF_ERROR_KINDS) {
    assert.ok(!seen.has(kind), `${kind} appears twice`);
    seen.add(kind);
  }
  assert.equal(seen.size, 15);
});

// Every kind is reachable: the first eleven through a Node errno code or
// the fallback, the four constructor kinds through leafFault directly
// (Rust builds Closed/Unset/Unavailable/Cancelled the same way).
const REACH: Record<LeafErrorKind, () => LeafErrorKind> = {
  NotFound: () => kindFromNodeCode("ENOENT"),
  Permission: () => kindFromNodeCode("EACCES"),
  NotADirectory: () => kindFromNodeCode("ENOTDIR"),
  IsADirectory: () => kindFromNodeCode("EISDIR"),
  InvalidArgument: () => kindFromNodeCode("EINVAL"),
  AlreadyExists: () => kindFromNodeCode("EEXIST"),
  TimedOut: () => kindFromNodeCode("ETIMEDOUT"),
  ConnectionRefused: () => kindFromNodeCode("ECONNREFUSED"),
  ConnectionReset: () => kindFromNodeCode("ECONNRESET"),
  AddrInUse: () => kindFromNodeCode("EADDRINUSE"),
  Io: () => kindFromNodeCode("EAGAIN"),
  Closed: () => leafFault("Closed").kind,
  Unset: () => leafFault("Unset").kind,
  Unavailable: () => leafFault("Unavailable").kind,
  Cancelled: () => leafFault("Cancelled").kind,
};

test("every kind is reachable", () => {
  for (const kind of LEAF_ERROR_KINDS) {
    assert.equal(REACH[kind](), kind, `${kind} unreachable`);
  }
});

test("the Node errno code table maps exactly as the brief fixes it", () => {
  assert.equal(kindFromNodeCode("ENOENT"), "NotFound");
  assert.equal(kindFromNodeCode("EACCES"), "Permission");
  assert.equal(kindFromNodeCode("EPERM"), "Permission");
  assert.equal(kindFromNodeCode("ENOTDIR"), "NotADirectory");
  assert.equal(kindFromNodeCode("EISDIR"), "IsADirectory");
  assert.equal(kindFromNodeCode("EEXIST"), "AlreadyExists");
  assert.equal(kindFromNodeCode("ETIMEDOUT"), "TimedOut");
  assert.equal(kindFromNodeCode("ECONNREFUSED"), "ConnectionRefused");
  assert.equal(kindFromNodeCode("ECONNRESET"), "ConnectionReset");
  assert.equal(kindFromNodeCode("EADDRINUSE"), "AddrInUse");
  assert.equal(kindFromNodeCode("EPIPE"), "Closed");
  assert.equal(kindFromNodeCode("EINVAL"), "InvalidArgument");
  assert.equal(kindFromNodeCode("EAGAIN"), "Io");
  assert.equal(kindFromNodeCode("ENOEXEC"), "Io");
  assert.equal(kindFromNodeCode(undefined), "Io");
});

test("faultFromNode keeps kind and path but drops platform text", () => {
  const fault = faultFromNode({ code: "ENOENT", message: "secret" }, "/x");
  assert.ok(fault instanceof LeafFault);
  assert.ok(fault instanceof Error);
  assert.equal(fault.kind, "NotFound");
  assert.equal(fault.path, "/x");
  assert.equal(fault.message, "NotFound");
  assert.ok(!String(fault.message).includes("secret"));
  assert.ok(!fault.stack?.includes("secret"));
  assert.deepEqual(fault.facts(), ["NotFound", "/x"]);
});

test("leafFault defaults the path to empty and facts follow the kind word", () => {
  const fault = leafFault("AddrInUse");
  assert.equal(fault.path, "");
  assert.deepEqual(fault.facts(), ["AddrInUse", ""]);
});

test("invalidArgument is an InvalidArgument fault and carries no text", () => {
  const fault = invalidArgument("secret argument detail");
  assert.equal(fault.kind, "InvalidArgument");
  assert.equal(fault.message, "InvalidArgument");
  assert.ok(!fault.message.includes("secret"));
  assert.equal(fault.path, "");
});
