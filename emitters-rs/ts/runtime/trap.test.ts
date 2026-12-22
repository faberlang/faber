// Run: node --test runtime/typescript/trap.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { trap } from "./index.ts";

test("raise tags a Faber trap with the contract class and keeps the message", () => {
  const error = trap.raise("boom", 65);
  assert.ok(error instanceof Error);
  assert.equal(error.message, "boom");
  assert.equal((error as any).__faberTrap, true);
  assert.equal((error as any).__faberClass, 65);
  assert.equal((error as any).__faberAbortLine, false);
  assert.equal((error as any).__faberConversion, undefined);
  assert.equal(String(error), "Error: boom");
});
