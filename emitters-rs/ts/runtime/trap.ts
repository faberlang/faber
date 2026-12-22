/**
 * Shared Faber trap shape for the TypeScript runtime.
 *
 * A runtime trap is an ordinary `Error` carrying the tags the entry catch and
 * the failable-conversion wrapper read:
 *
 * - `__faberTrap` marks it as a Faber trap (the entry catch prints `error: `
 *   rather than a native `Error: `);
 * - `__faberClass` is the contract `TrapKind` exit class (65 Conversion,
 *   70 ProgramLogic; `crates/radix-runtime-contract/src/trap.rs`);
 * - `__faberAbortLine` stays false, as the source-line trap wrapper sets it.
 *
 * This is the same shape the emitted `__faberRaise` produces. It must not
 * carry `__faberConversion`: that marker makes an error recoverable by the
 * unwrap region, and a runtime trap is not.
 */
export function raise(text: string, cls: number): Error {
  return Object.assign(new Error(text), { __faberTrap: true, __faberClass: cls, __faberAbortLine: false });
}
