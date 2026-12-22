// Shared leaf wire contract for the Norma-on-TypeScript port (unit N0).
//
// Mirrors the Rust leaf contract:
//   crates/faber-leaf/src/value.rs  (Arg, Reply carriers)
//   crates/faber-leaf/src/error.rs  (LeafErrorKind, kind words, node-code map)
//
// The kind word is the identity a conformance test asserts. Platform text
// (Node's err.message, stack) never crosses the wire: the fault message is
// only the kind word, and the only other fact is the path.

// @ts-ignore TS5097: Node requires the source extension.
import type { Handler } from "../routes.ts";

/** A positional opener value after the host flattened a bare valor or a list. */
export type LeafArg =
  | null
  | string
  | number
  | boolean
  | Uint8Array
  | string[]
  | Record<string, string>
  | LeafArg[];

/** Successful leaf result (unit = undefined, map = name to nested reply). */
export type LeafReply =
  | undefined
  | boolean
  | number
  | string
  | Uint8Array
  | string[]
  | { [name: string]: LeafReply }
  | LeafReply[];

/** The 15 identity words, in the exact order of `LeafErrorKind::ALL`. */
export const LEAF_ERROR_KINDS = [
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
] as const;

export type LeafErrorKind = (typeof LEAF_ERROR_KINDS)[number];

const NODE_CODES: Record<string, LeafErrorKind> = {
  ENOENT: "NotFound",
  EACCES: "Permission",
  EPERM: "Permission",
  ENOTDIR: "NotADirectory",
  EISDIR: "IsADirectory",
  EEXIST: "AlreadyExists",
  ETIMEDOUT: "TimedOut",
  ECONNREFUSED: "ConnectionRefused",
  ECONNRESET: "ConnectionReset",
  EADDRINUSE: "AddrInUse",
  EPIPE: "Closed",
  EINVAL: "InvalidArgument",
};

/** Node errno code to leaf kind; anything unmapped falls back to Io. */
export function kindFromNodeCode(code: string | undefined): LeafErrorKind {
  if (code === undefined) return "Io";
  const kind = NODE_CODES[code];
  return kind === undefined ? "Io" : kind;
}

/** One failed leaf call. Message is only the kind word; platform text stays out. */
export class LeafFault extends Error {
  kind: LeafErrorKind;
  path: string;

  constructor(kind: LeafErrorKind, path: string) {
    super(kind);
    this.name = "LeafFault";
    this.kind = kind;
    this.path = path;
  }

  /** The two facts a failure carries into Faber: kind word and path. */
  facts(): [string, string] {
    return [this.kind, this.path];
  }
}

export function leafFault(kind: LeafErrorKind, path = ""): LeafFault {
  return new LeafFault(kind, path);
}

/** Map a thrown Node error to a leaf fault via its errno code, if any. */
export function faultFromNode(err: unknown, path = ""): LeafFault {
  const code = (err as { code?: string } | null | undefined)?.code;
  return leafFault(kindFromNodeCode(code), path);
}

/** An invalid-argument fault; the message text is not carried across the wire. */
export function invalidArgument(message: string): LeafFault {
  void message;
  return leafFault("InvalidArgument");
}

/** One leaf route: whether it replies with a value, and its body over flattened args. */
export type LeafRoute = Pick<Handler, "reply" | "replyIsFloat"> & {
  run: (args: unknown[]) => unknown;
};

/** One family's routes keyed by `<leaf>:<route>`. */
export type LeafFamily = Record<string, LeafRoute>;

/**
 * Flatten the opener the way the Go bridge does: absent is no arguments, an
 * array is its own positions, and anything else is the single first position.
 */
export function leafArgs(opener: unknown): unknown[] {
  if (opener === undefined || opener === null) {
    return [];
  }
  if (Array.isArray(opener)) {
    return opener;
  }
  return [opener];
}

/**
 * Read position `index` as an exact integer. `numerus` is `number | bigint`,
 * so both carriers are accepted; anything else (including a fractional
 * number) is InvalidArgument.
 */
export function leafInt(args: unknown[], index: number): bigint {
  const value = args[index];
  if (typeof value === "bigint") {
    return value;
  }
  if (typeof value === "number" && Number.isInteger(value)) {
    return BigInt(value);
  }
  throw invalidArgument(`leaf argument ${index} must be an integer`);
}

/** Require an exact zero-arity call, as the no-argument leaf routes do. */
export function leafNoArgs(args: unknown[]): void {
  if (args.length !== 0) {
    throw invalidArgument("leaf route takes no arguments");
  }
}

/**
 * Look one route up across `families` and wrap it in the tier-one `sermo`
 * handler shape. The wrapper is failable: a leaf fault becomes the channel
 * error rather than escaping as a host exception.
 */
export function routeHandlerFromFamilies(
  families: readonly LeafFamily[],
  route: string,
): Handler | undefined {
  for (const family of families) {
    const entry = family[route];
    if (entry === undefined) {
      continue;
    }
    return {
      kind: "sync",
      reply: entry.reply,
      replyIsFloat: entry.replyIsFloat,
      failable: true,
      run: (opener?: unknown) => {
        try {
          return { ok: true, value: entry.run(leafArgs(opener)) };
        } catch (err) {
          if (err instanceof LeafFault) {
            return { ok: false, error: err };
          }
          throw err;
        }
      },
    };
  }
  return undefined;
}
